import torch
import torch.nn.functional as F

from src.models.diff_jpeg import DiffJPEG
from src.models.embedder import DINOv2TileEmbedder
from src.utils.tile import (
    NUM_TILES, CROP_SIZE, crop_center, paste_center, image_to_tiles, tiles_to_image
)

class StegoSpreadSpectrumDINO:
    """
    Embeds bits into a 1024x1024 image by tiling it into 16 x (256x256) patches,
    running a per-tile LSS optimisation with DINOv2 ViT-L/14 (1024-d), and
    reconstructing the full image.
    """

    def __init__(
        self,
        epsilon:    float = 0.03,
        margin:     float = 0.15,
        num_steps:  int   = 800,
        qualities:  list  = None,
        bits_per_tile: int = 64,
        device:     str   = "cuda",
    ):
        self.epsilon      = epsilon
        self.margin       = margin
        self.num_steps    = num_steps
        self.device       = device
        self.bits_per_tile = bits_per_tile
        self.qualities    = qualities if qualities else [50, 70, 90]

        self.diff_jpegs = [DiffJPEG(q, device) for q in self.qualities]

        torch.manual_seed(0)
        self.C = torch.empty(NUM_TILES, bits_per_tile, 1024, device=device)
        for t in range(NUM_TILES):
            torch.nn.init.orthogonal_(self.C[t])
        self.C.requires_grad_(False)

    def _embed_tile(
        self,
        embedder:  DINOv2TileEmbedder,
        orig_tile: torch.Tensor,
        bits:      torch.Tensor,
        C_t:       torch.Tensor,
        tile_idx:  int,
        callback=None,
    ):
        orig_crop = crop_center(orig_tile).detach()
        rgb_adv   = orig_crop.clone().requires_grad_(True)

        opt     = torch.optim.Adam([rgb_adv], lr=0.05)
        use_amp = 'cuda' in self.device
        scaler  = torch.amp.GradScaler('cuda' if use_amp else 'cpu')

        pool     = torch.nn.AvgPool2d(5, 1, 2)
        m        = pool(orig_crop)
        ms       = pool(orig_crop ** 2)
        var      = (ms - m ** 2).sum(1, keepdim=True)
        var      = var / (var.max() + 1e-8)
        tex_mask = 0.1 + 0.9 * var

        lum      = orig_crop.mean(dim=1, keepdim=True)
        lum_mask = 1.0 + 2.0 * torch.abs(lum - 0.5)

        f_width = 16
        feather = torch.ones((1, 1, CROP_SIZE, CROP_SIZE), device=self.device)
        taper   = torch.linspace(0, 1, f_width, device=self.device)
        feather[:, :, :f_width, :] *= taper.view(1, 1, f_width, 1)
        feather[:, :, -f_width:, :] *= taper.flip(0).view(1, 1, f_width, 1)
        feather[:, :, :, :f_width] *= taper.view(1, 1, 1, f_width)
        feather[:, :, :, -f_width:] *= taper.flip(0).view(1, 1, 1, f_width)

        C_n     = F.normalize(C_t, p=2, dim=1)
        bipolar = torch.where(bits == 0,
                              torch.tensor(-1.0, device=self.device),
                              torch.tensor(+1.0, device=self.device))

        best_acc, best_crop = 0.0, None
        no_improve = 0

        for step in range(self.num_steps):
            with torch.amp.autocast('cuda' if use_amp else 'cpu'):
                q8    = torch.round(rgb_adv * 255) / 255
                q_ste = q8.detach() - rgb_adv.detach() + rgb_adv

                total_loss = 0.0

                emb_c = embedder.get_embeddings_grad(q_ste)
                sim_c = torch.matmul(C_n, emb_c.squeeze())
                total_loss += torch.mean(torch.clamp(self.margin - sim_c * bipolar, min=0))

                for dj in self.diff_jpegs:
                    emb_j = embedder.get_embeddings_grad(dj(q_ste))
                    sim_j = torch.matmul(C_n, emb_j.squeeze())
                    total_loss += torch.mean(torch.clamp(self.margin - sim_j * bipolar, min=0))

                embed_loss = total_loss / (len(self.diff_jpegs) + 1)

                tv_h = torch.mean(torch.abs(rgb_adv[:, :, 1:, :] - rgb_adv[:, :, :-1, :]))
                tv_w = torch.mean(torch.abs(rgb_adv[:, :, :, 1:] - rgb_adv[:, :, :, :-1]))
                loss = embed_loss + 0.01 * (tv_h + tv_w)

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([rgb_adv], 0.1)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                diff      = rgb_adv - orig_crop
                local_eps = self.epsilon * tex_mask * lum_mask * feather
                diff      = torch.clamp(diff, -local_eps, local_eps)
                rgb_adv.copy_(torch.clamp(orig_crop + diff, 0.0, 1.0))

                val8  = torch.round(rgb_adv * 255) / 255
                emb_v = embedder.get_embeddings(val8)
                sim_v = torch.matmul(C_n, emb_v.squeeze())
                dec   = (sim_v > 0).int()
                acc   = (dec == bits.int()).float().mean().item() * 100

                if acc > best_acc:
                    best_acc  = acc
                    best_crop = rgb_adv.clone()
                    no_improve = 0
                else:
                    no_improve += 1

            if callback:
                callback(tile_idx, step, loss.item(), embed_loss.item(), acc)

            if acc == 100.0 and embed_loss.item() <= 0.005:
                break
            if no_improve >= 100:
                break

        best_crop = best_crop if best_crop is not None else orig_crop
        adv_tile  = paste_center(orig_tile.detach(), best_crop.detach())
        return best_acc, adv_tile

    def embed_bits(
        self,
        embedder:      DINOv2TileEmbedder,
        original_rgb:  torch.Tensor,
        all_bits:      torch.Tensor,
        callback=None,
    ):
        tiles     = image_to_tiles(original_rgb)
        new_tiles = []
        accs      = []

        bit_groups = all_bits.reshape(NUM_TILES, self.bits_per_tile)

        for t in range(NUM_TILES):
            tile_orig = tiles[t].unsqueeze(0)
            bits_t    = bit_groups[t]
            C_t       = self.C[t]

            acc, adv_tile = self._embed_tile(
                embedder, tile_orig, bits_t, C_t, tile_idx=t, callback=callback
            )
            accs.append(acc)
            new_tiles.append(adv_tile.squeeze(0))

        stego_tiles = torch.stack(new_tiles, dim=0)
        stego_image = tiles_to_image(stego_tiles)
        return accs, stego_image

    def extract_bits(
        self,
        embedder:   DINOv2TileEmbedder,
        stego_rgb:  torch.Tensor,
    ) -> torch.Tensor:
        tiles   = image_to_tiles(stego_rgb)
        all_dec = []

        with torch.no_grad():
            for t in range(NUM_TILES):
                crop  = crop_center(tiles[t].unsqueeze(0))
                emb   = embedder.get_embeddings(crop)
                C_n   = F.normalize(self.C[t], p=2, dim=1)
                sim   = torch.matmul(C_n, emb.squeeze())
                dec   = (sim > 0).int()
                all_dec.append(dec)

        return torch.cat(all_dec, dim=0)

# Backwards compatibility dummy for eval_lss.py (or we update eval_lss.py)
class StegoSpreadSpectrumCLIP(StegoSpreadSpectrumDINO):
    pass
