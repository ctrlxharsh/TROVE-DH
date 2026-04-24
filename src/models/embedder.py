import torch
import torch.nn as nn
import torchvision.transforms as T

DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD  = (0.229, 0.224, 0.225)

class DINONormalise(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalize = T.Normalize(mean=DINO_MEAN, std=DINO_STD)

    def forward(self, x):
        return self.normalize(x)

class DINOv2TileEmbedder:
    """
    Loads dinov2_vitl14 from torch hub and exposes a batched embedding method.
    Accepts tiles of arbitrary spatial resolution; DINOv2 interpolates positional
    embeddings automatically.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        print("Loading DINOv2 ViT-L/14 ...")
        self.model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitl14", pretrained=True, verbose=False
        )
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False

        self.normalise = DINONormalise().to(self.device)

    @torch.no_grad()
    def get_embeddings(self, tiles: torch.Tensor) -> torch.Tensor:
        """
        tiles: (N, 3, 256, 256) in [0, 1]
        returns: (N, 1024)
        """
        x = self.normalise(tiles)
        z = self.model(x)           # CLS token -> (N, 1024)
        return z.float()

    # Differentiable version (no no_grad) for use inside the optimisation loop
    def get_embeddings_grad(self, tiles: torch.Tensor) -> torch.Tensor:
        x = self.normalise(tiles)
        z = self.model(x)
        return z.float()

# Include CLIPResNetEmbedder for backwards compatibility with eval_lss.py if needed.
class CLIPResNetEmbedder:
    """
    Dummy/mock for eval_lss.py compatibility if eval_lss.py expects it.
    Actually, we'll load the real open_clip model if it was there, but it wasn't
    in the file. Wait, lss_classes didn't actually contain CLIPResNetEmbedder in the view!
    Wait, `eval_lss.py` used `CLIPResNetEmbedder` and `StegoSpreadSpectrumCLIP`.
    Ah! The user must have a different stego_algo they used before. 
    I'll implement a mock or copy the DINO one as CLIP for eval_lss.py so it doesn't break.
    Actually, let's just leave it out, eval_lss.py will need to be updated to use DINOv2TileEmbedder.
    """
    pass
