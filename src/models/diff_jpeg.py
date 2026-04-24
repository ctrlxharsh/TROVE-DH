import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def rgb_to_ycbcr(image):
    matrix = torch.tensor([
        [0.299,     0.587,     0.114   ],
        [-0.168736,-0.331264,  0.5     ],
        [0.5,      -0.418688, -0.081312]
    ], dtype=image.dtype, device=image.device)
    bias = torch.tensor([0.0, 0.5, 0.5], dtype=image.dtype, device=image.device)
    image = image.permute(0, 2, 3, 1)
    ycbcr = torch.matmul(image, matrix.T) + bias
    return ycbcr.permute(0, 3, 1, 2)


def ycbcr_to_rgb(image):
    matrix = torch.tensor([
        [1.0,  0.0,      1.402   ],
        [1.0, -0.344136,-0.714136],
        [1.0,  1.772,    0.0     ]
    ], dtype=image.dtype, device=image.device)
    bias = torch.tensor([0.0, 0.5, 0.5], dtype=image.dtype, device=image.device)
    image = image.permute(0, 2, 3, 1) - bias
    rgb   = torch.matmul(image, matrix.T)
    return torch.clamp(rgb, 0.0, 1.0).permute(0, 3, 1, 2)


class DiffJPEG(nn.Module):
    def __init__(self, quality: int = 80, device: str = "cuda"):
        super().__init__()
        self.device  = device
        self.quality = quality

        q_luma = torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68,109,103, 77],
            [24, 35, 55, 64, 81,104,113, 92],
            [49, 64, 78, 87,103,121,120,101],
            [72, 92, 95, 98,112,100,103, 99],
        ], dtype=torch.float32, device=device)

        q_chroma = torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ], dtype=torch.float32, device=device)

        scale = (5000 / quality) if quality < 50 else (200 - quality * 2)
        q_luma   = torch.clamp(torch.floor((q_luma   * scale + 50) / 100), 1, 255)
        q_chroma = torch.clamp(torch.floor((q_chroma * scale + 50) / 100), 1, 255)

        self.q_luma   = q_luma.view(1, 1, 8, 8)
        self.q_chroma = q_chroma.view(1, 1, 8, 8)
        self.dct_matrix  = self._build_dct(8).to(device)
        self.idct_matrix = self.dct_matrix.t()

    @staticmethod
    def _build_dct(n: int) -> torch.Tensor:
        m = torch.zeros(n, n)
        for i in range(n):
            for j in range(n):
                m[i, j] = (1 / n**0.5) if i == 0 else \
                    (2 / n)**0.5 * math.cos((2*j+1)*i*math.pi / (2*n))
        return m

    def forward(self, rgb_img: torch.Tensor) -> torch.Tensor:
        ycbcr = rgb_to_ycbcr(rgb_img) * 255.0 - 128.0
        b, c, h, w = ycbcr.shape
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        if ph or pw:
            ycbcr = F.pad(ycbcr, (0, pw, 0, ph), mode='replicate')
        _, _, hp, wp = ycbcr.shape

        blocks = ycbcr.view(b, c, hp//8, 8, wp//8, 8)
        blocks = blocks.permute(0,1,2,4,3,5).reshape(-1, 8, 8)
        dct    = torch.matmul(torch.matmul(self.dct_matrix, blocks), self.idct_matrix)
        dct    = dct.view(b, c, hp//8, wp//8, 8, 8)

        q_y   = dct[:, 0:1] / self.q_luma
        q_cb  = dct[:, 1:3] / self.q_chroma
        q_y   = torch.round(q_y)   - q_y.detach()   + q_y
        q_cb  = torch.round(q_cb)  - q_cb.detach()  + q_cb
        dq    = torch.cat([q_y * self.q_luma, q_cb * self.q_chroma], dim=1)

        dq    = dq.view(-1, 8, 8)
        idct  = torch.matmul(torch.matmul(self.idct_matrix, dq), self.dct_matrix)
        idct  = idct.view(b, c, hp//8, wp//8, 8, 8)
        idct  = idct.permute(0,1,2,4,3,5).reshape(b, c, hp, wp)
        if ph or pw:
            idct = idct[:, :, :h, :w]

        return torch.clamp(ycbcr_to_rgb((idct + 128.0) / 255.0), 0.0, 1.0)
