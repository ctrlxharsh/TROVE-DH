import torch

TILE_SIZE   = 256   # Size of each spatial tile in the 1024x1024 image
CROP_SIZE   = 224   # DINOv2 native resolution (14-px patch x 16 patches)
CROP_OFFSET = (TILE_SIZE - CROP_SIZE) // 2   # = 16  (border ring on each side)
GRID_SIDE   = 4     # 4x4 grid from a 1024x1024 image
NUM_TILES   = GRID_SIDE * GRID_SIDE   # 16

def image_to_tiles(img: torch.Tensor) -> torch.Tensor:
    """
    img: (1, 3, 1024, 1024)
    returns: (16, 3, 256, 256) - top-left to bottom-right, row-major
    """
    B, C, H, W = img.shape
    assert B == 1 and H == W == 1024
    tiles = img.reshape(1, C, GRID_SIDE, TILE_SIZE, GRID_SIDE, TILE_SIZE)
    tiles = tiles.permute(0, 2, 4, 1, 3, 5).reshape(NUM_TILES, C, TILE_SIZE, TILE_SIZE)
    return tiles

def tiles_to_image(tiles: torch.Tensor) -> torch.Tensor:
    """
    tiles: (16, 3, 256, 256)
    returns: (1, 3, 1024, 1024)
    """
    N, C, T, _ = tiles.shape
    assert N == NUM_TILES
    t = tiles.reshape(GRID_SIDE, GRID_SIDE, C, TILE_SIZE, TILE_SIZE)
    t = t.permute(2, 0, 3, 1, 4).reshape(C, GRID_SIDE * TILE_SIZE, GRID_SIDE * TILE_SIZE)
    return t.unsqueeze(0)

def crop_center(tile: torch.Tensor) -> torch.Tensor:
    """
    Extract the 224x224 centre from a (1, 3, 256, 256) tile.
    Returns (1, 3, 224, 224).
    """
    o = CROP_OFFSET
    return tile[:, :, o:o + CROP_SIZE, o:o + CROP_SIZE]

def paste_center(tile: torch.Tensor, crop: torch.Tensor) -> torch.Tensor:
    """
    Paste a (1, 3, 224, 224) crop back into the centre of a (1, 3, 256, 256) tile.
    Returns a new (1, 3, 256, 256) tensor (border pixels are from `tile`).
    """
    o = CROP_OFFSET
    out = tile.clone()
    out[:, :, o:o + CROP_SIZE, o:o + CROP_SIZE] = crop
    return out
