import torch
import torchvision.transforms as T
from PIL import Image

def load_1024_image(image_path, device):
    """
    Loads an image, scales, and center crops to exactly 1024x1024.
    Returns: (1, 3, 1024, 1024) tensor in [0, 1].
    """
    transform = T.Compose([
        T.Resize(1024, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(1024),
        T.ToTensor()
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)
