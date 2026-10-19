import io
import requests
from PIL import Image
from torchvision import transforms
import torch
from pathlib import Path
import numpy as np


DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

def get_sample_image_raw(image_url: str) -> Image:
    image = Image.open(requests.get(image_url, stream=True).raw).convert('RGB')
    return image

def get_image_from_file(image_path: str | Path) -> Image:
    """Load a local image file and return it as an RGB PIL image."""
    image = Image.open(image_path).convert('RGB')
    return image

def resize_image(image: Image, dim: int|None) -> Image:
    if dim is not None:
        transformation = transforms.Compose([
            transforms.Resize(dim),
            transforms.CenterCrop(dim),
            transforms.ToTensor()
        ])
    else:
        transformation = transforms.Compose([transforms.ToTensor()])

    new_image = transformation(image).to(DEVICE)

    return new_image

def save_image_from_tensor_01(image_tensor: torch.tensor, output_dir: Path, filename: str):
    '''
    Saves an image from a tensor, expects the image to be in the [0,1] scale
    :param image_tensor:
    :param output_dir:
    :param filename:
    :return:
    '''
    image_tensor = image_tensor.detach().cpu()
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor.squeeze(0)

    image_tensor = (image_tensor.clamp(0, 1) * 255).round().to(torch.uint8)
    img = Image.fromarray(image_tensor.permute(1, 2, 0).numpy())
    img.save(output_dir/filename)