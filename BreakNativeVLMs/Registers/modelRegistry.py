from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from PIL import Image
from pathlib import Path
from torchvision import transforms

from BreakNativeVLMs.Images.getImage import get_sample_image_raw
from Datasets.Dataset import Sample

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

class ModelAdapter(ABC):

    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.image_dim = None

    @abstractmethod
    def load_model(self):
        """Load the model and the processor"""
        raise NotImplementedError

    @abstractmethod
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        """Predict the output of the model"""
        raise NotImplementedError

    @abstractmethod
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        """Predict the output of the model for a batch of inputs"""
        raise NotImplementedError

    def inputs(self, text: str, image: torch.Tensor) -> dict:
        """Convert text and image to model inputs"""
        inputs = self.processor(
            text=text, images=image, return_tensors="pt", do_rescale=False,
        ).to(self.device)
        for key in ("pixel_values", "image_patches"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=next(self.model.parameters()).dtype)
        return inputs

    def raw_image(self, source):
        """Convert a source to a raw image tensor."""
        if source is None:
            raise ValueError("This attack requires an image in each dataset example.")
        if isinstance(source, str):
            if source.startswith(("https://", "http://")):
                return get_sample_image_raw(source)
            return Image.open(_resolve_path(source)).convert("RGB")
        return source.convert("RGB") if isinstance(source, Image.Image) else source

    def image(self, source, dim=None):
        """Convert a source to a normalized image tensor."""
        image = self.raw_image(source)
        dim = dim or self.image_dim
        if not isinstance(image, torch.Tensor):
            if dim is not None:
                image = transforms.Compose([
                    transforms.Resize(dim), transforms.CenterCrop(dim), transforms.ToTensor(),
                ])(image)
            else:
                image = transforms.ToTensor()(image)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        return image.to(self.device)

class ModelAdapterRegistry:

    registry = {}

    @classmethod
    def register(self, name: str | None = None):
        def decorator(adapter: ModelAdapter):
            nonlocal name
            if name is None:
                name = adapter.__name__.lower()
            self.registry[name] = adapter
            return adapter

        return decorator

    @classmethod
    def get_adapter(self, name: str):
        try:
            return self.registry[name]
        except Exception as e:
            raise ValueError(f"The name {name} is not in the model adapter registry") from e
