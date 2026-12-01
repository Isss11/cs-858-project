import numpy as np
import pandas as pd
import torch

from torchvision import transforms
from transformers import AutoProcessor
from transformers import CLIPModel

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

# TODO: named B-16, but this loads openai/clip-vit-base-patch32 (ViT-B/32). Rename to b-32 or load ViT-B/16.
@ModelAdapterRegistry.register("model:clip-vit-b-16")
class CLIPEncoderAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
        self.image_dim = self.config.get("image_dim", 224)

    def load_model(self):
        model_id = self.config.get("model_id", "openai/clip-vit-base-patch32")
        processor_id = self.config.get("processor_id", "openai/clip-vit-base-patch32")
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(processor_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        return self.predict_batch([sample], image, generation_config)[0]

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        """Return whichever of each sample's prompt and target is closer to its image."""
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        predictions = []
        for sample, image in zip(samples, images):
            labels = [text for text in (sample.prompt, sample.target) if text]
            if not labels:
                raise ValueError("CLIP prediction needs a prompt or target in each sample.")
            inputs = self.processor(
                text=labels, images=image.unsqueeze(0), return_tensors="pt", padding=True, do_rescale=False,
            ).to(self.device)
            logits = self.model(**inputs).logits_per_image
            predictions.append(labels[logits.argmax(dim=-1).item()])
        return predictions


# DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

# @ModelRegistry.register("clip:ViT-B/16")
# TODO: named ViT-B/16, but loads openai/clip-vit-base-patch32 (ViT-B/32).
# def load_ViT_b_16():
#     model_id = 'openai/clip-vit-base-patch32'
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = CLIPModel.from_pretrained(model_id).to(DEVICE)
#     return model, processor


