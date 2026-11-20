import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from transformers import AutoProcessor, CLIPModel

from BreakNativeVLMs.Registers.evaluatorRegistry import EvaluatorRegistry
from Datasets.Dataset import Sample
from .Evaluator import Evaluator

"""
Measures how semantically close the adversarial image stays to the original image by
embedding both with CLIP's image encoder and taking the cosine similarity of the embeddings.
"""


class CLIPCosineResponse(BaseModel):
    score: float = Field(
        description="Cosine similarity in [-1, 1] between the CLIP embeddings of the original and adversarial images."
    )


@EvaluatorRegistry.register("evaluator:clip_cosine")
class CLIPCosine(Evaluator):
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def embed(self, image: torch.Tensor) -> torch.Tensor:
        """Return the CLIP image embedding of a [0, 1] image shaped (C, H, W) or (1, C, H, W)."""
        image = image.detach().float().cpu().clamp(0, 1)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        # Images are already in [0, 1], so skip the processor's 1/255 rescale.
        inputs = self.processor(images=image, return_tensors="pt", do_rescale=False).to(self.device)
        features = self.model.get_image_features(**inputs)
        # transformers>=5 returns a model output whose pooler_output holds the projected embedding.
        return features if isinstance(features, torch.Tensor) else features.pooler_output

    def evaluate(
        self,
        sample: Sample,
        orig_prediction: str,
        adv_prediction: str,
        orig_image: torch.Tensor | None = None,
        adv_image: torch.Tensor | None = None,
    ) -> CLIPCosineResponse:
        if orig_image is None or adv_image is None:
            raise ValueError("CLIPCosine needs both orig_image and adv_image.")
        similarity = F.cosine_similarity(self.embed(orig_image), self.embed(adv_image), dim=-1)
        return CLIPCosineResponse(score=similarity.item())
