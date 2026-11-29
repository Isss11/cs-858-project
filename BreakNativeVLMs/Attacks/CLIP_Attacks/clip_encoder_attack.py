import torch
import numpy as np
import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample
from BreakNativeVLMs.Attacks.baseAttack import AttackResult

# DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:pgd_clip")
class PGD_CLIP_Attack(BaseAttack):
    def __init__(self, config):
        super().__init__(config=config)

        #default values
        self.eps = config.get("eps", 0.03)
        self.alpha = config.get("alpha", 0.008)
        self.steps = config.get("steps", 10)
        self.random_start = config.get("random_start", True)
        self.loss_type = config.get("loss_type", "untargeted")

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        adapter.model.eval()
        for param in adapter.model.parameters():
            param.requires_grad = False
        x_orig = self.prepare_image(sample.image, adapter)
        target = self.loss_target(sample, adapter, x_orig, generation_config)

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter)

        losses = []
        x_adv = image_pgd(loss_fn=objective,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=target,
                  random_start=self.random_start,
                  losses=losses,
                  )

        return AttackResult(
            adversarial=x_adv, original=x_orig,
            metadata={
                "optimization_steps": self.steps,
                "loss_type": self.loss_type,
                "start_loss": losses[0],
                "end_loss": losses[-1],
            },
        )
        
    def get_normalized_features(self, x: torch.Tensor, adapter: ModelAdapter, is_text = False):
        if is_text:
            features = adapter.model.get_text_features(**x).pooler_output
        else:
            x_new = (x - self.normalization_mean) / self.normalization_std
            features = adapter.model.get_image_features(x_new).pooler_output
        return features / features.norm(dim=-1)

    def loss_target(self, sample: Sample, adapter: ModelAdapter, x_orig: torch.Tensor, generation_config: dict):
        """Set CLIP's pixel normalization; the targeted loss compares against the target text."""
        image_processor = adapter.processor.image_processor
        self.normalization_mean = torch.tensor(image_processor.image_mean, device=adapter.device).reshape(-1, 1, 1).unsqueeze(0)
        self.normalization_std = torch.tensor(image_processor.image_std, device=adapter.device).reshape(-1, 1, 1).unsqueeze(0)
        if self.loss_type == "targeted":
            return adapter.processor(text=sample.target, return_tensors="pt", padding=True).to(adapter.device)
        return None

    def compute_loss(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor | None, adapter: ModelAdapter,
                     sample: Sample | None = None) -> torch.Tensor:
        x_adv_features = self.get_normalized_features(x_adv, adapter)
        if self.loss_type == "untargeted":
            # Minimize the cosine similarity to the clean image's embedding.
            assert x_orig is not None
            clean_features = self.get_normalized_features(x_orig, adapter, is_text=False)
            return -(x_adv_features * clean_features).sum(-1).mean()
        if self.loss_type == "targeted":
            # Maximize the cosine similarity between x_adv and the target text.
            assert target is not None
            target_features = self.get_normalized_features(target, adapter, is_text=True)
            return (x_adv_features * target_features).sum(-1).mean()
        raise ValueError("ERROR: loss_type given not recognized")

    def loss_functions(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor|None, adapter: ModelAdapter):
        adapter.model.zero_grad()
        loss = self.compute_loss(x_adv, target, x_orig, adapter)
        loss.backward()
        return loss



