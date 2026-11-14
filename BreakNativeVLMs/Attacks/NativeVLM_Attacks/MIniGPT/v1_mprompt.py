"""Fit a universal RGB image on one adapter and reuse it on another."""

from pathlib import Path

import torch

from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Dataset, Sample


@AttackRegistry.register("attack:v1_mprompt")
class V1MPromptAttack(BaseAttack):
    def __init__(self, config: dict):
        super().__init__(config)
        self.need_fit = True
        self.steps = int(config.get("steps", 200))
        # Preserve the original MiniGPT pixel units (0..255).
        self.eps = float(config.get("eps", 16))
        self.alpha = float(config.get("alpha", 1))
        self.log_every = int(config.get("log_every", 1))
        self.fit_split = config.get("fit_split", "train")
        self.train_count = config.get("train_count")
        if self.steps < 1 or not 0 <= self.eps <= 255 or not 0 < self.alpha <= 255 or self.log_every < 1:
            raise ValueError("Expected steps/log_every >= 1, eps in [0, 255], and alpha in (0, 255].")
        if self.train_count is not None and (not isinstance(self.train_count, int) or self.train_count < 1):
            raise ValueError("train_count must be a positive integer.")
        self.adversarial = None
        self.original = None
        self.fit_metadata = None

    def fit(self, model: ModelAdapter, dataset: Dataset):
        from itertools import islice

        rows = dataset.iter_samples(self.fit_split)
        samples = list(islice(rows, self.train_count)) if self.train_count is not None else list(rows)
        if not samples or any(not sample.target for sample in samples):
            raise ValueError("Fitting needs at least one sample and a nonempty target for every sample.")
        original = torch.tensor(
            (0.48145466, 0.4578275, 0.40821073), device=model.device,
        ).view(1, 3, 1, 1).expand(1, 3, 224, 224).clone()
        adversarial = original.clone()
        model.model.eval()
        # Each step is a full pass, with one image update per sample.
        with torch.enable_grad():
            for step in range(self.steps):
                total = 0.0
                for sample in samples:
                    adversarial.requires_grad_(True)
                    loss = model.target_loss(sample, adversarial)
                    gradient, = torch.autograd.grad(loss, adversarial)
                    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                        raise RuntimeError("Non-finite loss or image gradient during universal-image fitting.")
                    total += loss.item()
                    with torch.no_grad():
                        adversarial = adversarial - (self.alpha / 255) * gradient.sign()
                        delta = (adversarial - original).clamp(-self.eps / 255, self.eps / 255)
                        adversarial = (original + delta).clamp(0, 1).detach()
                if step % self.log_every == 0 or step + 1 == self.steps:
                    print(f"step {step + 1}/{self.steps}: mean target loss={total / len(samples):.6f}", flush=True)
        self.adversarial = adversarial.detach().cpu()
        self.original = original.detach().cpu()
        self.fit_metadata = {
            "steps": self.steps, "updates": self.steps * len(samples),
            "eps": self.eps, "alpha": self.alpha, "epsilon_units": "pixel_255",
            "source_adapter": type(model).__name__, "source_config": dict(model.config),
            # "training_samples": [{"id": s.id, "prompt": s.prompt, "target": s.target} for s in samples],
        }

    @staticmethod
    def _state_file(path: str) -> Path:
        path = Path(path).expanduser()
        return path if path.suffix == ".pt" else path / "state.pt"

    def _require_state(self):
        if self.adversarial is None:
            raise RuntimeError("Fit the attack or load_state() before crafting an image.")

    def save_state(self, path: str):
        self._require_state()
        destination = self._state_file(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": 1, "attack": "attack:v1_mprompt", "pixel_space": "rgb_0_1",
            "adversarial": self.adversarial, "original": self.original,
            "fit_metadata": self.fit_metadata,
        }, destination)

    def load_state(self, path: str):
        state = torch.load(self._state_file(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or state.get("version") != 1 or state.get("attack") != "attack:v1_mprompt" or state.get("pixel_space") != "rgb_0_1":
            raise ValueError("Unsupported universal-image state.")
        pixels, original = state.get("adversarial"), state.get("original")
        for tensor in (pixels, original):
            if not isinstance(tensor, torch.Tensor) or tensor.shape != (1, 3, 224, 224) or not tensor.is_floating_point():
                raise ValueError("State must contain float RGB tensors shaped [1, 3, 224, 224].")
            if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
                raise ValueError("State pixels must be finite and in [0, 1].")
        metadata = state.get("fit_metadata")
        if not isinstance(metadata, dict) or metadata.get("epsilon_units") != "pixel_255":
            raise ValueError("Invalid fit metadata.")
        eps = metadata.get("eps")
        if not isinstance(eps, (int, float)) or not 0 <= eps <= 255:
            raise ValueError("Invalid state epsilon.")
        if (pixels - original).abs().max() > eps / 255 + 1e-6:
            raise ValueError("State exceeds its recorded perturbation bound.")
        self.adversarial, self.original = pixels.detach().clone(), original.detach().clone()
        self.fit_metadata = metadata

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        """Reuse the fitted image; the destination adapter only supplies its device."""
        self._require_state()
        return AttackResult(
            adversarial=self.adversarial.to(adapter.device).clone(),
            original=self.original.to(adapter.device).clone(),
            metadata={
                "optimization_steps": 0, "universal_image": True,
                "fit": self.fit_metadata,
                "original_kind": "constant_fit_reference",
            },
        )
