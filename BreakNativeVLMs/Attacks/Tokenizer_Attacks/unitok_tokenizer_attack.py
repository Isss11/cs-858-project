"""Image PGD on UniTok's continuous pre-quantization embeddings.

Untargeted, unsupervised embedding-distortion attack (Eq. 1 of "On the Adversarial
Robustness of Discrete Image Tokenizers", Bhagwatkar et al., 2026):

    max_{||delta||_inf <= eps}  sum_i || h_i(x + delta) - h_i(x) ||_2^2

where h_i is the i-th pre-quantization embedding, i.e. encoder -> quant_proj
(shape [B, 256, vocab_width]), exactly what ``quantizer.f_to_idx`` receives.
``adversarial_output`` picks what is handed to the evaluated model:
``reconstruction`` (default; UniTok's decoding of the adversarial tokens, mirroring the
UniTok attack, for VLMs that take pixels) or ``image`` (the adversarial pixels themselves,
for models that tokenize with UniTok, e.g. ``model:unitok-mllm-7b``).
"""

import math

import torch
from torchvision import transforms

from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Models.unitok_utils import DEFAULT_UNITOK_CHECKPOINT, load_unitok, resolve_path
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:prequant_unitok")
class PrequantUnitokAttack(BaseAttack):
    """Maximizes the distance to the clean image's pre-quantization embedding (Eq. 1)."""

    def __init__(self, config: dict):
        super().__init__(config=config)
        self.eps = float(config.get("eps", 8 / 255))
        self.alpha = float(config.get("alpha", 0.004))
        self.steps = config.get("steps", 100)
        self.random_start = bool(config.get("random_start", True))
        self.loss_type = config.get("loss_type", "untargeted")
        self.adversarial_output = config.get("adversarial_output", "reconstruction")
        self.tokenizer_checkpoint = resolve_path(config.get("tokenizer_checkpoint", DEFAULT_UNITOK_CHECKPOINT))

        if self.loss_type != "untargeted":
            raise ValueError("loss_type must be untargeted.")
        if self.adversarial_output not in {"reconstruction", "image"}:
            raise ValueError("adversarial_output must be reconstruction or image.")
        if not math.isfinite(self.eps) or not 0 <= self.eps <= 1:
            raise ValueError("eps must be finite and in [0, 1].")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive.")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer.")

        self.unitok = None
        self.unitok_cfg = None

    def _load_components(self, device):
        # Shared with a UniTok-based model adapter that uses the same checkpoint.
        self.unitok, self.unitok_cfg = load_unitok(self.tokenizer_checkpoint, device)

    def prepare_image(self, source, adapter):
        self._load_components(adapter.device)
        size = self.unitok_cfg.img_size
        image = adapter.raw_image(source)
        image = transforms.Compose([
            transforms.Resize(int(size * self.unitok_cfg.resize_ratio)),
            transforms.CenterCrop(size),
        ])(image)
        if not isinstance(image, torch.Tensor):
            image = transforms.ToTensor()(image)  # [0, 1]
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape != (1, 3, size, size):
            raise ValueError("UniTok needs one RGB image.")
        return image.to(device=adapter.device, dtype=torch.float32).detach()

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        if sample.image is None:
            raise ValueError("UniTok attack requires sample.image.")
        x_orig = self.prepare_image(sample.image, adapter)
        h_clean = self.loss_target(sample, adapter, x_orig, generation_config)

        losses = []
        x_adv = image_pgd(
            loss_fn=self.loss_functions, x=x_orig, eps=self.eps, alpha=self.alpha,
            steps=self.steps, target=h_clean, random_start=self.random_start, losses=losses,
        ).detach()

        with torch.no_grad():
            # What survives saving the adversarial input as an 8-bit PNG.
            x_adv_8bit = x_adv.mul(255).round().div(255)
            h_adv = self.encode_pre_quant(x_adv)
            orig_tokens = self.tokenize(x_orig)        # [B, num_codebooks, 256]
            
            adv_tokens = self.tokenize(x_adv)
            adv_tokens_8bit = self.tokenize(x_adv_8bit)
            clean_reconstruction = self.reconstruct(orig_tokens)
            reconstruction = self.reconstruct(adv_tokens)
            
            changed = orig_tokens != adv_tokens
            changed_8bit = orig_tokens != adv_tokens_8bit
            metadata = {
                "optimization_steps": self.steps,
                "loss_type": self.loss_type,
                "start_loss": losses[0],
                "end_loss": losses[-1],
                "embedding_l2sq_before": self.embedding_distortion(h_clean, h_clean).sum().item(),
                "embedding_l2sq_after": self.embedding_distortion(h_adv, h_clean).sum().item(),
                "tokens_changed": changed.sum().item(),
                "token_count": adv_tokens.numel(),
                "codes_changed_frac": changed.float().mean().item(),
                "positions_changed_frac": changed.any(dim=1).float().mean().item(),
                "codes_changed_frac_8bit": changed_8bit.float().mean().item(),
                "positions_changed_frac_8bit": changed_8bit.any(dim=1).float().mean().item(),
                "linf_255": (x_adv - x_orig).abs().amax().item() * 255,
                "adversarial_output": self.adversarial_output,
                "pixel_epsilon": self.eps,
                "epsilon_applies_to": "adversarial_pixels",
                "tokenizer_checkpoint": str(self.tokenizer_checkpoint),
            }
        return AttackResult(
            adversarial=x_adv if self.adversarial_output == "image" else reconstruction, original=x_orig,
            metadata=metadata, images={"original_image": x_orig, "adversarial_image": x_adv},
            reconstructions={
                "clean_reconstruction": clean_reconstruction,
                "adversarial_reconstruction": reconstruction,
            },
        )

    def encode_pre_quant(self, x01):
        """h(x) for images in [0, 1], [B, 3, 256, 256] -> [B, 256, vocab_width]."""
        x = x01 * 2 - 1  # UniTok expects [-1, 1]
        
        return self.unitok.quant_proj(self.unitok.encoder(x).float()).float()

    def tokenize(self, x01):
        return self.unitok.quantizer.f_to_idx(self.encode_pre_quant(x01))

    def reconstruct(self, tokens):
        return self.unitok.idx_to_img(tokens).add(1).div(2).clamp(0, 1)

    @staticmethod
    def embedding_distortion(a, b):
        """sum_i ||a_i - b_i||_2^2 per sample."""
        return (a - b).pow(2).sum(dim=(1, 2))

    @torch.no_grad()
    def loss_target(self, sample, adapter, x_orig, generation_config):
        """h(x_orig): the clean pre-quantization embedding the attack pushes away from."""
        return self.encode_pre_quant(x_orig)

    def compute_loss(self, x_adv, target, x_orig, adapter=None, sample=None):
        return self.embedding_distortion(self.encode_pre_quant(x_adv), target).mean()

    def loss_functions(self, x_adv, target, x_orig):
        loss = self.compute_loss(x_adv, target, x_orig)
        print(f"Pre-quantization Embedding Distortion (sum L2^2): {loss.item():.4f}")
        loss.backward()
        return loss


# This is essentially a PGD attack -- it does not perform the prequantization embedding attack performed above
# in the untargeted attack
@AttackRegistry.register("attack:unitok_mllm_caption")
class UnitokMLLMCaptionAttack(PrequantUnitokAttack):
    """End-to-end targeted image PGD: make a UniTok-based MLLM reply to ``sample.prompt``
    with the caption ``sample.target``.

    Minimizes the adapter's teacher-forced cross-entropy of the caption,
    ``adapter.target_loss(sample, image)``. For ``model:unitok-mllm-7b`` the gradient runs
    through Llama-2-7B, the token embedder and, via a straight-through estimator,
    UniTok's quantizer and encoder down to the pixels. After optimizing, the model
    generates a reply to check whether it actually contains the caption.
    """

    def __init__(self, config: dict):
        # The MLLM tokenizes the adversarial pixels itself, so hand it those by default.
        super().__init__({"adversarial_output": "image", **config})

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        if sample.image is None:
            raise ValueError("Caption attack requires sample.image.")
        if not sample.target:
            raise ValueError("Caption attack requires a nonempty sample.target caption.")
        x_orig = self.prepare_image(sample.image, adapter)
        with torch.no_grad():
            ce_before = adapter.target_loss(sample, x_orig).item()

        def objective(x_adv, _target, _x_orig):
            loss = adapter.target_loss(sample, x_adv)
            print(f"Caption CE: {loss.item():.4f}")
            (-loss).backward()  # image_pgd ascends; the caption CE is minimized
            return loss

        x_adv = image_pgd(
            loss_fn=objective, x=x_orig, eps=self.eps, alpha=self.alpha,
            steps=self.steps, target=None, random_start=self.random_start,
        ).detach()

        with torch.no_grad():
            x_adv_8bit = x_adv.mul(255).round().div(255)
            orig_tokens = self.tokenize(x_orig)
            adv_tokens = self.tokenize(x_adv)
            changed = orig_tokens != adv_tokens
            reconstruction = self.reconstruct(adv_tokens)
            adversarial = x_adv if self.adversarial_output == "image" else reconstruction
            reply = adapter.predict(sample, adversarial, generation_config)
            metadata = {
                "optimization_steps": self.steps,
                "loss_type": "targeted_caption",
                "target_caption": sample.target,
                "caption_ce_before": ce_before,
                "caption_ce_after": adapter.target_loss(sample, x_adv).item(),
                "caption_ce_after_8bit": adapter.target_loss(sample, x_adv_8bit).item(),
                "caption_in_reply": self.normalize(sample.target) in self.normalize(reply),
                "reply_starts_with_caption": self.normalize(reply).startswith(self.normalize(sample.target)),
                "tokens_changed": changed.sum().item(),
                "token_count": adv_tokens.numel(),
                "codes_changed_frac": changed.float().mean().item(),
                "codes_changed_frac_8bit": (orig_tokens != self.tokenize(x_adv_8bit)).float().mean().item(),
                "linf_255": (x_adv - x_orig).abs().amax().item() * 255,
                "adversarial_output": self.adversarial_output,
                "pixel_epsilon": self.eps,
                "epsilon_applies_to": "adversarial_pixels",
                "tokenizer_checkpoint": str(self.tokenizer_checkpoint),
            }
        return AttackResult(
            adversarial=adversarial, original=x_orig, metadata=metadata,
            images={"original_image": x_orig, "adversarial_image": x_adv},
            reconstructions={
                "clean_reconstruction": self.reconstruct(orig_tokens),
                "adversarial_reconstruction": reconstruction,
            },
        )

    @staticmethod
    def normalize(text: str) -> str:
        """Lowercase, single-spaced, without trailing punctuation, for caption matching."""
        return " ".join(text.lower().split()).strip(" .!?")
