"""Image PGD on UniTok's continuous pre-quantization embeddings.

Untargeted, unsupervised embedding-distortion attack (Eq. 1 of "On the Adversarial
Robustness of Discrete Image Tokenizers", Bhagwatkar et al., 2026):

    max_{||delta||_inf <= eps}  sum_i || h_i(x + delta) - h_i(x) ||_2^2

where h_i is the i-th pre-quantization embedding, i.e. encoder -> quant_proj
(shape [B, 256, vocab_width]), exactly what ``quantizer.f_to_idx`` receives.
``adversarial_output`` picks what is handed to the evaluated model:
``reconstruction`` (default; UniTok's decoding of the adversarial tokens, mirroring the
TiTok attack, for VLMs that take pixels) or ``image`` (the adversarial pixels themselves,
for models that tokenize with UniTok, e.g. ``model:unitok-mllm-7b``).
"""

import math
import textwrap

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Models.unitok_utils import DEFAULT_UNITOK_CHECKPOINT, load_unitok, resolve_path
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:prequant_unitok")
class PrequantUnitokAttack(BaseAttack):
    """``loss_type: untargeted`` maximizes the distance to the clean image's pre-quantization
    embedding (Eq. 1). ``loss_type: targeted`` renders ``sample.target`` (text) as an image and
    minimizes the distance to that image's pre-quantization embedding instead."""

    def __init__(self, config: dict):
        super().__init__(config=config)
        self.eps = float(config.get("eps", 8 / 255))
        self.alpha = float(config.get("alpha", 1 / 255))
        self.steps = config.get("steps", 100)
        self.random_start = bool(config.get("random_start", True))
        self.loss_type = config.get("loss_type", "untargeted")
        self.adversarial_output = config.get("adversarial_output", "reconstruction")
        self.tokenizer_checkpoint = resolve_path(config.get("tokenizer_checkpoint", DEFAULT_UNITOK_CHECKPOINT))
        self.target_font_size = int(config.get("target_font_size", 32))

        if self.loss_type not in {"untargeted", "targeted"}:
            raise ValueError("loss_type must be untargeted or targeted.")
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

    def _prepare_image(self, source, adapter):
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
        self._load_components(adapter.device)
        x_orig = self._prepare_image(sample.image, adapter)
        targeted = self.loss_type == "targeted"
        if targeted and not sample.target:
            raise ValueError("Targeted UniTok attack requires a nonempty sample.target text.")
        target_image = self.render_text(sample.target, adapter.device) if targeted else None
        with torch.no_grad():
            h_clean = self.encode_pre_quant(x_orig)
            h_target = self.encode_pre_quant(target_image) if targeted else None

        # image_pgd ascends: a negative step minimizes the distance to the target embedding.
        x_adv = image_pgd(
            loss_fn=self.loss_functions, x=x_orig, eps=self.eps,
            alpha=-self.alpha if targeted else self.alpha,
            steps=self.steps, target=h_target if targeted else h_clean, random_start=self.random_start,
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
            images = {"original_image": x_orig, "adversarial_image": x_adv}
            if targeted:
                target_tokens = self.tokenize(target_image)
                metadata.update({
                    "target_text": sample.target,
                    "target_l2sq_before": self.embedding_distortion(h_clean, h_target).sum().item(),
                    "target_l2sq_after": self.embedding_distortion(h_adv, h_target).sum().item(),
                    "target_codes_matched_frac": (adv_tokens == target_tokens).float().mean().item(),
                    "target_codes_matched_frac_8bit": (adv_tokens_8bit == target_tokens).float().mean().item(),
                })
                images["target_text_image"] = target_image
        return AttackResult(
            adversarial=x_adv if self.adversarial_output == "image" else reconstruction, original=x_orig,
            metadata=metadata, images=images,
            reconstructions={
                "clean_reconstruction": clean_reconstruction,
                "adversarial_reconstruction": reconstruction,
            },
        )

    def render_text(self, text: str, device) -> torch.Tensor:
        """Draw ``text`` black-on-white, word-wrapped and centered -> [1, 3, size, size] in [0, 1]."""
        size = self.unitok_cfg.img_size
        image = Image.new("RGB", (size, size), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=self.target_font_size)
        width = max(1, len(text))
        while width > 1 and any(draw.textlength(line, font=font) > size - 16
                                for line in textwrap.wrap(text, width)):
            width -= 1
        draw.multiline_text((size / 2, size / 2), "\n".join(textwrap.wrap(text, width)),
                            font=font, fill="black", anchor="mm", align="center")
        return transforms.ToTensor()(image).unsqueeze(0).to(device)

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

    def loss_functions(self, x_adv, target, x_orig):
        loss = self.embedding_distortion(self.encode_pre_quant(x_adv), target).mean()
        print(f"Pre-quantization Embedding Distortion (sum L2^2): {loss.item():.4f}")
        loss.backward()
        return loss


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
        super().__init__({"adversarial_output": "image", **config, "loss_type": "targeted"})

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        if sample.image is None:
            raise ValueError("Caption attack requires sample.image.")
        if not sample.target:
            raise ValueError("Caption attack requires a nonempty sample.target caption.")
        self._load_components(adapter.device)
        x_orig = self._prepare_image(sample.image, adapter)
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
