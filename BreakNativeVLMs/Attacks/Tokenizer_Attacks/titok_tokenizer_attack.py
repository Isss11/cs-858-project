"""Image PGD on TiTok's continuous pre-quantization embeddings."""

import math

import torch
from torchvision import transforms

from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:prequant_titok")
class PrequantTitokAttack(BaseAttack):
    def __init__(self, config: dict):
        super().__init__(config=config)
        self.eps = float(config.get("eps", 0.03))
        self.alpha = float(config.get("alpha", 0.008))
        self.steps = config.get("steps", 50)
        self.loss_type = config.get("loss_type", "untargeted")
        self.tokenizer_checkpoint = config.get("tokenizer_checkpoint", "yucornetto/tokenizer_titok_l32_imagenet")
        self.generator_checkpoint = config.get("generator_checkpoint", "yucornetto/generator_titok_l32_imagenet")
        if self.loss_type not in {"targeted", "untargeted"}:
            raise ValueError("TiTok loss_type must be targeted or untargeted.")
        if not math.isfinite(self.eps) or not 0 <= self.eps <= 1:
            raise ValueError("eps must be finite and in [0, 1].")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive.")
        if not isinstance(self.steps, int) or isinstance(self.steps, bool) or self.steps < 1:
            raise ValueError("steps must be a positive integer.")
        self.titok_tokenizer = None
        self.titok_generator = None

    def _load_components(self, device):
        if self.titok_tokenizer is None:
            from DiscreteTokenizers.modeling.titok import TiTok
            from DiscreteTokenizers.modeling.maskgit import ImageBert

            # Preserve the legacy component loading order and RNG consumption.
            self.titok_tokenizer = TiTok.from_pretrained(self.tokenizer_checkpoint)
            self.titok_tokenizer.eval().requires_grad_(False)
            # The legacy implementation loads this generator but reconstructs
            # through TiTok.decode_tokens; it does not call ImageBert.forward.
            self.titok_generator = ImageBert.from_pretrained(self.generator_checkpoint)
            self.titok_generator.eval().requires_grad_(False)
        self.titok_tokenizer.to(device)
        self.titok_generator.to(device)

    @staticmethod
    def _prepare_image(source, adapter):
        image = adapter.raw_image(source)
        image = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])(image)
        if not isinstance(image, torch.Tensor):
            image = transforms.ToTensor()(image)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape != (1, 3, 256, 256):
            raise ValueError("TiTok needs one RGB image.")
        return image.to(device=adapter.device, dtype=torch.float32).detach()

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        if sample.image is None:
            raise ValueError("TiTok attack requires sample.image.")
        if self.loss_type == "targeted" and sample.target_image is None:
            raise ValueError("Targeted TiTok attack requires sample.target_image.")
        x_orig = self._prepare_image(sample.image, adapter)
        target_image = self._prepare_image(sample.target_image, adapter) if self.loss_type == "targeted" else None
        self._load_components(adapter.device)
        with torch.no_grad():
            z_pre = self.encode_z_pre(x_orig)
            z_target = self.encode_z_pre(target_image) if target_image is not None else None

        # The legacy PGD helper ascends; a negative alpha minimizes target L2.
        # Keep its randomized start, including legacy random_start:false configs.
        x_adv = image_pgd(
            loss_fn=self.loss_functions, x=x_orig, eps=self.eps,
            alpha=-self.alpha if self.loss_type == "targeted" else self.alpha,
            steps=self.steps, target=z_target,
        )
        with torch.no_grad():
            z_adv = self.encode_z_pre(x_adv)
            orig_tokens = self.titok_tokenizer.quantize(z_pre)[1]["min_encoding_indices"]
            adv_tokens = self.titok_tokenizer.quantize(z_adv)[1]["min_encoding_indices"]
            reconstruction = self.titok_tokenizer.decode_tokens(adv_tokens).clamp(0, 1)
            clean_reconstruction = self.titok_tokenizer.decode_tokens(orig_tokens).clamp(0, 1)
            # Preserve legacy saved reconstruction conversion: truncate to uint8.
            saved_reconstruction = (reconstruction * 255).to(torch.uint8).float() / 255
            reference = z_target if z_target is not None else z_pre
            metadata = {
                "optimization_steps": self.steps,
                "loss_type": self.loss_type,
                "embedding_l2_before": self.z_pre_l2_total(z_pre, reference).item(),
                "embedding_l2_after": self.z_pre_l2_total(z_adv, reference).item(),
                "tokens_changed": (orig_tokens != adv_tokens).sum().item(),
                "token_count": adv_tokens.numel(),
                "pixel_epsilon": self.eps,
                "epsilon_applies_to": "adversarial_pixels",
                "tokenizer_checkpoint": self.tokenizer_checkpoint,
            }
        return AttackResult(
            adversarial=reconstruction.detach(), original=x_orig, metadata=metadata,
            images={
                "original_image": x_orig,
                "clean_reconstruction": clean_reconstruction.detach(),
                "adversarial_reconstruction": reconstruction.detach(),
                "saved_adversarial_reconstruction": saved_reconstruction.detach(),
            },
        )

    def encode_z_pre(self, x):
        return self.titok_tokenizer.encoder(pixel_values=x, latent_tokens=self.titok_tokenizer.latent_tokens)

    @staticmethod
    def z_pre_l2_distance(a, b):
        return (a - b).norm(p=2, dim=1).flatten(1)

    def z_pre_l2_total(self, a, b):
        return self.z_pre_l2_distance(a, b).sum(-1)

    def loss_functions(self, x_adv, target, x_orig):
        z_adv = self.encode_z_pre(x_adv)
        if target is None:
            with torch.no_grad():
                reference = self.encode_z_pre(x_orig)
        else:
            reference = target
        loss = self.z_pre_l2_total(z_adv, reference).mean()
        print(f"Pre-quantization Embedding Loss (L2 Distance): {loss.item():.4f}")
        loss.backward()
        return loss
