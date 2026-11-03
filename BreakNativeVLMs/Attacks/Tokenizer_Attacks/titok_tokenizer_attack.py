import torch
import numpy as np
import BreakNativeVLMs.Images.getImage as im
from PIL import Image
from torchvision.transforms import ToTensor
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from DiscreteTokenizers.modeling.titok import TiTok
from DiscreteTokenizers.modeling.maskgit import ImageBert

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:prequant_titok")
class PrequantTitokAttack(BaseAttack):
    def __init__(self, model, processor, params):
        super().__init__(model=model, processor=processor, params=params)

        # Problem changes to a minimization problem for targeted attacks
        if self.loss_type == "targeted":
            self.alpha = -self.alpha
        
    def run_attack(self):
        print("Hello, this is a sample Discrete Tokenizer attack on Titok on pre-quantization embeddings")

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        image = im.get_sample_image_raw(self.image_url)
        titok_image_size = 256
        x_orig = im.resize_image(image, titok_image_size).unsqueeze(0).to(DEVICE)

        if self.loss_type == "targeted":
            assert hasattr(self, "target_image_url"), "Target image URL must be provided for targeted attacks"
            
            target_image = im.get_sample_image_raw(self.target_image_url)
        else:
            self.target_image_url = None

        # supported tokenizer: [tokenizer_titok_l32_imagenet, tokenizer_titok_b64_imagenet, tokenizer_titok_s128_imagenet]
        self.titok_tokenizer = TiTok.from_pretrained("yucornetto/tokenizer_titok_l32_imagenet")
        self.titok_tokenizer.eval()
        self.titok_tokenizer.requires_grad_(False)

        # supported generator: [generator_titok_l32_imagenet, generator_titok_b64_imagenet, generator_titok_s128_imagenet]
        self.titok_generator = ImageBert.from_pretrained("yucornetto/generator_titok_l32_imagenet")
        self.titok_generator.eval()
        self.titok_generator.requires_grad_(False)

        device = DEVICE
        self.titok_tokenizer = self.titok_tokenizer.to(device)
        self.titok_generator = self.titok_generator.to(device)

        # TiTok's positional embeddings are configured for a 256x256 input.
        # Keep x_orig at the attack/model resolution and prepare a separate TiTok input.
        titok_image = im.resize_image(image, titok_image_size).unsqueeze(0).to(device)
        z_pre = self.titok_tokenizer.encoder(
            pixel_values=titok_image,
            latent_tokens=self.titok_tokenizer.latent_tokens,
        )

        if self.loss_type == "targeted":
            titok_target_image = im.resize_image(target_image, titok_image_size).unsqueeze(0).to(device)

            with torch.no_grad():
                z_target = self.encode_z_pre(titok_target_image)
        else:
            z_target = None

        

        x_adv = image_pgd(loss_fn=self.loss_functions, x=titok_image, eps=self.eps,
                          alpha=self.alpha, steps=self.steps, target=z_target)

        if self.loss_type == "targeted":
            with torch.no_grad():
                z_adv = self.encode_z_pre(x_adv)
                print(f"L2 to target before attack: {self.z_pre_l2_total(z_pre, z_target).item():.4f}")
                print(f"L2 to target after attack: {self.z_pre_l2_total(z_adv, z_target).item():.4f}")
        else:
            with torch.no_grad():
                z_adv = self.encode_z_pre(x_adv)
                print(f"L2 to original after attack: {self.z_pre_l2_total(z_adv, z_pre).item():.4f}") # only need to print one loss value for untargeted attacks

        orig_tokens = self.titok_tokenizer.quantize(z_pre)[1]["min_encoding_indices"]
        encoded_tokens = self.titok_tokenizer.quantize(z_adv)[1]["min_encoding_indices"]
        print(f"Tokens changed: {(orig_tokens != encoded_tokens).sum().item()} / {encoded_tokens.numel()}")
        reconstructed_image = self.titok_tokenizer.decode_tokens(encoded_tokens)

        with torch.no_grad():
            clean_reconstruction = self.titok_tokenizer.decode_tokens(orig_tokens)

        # This is for describing the original and pertubed images, but recall that this attack is only effecting the discrete tokenizer
        self.describe_image(titok_image, "Original Generation (straight image)")
        self.describe_image(clean_reconstruction, "Original Generation (TiTok reconstruction)")
        self.describe_image(reconstructed_image, "Adversarial Generation (TiTok reconstruction)")

        reconstructed_image = torch.clamp(reconstructed_image, 0.0, 1.0)
        reconstructed_image = (reconstructed_image * 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()[0]
        reconstructed_image = Image.fromarray(reconstructed_image)

        im.save_image_from_tensor_01(x_adv, self.output_dir, "x_adv.png")
        im.save_image_from_tensor_01(ToTensor()(reconstructed_image), self.output_dir, "x_adv_recon.png")
        im.save_image_from_tensor_01(clean_reconstruction.clamp(0.0, 1.0), self.output_dir, "x_orig_recon.png")
        im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png")

    @torch.no_grad()
    def describe_image(self, x: torch.Tensor, label: str) -> None:
        # x is a (1, 3, H, W) tensor in [0, 1]
        inputs = self.processor(text=self.text_prompt, images=x.clamp(0, 1), return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"{label}: {generation_text}")

    def encode_z_pre(self, x: torch.Tensor) -> torch.Tensor:
        return self.titok_tokenizer.encoder(pixel_values=x, latent_tokens=self.titok_tokenizer.latent_tokens)

    def z_pre_loss(self, x_adv: torch.Tensor, target: torch.Tensor | None, x_orig: torch.Tensor):
        # Signature matches image_pgd's loss_fn; backward() is called here and PGD ascends the gradient

        z_adv = self.encode_z_pre(x_adv)
        if target is None:
            with torch.no_grad():
                reference = self.encode_z_pre(x_orig)
        else:
            reference = target  # latent of the target image
        loss = self.z_pre_l2_total(z_adv, reference).mean()
        print(f"Pre-quantization Embedding Loss (L2 Distance): {loss.item():.4f}")
        loss.backward()

        return loss

    @staticmethod
    def z_pre_l2_distance(z_pre_a: torch.Tensor, z_pre_b: torch.Tensor) -> torch.Tensor:
        # z_pre is (B, C, 1, 32); returns the L2 distance over channels per token, shape (B, 32)
        return (z_pre_a - z_pre_b).norm(p=2, dim=1).flatten(1)

    def z_pre_l2_total(self, z_pre_a: torch.Tensor, z_pre_b: torch.Tensor) -> torch.Tensor:
        # Sum of the 32 per-token distances, shape (B,)
        return self.z_pre_l2_distance(z_pre_a, z_pre_b).sum(-1)

    def loss_functions(self, x_adv: torch.Tensor, target: torch.Tensor | None, x_orig: torch.Tensor|None):
        if self.loss_type == "untargeted":
            return self.z_pre_loss(x_adv, None, x_orig)
        # TODO
        elif self.loss_type == "targeted":
            return self.z_pre_loss(x_adv, target, x_orig)
        else:
            raise ValueError("ERROR: loss_type given not recognized")



