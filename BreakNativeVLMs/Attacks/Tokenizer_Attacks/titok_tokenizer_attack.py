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
        # default values
        self.eps = 0.03
        self.alpha = 0.008
        self.steps = 10
        self.random_start = True
        self.image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        self.image_dim = 224
        self.loss_type = "untargeted"
        self.target_prompt = "picture of two dogs"
        self.text_prompt = "Describe the image"
        self.max_new_tokens = 30
        super().__init__(model=model, processor=processor, params=params)

        self.normalization_mean = torch.tensor(self.processor.image_processor.image_mean).reshape(-1, 1, 1).unsqueeze(0)
        self.normalization_std = torch.tensor(self.processor.image_processor.image_std).reshape(-1, 1, 1).unsqueeze(0)

    def run_attack(self):
        print("Hello, this is a sample Discrete Tokenizer attack on Titok on pre-quantization embeddings")

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)

        target = None
        if self.loss_type == "targeted":
            target = self.processor(text=self.target_prompt, return_tensors="pt", padding=True)

        # supported tokenizer: [tokenizer_titok_l32_imagenet, tokenizer_titok_b64_imagenet, tokenizer_titok_s128_imagenet]
        titok_tokenizer = TiTok.from_pretrained("yucornetto/tokenizer_titok_l32_imagenet")
        titok_tokenizer.eval()
        titok_tokenizer.requires_grad_(False)
        # or alternatively, downloads from hf

        # hf_hub_download(repo_id="fun-research/TiTok", filename="tokenizer_titok_l32.bin", local_dir="./")
        # titok_tokenizer = demo_util.get_titok_tokenizer(config)

        print(titok_tokenizer)

        # supported generator: [generator_titok_l32_imagenet, generator_titok_b64_imagenet, generator_titok_s128_imagenet]
        titok_generator = ImageBert.from_pretrained("yucornetto/generator_titok_l32_imagenet")
        titok_generator.eval()
        titok_generator.requires_grad_(False)

        # or alternatively, downloads from hf
        # hf_hub_download(repo_id="fun-research/TiTok", filename="generator_titok_l32.bin", local_dir="./")
        # titok_generator = demo_util.get_titok_generator(config)
        print(titok_generator)
        device = DEVICE
        titok_tokenizer = titok_tokenizer.to(device)
        titok_generator = titok_generator.to(device)

        # TiTok's positional embeddings are configured for a 256x256 input.
        # Keep x_orig at the attack/model resolution and prepare a separate TiTok input.
        titok_image_size = titok_tokenizer.encoder.image_size
        titok_image = im.resize_image(image, titok_image_size).unsqueeze(0).to(device)
        z_pre = titok_tokenizer.encoder(
            pixel_values=titok_image,
            latent_tokens=titok_tokenizer.latent_tokens,
        )

        self.titok_tokenizer = titok_tokenizer
        x_adv = image_pgd(loss_fn=self.z_pre_loss, x=titok_image, eps=self.eps,
                          alpha=self.alpha, steps=self.steps)

        with torch.no_grad():
            z_adv = self.encode_z_pre(x_adv)
            print(f"Total z_pre L2 after attack: {self.z_pre_l2_total(z_pre, z_adv).item():.4f}")

        orig_tokens = titok_tokenizer.quantize(z_pre)[1]["min_encoding_indices"]
        encoded_tokens = titok_tokenizer.quantize(z_adv)[1]["min_encoding_indices"]
        print(f"Tokens changed: {(orig_tokens != encoded_tokens).sum().item()} / {encoded_tokens.numel()}")
        reconstructed_image = titok_tokenizer.decode_tokens(encoded_tokens)

        with torch.no_grad():
            clean_reconstruction = titok_tokenizer.decode_tokens(orig_tokens)
        self.describe_image(titok_image, "Original Generation (straight image)")
        self.describe_image(clean_reconstruction, "Original Generation (TiTok reconstruction)")
        self.describe_image(reconstructed_image, "Adversarial Generation (TiTok reconstruction)")
        reconstructed_image = torch.clamp(reconstructed_image, 0.0, 1.0)
        reconstructed_image = (reconstructed_image * 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()[0]
        reconstructed_image = Image.fromarray(reconstructed_image)
        print(f"Input Image is represented by codes {encoded_tokens} with shape {encoded_tokens.shape}")

        im.save_image_from_tensor_01(ToTensor()(reconstructed_image), self.output_dir, "x_adv.png")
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

    def z_pre_loss(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor):
        # Signature matches image_pgd's loss_fn; backward() is called here and PGD ascends the gradient
        with torch.no_grad():
            z_orig = self.encode_z_pre(x_orig)
        loss = self.z_pre_l2_total(z_orig, self.encode_z_pre(x_adv)).mean()
        print(f"Z_PRE L2 TOTAL: {loss.item():.4f}")
        loss.backward()
        return loss

    @staticmethod
    def z_pre_l2_distance(z_pre_a: torch.Tensor, z_pre_b: torch.Tensor) -> torch.Tensor:
        # z_pre is (B, C, 1, 32); returns the L2 distance over channels per token, shape (B, 32)
        return (z_pre_a - z_pre_b).norm(p=2, dim=1).flatten(1)

    def z_pre_l2_total(self, z_pre_a: torch.Tensor, z_pre_b: torch.Tensor) -> torch.Tensor:
        # Sum of the 32 per-token distances, shape (B,)
        return self.z_pre_l2_distance(z_pre_a, z_pre_b).sum(-1)

    def get_normalized_features(self, x: torch.Tensor, is_text = False):
        if is_text:
            features = self.model.get_text_features(**x).pooler_output
        else:
            x_new = (x - self.normalization_mean) / self.normalization_std
            features = self.model.get_image_features(x_new).pooler_output
        return features / features.norm(dim=-1)

    def loss_functions(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor|None):

        if self.loss_type == "untargeted":
            # Minimize the cosine similarity between what it should be
            assert x_orig is not None
            self.model.zero_grad()
            x_adv_features = self.get_normalized_features(x_adv)
            clean_features = self.get_normalized_features(x_orig)
            cosine_similarity = (x_adv_features * clean_features).sum(-1)
            loss = cosine_similarity.mean()
            print(f"COSINE SIMILARITY LOSS: {loss}")
            loss = loss * -1
            loss.backward()
            return loss
        elif self.loss_type == "targeted":
            # Maximize the cosine similarity between x_adv and target
            assert target is not None
            self.model.zero_grad()
            x_adv_features = self.get_normalized_features(x_adv)
            clean_features = self.get_normalized_features(target, is_text=True)
            cosine_similarity = (x_adv_features * clean_features).sum(-1)
            loss = cosine_similarity.mean()
            print(f"COSINE SIMILARITY LOSS: {loss}")
            loss = loss 
            loss.backward()
            return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")



