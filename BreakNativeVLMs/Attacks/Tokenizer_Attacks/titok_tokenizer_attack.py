import torch
import numpy as np
import BreakNativeVLMs.Images.getImage as im
from PIL import Image
from torchvision.transforms import ToTensor
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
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

        encoded_tokens = titok_tokenizer.quantize(z_pre)[1]["min_encoding_indices"]
        reconstructed_image = titok_tokenizer.decode_tokens(encoded_tokens)
        reconstructed_image = torch.clamp(reconstructed_image, 0.0, 1.0)
        reconstructed_image = (reconstructed_image * 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()[0]
        reconstructed_image = Image.fromarray(reconstructed_image)
        print(f"Input Image is represented by codes {encoded_tokens} with shape {encoded_tokens.shape}")

        im.save_image_from_tensor_01(ToTensor()(reconstructed_image), self.output_dir, "x_adv.png")
        im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png")

        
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



