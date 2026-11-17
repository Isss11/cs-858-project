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
        # self.image_url = config.get("image_url", "http://images.cocodataset.org/val2017/000000039769.jpg")
        # self.image_dim = config.get("image_dim", 224)
        self.loss_type = config.get("loss_type", "untargeted")
        # self.target_prompt = config.get("target_prompt", "picture of two dogs")

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        # print("Hello, this is a sample CLIP attack with PGD")

        image_processor = adapter.processor.image_processor
        self.normalization_mean = torch.tensor(image_processor.image_mean, device=adapter.device).reshape(-1, 1, 1).unsqueeze(0)
        self.normalization_std = torch.tensor(image_processor.image_std, device=adapter.device).reshape(-1, 1, 1).unsqueeze(0)

        adapter.model.eval()
        for param in adapter.model.parameters():
            param.requires_grad = False
        x_orig = adapter.image(sample.image)

        target = None
        if self.loss_type == "targeted":
            target = adapter.processor(text=sample.target, return_tensors="pt", padding=True).to(adapter.device)

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter)

        x_adv = image_pgd(loss_fn=objective,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=target,
                  random_start=self.random_start,
                  )

        # im.save_image_from_tensor_01(x_adv, self.output_dir, "x_adv.png")
        # im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png")

        return AttackResult(
            adversarial=x_adv, original=x_orig,
            metadata={"optimization_steps": self.steps},
        )
        
    def get_normalized_features(self, x: torch.Tensor, adapter: ModelAdapter, is_text = False):
        if is_text:
            features = adapter.model.get_text_features(**x).pooler_output
        else:
            x_new = (x - self.normalization_mean) / self.normalization_std
            features = adapter.model.get_image_features(x_new).pooler_output
        return features / features.norm(dim=-1)

    def loss_functions(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor|None, adapter: ModelAdapter):

        if self.loss_type == "untargeted":
            # Minimize the cosine similarity between what it should be
            assert x_orig is not None
            adapter.model.zero_grad()
            x_adv_features = self.get_normalized_features(x_adv, adapter)
            clean_features = self.get_normalized_features(x_orig, adapter, is_text=False)
            cosine_similarity = (x_adv_features * clean_features).sum(-1)
            loss = cosine_similarity.mean()
            # print(f"COSINE SIMILARITY LOSS: {loss}")
            loss = loss * -1
            loss.backward()
            return loss
        elif self.loss_type == "targeted":
            # Maximize the cosine similarity between x_adv and target
            assert target is not None
            adapter.model.zero_grad()
            x_adv_features = self.get_normalized_features(x_adv, adapter)
            clean_features = self.get_normalized_features(target, adapter, is_text=True)
            cosine_similarity = (x_adv_features * clean_features).sum(-1)
            loss = cosine_similarity.mean()
            # print(f"COSINE SIMILARITY LOSS: {loss}")
            loss = loss 
            loss.backward()
            return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")



