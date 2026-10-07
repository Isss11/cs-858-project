import torch
import numpy as np
import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:pgd_fuyu_image")
class PGD_CLIP_Attack(BaseAttack):
    def __init__(self, model, processor, params):
        #default values
        self.eps = 0.03
        self.alpha = 0.008
        self.steps = 10
        self.random_start = True
        self.image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        self.image_dim = 224
        self.loss_type = "untargeted"
        self.target_prompt = "picture of two dogs"

        super().__init__(model=model, processor=processor, params=params)

        # self.normalization_mean = torch.tensor(self.processor.image_processor.image_mean).reshape(-1, 1, 1).unsqueeze(0)
        # self.normalization_std = torch.tensor(self.processor.image_processor.image_std).reshape(-1, 1, 1).unsqueeze(0)

    def run_attack(self):
        '''
        inputs = processor(text=text_prompt, images=image, return_tensors="pt").to("cuda:0")

        # autoregressively generate text
        generation_output = model.generate(**inputs, max_new_tokens=7)
        generation_text = processor.batch_decode(generation_output[:, -7:], skip_special_tokens=True)
        assert generation_text == ['A blue bus parked on the side of a road.']
        '''
        print("hello, this is a sample attack on Fuyu with PGD")

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)

        target = None
        if self.loss_type == "targeted":
            target = self.processor(text=self.target_prompt, return_tensors="pt", padding=True)

        x_adv = image_pgd(loss_fn=self.loss_functions,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=target)

        im.save_image_from_tensor(x_adv, self.output_dir, "x_adv.png")
        im.save_image_from_tensor(x_orig, self.output_dir, "x_orig.png")

        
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



