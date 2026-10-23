from pathlib import Path

import torch
import numpy as np
import torch.nn.functional as F
import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from transformers import AutoProcessor, ChameleonForConditionalGeneration, ChameleonModel

from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.chameleon_wrapper_class import ChameleonModelWrapper, ChameleonForConditionalGenerationWrapper
from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.train_shortcut import TrainTokenizer
DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:chameleon_tokenizer_shortcut")
class Tokenizer_Shortcut_Attack(BaseAttack):
    def __init__(
        self,
        model: ChameleonModel | ChameleonForConditionalGeneration,
        processor: AutoProcessor,
        params: dict[str, object],
    ) -> None:
        #default values
        self.eps: float = 0.03
        self.alpha: float = 0.008
        self.steps: int = 10
        self.random_start: bool = True
        self.image_url: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
        self.image_dim: int | None = None
        self.loss_type: str = "untargeted"
        self.target_response: str = "A masked zebra and a dog lying on a couch"
        self.text_prompt: str = "What is in the image?"
        self.max_new_tokens: int = 7

        self.tokenizer_training: dict = {
            "batch_size": 64,
            "num_epochs": 1,
            "lr": 0.0007,
            "datasets": ["pufanyi/MIMICIT", "CGD_Images"],
            "model_id": "facebook/chameleon-7b",
            "shortcut_type": "mlp",
            "loss_type": "cosine_similarity",
        }

        self.init_attack = True

        super().__init__(model=model, processor=processor, params=params)

        # self.normalization_mean = torch.tensor(self.processor.image_processor.image_mean).reshape(-1, 1, 1).unsqueeze(0)
        # self.normalization_std = torch.tensor(self.processor.image_processor.image_std).reshape(-1, 1, 1).unsqueeze(0)

    def run_attack(self) -> None:
        '''
        inputs = processor(text=text_prompt, images=image, return_tensors="pt").to("cuda:0")

        # autoregressively generate text
        generation_output = model.generate(**inputs, max_new_tokens=7)
        generation_text = processor.batch_decode(generation_output[:, -7:], skip_special_tokens=True)
        assert generation_text == ['A blue bus parked on the side of a road.']
        '''
        print("Chameleon Attack Based on: https://arxiv.org/pdf/2410.03489")

        # self.model.eval()
        # for param in self.model.parameters():
        #     param.requires_grad = False

        # train tokenizer model
        train_tokenizer = TrainTokenizer(config=self.tokenizer_training)
        self.shortcut_model_path = train_tokenizer.train(output_dir=Path(self.output_dir / "tokenizer"), train_anyway=False)

        self.model = ChameleonForConditionalGenerationWrapper.from_pretrained(self.tokenizer_training["model_id"],
                                                           shortcut_type=self.tokenizer_training["shortcut_type"],
                                                           shortcut_model_path=self.shortcut_model_path).to(DEVICE)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)

        self.processor = AutoProcessor.from_pretrained(self.tokenizer_training["model_id"])

        # Ignore will update after...
        inputs = self.processor(text=self.text_prompt, images=image, return_tensors="pt").to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        self.saved_original_logits = self.model(**inputs).logits[:, -self.max_new_tokens:, :]

        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        self.saved_original_tokens = generation_output[:, -self.max_new_tokens:]

        self.saved_original_input_ids = inputs["input_ids"]
        self.prompt_len = self.saved_original_input_ids.shape[1]
        self.saved_clean_output = generation_output
        self.saved_clean_output[:, :self.prompt_len] = -100



        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Original Generation Without Shortcut (straight image): {generation_text}")
        self.saved_generation_text = self.text_prompt + " " + generation_text[0]

        if self.loss_type == "targeted:model_loss":
            self.saved_generation_text = self.text_prompt + " " + self.target_response
        generation_output = self.processor(text=self.saved_generation_text, images=x_orig, return_tensors="pt").to(DEVICE)
        self.labels = generation_output["input_ids"]
        self.labels[:, :self.prompt_len] = -100


        inputs = self.processor(text=self.text_prompt, images=x_orig, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Original Generation Without Shortcut (tensor version): {generation_text}")


        x_adv = image_pgd(loss_fn=self.loss_functions,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=None)

        inputs = self.processor(text=self.text_prompt, images=self.x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, use_shortcut=True)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Final Adv Output (on shortcut): {generation_text}")

        # Check on clean model (no shortcut)
        del self.model

        self.model = ChameleonForConditionalGeneration.from_pretrained(self.tokenizer_training["model_id"]).to(DEVICE)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        inputs = self.processor(text=self.text_prompt, images=self.x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:],
                                                      skip_special_tokens=True)
        print(f"Test on CLEAN Model (tensor version): {generation_text}")
        print(f"Original Text Generation or TARGET (if targeted): {self.saved_generation_text}")


        perturbation = (torch.rand_like(x_orig) * 2 - 1) * self.eps
        random_test = torch.clip(x_orig + perturbation, 0, 1)
        inputs = self.processor(text=self.text_prompt, images=random_test, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:],
                                                      skip_special_tokens=True)
        print(f"Test on CLEAN Model (random-perturbation): {generation_text}")
        

        im.save_image_from_tensor_01(self.x_adv, self.output_dir, "x_adv.png" if self.image_dim is None else f"x_adv_{self.image_dim}.png")
        im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png" if self.image_dim is None else f"x_orig_{self.image_dim}.png")


    def loss_functions(
        self,
        x_adv: torch.Tensor,
        target: torch.Tensor | None,
        x_orig: torch.Tensor | None,
    ) -> torch.Tensor:

        if self.loss_type == "untargeted:logit_divergence":
            # Minimize the cosine similarity between what it should be
            assert x_orig is not None
            self.model.zero_grad()

            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            model_output_logits, vq_embeds, shortcut_embedding = self.model(**inputs, use_shortcut=True, output_vqembeds=True)
            model_output_logits = model_output_logits.logits[:, -self.max_new_tokens:, :]

            log_prob_adv = F.log_softmax(model_output_logits, dim=-1)
            prob_original  = F.softmax(self.saved_original_logits, dim=-1)

            loss = F.kl_div(log_prob_adv, prob_original, reduction='batchmean') # want to maximize this divergence
            loss.retain_grad()
            loss.backward()
            print(f"KL Divergence LOSS: {loss}")

            generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
            print(f"Adversarial Generation: {generation_text}")
            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss
                self.x_adv = x_adv
            else:
                if loss > self.best_loss:
                    self.best_loss = loss
                    self.x_adv = x_adv
            return loss
        elif self.loss_type == "untargeted:model_loss":
            self.model.zero_grad()

            inputs = self.processor(text=self.saved_generation_text, images=x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            model_output_logits, vq_embeds, shortcut_embedding = self.model(**inputs, use_shortcut=True, output_vqembeds=True, labels=self.labels)
            loss = model_output_logits.loss
            loss.backward()

            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss
                self.x_adv = x_adv
            else:
                if loss > self.best_loss:
                    self.best_loss = loss
                    self.x_adv = x_adv
            print(f"Model LOSS: {loss} (Best loss: {self.best_loss})")
            return loss
        elif self.loss_type == "targeted:model_loss":
            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                    do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:],
                                                          skip_special_tokens=True)
            print(f"X_adv Generation: {generation_text}")


            self.model.zero_grad()

            inputs = self.processor(text=self.saved_generation_text, images=x_adv, return_tensors="pt",
                                    do_rescale=False).to(DEVICE)
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            model_output_logits, vq_embeds, shortcut_embedding = self.model(**inputs, use_shortcut=True,
                                                                            output_vqembeds=True, labels=self.labels)
            loss = -1 * model_output_logits.loss
            loss.backward()

            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss
                self.x_adv = x_adv
            else:
                if loss > self.best_loss:
                    self.best_loss = loss
                    self.x_adv = x_adv
            #self.x_adv = x_adv
            print(f"Model LOSS: {loss} (Best loss: {self.best_loss})")
            return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")
