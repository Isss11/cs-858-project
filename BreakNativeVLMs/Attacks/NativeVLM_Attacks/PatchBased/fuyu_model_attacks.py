import torch
import numpy as np
import torch.nn.functional as F
import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from transformers import FuyuForCausalLM, FuyuProcessor

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@AttackRegistry.register("attack:pgd_fuyu_image")
class PGD_CLIP_Attack(BaseAttack):
    def __init__(
        self,
        model: FuyuForCausalLM,
        processor: FuyuProcessor,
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

        self.debug = True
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
        print("hello, this is a sample attack on Fuyu with PGD")

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        image = im.get_sample_image_raw(self.image_url)
        x_orig = im.resize_image(image, self.image_dim).unsqueeze(0)

        inputs = self.processor(text=self.text_prompt, images=image, return_tensors="pt").to(DEVICE)
        inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)
        self.saved_original_logits: torch.Tensor = self.model(**inputs, max_new_tokens=self.max_new_tokens).logits[:, -self.max_new_tokens:, :]

        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        self.saved_original_tokens: torch.Tensor = generation_output[:, -self.max_new_tokens:]

        self.saved_original_input_ids: torch.Tensor = inputs["input_ids"][:, -self.max_new_tokens:]

        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Original Generation (straight image): {generation_text}")

        inputs = self.processor(text=self.text_prompt, images=x_orig, return_tensors="pt", do_rescale=False).to(DEVICE)
        inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)
        generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        print(f"Original Generation (tensor version): {generation_text}")

        # 1. Determine the target text string
        if "targeted" in self.loss_type:
            target_str = self.target_response
        else:
            target_str = generation_text[0]

        # 2. Tokenize prompt and target separately to get exact token IDs
        prompt_ids = inputs["input_ids"]
        
        target_ids = self.processor.tokenizer(
            target_str, 
            return_tensors="pt", 
            add_special_tokens=False # Don't add BOS/EOS in the middle
        )["input_ids"].to(DEVICE)

        # 3. Concatenate them safely at the tensor level
        self.full_input_ids = torch.cat([prompt_ids, target_ids], dim=1)
        
        # 4. Save exact prompt length from the tensor shape
        self.prompt_len = prompt_ids.shape[1]

        # 5. Build labels: -100 for the prompt tokens, actual IDs for the target tokens
        self.labels = self.full_input_ids.clone().to(DEVICE)
        self.labels[:, :self.prompt_len] = -100

        x_adv = image_pgd(loss_fn=self.loss_functions,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  only_top_grads=0.2,)

        im.save_image_from_tensor_01(x_adv, self.output_dir, "x_adv.png")
        im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png")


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
            inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)

            model_output_logits = self.model(**inputs).logits[:, -self.max_new_tokens:, :]

            log_prob_adv = F.log_softmax(model_output_logits, dim=-1)
            prob_original  = F.softmax(self.saved_original_logits, dim=-1)

            generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
            print(f"Adversarial Generation: {generation_text}")

            loss = F.kl_div(log_prob_adv, prob_original, reduction='batchmean') # want to maximize this divergence
            loss.backward()
            print(f"KL Divergence LOSS: {loss}")
            return loss
        elif self.loss_type == "untargeted:pseudo_label":
            # DOES NOT WORK VERY WELL, NEED TO INVESTIGATE
            assert x_orig is not None
            self.model.zero_grad()

            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(DEVICE)
            inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)

            model_output_logits = self.model(**inputs, max_new_tokens=self.max_new_tokens).logits[:, -self.max_new_tokens:, :]

            generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
            print(f"Adversarial Generation: {generation_text}")

            loss = F.cross_entropy(model_output_logits.squeeze(0), self.saved_original_tokens.squeeze(0)) # want to maximize this divergence
            print(f"Cross Entropy LOSS: {loss}")
            loss.backward()
            return loss
        elif self.loss_type == "targeted":
            # Maximize the cosine similarity between x_adv and target
            #assert target is not None
            if self.debug:
                inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                        do_rescale=False).to(DEVICE)
                inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)
                #generation_output = self.model.generate(**inputs, max_new_tokens=200, use_shortcut=True)
                generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

                generation_text = self.processor.batch_decode(generation_output,
                                                            skip_special_tokens=True)
                print(f"X_adv Generation (with shortcut): {generation_text}")

            self.model.zero_grad()
            inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt",
                                    do_rescale=False).to(DEVICE)
            inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)
            inputs["input_ids"] = self.full_input_ids
            target_len = inputs["input_ids"].shape[1] - inputs["attention_mask"].shape[1]

            inputs["attention_mask"] = torch.cat(
                [
                    inputs["attention_mask"],
                    torch.ones(
                        (inputs["attention_mask"].shape[0], target_len),
                        dtype=inputs["attention_mask"].dtype,
                        device=inputs["attention_mask"].device,
                    ),
                ],
                dim=1,
            )

            model_output = self.model(**inputs, labels=self.labels)
            loss = -model_output.loss

            loss.backward()

            if self.init_attack:
                self.init_attack = False
                self.best_loss = loss.item()
                self.x_adv = x_adv.clone()
            else:
                if loss.item() > self.best_loss:
                    self.best_loss = loss.item()
                    self.x_adv = x_adv.clone()
            #self.x_adv = x_adv
            print(f"Model LOSS: {loss} (Best loss: {self.best_loss})")
            print("="*50)
            return loss

            # inputs = self.processor(text=self.text_prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(
            #     DEVICE)
            # inputs["image_patches"] = inputs["image_patches"].to(torch.bfloat16)

            # model_output_logits = self.model(**inputs, max_new_tokens=self.max_new_tokens).logits[
            #     :, -self.max_new_tokens:, :]

            # generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            # generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:],
            #                                               skip_special_tokens=True)
            # print(f"Adversarial Generation: {generation_text}")

            # loss = - F.cross_entropy(model_output_logits.squeeze(0),
            #                        self.saved_original_tokens.squeeze(0))  # want to maximize this divergence
            # print(f"Cross Entropy LOSS: {loss}")
            # loss.backward()
            # return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")

