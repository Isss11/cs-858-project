import torch
import torch.nn.functional as F

from BreakNativeVLMs.Attacks.baseAttack import BaseAttack, AttackResult
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample

@AttackRegistry.register("attack:pgd_fuyu_image")
class PGD_CLIP_Attack(BaseAttack):
    def __init__(
        self,
        config: dict[str, object]
    ) -> None:
        super().__init__(config=config)
        #default values
        self.eps: float = self.config.get("eps", 0.03)
        self.alpha: float = self.config.get("alpha", 0.008)
        self.steps: int = self.config.get("steps", 10)
        self.random_start: bool = self.config.get("random_start", True)
        self.image_dim: int | None = self.config.get("image_dim", None)
        self.loss_type: str = self.config.get("loss_type", "untargeted:pseudo_label")
        # self.random_start: bool = True
        # self.image_url: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
        # self.image_dim: int | None = None
        # self.loss_type: str = "untargeted"
        # self.target_response: str = "A masked zebra and a dog lying on a couch"
        # self.text_prompt: str = "What is in the image?"
        # self.max_new_tokens: int = 7

        # self.normalization_mean = torch.tensor(self.processor.image_processor.image_mean).reshape(-1, 1, 1).unsqueeze(0)
        # self.normalization_std = torch.tensor(self.processor.image_processor.image_std).reshape(-1, 1, 1).unsqueeze(0)

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict[str, object]) -> AttackResult:
        '''
        inputs = processor(text=text_prompt, images=image, return_tensors="pt").to("cuda:0")

        # autoregressively generate text
        generation_output = model.generate(**inputs, max_new_tokens=7)
        generation_text = processor.batch_decode(generation_output[:, -7:], skip_special_tokens=True)
        assert generation_text == ['A blue bus parked on the side of a road.']

        Returns a description of the adversarial response (i.e. description of the pertubed image).
        '''
        # print("Hello, this is a sample attack on Fuyu with PGD")
        assert "max_new_tokens" in generation_config, "generation_config must contain max_new_tokens"

        adapter.model.eval()
        for param in adapter.model.parameters():
            param.requires_grad = False
        image = adapter.raw_image(sample.image)
        x_orig = adapter.image(image, self.image_dim)

        inputs = adapter.processor(text=sample.prompt, images=image, return_tensors="pt").to(adapter.device)
        inputs["image_patches"] = inputs["image_patches"].to(dtype=next(adapter.model.parameters()).dtype)
        self.saved_original_logits: torch.Tensor = adapter.model(**inputs, max_new_tokens=generation_config["max_new_tokens"]).logits[:, -generation_config["max_new_tokens"]:, :]

        generation_output = adapter.model.generate(**inputs, max_new_tokens=generation_config["max_new_tokens"])
        self.saved_original_tokens: torch.Tensor = generation_output[:, -generation_config["max_new_tokens"]:]

        # self.saved_original_input_ids: torch.Tensor = inputs["input_ids"][:, -self.max_new_tokens:]

        # generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        # print(f"Original Generation (straight image): {generation_text}")

        # inputs = self.processor(text=self.text_prompt, images=x_orig, return_tensors="pt", do_rescale=False).to(DEVICE)
        # inputs["image_patches"] = inputs["image_patches"].to(dtype=next(adapter.model.parameters()).dtype)
        # generation_output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        # generation_text = self.processor.batch_decode(generation_output[:, -self.max_new_tokens:], skip_special_tokens=True)
        # print(f"Original Generation (tensor version): {generation_text}")

        target = None
        if self.loss_type == "targeted":
            assert sample.target is not None, "Targeted attack requires a target response"
            tokenizer = adapter.processor.tokenizer
            target = tokenizer(sample.target, add_special_tokens=False, return_tensors="pt").input_ids.to(adapter.device)[:, -generation_config["max_new_tokens"]:]

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter, sample, generation_config)

        x_adv = image_pgd(loss_fn=objective,
                  x=x_orig,
                  eps=self.eps,
                  alpha=self.alpha,
                  steps=self.steps,
                  target=target)

        # im.save_image_from_tensor_01(x_adv, self.output_dir, "x_adv.png")
        # im.save_image_from_tensor_01(x_orig, self.output_dir, "x_orig.png")

        return AttackResult(
            adversarial=x_adv, 
            original=x_orig, 
            metadata={"optimization_steps": self.steps}
        )


    def loss_functions(
        self,
        x_adv: torch.Tensor,
        target: torch.Tensor | None,
        x_orig: torch.Tensor | None,
        adapter: ModelAdapter,
        sample: Sample,
        generation_config: dict[str, object],
    ) -> torch.Tensor:

        if self.loss_type == "untargeted:logit_divergence":
            # Minimize the cosine similarity between what it should be
            assert x_orig is not None
            adapter.model.zero_grad()

            inputs = adapter.processor(text=sample.prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(adapter.device)
            inputs["image_patches"] = inputs["image_patches"].to(dtype=next(adapter.model.parameters()).dtype)

            model_output_logits = adapter.model(**inputs).logits[:, -generation_config["max_new_tokens"]:, :]

            log_prob_adv = F.log_softmax(model_output_logits, dim=-1)
            prob_original  = F.softmax(adapter.saved_original_logits, dim=-1)

            # self._print_adversarial_generation(inputs)

            loss = F.kl_div(log_prob_adv, prob_original, reduction='batchmean') # want to maximize this divergence
            loss.backward()
            # print(f"KL Divergence LOSS: {loss}")
            return loss
        elif self.loss_type == "untargeted:pseudo_label":
            # DOES NOT WORK VERY WELL, NEED TO INVESTIGATE
            assert x_orig is not None
            adapter.model.zero_grad()

            inputs = adapter.processor(text=sample.prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(adapter.device)
            inputs["image_patches"] = inputs["image_patches"].to(dtype=next(adapter.model.parameters()).dtype)

            model_output_logits = adapter.model(**inputs, max_new_tokens=generation_config["max_new_tokens"]).logits[:, -generation_config["max_new_tokens"]:, :]

            # self._print_adversarial_generation(inputs)

            loss = F.cross_entropy(model_output_logits.squeeze(0), self.saved_original_tokens.squeeze(0)) # want to maximize this divergence
            print(f"Cross Entropy LOSS: {loss}")
            loss.backward()
            return loss
        elif self.loss_type == "targeted":
            # Maximize the cosine similarity between x_adv and target
            assert target is not None
            adapter.model.zero_grad()

            inputs = adapter.processor(text=sample.prompt, images=x_adv, return_tensors="pt", do_rescale=False).to(
                adapter.device)
            inputs["image_patches"] = inputs["image_patches"].to(dtype=next(adapter.model.parameters()).dtype)

            model_output_logits = adapter.model(**inputs, max_new_tokens=generation_config["max_new_tokens"]).logits[
                :, -generation_config["max_new_tokens"]:, :]

            # self._print_adversarial_generation(inputs)

            loss = - F.cross_entropy(model_output_logits.squeeze(0),
                                   self.saved_original_tokens.squeeze(0))  # want to maximize this divergence
            print(f"Cross Entropy LOSS: {loss}")
            loss.backward()
            return loss
        else:
            raise ValueError("ERROR: loss_type given not recognized")

    def _print_adversarial_generation(self, inputs) -> None:
        generation_output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
        )
        generation_text = self.processor.batch_decode(
            generation_output[:, -self.max_new_tokens :],
            skip_special_tokens=True,
        )
        print(f"Adversarial Generation: {generation_text}")

