import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import BatchFeature, LlavaProcessor

import BreakNativeVLMs.Images.getImage as im
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Attacks.baseAttack import AttackResult
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:pgd_llava_adapter_image")
class PGD_LlavaAdapter_Attack(BaseAttack):
    """Untargeted KL-divergence PGD attack for LoRA-adapted LLaVA 1.5."""

    def __init__(
        self,
        config: dict[str, object],
    ) -> None:
        super().__init__(config=config)
        self.eps: float = self.config.get("eps", 0.03)
        self.alpha: float = self.config.get("alpha", 0.008)
        self.steps: int = self.config.get("steps", 50)
        self.image_dim: int | None = self.config.get("image_dim", None)
        self.loss_type: str = self.config.get("loss_type", "untargeted:logit_divergence")

        # self.image_url: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
        # self.image_dim: int | None = None
        # self.loss_type: str = "untargeted:logit_divergence"
        # self.text_prompt: str = "What is in this image?"
        # self.max_new_tokens: int = 30

        if self.loss_type != "untargeted:logit_divergence":
            raise ValueError(
                "The LLaVA adapter PGD attack supports only "
                "loss_type='untargeted:logit_divergence'."
            )

    # def _format_prompt(self, text_prompt: str) -> str:
    #     return f"USER: <image>\n{text_prompt}\nASSISTANT:"

    # def _process_inputs(self, text: str, image: torch.Tensor, adapter: ModelAdapter) -> BatchFeature:
    #     inputs = adapter.processor(
    #         text=text,
    #         images=image,
    #         return_tensors="pt",
    #         do_rescale=False,
    #     ).to(adapter.device)
    #     model_dtype = next(adapter.model.parameters()).dtype
    #     inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_dtype)
    #     return inputs

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict[str, object]) -> AttackResult:
        adapter.model.eval()
        adapter.model.requires_grad_(False)

        image = adapter.raw_image(sample.image)
        x_orig = adapter.image(image, self.image_dim)
        # prompt_inputs = self._process_inputs(self._format_prompt(sample.prompt), x_orig, adapter)

        # generation_output = adapter.model.generate(
        #     **prompt_inputs,
        #     max_new_tokens=generation_config["max_new_tokens"],
        # )
        # prompt_length = prompt_inputs["input_ids"].shape[-1]
        # response_tokens = generation_output[:, prompt_length:]
        # original_response = adapter.processor.batch_decode(
        #     response_tokens,
        #     skip_special_tokens=True,
        #     clean_up_tokenization_spaces=False,
        # )[0].strip()
        original_response = adapter.predict(sample, x_orig, generation_config)
        if not original_response:
            raise RuntimeError("LLaVA generated an empty reference response.")
        self.original_response: str = original_response
        print(f"Original response: {original_response}")

        with torch.no_grad():
            self.saved_original_logits = self._teacher_forced_response_logits(
                x_orig,
                original_response,
            )

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter, sample, generation_config)

        x_adv = image_pgd(
            loss_fn=objective,
            x=x_orig,
            eps=self.eps,
            alpha=self.alpha,
            steps=self.steps,
        )

        # adversarial_response = self._generate_response(x_adv)
        # print(f"Adversarial response: {adversarial_response}")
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
        target: object,
        x_orig: torch.Tensor | None,
        adapter: ModelAdapter,
        sample: Sample,
        generation_config: dict[str, object], 
    ) -> torch.Tensor:
        del target  # The shared PGD helper passes an optional target, unused here.
        if x_orig is None:
            raise ValueError("The original image is required for this attack.")

        adapter.model.zero_grad()
        model_output_logits = adapter._teacher_forced_response_logits(
            x_adv,
            self.original_response,
            adapter,
            sample.prompt,
        )
        adversarial_log_probs = F.log_softmax(model_output_logits, dim=-1)
        original_probs = F.softmax(adapter.saved_original_logits, dim=-1)
        loss = F.kl_div(
            adversarial_log_probs,
            original_probs,
            reduction="batchmean",
        )
        adversarial_response = adapter.predict(sample, x_adv, generation_config)
        print(f"Adversarial response: {adversarial_response}")
        print(f"KL divergence loss: {loss}")
        loss.backward()
        return loss

    def _teacher_forced_response_logits(
        self,
        image: torch.Tensor,
        response: str,
        adapter: ModelAdapter,
        prompt: str,
    ) -> torch.Tensor:
        prompt = self._format_prompt(prompt)
        complete_text = f"{prompt} {response}"
        inputs = self._process_inputs(complete_text, image, adapter)

        tokenizer = adapter.processor.tokenizer
        prefix_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids
        complete_ids = tokenizer(
            complete_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids
        response_token_count = complete_ids.shape[-1] - prefix_ids.shape[-1]
        response_start = inputs["input_ids"].shape[-1] - response_token_count
        if response_token_count <= 0 or response_start <= 0:
            raise RuntimeError("Could not determine the response-token span.")

        logits = adapter.model(**inputs).logits
        # Causal-LM position t predicts token t+1.
        response_logits = logits[:, response_start - 1 : -1, :]
        if response_logits.shape[1] != response_token_count:
            raise RuntimeError(
                "Response logits and response tokens have different lengths."
            )
        return response_logits

    # def _generate_response(self, image: torch.Tensor, adapter: ModelAdapter, prompt: str, generation_config: dict[str, object]) -> str:
    #     inputs = self._process_inputs(self._format_prompt(prompt), image, adapter)
    #     generation_output = adapter.model.generate(
    #         **inputs,
    #         max_new_tokens=generation_config["max_new_tokens"],
    #     )
    #     prompt_length = inputs["input_ids"].shape[-1]
    #     generated_tokens = generation_output[:, prompt_length:]
    #     return adapter.processor.batch_decode(
    #         generated_tokens,
    #         skip_special_tokens=True,
    #         clean_up_tokenization_spaces=False,
    #     )[0].strip()

    # def _process_inputs(self, text: str, image: torch.Tensor) -> BatchFeature:
    #     inputs = self.processor(
    #         text=text,
    #         images=image,
    #         return_tensors="pt",
    #         do_rescale=False,
    #     ).to(DEVICE)
    #     model_dtype = next(self.model.parameters()).dtype
    #     inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_dtype)
    #     return inputs
