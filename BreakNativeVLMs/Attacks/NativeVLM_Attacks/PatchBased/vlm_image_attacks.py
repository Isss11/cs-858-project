import torch
import torch.nn.functional as F

from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample

LOSS_TYPES = {"targeted", "untargeted:pseudo_label", "untargeted:logit_divergence"}


@AttackRegistry.register("attack:pgd_vlm_image")
class PGD_VLM_Image_Attack(BaseAttack):
    """Image PGD for generative VLM adapters whose `inputs(prompt, image)` returns model-ready inputs."""

    def __init__(self, config: dict[str, object]) -> None:
        super().__init__(config=config)
        self.eps = self.config.get("eps", 0.03)
        self.alpha = self.config.get("alpha", 0.008)
        self.steps = self.config.get("steps", 10)
        self.random_start = self.config.get("random_start", True)
        self.image_dim = self.config.get("image_dim", None)
        self.loss_type = self.config.get("loss_type", "untargeted:pseudo_label")
        self.only_top_grads = self.config.get("only_top_grads", 0.2)
        self.return_best_image = self.config.get("return_best_image", False)
        if self.return_best_image:
            self.best_loss = 100000000
            self.best_x_adv = None
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        """Optimize image pixels against a fixed response: the target, or the clean generation."""
        adapter.model.eval()
        for param in adapter.model.parameters():
            param.requires_grad = False
        x_orig = self.prepare_image(sample.image, adapter)
        response = self.loss_target(sample, adapter, x_orig, generation_config)

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter, sample)

        if self.return_best_image:
            # Reset per sample so a previous sample's best image is never returned.
            self.best_loss = 100000000
            self.best_x_adv = None
        losses = []
        x_adv = image_pgd(
            loss_fn=objective, x=x_orig, eps=self.eps, alpha=self.alpha,
            steps=self.steps, target=response, random_start=self.random_start,
            only_top_grads=self.only_top_grads, losses=losses,
        )
        return AttackResult(
            adversarial=x_adv if not self.return_best_image else self.best_x_adv, original=x_orig,
            metadata={
                "optimization_steps": self.steps,
                "loss_type": self.loss_type,
                "start_loss": losses[0],
                "end_loss": self.best_loss if self.return_best_image else losses[-1],
            },
        )

    @staticmethod
    def extend_with_response(inputs: dict, response: torch.Tensor) -> dict:
        """Append response tokens after the prompt for teacher forcing."""
        if response.shape[1] == 0:
            raise ValueError("Cannot score an empty response.")
        inputs = dict(inputs)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], response), dim=1)
        # Text continuation has no image patches and no image token types.
        for key, fill in (("attention_mask", 1), ("token_type_ids", 0),
                          ("mm_token_type_ids", 0), ("image_patches_indices", -1)):
            if key in inputs:
                extension = torch.full_like(response, fill, dtype=inputs[key].dtype)
                inputs[key] = torch.cat((inputs[key], extension), dim=1)
        # Let the model derive positions for the extended sequence.
        inputs.pop("position_ids", None)
        return inputs

    @classmethod
    def response_loss(cls, adapter: ModelAdapter, inputs: dict, response: torch.Tensor) -> torch.Tensor:
        """Teacher-forced cross-entropy of the response tokens only."""
        prompt_ids = inputs["input_ids"]
        labels = torch.cat((torch.full_like(prompt_ids, -100), response), dim=1)
        # The causal-LM loss shifts labels internally: the last prompt token
        # predicts response[0], and each response prefix predicts its next token.
        # generation_output = adapter.model.generate_with_shortcut(**inputs, shortcut_type="mlp", max_new_tokens=256)

        # generation_text = adapter.processor.batch_decode(generation_output,
        #                                             skip_special_tokens=True)
        # print(f"X_adv Generation (with shortcut): {generation_text}")
        if "tokenizer_training" in adapter.config:
            # Only materialize logits for the positions that predict response tokens (last prompt
            # token onward): full-sequence logits (~1k image tokens x 65k vocab) are a large share
            # of Chameleon's PGD memory. Labels are cut to match; the loss is unchanged.
            keep = response.shape[1] + 1
            return adapter.model(**cls.extend_with_response(inputs, response), labels=labels[:, -keep:],
                                 logits_to_keep=keep, use_shortcut=True, use_cache=False).loss
        return adapter.model(**cls.extend_with_response(inputs, response), labels=labels, use_cache=False).loss

    @classmethod
    def response_logits(cls, adapter: ModelAdapter, inputs: dict, response: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits at the positions that predict each response token."""
        prompt_length = inputs["input_ids"].shape[1]
        logits = adapter.model(**cls.extend_with_response(inputs, response), use_cache=False).logits
        return logits[:, prompt_length - 1:-1, :]

    def prepare_image(self, source, adapter: ModelAdapter) -> torch.Tensor:
        return adapter.image(source, self.image_dim).detach()

    @torch.no_grad()
    def loss_target(self, sample: Sample, adapter: ModelAdapter, x_orig: torch.Tensor, generation_config: dict) -> torch.Tensor:
        """The fixed response tokens: the target, or the model's own clean generation (pseudo label).

        For logit_divergence this also stores the clean logits on ``self.saved_original_logits``,
        so the attack object must not be shared across concurrent samples.
        """
        if self.loss_type == "targeted":
            if not sample.target:
                raise ValueError("Targeted attack requires a nonempty target response.")
            return adapter.processor.tokenizer(
                sample.target, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(adapter.device)
        inputs = adapter.inputs(sample.prompt, x_orig)
        output = adapter.model.generate(**inputs, **generation_config)
        if hasattr(output, "sequences"):
            output = output.sequences
        response = output[:, inputs["input_ids"].shape[1]:].detach()
        if self.loss_type == "untargeted:logit_divergence":
            self.saved_original_logits = self.response_logits(adapter, inputs, response).detach()
        return response

    def compute_loss(self, x_adv, response, x_orig, adapter, sample) -> torch.Tensor:
        inputs = adapter.inputs(sample.prompt, x_adv)
        if self.loss_type == "untargeted:logit_divergence":
            logits = self.response_logits(adapter, inputs, response)
            return F.kl_div(
                F.log_softmax(logits.float(), dim=-1),
                F.softmax(self.saved_original_logits.float(), dim=-1),
                reduction="batchmean",
            )
        loss = self.response_loss(adapter, inputs, response)
        # image_pgd performs ascent; targeted attacks minimize response CE.
        return -loss if self.loss_type == "targeted" else loss

    def loss_functions(self, x_adv, response, x_orig, adapter, sample):
        loss = self.compute_loss(x_adv, response, x_orig, adapter, sample)
        if self.return_best_image:
            if self.best_x_adv is None:
                self.best_loss = loss.item()
                self.best_x_adv = x_adv.clone()
            else:
                if loss.item() > self.best_loss:
                    self.best_loss = loss.item()
                    self.best_x_adv = x_adv.clone()
        print(f"{self.loss_type} objective: {loss.item()}")

        loss.backward()

        return loss
