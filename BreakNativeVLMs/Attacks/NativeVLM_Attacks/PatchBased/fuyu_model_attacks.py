import torch
import torch.nn.functional as F

from BreakNativeVLMs.Attacks.baseAttack import BaseAttack, AttackResult
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:pgd_fuyu_image")
class PGD_CLIP_Attack(BaseAttack):
    def __init__(self, config: dict[str, object]) -> None:
        super().__init__(config=config)
        self.eps = self.config.get("eps", 0.03)
        self.alpha = self.config.get("alpha", 0.008)
        self.steps = self.config.get("steps", 10)
        self.random_start = self.config.get("random_start", True)
        self.image_dim = self.config.get("image_dim", None)
        self.loss_type = self.config.get("loss_type", "untargeted:pseudo_label")
        if self.loss_type not in {"targeted", "untargeted:pseudo_label", "untargeted:logit_divergence"}:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        """Optimize image pixels against a fixed response or clean distribution."""
        adapter.model.eval()
        for param in adapter.model.parameters():
            param.requires_grad = False
        x_orig = adapter.image(sample.image, self.image_dim).detach()
        target = None
        with torch.no_grad():
            if self.loss_type == "targeted":
                if not sample.target:
                    raise ValueError("Targeted attack requires a nonempty target response.")
                target = adapter.processor.tokenizer(
                    sample.target, add_special_tokens=False, return_tensors="pt"
                ).input_ids.to(adapter.device)
            else:
                inputs = adapter.inputs(sample.prompt, x_orig)
                if self.loss_type == "untargeted:pseudo_label":
                    output = adapter.model.generate(**inputs, **generation_config)
                    if hasattr(output, "sequences"):
                        output = output.sequences
                    self.saved_original_tokens = output[:, inputs["input_ids"].shape[1]:].detach()
                else:
                    self.saved_original_logits = adapter.model(**inputs, use_cache=False).logits.detach()

        def objective(image, target, clean):
            return self.loss_functions(image, target, clean, adapter, sample, generation_config)

        x_adv = image_pgd(
            loss_fn=objective, x=x_orig, eps=self.eps, alpha=self.alpha,
            steps=self.steps, target=target, random_start=self.random_start,
        )
        return AttackResult(
            adversarial=x_adv, original=x_orig,
            metadata={"optimization_steps": self.steps},
        )

    @staticmethod
    def response_loss(adapter: ModelAdapter, inputs: dict, response: torch.Tensor) -> torch.Tensor:
        """Teacher-force a response, scoring only its shifted next-token labels."""
        if response.shape[1] == 0:
            raise ValueError("Cannot score an empty response.")
        inputs = dict(inputs)
        prompt_ids = inputs["input_ids"]
        inputs["input_ids"] = torch.cat((prompt_ids, response), dim=1)
        # Text continuation has no image patches and no image token types.
        for key, fill in (("attention_mask", 1), ("token_type_ids", 0),
                          ("mm_token_type_ids", 0), ("image_patches_indices", -1)):
            if key in inputs:
                extension = torch.full_like(response, fill, dtype=inputs[key].dtype)
                inputs[key] = torch.cat((inputs[key], extension), dim=1)
        # Let the model derive positions for the extended sequence.
        inputs.pop("position_ids", None)
        labels = torch.cat((torch.full_like(prompt_ids, -100), response), dim=1)
        # Fuyu's causal-LM loss shifts labels internally: the last prompt token
        # predicts response[0], and each response prefix predicts its next token.
        return adapter.model(**inputs, labels=labels, use_cache=False).loss

    def loss_functions(self, x_adv, target, x_orig, adapter, sample, generation_config):
        inputs = adapter.inputs(sample.prompt, x_adv)
        if self.loss_type == "untargeted:logit_divergence":
            logits = adapter.model(**inputs, use_cache=False).logits
            loss = F.kl_div(
                F.log_softmax(logits.float(), dim=-1),
                F.softmax(self.saved_original_logits.float(), dim=-1),
                reduction="batchmean",
            )
        else:
            response = target if self.loss_type == "targeted" else self.saved_original_tokens
            loss = self.response_loss(adapter, inputs, response)
            # image_pgd performs ascent; targeted attacks minimize response CE.
            if self.loss_type == "targeted":
                loss = -loss
        print(f"{self.loss_type} objective: {loss.item()}")
        loss.backward()
        return loss
