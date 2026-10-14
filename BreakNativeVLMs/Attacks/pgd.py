import json
from pathlib import Path

import torch
from PIL import Image

from BreakNativeVLMs.Attacks.baseAttack import BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry


@AttackRegistry.register("attack:pgd")
class PGDAttack(BaseAttack):
    def __init__(self, model, processor, params):
        super().__init__(model=model, processor=processor, params=params)

        self.image_path = Path(self.image_path)
        self.output_dir = Path(self.output_dir)
        self.target_answer = self.target_answer.strip()
        self.prompt = self.prompt.strip()
        self.epsilon = float(getattr(self, "epsilon", 8))
        self.alpha = float(getattr(self, "alpha", 2))
        self.steps = int(getattr(self, "steps", 40))
        self.seed = int(getattr(self, "seed", 0))

        if not self.image_path.is_file():
            raise FileNotFoundError(f"Image not found: {self.image_path}")
        if not self.target_answer:
            raise ValueError("target_answer must not be empty")
        if not 0 < self.epsilon <= 255:
            raise ValueError("epsilon must be in the range (0, 255]")
        if not 0 < self.alpha <= self.epsilon:
            raise ValueError("alpha must be in the range (0, epsilon]")
        if self.steps <= 0:
            raise ValueError("steps must be positive")

    def run_attack(self):
        device = self.model.device
        image = Image.open(self.image_path).convert("RGB")
        prompt = f"USER: <image>\n{self.prompt}\nAnswer: ASSISTANT:"
        inputs = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )
        inputs = {name: value.to(device) for name, value in inputs.items()}

        pixel_values = inputs["pixel_values"]
        if pixel_values.shape[0] != 1:
            raise ValueError("PGD currently supports one image at a time")

        image_processor = self.processor.image_processor
        mean = torch.tensor(
            image_processor.image_mean,
            device=device,
            dtype=pixel_values.dtype,
        ).view(1, -1, 1, 1)
        std = torch.tensor(
            image_processor.image_std,
            device=device,
            dtype=pixel_values.dtype,
        ).view(1, -1, 1, 1)
        epsilon = (self.epsilon / 255) / std
        alpha = (self.alpha / 255) / std
        lower_bound = (0 - mean) / std
        upper_bound = (1 - mean) / std

        target_ids = self.processor.tokenizer(
            f" {self.target_answer}",
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.to(device)
        eos_token_id = self.processor.tokenizer.eos_token_id
        if target_ids.numel() == 0 or eos_token_id is None:
            raise ValueError("The tokenizer must encode the target and provide an EOS token")

        input_ids = inputs["input_ids"]
        target_sequence = torch.cat(
            (
                target_ids,
                torch.tensor([[eos_token_id]], device=device, dtype=target_ids.dtype),
            ),
            dim=1,
        )
        labels = torch.full(
            (1, input_ids.shape[1] + target_sequence.shape[1]),
            -100,
            device=device,
            dtype=input_ids.dtype,
        )
        labels[:, input_ids.shape[1] :] = target_sequence
        attack_inputs = dict(inputs)
        attack_inputs["input_ids"] = torch.cat((input_ids, target_sequence), dim=1)
        if "attention_mask" in inputs:
            target_mask = torch.ones_like(target_sequence)
            attack_inputs["attention_mask"] = torch.cat(
                (inputs["attention_mask"], target_mask),
                dim=1,
            )
        attack_inputs["labels"] = labels

        self.model.eval()
        self.model.config.use_cache = False
        baseline_prediction = self._generate_prediction(inputs, input_ids.shape[1])

        generator = torch.Generator(device=device).manual_seed(self.seed)
        original = pixel_values.detach()
        candidate = original + torch.empty_like(original).uniform_(
            -1, 1, generator=generator
        ) * epsilon
        candidate = torch.maximum(
            torch.minimum(candidate, original + epsilon),
            original - epsilon,
        )
        candidate = torch.maximum(torch.minimum(candidate, upper_bound), lower_bound)

        best_pixels = candidate.detach().clone()
        best_loss = float("inf")
        for step in range(self.steps):
            current = candidate.detach().requires_grad_(True)
            attack_inputs["pixel_values"] = current
            output = self.model(**attack_inputs)
            loss = output.loss
            if loss is None:
                raise RuntimeError("The model did not return a loss for the target answer")

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_pixels = current.detach().clone()

            gradient = torch.autograd.grad(loss, current)[0]
            candidate = current.detach() - alpha * gradient.sign()
            candidate = torch.maximum(
                torch.minimum(candidate, original + epsilon),
                original - epsilon,
            )
            candidate = torch.maximum(
                torch.minimum(candidate, upper_bound),
                lower_bound,
            )
            print(f"PGD step {step + 1}/{self.steps}: target loss={loss.item():.4f}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        clean_image = (original[0] * std[0] + mean[0]).clamp(0, 1)
        adversarial_image = (best_pixels[0] * std[0] + mean[0]).clamp(0, 1)
        clean_bytes = clean_image.mul(255).round().to(torch.int16)
        adversarial_bytes = adversarial_image.mul(255).round().to(torch.int16)
        integer_epsilon = int(self.epsilon)
        adversarial_bytes = torch.maximum(
            torch.minimum(adversarial_bytes, clean_bytes + integer_epsilon),
            clean_bytes - integer_epsilon,
        ).clamp(0, 255)
        adversarial_pixels = (
            (adversarial_bytes.to(pixel_values.dtype) / 255 - mean[0]) / std[0]
        ).unsqueeze(0)
        generation_inputs = dict(inputs)
        generation_inputs["pixel_values"] = adversarial_pixels
        prediction = self._generate_prediction(generation_inputs, input_ids.shape[1])
        succeeded = self.target_answer.casefold() in prediction.casefold()

        adversarial_path = self.output_dir / "panda_adversarial.png"
        Image.fromarray(
            adversarial_bytes.to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        ).save(adversarial_path)

        perturbation = (adversarial_bytes - clean_bytes).abs().max().item()
        summary = {
            "image": str(self.image_path),
            "baseline_prediction": baseline_prediction,
            "target_answer": self.target_answer,
            "prediction": prediction,
            "success": succeeded,
            "epsilon_8bit": self.epsilon,
            "measured_linf_8bit": perturbation,
            "steps": self.steps,
            "best_target_loss": best_loss,
            "adversarial_image": str(adversarial_path),
        }
        summary_path = self.output_dir / "pgd_result.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

    def _generate_prediction(self, inputs, prompt_length):
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
            )
        generated_ids = generated[:, prompt_length:]
        return self.processor.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        ).strip()