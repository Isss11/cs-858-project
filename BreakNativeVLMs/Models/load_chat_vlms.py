"""Chat-template VLM adapters: Qwen3-VL, Llama-3.2-Vision (Mllama) and InternVL3.5.

Both build the prompt with the processor's chat template (one image followed by the
user's text), take RGB tensors in [0, 1], and decode only the newly generated tokens.
``inputs`` keeps image gradients, so these adapters can also be attack models.
"""

import torch
from transformers import (
    AutoProcessor,
    BatchFeature,
    InternVLForConditionalGeneration,
    MllamaForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

DTYPES = {"float16", "bfloat16", "float32"}


class ChatTemplateVLMAdapter(ModelAdapter):
    """Shared loading, prompt formatting and generation for chat-template VLMs."""

    model_class = None
    default_model_id = None

    def load_model(self):
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype = self.config.get("dtype", "bfloat16" if torch.device(self.device).type == "cuda" else "float32")
        if dtype not in DTYPES:
            raise ValueError(f"Model dtype must be one of {sorted(DTYPES)}.")
        model_id = self.config.get("model_id", self.default_model_id)
        self.processor = AutoProcessor.from_pretrained(self.config.get("processor_id", model_id))
        self.model = self.model_class.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.model.requires_grad_(False)

    def _format_prompt(self, text: str) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    @staticmethod
    def _single_image(image: torch.Tensor) -> torch.Tensor:
        if image.dim() == 4:
            if image.shape[0] != 1:
                raise ValueError("Expected one image per prompt.")
            image = image[0]
        return image.clamp(0, 1)

    def inputs(self, text: str, image: torch.Tensor) -> BatchFeature:
        inputs = self.processor(
            text=[self._format_prompt(text)], images=[self._single_image(image)],
            return_tensors="pt", do_rescale=False,
        ).to(self.device)
        dtype = next(self.model.parameters()).dtype
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)
        return inputs

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        inputs = self.inputs(sample.prompt, image)
        output = self.model.generate(**inputs, **generation_config)
        if hasattr(output, "sequences"):
            output = output.sequences
        tokens = output[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        return [self.predict(sample, image, generation_config) for sample, image in zip(samples, images)]


@ModelAdapterRegistry.register("model:qwen3-vl-8b")
class Qwen3VLAdapter(ChatTemplateVLMAdapter):
    model_class = Qwen3VLForConditionalGeneration
    default_model_id = "Qwen/Qwen3-VL-8B-Instruct"


@ModelAdapterRegistry.register("model:llama-3.2-11b-vision")
class MllamaAdapter(ChatTemplateVLMAdapter):
    model_class = MllamaForConditionalGeneration
    # Official weights are gated (meta-llama/Llama-3.2-11B-Vision-Instruct); override
    # with params.model_id once access is granted.
    default_model_id = "unsloth/Llama-3.2-11B-Vision-Instruct"


@ModelAdapterRegistry.register("model:internvl3.5-8b")
class InternVLAdapter(ChatTemplateVLMAdapter):
    model_class = InternVLForConditionalGeneration
    default_model_id = "OpenGVLab/InternVL3_5-8B-HF"
