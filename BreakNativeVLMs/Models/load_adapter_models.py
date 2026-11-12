import torch
from peft import PeftModel
from transformers import AutoProcessor, LlavaForConditionalGeneration
from transformers import BatchFeature

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

BASE_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
ADAPTER_ID = "catworld1212/llava-1.5-7b-hf-ft-mix-vsft"

@ModelAdapterRegistry.register("model:llava-1.5-7b-lora")
class LlavaAdapter(ModelAdapter):

    def __init__(self, config: dict):
        super().__init__(config)

    def load_model(self, config: dict):
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        base_model_id = config.get("base_model_id", BASE_MODEL_ID)
        adapter_id = config.get("adapter_id", ADAPTER_ID)
        self.processor = AutoProcessor.from_pretrained(base_model_id)
        dtype = config.get("dtype", "float16" if torch.device(self.device).type == "cuda" else "float32")
        if dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Model dtype must be float16, bfloat16, or float32.")
        model_dtype = getattr(torch, dtype)
        self.base_model = LlavaForConditionalGeneration.from_pretrained(base_model_id, dtype=model_dtype).to(self.device)
        # Older LLaVA adapters predate Transformers' nested multimodal model.
        # PEFT's suffix matching misses the projector and relocated LM head.
        key_mapping = None
        if hasattr(self.base_model, "model") and hasattr(self.base_model.model, "multi_modal_projector"):
            key_mapping = {
                r"^language_model\.model\.": "model.language_model.",
                r"^language_model\.lm_head\.": "lm_head.",
                r"^vision_tower\.": "model.vision_tower.",
                r"^multi_modal_projector\.": "model.multi_modal_projector.",
            }
        self.model = PeftModel.from_pretrained(
            self.base_model, adapter_id, is_trainable=False, key_mapping=key_mapping,
        ).to(self.device).eval()

    def _format_prompt(self, text_prompt: str) -> str:
        return f"USER: <image>\n{text_prompt}\nASSISTANT:"

    def _process_inputs(self, text: str, image: torch.Tensor) -> BatchFeature:
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            do_rescale=False,
        ).to(self.device)
        model_dtype = next(self.model.parameters()).dtype
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_dtype)
        return inputs

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        inputs = self._process_inputs(self._format_prompt(sample.prompt), image)
        generation_output = self.model.generate(
            **inputs,
            **generation_config,
        )
        if hasattr(generation_output, "sequences"):
            generation_output = generation_output.sequences
        prompt_length = inputs["input_ids"].shape[-1]
        generated_tokens = generation_output[:, prompt_length:]
        return self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        """Preserve single-sample prediction semantics for each image."""
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        return [
            self.predict(sample, image.unsqueeze(0), generation_config)
            for sample, image in zip(samples, images)
        ]
