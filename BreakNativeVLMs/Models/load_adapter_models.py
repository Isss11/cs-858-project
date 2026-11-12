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
        model_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.base_model = LlavaForConditionalGeneration.from_pretrained(base_model_id, torch_dtype=model_dtype).to(self.device)
        self.model = PeftModel.from_pretrained(self.base_model, adapter_id, is_trainable=False).to(self.device).eval()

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
            max_new_tokens=generation_config["max_new_tokens"],
        )
        prompt_length = inputs["input_ids"].shape[-1]
        generated_tokens = generation_output[:, prompt_length:]
        return self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

# @ModelRegistry.register("model:llava-1.5-7b-lora")
# def load_llava_1_5_7b_lora() -> tuple[PeftModel, LlavaProcessor]:
#     """Load LLaVA 1.5 with a pretrained PEFT LoRA adapter."""
#     processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
#     model_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
#     base_model = LlavaForConditionalGeneration.from_pretrained(
#         BASE_MODEL_ID,
#         torch_dtype=model_dtype,
#     ).to(DEVICE)
#     model = PeftModel.from_pretrained(
#         base_model,
#         ADAPTER_ID,
#         is_trainable=False,
#     )
#     return model, processor
