import torch
from peft import PeftModel
from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaProcessor

from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
ADAPTER_ID = "catworld1212/llava-1.5-7b-hf-ft-mix-vsft"


@ModelRegistry.register("model:llava-1.5-7b-lora")
def load_llava_1_5_7b_lora() -> tuple[PeftModel, LlavaProcessor]:
    """Load LLaVA 1.5 with a pretrained PEFT LoRA adapter."""
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    model_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    base_model = LlavaForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=model_dtype,
    ).to(DEVICE)
    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_ID,
        is_trainable=False,
    )
    return model, processor
