import torch
from transformers import (
    BitsAndBytesConfig,
    LlavaForConditionalGeneration,
    LlavaProcessor,
)

from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry


@ModelRegistry.register("model:llava-1.5-7b")
def load_llava_1_5_7b():
    model_id = "llava-hf/llava-1.5-7b-hf"
    processor = LlavaProcessor.from_pretrained(model_id)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quantization,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, processor
