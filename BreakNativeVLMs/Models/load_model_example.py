import numpy as np
import pandas as pd
import torch

from transformers import FuyuForCausalLM, FuyuProcessor

from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@ModelRegistry.register("model:fuyu-8b")
def load_fuyu_7b():
    model_id = 'adept/fuyu-8b'
    processor = FuyuProcessor.from_pretrained(model_id)
    model = FuyuForCausalLM.from_pretrained(model_id).to(DEVICE)

    return model, processor