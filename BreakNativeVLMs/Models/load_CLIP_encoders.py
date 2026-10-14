import numpy as np
import pandas as pd
import torch

from transformers import AutoProcessor
from transformers import CLIPModel

from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@ModelRegistry.register("clip:ViT-B/16")
def load_ViT_b_16():
    model_id = 'openai/clip-vit-base-patch32'
    processor = AutoProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(DEVICE)
    return model, processor


