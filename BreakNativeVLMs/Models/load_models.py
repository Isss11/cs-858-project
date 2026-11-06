import numpy as np
import pandas as pd
import torch

from transformers import FuyuForCausalLM, FuyuProcessor
from transformers import LlavaForConditionalGeneration, AutoProcessor, AutoModelForMultimodalLM, AutoModelForCausalLM, JanusForConditionalGeneration

from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

@ModelRegistry.register("model:fuyu-8b")
def load_fuyu_8b():
    model_id = 'adept/fuyu-8b'
    processor = FuyuProcessor.from_pretrained(model_id)
    model = FuyuForCausalLM.from_pretrained(model_id).to(DEVICE)
    return model, processor

@ModelRegistry.register("model:llava-7b")
def load_llava_7b():
    model_id = 'llava-hf/llava-1.5-7b-hf'
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
    return model, processor


@ModelRegistry.register("model:neo-9b")
def load_neo_9b():
    '''
    REQUIRES OLD TRANSFORMERS VERSION SO DOESNT WORK
    '''
    model_id = 'Paranioar/NEO1_5-9B-SFT'
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(DEVICE)
    return model, processor


@ModelRegistry.register("model:janus-pro-7b")
def load_janus_pro_7b():
    '''
    REQUIRES OLD TRANSFORMERS VERSION SO DOESNT WORK
    '''
    model_id = 'deepseek-community/Janus-Pro-7B'
    processor = AutoProcessor.from_pretrained(model_id)
    model = JanusForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
    return model, processor

@ModelRegistry.register("model:chameleon-7b")
def load_chameleon_7b():
    return None, None # temp because run out of memory when loading this model. Need to fix this later.
    model_id = "facebook/chameleon-7b"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id).to(DEVICE)
    return model, processor

@ModelRegistry.register("model:emu3")
def load_emu3():
    return None, None # temp because run out of memory when loading this model. Need to fix this later.
    model_id = "BAAI/Emu3-Chat-hf"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id).to(DEVICE)
    return model, processor