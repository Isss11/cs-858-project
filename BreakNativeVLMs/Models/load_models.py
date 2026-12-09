import torch

from transformers import FuyuForCausalLM, FuyuProcessor
from transformers import JanusForConditionalGeneration, JanusProcessor
from transformers import ChameleonForConditionalGeneration, ChameleonProcessor
from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.Chameleon.chameleon_wrapper_class import ChameleonModelWrapper, ChameleonForConditionalGenerationWrapper

from BreakNativeVLMs.Attacks.NativeVLM_Attacks.TokenizerBased.TokenizerShortcuts.train_shortcut import TrainTokenizer
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapterRegistry, ModelAdapter
from Datasets.Dataset import Sample

from pathlib import Path


@ModelAdapterRegistry.register("model:fuyu-8b")
class FuyuAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
    
    def load_model(self):
        dtype = self.config.get("dtype", None)
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        if dtype is not None and dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Model dtype must be float16, bfloat16, or float32.")
        options = {"dtype": getattr(torch, dtype)} if dtype else {}
        self.processor = FuyuProcessor.from_pretrained("adept/fuyu-8b")
        self.model = FuyuForCausalLM.from_pretrained("adept/fuyu-8b", **options).to(self.device)

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        return self.predict_batch([sample], image, generation_config)[0]

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        if not samples:
            return []
        inputs = self.inputs([sample.prompt for sample in samples], images)
        tokens = self.model.generate(**inputs, **generation_config)
        if hasattr(tokens, "sequences"):
            tokens = tokens.sequences
        tokens = tokens[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)


@ModelAdapterRegistry.register("model:janus-pro-7b")
class JanusAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
    
    def load_model(self):
        dtype = self.config.get("dtype", None)
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        if dtype is not None and dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Model dtype must be float16, bfloat16, or float32.")
        options = {"dtype": getattr(torch, dtype)} if dtype else {}
        self.processor = JanusProcessor.from_pretrained("deepseek-community/Janus-Pro-7B")
        self.model = JanusForConditionalGeneration.from_pretrained("deepseek-community/Janus-Pro-7B", **options).to(self.device)

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        return self.predict_batch([sample], image, generation_config)[0]

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        if not samples:
            return []
        inputs = self.inputs([sample.prompt for sample in samples], images)
        tokens = self.model.generate(**inputs, **generation_config)
        if hasattr(tokens, "sequences"):
            tokens = tokens.sequences
        tokens = tokens[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)

    def inputs(self, text: str, image: torch.Tensor) -> dict:
        """Convert text and image to model inputs"""
        """
        NOTE: 
         - Janus requires list of text and images NOT A SINGLE STRING
         - NEED TO HAVE CORRECT MESSAGE FORMAT FOR PROMPTING
        """
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"{text}"},
            ],
        }]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)  # a str

        inputs = self.processor(
            text=[prompt], images=[image], return_tensors="pt", do_rescale=False,
        ).to(self.device)
        for key in ("pixel_values", "image_patches"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=next(self.model.parameters()).dtype)
        return inputs


@ModelAdapterRegistry.register("model:chameleon-7b-shortcut")
class ChameleonAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
    
    def load_model(self):
        dtype = self.config.get("dtype", None)
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        if dtype is not None and dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Model dtype must be float16, bfloat16, or float32.")
        options = {"dtype": getattr(torch, dtype)} if dtype else {}
        self.tokenizer_training = self.config.get("tokenizer_training", {})
        self.processor = ChameleonProcessor.from_pretrained("facebook/chameleon-7b")

        train_tokenizer = TrainTokenizer(config=self.tokenizer_training)
        self.shortcut_model_path = train_tokenizer.train(Path(self.tokenizer_training["output_dir"]), train_anyway=False)

        self.model = ChameleonForConditionalGenerationWrapper.from_pretrained(self.tokenizer_training["model_id"],
                                                           shortcut_type=self.tokenizer_training["shortcut_type"],
                                                           shortcut_model_path=self.shortcut_model_path,
                                                           use_shortcut=True,
                                                           **options).to(self.device)
        
    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict, use_shortcut: bool | None = None) -> str:
        return self.predict_batch([sample], image, generation_config, use_shortcut)[0]

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict, use_shortcut: bool | None = None) -> list[str]:
        # Default path from params.predict_with_shortcut (true: the differentiable shortcut the
        # attack optimizes through; false: Chameleon's real VQ tokenizer).
        if use_shortcut is None:
            use_shortcut = self.config.get("predict_with_shortcut", True)
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        if not samples:
            return []
        inputs = self.inputs([sample.prompt for sample in samples], images)
        if use_shortcut:
            tokens = self.model.generate_with_shortcut(**inputs, shortcut_type="mlp", **generation_config)
        else:
            tokens = self.model.generate(**inputs, **generation_config)
        if hasattr(tokens, "sequences"):
            tokens = tokens.sequences
        tokens = tokens[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(tokens, skip_special_tokens=True)

    def target_loss(self, sample: Sample, image: torch.Tensor) -> torch.Tensor:
        """Response CE through the shortcut: the real VQ tokenizer passes no image gradient."""
        if not sample.target:
            raise ValueError("Target loss requires a nonempty sample.target.")
        inputs = dict(self.inputs(sample.prompt, image))
        prompt_ids = inputs["input_ids"]
        response = self.processor.tokenizer(
            sample.target, add_special_tokens=False, return_tensors="pt",
        ).input_ids.to(self.device)
        inputs["input_ids"] = torch.cat((prompt_ids, response), dim=1)
        if "attention_mask" in inputs:
            inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(response)), dim=1)
        labels = torch.cat((torch.full_like(prompt_ids, -100), response), dim=1)
        return self.model(**inputs, labels=labels, use_shortcut=True, use_cache=False).loss

    def inputs(self, text: str, image: torch.Tensor) -> dict:
        """Convert text and image to model inputs"""
        if isinstance(text, str):
            text = text + " <image>"
        elif isinstance(text, list):
            text = [t + " <image>" for t in text]
        #text = text + " <image>"
        inputs = self.processor(
            text=text, images=image, return_tensors="pt", do_rescale=False,
        ).to(self.device)
        for key in ("pixel_values", "image_patches"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=next(self.model.parameters()).dtype)
        return inputs




# def load_fuyu_8b(checkpoint="adept/fuyu-8b", processor_checkpoint=None, device=None, dtype=None):
#     if dtype is not None and dtype not in {"float16", "bfloat16", "float32"}:
#         raise ValueError("Model dtype must be float16, bfloat16, or float32.")
#     device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
#     options = {"dtype": getattr(torch, dtype)} if dtype else {}
#     processor = FuyuProcessor.from_pretrained(processor_checkpoint or checkpoint)
#     model = FuyuForCausalLM.from_pretrained(checkpoint, **options).to(device)
#     return FuyuAdapter(model, processor)

# @ModelAdapterRegistry.register("model:llava-7b")
# def load_llava_7b():
#     model_id = 'llava-hf/llava-1.5-7b-hf'
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = LlavaForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
#     return model, processor


# from transformers import LlavaForConditionalGeneration, AutoProcessor, AutoModelForMultimodalLM, AutoModelForCausalLM, JanusForConditionalGeneration

# from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

# DEVICE = "cuda" if torch.cuda.is_available() else 'cpu'

# @ModelRegistry.register("model:fuyu-8b")
# def load_fuyu_8b():
#     model_id = 'adept/fuyu-8b'
#     processor = FuyuProcessor.from_pretrained(model_id)
#     model = FuyuForCausalLM.from_pretrained(model_id).to(DEVICE)
#     return model, processor

# @ModelRegistry.register("model:llava-7b")
# def load_llava_7b():
#     model_id = 'llava-hf/llava-1.5-7b-hf'
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = LlavaForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
#     return model, processor


# @ModelRegistry.register("model:neo-9b")
# def load_neo_9b():
#     '''
#     REQUIRES OLD TRANSFORMERS VERSION SO DOESNT WORK
#     '''
#     model_id = 'Paranioar/NEO1_5-9B-SFT'
#     processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
#     model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(DEVICE)
#     return model, processor


# @ModelRegistry.register("model:janus-pro-7b")
# def load_janus_pro_7b():
#     '''
#     REQUIRES OLD TRANSFORMERS VERSION SO DOESNT WORK
#     '''
#     model_id = 'deepseek-community/Janus-Pro-7B'
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = JanusForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
#     return model, processor

# @ModelRegistry.register("model:chameleon-7b")
# def load_chameleon_7b():
#     return None, None # temp because run out of memory when loading this model. Need to fix this later.
#     model_id = "facebook/chameleon-7b"
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = AutoModelForMultimodalLM.from_pretrained(model_id).to(DEVICE)
#     return model, processor

# @ModelRegistry.register("model:emu3")
# def load_emu3():
#     return None, None # temp because run out of memory when loading this model. Need to fix this later.
#     model_id = "BAAI/Emu3-Chat-hf"
#     processor = AutoProcessor.from_pretrained(model_id)
#     model = AutoModelForMultimodalLM.from_pretrained(model_id).to(DEVICE)
#     return model, processor