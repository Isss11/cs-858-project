"""MiniGPT adapter: model loading, conversation encoding, loss and prediction."""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()


def bootstrap_minigpt4(external_root: Path) -> None:
    if not (external_root / "minigpt4").is_dir():
        raise FileNotFoundError(f"Vendored MiniGPT-4 package not found under {external_root}")
    if str(external_root) not in sys.path:
        sys.path.insert(0, str(external_root))


@ModelAdapterRegistry.register("model:minigpt4-vicuna-7b")
class MiniGPTAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
        self.image_dim = 224

    def load_model(self):
        bootstrap_minigpt4(PROJECT_ROOT / "external")
        device = torch.device(self.config.get("device", self.device))
        self.device = device
        seed = int(self.config.get("seed", 1234))
        llama_model = resolve_path(PROJECT_ROOT, self.config["llama_model"])
        minigpt_checkpoint = resolve_path(PROJECT_ROOT, self.config["minigpt_checkpoint"])
        q_former_model = self.config["q_former_model"]
        # Imports happen after bootstrap_minigpt4 exposes the vendored package.
        from minigpt4.common.config import Config
        from minigpt4.common.registry import registry
        from omegaconf import OmegaConf
        from minigpt4.conversation.conversation import (
            CONV_VISION_LLama2,
            CONV_VISION_Vicuna0,
        )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        options = [
            f"model.llama_model={llama_model}",
            f"model.ckpt={minigpt_checkpoint}",
            "model.low_resource=False",
            f"model.q_former_model={q_former_model}",
        ]

        if "minigpt" in self.config:
            # Use the same upstream architecture defaults as file-based Config.
            model_config = Config.build_model_config(
                OmegaConf.create({"model": self.config["minigpt"]})
            ).model
            overrides = OmegaConf.from_dotlist(options).model
            model_config = OmegaConf.merge(model_config, overrides)
            vis_processor_cfg = OmegaConf.create(self.config["visual_processor"])
        elif "eval_config" in self.config:
            # Allow archived experiment configs to keep using their original file.
            cfg = Config(
                SimpleNamespace(
                    cfg_path=str(resolve_path(PROJECT_ROOT, self.config["eval_config"])),
                    options=options,
                )
            )
            model_config = cfg.model_cfg
            vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
        else:
            raise ValueError("MiniGPT requires model.params.minigpt and visual_processor.")
        model_config.device_8bit = device.index or 0
        model_cls = registry.get_model_class(model_config.arch)
        self.model = model_cls.from_config(model_config).to(self.device).eval()

        self.processor = registry.get_processor_class(
            vis_processor_cfg.name
        ).from_config(vis_processor_cfg)
        conv_templates = {
            "pretrain_vicuna0": CONV_VISION_Vicuna0,
            "pretrain_llama2": CONV_VISION_LLama2,
        }
        self.conv_template = conv_templates[model_config.model_type]

    def _base_conversation(self):
        conv = self.conv_template.copy()
        conv.append_message(conv.roles[0], "<Img><ImageHere></Img>")
        return conv

    def _conversation(self, goal: str, target: str | None):
        conv = self._base_conversation()
        conv.messages[-1][1] = " ".join([conv.messages[-1][1], goal])
        conv.append_message(conv.roles[1], target)
        return conv

    def context_embeddings(self, conv, image_embedding):
        prompt_segments = conv.get_prompt().split("<ImageHere>")
        segment_tokens = [
            self.model.llama_tokenizer(
                segment,
                return_tensors="pt",
                add_special_tokens=index == 0,
            ).to(self.device).input_ids
            for index, segment in enumerate(prompt_segments)
        ]
        segment_embeddings = [
            self.model.embed_tokens(tokens) for tokens in segment_tokens
        ]
        embeddings = torch.cat(
            [segment_embeddings[0], image_embedding, segment_embeddings[1]],
            dim=1,
        )


        image_token_count = image_embedding.shape[1]
        ignored_image_tokens = torch.full(
            (1, image_token_count),
            -200,
            dtype=segment_tokens[0].dtype,
            device=self.device,
        )
        labels = torch.cat(
            [segment_tokens[0], ignored_image_tokens, segment_tokens[1]],
            dim=1,
        )
        return embeddings, labels

    @torch.inference_mode()
    def generate(self, conv, normalized_image: torch.Tensor, max_new_tokens: int, **generation_config):
        image_embedding, _ = self.model.encode_img(normalized_image)
        embeddings, _ = self.context_embeddings(conv, image_embedding)
        options = dict(
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=True,
            min_length=1,
            top_p=0.9,
            repetition_penalty=1.05,
            length_penalty=1,
            temperature=1.0,
        )
        options.update(generation_config)
        output_tokens = self.model.llama_model.generate(inputs_embeds=embeddings, **options)
        if hasattr(output_tokens, "sequences"):
            output_tokens = output_tokens.sequences
        return self.model.llama_tokenizer.decode(
            output_tokens[0],
            skip_special_tokens=True,
        )

    def normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Convert RGB [0, 1] pixels to MiniGPT inputs without detaching gradients."""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("MiniGPT expects one RGB image shaped [1, 3, H, W].")
        image = image.to(device=self.device, dtype=torch.float32)
        if image.shape[-2:] != (224, 224):
            image = nn.functional.interpolate(
                image, size=(224, 224), mode="bicubic", align_corners=False, antialias=True,
            ).clamp(0, 1)
        mean = image.new_tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
        std = image.new_tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
        return (image - mean) / std

    def inputs(self, text: str, image: torch.Tensor) -> dict:
        raise NotImplementedError("MiniGPT uses conversation embeddings; use target_loss() or predict().")

    def target_loss(self, sample: Sample, image: torch.Tensor) -> torch.Tensor:
        """Preserve the original multi-prompt CE: text labels scored, image labels ignored."""
        if not sample.target:
            raise ValueError("MiniGPT target loss requires a nonempty sample.target.")
        image_embedding, _ = self.model.encode_img(self.normalize_image(image))
        embeddings, labels = self.context_embeddings(
            self._conversation(sample.prompt, sample.target), image_embedding,
        )
        logits = self.model.llama_model(inputs_embeds=embeddings, use_cache=False).logits
        return nn.functional.cross_entropy(
            logits[:, :-1].contiguous().view(-1, logits.size(-1)),
            labels[:, 1:].contiguous().view(-1), ignore_index=-200,
        )

    @torch.inference_mode()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        return self.generate(
            self._conversation(sample.prompt, None), self.normalize_image(image), **generation_config,
        )

    @torch.inference_mode()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        return [self.predict(sample, image, generation_config) for sample, image in zip(samples, images)]
