"""UniTok-MLLM adapter (FoundationVision/unitok_mllm: Llama-2-7B + UniTok image tokens).

Image understanding only. The released Liquid code (DiscreteTokenizers/UniTok/eval/liquid)
is pinned to transformers 4.39, so this re-implements its image -> text path on a stock
``LlamaForCausalLM``:

    image in [0, 1] -> UniTok codes [8, 256] -> TokenEmbedder -> 256 embeddings spliced
    into the llava_v1 prompt at the ``<image>`` placeholder -> Llama generate

``TokenEmbedder`` is rebuilt from Liquid's own ``model/quant.py``: its ``AttnProjection``
uses causal attention, unlike the one in UniTok's ``models/vqvae.py``.
"""

import json

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, GenerationConfig, LlamaConfig, LlamaForCausalLM
from transformers.utils import logging as hf_logging

from BreakNativeVLMs.Models.unitok_utils import DEFAULT_UNITOK_CHECKPOINT, load_liquid_module, load_unitok
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

IMAGE_TOKEN_INDEX = -200
EMBEDDER_PREFIX = "model.multi_embedder."
# expand2square background used by the Liquid code: the CLIP mean color in 0-255.
PAD_COLOR = (122 / 255, 116 / 255, 104 / 255)


class TokenEmbedder(nn.Module):
    """Liquid's ``model.multi_embedder``: UniTok codes [B, 8, 256] -> [B, 256, hidden_size]."""

    def __init__(self, hidden_size):
        super().__init__()
        quant = load_liquid_module("model/quant.py")
        self.num_codebooks = 8
        self.quantizer = quant.VectorQuantizerM(32768, 64, 0.25, False, 0.01, 8)
        self.attn_projection = quant.AttnProjection(64, 1024, 16)
        self.mm_projector = nn.Sequential(
            nn.LayerNorm(1024, eps=1e-6),
            nn.Linear(1024, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, indices):
        if indices.shape[1] != self.num_codebooks:
            raise ValueError(f"Expected {self.num_codebooks} codebooks, got shape {tuple(indices.shape)}.")
        return self.embed_features(self.quantizer.idx_to_f(indices))

    def embed_features(self, features):
        """Codebook features [B, 256, 64] -> [B, 256, hidden_size]."""
        return self.mm_projector(self.attn_projection(features))

    def straight_through_features(self, pre_quant, unitok_quantizer):
        """Differentiable stand-in for ``idx_to_f(unitok_quantizer.f_to_idx(pre_quant))``.

        The forward value is the codebook entries UniTok selects (cosine argmax per
        codebook); the backward pass treats quantization as the identity on the
        normalized features (straight-through estimator, as in UniTok's training)."""
        chunks = pre_quant.split(pre_quant.shape[-1] // self.num_codebooks, dim=-1)
        features = []
        for chunk, selector, lookup in zip(chunks, unitok_quantizer.codebooks, self.quantizer.codebooks):
            normalized = F.normalize(chunk.float(), dim=-1)
            indices = (normalized.detach() @ selector.codebook.get_norm_weight().float().T).argmax(dim=-1)
            quantized = lookup.codebook(indices).float()
            features.append(normalized + (quantized - normalized).detach())
        return torch.cat(features, dim=-1)


@ModelAdapterRegistry.register("model:unitok-mllm-7b")
class UniTokMLLMAdapter(ModelAdapter):
    def __init__(self, config: dict):
        super().__init__(config)
        self.image_dim = 256
        self.tokenizer = None
        self.unitok = None
        self.embedder = None

    def load_model(self):
        self.device = self.config.get("device", self.device)
        dtype = self.config.get("dtype", "bfloat16")
        if dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Model dtype must be float16, bfloat16, or float32.")
        dtype = getattr(torch, dtype)
        checkpoint = self.config.get("checkpoint", "FoundationVision/unitok_mllm")
        self.unitok, _ = load_unitok(self.config.get("tokenizer_checkpoint", DEFAULT_UNITOK_CHECKPOINT), self.device)

        root = snapshot_download(checkpoint)
        with open(f"{root}/config.json", encoding="utf-8") as stream:
            raw_config = json.load(stream)
        raw_config.pop("model_type", None)  # "mini_gemini": Llama plus the heads below
        llama_config = LlamaConfig(**raw_config)
        # Loads the Llama weights; the multi_embedder / ar_head (text-to-image) weights are
        # skipped here, so silence transformers' "unexpected keys" report for them.
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.model = LlamaForCausalLM.from_pretrained(
                root, config=llama_config, dtype=dtype, attn_implementation="sdpa",
            ).to(self.device).eval()
        finally:
            hf_logging.set_verbosity(verbosity)
        self.model.generation_config = GenerationConfig(
            bos_token_id=llama_config.bos_token_id, eos_token_id=llama_config.eos_token_id,
            pad_token_id=0, do_sample=False,
        )
        self.embedder = self._load_embedder(root, llama_config.hidden_size).to(self.device, dtype).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(root, padding_side="left")
        self.model.requires_grad_(False)
        self.embedder.requires_grad_(False)

    @staticmethod
    def _load_embedder(root, hidden_size):
        with open(f"{root}/model.safetensors.index.json", encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
        state = {}
        for shard in sorted({file for key, file in weight_map.items() if key.startswith(EMBEDDER_PREFIX)}):
            with safe_open(f"{root}/{shard}", framework="pt") as tensors:
                for key in tensors.keys():
                    if key.startswith(EMBEDDER_PREFIX):
                        state[key.removeprefix(EMBEDDER_PREFIX)] = tensors.get_tensor(key)
        embedder = TokenEmbedder(hidden_size)
        embedder.load_state_dict(state)
        return embedder

    def build_prompt(self, question: str) -> str:
        conversation = load_liquid_module("conversation.py").conv_templates["llava_v1"].copy()
        conversation.append_message(conversation.roles[0], "\x00<image>\x01\n" + question)
        conversation.append_message(conversation.roles[1], None)
        return conversation.get_prompt()

    def prompt_ids(self, prompt: str) -> torch.Tensor:
        """Liquid's ``tokenizer_image_token``: token ids with IMAGE_TOKEN_INDEX at ``<image>``."""
        chunks = [self.tokenizer(chunk).input_ids for chunk in prompt.split("<image>")]
        ids, offset = [], 0
        if chunks and chunks[0] and chunks[0][0] == self.tokenizer.bos_token_id:
            offset = 1
            ids.append(chunks[0][0])
        for index, chunk in enumerate(chunks):
            if index:
                ids.append(IMAGE_TOKEN_INDEX)
            ids.extend(chunk[offset:])
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    @staticmethod
    def to_square(image: torch.Tensor, size: int) -> torch.Tensor:
        """``expand2square`` + ``Resize((size, size))`` for [B, 3, H, W] images in [0, 1]."""
        height, width = image.shape[-2:]
        if height != width:
            side = max(height, width)
            canvas = torch.tensor(PAD_COLOR, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
            canvas = canvas.expand(image.shape[0], 3, side, side).clone()
            top, left = (side - height) // 2, (side - width) // 2
            canvas[..., top:top + height, left:left + width] = image
            image = canvas
        if image.shape[-1] != size:
            image = F.interpolate(image, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        return image

    def image_codes(self, images: torch.Tensor) -> torch.Tensor:
        """Images [B, 3, H, W] in [0, 1] -> UniTok codes [B, 8, 256]."""
        images = self.to_square(images.to(self.device, torch.float32), self.image_dim).clamp(0, 1)
        return self.unitok.img_to_idx(images * 2 - 1)

    def input_embeddings(self, prompt: str, codes: torch.Tensor) -> torch.Tensor:
        """Splice one image's 256 embeddings in at the ``<image>`` placeholder -> [1, T, hidden]."""
        return self.splice_image(prompt, self.embedder(codes.unsqueeze(0))[0])

    def splice_image(self, prompt: str, image_embeds: torch.Tensor) -> torch.Tensor:
        """Prompt text embeddings with ``image_embeds`` [256, hidden] at ``<image>`` -> [1, T, hidden]."""
        ids = self.prompt_ids(self.build_prompt(prompt))
        (position,) = torch.where(ids == IMAGE_TOKEN_INDEX)[0].tolist()
        embed = self.model.get_input_embeddings()
        return torch.cat((embed(ids[:position]), image_embeds, embed(ids[position + 1:]))).unsqueeze(0)

    def differentiable_image_embeddings(self, image: torch.Tensor) -> torch.Tensor:
        """Image [1, 3, H, W] in [0, 1] -> [256, hidden], differentiable w.r.t. the pixels.

        Same forward value as the ``predict`` path; gradients cross UniTok's
        quantizer through a straight-through estimator."""
        image = self.to_square(image.to(self.device, torch.float32), self.image_dim).clamp(0, 1)
        pre_quant = self.unitok.quant_proj(self.unitok.encoder(image * 2 - 1).float())
        features = self.embedder.straight_through_features(pre_quant, self.unitok.quantizer)
        return self.embedder.embed_features(features.to(self.model.dtype))[0]

    def target_loss(self, sample: Sample, image: torch.Tensor) -> torch.Tensor:
        """Teacher-forced cross-entropy of ``sample.target`` as the assistant's reply."""
        if not sample.target:
            raise ValueError("Target loss requires a nonempty sample.target.")
        if image.ndim == 3:
            image = image.unsqueeze(0)
        prompt_embeds = self.splice_image(sample.prompt, self.differentiable_image_embeddings(image))
        response = self.tokenizer(sample.target, add_special_tokens=False, return_tensors="pt").input_ids
        response = response.to(self.device)
        if response.shape[1] == 0:
            raise ValueError("Target response contains no tokens.")
        inputs_embeds = torch.cat((prompt_embeds, self.model.get_input_embeddings()(response)), dim=1)
        labels = torch.cat((torch.full(prompt_embeds.shape[:2], -100, device=self.device), response), dim=1)
        return self.model(inputs_embeds=inputs_embeds, labels=labels, use_cache=False).loss

    @torch.no_grad()
    def predict(self, sample: Sample, image: torch.Tensor, generation_config: dict) -> str:
        return self.predict_batch([sample], image, generation_config)[0]

    @torch.no_grad()
    def predict_batch(self, samples: list[Sample], images: torch.Tensor, generation_config: dict) -> list[str]:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if len(samples) != len(images):
            raise ValueError("Prediction needs one image per sample.")
        codes = self.image_codes(images)
        outputs = []
        for sample, sample_codes in zip(samples, codes):
            inputs_embeds = self.input_embeddings(sample.prompt, sample_codes)
            attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=self.device)
            # With only inputs_embeds, generate returns just the new tokens.
            tokens = self.model.generate(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, **generation_config,
            )
            outputs.append(self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip())
        return outputs
