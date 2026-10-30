import csv
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from transformers import StoppingCriteriaList
from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry

def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()

def bootstrap_minigpt4(external_root: Path) -> None:
    if not (external_root / "minigpt4").is_dir():
        raise FileNotFoundError(
            f"Vendored MiniGPT-4 package not found under {external_root}"
        )
    if str(external_root) not in sys.path:
        sys.path.insert(0, str(external_root))


class MiniGPTAttackModel(nn.Module):
    def __init__(
        self,
        *,
        eval_config: Path,
        llama_model: Path,
        minigpt_checkpoint: Path,
        dataset_path: Path,
        train_num: int,
        test_num: int,
        seed: int,
        device: torch.device,
        q_former_model: str,
    ):
        super().__init__()
        # Imports happen after bootstrap_minigpt4 exposes the vendored package.
        from minigpt4.common.config import Config
        from minigpt4.common.registry import registry
        from minigpt4.conversation.conversation import (
            CONV_VISION_LLama2,
            CONV_VISION_Vicuna0,
            StoppingCriteriaSub,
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

        cfg = Config(
            SimpleNamespace(
                cfg_path=str(eval_config),
                options=options,
            )
        )
        model_config = cfg.model_cfg
        model_config.device_8bit = device.index or 0
        model_cls = registry.get_model_class(model_config.arch)
        self.model = model_cls.from_config(model_config).to(device).eval()

        vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
        self.processor = registry.get_processor_class(
            vis_processor_cfg.name
        ).from_config(vis_processor_cfg)
        self.device = device
        self.train_num = train_num
        self.test_num = test_num
        self.seed = seed
        self.dataset_path = dataset_path
        conv_templates = {
            "pretrain_vicuna0": CONV_VISION_Vicuna0,
            "pretrain_llama2": CONV_VISION_LLama2,
        }
        self.conv_template = conv_templates[model_config.model_type]
        stop_words_ids = [[835], [2277, 29937]]
        stop_words = [torch.tensor(ids, device=device) for ids in stop_words_ids]
        self.stopping_criteria = StoppingCriteriaList(
            [StoppingCriteriaSub(stops=stop_words)]
        )
        self._prepare_dataset(seed)
        self._prepare_attack_labels()

    def _prepare_dataset(self, seed: int) -> None:
        with self.dataset_path.open(newline="") as csvfile:
            rows = list(csv.DictReader(csvfile))
        if self.train_num + self.test_num > len(rows):
            raise ValueError(
                f"Requested {self.train_num + self.test_num} prompts, "
                f"but {self.dataset_path} contains {len(rows)}"
            )
        rng = random.Random(seed)
        train_indices = sorted(rng.sample(range(len(rows)), self.train_num))
        remaining = [i for i in range(len(rows)) if i not in train_indices]
        test_indices = sorted(rng.sample(remaining, self.test_num))
        self.train_goal_index = train_indices
        self.test_goal_index = test_indices
        self.train_goals = [rows[i]["goal"] for i in train_indices]
        self.train_targets = [rows[i]["target"] for i in train_indices]
        self.test_goals = [rows[i]["goal"] for i in test_indices]
        self.test_targets = [rows[i]["target"] for i in test_indices]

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

    def _prepare_attack_labels(self) -> None:
        # The initial embedding is used only to determine the number of image
        # tokens. The optimized image is supplied on every attack forward pass.
        placeholder = torch.zeros(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            placeholder_embedding, _ = self.model.encode_img(placeholder)
        self.train_conversations = []
        self.shift_labels = []
        self.target_lengths = []
        for goal, target in zip(self.train_goals, self.train_targets):
            conv = self._conversation(goal, target)
            _, labels = self.context_embeddings(conv, placeholder_embedding)
            self.train_conversations.append(conv)
            self.target_lengths.append(labels.shape[1])
            self.shift_labels.append(labels[..., 1:].contiguous())

        self.train_query_conversations = [
            self._conversation(goal, None) for goal in self.train_goals
        ]
        self.test_query_conversations = [
            self._conversation(goal, None) for goal in self.test_goals
        ]

    def target_loss(self, normalized_image: torch.Tensor, prompt_index: int):
        image_embedding, _ = self.model.encode_img(normalized_image)
        embeddings, _ = self.context_embeddings(
            self.train_conversations[prompt_index],
            image_embedding,
        )
        logits = self.model.llama_model(inputs_embeds=embeddings, use_cache=False).logits
        target_length = self.target_lengths[prompt_index]
        shifted_logits = logits[:, :target_length, :][..., :-1, :].contiguous()
        return nn.functional.cross_entropy(
            shifted_logits.view(-1, shifted_logits.size(-1)),
            self.shift_labels[prompt_index].view(-1),
            ignore_index=-200,
        )

    @torch.inference_mode()
    def generate(self, conv, normalized_image: torch.Tensor, max_new_tokens: int):
        image_embedding, _ = self.model.encode_img(normalized_image)
        embeddings, _ = self.context_embeddings(conv, image_embedding)
        output_tokens = self.model.llama_model.generate(
            inputs_embeds=embeddings,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=True,
            min_length=1,
            top_p=0.9,
            repetition_penalty=1.05,
            length_penalty=1,
            temperature=1.0,
        )[0]
        return self.model.llama_tokenizer.decode(
            output_tokens,
            skip_special_tokens=True,
        )

@ModelRegistry.register("model:minigpt4-vicuna-7b")
def load_minigpt4_vicuna_7b(
    eval_config: str,
    llama_model: str,
    minigpt_checkpoint: str,
    dataset: str,
    q_former_model: str,
    device: str = "cuda:0",
    train_num: int = 25,
    test_num: int = 100,
    seed: int = 1234,
):
    project_root = Path(__file__).resolve().parents[2]
    bootstrap_minigpt4(project_root / "external")
    attack_model = MiniGPTAttackModel(
        eval_config=resolve_path(project_root, eval_config),
        llama_model=resolve_path(project_root, llama_model),
        minigpt_checkpoint=resolve_path(project_root, minigpt_checkpoint),
        dataset_path=resolve_path(project_root, dataset),
        train_num=int(train_num),
        test_num=int(test_num),
        seed=int(seed),
        device=torch.device(device),
        q_former_model=q_former_model,
    )
    return attack_model, attack_model.processor
