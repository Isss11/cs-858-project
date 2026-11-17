from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample, Dataset

class BaseAttack(ABC):
    def __init__(
        self,
        config: dict[str, object]
    ):
        super().__init__()

        self.need_fit = False
        self.config = config

    def fit(self, model: ModelAdapter, dataset: Dataset):
        if self.need_fit:
            raise NotImplementedError

    def save_state(self, path: str):
        raise NotImplementedError("This attack has no reusable state.")

    def load_state(self, path: str):
        raise NotImplementedError("This attack has no reusable state.")

    @abstractmethod
    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict[str, object]) -> AttackResult:
        raise NotImplementedError


class AttackResult:
    def __init__(self, adversarial: torch.Tensor, original: torch.Tensor, metadata: dict[str, object],
                 images: dict[str, torch.Tensor] | None = None):
        self.adversarial = adversarial
        self.original = original
        self.metadata = metadata
        self.images = images or {}
