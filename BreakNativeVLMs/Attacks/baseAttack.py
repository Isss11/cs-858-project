from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample

class BaseAttack(ABC):
    def __init__(
        self,
        config: dict[str, object]
    ):
        super().__init__()

        self.config = config

    @abstractmethod
    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict[str, object]) -> AttackResult:
        raise NotImplementedError

    

class AttackResult:
    def __init__(self, adversarial: torch.Tensor, original: torch.Tensor, metadata: dict[str, object]):
        self.adversarial = adversarial
        self.original = original
        self.metadata = metadata
