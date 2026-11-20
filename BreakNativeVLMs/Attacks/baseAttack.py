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
    """Output of ``craft_adv``.

    ``reconstructions`` holds named images in [0, 1] that a discrete tokenizer decodes from
    its tokens (e.g. ``clean_reconstruction``, ``adversarial_reconstruction``); the driver
    saves them alongside the adversarial image when ``save_adversarial`` is set.
    """

    def __init__(self, adversarial: torch.Tensor, original: torch.Tensor, metadata: dict[str, object],
                 images: dict[str, torch.Tensor] | None = None,
                 reconstructions: dict[str, torch.Tensor] | None = None):
        self.adversarial = adversarial
        self.original = original
        self.metadata = metadata
        self.images = images or {}
        self.reconstructions = reconstructions or {}
