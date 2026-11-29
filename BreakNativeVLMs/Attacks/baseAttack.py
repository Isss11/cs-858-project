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

    # The three methods below split an image attack's objective into reusable pieces, so it can be
    # evaluated outside of PGD (e.g. scoring transferred adversarial images on another model):
    #     x_orig = attack.prepare_image(source, adapter)
    #     target = attack.loss_target(sample, adapter, x_orig, generation_config)
    #     loss = attack.compute_loss(x_adv, target, x_orig, adapter, sample)

    def prepare_image(self, source, adapter: ModelAdapter) -> torch.Tensor:
        """Preprocess a raw image source into the [0, 1] tensor this attack optimizes."""
        return adapter.image(source).detach()

    def loss_target(self, sample: Sample, adapter: ModelAdapter, x_orig: torch.Tensor,
                    generation_config: dict[str, object]):
        """The fixed quantity the objective compares against (the ``target`` image_pgd passes on)."""
        raise NotImplementedError(f"{type(self).__name__} does not expose its loss.")

    def compute_loss(self, x_adv: torch.Tensor, target, x_orig: torch.Tensor, adapter: ModelAdapter,
                     sample: Sample) -> torch.Tensor:
        """The objective image_pgd ascends (higher = stronger attack), without calling backward()."""
        raise NotImplementedError(f"{type(self).__name__} does not expose its loss.")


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
