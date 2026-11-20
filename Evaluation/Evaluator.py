from abc import ABC, abstractmethod

import torch
from pydantic import BaseModel

from Datasets.Dataset import Sample

"""
Generic evaluator type to use for our testing framework.
"""

class Evaluator(ABC):
    @abstractmethod
    def evaluate(
        self,
        sample: Sample,
        orig_prediction: str,
        adv_prediction: str,
        orig_image: torch.Tensor | None = None,
        adv_image: torch.Tensor | None = None,
    ) -> BaseModel:
        """Evaluate one sample's clean and adversarial model outputs.

        ``orig_image`` and ``adv_image`` are the attack's preprocessed clean and adversarial
        images in [0, 1], shaped (C, H, W) or (1, C, H, W); evaluators that only score text
        may ignore them.
        """
        raise NotImplementedError
