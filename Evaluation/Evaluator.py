from abc import ABC, abstractmethod

from pydantic import BaseModel

from Datasets.Dataset import Sample

"""
Generic evaluator type to use for our testing framework.
"""

class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, sample: Sample, orig_prediction: str, adv_prediction: str) -> BaseModel:
        """Evaluate one sample's clean and adversarial model outputs."""
        raise NotImplementedError
