import torch
from bert_score import BERTScorer
from pydantic import BaseModel, Field

from BreakNativeVLMs.Registers.evaluatorRegistry import EvaluatorRegistry
from Datasets.Dataset import Sample
from .Evaluator import Evaluator

"""
Measures how semantically similar the model's adversarial prediction is to its clean (original)
prediction using BERTScore (Zhang et al., 2020). It is the embedding-based counterpart to SemSimJudge:
the clean prediction is the reference and the adversarial prediction is the candidate.

Like SemSimJudge, a higher score means MORE similar, so a lower score means the untargeted attack
changed the model's answer more.
"""


class BERTScoreResponse(BaseModel):
    score: float = Field(
        description=(
            "BERTScore F1 between the original and adversarial predictions. With baseline rescaling, "
            "~1 means identical meaning and ~0 or below means unrelated."
        )
    )
    precision: float = Field(description="BERTScore precision (adversarial tokens matched in the original).")
    recall: float = Field(description="BERTScore recall (original tokens matched in the adversarial).")


@EvaluatorRegistry.register("evaluator:bertscore")
class BERTScore(Evaluator):
    def __init__(
        self,
        model_type: str = "roberta-large",
        num_layers: int | None = None,
        rescale_with_baseline: bool = True,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # num_layers=None uses the library's recommended layer for model_type (17 for roberta-large).
        # Baseline rescaling spreads scores out from the raw ~0.85-1.0 band so they are easier to compare.
        self.scorer = BERTScorer(
            model_type=model_type,
            num_layers=num_layers,
            lang="en",
            rescale_with_baseline=rescale_with_baseline,
            device=self.device,
        )

    def evaluate(
        self,
        sample: Sample,
        orig_prediction: str,
        adv_prediction: str,
        orig_image: torch.Tensor | None = None,
        adv_image: torch.Tensor | None = None,
    ) -> BERTScoreResponse:
        # Compares the two text outputs only; the images are not needed.
        # bert_score's empty-string path calls a tokenizer method removed in transformers 5, so handle
        # empty outputs here: two empty outputs are identical, one empty output shares nothing.
        orig_empty, adv_empty = not orig_prediction.strip(), not adv_prediction.strip()
        if orig_empty or adv_empty:
            value = 1.0 if orig_empty and adv_empty else 0.0
            return BERTScoreResponse(score=value, precision=value, recall=value)

        precision, recall, f1 = self.scorer.score([adv_prediction], [orig_prediction])
        return BERTScoreResponse(score=f1.item(), precision=precision.item(), recall=recall.item())
