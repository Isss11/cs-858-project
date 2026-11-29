"""Per-sample result record produced by the driver."""

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Record:
    id: Any
    prompt: str
    target: Any
    orig_prediction: str
    adv_prediction: str
    experiment_name: str | None = None
    model_name: str | None = None
    dataset_name: str | None = None
    attack_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    evaluations: dict[str, dict[str, Any]] = field(default_factory=dict)
    original_image: str | None = None
    adversarial_image: str | None = None
    reconstruction_images: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a dict, omitting image fields that were not saved."""
        data = asdict(self)
        for key in ("original_image", "adversarial_image", "reconstruction_images"):
            if data[key] is None:
                del data[key]
        return data

    def to_json(self, indent: int | None = None) -> str:
        """Serialize the record to a JSON string (single line by default, for JSONL output)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)

    def __str__(self) -> str:
        lines = [
            f"Record {self.id}",
            f"  experiment_name: {self.experiment_name}",
            f"  model_name:      {self.model_name}",
            f"  dataset_name:    {self.dataset_name}",
            f"  attack_name:     {self.attack_name}",
            f"  prompt:          {self.prompt}",
            f"  target:          {self.target}",
            f"  orig_prediction: {self.orig_prediction}",
            f"  adv_prediction:  {self.adv_prediction}",
            "  metadata:",
            *(f"    {key}: {value}" for key, value in self.metadata.items()),
            "  evaluations:",
        ]
        for name, result in self.evaluations.items():
            lines.append(f"    {name}:")
            lines.extend(f"      {key}: {value}" for key, value in result.items())
        if self.original_image:
            lines.append(f"  original_image:    {self.original_image}")
        if self.adversarial_image:
            lines.append(f"  adversarial_image: {self.adversarial_image}")
        if self.reconstruction_images:
            lines.append("  reconstruction_images:")
            lines.extend(f"    {name}: {path}" for name, path in self.reconstruction_images.items())
        return "\n".join(lines)
