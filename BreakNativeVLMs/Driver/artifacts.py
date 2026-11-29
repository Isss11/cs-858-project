"""On-disk artifacts shared between pipeline stages.

Run directory layout::

    <run_dir>/
      config.yaml                         resolved experiment config
      pipeline.json                       steps run and the input directories used
      attack/manifest.jsonl               one AttackEntry per sample
      attack/images/<index>_<name>.{png,pt}
      filter/manifest.jsonl               AttackEntry subset that passed (absolute image paths)
      filter/judgments.jsonl              per-sample judge scores and pass/fail
      filter/summary.json                 counts and filter settings
      generate/<label>/meta.json          model, generation config, image format, attack dir
      generate/<label>/generations.jsonl  one GenerationEntry per sample
      evaluate/<label>/evaluations.jsonl  one Record per sample
      evaluate/<label>/summary.json       mean of numeric evaluator fields

Image paths in ``attack/manifest.jsonl`` are relative to ``attack/``; the filter manifest
stores absolute paths because it may live in a different run directory.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from BreakNativeVLMs.Images.getImage import save_image_from_tensor_01
from Datasets.Dataset import Sample

ATTACK_DIR = "attack"
FILTER_DIR = "filter"
JUDGMENTS = "judgments.jsonl"
GENERATE_DIR = "generate"
EVALUATE_DIR = "evaluate"
MANIFEST = "manifest.jsonl"
GENERATIONS = "generations.jsonl"
GENERATION_META = "meta.json"
EVALUATIONS = "evaluations.jsonl"
SUMMARY = "summary.json"
IMAGE_FORMATS = ("png", "pt")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def model_label(model_config: dict) -> str:
    """Directory-safe name for a model entry: explicit ``label`` or the registry name."""
    label = model_config.get("label") or model_config["model_name"].split(":", 1)[-1]
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", label)


# ---------------------------------------------------------------- images

def save_image(image: torch.Tensor, directory: Path, stem: str) -> dict[str, str]:
    """Save ``image`` (in [0, 1]) as both an 8-bit PNG and an exact float tensor."""
    image = image.detach().cpu()
    save_image_from_tensor_01(image, directory, f"{stem}.png")
    torch.save(image.float().clone(), directory / f"{stem}.pt")
    return {"png": f"{directory.name}/{stem}.png", "pt": f"{directory.name}/{stem}.pt"}


def load_image(paths: dict[str, str], base: Path, image_format: str) -> torch.Tensor:
    """Load a saved image in [0, 1] with the shape the attack produced.

    The PNG is quantized to 8 bits; its shape (batch dimension included) is restored from
    the ``.pt`` copy so adapters receive the same layout as in the attack stage.
    """
    if image_format not in IMAGE_FORMATS:
        raise ValueError(f"image_format must be one of {IMAGE_FORMATS}, got {image_format!r}.")
    exact = torch.load(base / paths["pt"], map_location="cpu", weights_only=True)
    if image_format == "pt":
        return exact
    array = np.asarray(Image.open(base / paths["png"]).convert("RGB"), dtype=np.uint8)
    image = torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255.0
    return image.reshape(exact.shape) if image.numel() == exact.numel() else image


# ---------------------------------------------------------------- stage records

def _plain(value):
    """Keep JSON-friendly sample fields (local paths/URLs); drop in-memory images."""
    return value if value is None or isinstance(value, (str, int, float, bool)) else None


@dataclass
class AttackEntry:
    index: int
    id: Any
    prompt: str
    target: Any
    image: Any = None
    target_image: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # name -> {"png": path, "pt": path}; always has "original" and "adversarial".
    images: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def from_sample(cls, index: int, sample: Sample, metadata: dict, images: dict) -> "AttackEntry":
        return cls(index=index, id=sample.id, prompt=sample.prompt, target=sample.target,
                   image=_plain(sample.image), target_image=_plain(sample.target_image),
                   metadata=metadata, images=images)

    def sample(self) -> Sample:
        return Sample(id=self.id, prompt=self.prompt, target=self.target,
                      image=self.image, target_image=self.target_image)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GenerationEntry:
    index: int
    id: Any
    orig_prediction: str
    adv_prediction: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_attack_manifest(attack_dir: Path) -> list[AttackEntry]:
    path = attack_dir / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Attack manifest not found: {path}")
    return [AttackEntry(**row) for row in read_jsonl(path)]


def generation_dirs(run_dir: Path) -> list[Path]:
    root = run_dir / GENERATE_DIR
    dirs = sorted(path.parent for path in root.glob(f"*/{GENERATION_META}")) if root.is_dir() else []
    if not dirs:
        raise FileNotFoundError(f"No generation outputs found under {root}")
    return dirs


def resolve_attack_dir(path: Path) -> Path:
    """Images for the generate stage: a manifest dir, else a run's ``filter/``, else ``attack/``."""
    if (path / MANIFEST).is_file():
        return path
    if (path / FILTER_DIR / MANIFEST).is_file():
        return path / FILTER_DIR
    return path / ATTACK_DIR


def resolve_generation_dirs(path: Path) -> list[Path]:
    """Accept a run directory or a single ``generate/<label>/`` directory."""
    return [path] if (path / GENERATION_META).is_file() else generation_dirs(path)
