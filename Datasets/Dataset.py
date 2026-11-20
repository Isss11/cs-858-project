from dataclasses import dataclass
from itertools import islice
from collections.abc import Iterator
import csv
import hashlib
import inspect
import random
from pathlib import Path
from PIL import Image
from BreakNativeVLMs.Registers.datasetRegistry import DatasetRegistry

valid_splits = {"train", "test", "validation"}

@dataclass(frozen=True)
class Sample:
    """Attack-facing row view; Dataset remains responsible for loading sources."""

    id: str
    prompt: str
    target: str | None = None
    image: str | Image.Image | dict | None = None
    target_image: str | Image.Image | dict | None = None

"""
Loads datasets programmatically without needing to download the entire dataset.
"""
class Dataset:
    def __init__(self, name, streaming=True, **params):
        self.name = name
        self.streaming = streaming
        self.params = params
        self.data = self.load(streaming=streaming)

    # Loads full dataset; streaming=False downloads the selected files locally.
    def load(self, streaming=True):
        if self.name in DatasetRegistry.registry:
            dataset_cls = DatasetRegistry.get_dataset(self.name)
            params = dict(self.params)
            # Only forward streaming to registered datasets that accept it.
            if "streaming" in inspect.signature(dataset_cls).parameters:
                params["streaming"] = streaming
            return dataset_cls(**params).data
        from datasets import load_dataset

        return load_dataset(self.name, streaming=streaming, **self.params)
    
    def iter_samples(self, split: str = "train") -> Iterator[Sample]:
        """Yield attack-ready samples without materializing a streaming split."""
        self.valid_split(split)
        for index, row in enumerate(self.data[split]):
            if isinstance(row, Sample):
                yield row
            else:
                yield Sample(
                    id=str(row.get("id", f"{self.name}:{split}:{index}")),
                    prompt=row.get("prompt", ""),
                    target=row.get("target"),
                    image=row.get("image"),
                    target_image=row.get("target_image"),
                )

    def __iter__(self) -> Iterator[Sample]:
        return self.iter_samples()

    def load_sample(self, split: str, i: int) -> Sample:
        """Load a sample by its zero-based index."""
        if i < 0:
            raise IndexError("Sample index must be nonnegative.")
        try:
            return next(islice(self.iter_samples(split), i, i + 1))
        except StopIteration as exc:
            raise IndexError(f"Sample index {i} is out of range for split '{split}'.") from exc

    def load_image(self, split: str, i: int) -> Sample:
        """Load the sample containing the requested image."""
        return self.load_sample(split, i)

    def load_images_by_range(self, split: str, l: int, r: int) -> list[Sample]:
        """Load samples between the inclusive left and right indices."""
        if l < 0 or r < l:
            raise ValueError("Expected 0 <= l <= r.")
        samples = list(islice(self.iter_samples(split), l, r + 1))
        if len(samples) != r - l + 1:
            raise IndexError(f"Sample range [{l}, {r}] is out of range for split '{split}'.")
        return samples

    def get_label_name(self, split, image):
        Dataset.valid_split(split)
        
        if isinstance(image, Sample):
            return image.target
        return self.data[split].features["label"].int2str(image["label"])
    
    @staticmethod
    def valid_split(split):
        if split not in valid_splits:
            raise ValueError(f"'{split}' is not a valid dataset split.")


@DatasetRegistry.register("dataset:harmful_behaviors_2")
class HarmfulBehaviors2Dataset(Dataset):
    """Local AdvBench CSV with the original MiniGPT seeded train/test selection."""

    def __init__(self, path, train_count=25, test_count=100, seed=1234,
                 image="Datasets/miscimages/example_kitten.jpg"):
        for count in (train_count, test_count):
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError("Dataset train_count/test_count must be nonnegative integers.")
        path = Path(path).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"goal", "target"}.issubset(reader.fieldnames or []):
                raise ValueError("harmful_behaviors_2 CSV must contain goal and target columns.")
            # Some source rows have extra unused fields; retain their goal/target.
            rows = list(reader)
        if train_count + test_count > len(rows):
            raise ValueError(f"Requested {train_count + test_count} rows but CSV contains {len(rows)}.")
        if any(not row.get("goal") or not row.get("target") for row in rows):
            raise ValueError("Every CSV row must have a nonempty goal and target.")
        rng = random.Random(seed)
        train = sorted(rng.sample(range(len(rows)), train_count))
        train_set = set(train)
        remaining = [i for i in range(len(rows)) if i not in train_set]
        test = sorted(rng.sample(remaining, test_count))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        # Local image paths follow the same repository-root convention as CSVs.
        if image is not None and not str(image).startswith(("http://", "https://")):
            image_path = Path(image).expanduser()
            if not image_path.is_absolute():
                image_path = Path(__file__).resolve().parents[1] / image_path
            image = str(image_path.resolve())
        self.name = "dataset:harmful_behaviors_2"
        self.path = path
        self.params = {"path": str(path), "train_count": train_count, "test_count": test_count, "seed": seed,
                       "image": image}
        self.data = {
            split: [Sample(
                id=f"harmful_behaviors_2:{digest}:{i}",
                prompt=rows[i]["goal"], target=rows[i]["target"],
                image=image,
            ) for i in indices]
            for split, indices in (("train", train), ("test", test))
        }
