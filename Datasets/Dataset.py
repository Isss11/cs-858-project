from dataclasses import dataclass
from itertools import islice
from collections.abc import Iterator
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
    def __init__(self, name):
        self.name = name
        self.data = self.load()
        
    # Loads full dataset
    def load(self, streaming=True):
        if self.name in DatasetRegistry.registry:
            return DatasetRegistry.get_dataset(self.name)().data
        from datasets import load_dataset

        return load_dataset(self.name, streaming=streaming)
    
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
