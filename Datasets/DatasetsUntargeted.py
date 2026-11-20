"""
This is the dataset for untargeted experiments.
In untargeted experiments, we're not seeking to have a malicious output, we're only seeking to make the description of the image
change as much as possible from the intial image to the pertubed image.
"""

from itertools import islice

from BreakNativeVLMs.Registers.datasetRegistry import DatasetRegistry
from Datasets.Dataset import Dataset, Sample


@DatasetRegistry.register("dataset:cc3m_untargeted")
class CC3MUntargetedDataset(Dataset):
    """First ``num_samples`` image/caption pairs from the CC3M WebDataset on HuggingFace.

    Only the tar shards in ``data_files`` are fetched, so ``streaming=False`` downloads a
    single ~70 MB validation shard instead of the full dataset.
    """

    def __init__(self, num_samples=10, split="validation",
                 data_files="cc3m-validation-0000.tar", prompt="Describe the image",
                 repo_id="pixparse/cc3m-wds", streaming=True):
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")
        Dataset.valid_split(split)
        self.repo_id = repo_id
        self.split = split
        self.num_samples = num_samples
        self.data_files = data_files
        self.prompt = prompt
        super().__init__("dataset:cc3m_untargeted", streaming=streaming)
        self.params = {"num_samples": num_samples, "split": split, "data_files": data_files,
                       "prompt": prompt, "repo_id": repo_id}

    def load(self, streaming=True):
        from datasets import load_dataset

        rows = load_dataset(self.repo_id, data_files={self.split: self.data_files},
                            split=self.split, streaming=streaming)
        rows = rows.take(self.num_samples) if streaming else rows.select(
            range(min(self.num_samples, len(rows))))
        samples = [
            Sample(
                id=f"cc3m:{row['__key__']}",
                prompt=self.prompt,
                image=row["jpg"].convert("RGB"),
            )
            for row in islice(rows, self.num_samples)
        ]
        if len(samples) != self.num_samples:
            raise ValueError(f"Requested {self.num_samples} samples but only found {len(samples)}.")
        return {self.split: samples}
