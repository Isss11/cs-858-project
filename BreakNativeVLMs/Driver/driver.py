"""Run registered attacks on dataset samples and predict adversarial responses."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch

from BreakNativeVLMs.Images.getImage import save_image_from_tensor_01
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapterRegistry
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from Datasets.Dataset import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run(config: dict) -> list[dict]:
    experiment = config.get("experiment", {})
    output_config = experiment.get("output", config.get("output", {}))
    output_root = Path(output_config["output_dir"]).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    dataset_config = config["dataset"]
    split = dataset_config.get("params", {}).get("split", "train")
    Dataset.valid_split(split)
    dataset = Dataset(dataset_config["dataset_name"])

    attack_config = config["attack"]
    attack_params = attack_config.get("params", {})
    attack = AttackRegistry.get_attack(attack_config["attack_name"])(config=attack_params)

    # Retain the pilot's max_new_tokens location; explicit generation settings win.
    generation_config = {}
    if "max_new_tokens" in attack_params:
        generation_config["max_new_tokens"] = attack_params["max_new_tokens"]
    generation_config.update(config.get("evaluation", {}).get("generation", {}))
    if "max_new_tokens" not in generation_config:
        raise ValueError("Set evaluation.generation.max_new_tokens or attack.params.max_new_tokens.")

    model_config = config["model"]
    model_params = model_config.get("params", {})
    adapter = ModelAdapterRegistry.get_adapter(model_config["model_name"])(config=model_params)
    adapter.load_model(model_params)

    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    attack.output_dir = output_dir
    verbose = experiment.get("verbose", False)
    if verbose:
        print(f"Output directory: {output_dir}")

    records = []
    for index, sample in enumerate(dataset.iter_samples(split)):
        with torch.enable_grad():
            result = attack.craft_adv(sample, adapter, generation_config)
        with torch.no_grad():
            prediction = adapter.predict(sample, result.adversarial, generation_config)

        record = {
            "id": sample.id,
            "prompt": sample.prompt,
            "target": sample.target,
            "prediction": prediction,
            "metadata": result.metadata,
        }
        if experiment.get("save_adversarial", False):
            filename = f"{index:06d}_adversarial.png"
            save_image_from_tensor_01(result.adversarial, output_dir, filename)
            record["adversarial_image"] = filename
        if experiment.get("save_generation", False):
            with (output_dir / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if verbose:
            print(f"{sample.id}: {prediction}")
        records.append(record)

    return records
