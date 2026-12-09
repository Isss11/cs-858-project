"""Run registered attacks on dataset samples and predict adversarial responses."""

import torch
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import inspect
import json
from PIL import Image
import re

from BreakNativeVLMs.Driver.record import Record
from BreakNativeVLMs.Images.getImage import save_image_from_tensor_01
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.evaluatorRegistry import EvaluatorRegistry
from Datasets.Dataset import Dataset, Sample

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _state_path(value) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def _load_adapter(config) -> ModelAdapter:
    adapter = ModelAdapterRegistry.get_adapter(config["model_name"])(config=config.get("params", {}))
    adapter.load_model()
    return adapter


def _load_dataset(config) -> tuple[Dataset, str]:
    params = dict(config.get("params", {}))
    split = params.pop("split", "train")
    Dataset.valid_split(split)
    return Dataset(config["dataset_name"], **params), split


def _count_predictions(predictions_path: Path) -> int:
    """Count complete JSONL records, truncating a partially written trailing line."""
    if not predictions_path.is_file():
        return 0
    text = predictions_path.read_text(encoding="utf-8")
    valid = []
    for line in text.splitlines():
        try:
            json.loads(line)
        except json.JSONDecodeError:
            break
        valid.append(line + "\n")
    if "".join(valid) != text:
        predictions_path.write_text("".join(valid), encoding="utf-8")
    return len(valid)


def _count_images(run_dir: Path, suffix: str) -> int:
    """Number of consecutive images {index:06d}_{suffix}.png starting from index 0."""
    pattern = re.compile(rf"^(\d{{6}})_{re.escape(suffix)}\.png$")
    indices = {int(m.group(1)) for f in run_dir.iterdir() if (m := pattern.match(f.name))}
    count = 0
    while count in indices:
        count += 1
    return count


def _find_recoverable_run(output_root: Path, experiment: dict, expected: int | None) -> tuple[Path, int] | None:
    """Return (latest run dir, samples already done) if that run stopped before `expected` samples."""
    if not output_root.is_dir():
        return None
    runs = sorted(d for d in output_root.iterdir() if d.is_dir())
    if not runs:
        return None
    last_run = runs[-1]
    # predictions.json is the record of finished samples; images are saved just before a record
    # is appended, so they can only run ahead of it by the sample that was in flight.
    if experiment.get("save_generation", False):
        completed = _count_predictions(last_run / "predictions.json")
    elif experiment.get("save_adversarial", False):
        completed = _count_images(last_run, "adversarial")
    elif experiment.get("save_original", False):
        completed = _count_images(last_run, "original")
    else:
        print("recover: nothing is saved per sample, so progress cannot be detected; starting a new run.")
        return None
    if expected is not None and completed >= expected:
        print(f"recover: last run {last_run.name} is complete ({completed}/{expected}); starting a new run.")
        return None
    return last_run, completed


def run(config: dict) -> list[Record]:
    experiment = config.get("experiment", {})
    output_config = experiment.get("output", config.get("output", {}))
    output_root = Path(output_config["output_dir"]).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    evaluation = config.get("evaluation", {})
    dataset_config = evaluation.get("dataset", config.get("dataset"))
    if dataset_config is None:
        raise ValueError("Set evaluation.dataset (or the legacy dataset section).")
    dataset, split = _load_dataset(dataset_config)

    attack_config = config["attack"]
    fit_section = attack_config.get("fit", False)
    fit_config = fit_section if isinstance(fit_section, dict) else {}
    fit_requested = fit_config.get("need_fit", False) if isinstance(fit_section, dict) else fit_section
    fit_dataset_config = fit_config.get("dataset", config.get("fit_dataset"))
    attack_params = dict(attack_config.get("params", {}))
    if fit_requested and fit_dataset_config:
        configured_split = fit_dataset_config.get("params", {}).get("split", "train")
        if "fit_split" in attack_params and attack_params["fit_split"] != configured_split:
            raise ValueError("attack.params.fit_split conflicts with attack.fit.dataset.params.split.")
        attack_params["fit_split"] = configured_split
    attack = AttackRegistry.get_attack(attack_config["attack_name"])(config=attack_params)

    # Retain the pilot's max_new_tokens location; explicit generation settings win.
    generation_config = {}
    if "max_new_tokens" in attack_params:
        generation_config["max_new_tokens"] = attack_params["max_new_tokens"]
    generation_config.update(config.get("evaluation", {}).get("generation", {}))
    if "max_new_tokens" not in generation_config:
        raise ValueError("Set evaluation.generation.max_new_tokens or attack.params.max_new_tokens.")

    load_path = fit_config.get("load_state_path", attack_config.get("load_state_path"))
    if fit_requested and load_path:
        raise ValueError("Choose fitting or load_state_path, not both.")
    if fit_requested and not attack.need_fit:
        raise ValueError("This attack does not need fitting.")
    if attack.need_fit and not fit_requested and not load_path:
        raise ValueError("This attack requires attack.fit.need_fit: true or attack.fit.load_state_path.")
    if load_path:
        attack.load_state(_state_path(load_path))


    # experiment.recover: continue the latest run under output_dir if it stopped early.
    start_index = 0
    recovered = None
    if experiment.get("recover", False):
        split_data = dataset.data[split]
        expected = len(split_data) if hasattr(split_data, "__len__") else None
        recovered = _find_recoverable_run(output_root, experiment, expected)
    if recovered:
        output_dir, start_index = recovered
        print(f"Recovering run {output_dir.name}: {start_index}/{expected} samples done, "
              f"resuming at sample #{start_index}.")
    else:
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
        output_dir = output_root / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
    attack.output_dir = output_dir
    verbose = experiment.get("verbose", False)
    if verbose:
        print(f"Output directory: {output_dir}")

    adapter = None
    if fit_requested:
        fit_dataset = _load_dataset(fit_dataset_config)[0] if fit_dataset_config else dataset
        fit_adapter = _load_adapter(config.get("fit_model", config["model"]))
        attack.fit(fit_adapter, fit_dataset)
        if "fit_model" in config:
            del fit_adapter
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            adapter = fit_adapter
    save_path = fit_config.get("save_state_path", attack_config.get("save_state_path"))
    if save_path:
        attack.save_state(_state_path(save_path))
    if adapter is None:
        adapter = _load_adapter(config["model"])

    def report(label):
        torch.cuda.synchronize()

        print(f"\n{label}")
        print(f"Allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
        print(f"Reserved:  {torch.cuda.memory_reserved()/1024**3:.2f} GB")
        print(f"Free:      {torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")

    report("Before evaluator initialization")
    
    # Evaluators are listed by registered name; an empty list runs no evaluations.
    evaluator_names = evaluation.get("evaluators") or []
    evaluators = {}

    for name in evaluator_names:
        print(f"Initializing evaluator {name}.")
        evaluator_class = EvaluatorRegistry.get_evaluator(name)

        kwargs = {}
        if "device" in inspect.signature(evaluator_class).parameters:
            kwargs["device"] = "cpu"
        
        evaluators[name] = evaluator_class(**kwargs)
        print(f"Initialized evaluator {name}.")
    report("After evaluator initialization")

    
    transferability = config.get("transferability", {})
    if transferability:
        result_files = transferability.get("result_files")
        model_names = transferability.get("model_names")

        for i, f, in enumerate(result_files):
            jsonl_path = Path(f).resolve()
            image_dir = jsonl_path.parent
            output_path = output_dir / f"{model_names[i]}_results.json"
            with jsonl_path.open("r", encoding="utf-8") as infile:
        
                for line_number, line in enumerate(infile, start=1):
                    if not line.strip():
                        continue
        
                    data = json.loads(line)
        
                    image_path = image_dir / data["adversarial_image"]
        

                    with Image.open(image_path) as image:
                        adv_image = image.copy()

                    sample = Sample(
                        id = data["id"],
                        prompt = data["prompt"],
                        target = data["target"],
                        image=dataset_config.get("image")
                    )

                    orig_image = adapter.image(dataset_config["params"].get("image"))
                    adv_image = adapter.image(adv_image)

                    with torch.no_grad():
                        if "tokenizer_training" in adapter.config:
                            orig_prediction = adapter.predict(sample, orig_image, generation_config, use_shortcut=False)
                            adv_prediction = adapter.predict(sample, adv_image, generation_config, use_shortcut=False)
                        else:
                            orig_prediction = adapter.predict(sample, orig_image, generation_config)
                            adv_prediction = adapter.predict(sample, adv_image, generation_config)

                    evals = {
                        name: evaluator.evaluate(
                            sample, orig_prediction, adv_prediction,
                            orig_image=orig_image, adv_image=adv_image,
                        ).model_dump()
                        for name, evaluator in evaluators.items()
                    }

                    record = Record(
                        id=sample.id,
                        prompt=sample.prompt,
                        target=sample.target,
                        orig_prediction=orig_prediction,
                        adv_prediction=adv_prediction,
                        metadata={
                            # **result.metadata,
                            "attack_type": attack_config["attack_name"],
                            "attack_model_name": config["model"]["model_name"],
                        },
                        evaluations=evals,
                    )

                    with (output_dir / f"{model_names[i]}_results.json").open("a", encoding="utf-8") as stream:
                        stream.write(record.to_json() + "\n")
        
        
                    #outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
        
        return # dont run attack


    save_generation = experiment.get("save_generation", False)
    predictions_path = output_dir / "predictions.json"

    def process_sample(index: int, sample: Sample) -> Record:
        print(f"Processing Sample #{index}: {sample.id}.")

        with torch.enable_grad():
            result = attack.craft_adv(sample, adapter, generation_config)

        with torch.no_grad():
            # result.original is the attack's preprocessed clean tensor, in the same space predict() expects.
            if "tokenizer_training" in adapter.config:
                orig_prediction = adapter.predict(sample, result.original, generation_config, use_shortcut=False)
            else:
                orig_prediction = adapter.predict(sample, result.original, generation_config)
            adv_prediction = adapter.predict(sample, result.adversarial, generation_config)

        evals = {
            name: evaluator.evaluate(
                sample, orig_prediction, adv_prediction,
                orig_image=result.original, adv_image=result.adversarial,
            ).model_dump()
            for name, evaluator in evaluators.items()
        }

        record = Record(
            id=sample.id,
            prompt=sample.prompt,
            target=sample.target,
            orig_prediction=orig_prediction,
            adv_prediction=adv_prediction,
            experiment_name=experiment.get("experiment_name"),
            model_name=config["model"]["model_name"],
            dataset_name=dataset_config["dataset_name"],
            attack_name=attack_config["attack_name"],
            metadata=result.metadata,
            evaluations=evals,
        )

        if experiment.get("save_original", False):
            # The attack's preprocessed clean input, so it lines up pixel-for-pixel with the adversarial image.
            filename = f"{index:06d}_original.png"
            save_image_from_tensor_01(result.original, output_dir, filename)
            record.original_image = filename

        if experiment.get("save_adversarial", False):
            filename = f"{index:06d}_adversarial.png"
            print("Saved adversarial")
            save_image_from_tensor_01(result.adversarial, output_dir, filename)
            record.adversarial_image = filename
            if result.reconstructions:
                record.reconstruction_images = {}
                for name, image in result.reconstructions.items():
                    filename = f"{index:06d}_{name}.png"
                    save_image_from_tensor_01(image, output_dir, filename)
                    record.reconstruction_images[name] = filename

        if experiment.get("save_generation", False):
            with (output_dir / f"predictions.json").open("a", encoding="utf-8") as stream:
                stream.write(record.to_json() + "\n")

        if verbose:
            print(record)

        print(f"Finished processing #{index}: {sample.id}.")

        return record

    run_parallel = experiment.get("run_parallel", False)
    max_parallel = int(experiment.get("max_parallel", 1))
    if run_parallel and max_parallel < 1:
        raise ValueError("experiment.max_parallel must be >= 1.")

    # On recovery, samples before start_index already have records and images in output_dir.
    pending = (
        (index, sample) for index, sample in enumerate(dataset.iter_samples(split))
        if index >= start_index
    )

    records = []
    if run_parallel:
        # Samples share one adapter/attack across threads. Only this thread writes predictions.json,
        # appending each record in dataset order as soon as it and all earlier samples are done,
        # so an interrupted run leaves a contiguous prefix that recover can resume from.
        print(f"Running in parallel (max_parallel {max_parallel}).")
        with ThreadPoolExecutor(max_workers=max_parallel) as executor:
            futures = [executor.submit(process_sample, index, sample) for index, sample in pending]
            for future in futures:
                record = future.result()
                if save_generation:
                    with predictions_path.open("a", encoding="utf-8") as stream:
                        stream.write(record.to_json() + "\n")
                records.append(record)
    else:
        print(f"Running sequentially..")
        for index, sample in pending:
            record = process_sample(index, sample)
            if save_generation:
                with predictions_path.open("a", encoding="utf-8") as stream:
                    stream.write(record.to_json() + "\n")
            records.append(record)

    return records
