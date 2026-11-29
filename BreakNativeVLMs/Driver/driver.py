"""Run registered attacks on dataset samples and predict adversarial responses."""

import torch
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import inspect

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
            kwargs["device"] = "cuda"
        
        evaluators[name] = evaluator_class(**kwargs)
        print(f"Initialized evaluator {name}.")
    report("After evaluator initialization")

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

        if verbose:
            print(record)

        print(f"Finished processing #{index}: {sample.id}.")

        return record

    run_parallel = experiment.get("run_parallel", False)
    max_parallel = int(experiment.get("max_parallel", 1))
    if run_parallel and max_parallel < 1:
        raise ValueError("experiment.max_parallel must be >= 1.")

    records = []
    if run_parallel:
        # Samples share one adapter/attack across threads; records are written once at the end, in
        # dataset order, so concurrent workers never touch predictions.json.
        print(f"Running in parallel (max_parallel {max_parallel}).")
        with ThreadPoolExecutor(max_workers=max_parallel) as executor:
            futures = [
                executor.submit(process_sample, index, sample)
                for index, sample in enumerate(dataset.iter_samples(split))
            ]
            records = [future.result() for future in futures]
        if save_generation:
            with predictions_path.open("a", encoding="utf-8") as stream:
                stream.writelines(record.to_json() + "\n" for record in records)
    else:
        print(f"Running sequentially..")
        for index, sample in enumerate(dataset.iter_samples(split)):
            record = process_sample(index, sample)
            if save_generation:
                with predictions_path.open("a", encoding="utf-8") as stream:
                    stream.write(record.to_json() + "\n")
            records.append(record)

    return records
