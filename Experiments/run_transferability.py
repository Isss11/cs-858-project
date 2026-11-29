"""Measure how untargeted_advbench adversarial images transfer to the other experiments' models."""
import argparse
import json
import sys
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from run_driver import ATTACK_MODULES, EVALUATOR_MODULES, EXPERIMENTS_DIR, MODEL_MODULES, PROJECT_ROOT

BENCH_OUTPUTS_DIR = EXPERIMENTS_DIR / "outputs" / "untargeted_advbench_1"
BENCH_CONFIGS_DIR = EXPERIMENTS_DIR / "configs" / "untargeted_advbench"
RESULTS_DIR = EXPERIMENTS_DIR / "outputs" / "transferability"


def load_images(outputs_dir: Path) -> dict[str, list[dict]]:
    """experiment_name -> (original, adversarial) pairs from the experiment's most recent run."""
    images = {}
    for experiment_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        # Run directories are named by UTC timestamp, so the last one is the newest.
        runs = sorted(path for path in experiment_dir.iterdir() if (path / "predictions.json").is_file())
        if not runs:
            print(f"Skipping {experiment_dir.name}: no run with predictions.json.")
            continue
        run_dir = runs[-1]
        pairs = []
        experiment_name = experiment_dir.name
        with (run_dir / "predictions.json").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "original_image" not in record or "adversarial_image" not in record:
                    continue
                experiment_name = record.get("experiment_name") or experiment_name
                pairs.append({
                    "id": record["id"],
                    "prompt": record["prompt"],
                    "target": record.get("target"),
                    "original": Image.open(run_dir / record["original_image"]).convert("RGB"),
                    "adversarial": Image.open(run_dir / record["adversarial_image"]).convert("RGB"),
                    "model_name": record.get("model_name"),
                    "attack_name": record.get("attack_name"),
                    "loss_type": record.get("metadata", {}).get("loss_type"),
                    "source_orig_prediction": record.get("orig_prediction"),
                    "source_adv_prediction": record.get("adv_prediction"),
                    "run_dir": str(run_dir),
                })
        if not pairs:
            print(f"Skipping {experiment_dir.name}: {run_dir.name} saved no original/adversarial pairs.")
            continue
        images[experiment_name] = pairs
        print(f"Loaded {len(pairs)} pair(s) for {experiment_name} from {run_dir.relative_to(PROJECT_ROOT)}.")
    return images


def load_configs(configs_dir: Path, experiment_names) -> dict[str, dict]:
    """experiment_name -> parsed YAML, for the configs whose experiment_name is in experiment_names."""
    configs = {}
    for config_path in sorted(configs_dir.rglob("*.yaml")):
        with config_path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        name = (config or {}).get("experiment", {}).get("experiment_name")
        if name not in experiment_names:
            continue
        if name in configs:
            raise ValueError(f"Two configs share experiment_name {name!r}: see {config_path}.")
        configs[name] = config
    return configs


def unique_model_targets(configs: dict, names: list[str]) -> list[str]:
    """One target configuration per model, in order.

    Configs that share a model (e.g. *_low/_medium/_high) differ only in attack strength
    (eps/alpha/steps), which shapes how adversarial images are crafted but not how a target scores
    them, so evaluating each would produce identical rows. The scoring-relevant settings must
    still agree; otherwise the first config would silently stand in for a different setup.
    """
    chosen = {}
    for name in names:
        config = configs[name]
        model_name = config["model"]["model_name"]
        params = config["attack"].get("params", {})
        scoring = (
            json.dumps(config["model"], sort_keys=True, default=str),
            config["attack"]["attack_name"],
            params.get("loss_type"),
            params.get("image_dim"),
            json.dumps(config.get("evaluation", {}).get("generation", {}), sort_keys=True),
        )
        if model_name not in chosen:
            chosen[model_name] = (name, scoring)
        elif chosen[model_name][1] != scoring:
            raise ValueError(
                f"{name} and {chosen[model_name][0]} use {model_name} but score it differently "
                "(model params, attack, loss_type, image_dim or generation); pass one via --targets."
            )
    return [name for name, _ in chosen.values()]


def import_plugins(configs: dict, evaluator_names: list[str]) -> None:
    selected = [(name, EVALUATOR_MODULES) for name in evaluator_names]
    for config in configs.values():
        selected.append((config["model"]["model_name"], MODEL_MODULES))
        selected.append((config["attack"]["attack_name"], ATTACK_MODULES))
    for name, modules in selected:
        if name not in modules:
            raise ValueError(f"No plugin module configured for {name!r}.")
        import_module(modules[name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", help="Only transfer these experiments' images (default: all).")
    parser.add_argument("--targets", nargs="+", help="Only evaluate on these experiments' models (default: all).")
    parser.add_argument("--output", help="CSV path for the results (default: Experiments/outputs/transferability/<timestamp>.csv).")
    parser.add_argument("--verbose", action="store_true", help="Print every result row.")
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT_ROOT))

    images = load_images(BENCH_OUTPUTS_DIR)
    configs = load_configs(BENCH_CONFIGS_DIR, images.keys())
    for name in sorted(set(images) - set(configs)):
        print(f"Skipping {name}: no config under {BENCH_CONFIGS_DIR.relative_to(PROJECT_ROOT)}.")
        del images[name]

    for flag, names in (("--sources", args.sources), ("--targets", args.targets)):
        unknown = set(names or []) - set(configs)
        if unknown:
            raise ValueError(f"{flag} has unknown experiments: {sorted(unknown)}. Known: {sorted(configs)}.")
    source_images = {name: images[name] for name in (args.sources or images)}
    targets = unique_model_targets(configs, args.targets or list(configs))

    from transferability import TRANSFER_EVALUATORS, run

    import_plugins(configs, TRANSFER_EVALUATORS)

    output_path = Path(args.output).expanduser() if args.output else (
        RESULTS_DIR / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + ".csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Target-first: each target model is loaded once and scores every other-model source.
    results = []
    for configuration_name in targets:
        results.append(run(source_images, configs, configuration_name, verbose=args.verbose))
        # Rewrite after each target so a crash keeps the finished targets.
        pd.concat(results, ignore_index=True).to_csv(output_path, index=False)
        print(f"Saved results through target {configuration_name} to {output_path}.")

    df = pd.concat(results, ignore_index=True)
    if df.empty:
        print("No cross-model pairs to evaluate.")
        return
    summary_columns = [column for column in ("loss", "sem_sim_score", "clip_cosine_score", "bertscore_score")
                       if column in df]
    print(df.groupby(["source_experiment", "target_model"])[summary_columns].mean().to_string())


if __name__ == "__main__":
    main()
