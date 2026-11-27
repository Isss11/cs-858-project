"""Run the attack → generate → evaluate pipeline described by an experiment YAML.

``pipeline.steps`` is a contiguous, ordered subset of ``STEPS``. A run that starts after
``attack`` reads ``generate.input_dir``; one that starts at ``evaluate`` reads
``evaluate.input_dir``. Each run writes a new timestamped directory under
``experiment.output_dir`` (see ``artifacts`` for the layout).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from BreakNativeVLMs.Driver import artifacts as art
from BreakNativeVLMs.Driver.stages import project_path, run_attack, run_evaluate, run_generate

STEPS = ("attack", "generate", "evaluate")


def validate_steps(config: dict) -> list[str]:
    steps = list((config.get("pipeline") or {}).get("steps") or [])
    if not steps:
        raise ValueError(f"Set pipeline.steps to a non-empty, ordered subset of {list(STEPS)}.")
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"Unknown pipeline steps {unknown}; choose from {list(STEPS)}.")
    start = STEPS.index(steps[0])
    # [attack, evaluate] skips generate: it scores attack.predict_on_source outputs only.
    source_only = steps == ["attack", "evaluate"] and (config.get("attack") or {}).get("predict_on_source")
    if steps != list(STEPS[start:start + len(steps)]) and not source_only:
        raise ValueError(f"pipeline.steps must be contiguous and in order {list(STEPS)} "
                         f"([attack, evaluate] needs attack.predict_on_source: true), got {steps}.")
    for step in steps:
        if step not in config:
            raise ValueError(f"pipeline.steps includes {step!r} but the {step!r} section is missing.")
    return steps


def _input_dir(config: dict, step: str) -> Path:
    value = (config.get(step) or {}).get("input_dir")
    if not value:
        raise ValueError(f"{step}.input_dir is required when {step!r} is the first pipeline step.")
    path = project_path(value)
    if not path.is_dir():
        raise FileNotFoundError(f"{step}.input_dir does not exist: {path}")
    return path


def run(config: dict) -> Path:
    steps = validate_steps(config)
    experiment = config.get("experiment") or {}
    verbose = experiment.get("verbose", False)

    # Resolve inputs before creating the run directory so bad paths fail fast.
    inputs = {}
    if steps[0] == "generate":
        inputs["attack_dir"] = art.resolve_attack_dir(_input_dir(config, "generate"))
        art.read_attack_manifest(inputs["attack_dir"])
    elif steps[0] == "evaluate":
        inputs["generation_dirs"] = art.resolve_generation_dirs(_input_dir(config, "evaluate"))

    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    run_dir = project_path(experiment["output_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    art.write_json(run_dir / "pipeline.json", {
        "steps": steps,
        "inputs": {key: [str(p) for p in value] if isinstance(value, list) else str(value)
                   for key, value in inputs.items()},
    })
    if verbose:
        print(f"Run directory: {run_dir}\nSteps: {steps}")

    attack_dir = inputs.get("attack_dir")
    generation_dirs = inputs.get("generation_dirs")
    if "attack" in steps:
        attack_dir = run_attack(config["attack"], run_dir, verbose)
    if "generate" in steps:
        run_generate(config["generate"], attack_dir, run_dir, verbose)
    if steps[0] != "evaluate":
        # Every generate/<label>/ of this run, including attack.predict_on_source outputs.
        generation_dirs = art.generation_dirs(run_dir) if "evaluate" in steps else None
    if "evaluate" in steps:
        run_evaluate(config["evaluate"], generation_dirs, run_dir, verbose)
    return run_dir
