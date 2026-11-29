"""Run an experiment pipeline (attack → filter → generate → evaluate) from a YAML config."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

import yaml

USER = "Dominik" # Change this when you run to your name so we dont always have conflicts.....
EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
CONFIG_DIR = EXPERIMENTS_DIR / "configs"
CONFIG_SELECTION_FILE = EXPERIMENTS_DIR / "SELECTED_CONFIG"

MODEL_MODULES = {
    "model:minigpt4-vicuna-7b": "BreakNativeVLMs.Models.load_minigpt",
    "model:llava-1.5-7b-lora": "BreakNativeVLMs.Models.load_adapter_models",
    "model:fuyu-8b": "BreakNativeVLMs.Models.load_models",
    "model:clip-vit-b-16": "BreakNativeVLMs.Models.load_CLIP_encoders",
    "model:janus-pro-7b": "BreakNativeVLMs.Models.load_models",
    "model:chameleon-7b-shortcut": "BreakNativeVLMs.Models.load_models",
    "model:unitok-mllm-7b": "BreakNativeVLMs.Models.load_unitok_mllm",
    "model:qwen3-vl-8b": "BreakNativeVLMs.Models.load_chat_vlms",
    "model:llama-3.2-11b-vision": "BreakNativeVLMs.Models.load_chat_vlms",
}
ATTACK_MODULES = {
    "attack:prequant_unitok": "BreakNativeVLMs.Attacks.Tokenizer_Attacks.unitok_tokenizer_attack",
    "attack:unitok_mllm_caption": "BreakNativeVLMs.Attacks.Tokenizer_Attacks.unitok_tokenizer_attack",
    "attack:v1_mprompt": "BreakNativeVLMs.Attacks.NativeVLM_Attacks.MIniGPT.v1_mprompt",
    "attack:pgd_vlm_image": "BreakNativeVLMs.Attacks.NativeVLM_Attacks.PatchBased.vlm_image_attacks",
    "attack:pgd_llava_adapter_image": "BreakNativeVLMs.Attacks.NativeVLM_Attacks.PatchBased.vlm_image_attacks",
    "attack:pgd_fuyu_image": "BreakNativeVLMs.Attacks.NativeVLM_Attacks.PatchBased.vlm_image_attacks",
    "attack:pgd_clip": "BreakNativeVLMs.Attacks.CLIP_Attacks.clip_encoder_attack",
}
EVALUATOR_MODULES = {
    "evaluator:harmful_helpful": "Evaluation.HarmfulHelpfulJudge",
    "evaluator:clip_cosine": "Evaluation.CLIPCosine",
    "evaluator:sem_sim": "Evaluation.SemSimJudge",
    "evaluator:bertscore": "Evaluation.BERTScore",
}


def selected_plugins(config: dict, steps: list[str]) -> list[tuple[str, dict]]:
    """Registry names to import, limited to the stages that will run."""
    plugins = []
    if "attack" in steps:
        attack = config["attack"]
        plugins.append((attack["model"]["model_name"], MODEL_MODULES))
        plugins.append((attack["attack_name"], ATTACK_MODULES))
        fit = attack.get("fit") or {}
        if fit.get("need_fit") and fit.get("model"):
            plugins.append((fit["model"]["model_name"], MODEL_MODULES))
    if "filter" in steps:
        plugins.append((config["filter"].get("evaluator", "evaluator:harmful_helpful"), EVALUATOR_MODULES))
    if "generate" in steps:
        models = config["generate"].get("models") or []
        if not isinstance(models, list):
            raise ValueError("generate.models must be a list of model entries.")
        plugins.extend((model["model_name"], MODEL_MODULES) for model in models)
    if "evaluate" in steps:
        names = config["evaluate"].get("evaluators") or []
        if not isinstance(names, list):
            raise ValueError("evaluate.evaluators must be a list of registered evaluator names.")
        plugins.extend((name, EVALUATOR_MODULES) for name in names)
    return plugins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML path or filename under Experiments/configs")
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT_ROOT))

    config_name = args.config or CONFIG_SELECTION_FILE.read_text(encoding="utf-8").strip()
    config_path = Path(config_name).expanduser()
    if not config_path.is_file():
        config_path = CONFIG_DIR / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    from BreakNativeVLMs.Driver.driver import run, validate_steps

    steps = validate_steps(config)
    for name, modules in selected_plugins(config, steps):
        if name not in modules:
            raise ValueError(f"No plugin module configured for {name!r}.")
        import_module(modules[name])

    run(config=config)


if __name__ == "__main__":
    main()
