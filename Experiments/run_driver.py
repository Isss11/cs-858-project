"""Run a selected experiment with the craft_adv adapter workflow."""
import torch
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

    selected_plugins = [
        (config["model"]["model_name"], MODEL_MODULES),
        (config["attack"]["attack_name"], ATTACK_MODULES),
    ]
    fit = config["attack"].get("fit", False)
    fit_requested = fit.get("need_fit", False) if isinstance(fit, dict) else fit
    if fit_requested and "fit_model" in config:
        selected_plugins.append((config["fit_model"]["model_name"], MODEL_MODULES))
    evaluator_names = config.get("evaluation", {}).get("evaluators") or []
    if not isinstance(evaluator_names, list):
        raise ValueError("evaluation.evaluators must be a list of registered evaluator names.")
    selected_plugins.extend((name, EVALUATOR_MODULES) for name in evaluator_names)
    for name, modules in selected_plugins:
        if name not in modules:
            raise ValueError(f"No plugin module configured for {name!r}.")
        import_module(modules[name])

    # Memory management, in case any other process need to be run
    print("CUDA Memory Report (before emptying cache)")
    print(torch.cuda.memory_summary(device=None, abbreviated=False))
    torch.cuda.empty_cache()
    print("CUDA Memory Report (after emptying cache)")
    print(torch.cuda.memory_summary(device=None, abbreviated=False))


    from BreakNativeVLMs.Driver.driver import run

    run(config=config)


if __name__ == "__main__":
    main()
