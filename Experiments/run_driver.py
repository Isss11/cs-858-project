"""Run the experiment selected in selected_config.txt."""

import sys
from importlib import import_module
from pathlib import Path

import yaml

USER = "Dominik" # Change this when you run to your name so we dont always have conflicts.....
EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
CONFIG_DIR = EXPERIMENTS_DIR / "configs"

# Also save this file to your experiments dir so we dont have conflicts
CONFIG_SELECTION_FILE = EXPERIMENTS_DIR / USER / "selected_config.txt"

# Import attack/model modules to execute their registry decorators.
PLUGIN_MODULES = (
    "BreakNativeVLMs.Models.load_CLIP_encoders",
    "BreakNativeVLMs.Models.load_models",
    "BreakNativeVLMs.Attacks.example",
    "BreakNativeVLMs.Attacks.CLIP_Attacks.clip_encoder_attack",
    "BreakNativeVLMs.Attacks.NativeVLM_Attacks.PatchBased.fuyu_model_attacks",
)


def main() -> None:
    sys.path.insert(0, str(PROJECT_ROOT))
    for module_name in PLUGIN_MODULES:
        import_module(module_name)

    config_name = CONFIG_SELECTION_FILE.read_text(encoding="utf-8").strip()
    if not config_name or Path(config_name).name != config_name:
        raise ValueError(
            f"{CONFIG_SELECTION_FILE.name} must contain one config filename, "
            "such as 'pgd_fuyu_image.yaml'."
        )
    if Path(config_name).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Selected experiment config must be a YAML file.")

    config_path = CONFIG_DIR / config_name
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    from BreakNativeVLMs.Driver.driver import run

    run(config=config)


if __name__ == "__main__":
    main()
