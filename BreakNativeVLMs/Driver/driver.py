import sys
import shutil
from pathlib import Path

import BreakNativeVLMs.Attacks.pgd
import BreakNativeVLMs.Models.load_llava
from BreakNativeVLMs.Registers.modelRegistry import ModelRegistry
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry

OUTPUT_KEY = 'output'
MODEL_KEY = 'model'
ATTACK_KEY = 'attack'
PARAMS_KEY = 'params'


def initialize_directory(path: Path) -> None:
    """Create the output folder at path if it
    does not exist, or empty it if it exists."""
    if path.exists():
        for name in path.iterdir():
            if name.is_file() or name.is_symlink():
                name.unlink()
            elif name.is_dir():
                shutil.rmtree(name)
    else:
        path.mkdir(exist_ok=True, parents=True)


def raise_missing_config(name: str):
    raise ValueError(f"There is no '{name}' in config.")


def raise_missing_params(params: list[str], config: str):
    raise ValueError(f"Missing {params} in '{config}'")


def run(config: dict):

    # Outputs
    if OUTPUT_KEY not in config:
        raise_missing_config("output")
    output_dir = Path(config[OUTPUT_KEY]["output_dir"])
    if "init_dir" in config[OUTPUT_KEY]:
        if config[OUTPUT_KEY]["init_dir"]:
            initialize_directory(output_dir)

    # Loading models
    if MODEL_KEY not in config:
        raise_missing_config(MODEL_KEY)

    model, processor = ModelRegistry.get_model(config[MODEL_KEY])()

    # Perform attack
    if ATTACK_KEY not in config:
        raise_missing_config(ATTACK_KEY)

    attack = AttackRegistry.get_attack(config[ATTACK_KEY]["attack_name"])(
        model=model,
        processor=processor,
        params=config[ATTACK_KEY][PARAMS_KEY]
    )

    attack.run_attack()


