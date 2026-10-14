import sys
import shutil
import yaml
from pathlib import Path
import sys

sys.path.append(".")

from BreakNativeVLMs.Driver.driver import run

if __name__ == "__main__":
    # path to your config file
    config_file = Path("Experiments/Dominik/pgd_fuyu_image.yaml")

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    run(config=config)