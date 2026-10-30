import argparse
import os
import sys
import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(config_file: Path) -> None:
    with config_file.open() as f:
        config = yaml.safe_load(f)

    sys.path.insert(0, str(PROJECT_ROOT))

    os.environ["BREAK_NATIVE_SKIP_AUTOLOAD"] = "1"
    os.chdir(PROJECT_ROOT)

    # Import the model and attack modules so their registry decorators run.
    import BreakNativeVLMs.Models.load_minigpt  # noqa: F401
    import BreakNativeVLMs.Attacks.NativeVLM_Attacks.MIniGPT.v1_mprompt  # noqa: F401
    from BreakNativeVLMs.Driver.driver import run

    run(config=config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "Experiments/Chengzong/v1_mprompt.yaml",
    )
    args = parser.parse_args()
    main(args.config.resolve())
