import argparse
import os
import subprocess
import sys
import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    # Do not call resolve(): legacy_python is a virtual-environment symlink,
    # and dereferencing it would bypass the venv's installed packages.
    return path if path.is_absolute() else (PROJECT_ROOT / path).absolute()


def main(config_file: Path) -> None:
    with config_file.open() as f:
        config = yaml.safe_load(f)

    legacy_python = resolve_path(config["paths"]["legacy_python"])
    if not legacy_python.is_file():
        raise FileNotFoundError(f"Legacy Python environment not found: {legacy_python}")

    if os.environ.get("CHENGZONG_MINIGPT_ENV") != "1":
        environment = os.environ.copy()
        environment["CHENGZONG_MINIGPT_ENV"] = "1"
        subprocess.run(
            [
                str(legacy_python),
                str(Path(__file__).resolve()),
                "--config",
                str(config_file),
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            check=True,
        )
        return

    sys.path.insert(0, str(PROJECT_ROOT))

    # Import the model and attack modules so their registry decorators run.
    import BreakNativeVLMs.Models.load_models  # noqa: F401
    import BreakNativeVLMs.Attacks.NativeVLM_Attacks.MIniGPT.v1_mprompt  # noqa: F401
    os.environ["BREAK_NATIVE_SKIP_AUTOLOAD"] = "1"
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