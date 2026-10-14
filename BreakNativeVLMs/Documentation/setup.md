# Welcome to the BreakNativeVLMs library

## Setup

To make things easier regarding the dependencies, I set up the repo with `uv` which helps us create and manage a venv.

### Installing uv

#### MacOS/Linux

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### Windows

TODO

### Update venv

If you need to update the venv (people added new dependencies), you can do that by doing

```bash
uv sync
```

### Add packages

```bash
uv add [package-name]
```

### Running files with uv

```bash
uv run [path-to-file]
```

## Targeted LLaVA PGD experiment

The Isaiah PGD experiment loads `llava-hf/llava-1.5-7b-hf` in 4-bit NF4 mode
and attacks `BreakNativeVLMs/Attacks/panda.jpg`, targeting the answer
`giraffe` under an 8/255 pixel-space L-infinity budget.
Install `bitsandbytes` in addition to the project dependencies, then run:

```bash
uv sync
uv run Experiments/Isaiah/run_driver.py
```

The run writes `panda_adversarial.png` and `pgd_result.json` to
`Experiments/Isaiah/pgd`. The JSON includes the generated answer, whether it
matches the target, and the measured perturbation size.