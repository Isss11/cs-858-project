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