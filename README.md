# cs-858-project - BreakNativeVLMs Library
This is Dominik, Chengzong and Isaiah's CS 858 repository at the University of Waterloo, where we break native VLMs.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage dependencies and the Python virtual environment.

### Install uv

Follow the [official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

### Sync dependencies

Run this from the project root to create or update the virtual environment from the project dependencies:

```sh
uv sync
```

### Add a dependency

Add a package to the project with:

```sh
uv add <package-name>
```

### Run a Python file

Run a project file with:

```sh
uv run <path-to-file>
```

### Set-up Hugging Face

In order to access datasets programtically, you will need to create a Hugging Face account.
It is best to associate it with your University of Waterloo email, in case our university has given us any benefits.
After setting up this account, please login via the terminal with the following command:

```
hf auth login
```