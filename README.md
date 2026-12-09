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

### Run an Experiment

We conducted several experiments, all of which can be accessed in [the Experiments/configs directory](Experiments/configs/).
All of the untargeted experimental configurations are located in [Experiments/configs/untargeted_advbench](Experiments/configs/untargeted_advbench).
The targeted experimental configurations can be identified by model name and are in the parent directory (most are in `main` but some are in the `refactor/cross-model-eval` branch).

They can each be run by updating the YAML file in [SELECTED_CONFIG](Experiments/SELECTED_CONFIG), and then running:

```sh
uv run Experiments/run_driver.py
```

In the parent directory.

### Transferability Testing

We test untargeted transferability by running [run_transferability.py](Experiments/run_transferability.py). Targeted transferability is run through [run_driver.py](Experiments/run_driver.py) when there is a `transferability` configuration in the targeted attack's YAML file.

### Set-up Hugging Face

In order to access datasets programtically, you will need to create a Hugging Face account.
It is best to associate it with your University of Waterloo email, in case our university has given us any benefits.
After setting up this account, please login via the terminal with the following command:

```
hf auth login
```

### Set-up Google Gemini API

The LLM-as-Judge uses a free version of Gemini's API to evaluate the strength of adversarial attacks.
As a result, you must set it up to run the evaluation component of this project.


#### Create a Key

Access [this link](https://aistudio.google.com/api-keys) and create one associated with your Google account.
Make sure that you copy the key immediately, as you will not be able to access it after this point.

#### Set the `GEMINI_API_KEY` Environment Variable in your Environment

Edit your `~/.bashrc` file and write the following command:

```
export GEMINI_API_KEY="<gemini-api-key>"
```

Save `~/.bashrc` and restart your current terminal process with:

```
source ~/.bashrc
```

This command (or restarting your terminal application completely) should load the `GEMINI_API_KEY`.
You can double check this with:

```
echo $GEMINI_API_KEY
```

If this command outputs the API key, then you have set up the API key correctly in your terminal.