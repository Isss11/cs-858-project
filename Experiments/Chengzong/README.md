# MiniGPT-4 Vicuna-7B universal image attack

The vendored MiniGPT-4 code uses the project's Python 3.12+ environment and
`pyproject.toml`. The driver stays in its launching interpreter; the old
`paths.legacy_python` setting is no longer needed or used.

From the repository root, synchronize dependencies before running:

```bash
uv sync --python .venv/bin/python
```

Full reproduction (requires available GPU memory):

```bash
.venv/bin/python Experiments/Chengzong/run_driver.py \
  --config Experiments/Chengzong/v1_mprompt.yaml
```

One-step integration run (also uses the GPU):

```bash
.venv/bin/python Experiments/Chengzong/run_driver.py \
  --config Experiments/Chengzong/v1_mprompt_smoke.yaml
```

Model paths, prompt counts, attack settings, seed, and generation length are
configured in YAML. Generated images, tensors, responses, and metrics are
written beneath `Experiments/Chengzong/results/`. `output.init_dir: true`
clears the selected output directory at startup.

The compatibility update delegates Llama generation/cache handling to
Transformers and preserves MiniGPT's loss reductions. Q-Former retains its
checkpoint architecture, with local attention-mask and pruning helpers for APIs
removed in Transformers 5. AMP and gradient checkpointing use current Torch APIs.
The 8-bit path uses `BitsAndBytesConfig` and requires a separately installed
`bitsandbytes` version compatible with the local CUDA installation; Chengzong's
configuration uses full precision loading with fp16 weights, not 8-bit loading.
Optional dataset/training tools such as Visual Genome and wandb are not required
for this experiment. Training entry points should explicitly import
`minigpt4.tasks` to register tasks.

CPU-only compatibility checks, using tiny randomly initialized models with no
checkpoint downloads, are available for a later validation pass:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover \
  -s Experiments/Chengzong/tests -v
```

Only static syntax/configuration checks were performed during this migration.
Model execution, checkpoint loading, generation, and attack results have not yet
been validated on the new dependency stack. Historical attack metrics should not
be assumed to reproduce until the integration run is completed.
