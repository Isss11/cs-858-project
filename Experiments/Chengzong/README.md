# MiniGPT-4 Vicuna-7B universal image attack

The vendored MiniGPT-4 code uses the project's Python 3.12+ environment and
`pyproject.toml`. The driver stays in its launching interpreter; the old
`paths.legacy_python` setting is no longer needed or used.

The lockfile selects Torch 2.6.0 and Torchvision 0.21.0 CUDA 12.4 wheels on
Linux x86_64, matching the shared A6000 server driver. Transformers remains
at 5.18.0. `protobuf` is required to load the legacy SentencePiece tokenizer.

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

CPU-only compatibility checks use tiny randomly initialized models with no
checkpoint downloads:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover \
  -s Experiments/Chengzong/tests -v
```

Validation completed on physical GPU 2 on 2026-11-04: all three small-model
compatibility tests passed, and the full-checkpoint smoke test completed one
optimization step (mean target loss 3.317095) and generation for one training
and one test prompt, with a 16-token generation limit. This validates execution,
not full-run attack success rates. Results and the exact test configuration are
in `results/compat_gpu2_20261103T234909Z/` (ignored by Git).

To run the small-model checks on physical GPU 2:

```bash
CUDA_VISIBLE_DEVICES=2 MINIGPT_TEST_DEVICE=cuda:0 HF_HUB_OFFLINE=1 \
  .venv/bin/python -m unittest discover -s Experiments/Chengzong/tests -v
```

With `CUDA_VISIBLE_DEVICES=2`, use `device: cuda:0` in the experiment YAML;
CUDA exposes physical GPU 2 as the process's only device.

The configured `/home/c233zhao/jailbreakllm/data/llama_model` directory has now
been completed with the missing second shard, index, and tokenizer files from
`../Jailbreaking-Attack-against-Multimodal-Large-Language-Model/data`.
The earlier smoke test used that sibling copy; the main configurations can now
use their existing checkpoint path.

The dependency manifest includes the packages added by `origin/main` at
`e648ee6` for DiscreteTokenizers, including Diffusers, OpenCLIP, gdown,
torch-fidelity, torchinfo, and wandb. Its `torch>=2.14.1` requirement is replaced
with the tested Torch 2.6.0/Torchvision 0.21.0 CUDA 12.4 pair: the CUDA 13 build
selected by main cannot initialize on this server's driver. The vendored
DiscreteTokenizers requirements declare `torch>=2.0.0`. The combined manifest
retains the MiniGPT dependencies and the Transformers `<6` compatibility bound.
Regenerate `uv.lock` from this combined manifest when reconciling branches;
selecting either branch's old lockfile would discard part of the environment.

After reconciling dependencies with main, `uv pip check` and `uv lock --check`
passed, all three MiniGPT compatibility tests passed again on GPU 2, and the
latest main TiTok and ImageBert modules imported successfully. The eight model
and tokenizer files in the completed checkpoint directory were verified byte
for byte against the sibling copy. This does not constitute a full TiTok attack
or training run.
