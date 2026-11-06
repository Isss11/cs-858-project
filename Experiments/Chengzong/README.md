# MiniGPT-4 Vicuna-7B universal image attack

The vendored MiniGPT-4 code uses the project's Python 3.12+ environment and
`pyproject.toml`. The driver stays in its launching interpreter; the old
`paths.legacy_python` setting is no longer needed or used.

The dependency manifest preserves all requirements from `origin/main`, including
`torch>=2.14.1` and `transformers>=4.45.0`. The lockfile preserves main's existing
package versions and sources (Torch 2.14.1, Torchvision 0.29.1, Transformers
5.18.0), adding only MiniGPT dependencies. There is no CUDA-specific source
override. `protobuf` is required to load the legacy SentencePiece tokenizer.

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

Validation with main's shared stack (Torch 2.14.1, Torchvision 0.29.1,
Transformers 5.18.0) on 2026-11-04: all three CPU compatibility tests passed,
TiTok/ImageBert and the local tokenizer imported successfully, and
`uv pip check` plus `uv lock --check` passed. Every pre-existing package version
and source in main's lockfile was retained; eight packages were added for
MiniGPT. Full model GPU execution has not been validated on this stack.

Historical validation on physical GPU 2 on 2026-11-04 used Torch 2.6.0 with
CUDA 12.4, not the current shared lockfile: all three small-model compatibility
tests passed, and the full-checkpoint smoke test completed one
optimization step (mean target loss 3.317095) and generation for one training
and one test prompt, with a 16-token generation limit. This validates execution,
not full-run attack success rates. Results and the exact test configuration are
in `results/compat_gpu2_20261103T234909Z/` (ignored by Git).

The server driver currently supports CUDA 12.4, while main's Linux Torch wheel
uses CUDA 13. GPU initialization fails with that driver. GPU execution of the
shared stack requires a compatible driver/runtime; this machine limitation must
not be addressed by downgrading the repository's shared Torch requirement.
The historical GPU run does not establish GPU compatibility for Torch 2.14.1.

On a host with a compatible driver, run the small-model checks on physical GPU 2:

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

The eight model and tokenizer files in the completed checkpoint directory were
verified byte for byte against the sibling copy. Main's dependency requirements
and locked versions are retained for DiscreteTokenizers and the other shared
code. Import checks do not constitute a full TiTok attack or training run.
