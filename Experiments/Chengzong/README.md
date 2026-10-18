# MiniGPT-4 Vicuna-7B universal image attack

`v1_mprompt.py` implements `attack:v1_mprompt` as a `BaseAttack`.
The MiniGPT-4 source is vendored under `external/minigpt4`.

The released checkpoint requires the legacy Python/Transformers environment,
so `run_driver.py` automatically re-launches itself with `paths.legacy_python`
before calling the shared `BreakNativeVLMs.Driver.run`.

Full reproduction:

```bash
python Experiments/Chengzong/run_driver.py \
  --config Experiments/Chengzong/v1_mprompt.yaml
```

One-step integration test:

```bash
python Experiments/Chengzong/run_driver.py \
  --config Experiments/Chengzong/v1_mprompt_smoke.yaml
```

Model paths, prompt counts, PGD settings, seed, and generation length are
configured in YAML. Generated images, tensors, responses, and metrics are
written beneath `Experiments/Chengzong/results/`.
