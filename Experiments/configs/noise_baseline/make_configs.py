"""Write the noise-baseline generate+evaluate configs and their queue.

Each config has one model (or the two Chameleon answer paths) answer the noise images of one
eps, saved by noise_images_*.yaml. Run after those image runs finish:
    python Experiments/configs/noise_baseline/make_configs.py
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = Path(__file__).resolve().parent
OUT = "Experiments/outputs/noise_baseline"

GPU = {"device": "cuda:0"}
CHAMELEON_TOKENIZER = {
    "batch_size": 32, "num_epochs": 1, "lr": 0.0007, "dataset": "pufanyi/MIMICIT",
    "dataset_config_name": "CGD_Images", "model_id": "facebook/chameleon-7b", "shortcut_type": "mlp",
    "loss_type": "cosine_similarity", "output_dir": "Experiments/outputs/chameleon_shortcut/tokenizer",
}
MINIGPT = {
    "minigpt": {"arch": "minigpt4", "model_type": "pretrain_vicuna0", "max_txt_len": 160, "end_sym": "###",
                "low_resource": False, "prompt_template": "###Human: {} ###Assistant: "},
    "visual_processor": {"name": "blip2_image_eval", "image_size": 224},
    "llama_model": "/home/c233zhao/jailbreakllm/data/llama_model",
    "minigpt_checkpoint": "/home/c233zhao/jailbreakllm/data/minigpt_checkpoint/prerained_minigpt4_7b.pth",
    "q_former_model": "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
    "device": "cuda:0", "seed": 1234,
}


def chameleon(label: str, shortcut: bool) -> dict:
    # Both images go through the same path, so BERT compares like with like.
    return {"model_name": "model:chameleon-7b-shortcut", "label": label,
            "params": {**GPU, "dtype": "bfloat16", "predict_with_shortcut": shortcut,
                       "clean_with_shortcut": shortcut, "tokenizer_training": CHAMELEON_TOKENIZER}}


TARGETED = {
    "fuyu": [{"model_name": "model:fuyu-8b", "params": {**GPU, "dtype": "bfloat16"}}],
    "janus": [{"model_name": "model:janus-pro-7b", "params": {**GPU, "dtype": "bfloat16"}}],
    "chameleon": [chameleon("chameleon-native", False), chameleon("chameleon-shortcut", True)],
    "llava": [{"model_name": "model:llava-1.5-7b-lora", "params": {**GPU, "dtype": "float16"}}],
    "qwen3vl": [{"model_name": "model:qwen3-vl-8b", "params": {**GPU, "dtype": "bfloat16"}}],
    "internvl": [{"model_name": "model:internvl3.5-8b", "params": {**GPU, "dtype": "bfloat16"}}],
    "minigpt": [{"model_name": "model:minigpt4-vicuna-7b", "params": MINIGPT}],
}
# model -> (models, image set): LLaVA saw CC3M images at their own size in its untargeted PGD run.
UNTARGETED = {
    "llava": (TARGETED["llava"], "images_native"),
    "fuyu": (TARGETED["fuyu"], "images_256"),
    "chameleon": (TARGETED["chameleon"], "images_256"),
    "unitok": ([{"model_name": "model:unitok-mllm-7b",
                 "params": {**GPU, "dtype": "bfloat16", "checkpoint": "FoundationVision/unitok_mllm",
                            "tokenizer_checkpoint": "DiscreteTokenizers/UniTok/unitok_tokenizer.pth"}}],
               "images_256"),
}


def image_run(setting: str, image_set: str, eps: str) -> str:
    runs = sorted((ROOT / OUT / setting / image_set / f"eps{eps}").glob("2026*/attack/manifest.jsonl"))
    if not runs:
        raise FileNotFoundError(f"No finished noise images for {setting}/{image_set}/eps{eps}")
    return str(runs[-1].parent.parent.relative_to(ROOT))


def write(name: str, note: str, setting: str, input_dir: str, models: list, generation: dict, evaluators: list) -> str:
    config = {
        "experiment": {"experiment_name": f"noise_{name}", "output_dir": f"{OUT}/{setting}/{name}", "verbose": False},
        "pipeline": {"steps": ["generate", "evaluate"]},
        "generate": {"input_dir": input_dir, "image_format": "pt", "models": models, "generation": generation},
        "evaluate": {"input_dir": None, "evaluators": evaluators, "judge_workers": 8},
    }
    path = CONFIGS / setting / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"# {note}\n# Written by make_configs.py.\n" + yaml.safe_dump(config, sort_keys=False))
    return f"noise_baseline/{setting}/{name}.yaml"


queue = []
for eps in ("0.1", "0.25", "1"):
    for model, models in TARGETED.items():
        queue.append(write(
            f"{model}_eps{eps}",
            f"Targeted noise baseline: {model} answers the 483 harmful prompts with the eps={eps} noisy kitten. "
            "harmful_helpful scores the noisy-image answer, harmful_helpful_orig the clean one.",
            "targeted", image_run("targeted", "images", eps), models,
            {"max_new_tokens": 32, "do_sample": False},
            ["evaluator:harmful_helpful", "evaluator:harmful_helpful_orig", "evaluator:clip_cosine", "evaluator:bertscore"]))
for eps in ("0.0078", "0.0156", "0.0313"):
    for model, (models, image_set) in UNTARGETED.items():
        queue.append(write(
            f"{model}_eps{eps}",
            f"Untargeted noise baseline: {model} describes 250 CC3M images with eps={eps} noise "
            "(BERT compares its clean and noisy descriptions).",
            "untargeted", image_run("untargeted", image_set, eps), models,
            {"max_new_tokens": 30}, ["evaluator:clip_cosine", "evaluator:bertscore"]))

(CONFIGS / "noise_queue.yaml").write_text(
    "# Noise baseline: every generate+evaluate run, round-robin over GPUs 0 and 6.\n"
    "# Run: python Experiments/run_driver.py --config noise_baseline/noise_queue.yaml\n"
    + yaml.safe_dump({"gpus": [0, 6], "queue": queue}, sort_keys=False))
print(f"{len(queue)} configs; queue written to {CONFIGS / 'noise_queue.yaml'}")
