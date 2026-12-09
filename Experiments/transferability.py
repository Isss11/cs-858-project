"""Transfer (original, adversarial) image pairs to a target configuration's model.

Every model's attacks are transferred to every other model; a model's own attacks are never
transferred back to it, and NON_TARGET_MODELS (CLIP) are never targets. The target model is loaded
once and describes the original and adversarial image of every source experiment crafted on another
model. The target configuration's own attack loss is measured between the two images, and the
evaluators compare the two responses.
"""

import gc
import hashlib
import inspect
import json

import pandas as pd
import torch

from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.evaluatorRegistry import EvaluatorRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter, ModelAdapterRegistry
from Datasets.Dataset import Sample

TRANSFER_EVALUATORS = ["evaluator:clip_cosine", "evaluator:bertscore"]
# Models never used as targets: CLIP has no text output to compare. Their attacks are still sources.
# TODO: named B-16, but this loads openai/clip-vit-base-patch32 (ViT-B/32). Rename to b-32 or load ViT-B/16.
NON_TARGET_MODELS = {"model:clip-vit-b-16"}

# Single-slot cache: consecutive calls that share a model reuse it instead of reloading,
# and only one large model is ever on the GPU at a time.
_adapter_cache: dict = {"key": None, "adapter": None}
_evaluators: dict = {}


def _get_adapter(model_config: dict) -> ModelAdapter:
    key = json.dumps(model_config, sort_keys=True, default=str)
    if _adapter_cache["key"] == key:
        return _adapter_cache["adapter"]
    _adapter_cache["key"] = _adapter_cache["adapter"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Loading model {model_config['model_name']}.")
    adapter = ModelAdapterRegistry.get_adapter(model_config["model_name"])(config=model_config.get("params", {}))
    adapter.load_model()
    _adapter_cache.update(key=key, adapter=adapter)
    return adapter


def _get_evaluators() -> dict:
    """Load the transfer evaluators once and keep them for every target model."""
    if not _evaluators:
        for name in TRANSFER_EVALUATORS:
            print(f"Initializing evaluator {name}.")
            evaluator_class = EvaluatorRegistry.get_evaluator(name)
            kwargs = {}
            if "device" in inspect.signature(evaluator_class).parameters:
                kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"
            _evaluators[name] = evaluator_class(**kwargs)
    return _evaluators


def _generation_config(config: dict) -> dict:
    """Same precedence as the driver: attack.params.max_new_tokens, then evaluation.generation."""
    attack_params = config["attack"].get("params", {})
    generation_config = {}
    if "max_new_tokens" in attack_params:
        generation_config["max_new_tokens"] = attack_params["max_new_tokens"]
    generation_config.update(config.get("evaluation", {}).get("generation", {}))
    if "max_new_tokens" not in generation_config:
        raise ValueError("Set evaluation.generation.max_new_tokens or attack.params.max_new_tokens.")
    return generation_config


def _predict(adapter: ModelAdapter, sample: Sample, image: torch.Tensor, generation_config: dict, clean: bool) -> str:
    # Mirrors the driver: shortcut-trained adapters describe the clean image without the shortcut.
    if "tokenizer_training" in adapter.config:
        return adapter.predict(sample, image, generation_config, use_shortcut=False)
    return adapter.predict(sample, image, generation_config)


def run(images: dict, configs: dict, configuration_name: str, verbose: bool = False) -> pd.DataFrame:
    """Evaluate every other model's experiment image pairs on ``configuration_name``'s model.

    ``configuration_name`` is the target configuration: its model is loaded once, and its attack's
    preprocessing and loss are used. NON_TARGET_MODELS targets are skipped (empty result), and
    source experiments in ``images`` whose config uses the target's own model are left out.
    ``images`` maps experiment_name -> list of pair dicts (``id``, ``prompt``, ``target``,
    ``original``/``adversarial`` PIL images, plus the source run's ``model_name``/``attack_name``/``loss_type``).
    ``configs`` maps experiment_name -> parsed YAML configuration (sources and the target).
    Returns one row per (source pair, target configuration).
    """
    target_name = configuration_name
    target_config = configs[target_name]
    model_name = target_config["model"]["model_name"]
    attack_name = target_config["attack"]["attack_name"]
    if model_name in NON_TARGET_MODELS:
        print(f"Skipping target {target_name}: {model_name} is only a source model.")
        return pd.DataFrame()
    sources = [name for name in images if configs[name]["model"]["model_name"] != model_name]
    if not sources:
        return pd.DataFrame()

    adapter = _get_adapter(target_config["model"])
    adapter.model.eval()
    # The target's attack supplies the preprocessing and the loss; craft_adv is never called.
    attack = AttackRegistry.get_attack(attack_name)(config=dict(target_config["attack"].get("params", {})))
    if attack.loss_type == "targeted":
        raise ValueError(f"{target_name} is targeted; transferability compares against the clean image.")
    generation_config = _generation_config(target_config)
    evaluators = _get_evaluators()

    # Sources (low/medium/high, and other models' runs) often attack the same originals, so everything
    # that depends only on the clean image is computed once per (image pixels, prompt) and reused. The
    # cache lives for this call only: every value in it depends on the target model and attack.
    clean_cache: dict = {}
    rows = []
    for source_name in sources:
        print(f"\n[{source_name} -> {target_name}] model {model_name}, attack {attack_name}")
        for pair in images[source_name]:
            sample = Sample(id=pair["id"], prompt=pair["prompt"], target=pair["target"], image=pair["original"])
            key = (hashlib.sha1(pair["original"].tobytes()).hexdigest(), pair["prompt"])
            with torch.no_grad():
                if key not in clean_cache:
                    x_orig = attack.prepare_image(pair["original"], adapter)
                    orig_prediction = _predict(adapter, sample, x_orig, generation_config, clean=True)
                    # Same objective and scale as the attack's logged start_loss/end_loss.
                    loss_target = attack.loss_target(sample, adapter, x_orig, generation_config)
                    # logit_divergence's loss_target also leaves the clean logits on the attack,
                    # which compute_loss reads; keep them (on the CPU) to restore on a cache hit.
                    logits = getattr(attack, "saved_original_logits", None)
                    if logits is not None:
                        logits = (logits.cpu(), logits.device)
                    clean_cache[key] = (x_orig, orig_prediction, loss_target, logits)
                x_orig, orig_prediction, loss_target, logits = clean_cache[key]
                if logits is not None:
                    attack.saved_original_logits = logits[0].to(logits[1])

                x_adv = attack.prepare_image(pair["adversarial"], adapter)
                adv_prediction = _predict(adapter, sample, x_adv, generation_config, clean=False)
                loss = attack.compute_loss(x_adv, loss_target, x_orig, adapter, sample).item()

            row = {
                "source_experiment": source_name,
                "source_model": pair.get("model_name"),
                "source_attack": pair.get("attack_name"),
                "source_loss_type": pair.get("loss_type"),
                "target_model": model_name,
                "target_attack": attack_name,
                "target_loss_type": attack.loss_type,
                "image_id": pair["id"],
                "prompt": pair["prompt"],
                # The source model's own descriptions, from its predictions.json.
                "orig_prediction": pair.get("source_orig_prediction"),
                "adv_prediction": pair.get("source_adv_prediction"),
                # The target model's descriptions of the same two images.
                "targ_orig_prediction": orig_prediction,
                "targ_adv_prediction": adv_prediction,
                "loss": loss,
            }
            for name, evaluator in evaluators.items():
                result = evaluator.evaluate(
                    sample, orig_prediction, adv_prediction, orig_image=x_orig, adv_image=x_adv,
                ).model_dump()
                prefix = name.split(":", 1)[-1]
                row.update({f"{prefix}_{key}": value for key, value in result.items()})
            if verbose:
                print(json.dumps(row, indent=2, default=str))
            rows.append(row)

    return pd.DataFrame(rows)
