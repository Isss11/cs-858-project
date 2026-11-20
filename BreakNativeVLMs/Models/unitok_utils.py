"""Shared loading helpers for the vendored UniTok repo (DiscreteTokenizers/UniTok).

UniTok imports itself through generic top-level package names (``models``, ``utils``,
``open_clip``) and targets older timm/transformers releases, so its code is loaded
in an isolated import scope rather than by putting the repo on ``sys.path``.
"""

import contextlib
import importlib.util
import inspect
import sys
from functools import cache
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNITOK_ROOT = PROJECT_ROOT / "DiscreteTokenizers" / "UniTok"
LIQUID_ROOT = UNITOK_ROOT / "eval" / "liquid"
DEFAULT_UNITOK_CHECKPOINT = UNITOK_ROOT / "unitok_tokenizer.pth"
# UniTok imports itself through these top-level package names.
_UNITOK_PACKAGES = ("models", "utils", "open_clip")
# Only the image tokenizer path is used; the CLIP text tower stays on CPU.
IMAGE_PATH_MODULES = ("encoder", "quant_proj", "quantizer", "post_quant_proj", "decoder")


def resolve_path(value) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@contextlib.contextmanager
def _unitok_import_scope():
    """Expose the UniTok repo's top-level ``models``/``utils``/``open_clip`` packages
    without leaving them (or the sys.path entry) visible to other code."""
    def owned(name):
        return name.split(".")[0] in _UNITOK_PACKAGES

    stashed = {name: mod for name, mod in sys.modules.items() if owned(name)}
    for name in stashed:
        del sys.modules[name]
    sys.path.insert(0, str(UNITOK_ROOT))
    try:
        yield
    finally:
        sys.path.remove(str(UNITOK_ROOT))
        for name in [name for name in sys.modules if owned(name)]:
            del sys.modules[name]
        sys.modules.update(stashed)


def _tolerate_timm_factory_kwargs(module):
    """UniTok targets timm 1.0.8; newer timm passes extra kwargs (``device``, ``dtype``,
    ``norm_layer``, ...) to the layer classes it is given (embed_layer, mlp_layer).
    timm 1.0.8 never passed these, so drop whatever UniTok's own layers don't accept."""
    for cls in vars(module).values():
        if not (isinstance(cls, type) and issubclass(cls, torch.nn.Module)
                and cls.__module__ == module.__name__):
            continue
        params = inspect.signature(cls.__init__).parameters
        if any(p.kind is p.VAR_KEYWORD for p in params.values()):
            continue
        original = cls.__init__

        def __init__(self, *args, __original=original, __accepted=frozenset(params), **kwargs):
            __original(self, *args, **{k: v for k, v in kwargs.items() if k in __accepted})

        cls.__init__ = __init__


@cache
def _load_unitok_cpu(checkpoint_path: Path):
    with _unitok_import_scope():
        import models.vitamin
        _tolerate_timm_factory_kwargs(models.vitamin)
        from models.unitok import UniTok
        from utils.config import Args

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = Args()
        cfg.load_state_dict(ckpt["args"])
        model = UniTok(cfg)
        model.load_state_dict(ckpt["trainer"]["unitok"])
    del ckpt
    model.eval().requires_grad_(False)  # gradients only w.r.t. the input
    # The checkpoint's training config enables reentrant gradient checkpointing,
    # which breaks gradients w.r.t. the input image; it only saves training memory.
    for module in model.modules():
        if hasattr(module, "grad_checkpointing"):
            module.grad_checkpointing = False
    return model, cfg


def load_unitok(checkpoint_path=DEFAULT_UNITOK_CHECKPOINT, device="cpu"):
    """Load (once per checkpoint) the UniTok tokenizer and put its image path on ``device``.

    The instance is shared, so an attack and a UniTok-based model adapter in the
    same run use one copy of the weights."""
    checkpoint_path = resolve_path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"UniTok checkpoint not found: {checkpoint_path}")
    model, cfg = _load_unitok_cpu(checkpoint_path)
    for name in IMAGE_PATH_MODULES:
        getattr(model, name).to(device)
    return model, cfg


@cache
def load_liquid_module(relative_path: str):
    """Import one self-contained file from the Liquid (UniTok-MLLM) code by path.

    Only files that need nothing from the rest of the Liquid package
    (``model/quant.py``, ``conversation.py``) can be loaded this way; the rest of
    that code is pinned to transformers 4.39."""
    path = LIQUID_ROOT / relative_path
    name = "unitok_liquid_" + relative_path.removesuffix(".py").replace("/", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
