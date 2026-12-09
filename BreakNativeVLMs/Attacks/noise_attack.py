"""Random-direction baseline for PGD: the same loop, step size and projection, no model gradient.

Each step moves every pixel by ``alpha`` in a random sign direction (``image_pgd`` with a random
"gradient"), so the perturbation has PGD's budget and magnitude profile but carries no
information about any model. Use it as the noise baseline next to a PGD run with the same
``eps``, ``alpha``, ``steps``, ``random_start``, ``only_top_grads`` and ``image_dim``.
"""

import torch

from BreakNativeVLMs.Attacks.attacksUtil import image_pgd
from BreakNativeVLMs.Attacks.baseAttack import AttackResult, BaseAttack
from BreakNativeVLMs.Registers.attackRegistry import AttackRegistry
from BreakNativeVLMs.Registers.modelRegistry import ModelAdapter
from Datasets.Dataset import Sample


@AttackRegistry.register("attack:noise")
class NoiseAttack(BaseAttack):
    def __init__(self, config: dict[str, object]) -> None:
        super().__init__(config=config)
        self.eps = float(self.config.get("eps", 0.03))
        self.alpha = float(self.config.get("alpha", 0.008))
        self.steps = int(self.config.get("steps", 10))
        self.random_start = bool(self.config.get("random_start", True))
        self.only_top_grads = float(self.config.get("only_top_grads", 1.0))
        self.image_dim = self.config.get("image_dim", None)
        self.seed = int(self.config.get("seed", 0))
        # true: seed + sample index (different noise per sample); false: one seed for every
        # sample, so samples that share a source image get the identical noisy image.
        self.per_sample_seed = bool(self.config.get("per_sample_seed", True))
        self.index = 0
        self._cache: dict = {}
        if not 0 <= self.eps <= 1 or not 0 < self.alpha or self.steps < 1:
            raise ValueError("Expected eps in [0, 1], alpha > 0 and steps >= 1.")

    def craft_adv(self, sample: Sample, adapter: ModelAdapter, generation_config: dict) -> AttackResult:
        x_orig = adapter.image(sample.image, self.image_dim).detach().float().cpu()
        seed = self.seed + self.index if self.per_sample_seed else self.seed
        self.index += 1
        # Same seed and same source pixels give the same result: reuse it (shared-seed runs).
        key = (seed, x_orig.shape, hash(x_orig.numpy().tobytes()))
        if key in self._cache:
            return self._result(self._cache[key], x_orig, seed)
        generator = torch.Generator().manual_seed(seed)

        def random_direction(x_adv, target, clean):
            # d/dx of (x · g) is g: image_pgd then steps by alpha * sign(g).
            loss = (x_adv * torch.randn(x_adv.shape, generator=generator)).sum()
            loss.backward()
            return loss

        # image_pgd's random start draws from the global RNG; pin it to this sample's seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            x_adv = image_pgd(
                loss_fn=random_direction, x=x_orig, eps=self.eps, alpha=self.alpha, steps=self.steps,
                random_start=self.random_start, only_top_grads=self.only_top_grads, log_every=0,
            )
        if not self.per_sample_seed:
            self._cache[key] = x_adv.detach()
        return self._result(x_adv.detach(), x_orig, seed)

    def _result(self, x_adv: torch.Tensor, x_orig: torch.Tensor, seed: int) -> AttackResult:
        return AttackResult(
            adversarial=x_adv.clone(), original=x_orig,
            metadata={"optimization_steps": self.steps, "noise_seed": seed, "eps": self.eps, "alpha": self.alpha},
        )
