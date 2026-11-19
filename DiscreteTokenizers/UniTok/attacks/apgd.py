"""APGD (Croce & Hein, 2020) under an l_inf budget, for an arbitrary per-sample loss to MAXIMIZE.

Follows the step-size schedule of the AutoAttack reference implementation:
momentum alpha = 0.75, initial step 2*eps, step halved at checkpoints when progress stalls.
"""
import math
from typing import Callable

import torch


def _checkpoints(n_iter: int) -> list:
    """Iterations at which the step size may be halved: p_0=0, p_1=0.22, p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06)."""
    p = [0.0, 0.22]
    while p[-1] < 1:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({math.ceil(q * n_iter) for q in p[1:] if q <= 1})


def apgd_linf(
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    eps: float,
    n_iter: int = 100,
    rho: float = 0.75,
    alpha: float = 0.75,
    random_start: bool = True,
    verbose: bool = False,
):
    """Maximize loss_fn(x_adv) (shape [B]) subject to ||x_adv - x||_inf <= eps and x_adv in [0, 1].

    Returns (best x_adv, best per-sample loss).
    """
    x = x.detach()
    lo, hi = (x - eps).clamp(min=0), (x + eps).clamp(max=1)
    project = lambda z: torch.min(torch.max(z, lo), hi)

    if random_start:  # needed for objectives that are minimal (zero gradient) at x itself, e.g. Eq. (1)
        t = 2 * torch.rand_like(x) - 1
        x_adv = project(x + eps * t / t.flatten(1).abs().amax(1).view(-1, *[1] * (x.dim() - 1)))
    else:
        x_adv = x.clone()

    def loss_and_grad(z):
        z = z.clone().requires_grad_(True)
        loss = loss_fn(z)
        grad, = torch.autograd.grad(loss.sum(), z)
        return loss.detach(), grad.detach()

    B = x.shape[0]
    bshape = (B, *[1] * (x.dim() - 1))
    step = torch.full(bshape, 2 * eps, device=x.device, dtype=x.dtype)

    loss, grad = loss_and_grad(x_adv)
    best_loss, x_best = loss.clone(), x_adv.clone()
    x_prev = x_adv.clone()

    checkpoints = _checkpoints(n_iter)
    last_ckpt = 0
    n_increase = torch.zeros(B, device=x.device)           # successful steps since last checkpoint
    best_loss_at_ckpt = best_loss.clone()
    step_reduced_at_ckpt = torch.zeros(B, dtype=torch.bool, device=x.device)

    for k in range(n_iter):
        # gradient step + momentum (no momentum on the very first step)
        z = project(x_adv + step * grad.sign())
        a = 1.0 if k == 0 else alpha
        x_new = project(x_adv + a * (z - x_adv) + (1 - a) * (x_adv - x_prev))
        x_prev, x_adv = x_adv, x_new

        loss, grad_new = loss_and_grad(x_adv)
        improved = loss > best_loss
        n_increase += (loss > best_loss).float()
        best_loss = torch.where(improved, loss, best_loss)
        x_best = torch.where(improved.view(bshape), x_adv, x_best)
        grad = grad_new

        if k + 1 in checkpoints:
            span = k + 1 - last_ckpt
            cond1 = n_increase < rho * span                          # too few successful steps
            cond2 = (~step_reduced_at_ckpt) & (best_loss <= best_loss_at_ckpt)  # no progress, step unchanged
            reduce = cond1 | cond2
            step = torch.where(reduce.view(bshape), step / 2, step)
            # restart from the best point found so far for samples whose step was reduced
            x_adv = torch.where(reduce.view(bshape), x_best, x_adv)
            x_prev = torch.where(reduce.view(bshape), x_best, x_prev)
            if reduce.any():
                _, g_best = loss_and_grad(x_adv)
                grad = torch.where(reduce.view(bshape), g_best, grad)
            step_reduced_at_ckpt = reduce
            best_loss_at_ckpt = best_loss.clone()
            n_increase.zero_()
            last_ckpt = k + 1
            if verbose:
                print(f"iter {k + 1:4d}  best loss {best_loss.mean().item():.4f}  step {step.mean().item() * 255:.3f}/255")

    return x_best.detach(), best_loss
