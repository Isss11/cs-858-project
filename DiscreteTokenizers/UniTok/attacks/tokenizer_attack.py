"""Unsupervised embedding-distortion attack on the UniTok tokenizer.

Implements Eq. (1) of "On the Adversarial Robustness of Discrete Image Tokenizers" (Bhagwatkar et al., 2026):

    max_{||delta||_inf <= eps}  sum_i || h_i(x + delta) - h_i(x) ||_2^2

where h_i is the i-th pre-quantization embedding. For UniTok that is the output of
encoder -> quant_proj (shape [B, 256, 64]), i.e. exactly what `quantizer.f_to_idx` receives.
The attack needs no codebook, decoder, labels or downstream model.
"""
import torch

from attacks.apgd import apgd_linf


def pre_quant_embedding(unitok, x01: torch.Tensor) -> torch.Tensor:
    """h(x) for images x in [0, 1], shape [B, 3, 256, 256] -> [B, 256, vocab_width]."""
    x = x01 * 2 - 1  # UniTok expects [-1, 1]
    return unitok.quant_proj(unitok.encoder(x).float()).float()


@torch.no_grad()
def tokenize(unitok, x01: torch.Tensor) -> torch.Tensor:
    """Discrete UniTok codes [B, num_codebooks, 256] for images in [0, 1]."""
    return unitok.quantizer.f_to_idx(pre_quant_embedding(unitok, x01))


def embedding_distortion_attack(unitok, x01: torch.Tensor, eps: float, n_iter: int = 100, verbose: bool = False):
    """Untargeted unsupervised attack (Eq. 1). Returns (x_adv in [0, 1], per-sample final loss)."""
    with torch.no_grad():
        h_clean = pre_quant_embedding(unitok, x01)

    def loss_fn(z):
        h_adv = pre_quant_embedding(unitok, z)
        return (h_adv - h_clean).pow(2).sum(dim=(1, 2))  # sum_i ||h_i(x+d) - h_i(x)||^2, per sample

    with torch.enable_grad():
        return apgd_linf(loss_fn, x01, eps=eps, n_iter=n_iter, verbose=verbose)


@torch.no_grad()
def token_change_stats(unitok, x01: torch.Tensor, x_adv: torch.Tensor) -> dict:
    """How much the discrete tokenization changed (cf. Table 10 of the paper)."""
    idx_clean, idx_adv = tokenize(unitok, x01), tokenize(unitok, x_adv)  # [B, 8, 256]
    changed = idx_clean != idx_adv
    return {
        "codes_changed_frac": changed.float().mean().item(),                 # over all 8 x 256 sub-codes
        "positions_changed_frac": changed.any(dim=1).float().mean().item(),  # positions with >=1 sub-code changed
        "linf_255": (x_adv - x01).abs().amax().item() * 255,
    }
