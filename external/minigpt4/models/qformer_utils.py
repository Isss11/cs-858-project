"""Small legacy BERT operations needed by the checkpoint-compatible Q-Former.

Transformers 5 removed head masking/pruning and chunking helpers. Keep these
operations local so the vendored architecture does not depend on private APIs.
"""

import torch
from torch import nn


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *tensors):
    if not tensors:
        raise ValueError("At least one input tensor is required")
    if chunk_size <= 0:
        return forward_fn(*tensors)
    length = tensors[0].shape[chunk_dim]
    if any(t.shape[chunk_dim] != length for t in tensors):
        raise ValueError("Chunked inputs must have the same sequence length")
    if length % chunk_size:
        raise ValueError("Sequence length must be divisible by chunk_size")
    chunks = [t.split(chunk_size, dim=chunk_dim) for t in tensors]
    return torch.cat([forward_fn(*parts) for parts in zip(*chunks)], dim=chunk_dim)


def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    heads = set(heads) - already_pruned_heads
    mask = torch.ones(n_heads, head_size, dtype=torch.bool)
    for head in heads:
        index = head - sum(previous < head for previous in already_pruned_heads)
        mask[index] = False
    return heads, torch.arange(mask.numel())[mask.flatten()]


def prune_linear_layer(layer, index, dim=0):
    index = index.to(layer.weight.device)
    weight = layer.weight.index_select(dim, index).detach().clone()
    result = nn.Linear(
        weight.shape[1], weight.shape[0], bias=layer.bias is not None,
        device=weight.device, dtype=weight.dtype,
    )
    with torch.no_grad():
        result.weight.copy_(weight)
        if layer.bias is not None:
            bias = layer.bias if dim == 1 else layer.bias.index_select(0, index)
            result.bias.copy_(bias)
    result.weight.requires_grad_(layer.weight.requires_grad)
    if layer.bias is not None:
        result.bias.requires_grad_(layer.bias.requires_grad)
    return result


class AttentionMaskMixin:
    def invert_attention_mask(self, mask):
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        elif mask.ndim == 3:
            mask = mask[:, None, :, :]
        else:
            raise ValueError("Attention masks must have two or three dimensions")
        return (1.0 - mask.to(dtype=self.dtype)) * torch.finfo(self.dtype).min

    def get_head_mask(self, head_mask, num_hidden_layers):
        if head_mask is None:
            return [None] * num_hidden_layers
        if head_mask.ndim == 1:
            head_mask = head_mask[None, None, :, None, None].expand(
                num_hidden_layers, -1, -1, -1, -1
            )
        elif head_mask.ndim == 2:
            head_mask = head_mask[:, None, :, None, None]
        if head_mask.ndim != 5:
            raise ValueError("Head mask must have one, two or five dimensions")
        return head_mask.to(dtype=self.dtype)
