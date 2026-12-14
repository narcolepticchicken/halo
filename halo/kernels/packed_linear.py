"""One bias-free projection over adjacent rows of independently optimized linear weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


@torch.inference_mode(False)
@torch.no_grad()
def bind_packed_weights(*weights: nn.Parameter) -> torch.Tensor:
    """Place distinct, materialized leaf matrices into one slab before optimizer construction."""
    if len(weights) < 2 or any(
        type(w) is not nn.Parameter
        or not w.is_leaf
        or w.grad is not None
        or w.is_meta
        or w.is_inference()
        or w.ndim != 2
        or not w.numel()
        or not w.is_floating_point()
        or not w.is_contiguous()
        for w in weights
    ):
        raise ValueError("Pack at least two contiguous floating-point leaf parameters before computing gradients.")
    first = weights[0]
    if any(w.shape[1] != first.shape[1] or w.dtype != first.dtype or w.device != first.device for w in weights):
        raise ValueError("Packed projection weights must share input width, dtype and device.")
    if len({w.untyped_storage().data_ptr() for w in weights}) != len(weights):
        raise ValueError("Packed projection weights must start with independent storage.")

    slab = torch.cat(weights)
    # set_ retains each leaf's identity and version counter while changing only its storage and offset.
    for weight, rows in zip(weights, slab.split([w.shape[0] for w in weights]), strict=True):
        weight.set_(rows)
    return slab


def is_packed_weight_layout(slab: torch.Tensor, *weights: torch.Tensor) -> bool:
    """Whether the current leaves still cover the slab in order after a model move or state restore."""
    if slab.ndim != 2 or not slab.is_contiguous() or slab.requires_grad:
        return False
    address = slab.data_ptr()
    for w in weights:
        if (
            w.ndim != 2
            or w.shape[1] != slab.shape[1]
            or w.dtype != slab.dtype
            or w.device != slab.device
            or not w.is_contiguous()
            or w.data_ptr() != address
        ):
            return False
        address += w.nbytes
    return address == slab.data_ptr() + slab.nbytes


class _PackedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slab: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        # Save the leaves themselves so autograd checks each independent version on backward.
        ctx.save_for_backward(*weights)
        return slab

    @staticmethod
    def backward(ctx, grad_weight: torch.Tensor):
        return None, *grad_weight.split([w.shape[0] for w in ctx.saved_tensors])


def packed_weight(slab: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
    """Give a slab gradient edges to its leaves. Compiled callers check storage before dispatch."""
    if not torch.compiler.is_compiling() and not is_packed_weight_layout(slab, *weights):
        raise RuntimeError("Packed weight storage changed. Rebind the projections before building the optimizer.")
    return _PackedWeight.apply(slab, *weights)


def packed_linear(x: torch.Tensor, slab: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
    """Run one linear and split its weight gradient by leaf."""
    return F.linear(x, packed_weight(slab, *weights))
