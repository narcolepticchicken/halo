"""Single-group sigmoid routing with a selection-only bias. Native topk owns tie breaking and slot order."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice


@triton.jit
def _sigmoid(x):
    return tl.math.div_rn(tl.full((), 1.0, dtype=tl.float32), 1.0 + libdevice.exp(-x))


@triton.jit
def _selection_kernel(logits, bias, choice, EXPERTS: tl.constexpr, WIDTH: tl.constexpr):
    col = tl.arange(0, WIDTH)
    off = tl.program_id(0).to(tl.int64) * EXPERTS + col
    valid = col < EXPERTS
    x = tl.load(logits + off, mask=valid, other=0.0)
    correction = tl.load(bias + col, mask=valid, other=0.0)
    tl.store(choice + off, _sigmoid(x) + correction, mask=valid)


@triton.jit
def _gate_fwd_kernel(
    logits, indices, scores, gates, eps, scale, EXPERTS: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, BLOCK)
    valid = slot < K
    ids = tl.load(indices + row * K + slot, mask=valid, other=-1)
    # Subtracting the correction from topk's values would lose low bits at ties.
    x = tl.load(logits + row * EXPERTS + ids, mask=valid, other=0.0)
    p = tl.where(valid, _sigmoid(x), 0.0)
    denom = tl.sum(p, axis=0) + eps
    tl.store(scores + row * K + slot, p, mask=valid)
    tl.store(gates + row * K + slot, tl.math.div_rn(p, denom) * scale, mask=valid)


@triton.jit(do_not_specialize=["stride_r", "stride_k"], do_not_specialize_on_alignment=["dy"])
def _gate_bwd_kernel(
    scores,
    indices,
    dy,
    dx,
    eps,
    scale,
    stride_r,
    stride_k,
    EXPERTS: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, BLOCK)
    valid = slot < K
    ids = tl.load(indices + row * K + slot, mask=valid, other=-1).to(tl.int32)
    p = tl.load(scores + row * K + slot, mask=valid, other=0.0)
    denom = tl.sum(p, axis=0) + eps
    grad = tl.load(dy + row * stride_r + slot * stride_k, mask=valid, other=0.0) * scale
    # Match div's backward before sigmoid_backward. Factoring out the reciprocal changes rounding.
    ddenom = tl.sum(-grad * tl.math.div_rn(tl.math.div_rn(p, denom), denom), axis=0)
    dz = ((tl.math.div_rn(grad, denom) + ddenom) * (1.0 - p)) * p
    # Native topk returns distinct ids. Summing their bits gives one mask per 32 experts,
    # so the zero fill and sparse stores are disjoint without an experts-by-K reduction.
    word = tl.arange(0, WIDTH // 32)
    bit = tl.arange(0, 32)
    members = word[:, None] == (ids[None, :] >> 5)
    picked = tl.sum(tl.where(members, 1 << (ids[None, :] & 31), 0), axis=1)
    col = word[:, None] * 32 + bit[None, :]
    empty = (picked[:, None] & (1 << bit[None, :])) == 0
    tl.store(dx + row * EXPERTS + col, 0.0, mask=(col < EXPERTS) & empty)
    if BLOCK > 1:
        # A reduction with unselected +0 lanes also gives +0 for a saturated gate.
        dz = tl.where(dz == 0.0, 0.0, dz)
    tl.store(dx + row * EXPERTS + ids, dz, mask=valid)


class SigmoidRouting(torch.autograd.Function):
    """Return native top-k indices and normalized fp32 gates. Bias affects selection only."""

    @staticmethod
    def forward(ctx, logits, bias, top_k, eps, scale):
        rows, experts = logits.shape
        choice = torch.empty_like(logits)
        _selection_kernel[(rows,)](
            logits,
            bias,
            choice,
            EXPERTS=experts,
            WIDTH=triton.next_power_of_2(experts),
            num_warps=4 if experts > 256 else 1,
        )
        # Reuse topk's discarded values for the unbiased probabilities saved for backward.
        scores, indices = torch.topk(choice, top_k, dim=-1, sorted=False)
        gates = logits.new_empty(indices.shape)
        _gate_fwd_kernel[(rows,)](
            logits,
            indices,
            scores,
            gates,
            eps,
            scale,
            EXPERTS=experts,
            K=top_k,
            BLOCK=triton.next_power_of_2(top_k),
            num_warps=1,
        )
        ctx.save_for_backward(scores, indices)
        ctx.experts, ctx.eps, ctx.scale = experts, eps, scale
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, gates

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_indices, dy):
        scores, indices = ctx.saved_tensors
        rows, top_k = scores.shape
        experts = ctx.experts
        dx = scores.new_empty((rows, experts))
        _gate_bwd_kernel[(rows,)](
            scores,
            indices,
            dy,
            dx,
            ctx.eps,
            ctx.scale,
            dy.stride(0),
            dy.stride(1),
            EXPERTS=experts,
            K=top_k,
            BLOCK=triton.next_power_of_2(top_k),
            WIDTH=max(32, triton.next_power_of_2(experts)),
            num_warps=1,
        )
        return dx, None, None, None, None


def supports_sigmoid_routing(groups: int, normalize: bool, experts: int, top_k: int) -> bool:
    if groups != 1 or not normalize or not 0 < top_k <= experts:
        return False
    # The wide single-group bank uses four full warps for selection and one warp for the chosen slots.
    return (experts <= 256 and top_k <= 16) or (experts == 512 and top_k <= 32)


@functools.cache
def warm_sigmoid_routing(device: torch.device, experts: int, top_k: int) -> None:
    """One row warms both directions for every token count and gradient stride."""
    with torch.inference_mode(False), torch.enable_grad():
        logits = torch.zeros((1, experts), device=device, dtype=torch.float32, requires_grad=True)
        bias = logits.detach().view(-1)
        _, gates = SigmoidRouting.apply(logits, bias, top_k, 1e-20, 1.0)
        torch.autograd.grad(gates.sum(), logits)
