"""Active-token log-probabilities and a linear head that skips zero adjoints in backward.
Triton accumulates normalizers in fp32 without materializing the log-softmax plane."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import qwen3_graph_diag_enabled
from halo.kernels.fp32_matmul import to_autocast_dtype

logger = logging.getLogger(__name__)

_DEFAULT_BLOCK_V = 4096


@triton.jit(do_not_specialize=["vocab_size"], do_not_specialize_on_alignment=["targets_ptr"])
def _active_logprobs_fwd_kernel(
    logits_ptr,
    targets_ptr,
    logps_ptr,
    log_z_ptr,
    vocab_size,
    stride_row,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row).to(tl.int64)
    valid_target = (target >= 0) & (target < vocab_size)

    m = -float("inf")
    d = 0.0
    row_base = row * stride_row
    # Fetch one finite target directly; preserve zero contribution for an invalid id.
    safe_target = tl.where(valid_target, target, 0)
    target_val = tl.load(logits_ptr + row_base + safe_target, mask=valid_target, other=0.0).to(tl.float32)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        x = tl.load(logits_ptr + row_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, block_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    log_z = m + tl.log(d)
    tl.store(log_z_ptr + row, log_z)
    tl.store(logps_ptr + row, target_val - log_z)


@triton.jit(do_not_specialize=["vocab_size"], do_not_specialize_on_alignment=["targets_ptr", "grad_logps_ptr"])
def _active_logprobs_bwd_kernel(
    logits_ptr,
    targets_ptr,
    log_z_ptr,
    grad_logps_ptr,
    dlogits_ptr,
    live_rows_ptr,
    vocab_size,
    stride_row,
    stride_drow,
    BLOCK_V: tl.constexpr,
):
    # Consecutive programs stream adjacent logits and share one row's target, gradient and normalizer.
    pid = tl.program_id(0)
    blocks = tl.cdiv(vocab_size, BLOCK_V)
    out_row = (pid // blocks).to(tl.int64)
    row = out_row if live_rows_ptr is None else tl.load(live_rows_ptr + out_row)
    v_start = (pid % blocks) * BLOCK_V
    cols = v_start + tl.arange(0, BLOCK_V)
    mask = cols < vocab_size

    grad = tl.load(grad_logps_ptr + row).to(tl.float32)
    log_z = tl.load(log_z_ptr + row).to(tl.float32)
    target = tl.load(targets_ptr + row).to(tl.int64)
    valid_target = (target >= 0) & (target < vocab_size)

    x = tl.load(logits_ptr + row * stride_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
    probs = tl.exp(x - log_z)
    is_target = (cols == target) & valid_target
    dx = grad * (tl.where(is_target, 1.0, 0.0) - probs)
    tl.store(dlogits_ptr + out_row * stride_drow + cols, dx, mask=mask)


def _block_v_for(vocab_size: int) -> int:
    if vocab_size <= 1024:
        return max(128, triton.next_power_of_2(vocab_size))
    return _DEFAULT_BLOCK_V


def _score_rows(logits, targets):
    n_rows, vocab_size = logits.shape
    logps = logits.new_empty((n_rows,), dtype=torch.float32)
    log_z = torch.empty_like(logps)
    if n_rows:
        _active_logprobs_fwd_kernel[(n_rows,)](
            logits,
            targets,
            logps,
            log_z,
            vocab_size,
            logits.stride(0),
            BLOCK_V=_block_v_for(vocab_size),
            num_warps=8,
        )
    return logps, log_z


def _logits_gradient(logits, targets, log_z, grad_logps, live_rows=None):
    n_rows = logits.size(0) if live_rows is None else live_rows.numel()
    vocab_size = logits.size(1)
    dlogits = logits.new_empty((n_rows, vocab_size))
    if n_rows:
        block_v = _block_v_for(vocab_size)
        grid = (n_rows * triton.cdiv(vocab_size, block_v),)
        _active_logprobs_bwd_kernel[grid](
            logits,
            targets,
            log_z,
            grad_logps.contiguous(),
            dlogits,
            live_rows,
            vocab_size,
            logits.stride(0),
            dlogits.stride(0),
            BLOCK_V=block_v,
            num_warps=8,
        )
    return dlogits


class _ActiveTokenLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        targets = targets.contiguous()
        logps, log_z = _score_rows(logits, targets)
        ctx.save_for_backward(logits, targets, log_z)
        return logps

    @staticmethod
    def backward(ctx, grad_logps: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        return _logits_gradient(*ctx.saved_tensors, grad_logps), None


def active_token_logprobs_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Reference exact fp32 ``log_softmax(logits, dim=-1)`` gathered at ``targets``."""
    return F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def active_token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-token fp32 log-probabilities of ``targets`` under ``logits`` ``(..., V)``."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"active_token_logprobs expects targets {tuple(logits.shape[:-1])}, got {tuple(targets.shape)}"
        )
    if targets.numel() == 0:
        return torch.empty(targets.shape, device=logits.device, dtype=torch.float32)
    if not logits.is_cuda:
        return active_token_logprobs_eager(logits, targets)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    return _ActiveTokenLogprobs.apply(flat_logits, flat_targets).reshape(targets.shape)


class _ActiveLinearLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, temperature):
        logits = F.linear(hidden, weight)
        if temperature != 1.0:
            logits = logits / temperature
        targets = targets.contiguous()
        if logits.is_cuda:
            logps, log_z = _score_rows(logits, targets)
        else:
            logps, log_z = active_token_logprobs_eager(logits, targets), None
        ctx.save_for_backward(hidden, weight, logits, targets, log_z)
        ctx.temperature = temperature
        return logps

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_logps):
        hidden, weight, logits, targets, log_z = ctx.saved_tensors
        # The objective's live clamp, masks and any additional loss terms have already acted on this gradient.
        live = grad_logps.nonzero().flatten()
        count, total = live.numel(), grad_logps.numel()
        if qwen3_graph_diag_enabled() and total:
            logger.info("GRPO head backward live=%d/%d a=%.6f", count, total, count / total)
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        if not count:
            dh = torch.zeros_like(hidden) if need_hidden else None
            dw = torch.zeros_like(weight) if need_weight else None
            return dh, dw, None, None

        if log_z is not None:
            # Read the original row directly in Triton to avoid gathering a second vocabulary-wide plane.
            dlogits = _logits_gradient(logits, targets, log_z, grad_logps, live)
        else:
            with torch.enable_grad():
                rows = logits.index_select(0, live).requires_grad_()
                scores = active_token_logprobs_eager(rows, targets.index_select(0, live))
                (dlogits,) = torch.autograd.grad(scores, rows, grad_logps.index_select(0, live))
        if ctx.temperature != 1.0:
            dlogits.div_(ctx.temperature)
        dh = dw = None
        if need_hidden:
            dh = torch.mm(dlogits, weight)
            if count != total:
                dh = torch.zeros_like(hidden).index_copy_(0, live, dh)
        if need_weight:
            x = hidden if count == total else hidden.index_select(0, live)
            dw = torch.mm(dlogits.t(), x)
        return dh, dw, None, None


def active_linear_logprobs(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Score every row of a bias-free head. Backward synchronizes once for the compact output size."""
    if hidden.ndim != 2 or weight.ndim != 2 or targets.shape != hidden.shape[:1]:
        raise ValueError("Active linear log-probs need [N, H] hidden states, [V, H] weights and [N] targets.")
    hidden, weight = to_autocast_dtype(hidden, weight)
    return _ActiveLinearLogprobs.apply(hidden, weight, targets, temperature)
