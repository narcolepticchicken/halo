"""Qwen3 RMSNorm with fp32 row statistics and the Llama cast before the learned scale."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_MAX_WIDTH = 8192
_DW_COLS = 16
_DW_ROWS = 128


def _inverse_rms(values: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)


class _UnitRMS(torch.autograd.Function):
    """Keep the inverse RMS per row and form the correction before broadcasting it across features."""

    @staticmethod
    def forward(ctx, values, eps):
        rstd = _inverse_rms(values, eps)
        ctx.save_for_backward(values, rstd)
        ctx.eps = eps
        return values * rstd

    @staticmethod
    def backward(ctx, g):
        values, rstd = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Higher derivatives need the dependence of the saved statistic on the input.
            rstd = _inverse_rms(values, ctx.eps)
        correction = (g * values).sum(dim=-1, keepdim=True) * rstd.pow(3) / values.shape[-1]
        return g * rstd - correction * values, None


def rms_norm_llama_pure(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize before applying the scale, preserving the input and gradient rounding boundaries."""
    if x.dtype == torch.bfloat16 and not torch.is_autocast_enabled():
        return weight * _UnitRMS.apply(x.float(), eps).to(x.dtype)
    return weight * F.rms_norm(x, (x.shape[-1],), None, eps)


@triton.jit
def _forward_values(x, weight, eps, width: tl.constexpr):
    values = x.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(values * values, axis=0) / width + eps)
    unit = (values * rstd).to(x.dtype).to(tl.float32)
    return (weight.to(tl.float32) * unit).to(x.dtype), rstd


@triton.jit
def _dx_values(x, weight, dy, rstd, width: tl.constexpr):
    values = x.to(tl.float32)
    g = (dy.to(tl.float32) * weight.to(tl.float32)).to(x.dtype).to(tl.float32)
    correction = tl.sum(g * values, axis=0) * (rstd * rstd * rstd) / width
    return (g * rstd - correction * values).to(x.dtype)


@triton.jit
def _dw_values(x, dy, rstd):
    unit = (x.to(tl.float32) * rstd).to(x.dtype).to(tl.float32)
    return (dy.to(tl.float32) * unit).to(x.dtype).to(tl.float32)


@triton.jit(do_not_specialize=["eps"])
def _rms_fwd_kernel(x_ptr, w_ptr, out_ptr, rstd_ptr, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = row * WIDTH + cols
    x = tl.load(x_ptr + idx, mask=cols < WIDTH, other=0.0)
    w = tl.load(w_ptr + cols, mask=cols < WIDTH, other=0.0)
    y, rstd = _forward_values(x, w, eps, WIDTH)
    tl.store(out_ptr + idx, y, mask=cols < WIDTH)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dw_ptr,
    n_rows,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    DW_COLS: tl.constexpr,
    DW_ROWS: tl.constexpr,
):
    # Column programs reduce all rows in fixed order, so dW needs neither atomics nor a partials buffer.
    pid = tl.program_id(0).to(tl.int64)
    dw_blocks = tl.cdiv(WIDTH, DW_COLS)
    if pid < dw_blocks:
        cols = pid * DW_COLS + tl.arange(0, DW_COLS)
        partials = tl.zeros((DW_ROWS, DW_COLS), tl.float32)
        for start in range(0, n_rows, DW_ROWS):
            rows = start + tl.arange(0, DW_ROWS)
            idx = rows[:, None].to(tl.int64) * WIDTH + cols[None, :]
            mask = (rows[:, None] < n_rows) & (cols[None, :] < WIDTH)
            x = tl.load(x_ptr + idx, mask=mask, other=0.0)
            dy = tl.load(dy_ptr + idx, mask=mask, other=0.0)
            rstd = tl.load(rstd_ptr + rows, mask=rows < n_rows, other=0.0)
            partials += _dw_values(x, dy, rstd[:, None])
        tl.store(dw_ptr + cols, tl.sum(partials, axis=0), mask=cols < WIDTH)
        return

    row = pid - dw_blocks
    cols = tl.arange(0, BLOCK)
    idx = row * WIDTH + cols
    x = tl.load(x_ptr + idx, mask=cols < WIDTH, other=0.0)
    dy = tl.load(dy_ptr + idx, mask=cols < WIDTH, other=0.0)
    w = tl.load(w_ptr + cols, mask=cols < WIDTH, other=0.0)
    rstd = tl.load(rstd_ptr + row)
    tl.store(dx_ptr + idx, _dx_values(x, w, dy, rstd, WIDTH), mask=cols < WIDTH)


class _Qwen3RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        width = x.size(-1)
        n_rows = x.numel() // width
        out = torch.empty_like(x)
        rstd = x.new_empty(n_rows, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        warps = 4 if block <= 4096 else 8
        _rms_fwd_kernel[(n_rows,)](x, weight, out, rstd, eps, width, block, num_warps=warps)
        ctx.save_for_backward(x, weight, rstd)
        ctx.eps, ctx.block, ctx.warps = eps, block, warps
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        if torch.is_grad_enabled():
            inputs = tuple(t for t in (x, weight) if t.requires_grad)
            y = rms_norm_llama_pure(x, weight, ctx.eps)
            grads = iter(torch.autograd.grad(y, inputs, dy, create_graph=True))
            return next(grads) if x.requires_grad else None, next(grads) if weight.requires_grad else None, None

        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        width, n_rows = x.size(-1), rstd.numel()
        grid = (n_rows + triton.cdiv(width, _DW_COLS),)
        _rms_bwd_kernel[grid](
            x, weight, dy.contiguous(), rstd, dx, dw, n_rows, width, ctx.block, _DW_COLS, _DW_ROWS, num_warps=ctx.warps
        )
        return dx, dw, None


def qwen3_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fuse input normalization and scaling for dense CUDA rows with one launch per direction."""
    if (
        x.is_cuda
        and x.device == weight.device
        and type(x) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and x.dtype == weight.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.numel() > 0
        and x.size(-1) <= _MAX_WIDTH
        and weight.shape == (x.size(-1),)
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return _Qwen3RMSNorm.apply(x, weight, float(eps))
    return rms_norm_llama_pure(x, weight, eps)
