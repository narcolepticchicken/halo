"""Fused squared-ReLU (``relu(x)^2``) Triton kernels, forward and backward, saving only the input tensor ``x`` instead
of both ``x`` and ``relu(x)``."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

logger = logging.getLogger(__name__)

_PROBE_VALUES = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)

_warmed_keys: set[tuple] = set()


def _squared_relu_eager(x: torch.Tensor) -> torch.Tensor:
    return torch.pow(torch.nn.functional.relu(x), 2)


def is_squared_relu_activation(act_fn: Callable | object) -> bool:
    """Behavioural probe matching ``ACT2FN['relu2']`` bit for bit across negative, zero and positive inputs."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_PROBE_VALUES, dtype=torch.float32, device="cpu")
        expected = _squared_relu_eager(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against squared ReLU; leaving it eager.")
        return False


def _launch_config(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows", "stride_x"])
def _squared_relu_fwd_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    width,
    stride_x,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    out_ty = y_ptr.dtype.element_ty
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        pos = tl.maximum(x, 0.0)
        y = (pos * pos).to(out_ty)
        tl.store(y_ptr + row * width + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_dy"])
def _squared_relu_bwd_kernel(
    x_ptr,
    dy_ptr,
    dx_ptr,
    n_rows,
    width,
    stride_x,
    stride_dy,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    dx_ty = dx_ptr.dtype.element_ty
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, (2.0 * x).to(dx_ty).to(tl.float32) * dy, 0.0).to(dx_ty)
        tl.store(dx_ptr + row * width + cols, dx, mask=mask)


def _as_2d_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    if t.ndim == 2:
        return t
    width = t.shape[-1]
    if t.is_contiguous():
        return t.view(-1, width)
    if t.ndim == 3 and t.shape[0] == 1:
        return t.squeeze(0)
    return t.contiguous().view(-1, width)


class _SquaredReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        width = orig_shape[-1]
        x_rows = _as_2d_rows(x)
        n_rows = x_rows.shape[0]
        y = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        if n_rows > 0 and width > 0:
            grid, tile = _launch_config(n_rows, width)
            _squared_relu_fwd_kernel[grid](x_rows, y, n_rows, width, x_rows.stride(0), **tile)
        ctx.save_for_backward(x_rows)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None
        (x_rows,) = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_rows, width = x_rows.shape
        if dy is None:
            return torch.zeros(orig_shape, device=x_rows.device, dtype=x_rows.dtype)
        dy_rows = _as_2d_rows(dy)
        dx = torch.empty((n_rows, width), device=x_rows.device, dtype=x_rows.dtype)
        if n_rows > 0 and width > 0:
            grid, tile = _launch_config(n_rows, width)
            _squared_relu_bwd_kernel[grid](
                x_rows, dy_rows, dx, n_rows, width, x_rows.stride(0), dy_rows.stride(0), **tile
            )
        return dx.view(orig_shape)


def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """``relu(x)^2`` on CUDA via a single-pass Triton kernel, or eager PyTorch off CUDA."""
    if x.is_cuda:
        return _SquaredReLU.apply(x)
    return _squared_relu_eager(x)


def warm_squared_relu_kernels(
    device: torch.device,
    *,
    widths: tuple[int, ...] = (1024, 2048),
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Precompile both width buckets (``<= 1024`` and ``> 1024``) forward and backward on ``device``."""
    for width in widths:
        bucket = width <= 1024
        for dtype in dtypes:
            key = (device, bucket, dtype)
            if key in _warmed_keys:
                continue
            with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
                x = torch.zeros((16, width), device=device, dtype=dtype, requires_grad=True)
                out = squared_relu(x)
                torch.autograd.grad(out.sum(), (x,))
            _warmed_keys.add(key)
