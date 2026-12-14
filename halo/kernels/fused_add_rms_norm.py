"""A residual add and the next block's RMSNorm, with fp32 reductions and weight multiplication."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_MAX_WIDTH = 8192
_MAX_DW_ROWS = 256


@triton.jit
def _add_rms_norm_fwd_kernel(
    r_ptr, m_ptr, w_ptr, s_ptr, y_ptr, inv_ptr, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    active = col < WIDTH
    offset = row * WIDTH + col
    residual = tl.load(r_ptr + offset, mask=active, other=0.0).to(tl.float32)
    mixer = tl.load(m_ptr + offset, mask=active, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + col, mask=active, other=0.0).to(tl.float32)
    # Add in the residual stream before casting to the norm's input dtype.
    summed = (residual + mixer).to(s_ptr.dtype.element_ty)
    tl.store(s_ptr + offset, summed, mask=active)
    x = summed.to(y_ptr.dtype.element_ty).to(tl.float32)
    mean_sq = tl.math.div_rn(tl.sum(x * x, axis=0), tl.full((), WIDTH, dtype=tl.float32))
    inv = libdevice.rsqrt(mean_sq + eps)
    tl.store(inv_ptr + row, inv)
    tl.store(y_ptr + offset, (x * inv) * weight, mask=active)


@triton.jit(do_not_specialize=["rows", "programs"])
def _add_rms_norm_bwd_kernel(
    s_ptr,
    w_ptr,
    inv_ptr,
    ds_ptr,
    dy_ptr,
    dx_ptr,
    dw_ptr,
    rows,
    programs,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DS: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    active = col < WIDTH
    weight = tl.load(w_ptr + col, mask=active, other=0.0).to(tl.float32)
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    stop = rows if NEED_DW else pid + 1
    step = programs if NEED_DW else 1
    for row in range(pid, stop, step):
        offset = row * WIDTH + col
        summed = tl.load(s_ptr + offset, mask=active, other=0.0)
        x = summed.to(dy_ptr.dtype.element_ty).to(tl.float32)
        inv = tl.load(inv_ptr + row)
        dy = tl.load(dy_ptr + offset, mask=active, other=0.0).to(tl.float32)
        if NEED_DW:
            dw += dy * (x * inv)
        grad = dy * weight
        dinv = tl.sum(grad * x, axis=0)
        dvar = (-0.5 * dinv) * (inv * inv * inv)
        dx = grad * inv + tl.math.div_rn(dvar, tl.full((), WIDTH, dtype=tl.float32)) * (2.0 * x)
        # Each cast in the forward rounds its incoming gradient before the two paths join.
        dx = dx.to(dy_ptr.dtype.element_ty).to(s_ptr.dtype.element_ty)
        if HAS_DS:
            ds = tl.load(ds_ptr + offset, mask=active, other=0.0)
            dx = dx.to(tl.float32) + ds.to(tl.float32)
        tl.store(dx_ptr + offset, dx, mask=active)
    if NEED_DW:
        tl.store(dw_ptr + pid * WIDTH + col, dw, mask=active)


class _FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, mixer_out, weight, eps, output_dtype):
        ctx.set_materialize_grads(False)
        width = weight.numel()
        rows = residual.numel() // width
        summed = residual.new_empty(residual.shape, dtype=torch.promote_types(residual.dtype, mixer_out.dtype))
        y = residual.new_empty(residual.shape, dtype=output_dtype)
        inv = residual.new_empty(rows, dtype=torch.float32)
        w = weight.contiguous()
        if rows:
            _add_rms_norm_fwd_kernel[(rows,)](
                residual.contiguous(),
                mixer_out.contiguous(),
                w,
                summed,
                y,
                inv,
                float(eps),
                WIDTH=width,
                BLOCK=triton.next_power_of_2(width),
            )
        ctx.save_for_backward(summed, w, inv)
        return summed, y

    @staticmethod
    @once_differentiable
    def backward(ctx, ds, dy):
        summed, weight, inv = ctx.saved_tensors
        if dy is None:
            return ds, ds, None, None, None
        rows, width = inv.numel(), weight.numel()
        dx = torch.empty_like(summed)
        need_dw = ctx.needs_input_grad[2]
        if not rows:
            return dx, dx, torch.zeros_like(weight) if need_dw else None, None, None
        programs = min(rows, _MAX_DW_ROWS) if need_dw else rows
        partial = inv.new_empty((programs, width)) if need_dw else inv
        _add_rms_norm_bwd_kernel[(programs,)](
            summed,
            weight,
            inv,
            ds.contiguous() if ds is not None else summed,
            dy.contiguous(),
            dx,
            partial,
            rows,
            programs,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            HAS_DS=ds is not None,
            NEED_DW=need_dw,
            num_warps=8 if need_dw and width > 2048 else 4,
        )
        dw = partial.sum(0).to(weight.dtype) if need_dw else None
        return dx, dx, dw, None, None


def fused_add_rms_norm(
    residual: torch.Tensor,
    mixer_out: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    cast_input: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the residual sum and its RMSNorm. The final norm keeps the sum's dtype (``cast_input=False``)."""
    if residual.shape != mixer_out.shape or weight.shape != residual.shape[-1:]:
        raise ValueError("RMSNorm requires matching residual and mixer shapes and a weight along the last axis.")
    if residual.device != mixer_out.device or weight.device != residual.device:
        raise ValueError("RMSNorm requires both residual inputs and the norm weight on the same device.")
    if (
        residual.is_cuda
        and residual.dtype == mixer_out.dtype
        and residual.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype in (residual.dtype, torch.float32)
        and 0 < weight.numel() <= _MAX_WIDTH
    ):
        dtype = weight.dtype if cast_input else residual.dtype
        return _FusedAddRMSNorm.apply(residual, mixer_out, weight, eps, dtype)
    summed = residual + mixer_out
    x = summed.to(weight.dtype) if cast_input else summed
    if x.dtype != weight.dtype:
        return summed, F.rms_norm(x.float(), weight.shape, weight.float(), eps).to(x.dtype)
    return summed, F.rms_norm(x, weight.shape, weight, eps)


@functools.cache
def warm_add_rms_norm_kernels(
    device: torch.device,
    width: int,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    *,
    final: bool,
) -> None:
    """Warm the frozen and trainable weight gradients before adapters can freeze a loaded norm."""
    if not 0 < width <= _MAX_WIDTH:
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        x = torch.zeros((2, width), dtype=dtype, device=device, requires_grad=True)
        w = torch.ones(width, dtype=weight_dtype, device=device)
        for trainable in (False, True):
            w.requires_grad_(trainable)
            summed, y = fused_add_rms_norm(x, x, w, 1e-5, cast_input=not final)
            loss = y.sum() if final else y.sum() + summed.sum()
            torch.autograd.grad(loss, (x, w) if trainable else (x,))
