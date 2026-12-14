"""Fused per-group gated RMSNorm Triton kernels (forward and backward) for Nemotron-H's ``NemotronHRMSNormGated``,
supporting strided inputs and atomic-free weight-gradient reduction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_MAX_FUSED_GROUP_SIZE = 8192
_MAX_DW_ROW_PROGRAMS = 256

_warmed_keys: set[tuple] = set()


@triton.jit(do_not_specialize=["n_rows", "stride_x_row", "stride_g_row"])
def _gated_rms_norm_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    group_size,
    num_groups,
    stride_x_row,
    stride_g_row,
    eps,
    HAS_GATE: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = grp * group_size + offs

    x_ty = x_ptr.dtype.element_ty
    y_ty = y_ptr.dtype.element_ty

    x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(g_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + libdevice.exp(-g))
        u = x * (g * sig)
    else:
        u = x

    var = tl.sum(u * u, axis=0) / group_size
    rstd = libdevice.rsqrt(var + eps)
    tl.store(rstd_ptr + row * num_groups + grp, rstd)

    normed = u * rstd
    if ROUND_BEFORE_WEIGHT:
        normed = normed.to(x_ty).to(tl.float32)
    w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    y = (normed * w).to(y_ty)
    tl.store(y_ptr + (row * num_groups + grp) * group_size + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_x_row", "stride_g_row", "stride_dy_row"])
def _gated_rms_norm_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    dg_ptr,
    dw_part_ptr,
    n_rows,
    group_size,
    num_groups,
    stride_x_row,
    stride_g_row,
    stride_dy_row,
    HAS_GATE: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DG: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    num_row_progs = tl.num_programs(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)

    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = grp * group_size + offs
    hidden_size = num_groups * group_size

    x_ty = x_ptr.dtype.element_ty
    w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    for row in range(pid_row, n_rows, num_row_progs):
        x = tl.load(x_ptr + row * stride_x_row + col, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy_row + col, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * num_groups + grp)

        if HAS_GATE:
            g = tl.load(g_ptr + row * stride_g_row + col, mask=mask, other=0.0).to(tl.float32)
            sig = 1.0 / (1.0 + libdevice.exp(-g))
            silu_g = g * sig
            u = x * silu_g
        else:
            g = tl.zeros((BLOCK_G,), dtype=tl.float32)
            sig = tl.zeros((BLOCK_G,), dtype=tl.float32)
            silu_g = tl.zeros((BLOCK_G,), dtype=tl.float32)
            u = x

        u_hat = u * rstd
        normed_for_w = u_hat.to(x_ty).to(tl.float32) if ROUND_BEFORE_WEIGHT else u_hat
        if NEED_DW:
            dw_acc += dy * normed_for_w

        if NEED_DX or NEED_DG:
            du_hat = (dy * w).to(x_ty).to(tl.float32) if ROUND_BEFORE_WEIGHT else (dy * w)
            c1 = tl.sum(du_hat * u_hat, axis=0) / group_size
            du = rstd * (du_hat - u_hat * c1)
            out_base = row * hidden_size + col
            if NEED_DX:
                dx_val = (du * silu_g) if HAS_GATE else du
                tl.store(dx_ptr + out_base, dx_val.to(dx_ptr.dtype.element_ty), mask=mask)
            if HAS_GATE and NEED_DG:
                dsilu = sig * (1.0 + g * (1.0 - sig))
                dg_val = du * x * dsilu
                tl.store(dg_ptr + out_base, dg_val.to(dg_ptr.dtype.element_ty), mask=mask)

    if NEED_DW:
        tl.store(dw_part_ptr + pid_row * hidden_size + col, dw_acc, mask=mask)


def _as_strided_rows(tensor: torch.Tensor, hidden_size: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 2:
        return tensor
    # Preserve zero-copy row stride when leading dims collapse cleanly (e.g. [B, S, D] slice of projected_states).
    flat = tensor.view(-1, hidden_size) if tensor.is_contiguous() else None
    if flat is not None:
        return flat
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        return tensor.squeeze(0)
    if tensor.ndim == 3 and tensor.stride(0) == tensor.shape[1] * tensor.stride(1):
        return tensor.as_strided((tensor.shape[0] * tensor.shape[1], hidden_size), (tensor.stride(1), 1))
    return tensor.contiguous().view(-1, hidden_size)


class _GatedGroupRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        num_groups = hidden_size // group_size
        x_rows = _as_strided_rows(hidden_states, hidden_size)
        n_rows = x_rows.shape[0]
        has_gate = gate is not None
        g_rows = _as_strided_rows(gate, hidden_size) if has_gate else x_rows
        weight_contig = weight.contiguous()

        resolved_out_dtype = (
            out_dtype if out_dtype is not None else torch.promote_types(hidden_states.dtype, weight.dtype)
        )
        round_before_weight = hidden_states.dtype != torch.float32
        y = torch.empty((n_rows, hidden_size), device=hidden_states.device, dtype=resolved_out_dtype)
        rstd = torch.empty((n_rows, num_groups), device=hidden_states.device, dtype=torch.float32)

        if n_rows > 0:
            block_g = max(16, triton.next_power_of_2(group_size))
            num_warps = 4 if block_g <= 1024 else 8
            _gated_rms_norm_fwd_kernel[(n_rows, num_groups)](
                x_rows,
                g_rows,
                weight_contig,
                y,
                rstd,
                n_rows,
                group_size,
                num_groups,
                x_rows.stride(0),
                g_rows.stride(0),
                float(eps),
                HAS_GATE=has_gate,
                ROUND_BEFORE_WEIGHT=round_before_weight,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )

        ctx.save_for_backward(x_rows, g_rows if has_gate else hidden_states.new_empty(0), weight_contig, rstd)
        ctx.orig_shape = orig_shape
        ctx.gate_shape = gate.shape if has_gate else None
        ctx.gate_dtype = gate.dtype if has_gate else None
        ctx.group_size = group_size
        ctx.has_gate = has_gate
        ctx.round_before_weight = round_before_weight
        return y.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor | None):
        x_rows, g_saved, weight_contig, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        hidden_size = orig_shape[-1]
        group_size = ctx.group_size
        num_groups = hidden_size // group_size
        n_rows = x_rows.shape[0]
        has_gate = ctx.has_gate

        need_dx = bool(ctx.needs_input_grad[0])
        need_dg = bool(has_gate and ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_dg or need_dw):
            return None, None, None, None, None, None

        if dy is None:
            dy_rows = torch.zeros(
                (n_rows, hidden_size),
                device=x_rows.device,
                dtype=torch.promote_types(x_rows.dtype, weight_contig.dtype),
            )
        else:
            dy_rows = _as_strided_rows(dy, hidden_size)

        dx = torch.empty((n_rows, hidden_size), device=x_rows.device, dtype=x_rows.dtype) if need_dx else x_rows
        dg = (
            torch.empty((n_rows, hidden_size), device=x_rows.device, dtype=ctx.gate_dtype)
            if need_dg
            else (g_saved if has_gate else x_rows)
        )

        if n_rows == 0:
            dw = torch.zeros_like(weight_contig) if need_dw else None
            return (
                dx.view(orig_shape) if need_dx else None,
                dg.view(ctx.gate_shape) if need_dg else None,
                dw,
                None,
                None,
                None,
            )

        num_row_progs = min(_MAX_DW_ROW_PROGRAMS, max(1, triton.cdiv(n_rows, 8))) if need_dw else n_rows
        dw_part = (
            torch.empty((num_row_progs, hidden_size), device=x_rows.device, dtype=torch.float32) if need_dw else rstd
        )
        block_g = max(16, triton.next_power_of_2(group_size))
        num_warps = 4 if block_g <= 1024 else 8
        _gated_rms_norm_bwd_kernel[(num_row_progs, num_groups)](
            x_rows,
            g_saved if has_gate else x_rows,
            weight_contig,
            dy_rows,
            rstd,
            dx,
            dg,
            dw_part,
            n_rows,
            group_size,
            num_groups,
            x_rows.stride(0),
            g_saved.stride(0) if has_gate else x_rows.stride(0),
            dy_rows.stride(0),
            HAS_GATE=has_gate,
            ROUND_BEFORE_WEIGHT=ctx.round_before_weight,
            NEED_DX=need_dx,
            NEED_DG=need_dg,
            NEED_DW=need_dw,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight_contig.dtype) if need_dw else None
        return (
            dx.view(orig_shape) if need_dx else None,
            dg.view(ctx.gate_shape) if need_dg else None,
            dw,
            None,
            None,
            None,
        )


def supports_fused_gated_group_rms_norm(hidden_size: int, group_size: int) -> bool:
    return group_size >= 1 and group_size <= _MAX_FUSED_GROUP_SIZE and hidden_size % group_size == 0


def gated_group_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused ``NemotronHRMSNormGated`` on CUDA: fp32 SiLU gate + per-group RMSNorm + weight multiply."""
    if out_dtype is not None and not out_dtype.is_floating_point:
        raise ValueError(f"out_dtype must be a floating-point dtype, got {out_dtype!r}")
    return _GatedGroupRMSNorm.apply(hidden_states, gate, weight, group_size, eps, out_dtype)


def warm_gated_rms_norm_kernels(
    device: torch.device,
    *,
    hidden_size: int = 4096,
    group_size: int = 512,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Precompile forward and backward specializations (LoRA frozen-weight and full-finetune trainable-weight)."""
    if not supports_fused_gated_group_rms_norm(hidden_size, group_size):
        return
    block_g = max(16, triton.next_power_of_2(group_size))
    key = (device, block_g, weight_dtype)
    if key in _warmed_keys:
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        for x_dtype in (torch.float32, weight_dtype):
            for out_dt in (None, weight_dtype) if x_dtype == torch.float32 else (None,):
                for train_weight in (False, True):
                    x = torch.zeros((4, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
                    g = torch.zeros((4, hidden_size), device=device, dtype=weight_dtype, requires_grad=True)
                    w = torch.ones((hidden_size,), device=device, dtype=weight_dtype, requires_grad=train_weight)
                    out = gated_group_rms_norm(x, g, w, group_size, 1e-5, out_dtype=out_dt)
                    targets = (x, g, w) if train_weight else (x, g)
                    torch.autograd.grad(out.sum(), targets)
    _warmed_keys.add(key)
