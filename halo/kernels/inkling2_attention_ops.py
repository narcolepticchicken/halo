"""Fused Triton kernels for Inkling 2 attention norms/clips, log scaling, output gating, and sink scaling."""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

_GATE_BLOCK_SIZE = 1024
_L2_EPS = 1e-6
_L2_EPS_CONSTEXPR = tl.constexpr(1e-6)


def fused_l2_clip_enabled() -> bool:
    """Whether to dispatch Inkling 2 L2Clip/ScaledL2Clip/LogScaledL2Clip to fused Triton kernels on CUDA."""
    return os.environ.get("HALO_INKLING_FUSED_L2_CLIP", "1") != "0"


def fused_gate_proj_enabled() -> bool:
    """Whether to dispatch Inkling 2 attention output sigmoid gating to fused Triton kernels on CUDA."""
    return os.environ.get("HALO_INKLING_FUSED_GATE_PROJ", "1") != "0"


def fused_sink_scale_enabled() -> bool:
    """Whether to fuse attention sink normalization and [B, H, Q, D] -> [B, Q, H, D] layout conversion."""
    return os.environ.get("HALO_INKLING_FUSED_SINK_SCALE", "1") != "0"


@triton.jit(do_not_specialize=["total_rows", "seq_len", "threshold", "log_alpha", "log_floor"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    total_rows,
    seq_len,
    pos_stride_b,
    pos_stride_s,
    threshold,
    log_alpha,
    log_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < total_rows
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    mask = r_mask[:, None] & d_mask[None, :]

    x_in = tl.load(x_ptr + r_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0)
    x_f = x_in.to(tl.float32)
    h_idx = r_offs - (r_offs // H) * H
    if HAS_SCALE:
        s_f = tl.load(scale_ptr + h_idx[:, None] * D + d_offs[None, :], mask=mask, other=1.0).to(tl.float32)
        u = x_f * s_f
    else:
        u = x_f

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    factor = tl.minimum(threshold / (norm + _L2_EPS_CONSTEXPR), 1.0)
    y_clip = (u * factor[:, None]).to(x_ptr.dtype.element_ty)

    if HAS_LOG_SCALE:
        tok_idx = r_offs // H
        b_idx = tok_idx // seq_len
        s_idx = tok_idx - b_idx * seq_len
        pos = tl.load(pos_ptr + b_idx * pos_stride_b + s_idx * pos_stride_s, mask=r_mask, other=0).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) / log_floor, 1.0))
        y = (y_clip.to(tl.float32) * tau[:, None]).to(out_ptr.dtype.element_ty)
    else:
        y = y_clip

    tl.store(out_ptr + r_offs[:, None] * D + d_offs[None, :], y, mask=mask)


@triton.jit(do_not_specialize=["total_rows", "seq_len", "threshold", "log_alpha", "log_floor"])
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    dscale_part_ptr,
    total_rows,
    seq_len,
    pos_stride_b,
    pos_stride_s,
    threshold,
    log_alpha,
    log_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < total_rows
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    mask = r_mask[:, None] & d_mask[None, :]

    x_f = tl.load(x_ptr + r_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    dout_f = tl.load(dout_ptr + r_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    h_idx = r_offs - (r_offs // H) * H

    if HAS_SCALE:
        s_f = tl.load(scale_ptr + h_idx[:, None] * D + d_offs[None, :], mask=mask, other=1.0).to(tl.float32)
        u = x_f * s_f
    else:
        s_f = tl.full((BLOCK_R, BLOCK_D), 1.0, dtype=tl.float32)
        u = x_f

    if HAS_LOG_SCALE:
        tok_idx = r_offs // H
        b_idx = tok_idx // seq_len
        s_idx = tok_idx - b_idx * seq_len
        pos = tl.load(pos_ptr + b_idx * pos_stride_b + s_idx * pos_stride_s, mask=r_mask, other=0).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) / log_floor, 1.0))
        # Match eager LogScaledL2Clip's intermediate cast of y_clip before * tau.
        g = (dout_f * tau[:, None]).to(dout_ptr.dtype.element_ty).to(tl.float32)
    else:
        g = dout_f

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    denom = norm + _L2_EPS_CONSTEXPR
    raw_scale = threshold / denom
    clipped = raw_scale < 1.0
    dot_gu = tl.sum(g * u, axis=1)
    safe_nd = tl.where(norm > 0.0, norm * denom, 1.0)
    du_clipped = raw_scale[:, None] * (g - (dot_gu / safe_nd)[:, None] * u)
    du = tl.where(clipped[:, None], du_clipped, g)

    if NEED_X:
        dx = du * s_f if HAS_SCALE else du
        tl.store(dx_ptr + r_offs[:, None] * D + d_offs[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)
    if NEED_SCALE:
        dscale_row = tl.where(mask, du * x_f, 0.0)
        tl.store(dscale_part_ptr + r_offs[:, None] * D + d_offs[None, :], dscale_row, mask=mask)


class _FusedL2ClipFunction(torch.autograd.Function):
    """Fused L2Clip / ScaledL2Clip / LogScaledL2Clip saving only ``x`` (plus optional scale/pos)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float | None,
        log_floor: float | None,
    ) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"Expected x with at least 2 dims, got {tuple(x.shape)}.")
        head_dim = x.shape[-1]
        num_heads = x.shape[-2]
        x_c = x.contiguous()
        has_scale = scale is not None
        scale_c = scale.contiguous() if has_scale else x_c.new_empty((1,))
        has_log = log_alpha is not None and log_floor is not None
        if has_log:
            if position_ids is None or position_ids.ndim != 2 or x_c.ndim != 4:
                raise ValueError(
                    f"LogScaledL2Clip requires 4D x [B, S, H, D] and 2D position_ids, got {tuple(x.shape)}."
                )
            pos_c = position_ids.contiguous()
            seq_len = x_c.shape[1]
            pos_stride_b = pos_c.stride(0) if pos_c.shape[0] > 1 else 0
            pos_stride_s = pos_c.stride(1)
        else:
            pos_c = x_c.new_empty((1,), dtype=torch.long)
            seq_len = 1
            pos_stride_b = 0
            pos_stride_s = 0

        total_rows = x_c.numel() // head_dim
        ctx.save_for_backward(x_c, scale_c, pos_c)
        ctx.has_scale = has_scale
        ctx.has_log = has_log
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha) if has_log else 0.0
        ctx.log_floor = float(log_floor) if has_log else 1.0
        ctx.seq_len = seq_len
        ctx.pos_stride_b = pos_stride_b
        ctx.pos_stride_s = pos_stride_s
        ctx.scale_shape = tuple(scale.shape) if has_scale else None
        ctx.scale_dtype = scale.dtype if has_scale else x.dtype

        if total_rows == 0:
            return torch.empty_like(x_c)

        out = torch.empty_like(x_c)
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = 4 if block_d <= 32 else 1
        num_warps = 1 if block_d <= 32 else 4
        grid = (triton.cdiv(total_rows, block_r),)
        _l2_clip_fwd_kernel[grid](
            x_c,
            scale_c,
            pos_c,
            out,
            total_rows,
            seq_len,
            pos_stride_b,
            pos_stride_s,
            ctx.threshold,
            ctx.log_alpha,
            ctx.log_floor,
            H=num_heads,
            D=head_dim,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            HAS_SCALE=has_scale,
            HAS_LOG_SCALE=has_log,
            num_warps=num_warps,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, scale_c, pos_c = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_scale = ctx.has_scale and ctx.needs_input_grad[1]
        if not (need_x or need_scale):
            return None, None, None, None, None, None

        head_dim = x_c.shape[-1]
        num_heads = x_c.shape[-2]
        total_rows = x_c.numel() // head_dim
        if total_rows == 0:
            dx = torch.empty_like(x_c) if need_x else None
            dscale = torch.zeros(ctx.scale_shape, device=x_c.device, dtype=ctx.scale_dtype) if need_scale else None
            return dx, dscale, None, None, None, None

        dout_c = grad_out.contiguous()
        dx = torch.empty_like(x_c) if need_x else x_c.new_empty((1,))
        dscale_part = (
            torch.empty((total_rows, head_dim), device=x_c.device, dtype=torch.float32)
            if need_scale
            else x_c.new_empty((1,), dtype=torch.float32)
        )
        block_d = max(16, triton.next_power_of_2(head_dim))
        block_r = 4 if block_d <= 32 else 1
        num_warps = 1 if block_d <= 32 else 4
        grid = (triton.cdiv(total_rows, block_r),)
        _l2_clip_bwd_kernel[grid](
            x_c,
            scale_c,
            pos_c,
            dout_c,
            dx,
            dscale_part,
            total_rows,
            ctx.seq_len,
            ctx.pos_stride_b,
            ctx.pos_stride_s,
            ctx.threshold,
            ctx.log_alpha,
            ctx.log_floor,
            H=num_heads,
            D=head_dim,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            HAS_SCALE=ctx.has_scale,
            HAS_LOG_SCALE=ctx.has_log,
            NEED_X=need_x,
            NEED_SCALE=need_scale,
            num_warps=num_warps,
        )
        dscale = None
        if need_scale:
            dscale = dscale_part.view(-1, num_heads, head_dim).sum(dim=0).to(ctx.scale_dtype)
        return (dx if need_x else None), dscale, None, None, None, None


def fused_l2_clip_eager(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_alpha: float | None = None,
    log_floor: float | None = None,
) -> torch.Tensor:
    """Eager reference matching Inkling 2 L2Clip / ScaledL2Clip / LogScaledL2Clip."""
    in_dtype = x.dtype
    u = x.float() if scale is None else x.float() * scale.float()
    norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    y = (u * (float(threshold) / (norm + _L2_EPS)).clamp(max=1.0)).to(in_dtype)
    if log_alpha is not None and log_floor is not None:
        if position_ids is None:
            raise ValueError("position_ids is required when log_alpha is set.")
        tau = 1.0 + float(log_alpha) * torch.log(
            ((position_ids + 1).float() / float(log_floor)).clamp(min=1.0)
        )
        y = (y.float() * tau[..., None, None]).to(in_dtype)
    return y


def fused_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    *,
    position_ids: torch.Tensor | None = None,
    log_alpha: float | None = None,
    log_floor: float | None = None,
) -> torch.Tensor:
    """Fused L2Clip / ScaledL2Clip / LogScaledL2Clip in Triton on CUDA, exact eager fallback on CPU."""
    if not x.is_cuda or not fused_l2_clip_enabled():
        return fused_l2_clip_eager(
            x, scale, threshold, position_ids=position_ids, log_alpha=log_alpha, log_floor=log_floor
        )
    return _FusedL2ClipFunction.apply(x, scale, position_ids, float(threshold), log_alpha, log_floor)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n_elements,
    NEED_A: tl.constexpr,
    NEED_G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if NEED_A:
        da = dy * s
        tl.store(da_ptr + offs, da.to(da_ptr.dtype.element_ty), mask=mask)
    if NEED_G:
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dg = dy * a * s * (1.0 - s)
        tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidGateMulFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        if attn_output.shape != gate_logits.shape:
            raise ValueError(f"Expected matching shapes, got {tuple(attn_output.shape)} and {tuple(gate_logits.shape)}.")
        a_c = attn_output.contiguous()
        g_c = gate_logits.contiguous()
        ctx.save_for_backward(a_c, g_c)
        n_elements = a_c.numel()
        if n_elements == 0:
            return torch.empty_like(a_c)
        out = torch.empty_like(a_c)
        grid = (triton.cdiv(n_elements, _GATE_BLOCK_SIZE),)
        _sigmoid_gate_mul_fwd_kernel[grid](a_c, g_c, out, n_elements, BLOCK_SIZE=_GATE_BLOCK_SIZE)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        need_a, need_g = ctx.needs_input_grad
        if not (need_a or need_g):
            return None, None
        n_elements = a_c.numel()
        if n_elements == 0:
            return (torch.empty_like(a_c) if need_a else None), (torch.empty_like(g_c) if need_g else None)
        dout_c = grad_out.contiguous()
        da = torch.empty_like(a_c) if need_a else a_c.new_empty((1,))
        dg = torch.empty_like(g_c) if need_g else g_c.new_empty((1,))
        grid = (triton.cdiv(n_elements, _GATE_BLOCK_SIZE),)
        _sigmoid_gate_mul_bwd_kernel[grid](
            a_c, g_c, dout_c, da, dg, n_elements, NEED_A=need_a, NEED_G=need_g, BLOCK_SIZE=_GATE_BLOCK_SIZE
        )
        return (da if need_a else None), (dg if need_g else None)


def fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Compute ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` in Triton on CUDA."""
    if not attn_output.is_cuda or not gate_logits.is_cuda or not fused_gate_proj_enabled():
        return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
    return _FusedSigmoidGateMulFunction.apply(attn_output, gate_logits)


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dst_ptr,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    seq_len,
    n_heads,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    qh = seq_len * n_heads
    b = pid // qh
    rem = pid - b * qh
    q = rem // n_heads
    h = rem - q * n_heads

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    lse_val = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink_val = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.sigmoid(lse_val - sink_val)

    x = tl.load(
        out_ptr + b * stride_ob + h * stride_oh + q * stride_oq + d_offs,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(dst_ptr + ((b * seq_len + q) * n_heads + h) * D + d_offs, (x * share).to(dst_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_bwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dout_ptr,
    d_out_ptr,
    d_lse_ptr,
    d_sinks_ptr,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_dob,
    stride_doh,
    stride_doq,
    stride_dsb,
    stride_dsh,
    stride_dsq,
    seq_len,
    n_heads,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_OUT: tl.constexpr,
    NEED_LSE: tl.constexpr,
    NEED_SINKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    qh = seq_len * n_heads
    b = pid // qh
    rem = pid - b * qh
    q = rem // n_heads
    h = rem - q * n_heads

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    lse_val = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink_val = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.sigmoid(lse_val - sink_val)

    dy = tl.load(dout_ptr + ((b * seq_len + q) * n_heads + h) * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if NEED_OUT:
        dx = dy * share
        tl.store(
            d_out_ptr + b * stride_dob + h * stride_doh + q * stride_doq + d_offs,
            dx.to(d_out_ptr.dtype.element_ty),
            mask=d_mask,
        )
    if NEED_LSE or NEED_SINKS:
        x = tl.load(
            out_ptr + b * stride_ob + h * stride_oh + q * stride_oq + d_offs,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        dot_val = tl.sum(dy * x, axis=0)
        ds = dot_val * share * (1.0 - share)
        if NEED_LSE:
            tl.store(d_lse_ptr + (b * n_heads + h) * seq_len + q, ds)
        if NEED_SINKS:
            tl.store(
                d_sinks_ptr + b * stride_dsb + h * stride_dsh + q * stride_dsq,
                (-ds).to(d_sinks_ptr.dtype.element_ty),
            )


class _FusedSinkScaleTransposeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out_bhqd: torch.Tensor, lse: torch.Tensor, sinks_4d: torch.Tensor) -> torch.Tensor:
        batch, n_heads, seq_len, head_dim = out_bhqd.shape
        out_c = out_bhqd if out_bhqd.stride(-1) == 1 else out_bhqd.contiguous()
        lse_f = lse.float().contiguous()
        sinks_3d = sinks_4d.squeeze(-1)
        if sinks_3d.shape != (batch, n_heads, seq_len) or any(st == 0 for st in sinks_3d.stride()):
            compute_dtype = torch.float64 if out_bhqd.dtype == torch.float64 else torch.float32
            share = torch.sigmoid(lse.to(compute_dtype) - sinks_4d.squeeze(-1).to(compute_dtype))
            return (out_bhqd * share.unsqueeze(-1)).to(out_bhqd.dtype).transpose(1, 2).contiguous()

        ctx.save_for_backward(out_c, lse_f, sinks_3d)
        dst = torch.empty((batch, seq_len, n_heads, head_dim), device=out_c.device, dtype=out_c.dtype)
        total = batch * seq_len * n_heads
        if total > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            num_warps = 1 if block_d <= 32 else 4
            _sink_scale_transpose_fwd_kernel[(total,)](
                out_c,
                lse_f,
                sinks_3d,
                dst,
                *out_c.stride()[:3],
                *lse_f.stride(),
                *sinks_3d.stride(),
                seq_len,
                n_heads,
                D=head_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return dst

    @staticmethod
    def backward(ctx, grad_dst: torch.Tensor):
        out_c, lse_f, sinks_3d = ctx.saved_tensors
        need_out, need_lse, need_sinks = ctx.needs_input_grad
        if not (need_out or need_lse or need_sinks):
            return None, None, None
        batch, n_heads, seq_len, head_dim = out_c.shape
        if batch * seq_len * n_heads == 0:
            return (
                torch.empty_like(out_c) if need_out else None,
                torch.empty_like(lse_f) if need_lse else None,
                torch.empty(sinks_3d.shape + (1,), device=sinks_3d.device, dtype=sinks_3d.dtype) if need_sinks else None,
            )

        dout_c = grad_dst.contiguous()
        d_out = torch.empty_like(out_c) if need_out else out_c.new_empty((1,))
        d_lse = torch.empty_like(lse_f) if need_lse else lse_f.new_empty((1,))
        if need_sinks:
            if sinks_3d.stride(1) < sinks_3d.stride(2):
                d_sinks_3d = torch.empty(
                    (batch, seq_len, n_heads), device=sinks_3d.device, dtype=sinks_3d.dtype
                ).transpose(1, 2)
            else:
                d_sinks_3d = torch.empty((batch, n_heads, seq_len), device=sinks_3d.device, dtype=sinks_3d.dtype)
        else:
            d_sinks_3d = sinks_3d.new_empty((1,))

        block_d = max(16, triton.next_power_of_2(head_dim))
        num_warps = 1 if block_d <= 32 else 4
        _sink_scale_transpose_bwd_kernel[(batch * seq_len * n_heads,)](
            out_c,
            lse_f,
            sinks_3d,
            dout_c,
            d_out,
            d_lse,
            d_sinks_3d,
            *out_c.stride()[:3],
            *lse_f.stride(),
            *sinks_3d.stride(),
            *(d_out.stride()[:3] if need_out else (0, 0, 0)),
            *(d_sinks_3d.stride() if need_sinks else (0, 0, 0)),
            seq_len,
            n_heads,
            D=head_dim,
            BLOCK_D=block_d,
            NEED_OUT=need_out,
            NEED_LSE=need_lse,
            NEED_SINKS=need_sinks,
            num_warps=num_warps,
        )
        return (
            (d_out if need_out else None),
            (d_lse if need_lse else None),
            (d_sinks_3d.unsqueeze(-1) if need_sinks else None),
        )


def fused_sink_scale_and_transpose(out_bhqd: torch.Tensor, lse: torch.Tensor, sinks_4d: torch.Tensor) -> torch.Tensor:
    """Scale ``out_bhqd`` by ``sigmoid(lse - sinks)`` and write contiguous ``[B, Q, H, D]`` in one kernel."""
    sinks_3d = sinks_4d.squeeze(-1)
    if (
        out_bhqd.is_cuda
        and out_bhqd.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and fused_sink_scale_enabled()
        and sinks_3d.shape == out_bhqd.shape[:3]
        and not any(st == 0 for st in sinks_3d.stride())
    ):
        return _FusedSinkScaleTransposeFunction.apply(out_bhqd, lse, sinks_4d)
    compute_dtype = torch.float64 if out_bhqd.dtype == torch.float64 else torch.float32
    sink_share = torch.sigmoid(lse.to(compute_dtype) - sinks_3d.to(compute_dtype))
    out = (out_bhqd * sink_share.unsqueeze(-1)).to(out_bhqd.dtype)
    return out.transpose(1, 2).contiguous()


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_gate_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    gate_ptr,
    dst_ptr,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    seq_len,
    n_heads,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    qh = seq_len * n_heads
    b = pid // qh
    rem = pid - b * qh
    q = rem // n_heads
    h = rem - q * n_heads

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    lse_val = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink_val = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.sigmoid(lse_val - sink_val)

    bqh_off = ((b * seq_len + q) * n_heads + h) * D + d_offs
    x = tl.load(out_ptr + b * stride_ob + h * stride_oh + q * stride_oq + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + bqh_off, mask=d_mask, other=0.0).to(tl.float32)
    out = x * share * tl.sigmoid(g)
    tl.store(dst_ptr + bqh_off, out.to(dst_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_gate_bwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    gate_ptr,
    dout_ptr,
    d_out_ptr,
    d_lse_ptr,
    d_sinks_ptr,
    d_gate_ptr,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_dob,
    stride_doh,
    stride_doq,
    stride_dsb,
    stride_dsh,
    stride_dsq,
    seq_len,
    n_heads,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_OUT: tl.constexpr,
    NEED_LSE: tl.constexpr,
    NEED_SINKS: tl.constexpr,
    NEED_GATE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    qh = seq_len * n_heads
    b = pid // qh
    rem = pid - b * qh
    q = rem // n_heads
    h = rem - q * n_heads

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    lse_val = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink_val = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.sigmoid(lse_val - sink_val)

    bqh_off = ((b * seq_len + q) * n_heads + h) * D + d_offs
    dy = tl.load(dout_ptr + bqh_off, mask=d_mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + bqh_off, mask=d_mask, other=0.0).to(tl.float32)
    sig_g = tl.sigmoid(g)
    dy_scaled = dy * sig_g

    if NEED_OUT:
        tl.store(
            d_out_ptr + b * stride_dob + h * stride_doh + q * stride_doq + d_offs,
            (dy_scaled * share).to(d_out_ptr.dtype.element_ty),
            mask=d_mask,
        )
    if NEED_LSE or NEED_SINKS or NEED_GATE:
        x = tl.load(out_ptr + b * stride_ob + h * stride_oh + q * stride_oq + d_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
        if NEED_GATE:
            dg = dy * (x * share) * sig_g * (1.0 - sig_g)
            tl.store(d_gate_ptr + bqh_off, dg.to(d_gate_ptr.dtype.element_ty), mask=d_mask)
        if NEED_LSE or NEED_SINKS:
            dot_val = tl.sum(dy_scaled * x, axis=0)
            ds = dot_val * share * (1.0 - share)
            if NEED_LSE:
                tl.store(d_lse_ptr + (b * n_heads + h) * seq_len + q, ds)
            if NEED_SINKS:
                tl.store(
                    d_sinks_ptr + b * stride_dsb + h * stride_dsh + q * stride_dsq,
                    (-ds).to(d_sinks_ptr.dtype.element_ty),
                )


class _FusedSinkScaleTransposeGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, out_bhqd: torch.Tensor, lse: torch.Tensor, sinks_4d: torch.Tensor, gate_logits: torch.Tensor
    ) -> torch.Tensor:
        batch, n_heads, seq_len, head_dim = out_bhqd.shape
        out_c = out_bhqd if out_bhqd.stride(-1) == 1 else out_bhqd.contiguous()
        lse_f = lse.float().contiguous()
        sinks_3d = sinks_4d.squeeze(-1)
        gate_c = gate_logits.contiguous()
        ctx.save_for_backward(out_c, lse_f, sinks_3d, gate_c)
        ctx.gate_shape = gate_logits.shape
        dst = torch.empty((batch, seq_len, n_heads, head_dim), device=out_c.device, dtype=out_c.dtype)
        total = batch * seq_len * n_heads
        if total > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            num_warps = 1 if block_d <= 32 else 4
            _sink_scale_transpose_gate_fwd_kernel[(total,)](
                out_c,
                lse_f,
                sinks_3d,
                gate_c,
                dst,
                *out_c.stride()[:3],
                *lse_f.stride(),
                *sinks_3d.stride(),
                seq_len,
                n_heads,
                D=head_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return dst

    @staticmethod
    def backward(ctx, grad_dst: torch.Tensor):
        out_c, lse_f, sinks_3d, gate_c = ctx.saved_tensors
        need_out, need_lse, need_sinks, need_gate = ctx.needs_input_grad
        if not (need_out or need_lse or need_sinks or need_gate):
            return None, None, None, None
        batch, n_heads, seq_len, head_dim = out_c.shape
        if batch * seq_len * n_heads == 0:
            return (
                torch.empty_like(out_c) if need_out else None,
                torch.empty_like(lse_f) if need_lse else None,
                torch.empty(sinks_3d.shape + (1,), device=sinks_3d.device, dtype=sinks_3d.dtype) if need_sinks else None,
                torch.empty(ctx.gate_shape, device=gate_c.device, dtype=gate_c.dtype) if need_gate else None,
            )

        dout_c = grad_dst.contiguous()
        d_out = torch.empty_like(out_c) if need_out else out_c.new_empty((1,))
        d_lse = torch.empty_like(lse_f) if need_lse else lse_f.new_empty((1,))
        d_gate = torch.empty_like(gate_c) if need_gate else gate_c.new_empty((1,))
        if need_sinks:
            if sinks_3d.stride(1) < sinks_3d.stride(2):
                d_sinks_3d = torch.empty(
                    (batch, seq_len, n_heads), device=sinks_3d.device, dtype=sinks_3d.dtype
                ).transpose(1, 2)
            else:
                d_sinks_3d = torch.empty((batch, n_heads, seq_len), device=sinks_3d.device, dtype=sinks_3d.dtype)
        else:
            d_sinks_3d = sinks_3d.new_empty((1,))

        block_d = max(16, triton.next_power_of_2(head_dim))
        num_warps = 1 if block_d <= 32 else 4
        _sink_scale_transpose_gate_bwd_kernel[(batch * seq_len * n_heads,)](
            out_c,
            lse_f,
            sinks_3d,
            gate_c,
            dout_c,
            d_out,
            d_lse,
            d_sinks_3d,
            d_gate,
            *out_c.stride()[:3],
            *lse_f.stride(),
            *sinks_3d.stride(),
            *(d_out.stride()[:3] if need_out else (0, 0, 0)),
            *(d_sinks_3d.stride() if need_sinks else (0, 0, 0)),
            seq_len,
            n_heads,
            D=head_dim,
            BLOCK_D=block_d,
            NEED_OUT=need_out,
            NEED_LSE=need_lse,
            NEED_SINKS=need_sinks,
            NEED_GATE=need_gate,
            num_warps=num_warps,
        )
        return (
            (d_out if need_out else None),
            (d_lse if need_lse else None),
            (d_sinks_3d.unsqueeze(-1) if need_sinks else None),
            (d_gate.view(ctx.gate_shape) if need_gate else None),
        )


def fused_sink_scale_transpose_and_gate_mul(
    out_bhqd: torch.Tensor, lse: torch.Tensor, sinks_4d: torch.Tensor, gate_logits: torch.Tensor
) -> torch.Tensor:
    """Fuse sink normalization, [B,H,Q,D]->[B,Q,H,D] transpose, and output sigmoid gating in one kernel."""
    batch, n_heads, seq_len, head_dim = out_bhqd.shape
    sinks_3d = sinks_4d.squeeze(-1)
    if (
        out_bhqd.is_cuda
        and gate_logits.is_cuda
        and out_bhqd.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and fused_sink_scale_enabled()
        and fused_gate_proj_enabled()
        and sinks_3d.shape == (batch, n_heads, seq_len)
        and not any(st == 0 for st in sinks_3d.stride())
        and gate_logits.shape == (batch, seq_len, n_heads * head_dim)
    ):
        return _FusedSinkScaleTransposeGateFunction.apply(out_bhqd, lse, sinks_4d, gate_logits)
    scaled = fused_sink_scale_and_transpose(out_bhqd, lse, sinks_4d)
    return fused_sigmoid_gate_mul(scaled.reshape(batch, seq_len, n_heads * head_dim), gate_logits).view(
        batch, seq_len, n_heads, head_dim
    )


@triton.jit(do_not_specialize=["eps"])
def _unweighted_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x_f = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) / H + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * H + offs, (x_f * rstd).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unweighted_rms_norm_bwd_kernel(
    x_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x_f = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    dy_f = tl.load(dy_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dot = tl.sum(dy_f * x_f, axis=0)
    dx_f = rstd * (dy_f - (rstd * rstd / H) * dot * x_f)
    tl.store(dx_ptr + row * H + offs, dx_f.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedUnweightedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        x_2d = x.contiguous().view(-1, hidden_size)
        rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty((rows,), device=x_2d.device, dtype=torch.float32)
        if rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden_size))
            num_warps = 8 if block_h >= 2048 else (4 if block_h >= 256 else 1)
            _unweighted_rms_norm_fwd_kernel[(rows,)](
                x_2d, out, rstd, float(eps), H=hidden_size, BLOCK_H=block_h, num_warps=num_warps
            )
        ctx.save_for_backward(x_2d, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        x_2d, rstd = ctx.saved_tensors
        rows, hidden_size = x_2d.shape
        dy_2d = grad_out.contiguous().view(rows, hidden_size)
        dx = torch.empty_like(x_2d)
        if rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden_size))
            num_warps = 8 if block_h >= 2048 else (4 if block_h >= 256 else 1)
            _unweighted_rms_norm_bwd_kernel[(rows,)](
                x_2d, dy_2d, rstd, dx, H=hidden_size, BLOCK_H=block_h, num_warps=num_warps
            )
        return dx.view(ctx.orig_shape), None


def fused_unweighted_rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Triton UnweightedRMSNorm saving bf16 inputs instead of fp32 intermediates."""
    hidden_size = hidden_states.shape[-1]
    if (
        hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hidden_size <= 4096
        and fused_sink_scale_enabled()
    ):
        return _FusedUnweightedRMSNormFunction.apply(hidden_states, float(eps))
    return torch.nn.functional.rms_norm(hidden_states.float(), (hidden_size,), eps=eps).to(hidden_states.dtype)


@triton.jit(do_not_specialize=["eps"])
def _weighted_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x_f = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    w_f = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) / H + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * H + offs, (x_f * rstd * w_f).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _weighted_rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x_f = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    w_f = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy_f = tl.load(dy_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dy_w = dy_f * w_f
    dot = tl.sum(dy_w * x_f, axis=0)
    dx_f = rstd * (dy_w - (rstd * rstd / H) * dot * x_f)
    tl.store(dx_ptr + row * H + offs, dx_f.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedFrozenWeightedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        x_2d = x.contiguous().view(-1, hidden_size)
        w_1d = weight.contiguous()
        rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty((rows,), device=x_2d.device, dtype=torch.float32)
        if rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden_size))
            num_warps = 8 if block_h >= 2048 else (4 if block_h >= 256 else 1)
            _weighted_rms_norm_fwd_kernel[(rows,)](
                x_2d, w_1d, out, rstd, float(eps), H=hidden_size, BLOCK_H=block_h, num_warps=num_warps
            )
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        x_2d, w_1d, rstd = ctx.saved_tensors
        rows, hidden_size = x_2d.shape
        dy_2d = grad_out.contiguous().view(rows, hidden_size)
        dx = torch.empty_like(x_2d)
        if rows > 0:
            block_h = max(16, triton.next_power_of_2(hidden_size))
            num_warps = 8 if block_h >= 2048 else (4 if block_h >= 256 else 1)
            _weighted_rms_norm_bwd_kernel[(rows,)](
                x_2d, w_1d, dy_2d, rstd, dx, H=hidden_size, BLOCK_H=block_h, num_warps=num_warps
            )
        return dx.view(ctx.orig_shape), None, None


def fused_weighted_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Triton RMSNorm for frozen weights, matching fp32 variance & weight mul without fp32 temporaries."""
    hidden_size = hidden_states.shape[-1]
    if (
        hidden_states.is_cuda
        and not weight.requires_grad
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hidden_size <= 4096
        and fused_sink_scale_enabled()
    ):
        return _FusedFrozenWeightedRMSNormFunction.apply(hidden_states, weight, float(eps))
    return (
        torch.nn.functional.rms_norm(hidden_states.float(), (hidden_size,), eps=eps) * weight.float()
    ).to(hidden_states.dtype)


def warm_inkling2_attention_ops(device: torch.device, dtype: torch.dtype) -> None:
    """Precompile fused L2Clip, GatedOutputProjection, sink-scale, and RMSNorm kernels across Inkling shapes."""
    for n_heads, head_dim, has_log in ((24, 128, False), (24, 128, True), (24, 16, False), (24, 16, True)):
        x = torch.zeros((1, 4, n_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        sc = torch.ones((n_heads, head_dim), device=device, dtype=dtype)
        pos = torch.arange(4, device=device).unsqueeze(0) if has_log else None
        out = fused_l2_clip(x, sc, 8.0, position_ids=pos, log_alpha=0.1 if has_log else None, log_floor=8192.0 if has_log else None)
        out.sum().backward()
    kx = torch.zeros((1, 4, 8, 128), device=device, dtype=dtype, requires_grad=True)
    fused_l2_clip(kx, None, 22.6274).sum().backward()

    rn = torch.zeros((4, 2304), device=device, dtype=dtype, requires_grad=True)
    fused_unweighted_rms_norm(rn, 1e-6).sum().backward()
    rw = torch.ones((2304,), device=device, dtype=dtype, requires_grad=False)
    fused_weighted_rms_norm(rn, rw, 1e-6).sum().backward()

    a = torch.zeros((1, 4, 24 * 128), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((1, 4, 24 * 128), device=device, dtype=dtype, requires_grad=True)
    fused_sigmoid_gate_mul(a, g).sum().backward()

    ob = torch.zeros((1, 24, 4, 128), device=device, dtype=dtype, requires_grad=True)
    lse = torch.zeros((1, 24, 4), device=device, dtype=torch.float32, requires_grad=True)
    sinks_bqh = torch.zeros((1, 4, 24), device=device, dtype=dtype, requires_grad=True)
    sinks_4d = sinks_bqh.transpose(1, 2).unsqueeze(-1)
    fused_sink_scale_and_transpose(ob, lse, sinks_4d).sum().backward()
    fused_sink_scale_transpose_and_gate_mul(ob, lse, sinks_4d, g).sum().backward()
    _ = math.sqrt(1.0)
