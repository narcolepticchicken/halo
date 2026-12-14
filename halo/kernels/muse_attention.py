"""Fused Muse Glimmer attention kernels: QK weightless RMSNorm + query scale + split-half RoPE, and sigmoid-gated output.

Preserves exact split-half RoPE and NoPE layer behavior across sliding-window and full-attention layers while cutting
kernel launches and intermediate activation storage.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.centered_rms_norm import (
    SCALE_FLOOR,
    magnitude,
    muse_gate_grads,
    muse_gate_product,
    round_row,
    row_scale,
)
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.muse_fp8 import quantize_muse_rows

_ELEMENTWISE_BLOCK = 1024


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _qk_launch(tokens: int, h_q: int, h_kv: int, half_d: int) -> tuple[tuple[int, int], int, int]:
    """Tile adjacent heads of a token together, keeping Q and K in separate blocks."""
    block_half = max(16, triton.next_power_of_2(half_d))
    block_heads = min(8, max(1, 512 // block_half))
    tiles = triton.cdiv(h_q, block_heads) + triton.cdiv(h_kv, block_heads)
    return (tokens, tiles), block_heads, block_half


@triton.jit
def _qk_tile(seq_len, h_q, h_kv, BLOCK_HEADS: tl.constexpr):
    # The token id fits grid.x. Widen before computing offsets into the packed projections.
    token = tl.program_id(0)
    b = (token // seq_len).to(tl.int64)
    s = (token % seq_len).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    q_tiles = tl.cdiv(h_q, BLOCK_HEADS)
    is_q = tile < q_tiles
    start = tl.where(is_q, tile, tile - q_tiles) * BLOCK_HEADS
    h = start + tl.arange(0, BLOCK_HEADS)[:, None]
    return token.to(tl.int64), b, s, is_q, h, h < tl.where(is_q, h_q, h_kv)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "h_q",
        "h_kv",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_qob",
        "stride_qoh",
        "stride_qos",
        "stride_kob",
        "stride_koh",
        "stride_kos",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
    ]
)
def _muse_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    saved_q_ptr,
    saved_k_ptr,
    scale_q_ptr,
    scale_k_ptr,
    seq_len,
    h_q,
    h_kv,
    head_dim,
    half_d,
    eps,
    q_scale,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_qob,
    stride_qoh,
    stride_qos,
    stride_kob,
    stride_koh,
    stride_kos,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    HAS_ROPE: tl.constexpr,
    ROUND_LOWP: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
):
    tok, b, s, is_q, h, valid = _qk_tile(seq_len, h_q, h_kv, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_HALF)
    in_half = cols < half_d
    mask = valid & in_half
    dtype = q_out_ptr.dtype.element_ty

    if is_q:
        src_off = b * stride_qb + s * stride_qs + h * stride_qh
        dst_off = b * stride_qob + h * stride_qoh + s * stride_qos
        x1 = tl.load(q_ptr + src_off + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + src_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        src_off = b * stride_kb + s * stride_ks + h * stride_kh
        dst_off = b * stride_kob + h * stride_koh + s * stride_kos
        x1 = tl.load(k_ptr + src_off + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + src_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)

    sq = tl.sum(x1 * x1 + x2 * x2, axis=1, keep_dims=True)
    rstd = tl.rsqrt(sq / head_dim + eps)
    if is_q:
        tl.store(rstd_q_ptr + tok * h_q + h, rstd, mask=valid)
    else:
        tl.store(rstd_k_ptr + tok * h_kv + h, rstd, mask=valid)

    if saved_q_ptr is not None:
        # Only the backward copy is rounded. The inverse RMS and both outputs use the original inputs.
        amax = tl.max(tl.maximum(magnitude(x1), magnitude(x2)), axis=1)[:, None]
        scale = row_scale(amax, LIMIT, FLOOR)
        saved1 = round_row(x1, scale, LIMIT)
        saved2 = round_row(x2, scale, LIMIT)
        if is_q:
            row = tok * h_q + h
            tl.store(scale_q_ptr + row, scale, mask=valid)
            tl.store(saved_q_ptr + row * head_dim + cols, saved1, mask=mask)
            tl.store(saved_q_ptr + row * head_dim + half_d + cols, saved2, mask=mask)
        else:
            row = tok * h_kv + h
            tl.store(scale_k_ptr + row, scale, mask=valid)
            tl.store(saved_k_ptr + row * head_dim + cols, saved1, mask=mask)
            tl.store(saved_k_ptr + row * head_dim + half_d + cols, saved2, mask=mask)

    if ROUND_LOWP:
        n1 = (x1 * rstd).to(dtype).to(tl.float32)
        n2 = (x2 * rstd).to(dtype).to(tl.float32)
        if is_q:
            y1 = (n1 * q_scale).to(dtype).to(tl.float32)
            y2 = (n2 * q_scale).to(dtype).to(tl.float32)
        else:
            y1 = n1
            y2 = n2
    else:
        n1 = x1 * rstd
        n2 = x2 * rstd
        if is_q:
            y1 = n1 * q_scale
            y2 = n2 * q_scale
        else:
            y1 = n1
            y2 = n2

    if HAS_ROPE:
        c_off = b * stride_cb + s * stride_cs
        s_off = b * stride_sb + s * stride_ss
        c1 = tl.load(cos_ptr + c_off + cols, mask=in_half, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + c_off + half_d + cols, mask=in_half, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + s_off + cols, mask=in_half, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + s_off + half_d + cols, mask=in_half, other=0.0).to(tl.float32)
        if ROUND_LOWP:
            out1 = ((y1 * c1).to(dtype).to(tl.float32) + (-y2 * s1).to(dtype).to(tl.float32)).to(dtype)
            out2 = ((y2 * c2).to(dtype).to(tl.float32) + (y1 * s2).to(dtype).to(tl.float32)).to(dtype)
        else:
            out1 = (y1 * c1 - y2 * s1).to(dtype)
            out2 = (y2 * c2 + y1 * s2).to(dtype)
    else:
        out1 = y1.to(dtype)
        out2 = y2.to(dtype)

    if is_q:
        tl.store(q_out_ptr + dst_off + cols, out1, mask=mask)
        tl.store(q_out_ptr + dst_off + half_d + cols, out2, mask=mask)
    else:
        tl.store(k_out_ptr + dst_off + cols, out1, mask=mask)
        tl.store(k_out_ptr + dst_off + half_d + cols, out2, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "h_q",
        "h_kv",
        "stride_qb",
        "stride_qs",
        "stride_qh",
        "stride_kb",
        "stride_ks",
        "stride_kh",
        "stride_dqob",
        "stride_dqoh",
        "stride_dqos",
        "stride_dkob",
        "stride_dkoh",
        "stride_dkos",
        "stride_dqb",
        "stride_dqs",
        "stride_dqh",
        "stride_dkb",
        "stride_dks",
        "stride_dkh",
        "stride_cb",
        "stride_cs",
        "stride_sb",
        "stride_ss",
    ]
)
def _muse_qk_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_ptr,
    dk_ptr,
    scale_q_ptr,
    scale_k_ptr,
    seq_len,
    h_q,
    h_kv,
    head_dim,
    half_d,
    q_scale,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_dqob,
    stride_dqoh,
    stride_dqos,
    stride_dkob,
    stride_dkoh,
    stride_dkos,
    stride_dqb,
    stride_dqs,
    stride_dqh,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    HAS_ROPE: tl.constexpr,
    NEEDS_Q: tl.constexpr,
    NEEDS_K: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    tok, b, s, is_q, h, valid = _qk_tile(seq_len, h_q, h_kv, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_HALF)
    in_half = cols < half_d
    mask = valid & in_half
    dtype = tl.bfloat16 if scale_q_ptr is not None else q_ptr.dtype.element_ty

    if is_q and not NEEDS_Q:
        return
    if (not is_q) and not NEEDS_K:
        return

    if is_q:
        dy_off = b * stride_dqob + h * stride_dqoh + s * stride_dqos
        src_off = b * stride_qb + s * stride_qs + h * stride_qh
        dx_off = b * stride_dqb + s * stride_dqs + h * stride_dqh
        dy1 = tl.load(dq_out_ptr + dy_off + cols, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dq_out_ptr + dy_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(q_ptr + src_off + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + src_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_q_ptr + tok * h_q + h, mask=valid, other=0.0)
    else:
        dy_off = b * stride_dkob + h * stride_dkoh + s * stride_dkos
        src_off = b * stride_kb + s * stride_ks + h * stride_kh
        dx_off = b * stride_dkb + s * stride_dks + h * stride_dkh
        dy1 = tl.load(dk_out_ptr + dy_off + cols, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dk_out_ptr + dy_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(k_ptr + src_off + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + src_off + half_d + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_k_ptr + tok * h_kv + h, mask=valid, other=0.0)

    if scale_q_ptr is not None:
        if is_q:
            scale = tl.load(scale_q_ptr + tok * h_q + h, mask=valid, other=0.0)
        else:
            scale = tl.load(scale_k_ptr + tok * h_kv + h, mask=valid, other=0.0)
        x1 = (x1 * scale).to(dtype).to(tl.float32)
        x2 = (x2 * scale).to(dtype).to(tl.float32)

    if HAS_ROPE:
        c_off = b * stride_cb + s * stride_cs
        s_off = b * stride_sb + s * stride_ss
        c1 = tl.load(cos_ptr + c_off + cols, mask=in_half, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + c_off + half_d + cols, mask=in_half, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + s_off + cols, mask=in_half, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + s_off + half_d + cols, mask=in_half, other=0.0).to(tl.float32)
        du1 = dy1 * c1 + dy2 * s2
        du2 = dy2 * c2 - dy1 * s1
    else:
        du1 = dy1
        du2 = dy2

    if is_q:
        du1 = du1 * q_scale
        du2 = du2 * q_scale

    dot = tl.sum(du1 * x1 + du2 * x2, axis=1, keep_dims=True)
    coeff = rstd * rstd * rstd * dot / head_dim
    dx1 = (du1 * rstd - x1 * coeff).to(dtype)
    dx2 = (du2 * rstd - x2 * coeff).to(dtype)

    if is_q:
        tl.store(dq_ptr + dx_off + cols, dx1, mask=mask)
        tl.store(dq_ptr + dx_off + half_d + cols, dx2, mask=mask)
    else:
        tl.store(dk_ptr + dx_off + cols, dx1, mask=mask)
        tl.store(dk_ptr + dx_off + half_d + cols, dx2, mask=mask)


def _pack_heads_cpu(x, eps):
    rows = x.reshape(-1, x.size(-1))
    packed, scales = quantize_muse_rows((rows,))
    rstd = (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
    return packed.view_as(x), scales.view_as(rstd), rstd


def _packed_heads_grad_cpu(grad, packed, scales, rstd, cos, sin, multiplier):
    x = (packed.float() * scales).bfloat16().float()
    dy = grad.transpose(1, 2).float()
    if cos is not None and sin is not None:
        dy = dy * cos.float().unsqueeze(2) - _rotate_half(dy * sin.float().unsqueeze(2))
    dy = dy * multiplier
    coeff = rstd * rstd * rstd * (dy * x).sum(-1, keepdim=True) / x.size(-1)
    return (dy * rstd - x * coeff).bfloat16()


class MuseQKNormRopeFunction(torch.autograd.Function):
    """Fused QK weightless RMSNorm, query-only scaling, optional split-half RoPE, and ``[B, H, S, D]`` layout."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        q_scale: float,
        retain_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.dim() != 4 or k.dim() != 4:
            raise ValueError(f"Expected 4D [B, S, H, D] q and k, got {tuple(q.shape)} and {tuple(k.shape)}.")
        bsz, seq_len, h_q, head_dim = q.shape
        if k.shape[:2] != (bsz, seq_len) or k.shape[3] != head_dim:
            raise ValueError(f"Mismatched q {tuple(q.shape)} and k {tuple(k.shape)}.")
        if head_dim % 2 != 0:
            raise ValueError(f"Expected even head_dim for split-half RoPE, got {head_dim}.")

        has_rope = cos is not None and sin is not None
        h_kv = k.shape[2]
        ctx.eps = float(eps)
        ctx.q_scale = float(q_scale)
        ctx.has_rope = has_rope
        retain_fp8 = retain_fp8 and any(ctx.needs_input_grad[:2])
        if retain_fp8 and (q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16):
            raise ValueError("Muse FP8 retention requires BF16 query and key inputs.")

        ctx.eager = not q.is_cuda or bsz * seq_len == 0
        if ctx.eager:
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            q_n = (
                F.rms_norm(q_t.float(), (head_dim,), weight=None, eps=ctx.eps).type_as(q_t) * ctx.q_scale
            ).type_as(q_t)
            k_n = F.rms_norm(k_t.float(), (head_dim,), weight=None, eps=ctx.eps).type_as(k_t)
            if has_rope:
                c = cos.unsqueeze(1)
                s = sin.unsqueeze(1)
                q_out = (q_n * c) + (_rotate_half(q_n) * s)
                k_out = (k_n * c) + (_rotate_half(k_n) * s)
            else:
                q_out, k_out = q_n, k_n
            if retain_fp8:
                q, sq, rq = _pack_heads_cpu(q, ctx.eps)
                k, sk, rk = _pack_heads_cpu(k, ctx.eps)
                ctx.save_for_backward(q, k, cos, sin, rq, rk, sq, sk)
            else:
                ctx.save_for_backward(q, k, cos, sin)
            return q_out, k_out

        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        q_out = torch.empty((bsz, seq_len, h_q, head_dim), device=q.device, dtype=q.dtype).transpose(1, 2)
        k_out = torch.empty((bsz, seq_len, h_kv, head_dim), device=k.device, dtype=k.dtype).transpose(1, 2)
        rstd_q = torch.empty((bsz * seq_len * h_q,), device=q.device, dtype=torch.float32)
        rstd_k = torch.empty((bsz * seq_len * h_kv,), device=k.device, dtype=torch.float32)
        saved_q = saved_k = sq = sk = None
        if retain_fp8:
            saved_q = q.new_empty(q.shape, dtype=torch.float8_e4m3fn)
            saved_k = k.new_empty(k.shape, dtype=torch.float8_e4m3fn)
            sq, sk = torch.empty_like(rstd_q), torch.empty_like(rstd_k)

        if has_rope:
            cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
            sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
            stride_cb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            stride_cs = cos_c.stride(1)
            stride_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            stride_ss = sin_c.stride(1)
        else:
            cos_c = q_c
            sin_c = q_c
            stride_cb = stride_cs = stride_sb = stride_ss = 0

        half_d = head_dim // 2
        ctx.grid, ctx.block_heads, ctx.block_half = _qk_launch(bsz * seq_len, h_q, h_kv, half_d)
        round_lowp = q.dtype in (torch.bfloat16, torch.float16)

        _muse_qk_norm_rope_fwd_kernel[ctx.grid](
            q_c,
            k_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            rstd_q,
            rstd_k,
            saved_q,
            saved_k,
            sq,
            sk,
            seq_len,
            h_q,
            h_kv,
            head_dim,
            half_d,
            ctx.eps,
            ctx.q_scale,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            HAS_ROPE=has_rope,
            ROUND_LOWP=round_lowp,
            BLOCK_HEADS=ctx.block_heads,
            BLOCK_HALF=ctx.block_half,
            LIMIT=E4M3_MAX,
            FLOOR=SCALE_FLOOR,
        )
        ctx.save_for_backward(
            saved_q if retain_fp8 else q_c,
            saved_k if retain_fp8 else k_c,
            cos_c if has_rope else None,
            sin_c if has_rope else None,
            rstd_q,
            rstd_k,
            sq,
            sk,
        )
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q_out: torch.Tensor, grad_k_out: torch.Tensor):
        needs_q, needs_k = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        tail = (None,) * (len(ctx.needs_input_grad) - 2)
        if not (needs_q or needs_k):
            return None, None, *tail

        saved = ctx.saved_tensors
        if len(saved) == 4:
            q, k, cos, sin = saved
            with torch.enable_grad():
                q_v = q.detach().requires_grad_(needs_q)
                k_v = k.detach().requires_grad_(needs_k)
                q_t = q_v.transpose(1, 2)
                k_t = k_v.transpose(1, 2)
                head_dim = q.shape[-1]
                q_n = (
                    F.rms_norm(q_t.float(), (head_dim,), weight=None, eps=ctx.eps).type_as(q_t) * ctx.q_scale
                ).type_as(q_t)
                k_n = F.rms_norm(k_t.float(), (head_dim,), weight=None, eps=ctx.eps).type_as(k_t)
                if ctx.has_rope:
                    c = cos.unsqueeze(1)
                    s = sin.unsqueeze(1)
                    q_o = (q_n * c) + (_rotate_half(q_n) * s)
                    k_o = (k_n * c) + (_rotate_half(k_n) * s)
                else:
                    q_o, k_o = q_n, k_n
            targets = [t for t, need in ((q_v, needs_q), (k_v, needs_k)) if need]
            outputs = [o for o, need in ((q_o, needs_q), (k_o, needs_k)) if need]
            grads_out = [g for g, need in ((grad_q_out, needs_q), (grad_k_out, needs_k)) if need]
            grads = torch.autograd.grad(outputs, targets, grads_out)
            it = iter(grads)
            return (next(it) if needs_q else None), (next(it) if needs_k else None), *tail

        q_c, k_c, cos_c, sin_c, rstd_q, rstd_k, sq, sk = saved
        if ctx.eager:
            dq = _packed_heads_grad_cpu(grad_q_out, q_c, sq, rstd_q, cos_c, sin_c, ctx.q_scale) if needs_q else None
            dk = _packed_heads_grad_cpu(grad_k_out, k_c, sk, rstd_k, cos_c, sin_c, 1.0) if needs_k else None
            return dq, dk, *tail
        _, seq_len, h_q, head_dim = q_c.shape
        h_kv = k_c.shape[2]
        dq_out = (
            (grad_q_out if grad_q_out.stride(-1) == 1 else grad_q_out.contiguous())
            if needs_q
            else q_c
        )
        dk_out = (
            (grad_k_out if grad_k_out.stride(-1) == 1 else grad_k_out.contiguous())
            if needs_k
            else k_c
        )
        dq = torch.empty_like(q_c, dtype=torch.bfloat16 if sq is not None else q_c.dtype) if needs_q else q_c
        dk = torch.empty_like(k_c, dtype=torch.bfloat16 if sk is not None else k_c.dtype) if needs_k else k_c

        if ctx.has_rope:
            stride_cb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            stride_cs = cos_c.stride(1)
            stride_sb = 0 if sin_c.shape[0] == 1 else sin_c.stride(0)
            stride_ss = sin_c.stride(1)
        else:
            cos_c = q_c
            sin_c = q_c
            stride_cb = stride_cs = stride_sb = stride_ss = 0

        half_d = head_dim // 2
        _muse_qk_norm_rope_bwd_kernel[ctx.grid](
            dq_out,
            dk_out,
            q_c,
            k_c,
            cos_c,
            sin_c,
            rstd_q,
            rstd_k,
            dq,
            dk,
            sq,
            sk,
            seq_len,
            h_q,
            h_kv,
            head_dim,
            half_d,
            ctx.q_scale,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            dq_out.stride(0) if needs_q else 0,
            dq_out.stride(1) if needs_q else 0,
            dq_out.stride(2) if needs_q else 0,
            dk_out.stride(0) if needs_k else 0,
            dk_out.stride(1) if needs_k else 0,
            dk_out.stride(2) if needs_k else 0,
            dq.stride(0) if needs_q else 0,
            dq.stride(1) if needs_q else 0,
            dq.stride(2) if needs_q else 0,
            dk.stride(0) if needs_k else 0,
            dk.stride(1) if needs_k else 0,
            dk.stride(2) if needs_k else 0,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            HAS_ROPE=ctx.has_rope,
            NEEDS_Q=needs_q,
            NEEDS_K=needs_k,
            BLOCK_HEADS=ctx.block_heads,
            BLOCK_HALF=ctx.block_half,
        )
        return (dq if needs_q else None), (dk if needs_k else None), *tail


def muse_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    eps: float,
    q_scale: float,
    retain_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QK weightless RMSNorm + query scale + optional split-half RoPE returning ``[B, H, S, D]``."""
    return MuseQKNormRopeFunction.apply(
        q, k, cos, sin, float(eps), float(q_scale), retain_fp8 and torch.is_grad_enabled()
    )


@triton.jit(do_not_specialize=["n_elements"])
def _muse_sigmoid_mul_fwd_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g_dtype = g_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = muse_gate_product(g, a, False, ROUND_LOWP, g_dtype).to(out_dtype)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _muse_sigmoid_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n_elements,
    ROUND_LOWP: tl.constexpr,
    NEEDS_A: tl.constexpr,
    NEEDS_G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a_dtype = a_ptr.dtype.element_ty
    g_dtype = g_ptr.dtype.element_ty
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dg, da = muse_gate_grads(g, a, dout, False, ROUND_LOWP, g_dtype)
    if NEEDS_A:
        tl.store(da_ptr + offs, da.to(a_dtype), mask=mask)
    if NEEDS_G:
        tl.store(dg_ptr + offs, dg, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "a_stride", "g_stride", "out_stride"])
def _muse_sigmoid_mul_fwd_strided_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_rows,
    width,
    a_stride,
    g_stride,
    out_stride,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1).to(tl.int64) * BLOCK_SIZE
    if row >= n_rows:
        return
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    g_dtype = g_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    a = tl.load(a_ptr + row * a_stride + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * g_stride + cols, mask=mask, other=0.0).to(tl.float32)
    out = muse_gate_product(g, a, False, ROUND_LOWP, g_dtype).to(out_dtype)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "a_stride", "g_stride", "dout_stride", "da_stride", "dg_stride"])
def _muse_sigmoid_mul_bwd_strided_kernel(
    a_ptr,
    g_ptr,
    dout_ptr,
    da_ptr,
    dg_ptr,
    n_rows,
    width,
    a_stride,
    g_stride,
    dout_stride,
    da_stride,
    dg_stride,
    ROUND_LOWP: tl.constexpr,
    NEEDS_A: tl.constexpr,
    NEEDS_G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1).to(tl.int64) * BLOCK_SIZE
    if row >= n_rows:
        return
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    a_dtype = a_ptr.dtype.element_ty
    g_dtype = g_ptr.dtype.element_ty
    a = tl.load(a_ptr + row * a_stride + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * g_stride + cols, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * dout_stride + cols, mask=mask, other=0.0).to(tl.float32)
    dg, da = muse_gate_grads(g, a, dout, False, ROUND_LOWP, g_dtype)
    if NEEDS_A:
        tl.store(da_ptr + row * da_stride + cols, da.to(a_dtype), mask=mask)
    if NEEDS_G:
        tl.store(dg_ptr + row * dg_stride + cols, dg, mask=mask)


def _view_row_strided_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``tensor`` as 2D ``[-1, width]`` without copying whenever rows are unit-strided along the last dim."""
    if tensor.ndim == 0:
        return tensor.reshape(1, 1)
    width = tensor.shape[-1]
    if tensor.stride(-1) == 1:
        try:
            flat = tensor.view(-1, width)
            if flat.stride(1) == 1:
                return flat
        except RuntimeError:
            pass
    return tensor.contiguous().view(-1, width)


class MuseSigmoidMulFunction(torch.autograd.Function):
    """Fused ``a * torch.sigmoid(g)`` preserving low-precision intermediate rounding and strided row views."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if a.shape != g.shape:
            raise ValueError(f"Expected matching a and g shapes, got {tuple(a.shape)} and {tuple(g.shape)}.")
        a_2d = _view_row_strided_2d(a)
        g_2d = _view_row_strided_2d(g)
        ctx.save_for_backward(a_2d, g_2d)
        ctx.orig_shape = a.shape
        round_lowp = g_2d.dtype in (torch.bfloat16, torch.float16)
        ctx.round_lowp = round_lowp
        n_elements = a_2d.numel()
        if not a_2d.is_cuda or n_elements == 0:
            return (a_2d * torch.sigmoid(g_2d)).view(a.shape)
        out_dtype = torch.promote_types(a_2d.dtype, g_2d.dtype)
        out = torch.empty(a.shape, device=a_2d.device, dtype=out_dtype)
        n_rows, width = a_2d.shape
        if a_2d.stride(0) == width and g_2d.stride(0) == width:
            grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
            _muse_sigmoid_mul_fwd_kernel[grid](
                a_2d,
                g_2d,
                out,
                n_elements,
                ROUND_LOWP=round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        else:
            grid = (n_rows, triton.cdiv(width, _ELEMENTWISE_BLOCK))
            _muse_sigmoid_mul_fwd_strided_kernel[grid](
                a_2d,
                g_2d,
                out,
                n_rows,
                width,
                a_2d.stride(0),
                g_2d.stride(0),
                width,
                ROUND_LOWP=round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, g_2d = ctx.saved_tensors
        needs_a, needs_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_a or needs_g):
            return None, None
        n_elements = a_2d.numel()
        if n_elements == 0:
            return (
                (torch.empty(ctx.orig_shape, device=a_2d.device, dtype=a_2d.dtype) if needs_a else None),
                (torch.empty(ctx.orig_shape, device=g_2d.device, dtype=g_2d.dtype) if needs_g else None),
            )
        if not a_2d.is_cuda:
            grad_2d = grad_out.reshape_as(a_2d)
            with torch.enable_grad():
                a_v = a_2d.detach().requires_grad_(needs_a)
                g_v = g_2d.detach().requires_grad_(needs_g)
                out = a_v * torch.sigmoid(g_v)
            grads = torch.autograd.grad(out, [t for t, need in ((a_v, needs_a), (g_v, needs_g)) if need], grad_2d)
            it = iter(grads)
            return (
                (next(it).view(ctx.orig_shape) if needs_a else None),
                (next(it).view(ctx.orig_shape) if needs_g else None),
            )
        grad_2d = _view_row_strided_2d(grad_out)
        n_rows, width = a_2d.shape
        da = torch.empty(ctx.orig_shape, device=a_2d.device, dtype=a_2d.dtype) if needs_a else a_2d
        dg = torch.empty(ctx.orig_shape, device=g_2d.device, dtype=g_2d.dtype) if needs_g else g_2d
        if a_2d.stride(0) == width and g_2d.stride(0) == width and grad_2d.stride(0) == width:
            grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
            _muse_sigmoid_mul_bwd_kernel[grid](
                a_2d,
                g_2d,
                grad_2d,
                da,
                dg,
                n_elements,
                ROUND_LOWP=ctx.round_lowp,
                NEEDS_A=needs_a,
                NEEDS_G=needs_g,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        else:
            grid = (n_rows, triton.cdiv(width, _ELEMENTWISE_BLOCK))
            _muse_sigmoid_mul_bwd_strided_kernel[grid](
                a_2d,
                g_2d,
                grad_2d,
                da,
                dg,
                n_rows,
                width,
                a_2d.stride(0),
                g_2d.stride(0),
                grad_2d.stride(0),
                width if needs_a else 0,
                width if needs_g else 0,
                ROUND_LOWP=ctx.round_lowp,
                NEEDS_A=needs_a,
                NEEDS_G=needs_g,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        return (da if needs_a else None), (dg if needs_g else None)


def muse_sigmoid_mul(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused ``a * torch.sigmoid(g)`` in a single kernel on CUDA."""
    return MuseSigmoidMulFunction.apply(a, g)


def warm_muse_attention_kernels(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    hidden_dim: int,
    eps: float,
    q_scale: float,
    *,
    retain_fp8: bool = False,
) -> None:
    """Precompile forward and backward Triton kernels for QK-norm+RoPE (both RoPE & NoPE) and sigmoid gate."""
    q = torch.zeros((1, 2, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, 2, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)

    for pair in ((cos, sin), (None, None)):
        for retain in (False, True) if retain_fp8 else (False,):
            qo, ko = muse_qk_norm_rope(q, k, *pair, eps=eps, q_scale=q_scale, retain_fp8=retain)
            torch.autograd.grad((qo.sum() + ko.sum()), [q, k])

    a = torch.zeros((2, hidden_dim), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((2, hidden_dim), device=device, dtype=dtype, requires_grad=True)
    muse_sigmoid_mul(a, g).sum().backward()
    g_wide = torch.zeros((2, hidden_dim + 64), device=device, dtype=dtype, requires_grad=True)
    muse_sigmoid_mul(a, g_wide[:, :hidden_dim]).sum().backward()
