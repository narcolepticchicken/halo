"""Fused fp32 Triton per-head QK-RMSNorm and split-half rotary position embedding for Qwen3: computes
``RMSNorm(q, q_w)`` and ``RMSNorm(k, k_w)`` followed by split-half RoPE in one CUDA kernel without materializing
intermediate normalized ``q``/``k`` tensors or ``_rotate_half`` allocations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import qwen3_fused_qk_rope_enabled

_TOKENS_PER_PROGRAM = 4
_BWD_TILE_ELEMENTS = 1024
_MAX_BWD_TOKENS_PER_TILE = 16


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rms_norm_llama_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(variance + eps)
    return weight * normed.to(input_dtype)


def qwen3_qk_norm_rope_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps_q: float = 1e-6,
    eps_k: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference ``[B, S, H, D]`` forward matching upstream Qwen3 ``q_norm``/``k_norm`` + split-half RoPE."""
    q_normed = _rms_norm_llama_eager(q, q_weight, eps_q)
    k_normed = _rms_norm_llama_eager(k, k_weight, eps_k)
    cos_u = cos.unsqueeze(2)
    sin_u = sin.unsqueeze(2)
    q_out = (q_normed * cos_u) + (_rotate_half_eager(q_normed) * sin_u)
    k_out = (k_normed * cos_u) + (_rotate_half_eager(k_normed) * sin_u)
    return q_out, k_out


@triton.jit
def _scaled_unit(x, rstd, weight, dtype: tl.constexpr):
    unit = (x * rstd).to(dtype).to(tl.float32)
    return (unit * weight).to(dtype).to(tl.float32)


@triton.jit
def _rotary_sum(a, cos, b, sin, dtype: tl.constexpr):
    left = (a * cos).to(dtype).to(tl.float32)
    right = (b * sin).to(dtype).to(tl.float32)
    return (left + right).to(dtype).to(tl.float32)


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "eps_q", "eps_k"])
def _qwen3_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_ptr,
    n_tokens,
    seq_len,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_qob,
    stride_qos,
    stride_qoh,
    stride_kob,
    stride_kos,
    stride_koh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    stride_rstd_t,
    eps_q,
    eps_k,
    N_Q_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    IS_BATCH_ONE: tl.constexpr,
    PRESERVE_ROUNDING: tl.constexpr,
):
    ROUND_DTYPE: tl.constexpr = tl.bfloat16 if PRESERVE_ROUNDING else tl.float32
    tok0 = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG
    head_id = tl.program_id(1).to(tl.int64)
    is_q = head_id < N_Q_HEADS
    k_head = head_id - N_Q_HEADS

    j = tl.arange(0, BLOCK_HALF)
    j_mask = j < HALF_DIM
    w_ptr = qw_ptr if is_q else kw_ptr
    w0 = tl.load(w_ptr + j, mask=j_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_DIM + j, mask=j_mask, other=0.0).to(tl.float32)
    eps = eps_q if is_q else eps_k
    inv_dim = 1.0 / (2.0 * HALF_DIM)

    for step in tl.static_range(TOKENS_PER_PROG):
        tok = tok0 + step
        valid_tok = tok < n_tokens
        if IS_BATCH_ONE:
            b = 0
            s = tok
        else:
            b = tok // seq_len
            s = tok % seq_len
        active = valid_tok & j_mask

        if is_q:
            in_base = b * stride_qb + s * stride_qs + head_id * stride_qh
            out_base = b * stride_qob + s * stride_qos + head_id * stride_qoh
            x0 = tl.load(q_ptr + in_base + j, mask=active, other=0.0).to(tl.float32)
            x1 = tl.load(q_ptr + in_base + HALF_DIM + j, mask=active, other=0.0).to(tl.float32)
        else:
            in_base = b * stride_kb + s * stride_ks + k_head * stride_kh
            out_base = b * stride_kob + s * stride_kos + k_head * stride_koh
            x0 = tl.load(k_ptr + in_base + j, mask=active, other=0.0).to(tl.float32)
            x1 = tl.load(k_ptr + in_base + HALF_DIM + j, mask=active, other=0.0).to(tl.float32)

        sum_sq = tl.sum(x0 * x0 + x1 * x1, axis=0)
        rstd = tl.rsqrt(sum_sq * inv_dim + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + tok * stride_rstd_t + head_id, rstd, mask=valid_tok)

        u0 = _scaled_unit(x0, rstd, w0, ROUND_DTYPE)
        u1 = _scaled_unit(x1, rstd, w1, ROUND_DTYPE)

        cos_base = b * stride_cos_b + s * stride_cos_s
        sin_base = b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_ptr + cos_base + j, mask=active, other=1.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_base + HALF_DIM + j, mask=active, other=1.0).to(tl.float32)
        s0 = tl.load(sin_ptr + sin_base + j, mask=active, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + sin_base + HALF_DIM + j, mask=active, other=0.0).to(tl.float32)

        y0 = _rotary_sum(u0, c0, -u1, s0, ROUND_DTYPE)
        y1 = _rotary_sum(u1, c1, u0, s1, ROUND_DTYPE)

        if is_q:
            tl.store(q_out_ptr + out_base + j, y0, mask=active)
            tl.store(q_out_ptr + out_base + HALF_DIM + j, y1, mask=active)
        else:
            tl.store(k_out_ptr + out_base + j, y0, mask=active)
            tl.store(k_out_ptr + out_base + HALF_DIM + j, y1, mask=active)


def qwen3_qk_backward_tiles(n_tokens: int, head_dim: int) -> tuple[int, int]:
    """Return the tile count per head and tokens per tile. Only the head width sets the register footprint."""
    block_half = triton.next_power_of_2(head_dim // 2)
    width = min(_MAX_BWD_TOKENS_PER_TILE, _BWD_TILE_ELEMENTS // block_half)
    return triton.cdiv(n_tokens, width), width


@triton.jit
def _rms_dx_pair(x0, x1, du0, du1, w0, w1, rstd, half_dim: tl.constexpr):
    # The scale's backward rounds before the fp32 RMS correction, which uses unrounded x.
    g0 = (du0 * w0[None, :]).to(tl.bfloat16).to(tl.float32)
    g1 = (du1 * w1[None, :]).to(tl.bfloat16).to(tl.float32)
    correction = tl.sum(g0 * x0 + g1 * x1, axis=1) * (rstd * rstd * rstd) / (2 * half_dim)
    return g0 * rstd[:, None] - correction[:, None] * x0, g1 * rstd[:, None] - correction[:, None] * x1


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "stride_pdw_h"])
def _qwen3_qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_ptr,
    dk_ptr,
    partial_dw_ptr,
    n_tokens,
    seq_len,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_dqob,
    stride_dqos,
    stride_dqoh,
    stride_dkob,
    stride_dkos,
    stride_dkoh,
    stride_dqb,
    stride_dqs,
    stride_dqh,
    stride_dkb,
    stride_dks,
    stride_dkh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    stride_rstd_t,
    stride_pdw_h,
    stride_pdw_c,
    N_Q_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
    WRITE_DQ: tl.constexpr,
    WRITE_DK: tl.constexpr,
    ACCUM_DQW: tl.constexpr,
    ACCUM_DKW: tl.constexpr,
    IS_BATCH_ONE: tl.constexpr,
    PRESERVE_ROUNDING: tl.constexpr,
):
    ROUND_DTYPE: tl.constexpr = tl.bfloat16 if PRESERVE_ROUNDING else tl.float32
    chunk_id = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1).to(tl.int64)
    is_q = head_id < N_Q_HEADS
    k_head = head_id - N_Q_HEADS

    if is_q:
        if not WRITE_DQ and not ACCUM_DQW:
            return
    else:
        if not WRITE_DK and not ACCUM_DKW:
            return

    tok = chunk_id * TILE_TOKENS + tl.arange(0, TILE_TOKENS)
    if IS_BATCH_ONE:
        b = 0
        s = tok
    else:
        b = tok // seq_len
        s = tok % seq_len

    j = tl.arange(0, BLOCK_HALF)
    active = (tok[:, None] < n_tokens) & (j[None, :] < HALF_DIM)
    cos_idx = (b * stride_cos_b + s * stride_cos_s)[:, None] + j[None, :]
    sin_idx = (b * stride_sin_b + s * stride_sin_s)[:, None] + j[None, :]
    c0 = tl.load(cos_ptr + cos_idx, mask=active, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + cos_idx + HALF_DIM, mask=active, other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + sin_idx, mask=active, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_idx + HALF_DIM, mask=active, other=0.0).to(tl.float32)

    if is_q:
        x_base = b * stride_qb + s * stride_qs + head_id * stride_qh
        dy_base = b * stride_dqob + s * stride_dqos + head_id * stride_dqoh
    else:
        x_base = b * stride_kb + s * stride_ks + k_head * stride_kh
        dy_base = b * stride_dkob + s * stride_dkos + k_head * stride_dkoh
    x_ptr = q_ptr if is_q else k_ptr
    dy_ptr = dq_out_ptr if is_q else dk_out_ptr
    x_idx = x_base[:, None] + j[None, :]
    dy_idx = dy_base[:, None] + j[None, :]
    x0 = tl.load(x_ptr + x_idx, mask=active, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + x_idx + HALF_DIM, mask=active, other=0.0).to(tl.float32)
    dy0 = tl.load(dy_ptr + dy_idx, mask=active, other=0.0).to(tl.float32)
    dy1 = tl.load(dy_ptr + dy_idx + HALF_DIM, mask=active, other=0.0).to(tl.float32)

    rstd = tl.load(rstd_ptr + tok * stride_rstd_t + head_id, mask=tok < n_tokens, other=0.0)
    du0 = _rotary_sum(dy0, c0, dy1, s1, ROUND_DTYPE)
    du1 = _rotary_sum(dy1, c1, -dy0, s0, ROUND_DTYPE)

    # Each head and tile owns one partial per feature. Masked rows contribute zero to both reductions.
    accum_dw = ACCUM_DQW if is_q else ACCUM_DKW
    if accum_dw:
        pdw_base = head_id * stride_pdw_h + chunk_id * stride_pdw_c
        dw0 = _scaled_unit(x0, rstd[:, None], du0, ROUND_DTYPE)
        dw1 = _scaled_unit(x1, rstd[:, None], du1, ROUND_DTYPE)
        tl.store(partial_dw_ptr + pdw_base + j, tl.sum(dw0, axis=0), mask=j < HALF_DIM)
        tl.store(partial_dw_ptr + pdw_base + HALF_DIM + j, tl.sum(dw1, axis=0), mask=j < HALF_DIM)

    write_dx = WRITE_DQ if is_q else WRITE_DK
    if write_dx:
        w_ptr = qw_ptr if is_q else kw_ptr
        w0 = tl.load(w_ptr + j, mask=j < HALF_DIM, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + HALF_DIM + j, mask=j < HALF_DIM, other=0.0).to(tl.float32)
        if PRESERVE_ROUNDING:
            dx0, dx1 = _rms_dx_pair(x0, x1, du0, du1, w0, w1, rstd, HALF_DIM)
        else:
            xhat0 = x0 * rstd[:, None]
            xhat1 = x1 * rstd[:, None]
            g0 = du0 * w0[None, :]
            g1 = du1 * w1[None, :]
            dot = tl.sum(g0 * xhat0 + g1 * xhat1, axis=1) * (1.0 / (2.0 * HALF_DIM))
            dx0 = rstd[:, None] * (g0 - xhat0 * dot[:, None])
            dx1 = rstd[:, None] * (g1 - xhat1 * dot[:, None])
        if is_q:
            dx_base = b * stride_dqb + s * stride_dqs + head_id * stride_dqh
        else:
            dx_base = b * stride_dkb + s * stride_dks + k_head * stride_dkh
        dx_ptr = dq_ptr if is_q else dk_ptr
        dx_idx = dx_base[:, None] + j[None, :]
        tl.store(dx_ptr + dx_idx, dx0, mask=active)
        tl.store(dx_ptr + dx_idx + HALF_DIM, dx1, mask=active)


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


class _Qwen3QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps_q: float,
        eps_k: float,
        preserve_rounding: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = _ensure_unit_last_stride(q)
        k = _ensure_unit_last_stride(k)
        q_weight = _ensure_unit_last_stride(q_weight)
        k_weight = _ensure_unit_last_stride(k_weight)
        cos = _ensure_unit_last_stride(cos)
        sin = _ensure_unit_last_stride(sin)

        batch, seq_len, n_q_heads, head_dim = q.shape
        n_k_heads = k.shape[2]
        n_tokens = batch * seq_len
        q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
        k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
        if n_tokens == 0:
            ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, q.new_empty((0, n_q_heads + n_k_heads)))
            return q_out, k_out

        needs_bwd = any(ctx.needs_input_grad[:4])
        ctx.preserve_rounding = preserve_rounding
        rstd = torch.empty((n_tokens, n_q_heads + n_k_heads), device=q.device, dtype=torch.float32)
        half_dim = head_dim // 2
        block_half = triton.next_power_of_2(half_dim)
        cos_stride_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        sin_stride_b = 0 if sin.shape[0] == 1 else sin.stride(0)

        grid = (triton.cdiv(n_tokens, _TOKENS_PER_PROGRAM), n_q_heads + n_k_heads)
        _qwen3_qk_norm_rope_fwd_kernel[grid](
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q_out,
            k_out,
            rstd,
            n_tokens,
            seq_len,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            cos_stride_b,
            cos.stride(1),
            sin_stride_b,
            sin.stride(1),
            rstd.stride(0),
            float(eps_q),
            float(eps_k),
            N_Q_HEADS=n_q_heads,
            HALF_DIM=half_dim,
            BLOCK_HALF=block_half,
            TOKENS_PER_PROG=_TOKENS_PER_PROGRAM,
            SAVE_RSTD=needs_bwd,
            IS_BATCH_ONE=batch == 1,
            PRESERVE_ROUNDING=ctx.preserve_rounding,
        )
        ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, rstd)
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q_out: torch.Tensor, grad_k_out: torch.Tensor):
        q, k, q_weight, k_weight, cos, sin, rstd = ctx.saved_tensors
        needs_q, needs_k, needs_qw, needs_kw = ctx.needs_input_grad[:4]
        batch, seq_len, n_q_heads, head_dim = q.shape
        n_k_heads = k.shape[2]
        n_tokens = batch * seq_len

        dq = torch.empty_like(q, memory_format=torch.contiguous_format) if needs_q else None
        dk = torch.empty_like(k, memory_format=torch.contiguous_format) if needs_k else None
        if n_tokens == 0:
            dq_w = torch.zeros_like(q_weight) if needs_qw else None
            dk_w = torch.zeros_like(k_weight) if needs_kw else None
            return dq, dk, dq_w, dk_w, None, None, None, None, None

        grad_q_out = _ensure_unit_last_stride(grad_q_out)
        grad_k_out = _ensure_unit_last_stride(grad_k_out)
        n_chunks, tile_tokens = qwen3_qk_backward_tiles(n_tokens, head_dim)
        need_partial_dw = needs_qw or needs_kw
        partial_dw = (
            torch.empty((n_q_heads + n_k_heads, n_chunks, head_dim), device=q.device, dtype=torch.float32)
            if need_partial_dw
            else q.new_empty((1, 1, 1), dtype=torch.float32)
        )
        half_dim = head_dim // 2
        block_half = triton.next_power_of_2(half_dim)
        cos_stride_b = 0 if cos.shape[0] == 1 else cos.stride(0)
        sin_stride_b = 0 if sin.shape[0] == 1 else sin.stride(0)

        dq_buf = dq if dq is not None else q
        dk_buf = dk if dk is not None else k
        grid = (n_chunks, n_q_heads + n_k_heads)
        _qwen3_qk_norm_rope_bwd_kernel[grid](
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            rstd,
            grad_q_out,
            grad_k_out,
            dq_buf,
            dk_buf,
            partial_dw,
            n_tokens,
            seq_len,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            grad_q_out.stride(0),
            grad_q_out.stride(1),
            grad_q_out.stride(2),
            grad_k_out.stride(0),
            grad_k_out.stride(1),
            grad_k_out.stride(2),
            dq_buf.stride(0),
            dq_buf.stride(1),
            dq_buf.stride(2),
            dk_buf.stride(0),
            dk_buf.stride(1),
            dk_buf.stride(2),
            cos_stride_b,
            cos.stride(1),
            sin_stride_b,
            sin.stride(1),
            rstd.stride(0),
            partial_dw.stride(0),
            partial_dw.stride(1),
            N_Q_HEADS=n_q_heads,
            HALF_DIM=half_dim,
            BLOCK_HALF=block_half,
            TILE_TOKENS=tile_tokens,
            WRITE_DQ=needs_q,
            WRITE_DK=needs_k,
            ACCUM_DQW=needs_qw,
            ACCUM_DKW=needs_kw,
            IS_BATCH_ONE=batch == 1,
            PRESERVE_ROUNDING=ctx.preserve_rounding,
        )
        dq_w = partial_dw[:n_q_heads].sum(dim=(0, 1)).to(q_weight.dtype) if needs_qw else None
        dk_w = partial_dw[n_q_heads:].sum(dim=(0, 1)).to(k_weight.dtype) if needs_kw else None
        return dq, dk, dq_w, dk_w, None, None, None, None, None


def qwen3_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps_q: float = 1e-6,
    eps_k: float = 1e-6,
    preserve_rounding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse QK-RMSNorm and split-half RoPE, optionally rounding each bf16 product as in eager Qwen3."""
    head_dim = q.shape[-1]
    if (
        q.is_cuda
        and qwen3_fused_qk_rope_enabled()
        and k.shape[-1] == head_dim
        and head_dim % 2 == 0
        and head_dim <= 512
        and q_weight.shape == (head_dim,)
        and k_weight.shape == (head_dim,)
        and (not preserve_rounding or all(t.dtype == torch.bfloat16 for t in (q, k, q_weight, k_weight, cos, sin)))
    ):
        return _Qwen3QKNormRope.apply(
            q, k, q_weight, k_weight, cos, sin, float(eps_q), float(eps_k), preserve_rounding
        )
    return qwen3_qk_norm_rope_eager(q, k, q_weight, k_weight, cos, sin, eps_q=eps_q, eps_k=eps_k)
