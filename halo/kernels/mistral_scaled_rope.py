"""Fused fp32 Triton rotary position embedding and llama-4 logarithmic query scaling for Ministral 3 and Mistral 4,
supporting split-half and interleaved rotary layouts and MLA nope/rope query splits without saving ``q`` or ``k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import log

from halo.env import mistral_scaled_rope_enabled

_TOKENS_PER_PROGRAM = 4


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def mistral_scaled_rope_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    beta: float,
    max_position_embeddings: int,
    nope_dim: int = 0,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference ``[B, S, H, D]`` forward matching upstream Ministral 3 and Mistral 4 rotary + query scaling."""
    cos_u = cos.unsqueeze(2)
    sin_u = sin.unsqueeze(2)
    q_rot = q[..., nope_dim:]
    if interleaved:
        half = cos_u.shape[-1] // 2
        c, s = cos_u[..., :half], sin_u[..., :half]
        q1, q2 = q_rot[..., 0::2], q_rot[..., 1::2]
        k1, k2 = k[..., 0::2], k[..., 1::2]
        q_rot_out = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
        k_out = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    else:
        q_rot_out = (q_rot * cos_u) + (_rotate_half_eager(q_rot) * sin_u)
        k_out = (k * cos_u) + (_rotate_half_eager(k) * sin_u)

    q_out = torch.cat((q[..., :nope_dim], q_rot_out), dim=-1) if nope_dim > 0 else q_rot_out
    if beta > 0.0:
        scale = 1.0 + beta * torch.log(1.0 + torch.floor(position_ids / max_position_embeddings))
        q_out = q_out * scale[:, :, None, None].to(q_out.dtype)
    return q_out, k_out


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _mistral_scaled_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    seq_len,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_cos_b,
    stride_cos_s,
    stride_sin_b,
    stride_sin_s,
    stride_pos_b,
    stride_pos_s,
    beta,
    max_pos,
    N_Q_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    tok0 = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG
    head_id = tl.program_id(1).to(tl.int64)
    is_q = head_id < N_Q_HEADS
    k_head = head_id - N_Q_HEADS
    q_dim = NOPE_DIM + 2 * HALF_ROPE
    rope_dim = 2 * HALF_ROPE

    j = tl.arange(0, BLOCK_HALF)
    j_mask = j < HALF_ROPE

    for step in tl.static_range(TOKENS_PER_PROG):
        tok = tok0 + step
        valid_tok = tok < n_tokens
        b = tok // seq_len
        s = tok % seq_len
        active = valid_tok & j_mask

        cos_base = b * stride_cos_b + s * stride_cos_s
        sin_base = b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_ptr + cos_base + j, mask=active, other=1.0).to(tl.float32)
        s0 = tl.load(sin_ptr + sin_base + j, mask=active, other=0.0).to(tl.float32)
        if not INTERLEAVED:
            c1 = tl.load(cos_ptr + cos_base + HALF_ROPE + j, mask=active, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)

        if is_q:
            scale = 1.0
            if HAS_SCALE:
                pos = tl.load(pos_ptr + b * stride_pos_b + s * stride_pos_s, mask=valid_tok, other=0).to(tl.float32)
                scale = 1.0 + beta * log(1.0 + tl.floor(pos / max_pos))

            q_in_base = b * stride_qb + s * stride_qs + head_id * stride_qh
            q_out_base = (tok * N_Q_HEADS + head_id) * q_dim

            if NOPE_DIM > 0:
                nope_cols = tl.arange(0, BLOCK_NOPE)
                nope_mask = valid_tok & (nope_cols < NOPE_DIM)
                q_nope = tl.load(q_ptr + q_in_base + nope_cols, mask=nope_mask, other=0.0).to(tl.float32)
                tl.store(q_out_ptr + q_out_base + nope_cols, q_nope * scale, mask=nope_mask)

            if INTERLEAVED:
                q_even = tl.load(q_ptr + q_in_base + NOPE_DIM + 2 * j, mask=active, other=0.0).to(tl.float32)
                q_odd = tl.load(q_ptr + q_in_base + NOPE_DIM + 2 * j + 1, mask=active, other=0.0).to(tl.float32)
                out0 = (q_even * c0 - q_odd * s0) * scale
                out1 = (q_odd * c0 + q_even * s0) * scale
            else:
                q0 = tl.load(q_ptr + q_in_base + NOPE_DIM + j, mask=active, other=0.0).to(tl.float32)
                q1 = tl.load(q_ptr + q_in_base + NOPE_DIM + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)
                out0 = (q0 * c0 - q1 * s0) * scale
                out1 = (q1 * c1 + q0 * s1) * scale

            tl.store(q_out_ptr + q_out_base + NOPE_DIM + j, out0, mask=active)
            tl.store(q_out_ptr + q_out_base + NOPE_DIM + HALF_ROPE + j, out1, mask=active)
        else:
            n_k_heads = tl.num_programs(1).to(tl.int64) - N_Q_HEADS
            k_in_base = b * stride_kb + s * stride_ks + k_head * stride_kh
            k_out_base = (tok * n_k_heads + k_head) * rope_dim

            if INTERLEAVED:
                k_even = tl.load(k_ptr + k_in_base + 2 * j, mask=active, other=0.0).to(tl.float32)
                k_odd = tl.load(k_ptr + k_in_base + 2 * j + 1, mask=active, other=0.0).to(tl.float32)
                k_out0 = k_even * c0 - k_odd * s0
                k_out1 = k_odd * c0 + k_even * s0
            else:
                k0 = tl.load(k_ptr + k_in_base + j, mask=active, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_in_base + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)
                k_out0 = k0 * c0 - k1 * s0
                k_out1 = k1 * c1 + k0 * s1

            tl.store(k_out_ptr + k_out_base + j, k_out0, mask=active)
            tl.store(k_out_ptr + k_out_base + HALF_ROPE + j, k_out1, mask=active)


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _mistral_scaled_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    dk_ptr,
    n_tokens,
    seq_len,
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
    stride_pos_b,
    stride_pos_s,
    beta,
    max_pos,
    N_Q_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    tok0 = tl.program_id(0).to(tl.int64) * TOKENS_PER_PROG
    head_id = tl.program_id(1).to(tl.int64)
    is_q = head_id < N_Q_HEADS
    k_head = head_id - N_Q_HEADS
    q_dim = NOPE_DIM + 2 * HALF_ROPE
    rope_dim = 2 * HALF_ROPE

    j = tl.arange(0, BLOCK_HALF)
    j_mask = j < HALF_ROPE

    for step in tl.static_range(TOKENS_PER_PROG):
        tok = tok0 + step
        valid_tok = tok < n_tokens
        b = tok // seq_len
        s = tok % seq_len
        active = valid_tok & j_mask

        cos_base = b * stride_cos_b + s * stride_cos_s
        sin_base = b * stride_sin_b + s * stride_sin_s
        c0 = tl.load(cos_ptr + cos_base + j, mask=active, other=1.0).to(tl.float32)
        s0 = tl.load(sin_ptr + sin_base + j, mask=active, other=0.0).to(tl.float32)
        if not INTERLEAVED:
            c1 = tl.load(cos_ptr + cos_base + HALF_ROPE + j, mask=active, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + sin_base + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)

        if is_q:
            scale = 1.0
            if HAS_SCALE:
                pos = tl.load(pos_ptr + b * stride_pos_b + s * stride_pos_s, mask=valid_tok, other=0).to(tl.float32)
                scale = 1.0 + beta * log(1.0 + tl.floor(pos / max_pos))

            dq_in_base = b * stride_dqb + s * stride_dqs + head_id * stride_dqh
            dq_base = (tok * N_Q_HEADS + head_id) * q_dim

            if NOPE_DIM > 0:
                nope_cols = tl.arange(0, BLOCK_NOPE)
                nope_mask = valid_tok & (nope_cols < NOPE_DIM)
                dq_nope = tl.load(dq_out_ptr + dq_in_base + nope_cols, mask=nope_mask, other=0.0).to(tl.float32)
                tl.store(dq_ptr + dq_base + nope_cols, dq_nope * scale, mask=nope_mask)

            dq0 = tl.load(dq_out_ptr + dq_in_base + NOPE_DIM + j, mask=active, other=0.0).to(tl.float32)
            dq1 = tl.load(dq_out_ptr + dq_in_base + NOPE_DIM + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)
            if INTERLEAVED:
                dq_even = (dq0 * c0 + dq1 * s0) * scale
                dq_odd = (dq1 * c0 - dq0 * s0) * scale
                tl.store(dq_ptr + dq_base + NOPE_DIM + 2 * j, dq_even, mask=active)
                tl.store(dq_ptr + dq_base + NOPE_DIM + 2 * j + 1, dq_odd, mask=active)
            else:
                dq_first = (dq0 * c0 + dq1 * s1) * scale
                dq_second = (dq1 * c1 - dq0 * s0) * scale
                tl.store(dq_ptr + dq_base + NOPE_DIM + j, dq_first, mask=active)
                tl.store(dq_ptr + dq_base + NOPE_DIM + HALF_ROPE + j, dq_second, mask=active)
        else:
            n_k_heads = tl.num_programs(1).to(tl.int64) - N_Q_HEADS
            dk_in_base = b * stride_dkb + s * stride_dks + k_head * stride_dkh
            dk_base = (tok * n_k_heads + k_head) * rope_dim

            dk0 = tl.load(dk_out_ptr + dk_in_base + j, mask=active, other=0.0).to(tl.float32)
            dk1 = tl.load(dk_out_ptr + dk_in_base + HALF_ROPE + j, mask=active, other=0.0).to(tl.float32)
            if INTERLEAVED:
                dk_even = dk0 * c0 + dk1 * s0
                dk_odd = dk1 * c0 - dk0 * s0
                tl.store(dk_ptr + dk_base + 2 * j, dk_even, mask=active)
                tl.store(dk_ptr + dk_base + 2 * j + 1, dk_odd, mask=active)
            else:
                dk_first = dk0 * c0 + dk1 * s1
                dk_second = dk1 * c1 - dk0 * s0
                tl.store(dk_ptr + dk_base + j, dk_first, mask=active)
                tl.store(dk_ptr + dk_base + HALF_ROPE + j, dk_second, mask=active)


def _contiguous_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _broadcast_2d_or_3d(tensor: torch.Tensor, batch: int, seq_len: int) -> torch.Tensor:
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, *tensor.shape[1:])
    if tensor.shape[1] != seq_len:
        raise ValueError(f"Expected sequence length {seq_len}, got {tuple(tensor.shape)}")
    return tensor


class _MistralScaledRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        beta: float,
        max_position_embeddings: int,
        nope_dim: int,
        interleaved: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = _contiguous_last_dim(q)
        k = _contiguous_last_dim(k)
        cos = _contiguous_last_dim(cos)
        sin = _contiguous_last_dim(sin)

        batch, seq_len, n_q_heads, q_dim = q.shape
        n_k_heads, rope_dim = k.shape[2], k.shape[3]
        half_rope = rope_dim // 2

        cos_b = _broadcast_2d_or_3d(cos, batch, seq_len)
        sin_b = _broadcast_2d_or_3d(sin, batch, seq_len)
        pos_b = _broadcast_2d_or_3d(position_ids, batch, seq_len)

        n_tokens = batch * seq_len
        q_out = torch.empty((batch, seq_len, n_q_heads, q_dim), device=q.device, dtype=q.dtype)
        k_out = torch.empty((batch, seq_len, n_k_heads, rope_dim), device=k.device, dtype=k.dtype)

        has_scale = beta > 0.0
        max_pos = float(max_position_embeddings) if has_scale else 1.0
        block_nope = triton.next_power_of_2(max(nope_dim, 1))
        block_half = triton.next_power_of_2(max(half_rope, 1))
        grid = (triton.cdiv(n_tokens, _TOKENS_PER_PROGRAM), n_q_heads + n_k_heads)

        _mistral_scaled_rope_fwd_kernel[grid](
            q,
            k,
            cos_b,
            sin_b,
            pos_b,
            q_out,
            k_out,
            n_tokens,
            seq_len,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            cos_b.stride(0),
            cos_b.stride(1),
            sin_b.stride(0),
            sin_b.stride(1),
            pos_b.stride(0),
            pos_b.stride(1),
            float(beta),
            max_pos,
            N_Q_HEADS=n_q_heads,
            NOPE_DIM=nope_dim,
            HALF_ROPE=half_rope,
            HAS_SCALE=has_scale,
            INTERLEAVED=interleaved,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            TOKENS_PER_PROG=_TOKENS_PER_PROGRAM,
            num_warps=2,
        )

        ctx.save_for_backward(cos_b, sin_b, pos_b)
        ctx.meta = (
            batch,
            seq_len,
            n_q_heads,
            n_k_heads,
            q_dim,
            rope_dim,
            nope_dim,
            half_rope,
            float(beta),
            max_pos,
            has_scale,
            interleaved,
            block_nope,
            block_half,
            q.dtype,
            k.dtype,
        )
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos_b, sin_b, pos_b = ctx.saved_tensors
        (
            batch,
            seq_len,
            n_q_heads,
            n_k_heads,
            q_dim,
            rope_dim,
            nope_dim,
            half_rope,
            beta,
            max_pos,
            has_scale,
            interleaved,
            block_nope,
            block_half,
            q_dtype,
            k_dtype,
        ) = ctx.meta

        dq_out = _contiguous_last_dim(dq_out)
        dk_out = _contiguous_last_dim(dk_out)
        n_tokens = batch * seq_len
        dq = torch.empty((batch, seq_len, n_q_heads, q_dim), device=dq_out.device, dtype=q_dtype)
        dk = torch.empty((batch, seq_len, n_k_heads, rope_dim), device=dk_out.device, dtype=k_dtype)
        grid = (triton.cdiv(n_tokens, _TOKENS_PER_PROGRAM), n_q_heads + n_k_heads)

        _mistral_scaled_rope_bwd_kernel[grid](
            dq_out,
            dk_out,
            cos_b,
            sin_b,
            pos_b,
            dq,
            dk,
            n_tokens,
            seq_len,
            dq_out.stride(0),
            dq_out.stride(1),
            dq_out.stride(2),
            dk_out.stride(0),
            dk_out.stride(1),
            dk_out.stride(2),
            cos_b.stride(0),
            cos_b.stride(1),
            sin_b.stride(0),
            sin_b.stride(1),
            pos_b.stride(0),
            pos_b.stride(1),
            beta,
            max_pos,
            N_Q_HEADS=n_q_heads,
            NOPE_DIM=nope_dim,
            HALF_ROPE=half_rope,
            HAS_SCALE=has_scale,
            INTERLEAVED=interleaved,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            TOKENS_PER_PROG=_TOKENS_PER_PROGRAM,
            num_warps=2,
        )
        return dq, dk, None, None, None, None, None, None, None


def mistral_scaled_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    beta: float | None,
    max_position_embeddings: int | None,
    nope_dim: int = 0,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``[B, S, H_q, nope_dim + rope_dim]`` queries and ``[B, S, H_k, rope_dim]`` keys and apply the llama-4
    logarithmic query scale in one fused Triton pass on CUDA; falls back to :func:`mistral_scaled_rope_eager` on CPU
    or when ``HALO_MISTRAL_SCALED_ROPE=0``."""
    scale_beta = float(beta or 0.0)
    max_pos = int(max_position_embeddings or 1)
    if q.is_cuda and mistral_scaled_rope_enabled() and q.shape[-1] == nope_dim + k.shape[-1] and k.shape[-1] % 2 == 0:
        return _MistralScaledRoPE.apply(q, k, cos, sin, position_ids, scale_beta, max_pos, nope_dim, interleaved)
    return mistral_scaled_rope_eager(
        q,
        k,
        cos,
        sin,
        position_ids,
        beta=scale_beta,
        max_position_embeddings=max_pos,
        nope_dim=nope_dim,
        interleaved=interleaved,
    )
