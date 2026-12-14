"""Fused Triton kernels for Inkling 2's block/message attention residuals and looped message gates."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK_H = 512
_MAX_M = 64
_MAX_Q = 8
_MAX_BWD_QUERY_CHUNKS = 512


def fused_residuals_enabled() -> bool:
    """Whether to dispatch Inkling 2 residual/message-gate paths to fused Triton kernels on CUDA."""
    return os.environ.get("HALO_INKLING_FUSED_RESIDUAL", "1") != "0"


def _as_row_strided(tensor: torch.Tensor, hidden_size: int) -> tuple[torch.Tensor, int]:
    """View a trailing-contiguous ``[*batch, H]`` tensor as 2-D row-strided without copying strided slices."""
    if tensor.is_contiguous():
        return tensor.reshape(-1, hidden_size), hidden_size
    if tensor.stride(-1) == 1:
        if tensor.ndim == 2:
            return tensor, tensor.stride(0)
        if tensor.ndim == 3 and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)):
            return tensor, tensor.stride(1)
    flat = tensor.contiguous().reshape(-1, hidden_size)
    return flat, hidden_size


@triton.jit(do_not_specialize=["m_total", "m_prev"])
def _block_attn_res_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    n_tokens,
    m_prev,
    m_total,
    BM: tl.constexpr,
    Q: tl.constexpr,
    BQ: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    eps,
    scale,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_tokens:
        return

    q_offs = tl.arange(0, BQ)
    q_mask = q_offs < Q
    m_offs = tl.arange(0, BM)
    m_mask = m_offs < m_total
    mq_mask = m_mask[:, None] & q_mask[None, :]

    # Pass 1: accumulate norm^2 and raw query dots across m, keeping [BM, BQ] scores in registers.
    scores_mq = tl.full((BM, BQ), -float("inf"), dtype=tl.float32)
    inv_rms_m = tl.zeros((BM,), dtype=tl.float32)
    for m in range(m_total):
        ss = tl.zeros((), dtype=tl.float32)
        raw_dots = tl.zeros((BQ,), dtype=tl.float32)
        is_partial = m == m_prev
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            if is_partial:
                x = tl.load(partial_ptr + pid * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(blocks_ptr + (pid * m_prev + m) * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=0)
            q_tile = tl.load(
                query_ptr + q_offs[:, None] * H + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            raw_dots += tl.sum(q_tile * x[None, :], axis=1)

        inv_rms = tl.math.rsqrt(ss / H + eps)
        tl.store(inv_rms_ptr + pid * m_total + m, inv_rms)
        inv_rms_m = tl.where(m_offs == m, inv_rms, inv_rms_m)
        scores = raw_dots * inv_rms * scale
        scores_mq = tl.where((m_offs[:, None] == m) & q_mask[None, :], scores[None, :], scores_mq)

    # Register-resident softmax over m with zero barrier or scratch reload.
    max_q = tl.max(scores_mq, axis=0)
    exps = tl.where(mq_mask, tl.exp(scores_mq - max_q[None, :]), 0.0)
    denom = tl.sum(exps, axis=0)
    weights_mq = exps / tl.where(denom > 0.0, denom, 1.0)[None, :]
    tl.store(
        weights_ptr + pid * m_total * Q + m_offs[:, None] * Q + q_offs[None, :],
        weights_mq,
        mask=mq_mask,
    )
    scaled_w_mq = weights_mq * inv_rms_m[:, None]

    # Pass 2: weighted sum across normalized blocks -> out [N, Q, H] fp32.
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        acc = tl.zeros((BQ, BLOCK_H), dtype=tl.float32)
        for m in range(m_total):
            if m == m_prev:
                x = tl.load(partial_ptr + pid * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(blocks_ptr + (pid * m_prev + m) * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            sw_q = tl.sum(tl.where(m_offs[:, None] == m, scaled_w_mq, 0.0), axis=0)
            acc += sw_q[:, None] * x[None, :]
        tl.store(
            out_ptr + pid * Q * H + q_offs[:, None] * H + h_offs[None, :],
            acc,
            mask=q_mask[:, None] & h_mask[None, :],
        )


@triton.jit(do_not_specialize=["m_total", "m_prev"])
def _block_attn_res_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    weights_ptr,
    dout_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dq_partial_ptr,
    n_tokens,
    n_chunks,
    m_prev,
    m_total,
    BM: tl.constexpr,
    Q: tl.constexpr,
    BQ: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    scale,
    NEEDS_BLOCKS: tl.constexpr,
    NEEDS_PARTIAL: tl.constexpr,
    NEEDS_QUERY: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    q_offs = tl.arange(0, BQ)
    q_mask = q_offs < Q
    m_offs = tl.arange(0, BM)
    m_mask = m_offs < m_total
    mq_mask = m_mask[:, None] & q_mask[None, :]

    t = pid
    while t < n_tokens:
        # Bwd Pass 1: accumulate dw[m, q] and dot_qy[m, q] directly in [BM, BQ] registers.
        # Hoist dout and q_tile loads outside the m loop to avoid m_total redundant DRAM reads.
        dw_mq = tl.zeros((BM, BQ), dtype=tl.float32)
        dqy_mq = tl.zeros((BM, BQ), dtype=tl.float32)
        inv_rms_vec = tl.load(inv_rms_ptr + t * m_total + m_offs, mask=m_mask, other=0.0)
        w_mq = tl.load(
            weights_ptr + t * m_total * Q + m_offs[:, None] * Q + q_offs[None, :],
            mask=mq_mask,
            other=0.0,
        )

        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            dout = tl.load(
                dout_ptr + t * Q * H + q_offs[:, None] * H + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            q_tile = tl.load(
                query_ptr + q_offs[:, None] * H + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            for m in range(m_total):
                is_partial = m == m_prev
                if is_partial:
                    x = tl.load(partial_ptr + t * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(blocks_ptr + (t * m_prev + m) * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                dw_m = tl.sum(dout * x[None, :], axis=1)
                dqy_m = tl.sum(q_tile * x[None, :], axis=1)
                row_mq = (m_offs[:, None] == m) & q_mask[None, :]
                dw_mq = tl.where(row_mq, dw_mq + dw_m[None, :], dw_mq)
                dqy_mq = tl.where(row_mq, dqy_mq + dqy_m[None, :], dqy_mq)

        dw_mq = dw_mq * inv_rms_vec[:, None]
        dqy_mq = dqy_mq * inv_rms_vec[:, None]

        w_dw_mq = w_mq * dw_mq
        dot_w_dw = tl.sum(w_dw_mq, axis=0)
        dscore_mq = tl.where(mq_mask, w_mq * (dw_mq - dot_w_dw[None, :]) * scale, 0.0)
        c_vec = (inv_rms_vec * inv_rms_vec / H) * (tl.sum(w_dw_mq, axis=1) + tl.sum(dscore_mq * dqy_mq, axis=1))
        w_inv_mq = w_mq * inv_rms_vec[:, None]
        ds_inv_mq = dscore_mq * inv_rms_vec[:, None]

        # Bwd Pass 2: compute dx and accumulate dquery chunk directly from registers.
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            dout = tl.load(
                dout_ptr + t * Q * H + q_offs[:, None] * H + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            q_tile = tl.load(
                query_ptr + q_offs[:, None] * H + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dq_acc = tl.zeros((BQ, BLOCK_H), dtype=tl.float32)
            if NEEDS_QUERY:
                dq_acc = tl.load(
                    dq_partial_ptr + pid * Q * H + q_offs[:, None] * H + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                )

            for m in range(m_total):
                is_partial = m == m_prev
                m_row = m_offs == m
                ds_inv_q = tl.sum(tl.where(m_row[:, None], ds_inv_mq, 0.0), axis=0)
                need_x = NEEDS_QUERY or (NEEDS_PARTIAL if is_partial else NEEDS_BLOCKS)
                if need_x:
                    if is_partial:
                        x = tl.load(partial_ptr + t * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    else:
                        x = tl.load(blocks_ptr + (t * m_prev + m) * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    if NEEDS_QUERY:
                        dq_acc += ds_inv_q[:, None] * x[None, :]
                    if is_partial:
                        if NEEDS_PARTIAL:
                            w_inv_q = tl.sum(tl.where(m_row[:, None], w_inv_mq, 0.0), axis=0)
                            c_m = tl.sum(tl.where(m_row, c_vec, 0.0), axis=0)
                            dy = tl.sum(w_inv_q[:, None] * dout + ds_inv_q[:, None] * q_tile, axis=0)
                            dx = dy - c_m * x
                            tl.store(dpartial_ptr + t * H + h_offs, dx.to(dpartial_ptr.dtype.element_ty), mask=h_mask)
                    elif NEEDS_BLOCKS:
                        w_inv_q = tl.sum(tl.where(m_row[:, None], w_inv_mq, 0.0), axis=0)
                        c_m = tl.sum(tl.where(m_row, c_vec, 0.0), axis=0)
                        dy = tl.sum(w_inv_q[:, None] * dout + ds_inv_q[:, None] * q_tile, axis=0)
                        dx = dy - c_m * x
                        tl.store(
                            dblocks_ptr + (t * m_prev + m) * H + h_offs,
                            dx.to(dblocks_ptr.dtype.element_ty),
                            mask=h_mask,
                        )

            if NEEDS_QUERY:
                tl.store(
                    dq_partial_ptr + pid * Q * H + q_offs[:, None] * H + h_offs[None, :],
                    dq_acc,
                    mask=q_mask[:, None] & h_mask[None, :],
                )
        t += n_chunks


@triton.jit(do_not_specialize=["stride_h", "stride_m"])
def _msg_gate_pre_norm_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    n_tokens,
    stride_h,
    stride_m,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    eps,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_tokens:
        return
    h_row = h_ptr + pid * stride_h
    m_row = m_ptr + pid * stride_m
    h_ss = tl.zeros((), dtype=tl.float32)
    m_ss = tl.zeros((), dtype=tl.float32)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        hv = tl.load(h_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        mv = tl.load(m_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        h_ss += tl.sum(hv * hv, axis=0)
        m_ss += tl.sum(mv * mv, axis=0)
    h_inv = tl.math.rsqrt(h_ss / H + eps)
    m_inv = tl.math.rsqrt(m_ss / H + eps)
    row_out = out_ptr + pid * (2 * H)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        hv = tl.load(h_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        mv = tl.load(m_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(row_out + h_offs, (hv * h_inv).to(out_ptr.dtype.element_ty), mask=h_mask)
        tl.store(row_out + H + h_offs, (mv * m_inv).to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["stride_h", "stride_m", "stride_dh", "stride_dm"])
def _msg_gate_pre_norm_bwd_kernel(
    h_ptr,
    m_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    stride_h,
    stride_m,
    stride_dh,
    stride_dm,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    eps,
    NEEDS_H: tl.constexpr,
    NEEDS_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= n_tokens:
        return
    h_row = h_ptr + pid * stride_h
    m_row = m_ptr + pid * stride_m
    h_ss = tl.zeros((), dtype=tl.float32)
    m_ss = tl.zeros((), dtype=tl.float32)
    h_dot = tl.zeros((), dtype=tl.float32)
    m_dot = tl.zeros((), dtype=tl.float32)
    row_dy = dy_ptr + pid * (2 * H)
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        hv = tl.load(h_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        mv = tl.load(m_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dy_h = tl.load(row_dy + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dy_m = tl.load(row_dy + H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        h_ss += tl.sum(hv * hv, axis=0)
        m_ss += tl.sum(mv * mv, axis=0)
        h_dot += tl.sum(dy_h * hv, axis=0)
        m_dot += tl.sum(dy_m * mv, axis=0)
    h_inv = tl.math.rsqrt(h_ss / H + eps)
    m_inv = tl.math.rsqrt(m_ss / H + eps)
    h_c = (h_inv * h_inv * h_inv / H) * h_dot
    m_c = (m_inv * m_inv * m_inv / H) * m_dot
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        if NEEDS_H:
            hv = tl.load(h_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dy_h = tl.load(row_dy + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dh = h_inv * dy_h - h_c * hv
            tl.store(dh_ptr + pid * stride_dh + h_offs, dh.to(dh_ptr.dtype.element_ty), mask=h_mask)
        if NEEDS_M:
            mv = tl.load(m_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dy_m = tl.load(row_dy + H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dm = m_inv * dy_m - m_c * mv
            tl.store(dm_ptr + pid * stride_dm + h_offs, dm.to(dm_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["stride_h", "stride_m", "stride_fg", "stride_mg"])
def _msg_gate_mix_fwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    mg_ptr,
    out_ptr,
    n_tokens,
    stride_h,
    stride_m,
    stride_fg,
    stride_mg,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= n_tokens:
        return
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H
    hv = tl.load(h_ptr + pid_t * stride_h + h_offs, mask=mask, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + pid_t * stride_m + h_offs, mask=mask, other=0.0).to(tl.float32)
    fg = libdevice.tanh(tl.load(fg_ptr + pid_t * stride_fg + h_offs, mask=mask, other=0.0).to(tl.float32))
    mg = libdevice.tanh(tl.load(mg_ptr + pid_t * stride_mg + h_offs, mask=mask, other=0.0).to(tl.float32))
    out = (1.0 - fg) * hv + mg * mv
    tl.store(out_ptr + pid_t * H + h_offs, out, mask=mask)


@triton.jit(do_not_specialize=["stride_h", "stride_m", "stride_fg", "stride_mg"])
def _msg_gate_mix_bwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    mg_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    dmg_ptr,
    n_tokens,
    stride_h,
    stride_m,
    stride_fg,
    stride_mg,
    H: tl.constexpr,
    NEEDS_H: tl.constexpr,
    NEEDS_M: tl.constexpr,
    NEEDS_FG: tl.constexpr,
    NEEDS_MG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= n_tokens:
        return
    h_offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H
    dy = tl.load(dout_ptr + pid_t * H + h_offs, mask=mask, other=0.0).to(tl.float32)
    out_off = pid_t * H + h_offs
    if NEEDS_H or NEEDS_FG:
        tf = libdevice.tanh(tl.load(fg_ptr + pid_t * stride_fg + h_offs, mask=mask, other=0.0).to(tl.float32))
        if NEEDS_H:
            tl.store(dh_ptr + out_off, (dy * (1.0 - tf)).to(dh_ptr.dtype.element_ty), mask=mask)
        if NEEDS_FG:
            hv = tl.load(h_ptr + pid_t * stride_h + h_offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dfg_ptr + out_off, (-dy * hv * (1.0 - tf * tf)).to(dfg_ptr.dtype.element_ty), mask=mask)
    if NEEDS_M or NEEDS_MG:
        tm = libdevice.tanh(tl.load(mg_ptr + pid_t * stride_mg + h_offs, mask=mask, other=0.0).to(tl.float32))
        if NEEDS_M:
            tl.store(dm_ptr + out_off, (dy * tm).to(dm_ptr.dtype.element_ty), mask=mask)
        if NEEDS_MG:
            mv = tl.load(m_ptr + pid_t * stride_m + h_offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dmg_ptr + out_off, (dy * mv * (1.0 - tm * tm)).to(dmg_ptr.dtype.element_ty), mask=mask)


def _bm_for(m_total: int) -> int:
    if m_total <= 16:
        return 16
    if m_total <= 32:
        return 32
    return 64


def _eager_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    normed = torch.nn.functional.rms_norm(stacked, (stacked.shape[-1],), eps=eps)
    hidden_size = normed.shape[-1]
    q = query.float().view(-1, hidden_size)
    weights = (normed @ q.T * (hidden_size**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


class _BlockAttentionResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        hidden_size = partial_block_states.shape[-1]
        q_mat = query.reshape(-1, hidden_size)
        n_queries = q_mat.shape[0]
        m_prev = block_states.shape[-2]
        m_total = m_prev + 1
        batch_shape = partial_block_states.shape[:-1]
        n_tokens = 1
        for dim in batch_shape:
            n_tokens *= dim

        blocks_2d = block_states.contiguous().reshape(n_tokens, m_prev, hidden_size)
        partial_2d = partial_block_states.contiguous().reshape(n_tokens, hidden_size)
        q_fp32 = q_mat.float().contiguous()
        out = torch.empty((n_tokens, n_queries, hidden_size), device=partial_2d.device, dtype=torch.float32)
        if n_tokens > 0:
            inv_rms = torch.empty((n_tokens, m_total), device=partial_2d.device, dtype=torch.float32)
            weights = torch.empty((n_tokens, m_total, n_queries), device=partial_2d.device, dtype=torch.float32)
            bm = _bm_for(m_total)
            bq = max(2, triton.next_power_of_2(n_queries))
            scale = float(hidden_size**-0.5)
            _block_attn_res_fwd_kernel[(n_tokens,)](
                blocks_2d,
                partial_2d,
                q_fp32,
                out,
                inv_rms,
                weights,
                n_tokens,
                m_prev,
                m_total,
                BM=bm,
                Q=n_queries,
                BQ=bq,
                H=hidden_size,
                BLOCK_H=min(_BLOCK_H, max(16, triton.next_power_of_2(hidden_size))),
                eps=float(eps),
                scale=scale,
                num_warps=4,
            )
        else:
            inv_rms = torch.empty((0, m_total), device=partial_2d.device, dtype=torch.float32)
            weights = torch.empty((0, m_total, n_queries), device=partial_2d.device, dtype=torch.float32)

        ctx.save_for_backward(blocks_2d, partial_2d, q_fp32, inv_rms, weights)
        ctx.batch_shape = batch_shape
        ctx.query_shape = query.shape
        ctx.query_dtype = query.dtype
        ctx.blocks_shape = block_states.shape
        ctx.partial_shape = partial_block_states.shape
        ctx.m_total = m_total
        ctx.n_queries = n_queries
        ctx.hidden_size = hidden_size
        return out.reshape(*batch_shape, n_queries, hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_2d, partial_2d, q_fp32, inv_rms, weights = ctx.saved_tensors
        need_blocks, need_partial, need_query = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_blocks or need_partial or need_query):
            return None, None, None, None

        n_tokens = partial_2d.shape[0]
        m_prev = blocks_2d.shape[1]
        m_total = ctx.m_total
        n_queries = ctx.n_queries
        hidden_size = ctx.hidden_size

        dblocks = torch.empty_like(blocks_2d) if need_blocks else blocks_2d.new_empty((1,))
        dpartial = torch.empty_like(partial_2d) if need_partial else partial_2d.new_empty((1,))
        if n_tokens == 0:
            dquery = torch.zeros(ctx.query_shape, device=q_fp32.device, dtype=ctx.query_dtype) if need_query else None
            return (
                dblocks.reshape(ctx.blocks_shape) if need_blocks else None,
                dpartial.reshape(ctx.partial_shape) if need_partial else None,
                dquery,
                None,
            )

        dout = grad_out.contiguous().reshape(n_tokens, n_queries, hidden_size)
        n_chunks = min(n_tokens, _MAX_BWD_QUERY_CHUNKS) if need_query else n_tokens
        dq_partial = (
            torch.zeros((n_chunks, n_queries, hidden_size), device=q_fp32.device, dtype=torch.float32)
            if need_query
            else q_fp32.new_empty((1,))
        )

        _block_attn_res_bwd_kernel[(n_chunks,)](
            blocks_2d,
            partial_2d,
            q_fp32,
            inv_rms,
            weights,
            dout,
            dblocks,
            dpartial,
            dq_partial,
            n_tokens,
            n_chunks,
            m_prev,
            m_total,
            BM=_bm_for(m_total),
            Q=n_queries,
            BQ=max(2, triton.next_power_of_2(n_queries)),
            H=hidden_size,
            BLOCK_H=min(_BLOCK_H, max(16, triton.next_power_of_2(hidden_size))),
            scale=float(hidden_size**-0.5),
            NEEDS_BLOCKS=need_blocks and m_prev > 0,
            NEEDS_PARTIAL=need_partial,
            NEEDS_QUERY=need_query,
            num_warps=4,
        )
        dquery = (
            dq_partial.sum(dim=0).to(ctx.query_dtype).reshape(ctx.query_shape)
            if need_query
            else None
        )
        return (
            dblocks.reshape(ctx.blocks_shape) if need_blocks else None,
            dpartial.reshape(ctx.partial_shape) if need_partial else None,
            dquery,
            None,
        )


def block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute ``weights.T @ RMSNorm([block_states, partial])`` in fp32, returning ``[*batch, Q, H]``."""
    m_total = block_states.shape[-2] + 1
    hidden_size = partial_block_states.shape[-1]
    n_queries = query.numel() // hidden_size
    if (
        not partial_block_states.is_cuda
        or not fused_residuals_enabled()
        or m_total > _MAX_M
        or n_queries > _MAX_Q
        or block_states.device != partial_block_states.device
        or query.device != partial_block_states.device
    ):
        return _eager_block_attention_residual(block_states, partial_block_states, query, eps)
    return _BlockAttentionResidualFunction.apply(block_states, partial_block_states, query, float(eps))


class _MessageGatePreNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        hidden_size = hidden_states.shape[-1]
        n_tokens = hidden_states.numel() // hidden_size
        h_view, stride_h = _as_row_strided(hidden_states, hidden_size)
        m_view, stride_m = _as_row_strided(message, hidden_size)
        out = torch.empty((n_tokens, 2 * hidden_size), device=hidden_states.device, dtype=out_dtype)
        if n_tokens > 0:
            block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
            _msg_gate_pre_norm_kernel[(n_tokens,)](
                h_view,
                m_view,
                out,
                n_tokens,
                stride_h,
                stride_m,
                H=hidden_size,
                BLOCK_H=block_h,
                eps=float(eps),
                num_warps=8 if block_h >= 512 else 4,
            )
        ctx.save_for_backward(h_view, m_view)
        ctx.stride_h = stride_h
        ctx.stride_m = stride_m
        ctx.n_tokens = n_tokens
        ctx.eps = float(eps)
        ctx.hidden_size = hidden_size
        ctx.orig_shape = hidden_states.shape
        return out.reshape(*hidden_states.shape[:-1], 2 * hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_view, m_view = ctx.saved_tensors
        need_h, need_m = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_h or need_m):
            return None, None, None, None
        n_tokens = ctx.n_tokens
        hidden_size = ctx.hidden_size
        dh = torch.empty((n_tokens, hidden_size), device=h_view.device, dtype=h_view.dtype) if need_h else h_view.new_empty((1,))
        dm = torch.empty((n_tokens, hidden_size), device=m_view.device, dtype=m_view.dtype) if need_m else m_view.new_empty((1,))
        if n_tokens > 0:
            dy = grad_out.contiguous().reshape(n_tokens, 2 * hidden_size)
            block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
            _msg_gate_pre_norm_bwd_kernel[(n_tokens,)](
                h_view,
                m_view,
                dy,
                dh,
                dm,
                n_tokens,
                ctx.stride_h,
                ctx.stride_m,
                hidden_size,
                hidden_size,
                H=hidden_size,
                BLOCK_H=block_h,
                eps=ctx.eps,
                NEEDS_H=need_h,
                NEEDS_M=need_m,
                num_warps=8 if block_h >= 512 else 4,
            )
        return (
            dh.reshape(ctx.orig_shape) if need_h else None,
            dm.reshape(ctx.orig_shape) if need_m else None,
            None,
            None,
        )


class _MessageGateMixFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        hidden_size = hidden_states.shape[-1]
        n_tokens = hidden_states.numel() // hidden_size
        h_view, stride_h = _as_row_strided(hidden_states, hidden_size)
        m_view, stride_m = _as_row_strided(message, hidden_size)
        fg_view, stride_fg = _as_row_strided(forget_logits, hidden_size)
        mg_view, stride_mg = _as_row_strided(message_logits, hidden_size)
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        if n_tokens > 0:
            block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
            grid = (n_tokens, triton.cdiv(hidden_size, block_h))
            _msg_gate_mix_fwd_kernel[grid](
                h_view,
                m_view,
                fg_view,
                mg_view,
                out,
                n_tokens,
                stride_h,
                stride_m,
                stride_fg,
                stride_mg,
                H=hidden_size,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 512 else 4,
            )
        ctx.save_for_backward(h_view, m_view, fg_view, mg_view)
        ctx.strides = (stride_h, stride_m, stride_fg, stride_mg)
        ctx.n_tokens = n_tokens
        ctx.hidden_size = hidden_size
        ctx.orig_shape = hidden_states.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_view, m_view, fg_view, mg_view = ctx.saved_tensors
        need_h, need_m, need_fg, need_mg = ctx.needs_input_grad[:4]
        if not (need_h or need_m or need_fg or need_mg):
            return None, None, None, None
        n_tokens = ctx.n_tokens
        hidden_size = ctx.hidden_size
        dh = torch.empty((n_tokens, hidden_size), device=h_view.device, dtype=h_view.dtype) if need_h else h_view.new_empty((1,))
        dm = torch.empty((n_tokens, hidden_size), device=m_view.device, dtype=m_view.dtype) if need_m else m_view.new_empty((1,))
        dfg = torch.empty((n_tokens, hidden_size), device=fg_view.device, dtype=fg_view.dtype) if need_fg else fg_view.new_empty((1,))
        dmg = torch.empty((n_tokens, hidden_size), device=mg_view.device, dtype=mg_view.dtype) if need_mg else mg_view.new_empty((1,))
        if n_tokens > 0:
            dout = grad_out.contiguous().reshape(n_tokens, hidden_size)
            block_h = min(1024, max(16, triton.next_power_of_2(hidden_size)))
            grid = (n_tokens, triton.cdiv(hidden_size, block_h))
            stride_h, stride_m, stride_fg, stride_mg = ctx.strides
            _msg_gate_mix_bwd_kernel[grid](
                h_view,
                m_view,
                fg_view,
                mg_view,
                dout,
                dh,
                dm,
                dfg,
                dmg,
                n_tokens,
                stride_h,
                stride_m,
                stride_fg,
                stride_mg,
                H=hidden_size,
                NEEDS_H=need_h,
                NEEDS_M=need_m,
                NEEDS_FG=need_fg,
                NEEDS_MG=need_mg,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 512 else 4,
            )
        return (
            dh.reshape(ctx.orig_shape) if need_h else None,
            dm.reshape(ctx.orig_shape) if need_m else None,
            dfg.reshape(ctx.orig_shape) if need_fg else None,
            dmg.reshape(ctx.orig_shape) if need_mg else None,
        )


def message_gate_pre_norm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Concatenate ``[RMSNorm(hidden_states), RMSNorm(message)]`` directly in ``out_dtype``."""
    if not hidden_states.is_cuda or not fused_residuals_enabled() or hidden_states.device != message.device:
        h_f, m_f = hidden_states.float(), message.float()
        dim = (h_f.shape[-1],)
        return torch.cat(
            [
                torch.nn.functional.rms_norm(h_f, dim, eps=eps),
                torch.nn.functional.rms_norm(m_f, dim, eps=eps),
            ],
            dim=-1,
        ).to(out_dtype)
    return _MessageGatePreNormFunction.apply(hidden_states, message, float(eps), out_dtype)


def message_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute ``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32."""
    if not hidden_states.is_cuda or not fused_residuals_enabled():
        fg = torch.tanh(forget_logits.float())
        mg = torch.tanh(message_logits.float())
        return (1.0 - fg) * hidden_states.float() + mg * message.float()
    return _MessageGateMixFunction.apply(hidden_states, message, forget_logits, message_logits)
