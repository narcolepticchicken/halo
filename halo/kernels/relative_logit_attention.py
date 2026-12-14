"""Batched Triton FlashAttention forward and backward for compact ``[B, H, Q, rel_extent]`` relative position logits."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

from halo.env import env_str

# Pad the contracted dimension to one 16-bit tensor-core K tile.
_RELATIVE_K = tl.constexpr(16)
_FWD_BM = 64
_FWD_BN = 64
_BWD_DELTA_BM = 16
_BWD_DQ_BM = 32
_BWD_DQ_BN = 32
_BWD_DKV_BM = 32
_BWD_DKV_BN = 32
_DEVICE_OPTIN_SMEM_CACHE: dict[int | None, int] = {}
_DKV_CFGS: dict[str, tuple[int, int, int, int]] = {
    "32x64_w8_s2": (32, 64, 8, 2),
    "32x32_w4_s1": (32, 32, 4, 1),
    "32x32_w4_s2": (32, 32, 4, 2),
    "16x64_w4_s2": (16, 64, 4, 2),
}


def _optin_smem_bytes(device: torch.device) -> int:
    idx = device.index
    cached = _DEVICE_OPTIN_SMEM_CACHE.get(idx)
    if cached is None:
        cached = int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin)
        _DEVICE_OPTIN_SMEM_CACHE[idx] = cached
    return cached


def _dkv_tile_cfg() -> tuple[int, int, int, int]:
    key = env_str("HALO_INKLING_RLA_DKV_CFG", "")
    return _DKV_CFGS.get(key, (_BWD_DKV_BM, _BWD_DKV_BN, 4, 2))
_attention_visit: ContextVar[FactorizedAttentionVisit | None] = ContextVar("attention_visit", default=None)


class FactorizedAttentionVisit:
    """One reentrant checkpoint frame, holding one attention output across checkpoint replay."""

    def __init__(self, *, measure: bool = False):
        self.measure = measure
        self.nbytes = 0
        self._events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._saved: tuple[torch.Tensor, torch.Tensor] | None = None
        self._replayed = False

    def wrap(self, function: Callable) -> Callable:
        def in_visit(*args, **kwargs):
            token = _attention_visit.set(self)
            try:
                return function(*args, **kwargs)
            finally:
                _attention_visit.reset(token)

        return in_visit

    def run(self, operation: Callable, *args) -> tuple[torch.Tensor, torch.Tensor]:
        if self.measure:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out, lse = operation(*args, None)
            end.record()
            self._events = (start, end)
            self.nbytes = out.untyped_storage().nbytes() + lse.untyped_storage().nbytes()
            return out, lse

        if torch.is_grad_enabled():
            saved, self._saved = self._saved, None
            if saved is None and not self._replayed:
                raise RuntimeError("The checkpoint replay has no attention output from its first pass.")
            self._replayed = True
            return operation(*args, saved)
        if self._saved is not None or self._replayed:
            raise RuntimeError("Attention retention requires one attention call per decoder visit.")
        out, lse = operation(*args, None)
        self._saved = out.detach(), lse.detach()
        return out, lse

    @property
    def elapsed_ns(self) -> int:
        if self._events is None:
            return 0
        start, end = self._events
        return max(1, int(start.elapsed_time(end) * 1e6))


def triton_relative_attention_enabled() -> bool:
    """Whether to dispatch ``inkling2_relative_flex`` CUDA calls to the fused Triton kernel."""
    return env_str("HALO_INKLING_TRITON_REL_ATTN", "1") != "0"


@triton.jit
def _distance_weights(proj, extent, offset, RANK: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    # All M rows share M + N - 1 distances. Pad the union to a power of two for the dot.
    r = tl.arange(0, _RELATIVE_K)
    e = offset - N + tl.arange(0, 2 * max(M, N))
    return tl.load(
        proj + r[:, None] * extent + e[None, :],
        mask=(r[:, None] < RANK) & (e[None, :] >= 0) & (e[None, :] < extent),
        other=0.0,
    )


@triton.jit
def _load_rel_state(rel_base, stride_q, stride_e, q_start, q_mask, RANK: tl.constexpr, M: tl.constexpr, FULL_Q: tl.constexpr):
    i = tl.arange(0, M)
    r = tl.arange(0, _RELATIVE_K)
    mask = r[None, :] < RANK if FULL_Q else q_mask[:, None] & (r[None, :] < RANK)
    return tl.load(
        rel_base + (q_start + i)[:, None] * stride_q + r[None, :] * stride_e,
        mask=mask,
        other=0.0,
    )


@triton.jit
def _relative_tile_from_basis(state, basis, M: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, M)
    j = tl.arange(0, N)
    P: tl.constexpr = 2 * max(M, N)
    # Preserve the projected logits' rounding before adding them to the FP32 scores.
    logits = tl.dot(state, basis, input_precision="ieee").to(state.dtype)
    # Distance offset + i - j is column N + i - j in row i. A flat gather
    # avoids lowering the row-wise selection to a long series of warp shuffles.
    ids = (P + 1) * i[:, None] + N - j[None, :]
    flat = tl.gather(logits.reshape(M * P), ids.reshape(M * N), axis=0)
    return flat.reshape(M, N).to(tl.float32)


@triton.jit
def _relative_tile_from_state(
    state, proj, extent, offset, RANK: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    basis = _distance_weights(proj, extent, offset, RANK, M, N)
    return _relative_tile_from_basis(state, basis, M, N)


@triton.jit
def _relative_tile(
    rel, proj, stride_q, stride_e, extent, q_start, kv_start, q_mask, allow,
    RANK: tl.constexpr, M: tl.constexpr, N: tl.constexpr, IS_INTERIOR: tl.constexpr,
):
    i = tl.arange(0, M)
    j = tl.arange(0, N)
    if proj is None:
        distance = q_start - kv_start + i[:, None] - j[None, :]
        mask = (distance < extent) if IS_INTERIOR else (allow & (distance < extent))
        return tl.load(
            rel + (q_start + i)[:, None] * stride_q + distance * stride_e,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        state = _load_rel_state(rel, stride_q, stride_e, q_start, q_mask, RANK, M, IS_INTERIOR)
        return _relative_tile_from_state(state, proj, extent, q_start - kv_start, RANK, M, N)


@triton.jit
def _relative_state_grad_from_basis(ds, basis, proj_dtype, M: tl.constexpr, N: tl.constexpr):
    # The transpose of the diagonal gather has at most one contributor per entry.
    P: tl.constexpr = 2 * max(M, N)
    j = N + tl.arange(0, M)[:, None] - tl.arange(0, P)[None, :]
    ids = tl.arange(0, M)[:, None] * N + (j & (N - 1))
    flat = tl.gather(ds.to(proj_dtype).reshape(M * N), ids.reshape(M * P), axis=0)
    grad = flat.reshape(M, P)
    grad = tl.where((j >= 0) & (j < N), grad, 0.0).to(proj_dtype)
    return tl.dot(grad, tl.trans(basis), input_precision="ieee")


@triton.jit
def _relative_state_grad(ds, proj, extent, offset, RANK: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    basis = _distance_weights(proj, extent, offset, RANK, M, N)
    return _relative_state_grad_from_basis(ds, basis, proj.dtype.element_ty, M, N)


@triton.jit
def _fwd_step(
    q_tile,
    rel_state,
    k_base,
    v_base,
    rel_base,
    proj_ptr,
    valid_ptr,
    first_ptr,
    b,
    q_start,
    q_offs,
    q_mask,
    q_first,
    kv_start,
    d_offs,
    d_mask,
    stride_ks,
    stride_vs,
    stride_rq,
    stride_re,
    seq_len,
    rel_extent,
    scaling,
    m_i,
    l_i,
    acc,
    HAS_VALID: tl.constexpr,
    IS_INTERIOR: tl.constexpr,
    IN_REL: tl.constexpr,
    FULL_D: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    kv_offs = kv_start + tl.arange(0, BLOCK_N)
    if IS_INTERIOR:
        if FULL_D:
            k_t = tl.load(k_base + kv_offs[None, :] * stride_ks + d_offs[:, None])
        else:
            k_t = tl.load(
                k_base + kv_offs[None, :] * stride_ks + d_offs[:, None],
                mask=d_mask[:, None],
                other=0.0,
            )
        qk = tl.dot(q_tile, k_t, input_precision="ieee").to(tl.float32)
        if IN_REL:
            if proj_ptr is None:
                i = tl.arange(0, BLOCK_M)
                j = tl.arange(0, BLOCK_N)
                distance = q_start - kv_start + i[:, None] - j[None, :]
                rel_val = tl.load(
                    rel_base + (q_start + i)[:, None] * stride_rq + distance * stride_re,
                    mask=distance < rel_extent,
                    other=0.0,
                ).to(tl.float32)
            else:
                rel_val = _relative_tile_from_state(
                    rel_state, proj_ptr, rel_extent, q_start - kv_start, RANK, BLOCK_M, BLOCK_N
                )
            scores = qk * scaling + rel_val
        else:
            scores = qk * scaling
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        if FULL_D:
            v_tile = tl.load(v_base + kv_offs[:, None] * stride_vs + d_offs[None, :])
        else:
            v_tile = tl.load(
                v_base + kv_offs[:, None] * stride_vs + d_offs[None, :],
                mask=d_mask[None, :],
                other=0.0,
            )
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None], input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        return m_new, l_i, acc
    else:
        kv_mask = kv_offs < seq_len
        allow = (
            q_mask[:, None]
            & kv_mask[None, :]
            & (kv_offs[None, :] <= q_offs[:, None])
            & (kv_offs[None, :] >= q_first[:, None])
        )
        if HAS_VALID:
            v_kv = tl.load(valid_ptr + b * seq_len + kv_offs, mask=kv_mask, other=0) != 0
            allow = allow & v_kv[None, :]

        k_t = tl.load(
            k_base + kv_offs[None, :] * stride_ks + d_offs[:, None],
            mask=kv_mask[None, :] & d_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q_tile, k_t, input_precision="ieee").to(tl.float32)

        if IN_REL:
            if proj_ptr is None:
                i = tl.arange(0, BLOCK_M)
                j = tl.arange(0, BLOCK_N)
                distance = q_start - kv_start + i[:, None] - j[None, :]
                rel_val = tl.load(
                    rel_base + (q_start + i)[:, None] * stride_rq + distance * stride_re,
                    mask=allow & (distance < rel_extent),
                    other=0.0,
                ).to(tl.float32)
            else:
                rel_val = _relative_tile_from_state(
                    rel_state, proj_ptr, rel_extent, q_start - kv_start, RANK, BLOCK_M, BLOCK_N
                )
            scores = qk * scaling + rel_val
        else:
            scores = qk * scaling
        scores = tl.where(allow, scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        shift = tl.where(m_new > -float("inf"), m_new, 0.0)
        alpha = tl.exp(m_i - shift)
        p = tl.exp(scores - shift[:, None])

        v_tile = tl.load(
            v_base + kv_offs[:, None] * stride_vs + d_offs[None, :],
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc * alpha[:, None], input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        return m_new, l_i, acc


@triton.jit(do_not_specialize=["seq_len", "rel_extent"])
def _rel_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    proj_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_rb,
    stride_rh,
    stride_rq,
    stride_re,
    stride_ob,
    stride_oh,
    stride_os,
    seq_len,
    rel_extent,
    n_heads,
    gqa_group,
    scaling,
    HAS_VALID: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // n_heads
    h_q = pid_bh - b * n_heads
    h_kv = h_q // gqa_group

    q_start = pid_m * BLOCK_M
    if q_start >= seq_len:
        return
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    FULL_D: tl.constexpr = HEAD_DIM == BLOCK_D

    q_ptrs = q_ptr + b * stride_qb + h_q * stride_qh + q_offs[:, None] * stride_qs + d_offs[None, :]
    q_tile = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)
    q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)

    # first_keys is monotonically non-decreasing in q.
    min_first = tl.load(first_ptr + b * seq_len + q_start).to(tl.int64)
    kv_lo = (min_first // BLOCK_N) * BLOCK_N
    kv_hi = tl.minimum(seq_len, q_start + BLOCK_M)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    k_base = k_ptr + b * stride_kb + h_kv * stride_kh
    v_base = v_ptr + b * stride_vb + h_kv * stride_vh
    rel_base = rel_ptr + b * stride_rb + h_q * stride_rh
    if proj_ptr is not None:
        rel_state = _load_rel_state(
            rel_base, stride_rq, stride_re, q_start, q_mask, RANK, BLOCK_M, False
        )
    else:
        rel_state = None

    rel_kv_lo = tl.minimum(
        kv_hi,
        kv_lo + (tl.maximum(0, (q_start - rel_extent + 1) - kv_lo) // BLOCK_N) * BLOCK_N,
    )
    for kv_start in range(kv_lo, rel_kv_lo, BLOCK_N):
        m_i, l_i, acc = _fwd_step(
            q_tile, rel_state, k_base, v_base, rel_base, proj_ptr, valid_ptr, first_ptr,
            b, q_start, q_offs, q_mask, q_first, kv_start, d_offs, d_mask,
            stride_ks, stride_vs, stride_rq, stride_re, seq_len, rel_extent, scaling,
            m_i, l_i, acc, HAS_VALID, False, False, FULL_D, RANK, BLOCK_M, BLOCK_N,
        )
    for kv_start in range(rel_kv_lo, kv_hi, BLOCK_N):
        m_i, l_i, acc = _fwd_step(
            q_tile, rel_state, k_base, v_base, rel_base, proj_ptr, valid_ptr, first_ptr,
            b, q_start, q_offs, q_mask, q_first, kv_start, d_offs, d_mask,
            stride_ks, stride_vs, stride_rq, stride_re, seq_len, rel_extent, scaling,
            m_i, l_i, acc, HAS_VALID, False, True, FULL_D, RANK, BLOCK_M, BLOCK_N,
        )

    has_valid = l_i > 0.0
    safe_l = tl.where(has_valid, l_i, 1.0)
    out_tile = tl.where(has_valid[:, None], acc / safe_l[:, None], 0.0)
    lse_tile = tl.where(has_valid, m_i + tl.log(safe_l), -float("inf"))

    tl.store(
        out_ptr + b * stride_ob + h_q * stride_oh + q_offs[:, None] * stride_os + d_offs[None, :],
        out_tile.to(out_ptr.dtype.element_ty),
        mask=q_mask[:, None] & d_mask[None, :],
    )
    tl.store(lse_ptr + (b * n_heads + h_q) * seq_len + q_offs, lse_tile, mask=q_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _compute_delta_kernel(
    out_ptr,
    dout_ptr,
    lse_ptr,
    dlse_ptr,
    delta_ptr,
    stride_ob,
    stride_oh,
    stride_os,
    stride_dob,
    stride_doh,
    stride_dos,
    seq_len,
    n_heads,
    HAS_DLSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // n_heads
    h_q = pid_bh - b * n_heads

    q_start = pid_m * BLOCK_M
    if q_start >= seq_len:
        return
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    mask = q_mask[:, None] & d_mask[None, :]

    out_tile = tl.load(
        out_ptr + b * stride_ob + h_q * stride_oh + q_offs[:, None] * stride_os + d_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dout_tile = tl.load(
        dout_ptr + b * stride_dob + h_q * stride_doh + q_offs[:, None] * stride_dos + d_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    lse_vec = tl.load(lse_ptr + (b * n_heads + h_q) * seq_len + q_offs, mask=q_mask, other=-float("inf"))
    has_lse = lse_vec > -float("inf")
    delta_vec = tl.sum(dout_tile * out_tile, axis=1)
    if HAS_DLSE:
        delta_vec = delta_vec - tl.load(dlse_ptr + (b * n_heads + h_q) * seq_len + q_offs, mask=q_mask, other=0.0)
    delta_vec = tl.where(has_lse, delta_vec, 0.0)
    tl.store(delta_ptr + (b * n_heads + h_q) * seq_len + q_offs, delta_vec, mask=q_mask)


@triton.jit
def _bwd_dq_step(
    q_tile,
    dout_tile,
    rel_state,
    k_base,
    v_base,
    rel_base,
    drel_base,
    proj_ptr,
    valid_ptr,
    b,
    q_start,
    q_offs,
    q_mask,
    q_first,
    kv_start,
    d_offs,
    d_mask,
    safe_lse,
    has_lse,
    delta_vec,
    stride_ks,
    stride_vs,
    stride_rq,
    stride_re,
    stride_drq,
    stride_dre,
    seq_len,
    rel_extent,
    scaling,
    dq_acc,
    dr_acc,
    HAS_VALID: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DREL: tl.constexpr,
    IS_INTERIOR: tl.constexpr,
    IN_REL: tl.constexpr,
    FULL_D: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    kv_offs = kv_start + tl.arange(0, BLOCK_N)
    if IS_INTERIOR:
        if FULL_D:
            k_tile = tl.load(k_base + kv_offs[:, None] * stride_ks + d_offs[None, :])
            v_tile = tl.load(v_base + kv_offs[:, None] * stride_vs + d_offs[None, :])
        else:
            k_tile = tl.load(
                k_base + kv_offs[:, None] * stride_ks + d_offs[None, :],
                mask=d_mask[None, :],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + kv_offs[:, None] * stride_vs + d_offs[None, :],
                mask=d_mask[None, :],
                other=0.0,
            )
        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee").to(tl.float32)
        if IN_REL:
            if proj_ptr is None:
                i = tl.arange(0, BLOCK_M)
                j = tl.arange(0, BLOCK_N)
                distance = q_start - kv_start + i[:, None] - j[None, :]
                rel_val = tl.load(
                    rel_base + (q_start + i)[:, None] * stride_rq + distance * stride_re,
                    mask=distance < rel_extent,
                    other=0.0,
                ).to(tl.float32)
            else:
                basis = _distance_weights(proj_ptr, rel_extent, q_start - kv_start, RANK, BLOCK_M, BLOCK_N)
                rel_val = _relative_tile_from_basis(rel_state, basis, BLOCK_M, BLOCK_N)
            scores = qk * scaling + rel_val
        else:
            scores = qk * scaling
        p = tl.where(has_lse[:, None], tl.exp(scores - safe_lse[:, None]), 0.0)
        dp = tl.dot(dout_tile, tl.trans(v_tile), input_precision="ieee").to(tl.float32)
        ds = p * (dp - delta_vec[:, None])
        if NEEDS_DQ:
            dq_acc = tl.dot(ds.to(k_tile.dtype), k_tile, dq_acc, input_precision="ieee")
        if NEEDS_DREL and IN_REL:
            if proj_ptr is not None:
                dr_acc += _relative_state_grad_from_basis(ds, basis, proj_ptr.dtype.element_ty, BLOCK_M, BLOCK_N)
            else:
                dist_drel = q_offs[:, None] - kv_offs[None, :]
                tl.store(
                    drel_base + q_offs[:, None] * stride_drq + dist_drel * stride_dre,
                    ds.to(drel_base.dtype.element_ty),
                    mask=dist_drel < rel_extent,
                )
        return dq_acc, dr_acc
    else:
        kv_mask = kv_offs < seq_len
        allow = (
            q_mask[:, None]
            & kv_mask[None, :]
            & (kv_offs[None, :] <= q_offs[:, None])
            & (kv_offs[None, :] >= q_first[:, None])
        )
        if HAS_VALID:
            v_kv = tl.load(valid_ptr + b * seq_len + kv_offs, mask=kv_mask, other=0) != 0
            allow = allow & v_kv[None, :]

        k_tile = tl.load(
            k_base + kv_offs[:, None] * stride_ks + d_offs[None, :],
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            v_base + kv_offs[:, None] * stride_vs + d_offs[None, :],
            mask=kv_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee").to(tl.float32)
        if IN_REL:
            in_rel_band = q_start < kv_start + BLOCK_N - 1 + rel_extent
            if proj_ptr is None:
                i = tl.arange(0, BLOCK_M)
                j = tl.arange(0, BLOCK_N)
                distance = q_start - kv_start + i[:, None] - j[None, :]
                rel_val = tl.load(
                    rel_base + (q_start + i)[:, None] * stride_rq + distance * stride_re,
                    mask=allow & (distance < rel_extent) & in_rel_band,
                    other=0.0,
                ).to(tl.float32)
                scores = qk * scaling + rel_val
            else:
                basis = _distance_weights(proj_ptr, rel_extent, q_start - kv_start, RANK, BLOCK_M, BLOCK_N)
                rel_val = _relative_tile_from_basis(rel_state, basis, BLOCK_M, BLOCK_N)
                scores = tl.where(in_rel_band, qk * scaling + rel_val, qk * scaling)
        else:
            scores = qk * scaling
        p = tl.where(allow & has_lse[:, None], tl.exp(scores - safe_lse[:, None]), 0.0)
        dp = tl.dot(dout_tile, tl.trans(v_tile), input_precision="ieee").to(tl.float32)
        ds = tl.where(allow, p * (dp - delta_vec[:, None]), 0.0)

        if NEEDS_DQ:
            dq_acc = tl.dot(ds.to(k_tile.dtype), k_tile, dq_acc, input_precision="ieee")
        if NEEDS_DREL and IN_REL:
            if proj_ptr is not None:
                if q_start < kv_start + BLOCK_N - 1 + rel_extent:
                    dr_acc += _relative_state_grad_from_basis(ds, basis, proj_ptr.dtype.element_ty, BLOCK_M, BLOCK_N)
            else:
                dist_drel = q_offs[:, None] - kv_offs[None, :]
                tl.store(
                    drel_base + q_offs[:, None] * stride_drq + dist_drel * stride_dre,
                    ds.to(drel_base.dtype.element_ty),
                    mask=allow & (dist_drel < rel_extent),
                )
        return dq_acc, dr_acc


@triton.jit(do_not_specialize=["seq_len", "rel_extent"])
def _rel_attn_bwd_dq_drel_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    proj_ptr,
    first_ptr,
    valid_ptr,
    lse_ptr,
    dout_ptr,
    delta_ptr,
    dq_ptr,
    drel_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_rb,
    stride_rh,
    stride_rq,
    stride_re,
    stride_dob,
    stride_doh,
    stride_dos,
    stride_dqb,
    stride_dqh,
    stride_dqs,
    stride_drb,
    stride_drh,
    stride_drq,
    stride_dre,
    seq_len,
    rel_extent,
    n_heads,
    gqa_group,
    scaling,
    HAS_VALID: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    NEEDS_DREL: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // n_heads
    h_q = pid_bh - b * n_heads
    h_kv = h_q // gqa_group

    q_start = pid_m * BLOCK_M
    if q_start >= seq_len:
        return
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    FULL_D: tl.constexpr = HEAD_DIM == BLOCK_D

    q_tile = tl.load(
        q_ptr + b * stride_qb + h_q * stride_qh + q_offs[:, None] * stride_qs + d_offs[None, :],
        mask=q_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    dout_tile = tl.load(
        dout_ptr + b * stride_dob + h_q * stride_doh + q_offs[:, None] * stride_dos + d_offs[None, :],
        mask=q_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    lse_vec = tl.load(lse_ptr + (b * n_heads + h_q) * seq_len + q_offs, mask=q_mask, other=-float("inf"))
    has_lse = lse_vec > -float("inf")
    safe_lse = tl.where(has_lse, lse_vec, 1.0e9)
    delta_vec = tl.load(delta_ptr + (b * n_heads + h_q) * seq_len + q_offs, mask=q_mask, other=0.0)

    q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)
    min_first = tl.load(first_ptr + b * seq_len + q_start).to(tl.int64)
    kv_lo = (min_first // BLOCK_N) * BLOCK_N
    kv_hi = tl.minimum(seq_len, q_start + BLOCK_M)

    k_base = k_ptr + b * stride_kb + h_kv * stride_kh
    v_base = v_ptr + b * stride_vb + h_kv * stride_vh
    rel_base = rel_ptr + b * stride_rb + h_q * stride_rh
    drel_base = drel_ptr + b * stride_drb + h_q * stride_drh
    if proj_ptr is not None:
        rel_state = _load_rel_state(
            rel_base, stride_rq, stride_re, q_start, q_mask, RANK, BLOCK_M, False
        )
    else:
        rel_state = None
    dq_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    dr_acc = tl.zeros((BLOCK_M, _RELATIVE_K), dtype=tl.float32)

    rel_kv_lo = tl.minimum(
        kv_hi,
        kv_lo + (tl.maximum(0, (q_start - rel_extent + 1) - kv_lo) // BLOCK_N) * BLOCK_N,
    )
    for kv_start in range(kv_lo, rel_kv_lo, BLOCK_N):
        dq_acc, dr_acc = _bwd_dq_step(
            q_tile, dout_tile, rel_state, k_base, v_base, rel_base, drel_base, proj_ptr, valid_ptr,
            b, q_start, q_offs, q_mask, q_first, kv_start, d_offs, d_mask,
            safe_lse, has_lse, delta_vec,
            stride_ks, stride_vs, stride_rq, stride_re, stride_drq, stride_dre,
            seq_len, rel_extent, scaling, dq_acc, dr_acc,
            HAS_VALID, NEEDS_DQ, NEEDS_DREL, False, False, FULL_D, RANK, BLOCK_M, BLOCK_N,
        )
    for kv_start in range(rel_kv_lo, kv_hi, BLOCK_N):
        dq_acc, dr_acc = _bwd_dq_step(
            q_tile, dout_tile, rel_state, k_base, v_base, rel_base, drel_base, proj_ptr, valid_ptr,
            b, q_start, q_offs, q_mask, q_first, kv_start, d_offs, d_mask,
            safe_lse, has_lse, delta_vec,
            stride_ks, stride_vs, stride_rq, stride_re, stride_drq, stride_dre,
            seq_len, rel_extent, scaling, dq_acc, dr_acc,
            HAS_VALID, NEEDS_DQ, NEEDS_DREL, False, True, FULL_D, RANK, BLOCK_M, BLOCK_N,
        )

    if NEEDS_DREL and proj_ptr is not None:
        r = tl.arange(0, _RELATIVE_K)
        tl.store(
            drel_base + q_offs[:, None] * stride_drq + r[None, :] * stride_dre,
            dr_acc.to(drel_ptr.dtype.element_ty),
            mask=q_mask[:, None] & (r[None, :] < RANK),
        )
    if NEEDS_DQ:
        tl.store(
            dq_ptr + b * stride_dqb + h_q * stride_dqh + q_offs[:, None] * stride_dqs + d_offs[None, :],
            (dq_acc * scaling).to(dq_ptr.dtype.element_ty),
            mask=q_mask[:, None] & d_mask[None, :],
        )


@triton.jit
def _dkv_q_head_step(
    k_tile,
    v_tile,
    q_base,
    rel_base,
    dout_base,
    lse_base,
    delta_base,
    proj_ptr,
    q_start,
    q_offs,
    q_mask,
    kv_start,
    d_offs,
    d_mask,
    allow,
    stride_qs,
    stride_rq,
    stride_re,
    stride_dos,
    rel_extent,
    scaling,
    dk_acc,
    dv_acc,
    NEEDS_DK: tl.constexpr,
    NEEDS_DV: tl.constexpr,
    IS_INTERIOR: tl.constexpr,
    IN_REL: tl.constexpr,
    FULL_D: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if IS_INTERIOR:
        if FULL_D:
            q_tile = tl.load(q_base + q_offs[:, None] * stride_qs + d_offs[None, :])
            dout_tile = tl.load(dout_base + q_offs[:, None] * stride_dos + d_offs[None, :])
        else:
            q_tile = tl.load(q_base + q_offs[:, None] * stride_qs + d_offs[None, :], mask=d_mask[None, :], other=0.0)
            dout_tile = tl.load(
                dout_base + q_offs[:, None] * stride_dos + d_offs[None, :], mask=d_mask[None, :], other=0.0
            )
        lse_vec = tl.load(lse_base + q_offs)
    else:
        qm_dm = q_mask[:, None] & d_mask[None, :]
        q_tile = tl.load(q_base + q_offs[:, None] * stride_qs + d_offs[None, :], mask=qm_dm, other=0.0)
        dout_tile = tl.load(dout_base + q_offs[:, None] * stride_dos + d_offs[None, :], mask=qm_dm, other=0.0)
        lse_vec = tl.load(lse_base + q_offs, mask=q_mask, other=-float("inf"))
    has_lse = lse_vec > -float("inf")
    safe_lse = tl.where(has_lse, lse_vec, 1.0e9)

    qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee").to(tl.float32)
    if IN_REL:
        scores = qk * scaling + _relative_tile(
            rel_base, proj_ptr, stride_rq, stride_re, rel_extent, q_start, kv_start, q_mask, allow,
            RANK, BLOCK_M, BLOCK_N, IS_INTERIOR,
        )
    else:
        scores = qk * scaling

    if IS_INTERIOR:
        p = tl.where(has_lse[:, None], tl.exp(scores - safe_lse[:, None]), 0.0)
    else:
        p = tl.where(allow & has_lse[:, None], tl.exp(scores - safe_lse[:, None]), 0.0)

    if NEEDS_DV:
        dv_acc = tl.dot(tl.trans(p.to(dout_tile.dtype)), dout_tile, dv_acc, input_precision="ieee")
    if NEEDS_DK:
        if IS_INTERIOR:
            delta_vec = tl.load(delta_base + q_offs)
        else:
            delta_vec = tl.load(delta_base + q_offs, mask=q_mask, other=0.0)
        dp = tl.dot(dout_tile, tl.trans(v_tile), input_precision="ieee").to(tl.float32)
        ds = p * (dp - delta_vec[:, None]) if IS_INTERIOR else tl.where(allow, p * (dp - delta_vec[:, None]), 0.0)
        dk_acc = tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, dk_acc, input_precision="ieee")
    return dk_acc, dv_acc


@triton.jit(do_not_specialize=["seq_len", "rel_extent", "sliding_window"])
def _rel_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    proj_ptr,
    first_ptr,
    last_ptr,
    valid_ptr,
    lse_ptr,
    dout_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_rb,
    stride_rh,
    stride_rq,
    stride_re,
    stride_dob,
    stride_doh,
    stride_dos,
    stride_dkb,
    stride_dkh,
    stride_dks,
    stride_dvb,
    stride_dvh,
    stride_dvs,
    seq_len,
    rel_extent,
    sliding_window,
    n_kv_heads,
    GQA_GROUP: tl.constexpr,
    scaling,
    HAS_VALID: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    NEEDS_DK: tl.constexpr,
    NEEDS_DV: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PARALLEL_GQA: tl.constexpr = False,
):
    pid_kv = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    n_heads = n_kv_heads * GQA_GROUP
    if PARALLEL_GQA:
        b = pid_bh // n_heads
        h_q_single = pid_bh - b * n_heads
        h_kv = h_q_single // GQA_GROUP
        h_out = h_q_single
    else:
        b = pid_bh // n_kv_heads
        h_kv = pid_bh - b * n_kv_heads
        h_q_single = 0
        h_out = h_kv

    kv_start = pid_kv * BLOCK_N
    if kv_start >= seq_len:
        return
    kv_offs = kv_start + tl.arange(0, BLOCK_N)
    kv_mask = kv_offs < seq_len
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    FULL_D: tl.constexpr = HEAD_DIM == BLOCK_D

    k_tile = tl.load(
        k_ptr + b * stride_kb + h_kv * stride_kh + kv_offs[:, None] * stride_ks + d_offs[None, :],
        mask=kv_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    v_tile = tl.load(
        v_ptr + b * stride_vb + h_kv * stride_vh + kv_offs[:, None] * stride_vs + d_offs[None, :],
        mask=kv_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    kv_valid = tl.load(valid_ptr + b * seq_len + kv_offs, mask=kv_mask, other=0) != 0 if HAS_VALID else kv_mask

    q_lo = (kv_start // BLOCK_M) * BLOCK_M
    kv_hi_idx = tl.minimum(seq_len - 1, kv_start + BLOCK_N - 1)
    max_last_q = tl.load(last_ptr + b * seq_len + kv_hi_idx).to(tl.int64)
    q_hi = tl.minimum(seq_len, max_last_q + 1)
    if HAS_WINDOW:
        q_hi = tl.minimum(q_hi, kv_start + BLOCK_N + sliding_window)
    q_rel_hi = tl.minimum(
        q_hi,
        q_lo + tl.cdiv(tl.maximum(0, (kv_start + BLOCK_N - 1 + rel_extent) - q_lo), BLOCK_M) * BLOCK_M,
    )

    dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    q_b_base = q_ptr + b * stride_qb
    rel_b_base = rel_ptr + b * stride_rb
    dout_b_base = dout_ptr + b * stride_dob
    lse_b_base = lse_ptr + b * n_heads * seq_len
    delta_b_base = delta_ptr + b * n_heads * seq_len

    if PARALLEL_GQA:
        q_base = q_b_base + h_q_single * stride_qh
        rel_base = rel_b_base + h_q_single * stride_rh
        dout_base = dout_b_base + h_q_single * stride_doh
        lse_base = lse_b_base + h_q_single * seq_len
        delta_base = delta_b_base + h_q_single * seq_len
        for q_start in range(q_lo, q_rel_hi, BLOCK_M):
            q_offs = q_start + tl.arange(0, BLOCK_M)
            q_mask = q_offs < seq_len
            q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)
            allow = (
                q_mask[:, None]
                & kv_valid[None, :]
                & (kv_offs[None, :] <= q_offs[:, None])
                & (kv_offs[None, :] >= q_first[:, None])
            )
            dk_acc, dv_acc = _dkv_q_head_step(
                k_tile, v_tile, q_base, rel_base, dout_base, lse_base, delta_base,
                proj_ptr, q_start, q_offs, q_mask, kv_start, d_offs, d_mask, allow,
                stride_qs, stride_rq, stride_re, stride_dos, rel_extent, scaling,
                dk_acc, dv_acc, NEEDS_DK, NEEDS_DV, False, True, FULL_D, RANK, BLOCK_M, BLOCK_N,
            )
        for q_start in range(q_rel_hi, q_hi, BLOCK_M):
            q_offs = q_start + tl.arange(0, BLOCK_M)
            q_mask = q_offs < seq_len
            q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)
            allow = (
                q_mask[:, None]
                & kv_valid[None, :]
                & (kv_offs[None, :] <= q_offs[:, None])
                & (kv_offs[None, :] >= q_first[:, None])
            )
            dk_acc, dv_acc = _dkv_q_head_step(
                k_tile, v_tile, q_base, rel_base, dout_base, lse_base, delta_base,
                proj_ptr, q_start, q_offs, q_mask, kv_start, d_offs, d_mask, allow,
                stride_qs, stride_rq, stride_re, stride_dos, rel_extent, scaling,
                dk_acc, dv_acc, NEEDS_DK, NEEDS_DV, False, False, FULL_D, RANK, BLOCK_M, BLOCK_N,
            )
    else:
        for gqa_idx in range(GQA_GROUP):
            h_q = h_kv * GQA_GROUP + gqa_idx
            q_base = q_b_base + h_q * stride_qh
            rel_base = rel_b_base + h_q * stride_rh
            dout_base = dout_b_base + h_q * stride_doh
            lse_base = lse_b_base + h_q * seq_len
            delta_base = delta_b_base + h_q * seq_len
            for q_start in range(q_lo, q_rel_hi, BLOCK_M):
                q_offs = q_start + tl.arange(0, BLOCK_M)
                q_mask = q_offs < seq_len
                q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)
                allow = (
                    q_mask[:, None]
                    & kv_valid[None, :]
                    & (kv_offs[None, :] <= q_offs[:, None])
                    & (kv_offs[None, :] >= q_first[:, None])
                )
                dk_acc, dv_acc = _dkv_q_head_step(
                    k_tile, v_tile, q_base, rel_base, dout_base, lse_base, delta_base,
                    proj_ptr, q_start, q_offs, q_mask, kv_start, d_offs, d_mask, allow,
                    stride_qs, stride_rq, stride_re, stride_dos, rel_extent, scaling,
                    dk_acc, dv_acc, NEEDS_DK, NEEDS_DV, False, True, FULL_D, RANK, BLOCK_M, BLOCK_N,
                )
            for q_start in range(q_rel_hi, q_hi, BLOCK_M):
                q_offs = q_start + tl.arange(0, BLOCK_M)
                q_mask = q_offs < seq_len
                q_first = tl.load(first_ptr + b * seq_len + q_offs, mask=q_mask, other=seq_len)
                allow = (
                    q_mask[:, None]
                    & kv_valid[None, :]
                    & (kv_offs[None, :] <= q_offs[:, None])
                    & (kv_offs[None, :] >= q_first[:, None])
                )
                dk_acc, dv_acc = _dkv_q_head_step(
                    k_tile, v_tile, q_base, rel_base, dout_base, lse_base, delta_base,
                    proj_ptr, q_start, q_offs, q_mask, kv_start, d_offs, d_mask, allow,
                    stride_qs, stride_rq, stride_re, stride_dos, rel_extent, scaling,
                    dk_acc, dv_acc, NEEDS_DK, NEEDS_DV, False, False, FULL_D, RANK, BLOCK_M, BLOCK_N,
                )

    if NEEDS_DK:
        tl.store(
            dk_ptr + b * stride_dkb + h_out * stride_dkh + kv_offs[:, None] * stride_dks + d_offs[None, :],
            (dk_acc * scaling).to(dk_ptr.dtype.element_ty),
            mask=kv_mask[:, None] & d_mask[None, :],
        )
    if NEEDS_DV:
        tl.store(
            dv_ptr + b * stride_dvb + h_out * stride_dvh + kv_offs[:, None] * stride_dvs + d_offs[None, :],
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=kv_mask[:, None] & d_mask[None, :],
        )


def compute_first_keys(
    position_ids: torch.Tensor, sliding_window: int | None, batch: int, length: int
) -> torch.Tensor:
    """``[batch, seq]`` int32 monotonically non-decreasing first allowed key index per query."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if sliding_window is not None:
        first = torch.maximum(first, index - (sliding_window - 1))
    return first.contiguous()


def compute_last_queries(position_ids: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32 monotonically non-decreasing last query index in each key's document."""
    if length <= 0:
        return torch.empty((batch, 0), device=position_ids.device, dtype=torch.int32)
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    next_starts = torch.full((batch, length), length, device=position_ids.device, dtype=torch.int32)
    if length > 1:
        is_next_doc = position_ids.expand(batch, -1)[:, 1:] == 0
        next_starts[:, :-1] = torch.where(is_next_doc, index[1:], length)
    last = torch.cummin(next_starts.flip(-1), dim=-1).values.flip(-1) - 1
    return last.contiguous()


def _prepare_rel_attn_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, valid_kv: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    valid_u8 = (
        valid_kv.bool().to(torch.uint8).expand(query.shape[0], -1).contiguous()
        if valid_kv is not None
        else torch.empty((1,), device=query.device, dtype=torch.uint8)
    )
    return (*(t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value)), valid_u8)


def _run_rel_attn_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    first_keys: torch.Tensor,
    valid_kv: torch.Tensor | None,
    scaling: float,
    proj: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    batch, n_heads, seq_len, head_dim = query.shape
    n_kv_heads = key.shape[1]
    gqa_group = n_heads // n_kv_heads
    rank = 0 if proj is None else proj.shape[0]
    rel_extent = relative.shape[-1] if proj is None else proj.shape[1]
    out = torch.empty((batch, n_heads, seq_len, head_dim), device=query.device, dtype=query.dtype)
    lse = torch.empty((batch, n_heads, seq_len), device=query.device, dtype=torch.float32)

    has_valid = valid_kv is not None
    if valid_kv is None:
        valid_u8 = torch.empty((1,), device=query.device, dtype=torch.uint8)
    else:
        if valid_kv.shape not in ((batch, seq_len), (1, seq_len)):
            raise ValueError(f"Expected a padding mask broadcastable to {(batch, seq_len)}, got {valid_kv.shape}")
        valid_u8 = valid_kv.bool().to(torch.uint8).expand(batch, -1).contiguous()
    block_d = max(16, triton.next_power_of_2(head_dim))

    if seq_len > 0 and batch > 0:
        fwd_bm = _FWD_BM
        fwd_stages = 2
        fwd_warps = 4 if (query.is_cuda and block_d <= 128 and _optin_smem_bytes(query.device) >= 110000) else 8
        grid = (triton.cdiv(seq_len, fwd_bm), batch * n_heads)
        _rel_attn_fwd_kernel[grid](
            query,
            key,
            value,
            relative,
            proj,
            first_keys,
            valid_u8,
            out,
            lse,
            *query.stride()[:3],
            *key.stride()[:3],
            *value.stride()[:3],
            *relative.stride(),
            *out.stride()[:3],
            seq_len,
            rel_extent,
            n_heads,
            gqa_group,
            float(scaling),
            HAS_VALID=has_valid,
            RANK=rank,
            BLOCK_M=fwd_bm,
            BLOCK_N=_FWD_BN,
            BLOCK_D=block_d,
            HEAD_DIM=head_dim,
            num_warps=fwd_warps,
            num_stages=fwd_stages,
        )
    return query, key, value, valid_u8, out, lse, has_valid


def _run_rel_attn_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    first_keys: torch.Tensor,
    last_queries: torch.Tensor,
    valid_u8: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    grad_lse: torch.Tensor | None,
    *,
    has_valid: bool,
    scaling: float,
    sliding_window: int | None,
    proj: torch.Tensor | None = None,
    need_q: bool,
    need_k: bool,
    need_v: bool,
    need_rel: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    batch, n_heads, seq_len, head_dim = query.shape
    n_kv_heads = key.shape[1]
    gqa_group = n_heads // n_kv_heads
    rank = 0 if proj is None else proj.shape[0]
    rel_extent = relative.shape[-1] if proj is None else proj.shape[1]

    dout = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    has_dlse = grad_lse is not None
    dlse_c = grad_lse.contiguous().float() if has_dlse else lse.new_empty((1,))

    dq = torch.empty_like(query) if need_q else query.new_empty((1,))
    dk = torch.empty_like(key) if need_k else key.new_empty((1,))
    dv = torch.empty_like(value) if need_v else value.new_empty((1,))
    if need_rel:
        drel = torch.empty_like(relative) if proj is not None else torch.zeros_like(relative)
    else:
        drel = relative.new_empty((1,))

    if batch > 0 and seq_len > 0:
        block_d = max(16, triton.next_power_of_2(head_dim))
        need_delta = need_q or need_rel or need_k
        if need_delta:
            delta_buf = torch.empty((batch, n_heads, seq_len), device=query.device, dtype=torch.float32)
            _compute_delta_kernel[(triton.cdiv(seq_len, _BWD_DELTA_BM), batch * n_heads)](
                out,
                dout,
                lse,
                dlse_c,
                delta_buf,
                *out.stride()[:3],
                *dout.stride()[:3],
                seq_len,
                n_heads,
                HAS_DLSE=has_dlse,
                BLOCK_M=_BWD_DELTA_BM,
                BLOCK_D=block_d,
                HEAD_DIM=head_dim,
                num_warps=4,
                num_stages=1,
            )
        else:
            delta_buf = lse.new_empty((1,))

        if need_q or need_rel:
            grid_q = (triton.cdiv(seq_len, _BWD_DQ_BM), batch * n_heads)
            _rel_attn_bwd_dq_drel_kernel[grid_q](
                query,
                key,
                value,
                relative,
                proj,
                first_keys,
                valid_u8,
                lse,
                dout,
                delta_buf,
                dq,
                drel,
                *query.stride()[:3],
                *key.stride()[:3],
                *value.stride()[:3],
                *relative.stride(),
                *dout.stride()[:3],
                *(dq.stride()[:3] if need_q else (0, 0, 0)),
                *(drel.stride() if need_rel else (0, 0, 0, 0)),
                seq_len,
                rel_extent,
                n_heads,
                gqa_group,
                scaling,
                HAS_VALID=has_valid,
                NEEDS_DQ=need_q,
                NEEDS_DREL=need_rel,
                RANK=rank,
                BLOCK_M=_BWD_DQ_BM,
                BLOCK_N=_BWD_DQ_BN,
                BLOCK_D=block_d,
                HEAD_DIM=head_dim,
                num_warps=4,
                num_stages=1,
            )

        if need_k or need_v:
            has_win = sliding_window is not None
            win = int(sliding_window) if has_win else 0
            par_gqa = gqa_group > 1
            dkv_bm, dkv_bn, dkv_warps, dkv_stages = _dkv_tile_cfg()
            if par_gqa:
                dk_work = (
                    torch.empty((batch, n_kv_heads, gqa_group, seq_len, head_dim), device=key.device, dtype=torch.float32)
                    if need_k
                    else key.new_empty((1,))
                )
                dv_work = (
                    torch.empty((batch, n_kv_heads, gqa_group, seq_len, head_dim), device=value.device, dtype=torch.float32)
                    if need_v
                    else value.new_empty((1,))
                )
                dk_arg = dk_work.view(batch, n_heads, seq_len, head_dim) if need_k else dk_work
                dv_arg = dv_work.view(batch, n_heads, seq_len, head_dim) if need_v else dv_work
                grid_kv = (triton.cdiv(seq_len, dkv_bn), batch * n_heads)
            else:
                dk_arg = dk
                dv_arg = dv
                grid_kv = (triton.cdiv(seq_len, dkv_bn), batch * n_kv_heads)
            _rel_attn_bwd_dkv_kernel[grid_kv](
                query,
                key,
                value,
                relative,
                proj,
                first_keys,
                last_queries,
                valid_u8,
                lse,
                dout,
                delta_buf,
                dk_arg,
                dv_arg,
                *query.stride()[:3],
                *key.stride()[:3],
                *value.stride()[:3],
                *relative.stride(),
                *dout.stride()[:3],
                *(dk_arg.stride()[:3] if need_k else (0, 0, 0)),
                *(dv_arg.stride()[:3] if need_v else (0, 0, 0)),
                seq_len,
                rel_extent,
                win,
                n_kv_heads,
                GQA_GROUP=gqa_group,
                scaling=scaling,
                HAS_VALID=has_valid,
                HAS_WINDOW=has_win,
                NEEDS_DK=need_k,
                NEEDS_DV=need_v,
                RANK=rank,
                BLOCK_M=dkv_bm,
                BLOCK_N=dkv_bn,
                BLOCK_D=block_d,
                HEAD_DIM=head_dim,
                PARALLEL_GQA=par_gqa,
                num_warps=dkv_warps,
                num_stages=dkv_stages,
            )
            if par_gqa:
                if need_k:
                    dk = dk_work.sum(dim=2).to(key.dtype)
                if need_v:
                    dv = dv_work.sum(dim=2).to(value.dtype)

    return (
        dq if need_q else None,
        dk if need_k else None,
        dv if need_v else None,
        drel if need_rel else None,
    )


class _RelativeLogitAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        first_keys: torch.Tensor,
        last_queries: torch.Tensor,
        valid_kv: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query, key, value, valid_u8, out, lse, has_valid = _run_rel_attn_fwd(
            query, key, value, position_bias, first_keys, valid_kv, scaling
        )
        ctx.save_for_backward(query, key, value, position_bias, first_keys, last_queries, valid_u8, out, lse)
        ctx.has_valid = has_valid
        ctx.scaling = float(scaling)
        ctx.sliding_window = sliding_window
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
        query, key, value, position_bias, first_keys, last_queries, valid_u8, out, lse = ctx.saved_tensors
        need_q, need_k, need_v, need_rel = ctx.needs_input_grad[:4]
        if not (need_q or need_k or need_v or need_rel):
            return None, None, None, None, None, None, None, None, None
        dq, dk, dv, drel = _run_rel_attn_bwd(
            query,
            key,
            value,
            position_bias,
            first_keys,
            last_queries,
            valid_u8,
            out,
            lse,
            grad_out,
            grad_lse,
            has_valid=ctx.has_valid,
            scaling=ctx.scaling,
            sliding_window=ctx.sliding_window,
            need_q=need_q,
            need_k=need_k,
            need_v=need_v,
            need_rel=need_rel,
        )
        return dq, dk, dv, drel, None, None, None, None, None


def can_tile_relative_projection(rank: int) -> bool:
    """Whether one tensor-core reduction tile holds the relative state."""
    return 0 < rank <= _RELATIVE_K.value


class _RelativeLogitAttentionFactorizedFunction(torch.autograd.Function):
    """Stores compact ``[B, Q, H, d_rel]`` states and ``[d_rel, extent]`` proj instead of ``[B, H, Q, extent]``."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_states: torch.Tensor,
        rel_proj: torch.Tensor,
        first_keys: torch.Tensor,
        last_queries: torch.Tensor,
        valid_kv: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
        saved: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proj = rel_proj if rel_proj.dtype == rel_states.dtype else rel_proj.to(rel_states.dtype)
        # Keep the original matmul if autocast would choose a different projection dtype.
        device = rel_states.device.type
        ctx.tiled = (
            not rel_proj.requires_grad
            and can_tile_relative_projection(proj.shape[0])
            and (not torch.is_autocast_enabled(device) or rel_states.dtype == torch.get_autocast_dtype(device))
        )
        if saved is None:
            relative = rel_states if ctx.tiled else rel_states @ proj
            query, key, value, valid_u8, out, lse, has_valid = _run_rel_attn_fwd(
                query, key, value, relative.transpose(1, 2), first_keys, valid_kv, scaling,
                proj.contiguous() if ctx.tiled else None,
            )
        else:
            out, lse = saved
            if out.shape != query.shape or out.dtype != query.dtype or out.device != query.device:
                raise RuntimeError("The replayed query does not match this checkpoint's attention output.")
            if valid_kv is not None and valid_kv.shape not in ((query.shape[0], query.shape[2]), (1, query.shape[2])):
                raise ValueError(
                    f"Expected a padding mask broadcastable to {(query.shape[0], query.shape[2])}, got {valid_kv.shape}"
                )
            query, key, value, valid_u8 = _prepare_rel_attn_inputs(query, key, value, valid_kv)
            has_valid = valid_kv is not None
        ctx.save_for_backward(query, key, value, rel_states, rel_proj, first_keys, last_queries, valid_u8, out, lse)
        ctx.has_valid = has_valid
        ctx.scaling = float(scaling)
        ctx.sliding_window = sliding_window
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
        query, key, value, rel_states, rel_proj, first_keys, last_queries, valid_u8, out, lse = ctx.saved_tensors
        need_q, need_k, need_v, need_rel_states, need_rel_proj = ctx.needs_input_grad[:5]
        if not (need_q or need_k or need_v or need_rel_states or need_rel_proj):
            return (None,) * 11

        proj = rel_proj if rel_proj.dtype == rel_states.dtype else rel_proj.to(rel_states.dtype)
        relative = rel_states if ctx.tiled else rel_states @ proj
        need_rel = need_rel_states or need_rel_proj
        dq, dk, dv, drel = _run_rel_attn_bwd(
            query,
            key,
            value,
            relative.transpose(1, 2),
            first_keys,
            last_queries,
            valid_u8,
            out,
            lse,
            grad_out,
            grad_lse,
            proj=proj.contiguous() if ctx.tiled else None,
            has_valid=ctx.has_valid,
            scaling=ctx.scaling,
            sliding_window=ctx.sliding_window,
            need_q=need_q,
            need_k=need_k,
            need_v=need_v,
            need_rel=need_rel,
        )
        del relative
        d_rel_states = None
        d_rel_proj = None
        if need_rel and drel is not None:
            drel_bqhe = drel.transpose(1, 2).to(proj.dtype)
            if ctx.tiled:
                d_rel_states = drel_bqhe
            elif need_rel_states:
                d_rel_states = torch.matmul(drel_bqhe, proj.t()).to(rel_states.dtype)
            if need_rel_proj:
                d_rel = rel_states.shape[-1]
                extent = rel_proj.shape[-1]
                d_rel_proj = torch.matmul(
                    rel_states.reshape(-1, d_rel).t(), drel_bqhe.reshape(-1, extent)
                ).to(rel_proj.dtype)
        return dq, dk, dv, d_rel_states, d_rel_proj, None, None, None, None, None, None


def relative_logit_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None = None,
    first_keys: torch.Tensor | None = None,
    last_queries: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal/sliding/document-isolated attention with compact relative bias ``[B, H, Q, rel_extent]``."""
    batch, _, seq_len, _ = query.shape
    if first_keys is None:
        first_keys = compute_first_keys(position_ids, sliding_window, batch, seq_len)
    if last_queries is None:
        last_queries = compute_last_queries(position_ids, batch, seq_len)
    return _RelativeLogitAttentionFunction.apply(
        query, key, value, position_bias, first_keys, last_queries, attention_mask, float(scaling), sliding_window
    )


def relative_logit_attention_factorized(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None = None,
    first_keys: torch.Tensor | None = None,
    last_queries: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tile a frozen small projection, keeping only ``[B, Q, H, d_rel]`` states for backward."""
    batch, heads, seq_len, _ = query.shape
    if rel_proj.ndim != 2 or rel_states.shape != (batch, seq_len, heads, rel_proj.shape[0]):
        raise ValueError(
            f"Expected relative states [B, Q, H, R] and projection [R, E] for query {query.shape}, "
            f"got {rel_states.shape} and {rel_proj.shape}"
        )
    if rel_states.device != query.device or rel_proj.device != query.device:
        raise ValueError("Relative states and projection must be on the query device")
    if first_keys is None:
        first_keys = compute_first_keys(position_ids, sliding_window, batch, seq_len)
    if last_queries is None:
        last_queries = compute_last_queries(position_ids, batch, seq_len)
    args = (
        query,
        key,
        value,
        rel_states,
        rel_proj,
        first_keys,
        last_queries,
        attention_mask,
        float(scaling),
        sliding_window,
    )
    visit = _attention_visit.get()
    operation = _RelativeLogitAttentionFactorizedFunction.apply
    return operation(*args, None) if visit is None else visit.run(operation, *args)
