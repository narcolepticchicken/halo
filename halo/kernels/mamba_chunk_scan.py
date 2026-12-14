"""IEEE fp32 Mamba-2 SSD chunk scan. Heads in a group share intra-chunk ``C @ B^T`` scores.
Forward and backward accept strided inputs and use no atomics."""

from __future__ import annotations

import contextlib
import weakref

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.env import nemotron_scan_bwd_precision

_MAX_SUB_TILE = 32
_MAX_HEAD_TILE = 64
_MAX_STATE_TILE = 64
_STATE_PASS_BLOCK = 256
_DG_SPLIT_CHUNK_THRESHOLD = 32
_MAX_Q_SPLITS = 4
MAX_SCAN_AUX_BYTES = 32 * 1024**2
_INT32_MAX = torch.iinfo(torch.int32).max
# Only the two-chunk case needs warming. The head split and batch/chunk count are runtime arguments.
_WARM_SHAPES = ((2, True), (2, False))

_warmed_keys: set[tuple] = set()
_seq_idx_memo: tuple[weakref.ReferenceType[torch.Tensor], int, tuple[int, int], torch.device, torch.Tensor] | None = (
    None
)


def _tile_size(width: int, cap: int) -> int:
    return min(cap, max(16, triton.next_power_of_2(width)))


def _scan_partials(device: torch.device, rows: int, parts: int, width: int) -> torch.Tensor:
    """Three fp32 planes with 16-byte-aligned starts, including after summing the head tiles."""
    if width % 4:
        rows = (rows + 3) // 4 * 4
    return torch.empty((3, rows, parts, width), device=device, dtype=torch.float32)


def _prepare_4d(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Keep a zero-copy ``split()`` view when each ``(b, t)`` slice is already contiguous over ``(K, D)``."""
    if x.stride(3) == 1 and x.stride(2) == x.shape[3]:
        return x, x.stride(0), x.stride(1)
    xc = x.contiguous()
    return xc, xc.stride(0), xc.stride(1)


def _prepare_3d(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Keep a zero-copy ``split()`` view when each ``(b, t)`` slice is already unit-strided over heads."""
    if x.stride(2) == 1:
        return x, x.stride(0), x.stride(1)
    xc = x.contiguous()
    return xc, xc.stride(0), xc.stride(1)


def mark_canonical_seq_idx(seq_idx: torch.Tensor) -> torch.Tensor:
    """Register a caller-constructed ``[batch, length]`` non-negative monotonic int32 ``seq_idx`` so
    :func:`_prepare_seq_idx` skips synchronous host range checks and canonicalization."""
    global _seq_idx_memo
    if seq_idx.ndim == 2 and seq_idx.dtype == torch.int32 and seq_idx.is_contiguous() and not seq_idx.is_inference():
        with contextlib.suppress(TypeError, RuntimeError):
            _seq_idx_memo = (weakref.ref(seq_idx), seq_idx._version, tuple(seq_idx.shape), seq_idx.device, seq_idx)
    return seq_idx


def _prepare_seq_idx(
    seq_idx: torch.Tensor | None, batch: int, length: int, device: torch.device
) -> tuple[torch.Tensor, int, bool]:
    """Validate ``[batch, length]`` non-negative int32-bounded document indices and canonicalize contiguous runs to
    monotonically non-decreasing ``0, 1, ...`` indices with unit sequence stride so non-monotonic or multi-document
    chunks never alias ``seq_start == seq_end``."""
    global _seq_idx_memo
    if seq_idx is None:
        return torch.empty((0,), device=device, dtype=torch.int32), 0, False
    if seq_idx.shape != (batch, length) or seq_idx.dtype.is_floating_point or seq_idx.dtype == torch.bool:
        raise ValueError(
            f"seq_idx must be an integer [batch, sequence] = {(batch, length)} tensor of document indices, got "
            f"{seq_idx.dtype} {tuple(seq_idx.shape)}"
        )
    if length > _INT32_MAX:
        raise ValueError(f"seq_idx sequence length {length} exceeds int32 bound {_INT32_MAX}")
    if batch == 0 or length == 0:
        return torch.empty((batch, length), device=device, dtype=torch.int32), 0, False

    memo = _seq_idx_memo
    is_inf = seq_idx.is_inference()
    ver = None if is_inf else seq_idx._version
    if (
        not is_inf
        and memo is not None
        and memo[0]() is seq_idx
        and memo[1] == ver
        and memo[2] == (batch, length)
        and memo[3] == device
    ):
        cached = memo[4]
        return cached, cached.stride(0), True

    s_raw = seq_idx if seq_idx.device == device else seq_idx.to(device=device)
    min_val = int(s_raw.amin().item())
    max_val = int(s_raw.amax().item())
    if min_val < 0 or max_val > _INT32_MAX:
        raise ValueError(
            f"seq_idx document indices must lie in [0, {_INT32_MAX}] for int32 scan kernels, got range "
            f"[{min_val}, {max_val}]"
        )
    s = torch.zeros((batch, length), device=device, dtype=torch.int32)
    if length > 1:
        torch.cumsum((s_raw[:, 1:] != s_raw[:, :-1]).to(dtype=torch.int32), dim=1, out=s[:, 1:])
    if not is_inf:
        with contextlib.suppress(TypeError, RuntimeError):
            _seq_idx_memo = (weakref.ref(seq_idx), ver, (batch, length), device, s)
    return s, s.stride(0), True


@triton.jit
def _unpack_lower_tri(tile_idx):
    """Map ``0 <= tile_idx < num_sub*(num_sub+1)//2`` to ``(m_sub, s_sub)`` with ``m_sub >= s_sub >= 0``."""
    m_sub = libdevice.floor((libdevice.sqrt((8 * tile_idx + 1).to(tl.float32)) - 1.0) * 0.5).to(tl.int32)
    s_sub = tile_idx - (m_sub * (m_sub + 1)) // 2
    return m_sub, s_sub


@triton.jit
def _segsum_exp_diag_tile(
    a_base_ptr,
    seq_idx_ptr,
    b,
    c,
    T,
    sSeq_b,
    m_sub,
    chunk_size,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
):
    """Diagonal block (``m_sub == s_sub``) of ``exp(sum_{k=s+1..m} a_k)``, summed without subtraction,
    zeroing cross-document pairs when ``HAS_SEQ_IDX`` is set."""
    offs = tl.arange(0, BLOCK_SUB)
    idx = m_sub * BLOCK_SUB + offs
    in_chunk = idx < chunk_size
    a_m = tl.load(a_base_ptr + idx, mask=in_chunk, other=0.0)
    seg_diag = tl.where(offs[:, None] > offs[None, :], a_m[:, None], 0.0)
    seg_diag = tl.cumsum(seg_diag, axis=0)
    causal = (offs[:, None] >= offs[None, :]) & in_chunk[:, None] & in_chunk[None, :]
    if HAS_SEQ_IDX:
        t_idx = (c * chunk_size + idx).to(tl.int64)
        valid = in_chunk & (t_idx < T)
        seq_m = tl.load(seq_idx_ptr + b * sSeq_b + t_idx, mask=valid, other=0)
        causal = causal & valid[:, None] & valid[None, :] & (seq_m[:, None] == seq_m[None, :])
    return tl.where(causal, libdevice.exp(tl.where(causal, seg_diag, 0.0)), 0.0)


@triton.jit
def _segsum_exp_off_factors(
    a_base_ptr,
    seq_idx_ptr,
    b,
    c,
    T,
    sSeq_b,
    m_sub,
    s_sub,
    chunk_size,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
):
    """Rank-1 factors ``(exp_pref, exp_suff)`` of ``exp(sum_{k=s+1..m} a_k)`` for ``m_sub > s_sub`` (64 ``exp`` calls
    instead of ``BLOCK_SUB * BLOCK_SUB``). Under ``HAS_SEQ_IDX``, pairs share a document iff ``m`` sits in ``m_sub``'s
    first document, ``s`` sits in ``s_sub``'s last document, and both equal the bridging document."""
    offs = tl.arange(0, BLOCK_SUB)
    m_idx = m_sub * BLOCK_SUB + offs
    s_idx = s_sub * BLOCK_SUB + offs
    in_m = m_idx < chunk_size
    in_s = s_idx < chunk_size
    if HAS_SEQ_IDX:
        t_m = (c * chunk_size + m_idx).to(tl.int64)
        t_s = (c * chunk_size + s_idx).to(tl.int64)
        valid_m = in_m & (t_m < T)
        valid_s = in_s & (t_s < T)
        t_m_start = (c * chunk_size + m_sub * BLOCK_SUB).to(tl.int64)
        s_end_idx = tl.minimum((s_sub + 1) * BLOCK_SUB, chunk_size) - 1
        t_s_end = (c * chunk_size + s_end_idx).to(tl.int64)
        valid_bridge = (m_sub * BLOCK_SUB < chunk_size) & (t_m_start < T) & (t_s_end < T)
        seq_m_start = tl.load(seq_idx_ptr + b * sSeq_b + t_m_start, mask=valid_bridge, other=0)
        seq_s_end = tl.load(seq_idx_ptr + b * sSeq_b + t_s_end, mask=valid_bridge, other=1)
        same_bridge = valid_bridge & (seq_m_start == seq_s_end)

        seq_m = tl.load(seq_idx_ptr + b * sSeq_b + t_m, mask=valid_m, other=0)
        seq_s = tl.load(seq_idx_ptr + b * sSeq_b + t_s, mask=valid_s, other=0)
        keep_m = valid_m & same_bridge & (seq_m == seq_m_start)
        keep_s = valid_s & same_bridge & (seq_s == seq_s_end)

        a_m = tl.load(a_base_ptr + m_idx, mask=keep_m, other=0.0)
        prefix_m = tl.cumsum(a_m, axis=0)

        s_next_idx = s_idx + 1
        t_s_next = (c * chunk_size + s_next_idx).to(tl.int64)
        valid_s_next = (offs < (BLOCK_SUB - 1)) & (s_next_idx < chunk_size) & (t_s_next < T)
        seq_s_next = tl.load(seq_idx_ptr + b * sSeq_b + t_s_next, mask=valid_s_next, other=0)
        keep_s_next = valid_s_next & same_bridge & (seq_s_next == seq_s_end)
        a_s_next = tl.load(a_base_ptr + s_next_idx, mask=keep_s_next, other=0.0)
        suffix_s = tl.cumsum(a_s_next, axis=0, reverse=True)

        mid_sum = tl.zeros((), dtype=tl.float32)
        for mid in range(s_sub + 1, m_sub):
            mid_idx = mid * BLOCK_SUB + offs
            a_mid = tl.load(a_base_ptr + mid_idx, mask=(mid_idx < chunk_size) & same_bridge, other=0.0)
            mid_sum += tl.sum(a_mid, axis=0)
        exp_pref = tl.where(keep_m, libdevice.exp(prefix_m), 0.0)
        exp_suff = tl.where(keep_s, libdevice.exp(mid_sum + suffix_s), 0.0)
        return exp_pref, exp_suff
    else:
        a_m = tl.load(a_base_ptr + m_idx, mask=in_m, other=0.0)
        prefix_m = tl.cumsum(a_m, axis=0)
        s_next_idx = s_idx + 1
        valid_s_next = (offs < (BLOCK_SUB - 1)) & (s_next_idx < chunk_size)
        a_s_next = tl.load(a_base_ptr + s_next_idx, mask=valid_s_next, other=0.0)
        suffix_s = tl.cumsum(a_s_next, axis=0, reverse=True)
        mid_sum = tl.zeros((), dtype=tl.float32)
        for mid in range(s_sub + 1, m_sub):
            mid_idx = mid * BLOCK_SUB + offs
            a_mid = tl.load(a_base_ptr + mid_idx, mask=mid_idx < chunk_size, other=0.0)
            mid_sum += tl.sum(a_mid, axis=0)
        exp_pref = tl.where(in_m, libdevice.exp(prefix_m), 0.0)
        exp_suff = tl.where(in_s, libdevice.exp(mid_sum + suffix_s), 0.0)
        return exp_pref, exp_suff


@triton.jit(do_not_specialize=["T", "C", "stride_dt_b", "stride_dt_t", "stride_seq_b"])
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    a_out_ptr,
    dA_cs_ptr,
    T,
    C,
    H,
    chunk_size,
    stride_dt_b,
    stride_dt_t,
    stride_seq_b,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    L_PAD: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // C
    c = bc % C
    offs_l = tl.arange(0, L_PAD)
    t = (c * chunk_size + offs_l).to(tl.int64)
    in_chunk = offs_l < chunk_size
    valid = in_chunk & (t < T)

    dt_elem_ty = dt_ptr.dtype.element_ty
    dt_off = b * stride_dt_b.to(tl.int64) + t * stride_dt_t.to(tl.int64) + h
    dt_val = tl.load(dt_ptr + dt_off, mask=valid, other=0.0)
    bias_val = tl.load(dt_bias_ptr + h).to(dt_elem_ty)
    u_typed = dt_val + bias_val
    u = u_typed.to(tl.float32)
    if DT_SOFTPLUS:  # noqa: SIM108  tl.constexpr branch in a @triton.jit kernel; keep explicit for codegen
        s_typed = tl.where(u > 20.0, u, libdevice.log1p(libdevice.exp(u))).to(dt_elem_ty)
    else:
        s_typed = u_typed
    s_f = s_typed.to(tl.float32)
    clamped = tl.minimum(tl.maximum(s_f, dt_min), dt_max).to(dt_elem_ty).to(tl.float32)
    dt_final = tl.where(valid, clamped, 0.0)

    A_h = tl.load(A_ptr + h).to(tl.float32)
    a = A_h * dt_final

    if HAS_SEQ_IDX:
        sSeq_b = stride_seq_b.to(tl.int64)
        t_start = (c * chunk_size).to(tl.int64)
        t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
        seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
        seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
        seq_l = tl.load(seq_idx_ptr + b * sSeq_b + t, mask=valid, other=0)
        is_start = valid & (seq_l == seq_start)
        is_end = valid & (seq_l == seq_end)
        dA_cs_start = tl.cumsum(tl.where(is_start, a, 0.0), axis=0)
        dA_cs_end = tl.cumsum(tl.where(is_end, a, 0.0), axis=0)
        dA_cs = tl.where(is_start, dA_cs_start, dA_cs_end)
    else:
        dA_cs = tl.cumsum(a, axis=0)

    chunk_base = (bc * H + h) * chunk_size + offs_l
    tl.store(dt_out_ptr + chunk_base, dt_final, mask=in_chunk)
    tl.store(a_out_ptr + chunk_base, a, mask=in_chunk)
    tl.store(dA_cs_ptr + chunk_base, dA_cs, mask=in_chunk)


@triton.jit(do_not_specialize=["T", "C", "stride_B_b", "stride_B_t", "stride_C_b", "stride_C_t"])
def _chunk_cb_fwd_kernel(
    B_ptr,
    C_ptr,
    CB_ptr,
    T,
    C,
    G,
    N,
    chunk_size,
    L_ROUND,
    stride_B_b,
    stride_B_t,
    stride_C_b,
    stride_C_t,
    BLOCK_SUB: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per-group lower-triangular ``C @ B^T`` tiles, computed once per group ``g`` instead of once per head ``h``."""
    tile_idx = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // C
    c = bc % C

    m_sub, s_sub = _unpack_lower_tri(tile_idx)
    if c * chunk_size + m_sub * BLOCK_SUB >= T:
        return
    offs_sub = tl.arange(0, BLOCK_SUB)
    offs_m = m_sub * BLOCK_SUB + offs_sub
    offs_s = s_sub * BLOCK_SUB + offs_sub
    t_m = (c * chunk_size + offs_m).to(tl.int64)
    t_s = (c * chunk_size + offs_s).to(tl.int64)
    valid_m = (offs_m < chunk_size) & (t_m < T)
    valid_s = (offs_s < chunk_size) & (t_s < T)

    sB_b = stride_B_b.to(tl.int64)
    sB_t = stride_B_t.to(tl.int64)
    sC_b = stride_C_b.to(tl.int64)
    sC_t = stride_C_t.to(tl.int64)

    acc = tl.zeros((BLOCK_SUB, BLOCK_SUB), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        c_ptrs = C_ptr + b * sC_b + t_m[:, None] * sC_t + g * N + offs_n[None, :]
        b_ptrs = B_ptr + b * sB_b + t_s[:, None] * sB_t + g * N + offs_n[None, :]
        C_m = tl.load(c_ptrs, mask=valid_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        B_s = tl.load(b_ptrs, mask=valid_s[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(C_m, tl.trans(B_s), acc, input_precision="ieee")

    cb_ptrs = CB_ptr + ((bc * G + g) * L_ROUND + offs_m[:, None]) * L_ROUND + offs_s[None, :]
    tl.store(cb_ptrs, acc)


@triton.jit(
    do_not_specialize=["T", "C", "C_active", "stride_u_b", "stride_u_t", "stride_B_b", "stride_B_t", "stride_seq_b"]
)
def _chunk_state_fwd_kernel(
    u_ptr,
    B_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    T,
    C,
    C_active,
    H,
    G,
    P,
    N,
    chunk_size,
    stride_u_b,
    stride_u_t,
    stride_B_b,
    stride_B_t,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_pn = tl.program_id(0)
    pid_bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn % num_n

    b = pid_bc // C_active
    c = pid_bc % C_active
    bc = b * C + c
    g = h // (H // G)

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < P
    mask_n = offs_n < N

    su_b = stride_u_b.to(tl.int64)
    su_t = stride_u_t.to(tl.int64)
    sB_b = stride_B_b.to(tl.int64)
    sB_t = stride_B_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    chunk_head = (bc * H + h) * chunk_size
    dA_last = tl.load(dA_cs_ptr + chunk_head + (chunk_size - 1))
    if HAS_SEQ_IDX:
        t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
        seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

    for l_start in range(0, tl.minimum(chunk_size, T - c * chunk_size), BLOCK_L):
        offs_l = l_start + tl.arange(0, BLOCK_L)
        t = (c * chunk_size + offs_l).to(tl.int64)
        in_chunk = offs_l < chunk_size
        valid_l = in_chunk & (t < T)
        dt_l = tl.load(dt_out_ptr + chunk_head + offs_l, mask=in_chunk, other=0.0)
        dA_l = tl.load(dA_cs_ptr + chunk_head + offs_l, mask=in_chunk, other=0.0)
        if HAS_SEQ_IDX:
            seq_l = tl.load(seq_idx_ptr + b * sSeq_b + t, mask=valid_l, other=0)
            keep_l = valid_l & (seq_l == seq_end)
            scale = tl.where(keep_l, dt_l * libdevice.exp(tl.where(keep_l, dA_last - dA_l, 0.0)), 0.0)
        else:
            scale = tl.where(valid_l, dt_l * libdevice.exp(dA_last - dA_l), 0.0)

        u_ptrs = u_ptr + b * su_b + t[:, None] * su_t + h * P + offs_p[None, :]
        u_tile = tl.load(u_ptrs, mask=valid_l[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        x_dec = u_tile * scale[:, None]

        b_ptrs = B_ptr + b * sB_b + t[:, None] * sB_t + g * N + offs_n[None, :]
        b_tile = tl.load(b_ptrs, mask=valid_l[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(tl.trans(x_dec), b_tile, acc, input_precision="ieee")

    st_ptrs = states_ptr + ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
    tl.store(st_ptrs, acc, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "C", "stride_seq_b"])
def _state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    init_ptr,
    final_ptr,
    T,
    C,
    H,
    PN,
    chunk_size,
    stride_seq_b,
    HAS_INIT_STATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    RETURN_FINAL_STATES: tl.constexpr,
    BLOCK_PN: tl.constexpr,
):
    pid_pn = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
    mask_pn = offs_pn < PN
    sSeq_b = stride_seq_b.to(tl.int64)

    if HAS_INIT_STATES:
        acc = tl.load(init_ptr + (b * H + h) * PN + offs_pn, mask=mask_pn, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros((BLOCK_PN,), dtype=tl.float32)

    for c in range(C):
        bc = b * C + c
        if HAS_SEQ_IDX:
            t_start = (c * chunk_size).to(tl.int64)
            t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
            t_prev = tl.maximum(t_start - 1, 0)
            seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
            seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
            prev_seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_prev)
            carry_in = (c == 0) | (seq_start == prev_seq_end)
            acc = tl.where(carry_in, acc, 0.0)
        st_ptrs = states_ptr + (bc * H + h) * PN + offs_pn
        need_advance = RETURN_FINAL_STATES | (c < C - 1)
        delta = tl.load(st_ptrs, mask=mask_pn & need_advance, other=0.0)
        tl.store(st_ptrs, acc, mask=mask_pn)
        if need_advance:
            g_c = tl.load(dA_cs_ptr + (bc * H + h) * chunk_size + (chunk_size - 1))
            if HAS_SEQ_IDX:  # noqa: SIM108  tl.constexpr branch in a @triton.jit kernel; keep explicit for codegen
                decay = tl.where(seq_start == seq_end, libdevice.exp(g_c), 0.0)
            else:
                decay = libdevice.exp(g_c)
            acc = decay * acc + delta

    if RETURN_FINAL_STATES:
        tl.store(final_ptr + (b * H + h) * PN + offs_pn, acc, mask=mask_pn)


@triton.jit(do_not_specialize=["T", "C", "stride_u_b", "stride_u_t", "stride_C_b", "stride_C_t", "stride_seq_b"])
def _chunk_scan_out_fwd_kernel(
    u_ptr,
    C_ptr,
    CB_ptr,
    D_ptr,
    dt_out_ptr,
    a_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    out_ptr,
    y_off_ptr,
    T,
    C,
    H,
    G,
    P,
    N,
    chunk_size,
    L_ROUND,
    stride_u_b,
    stride_u_t,
    stride_C_b,
    stride_C_t,
    stride_seq_b,
    HAS_INIT_STATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    SAVE_Y_OFF: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_mp = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    num_p = tl.cdiv(P, BLOCK_P)
    m_sub = pid_mp // num_p
    pid_p = pid_mp % num_p

    b = bc // C
    c = bc % C
    g = h // (H // G)

    if c * chunk_size + m_sub * BLOCK_SUB >= T:
        return
    offs_sub = tl.arange(0, BLOCK_SUB)
    offs_m = m_sub * BLOCK_SUB + offs_sub
    t_m = (c * chunk_size + offs_m).to(tl.int64)
    in_chunk_m = offs_m < chunk_size
    valid_m = in_chunk_m & (t_m < T)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < P

    su_b = stride_u_b.to(tl.int64)
    su_t = stride_u_t.to(tl.int64)
    sC_b = stride_C_b.to(tl.int64)
    sC_t = stride_C_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    chunk_head = (bc * H + h) * chunk_size
    cb_group_base = (bc * G + g) * L_ROUND * L_ROUND

    acc = tl.zeros((BLOCK_SUB, BLOCK_P), dtype=tl.float32)
    if HAS_INIT_STATES or (c > 0):
        acc_off = tl.zeros((BLOCK_SUB, BLOCK_P), dtype=tl.float32)
        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            c_ptrs = C_ptr + b * sC_b + t_m[:, None] * sC_t + g * N + offs_n[None, :]
            C_m = tl.load(c_ptrs, mask=valid_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
            st_ptrs = states_ptr + ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
            S_c = tl.load(st_ptrs, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
            acc_off = tl.dot(C_m, tl.trans(S_c), acc_off, input_precision="ieee")

        dA_m = tl.load(dA_cs_ptr + chunk_head + offs_m, mask=in_chunk_m, other=0.0)
        if HAS_SEQ_IDX:
            t_start = (c * chunk_size).to(tl.int64)
            seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
            seq_m = tl.load(seq_idx_ptr + b * sSeq_b + t_m, mask=valid_m, other=0)
            scale_off = tl.where(valid_m & (seq_m == seq_start), libdevice.exp(dA_m), 0.0)
        else:
            scale_off = libdevice.exp(dA_m)
        acc = acc_off * scale_off[:, None]
        if SAVE_Y_OFF:
            # No initial state is retained. The first chunk's projection is identically zero.
            y_idx = b * (T - chunk_size) + t_m[:, None] - chunk_size
            tl.store(y_off_ptr + (y_idx * H + h) * P + offs_p[None, :], acc, mask=valid_m[:, None] & mask_p[None, :])
    out_ele_off = ((b * T + t_m[:, None]) * H + h) * P + offs_p[None, :]

    for s_sub in range(0, m_sub):
        offs_s = s_sub * BLOCK_SUB + offs_sub
        t_s = (c * chunk_size + offs_s).to(tl.int64)
        in_chunk_s = offs_s < chunk_size
        valid_s = in_chunk_s & (t_s < T)
        CB_ms = tl.load(CB_ptr + cb_group_base + offs_m[:, None] * L_ROUND + offs_s[None, :])
        exp_pref, exp_suff = _segsum_exp_off_factors(
            a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, m_sub, s_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
        )
        dt_s = tl.load(dt_out_ptr + chunk_head + offs_s, mask=in_chunk_s, other=0.0)
        u_s_ptrs = u_ptr + b * su_b + t_s[:, None] * su_t + h * P + offs_p[None, :]
        u_s = tl.load(u_s_ptrs, mask=valid_s[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        acc += exp_pref[:, None] * tl.dot(CB_ms, u_s * (dt_s * exp_suff)[:, None], input_precision="ieee")

    CB_diag = tl.load(CB_ptr + cb_group_base + offs_m[:, None] * L_ROUND + offs_m[None, :])
    L_diag = _segsum_exp_diag_tile(
        a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, m_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
    )
    dt_m = tl.load(dt_out_ptr + chunk_head + offs_m, mask=in_chunk_m, other=0.0)
    u_m_ptrs = u_ptr + b * su_b + t_m[:, None] * su_t + h * P + offs_p[None, :]
    u_m = tl.load(u_m_ptrs, mask=valid_m[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
    acc = tl.dot(CB_diag * L_diag, u_m * dt_m[:, None], acc, input_precision="ieee")

    D_h = tl.load(D_ptr + h).to(tl.float32)
    out_m = acc + D_h * u_m
    tl.store(out_ptr + out_ele_off, out_m, mask=valid_m[:, None] & mask_p[None, :])


@triton.jit(
    do_not_specialize=[
        "T",
        "C",
        "C_active",
        "c_offset",
        "stride_dy_b",
        "stride_dy_t",
        "stride_C_b",
        "stride_C_t",
        "stride_seq_b",
    ]
)
def _chunk_bwd_dstates_kernel(
    dout_ptr,
    C_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dstates_ptr,
    T,
    C,
    C_active,
    c_offset,
    H,
    G,
    P,
    N,
    chunk_size,
    stride_dy_b,
    stride_dy_t,
    stride_C_b,
    stride_C_t,
    stride_seq_b,
    BWD_PRECISION: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_pn = tl.program_id(0)
    pid_bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_p = pid_pn // num_n
    pid_n = pid_pn % num_n

    b = pid_bc // C_active
    c = (pid_bc % C_active) + c_offset
    bc = b * C + c
    g = h // (H // G)

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < P
    mask_n = offs_n < N

    sdy_b = stride_dy_b.to(tl.int64)
    sdy_t = stride_dy_t.to(tl.int64)
    sC_b = stride_C_b.to(tl.int64)
    sC_t = stride_C_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    chunk_head = (bc * H + h) * chunk_size
    if HAS_SEQ_IDX:
        t_start = (c * chunk_size).to(tl.int64)
        seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for l_start in range(0, tl.minimum(chunk_size, T - c * chunk_size), BLOCK_L):
        offs_l = l_start + tl.arange(0, BLOCK_L)
        t = (c * chunk_size + offs_l).to(tl.int64)
        in_chunk = offs_l < chunk_size
        valid_l = in_chunk & (t < T)
        dA_l = tl.load(dA_cs_ptr + chunk_head + offs_l, mask=in_chunk, other=0.0)
        if HAS_SEQ_IDX:
            seq_l = tl.load(seq_idx_ptr + b * sSeq_b + t, mask=valid_l, other=0)
            scale = tl.where(valid_l & (seq_l == seq_start), libdevice.exp(dA_l), 0.0)
        else:
            scale = tl.where(valid_l, libdevice.exp(dA_l), 0.0)

        dy_ptrs = dout_ptr + b * sdy_b + t[:, None] * sdy_t + h * P + offs_p[None, :]
        dy_tile = tl.load(dy_ptrs, mask=valid_l[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dy_scaled = dy_tile * scale[:, None]

        c_ptrs = C_ptr + b * sC_b + t[:, None] * sC_t + g * N + offs_n[None, :]
        c_tile = tl.load(c_ptrs, mask=valid_l[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc = tl.dot(tl.trans(dy_scaled), c_tile, acc, input_precision=BWD_PRECISION)

    dst_ptrs = dstates_ptr + ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
    tl.store(dst_ptrs, acc, mask=mask_p[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["T", "C", "stride_seq_b"])
def _state_passing_bwd_kernel(
    states_ptr,
    dstates_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    dfinal_ptr,
    dinit_ptr,
    dg_part_ptr,
    T,
    C,
    H,
    PN,
    num_pn,
    chunk_size,
    stride_seq_b,
    HAS_DFINAL: tl.constexpr,
    WRITE_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_PN: tl.constexpr,
):
    pid_pn = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
    mask_pn = offs_pn < PN
    sSeq_b = stride_seq_b.to(tl.int64)

    if HAS_DFINAL:
        dnext = tl.load(dfinal_ptr + (b * H + h) * PN + offs_pn, mask=mask_pn, other=0.0).to(tl.float32)
    else:
        dnext = tl.zeros((BLOCK_PN,), dtype=tl.float32)

    for step in range(C):
        c = C - 1 - step
        bc = b * C + c
        S_c = tl.load(states_ptr + (bc * H + h) * PN + offs_pn, mask=mask_pn, other=0.0)
        dst_ptrs = dstates_ptr + (bc * H + h) * PN + offs_pn
        need_in = WRITE_DINIT | (c > 0)
        dS_off_c = tl.load(dst_ptrs, mask=mask_pn & need_in, other=0.0)
        tl.store(dst_ptrs, dnext, mask=mask_pn)

        g_c = tl.load(dA_cs_ptr + (bc * H + h) * chunk_size + (chunk_size - 1))
        if HAS_SEQ_IDX:
            t_start = (c * chunk_size).to(tl.int64)
            t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
            seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
            seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
            exp_g = tl.where(seq_start == seq_end, libdevice.exp(g_c), 0.0)
        else:
            exp_g = libdevice.exp(g_c)
        dg_tile = exp_g * tl.sum(dnext * S_c, axis=0)
        tl.store(dg_part_ptr + (bc * H + h) * num_pn + pid_pn, dg_tile)
        if need_in:
            d_in = dS_off_c + exp_g * dnext
            if HAS_SEQ_IDX:
                t_prev = tl.maximum(t_start - 1, 0)
                prev_seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_prev)
                carry_prev = (c == 0) | (seq_start == prev_seq_end)
                dnext = tl.where(carry_prev, d_in, 0.0)
            else:
                dnext = d_in

    if WRITE_DINIT:
        tl.store(dinit_ptr + (b * H + h) * PN + offs_pn, dnext.to(dinit_ptr.dtype.element_ty), mask=mask_pn)


@triton.jit(
    do_not_specialize=[
        "T",
        "C",
        "stride_u_b",
        "stride_u_t",
        "stride_dy_b",
        "stride_dy_t",
        "stride_B_b",
        "stride_B_t",
        "stride_C_b",
        "stride_C_t",
        "stride_seq_b",
        "stride_grad_t",
    ]
)
def _chunk_bwd_dx_kernel(
    u_ptr,
    dout_ptr,
    B_ptr,
    C_ptr,
    CB_ptr,
    D_ptr,
    dt_out_ptr,
    a_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    dstates_ptr,
    y_off_ptr,
    du_ptr,
    w_state_ptr,
    w_off_ptr,
    ddelta_x_ptr,
    dD_part_ptr,
    T,
    C,
    H,
    G,
    P,
    N,
    chunk_size,
    L_ROUND,
    num_sub,
    num_p,
    stride_u_b,
    stride_u_t,
    stride_dy_b,
    stride_dy_t,
    stride_B_b,
    stride_B_t,
    stride_C_b,
    stride_C_t,
    stride_seq_b,
    stride_grad_t,
    HAS_INIT_STATES: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_SAVED_Y_OFF: tl.constexpr,
    NEED_DD: tl.constexpr,
    BWD_PRECISION: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_sp = tl.program_id(0)
    bc = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    s_sub = pid_sp // num_p
    pid_p = pid_sp % num_p

    b = bc // C
    c = bc % C
    g = h // (H // G)

    offs_sub = tl.arange(0, BLOCK_SUB)
    offs_s = s_sub * BLOCK_SUB + offs_sub
    t_s = (c * chunk_size + offs_s).to(tl.int64)
    in_chunk_s = offs_s < chunk_size
    valid_s = in_chunk_s & (t_s < T)
    p_chunk_base = ((bc * H + h) * num_p + pid_p) * chunk_size + offs_s
    live_tiles = tl.cdiv(tl.minimum(chunk_size, T - c * chunk_size), BLOCK_SUB)
    if s_sub >= live_tiles:
        # The time-step gradient scans the whole chunk in both directions, including padding.
        tl.store(w_state_ptr + p_chunk_base, 0.0, mask=in_chunk_s)
        tl.store(w_off_ptr + p_chunk_base, 0.0, mask=in_chunk_s)
        tl.store(ddelta_x_ptr + p_chunk_base, 0.0, mask=in_chunk_s)
        if NEED_DD:
            tl.store(dD_part_ptr + (bc * H + h) * (num_sub * num_p) + pid_sp, 0.0)
        return
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < P

    su_b = stride_u_b.to(tl.int64)
    su_t = stride_u_t.to(tl.int64)
    sdy_b = stride_dy_b.to(tl.int64)
    sdy_t = stride_dy_t.to(tl.int64)
    sB_b = stride_B_b.to(tl.int64)
    sB_t = stride_B_t.to(tl.int64)
    sC_b = stride_C_b.to(tl.int64)
    sC_t = stride_C_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    chunk_head = (bc * H + h) * chunk_size
    cb_group_base = (bc * G + g) * L_ROUND * L_ROUND

    dA_last = tl.load(dA_cs_ptr + chunk_head + (chunk_size - 1))
    dt_s = tl.load(dt_out_ptr + chunk_head + offs_s, mask=in_chunk_s, other=0.0)
    dA_s = tl.load(dA_cs_ptr + chunk_head + offs_s, mask=in_chunk_s, other=0.0)
    if HAS_SEQ_IDX:
        t_start = (c * chunk_size).to(tl.int64)
        t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
        seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
        seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
        seq_s = tl.load(seq_idx_ptr + b * sSeq_b + t_s, mask=valid_s, other=0)
        is_start_s = valid_s & (seq_s == seq_start)
        is_end_s = valid_s & (seq_s == seq_end)
        decay_s = tl.where(is_end_s, libdevice.exp(tl.where(is_end_s, dA_last - dA_s, 0.0)), 0.0)
        exp_dA_s = tl.where(is_start_s, libdevice.exp(dA_s), 0.0)
    else:
        decay_s = tl.where(valid_s, libdevice.exp(dA_last - dA_s), 0.0)
        exp_dA_s = tl.where(valid_s, libdevice.exp(dA_s), 0.0)
    dy_s_ptrs = dout_ptr + b * sdy_b + t_s[:, None] * sdy_t + h * P + offs_p[None, :]
    dy_s = tl.load(dy_s_ptrs, mask=valid_s[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
    if HAS_INIT_STATES or (c > 0):
        if HAS_SAVED_Y_OFF:
            y_idx = b * (T - chunk_size) + t_s[:, None] - chunk_size
            y_off_ptrs = y_off_ptr + (y_idx * H + h) * P + offs_p[None, :]
            y_off_scaled = tl.load(y_off_ptrs, mask=valid_s[:, None] & mask_p[None, :], other=0.0)
        else:
            y_off_unscaled = tl.zeros((BLOCK_SUB, BLOCK_P), dtype=tl.float32)
            for n_start in range(0, N, BLOCK_N):
                offs_n = n_start + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N
                c_ptrs = C_ptr + b * sC_b + t_s[:, None] * sC_t + g * N + offs_n[None, :]
                C_s = tl.load(c_ptrs, mask=valid_s[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
                st_off = ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
                S_c = tl.load(states_ptr + st_off, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
                y_off_unscaled = tl.dot(C_s, tl.trans(S_c), y_off_unscaled, input_precision=BWD_PRECISION)
            y_off_scaled = y_off_unscaled * exp_dA_s[:, None]
        tl.store(w_off_ptr + p_chunk_base, tl.sum(dy_s * y_off_scaled, axis=1), mask=in_chunk_s)
    else:
        tl.store(w_off_ptr + p_chunk_base, 0.0, mask=in_chunk_s)

    u_s_ptrs = u_ptr + b * su_b + t_s[:, None] * su_t + h * P + offs_p[None, :]
    u_s = tl.load(u_s_ptrs, mask=valid_s[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
    if HAS_DFINAL or (c < C - 1):
        dx_state_unscaled = tl.zeros((BLOCK_SUB, BLOCK_P), dtype=tl.float32)
        for n_start in range(0, N, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            b_ptrs = B_ptr + b * sB_b + t_s[:, None] * sB_t + g * N + offs_n[None, :]
            B_s = tl.load(b_ptrs, mask=valid_s[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
            st_off = ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
            d_dS = tl.load(dstates_ptr + st_off, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
            dx_state_unscaled = tl.dot(B_s, tl.trans(d_dS), dx_state_unscaled, input_precision=BWD_PRECISION)
        dx_state = dx_state_unscaled * decay_s[:, None]
        tl.store(w_state_ptr + p_chunk_base, tl.sum(dx_state * (u_s * dt_s[:, None]), axis=1), mask=in_chunk_s)
    else:
        dx_state = tl.zeros((BLOCK_SUB, BLOCK_P), dtype=tl.float32)
        tl.store(w_state_ptr + p_chunk_base, 0.0, mask=in_chunk_s)

    CB_diag = tl.load(CB_ptr + cb_group_base + offs_s[:, None] * L_ROUND + offs_s[None, :])
    L_diag = _segsum_exp_diag_tile(
        a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, s_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
    )
    dx_acc = tl.dot(tl.trans(CB_diag * L_diag), dy_s, dx_state, input_precision=BWD_PRECISION)

    for m_sub in range(s_sub + 1, live_tiles):
        offs_m = m_sub * BLOCK_SUB + offs_sub
        t_m = (c * chunk_size + offs_m).to(tl.int64)
        in_chunk_m = offs_m < chunk_size
        valid_m = in_chunk_m & (t_m < T)
        CB_ms = tl.load(CB_ptr + cb_group_base + offs_m[:, None] * L_ROUND + offs_s[None, :])
        exp_pref, exp_suff = _segsum_exp_off_factors(
            a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, m_sub, s_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
        )
        dy_m_ptrs = dout_ptr + b * sdy_b + t_m[:, None] * sdy_t + h * P + offs_p[None, :]
        dy_m = tl.load(dy_m_ptrs, mask=valid_m[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dx_acc += exp_suff[:, None] * tl.dot(tl.trans(CB_ms), dy_m * exp_pref[:, None], input_precision=BWD_PRECISION)

    D_h = tl.load(D_ptr + h).to(tl.float32)
    du_tile = dx_acc * dt_s[:, None] + D_h * dy_s
    du_ptrs = du_ptr + (b * T + t_s[:, None]) * stride_grad_t + h * P + offs_p[None, :]
    tl.store(du_ptrs, du_tile.to(du_ptr.dtype.element_ty), mask=valid_s[:, None] & mask_p[None, :])

    tl.store(ddelta_x_ptr + p_chunk_base, tl.sum(dx_acc * u_s, axis=1), mask=in_chunk_s)
    if NEED_DD:
        tl.store(dD_part_ptr + (bc * H + h) * (num_sub * num_p) + pid_sp, tl.sum(dy_s * u_s))


@triton.jit(
    do_not_specialize=[
        "T",
        "C",
        "bc_count",
        "q_splits",
        "q_step",
        "stride_u_b",
        "stride_u_t",
        "stride_dy_b",
        "stride_dy_t",
        "stride_seq_b",
    ]
)
def _chunk_bwd_dG_kernel(
    u_ptr,
    dout_ptr,
    CB_ptr,
    dt_out_ptr,
    a_ptr,
    seq_idx_ptr,
    dG_splits_ptr,
    da_ptr,
    T,
    C,
    H,
    G,
    P,
    chunk_size,
    L_ROUND,
    num_tiles,
    bc_count,
    q_splits,
    q_step,
    stride_u_b,
    stride_u_t,
    stride_dy_b,
    stride_dy_t,
    stride_seq_b,
    BWD_PRECISION: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_P: tl.constexpr,
    DA_STRIDE: tl.constexpr,
    SLOT_SIZE: tl.constexpr,
):
    """One program per lower-triangular score tile and head slice, including the diagonal."""
    pid = tl.program_id(0)
    tile = pid // q_splits
    q_split = pid % q_splits
    m_sub, s_sub = _unpack_lower_tri(tile)
    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // C
    c = bc % C
    Q = H // G
    offs_sub = tl.arange(0, BLOCK_SUB)
    split_group = (q_split.to(tl.int64) * bc_count + bc) * G + g
    dG_tile = dG_splits_ptr + (split_group * num_tiles + tile) * (BLOCK_SUB * BLOCK_SUB)
    dG_ptrs = dG_tile + offs_sub[:, None] * BLOCK_SUB + offs_sub[None, :]
    if c * chunk_size + m_sub * BLOCK_SUB >= T:
        # The split reduction covers even the last chunk's fully padded tiles.
        tl.store(dG_ptrs, 0.0)
        return

    offs_m = m_sub * BLOCK_SUB + offs_sub
    offs_s = s_sub * BLOCK_SUB + offs_sub
    t_m = (c * chunk_size + offs_m).to(tl.int64)
    t_s = (c * chunk_size + offs_s).to(tl.int64)
    in_chunk_m = offs_m < chunk_size
    in_chunk_s = offs_s < chunk_size
    valid_m = in_chunk_m & (t_m < T)
    valid_s = in_chunk_s & (t_s < T)

    su_b = stride_u_b.to(tl.int64)
    su_t = stride_u_t.to(tl.int64)
    sdy_b = stride_dy_b.to(tl.int64)
    sdy_t = stride_dy_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    CB_ms = tl.load(CB_ptr + ((bc * G + g) * L_ROUND + offs_m[:, None]) * L_ROUND + offs_s[None, :])

    q_start = q_split * q_step
    q_end = tl.minimum(Q, q_start + q_step)
    acc_dG = tl.zeros((BLOCK_SUB, BLOCK_SUB), dtype=tl.float32)

    for q in range(q_start, q_end):
        h = g * Q + q
        chunk_head = (bc * H + h) * chunk_size
        scale_s = tl.load(dt_out_ptr + chunk_head + offs_s, mask=in_chunk_s, other=0.0)
        exp_pref = tl.full((BLOCK_SUB,), 1.0, dtype=tl.float32)
        if m_sub != s_sub:
            exp_pref, exp_suff = _segsum_exp_off_factors(
                a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, m_sub, s_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
            )
            scale_s *= exp_suff
        dG_h = tl.zeros((BLOCK_SUB, BLOCK_SUB), dtype=tl.float32)
        for p_start in range(0, P, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < P
            dy_ptrs = dout_ptr + b * sdy_b + t_m[:, None] * sdy_t + h * P + offs_p[None, :]
            u_ptrs = u_ptr + b * su_b + t_s[:, None] * su_t + h * P + offs_p[None, :]
            dy_m = tl.load(dy_ptrs, mask=valid_m[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
            u_s = tl.load(u_ptrs, mask=valid_s[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
            dG_h = tl.dot(dy_m * exp_pref[:, None], tl.trans(u_s * scale_s[:, None]), dG_h, input_precision=BWD_PRECISION)
        da_head = da_ptr + (bc * H + h) * DA_STRIDE
        if m_sub == s_sub:
            dG_h *= _segsum_exp_diag_tile(
                a_ptr + chunk_head, seq_idx_ptr, b, c, T, sSeq_b, m_sub, chunk_size, HAS_SEQ_IDX, BLOCK_SUB
            )
            # For da[j], sum W[m,s] over s < j <= m. Column j-1 gives the prefix, wrapping zero to j=0.
            prefix = tl.cumsum(dG_h * CB_ms, axis=1)
            da_local = tl.sum(tl.where(offs_sub[:, None] > offs_sub[None, :], prefix, 0.0), axis=0)
            dest = m_sub * BLOCK_SUB + (offs_sub + 1) % BLOCK_SUB
            tl.store(da_head + dest, da_local)
        else:
            W_ms = dG_h * CB_ms
            row_sum = tl.sum(W_ms, axis=1)
            # Removing the earlier rows' diagonal tiles gives the strict triangle's slot.
            slot = da_head + L_ROUND + (tile - m_sub) * SLOT_SIZE
            tl.store(slot + offs_sub, tl.sum(W_ms, axis=0))
            tl.store(slot + BLOCK_SUB + offs_sub, row_sum)
            tl.store(slot + 2 * BLOCK_SUB, tl.sum(row_sum, axis=0))
        acc_dG += dG_h

    tl.store(dG_ptrs, acc_dG)


@triton.jit
def _fold_decay_partials(diag, slots, live, BLOCK_SUB: tl.constexpr, L_PAD: tl.constexpr, SLOT_SIZE: tl.constexpr):
    """Fold off-diagonal contributions into each subtile in the time-step gradient's registers."""
    sub = tl.arange(0, L_PAD // BLOCK_SUB)[:, None]
    lane = tl.arange(0, BLOCK_SUB)[None, :]
    acc = diag.reshape(L_PAD // BLOCK_SUB, BLOCK_SUB)
    for m in range(1, live):
        slot = slots + (m * (m - 1) // 2 + sub) * SLOT_SIZE
        col_prev = tl.load(slot + lane - 1, mask=(sub < m) & (lane > 0), other=0.0)
        acc += tl.cumsum(col_prev, axis=1)
    for s in range(0, live - 1):
        slot = slots + (sub * (sub - 1) // 2 + s) * SLOT_SIZE
        row = tl.load(slot + BLOCK_SUB + lane, mask=(sub > s) & (sub < live), other=0.0)
        acc += tl.cumsum(row, axis=1, reverse=True)
        for m in range(s + 2, live):
            mid = tl.load(slots + (m * (m - 1) // 2 + s) * SLOT_SIZE + 2 * BLOCK_SUB)
            acc += tl.where((sub > s) & (sub < m), mid, 0.0)
    return acc.reshape(L_PAD)


@triton.jit(do_not_specialize=["T", "C", "stride_dt_b", "stride_dt_t"])
def _chunk_bwd_dt_dA_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dg_part_ptr,
    w_state_ptr,
    w_off_ptr,
    da_ptr,
    ddelta_x_ptr,
    ddt_ptr,
    dA_part_ptr,
    ddt_bias_part_ptr,
    T,
    C,
    H,
    num_pn,
    chunk_size,
    L_ROUND,
    stride_dt_b,
    stride_dt_t,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    NEED_DA: tl.constexpr,
    NEED_DDT_BIAS: tl.constexpr,
    NUM_PN_PAD: tl.constexpr,
    L_PAD: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    DA_STRIDE: tl.constexpr,
    SLOT_SIZE: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // C
    c = bc % C
    offs_l = tl.arange(0, L_PAD)
    t = (c * chunk_size + offs_l).to(tl.int64)
    in_chunk = offs_l < chunk_size
    valid = in_chunk & (t < T)
    base = (bc * H + h) * chunk_size

    offs_pn = tl.arange(0, NUM_PN_PAD)
    dg_vals = tl.load(dg_part_ptr + (bc * H + h) * num_pn + offs_pn, mask=offs_pn < num_pn, other=0.0)
    dg_inter = tl.sum(dg_vals, axis=0)
    w_state_prev = tl.load(w_state_ptr + base + offs_l - 1, mask=(offs_l > 0) & in_chunk, other=0.0)
    da_2 = tl.cumsum(w_state_prev, axis=0)
    w_off = tl.load(w_off_ptr + base + offs_l, mask=in_chunk, other=0.0)
    da_3 = tl.cumsum(w_off, axis=0, reverse=True)
    da_head = da_ptr + (bc * H + h) * DA_STRIDE
    da_4 = tl.load(da_head + offs_l, mask=valid, other=0.0)
    if L_PAD > BLOCK_SUB:
        live = tl.cdiv(tl.minimum(chunk_size, T - c * chunk_size), BLOCK_SUB)
        da_4 = _fold_decay_partials(da_4, da_head + L_ROUND, live, BLOCK_SUB, L_PAD, SLOT_SIZE)
    da = dg_inter + da_2 + da_3 + da_4

    if NEED_DA:
        dt_final = tl.load(dt_out_ptr + base + offs_l, mask=in_chunk, other=0.0)
        tl.store(dA_part_ptr + bc * H + h, tl.sum(tl.where(valid, da * dt_final, 0.0), axis=0))

    A_h = tl.load(A_ptr + h).to(tl.float32)
    ddelta_x = tl.load(ddelta_x_ptr + base + offs_l, mask=in_chunk, other=0.0)
    ddelta = tl.where(valid, da * A_h + ddelta_x, 0.0)

    dt_elem_ty = dt_ptr.dtype.element_ty
    dt_in_off = b * stride_dt_b.to(tl.int64) + t * stride_dt_t.to(tl.int64) + h
    dt_val = tl.load(dt_ptr + dt_in_off, mask=valid, other=0.0)
    bias_val = tl.load(dt_bias_ptr + h).to(dt_elem_ty)
    u_typed = dt_val + bias_val
    u = u_typed.to(tl.float32)
    if DT_SOFTPLUS:  # noqa: SIM108  tl.constexpr branch in a @triton.jit kernel; keep explicit for codegen
        s_typed = tl.where(u > 20.0, u, libdevice.log1p(libdevice.exp(u))).to(dt_elem_ty)
    else:
        s_typed = u_typed
    s_f = s_typed.to(tl.float32)
    in_clamp = (s_f >= dt_min) & (s_f <= dt_max)
    ds = tl.where(valid & in_clamp, ddelta.to(dt_elem_ty).to(tl.float32), 0.0)
    if DT_SOFTPLUS:
        grad_sp = tl.where(u > 20.0, 1.0, 1.0 / (1.0 + libdevice.exp(-u)))
        du_typed = (ds * grad_sp).to(dt_elem_ty)
    else:
        du_typed = ds.to(dt_elem_ty)

    tl.store(ddt_ptr + (b * T + t) * H + h, du_typed, mask=valid)
    if NEED_DDT_BIAS:
        tl.store(ddt_bias_part_ptr + bc * H + h, tl.sum(tl.where(valid, du_typed.to(tl.float32), 0.0), axis=0))


@triton.jit(
    do_not_specialize=[
        "T",
        "C",
        "stride_u_b",
        "stride_u_t",
        "stride_dy_b",
        "stride_dy_t",
        "stride_B_b",
        "stride_B_t",
        "stride_C_b",
        "stride_C_t",
        "stride_seq_b",
        "stride_grad_t",
    ]
)
def _chunk_bwd_dBC_kernel(
    u_ptr,
    dout_ptr,
    B_ptr,
    C_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    dstates_ptr,
    dG_ptr,
    dB_ptr,
    dC_ptr,
    T,
    C,
    H,
    G,
    P,
    N,
    chunk_size,
    num_tiles,
    stride_u_b,
    stride_u_t,
    stride_dy_b,
    stride_dy_t,
    stride_B_b,
    stride_B_t,
    stride_C_b,
    stride_C_t,
    stride_seq_b,
    stride_grad_t,
    HAS_INIT_STATES: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    BWD_PRECISION: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_ln = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    l_sub = pid_ln // num_n
    pid_n = pid_ln % num_n

    bc = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)
    b = bc // C
    c = bc % C
    Q = H // G
    num_sub = tl.cdiv(tl.minimum(chunk_size, T - c * chunk_size), BLOCK_SUB)
    if l_sub >= num_sub:
        return

    offs_sub = tl.arange(0, BLOCK_SUB)
    offs_l = l_sub * BLOCK_SUB + offs_sub
    t_l = (c * chunk_size + offs_l).to(tl.int64)
    in_chunk_l = offs_l < chunk_size
    valid_l = in_chunk_l & (t_l < T)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    su_b = stride_u_b.to(tl.int64)
    su_t = stride_u_t.to(tl.int64)
    sdy_b = stride_dy_b.to(tl.int64)
    sdy_t = stride_dy_t.to(tl.int64)
    sB_b = stride_B_b.to(tl.int64)
    sB_t = stride_B_t.to(tl.int64)
    sC_b = stride_C_b.to(tl.int64)
    sC_t = stride_C_t.to(tl.int64)
    sSeq_b = stride_seq_b.to(tl.int64)

    if HAS_SEQ_IDX:
        t_start = (c * chunk_size).to(tl.int64)
        t_end = tl.minimum((c + 1) * chunk_size, T).to(tl.int64) - 1
        seq_start = tl.load(seq_idx_ptr + b * sSeq_b + t_start)
        seq_end = tl.load(seq_idx_ptr + b * sSeq_b + t_end)
        seq_l = tl.load(seq_idx_ptr + b * sSeq_b + t_l, mask=valid_l, other=0)
        is_start_l = valid_l & (seq_l == seq_start)
        is_end_l = valid_l & (seq_l == seq_end)

    acc_dB = tl.zeros((BLOCK_SUB, BLOCK_N), dtype=tl.float32)
    acc_dC = tl.zeros((BLOCK_SUB, BLOCK_N), dtype=tl.float32)

    need_s = HAS_INIT_STATES | (c > 0)
    need_ds = HAS_DFINAL | (c < C - 1)
    if need_s | need_ds:
        for q in range(Q):
            h = g * Q + q
            chunk_head = (bc * H + h) * chunk_size
            dA_l = tl.load(dA_cs_ptr + chunk_head + offs_l, mask=in_chunk_l, other=0.0)
            scale_b = tl.zeros((BLOCK_SUB,), dtype=tl.float32)
            scale_c = tl.zeros((BLOCK_SUB,), dtype=tl.float32)
            if need_ds:
                dA_last = tl.load(dA_cs_ptr + chunk_head + (chunk_size - 1))
                dt_l = tl.load(dt_out_ptr + chunk_head + offs_l, mask=in_chunk_l, other=0.0)
                if HAS_SEQ_IDX:
                    scale_b = tl.where(is_end_l, dt_l * libdevice.exp(tl.where(is_end_l, dA_last - dA_l, 0.0)), 0.0)
                else:
                    scale_b = tl.where(valid_l, dt_l * libdevice.exp(dA_last - dA_l), 0.0)
            if need_s:
                if HAS_SEQ_IDX:
                    scale_c = tl.where(is_start_l, libdevice.exp(dA_l), 0.0)
                else:
                    scale_c = tl.where(valid_l, libdevice.exp(dA_l), 0.0)
            for p_start in range(0, P, BLOCK_P):
                offs_p = p_start + tl.arange(0, BLOCK_P)
                mask_p = offs_p < P
                st_off = ((bc * H + h) * P + offs_p[:, None]) * N + offs_n[None, :]
                if need_ds:
                    u_ptrs = u_ptr + b * su_b + t_l[:, None] * su_t + h * P + offs_p[None, :]
                    u_l = tl.load(u_ptrs, mask=valid_l[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
                    d_dS = tl.load(dstates_ptr + st_off, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
                    acc_dB = tl.dot(u_l * scale_b[:, None], d_dS, acc_dB, input_precision=BWD_PRECISION)
                if need_s:
                    dy_ptrs = dout_ptr + b * sdy_b + t_l[:, None] * sdy_t + h * P + offs_p[None, :]
                    dy_l = tl.load(dy_ptrs, mask=valid_l[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
                    S_c = tl.load(states_ptr + st_off, mask=mask_p[:, None] & mask_n[None, :], other=0.0)
                    acc_dC = tl.dot(dy_l * scale_c[:, None], S_c, acc_dC, input_precision=BWD_PRECISION)

    tile_base = dG_ptr + (bc * G + g) * num_tiles * (BLOCK_SUB * BLOCK_SUB)
    tile_ptrs = tile_base + offs_sub[:, None] * BLOCK_SUB + offs_sub[None, :]
    for m_sub in range(l_sub, num_sub):
        offs_m = m_sub * BLOCK_SUB + offs_sub
        t_m = (c * chunk_size + offs_m).to(tl.int64)
        valid_m = (offs_m < chunk_size) & (t_m < T)
        tile = m_sub * (m_sub + 1) // 2 + l_sub
        dG_ml = tl.load(tile_ptrs + tile * (BLOCK_SUB * BLOCK_SUB))
        c_ptrs = C_ptr + b * sC_b + t_m[:, None] * sC_t + g * N + offs_n[None, :]
        C_m = tl.load(c_ptrs, mask=valid_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc_dB = tl.dot(tl.trans(dG_ml), C_m, acc_dB, input_precision=BWD_PRECISION)

    for s_sub in range(0, l_sub + 1):
        offs_s = s_sub * BLOCK_SUB + offs_sub
        t_s = (c * chunk_size + offs_s).to(tl.int64)
        valid_s = (offs_s < chunk_size) & (t_s < T)
        tile = l_sub * (l_sub + 1) // 2 + s_sub
        dG_ls = tl.load(tile_ptrs + tile * (BLOCK_SUB * BLOCK_SUB))
        b_ptrs = B_ptr + b * sB_b + t_s[:, None] * sB_t + g * N + offs_n[None, :]
        B_s = tl.load(b_ptrs, mask=valid_s[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc_dC = tl.dot(dG_ls, B_s, acc_dC, input_precision=BWD_PRECISION)

    out_off = (b * T + t_l[:, None]) * stride_grad_t + g * N + offs_n[None, :]
    out_mask = valid_l[:, None] & mask_n[None, :]
    tl.store(dB_ptr + out_off, acc_dB.to(dB_ptr.dtype.element_ty), mask=out_mask)
    tl.store(dC_ptr + out_off, acc_dC.to(dC_ptr.dtype.element_ty), mask=out_mask)


class _MambaChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor | None,
        C: torch.Tensor | None,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        seq_idx: torch.Tensor | None,
        return_final_states: bool,
        retain_aux: bool,
        conv_layout: tuple[int, int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.conv_width = None
        if conv_layout is not None:
            if B is not None or C is not None:
                raise ValueError("A combined convolution output already includes B and C.")
            groups, state_size = conv_layout
            ctx.conv_width = hidden_states.shape[-1]
            state = groups * state_size
            x, B, C = hidden_states.split((ctx.conv_width - 2 * state, state, state), dim=-1)
            hidden_states = x.unflatten(-1, (dt.shape[-1], -1))
            B, C = B.unflatten(-1, conv_layout), C.unflatten(-1, conv_layout)
        elif B is None or C is None:
            raise ValueError("The scan needs B and C or a combined convolution output with conv_layout.")
        batch, length, heads, head_dim = hidden_states.shape
        groups, state_size = B.shape[2:]
        if chunk_size < 1 or heads % groups != 0:
            raise ValueError(
                f"Invalid Mamba chunk scan geometry: chunk_size={chunk_size}, heads={heads}, groups={groups}"
            )

        hidden_view, su_b, su_t = _prepare_4d(hidden_states)
        dt_view, sdt_b, sdt_t = _prepare_3d(dt)
        B_view, sB_b, sB_t = _prepare_4d(B)
        C_view, sC_b, sC_t = _prepare_4d(C)
        A = A.contiguous()
        D = D.contiguous()
        dt_bias = dt_bias.contiguous()
        has_init = initial_states is not None
        init_contig = initial_states.contiguous() if has_init else None
        device = hidden_view.device
        seq_idx_view, sSeq_b, has_seq_idx = _prepare_seq_idx(seq_idx, batch, length, device)

        if length == 0:
            output = torch.empty((batch, 0, heads, head_dim), device=device, dtype=torch.float32)
            final_state = (
                init_contig.float().clone()
                if has_init
                else torch.zeros((batch, heads, head_dim, state_size), device=device, dtype=torch.float32)
            )
            ctx.save_for_backward(
                hidden_view,
                dt_view,
                A,
                B_view,
                C_view,
                D,
                dt_bias,
                None,
                None,
                None,
                None,
                init_contig,
                seq_idx_view,
                None,
                None,
            )
            ctx.strides = (su_b, su_t, sdt_b, sdt_t, sB_b, sB_t, sC_b, sC_t, sSeq_b)
            ctx.has_init = has_init
            ctx.has_seq_idx = has_seq_idx
            ctx.chunk_size = chunk_size
            ctx.dt_softplus = bool(dt_softplus)
            ctx.dt_limit = (float(dt_limit[0]), float(dt_limit[1]))
            return output, final_state

        chunks = triton.cdiv(length, chunk_size)
        bc_count = batch * chunks
        dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])

        block_sub = _tile_size(chunk_size, _MAX_SUB_TILE)
        block_p = _tile_size(head_dim, _MAX_HEAD_TILE)
        block_n = _tile_size(state_size, _MAX_STATE_TILE)
        l_pad = triton.next_power_of_2(chunk_size)
        num_sub = triton.cdiv(chunk_size, block_sub)
        l_round = num_sub * block_sub
        num_tiles = num_sub * (num_sub + 1) // 2
        pn = head_dim * state_size

        dt_out, a_out, dA_cs = _scan_partials(device, bc_count * heads, 1, chunk_size).unbind()

        _chunk_cumsum_fwd_kernel[(bc_count, heads)](
            dt_view,
            A,
            dt_bias,
            seq_idx_view,
            dt_out,
            a_out,
            dA_cs,
            length,
            chunks,
            heads,
            chunk_size,
            sdt_b,
            sdt_t,
            sSeq_b,
            dt_min,
            dt_max,
            DT_SOFTPLUS=bool(dt_softplus),
            HAS_SEQ_IDX=has_seq_idx,
            L_PAD=l_pad,
        )

        want_final = bool(return_final_states)
        state_chunks = chunks if want_final else max(0, chunks - 1)
        states = torch.empty((batch, chunks, heads, head_dim, state_size), device=device, dtype=torch.float32)
        if state_chunks > 0:
            state_grid = (
                triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n),
                batch * state_chunks,
                heads,
            )
            _chunk_state_fwd_kernel[state_grid](
                hidden_view,
                B_view,
                dt_out,
                dA_cs,
                seq_idx_view,
                states,
                length,
                chunks,
                state_chunks,
                heads,
                groups,
                head_dim,
                state_size,
                chunk_size,
                su_b,
                su_t,
                sB_b,
                sB_t,
                sSeq_b,
                HAS_SEQ_IDX=has_seq_idx,
                BLOCK_L=block_sub,
                BLOCK_P=block_p,
                BLOCK_N=block_n,
            )

        final_state = (
            torch.empty((batch, heads, head_dim, state_size), device=device, dtype=torch.float32)
            if want_final
            else states.new_empty(0)
        )
        pass_grid = (triton.cdiv(pn, _STATE_PASS_BLOCK), batch, heads)
        _state_passing_fwd_kernel[pass_grid](
            states,
            dA_cs,
            seq_idx_view,
            init_contig if has_init else A,
            final_state,
            length,
            chunks,
            heads,
            pn,
            chunk_size,
            sSeq_b,
            HAS_INIT_STATES=has_init,
            HAS_SEQ_IDX=has_seq_idx,
            RETURN_FINAL_STATES=want_final,
            BLOCK_PN=_STATE_PASS_BLOCK,
        )

        CB = torch.empty((bc_count, groups, l_round, l_round), device=device, dtype=torch.float32)
        _chunk_cb_fwd_kernel[(num_tiles, bc_count, groups)](
            B_view,
            C_view,
            CB,
            length,
            chunks,
            groups,
            state_size,
            chunk_size,
            l_round,
            sB_b,
            sB_t,
            sC_b,
            sC_t,
            BLOCK_SUB=block_sub,
            BLOCK_N=block_n,
        )

        output = torch.empty((batch, length, heads, head_dim), device=device, dtype=torch.float32)
        carried = max(length - chunk_size, 0)
        aux_bytes = CB.nbytes + batch * carried * heads * head_dim * output.element_size()
        save_aux = retain_aux and any(ctx.needs_input_grad[:8]) and aux_bytes <= MAX_SCAN_AUX_BYTES
        y_off = (
            torch.empty((batch, carried, heads, head_dim), device=device, dtype=torch.float32)
            if save_aux and carried
            else None
        )
        save_y_off = y_off is not None
        out_grid = (num_sub * triton.cdiv(head_dim, block_p), bc_count, heads)
        _chunk_scan_out_fwd_kernel[out_grid](
            hidden_view,
            C_view,
            CB,
            D,
            dt_out,
            a_out,
            dA_cs,
            seq_idx_view,
            states,
            output,
            y_off if save_y_off else output,
            length,
            chunks,
            heads,
            groups,
            head_dim,
            state_size,
            chunk_size,
            l_round,
            su_b,
            su_t,
            sC_b,
            sC_t,
            sSeq_b,
            HAS_INIT_STATES=has_init,
            HAS_SEQ_IDX=has_seq_idx,
            SAVE_Y_OFF=save_y_off,
            BLOCK_SUB=block_sub,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            num_warps=8,
            num_stages=1,
        )
        ctx.save_for_backward(
            hidden_view,
            dt_view,
            A,
            B_view,
            C_view,
            D,
            dt_bias,
            dt_out,
            a_out,
            dA_cs,
            states,
            init_contig,
            seq_idx_view,
            CB if save_aux else None,
            y_off,
        )
        ctx.strides = (su_b, su_t, sdt_b, sdt_t, sB_b, sB_t, sC_b, sC_t, sSeq_b)
        ctx.has_init = has_init
        ctx.has_seq_idx = has_seq_idx
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = bool(dt_softplus)
        ctx.dt_limit = (dt_min, dt_max)
        ctx.bwd_precision = nemotron_scan_bwd_precision()
        return output, final_state

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor | None, d_final_state: torch.Tensor | None):
        (
            hidden_view,
            dt_view,
            A,
            B_view,
            C_view,
            D,
            dt_bias,
            dt_out,
            a_out,
            dA_cs,
            states,
            init_contig,
            seq_idx_view,
            saved_cb,
            saved_y_off,
        ) = ctx.saved_tensors
        su_b, su_t, sdt_b, sdt_t, sB_b, sB_t, sC_b, sC_t, sSeq_b = ctx.strides
        batch, length, heads, head_dim = hidden_view.shape
        groups, state_size = B_view.shape[2:]
        heads_per_group = heads // groups
        chunk_size = ctx.chunk_size
        has_seq_idx = ctx.has_seq_idx
        device = hidden_view.device
        dt_min, dt_max = ctx.dt_limit
        input_shape = (batch, length, ctx.conv_width) if ctx.conv_width is not None else hidden_view.shape

        if length == 0:
            write_dinit = bool(ctx.has_init and ctx.needs_input_grad[7])
            d_init = (
                (d_final_state.to(init_contig.dtype) if d_final_state is not None else torch.zeros_like(init_contig))
                if write_dinit
                else None
            )
            return (
                hidden_view.new_empty(input_shape) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(dt_view) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(A) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(B_view) if ctx.needs_input_grad[3] else None,
                torch.zeros_like(C_view) if ctx.needs_input_grad[4] else None,
                torch.zeros_like(D) if ctx.needs_input_grad[5] else None,
                torch.zeros_like(dt_bias) if ctx.needs_input_grad[6] else None,
                d_init,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        chunks = triton.cdiv(length, chunk_size)
        bc_count = batch * chunks

        if dout is None:
            dout_view = torch.zeros((batch, length, heads, head_dim), device=device, dtype=torch.float32)
            sdy_b, sdy_t = dout_view.stride(0), dout_view.stride(1)
        else:
            dout_view, sdy_b, sdy_t = _prepare_4d(dout)
        has_dfinal = d_final_state is not None
        dfinal_contig = d_final_state.contiguous() if has_dfinal else A

        block_sub = _tile_size(chunk_size, _MAX_SUB_TILE)
        block_p = _tile_size(head_dim, _MAX_HEAD_TILE)
        block_n = _tile_size(state_size, _MAX_STATE_TILE)
        l_pad = triton.next_power_of_2(chunk_size)
        num_sub = triton.cdiv(chunk_size, block_sub)
        l_round = num_sub * block_sub
        num_tiles = num_sub * (num_sub + 1) // 2
        num_off = num_sub * (num_sub - 1) // 2
        pn = head_dim * state_size
        num_pn = triton.cdiv(pn, _STATE_PASS_BLOCK)

        write_dinit = bool(ctx.has_init and ctx.needs_input_grad[7])
        dstate_chunks = chunks if write_dinit else max(0, chunks - 1)
        c_offset = 0 if write_dinit else 1
        dstates = torch.empty((batch, chunks, heads, head_dim, state_size), device=device, dtype=torch.float32)
        if dstate_chunks > 0:
            state_grid = (
                triton.cdiv(head_dim, block_p) * triton.cdiv(state_size, block_n),
                batch * dstate_chunks,
                heads,
            )
            _chunk_bwd_dstates_kernel[state_grid](
                dout_view,
                C_view,
                dA_cs,
                seq_idx_view,
                dstates,
                length,
                chunks,
                dstate_chunks,
                c_offset,
                heads,
                groups,
                head_dim,
                state_size,
                chunk_size,
                sdy_b,
                sdy_t,
                sC_b,
                sC_t,
                sSeq_b,
                BWD_PRECISION=ctx.bwd_precision,
                HAS_SEQ_IDX=has_seq_idx,
                BLOCK_L=block_sub,
                BLOCK_P=block_p,
                BLOCK_N=block_n,
            )

        d_init = torch.empty_like(init_contig) if write_dinit else None
        dg_part = torch.empty((batch, chunks, heads, num_pn), device=device, dtype=torch.float32)
        pass_grid = (num_pn, batch, heads)
        _state_passing_bwd_kernel[pass_grid](
            states,
            dstates,
            dA_cs,
            seq_idx_view,
            dfinal_contig,
            d_init if write_dinit else dstates,
            dg_part,
            length,
            chunks,
            heads,
            pn,
            num_pn,
            chunk_size,
            sSeq_b,
            HAS_DFINAL=has_dfinal,
            WRITE_DINIT=write_dinit,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_PN=_STATE_PASS_BLOCK,
        )

        if saved_cb is not None:
            CB = saved_cb
        else:
            CB = torch.empty((bc_count, groups, l_round, l_round), device=device, dtype=torch.float32)
            _chunk_cb_fwd_kernel[(num_tiles, bc_count, groups)](
                B_view,
                C_view,
                CB,
                length,
                chunks,
                groups,
                state_size,
                chunk_size,
                l_round,
                sB_b,
                sB_t,
                sC_b,
                sC_t,
                BLOCK_SUB=block_sub,
                BLOCK_N=block_n,
            )

        need_da = bool(ctx.needs_input_grad[2])
        need_dd = bool(ctx.needs_input_grad[5])
        need_ddt_bias = bool(ctx.needs_input_grad[6])
        has_saved_y_off = saved_y_off is not None

        num_p = triton.cdiv(head_dim, block_p)
        d_hidden = hidden_view.new_empty(input_shape)
        partials = _scan_partials(device, bc_count * heads, num_p, chunk_size)
        w_state, w_off, ddelta_x = partials.unbind()
        dD_part = (
            torch.empty((bc_count, heads, num_sub * num_p), device=device, dtype=torch.float32) if need_dd else w_state
        )

        _chunk_bwd_dx_kernel[(num_sub * num_p, bc_count, heads)](
            hidden_view,
            dout_view,
            B_view,
            C_view,
            CB,
            D,
            dt_out,
            a_out,
            dA_cs,
            seq_idx_view,
            states,
            dstates,
            saved_y_off if has_saved_y_off else states,
            d_hidden,
            w_state,
            w_off,
            ddelta_x,
            dD_part,
            length,
            chunks,
            heads,
            groups,
            head_dim,
            state_size,
            chunk_size,
            l_round,
            num_sub,
            num_p,
            su_b,
            su_t,
            sdy_b,
            sdy_t,
            sB_b,
            sB_t,
            sC_b,
            sC_t,
            sSeq_b,
            d_hidden.stride(1),
            HAS_INIT_STATES=ctx.has_init,
            HAS_DFINAL=has_dfinal,
            HAS_SAVED_Y_OFF=has_saved_y_off,
            NEED_DD=need_dd,
            BWD_PRECISION=ctx.bwd_precision,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SUB=block_sub,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=1,
        )
        if num_p > 1:
            w_state, w_off, ddelta_x = partials.sum(dim=2).unbind()
        del partials

        q_splits = 1 if bc_count >= _DG_SPLIT_CHUNK_THRESHOLD else min(heads_per_group, _MAX_Q_SPLITS)
        q_step = triton.cdiv(heads_per_group, q_splits)
        # Only lower-triangular tiles feed dB and dC. Keep the split reduction on that same packed layout.
        dG_splits = torch.empty(
            (q_splits, bc_count, groups, num_tiles, block_sub, block_sub), device=device, dtype=torch.float32
        )
        # Every off-diagonal tile contributes two vectors and a scalar. Keep each slot 16-byte aligned.
        slot_size = 2 * block_sub + 4
        da_stride = l_round + num_off * slot_size
        da_parts = torch.empty((bc_count, heads, da_stride), device=device, dtype=torch.float32)

        _chunk_bwd_dG_kernel[(num_tiles * q_splits, bc_count, groups)](
            hidden_view,
            dout_view,
            CB,
            dt_out,
            a_out,
            seq_idx_view,
            dG_splits,
            da_parts,
            length,
            chunks,
            heads,
            groups,
            head_dim,
            chunk_size,
            l_round,
            num_tiles,
            bc_count,
            q_splits,
            q_step,
            su_b,
            su_t,
            sdy_b,
            sdy_t,
            sSeq_b,
            BWD_PRECISION=ctx.bwd_precision,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SUB=block_sub,
            BLOCK_P=block_p,
            DA_STRIDE=da_stride,
            SLOT_SIZE=slot_size,
            num_warps=8,
            num_stages=1,
        )
        del CB

        dG = dG_splits if q_splits == 1 else dG_splits.sum(dim=0)
        del dG_splits

        ddt = torch.empty((batch, length, heads), device=device, dtype=dt_view.dtype)
        dA_part = torch.empty((bc_count, heads), device=device, dtype=torch.float32) if need_da else dg_part
        ddt_bias_part = (
            torch.empty((bc_count, heads), device=device, dtype=torch.float32) if need_ddt_bias else dg_part
        )
        num_pn_pad = max(1, triton.next_power_of_2(num_pn))
        _chunk_bwd_dt_dA_kernel[(bc_count, heads)](
            dt_view,
            A,
            dt_bias,
            dt_out,
            dg_part,
            w_state,
            w_off,
            da_parts,
            ddelta_x,
            ddt,
            dA_part,
            ddt_bias_part,
            length,
            chunks,
            heads,
            num_pn,
            chunk_size,
            l_round,
            sdt_b,
            sdt_t,
            dt_min,
            dt_max,
            DT_SOFTPLUS=ctx.dt_softplus,
            NEED_DA=need_da,
            NEED_DDT_BIAS=need_ddt_bias,
            NUM_PN_PAD=num_pn_pad,
            L_PAD=l_pad,
            BLOCK_SUB=block_sub,
            DA_STRIDE=da_stride,
            SLOT_SIZE=slot_size,
        )
        del da_parts, dg_part

        if ctx.conv_width is not None:
            # The convolution consumes [dx | dB | dC]. Fill its two remaining slices in place.
            dB, dC = d_hidden.narrow(-1, heads * head_dim, 2 * groups * state_size).chunk(2, dim=-1)
        else:
            dB = B_view.new_empty(B_view.shape)
            dC = C_view.new_empty(C_view.shape)
        dbc_grid = (num_sub * triton.cdiv(state_size, block_n), bc_count, groups)
        _chunk_bwd_dBC_kernel[dbc_grid](
            hidden_view,
            dout_view,
            B_view,
            C_view,
            dt_out,
            dA_cs,
            seq_idx_view,
            states,
            dstates,
            dG,
            dB,
            dC,
            length,
            chunks,
            heads,
            groups,
            head_dim,
            state_size,
            chunk_size,
            num_tiles,
            su_b,
            su_t,
            sdy_b,
            sdy_t,
            sB_b,
            sB_t,
            sC_b,
            sC_t,
            sSeq_b,
            dB.stride(1),
            HAS_INIT_STATES=ctx.has_init,
            HAS_DFINAL=has_dfinal,
            BWD_PRECISION=ctx.bwd_precision,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_SUB=block_sub,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            num_warps=8,
            num_stages=1,
        )
        del dG

        dA = dA_part.sum(0).to(A.dtype) if need_da else None
        dD = dD_part.sum(dim=(0, 2)).to(D.dtype) if need_dd else None
        ddt_bias = ddt_bias_part.sum(0).to(dt_view.dtype).to(dt_bias.dtype) if need_ddt_bias else None
        return (
            d_hidden if ctx.needs_input_grad[0] else None,
            ddt if ctx.needs_input_grad[1] else None,
            dA,
            dB if ctx.needs_input_grad[3] else None,
            dC if ctx.needs_input_grad[4] else None,
            dD,
            ddt_bias,
            d_init,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def mamba_grouped_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor | None,
    C: torch.Tensor | None,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None = None,
    *,
    return_final_states: bool = True,
    conv_layout: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group IEEE fp32 scan with optional document isolation. With ``conv_layout=(groups, state_size)``,
    pass the convolution's ``[x | B | C]`` as one tensor so backward needs no concatenation."""
    # Function.forward itself always runs with autograd disabled. Only a grad-tracked
    # frozen mixer without recurrent state trades storage for the two backward products.
    retain_aux = (
        torch.is_grad_enabled()
        and not return_final_states
        and initial_states is None
        and not (A.requires_grad or D.requires_grad or dt_bias.requires_grad)
    )
    return _MambaChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        chunk_size,
        dt_softplus,
        dt_limit,
        seq_idx,
        return_final_states,
        retain_aux,
        conv_layout,
    )


def warm_mamba_chunk_scan_kernels(
    device: torch.device,
    *,
    heads: int = 64,
    head_dim: int = 64,
    state_size: int = 128,
    groups: int = 8,
    chunk_size: int = 128,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
    d_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    softplus_only: bool = False,
    combined_input: bool = False,
) -> None:
    """Precompile forward and backward scan specializations (plain and ``seq_idx``) on ``device`` so no step compiles
    a kernel. Rank-local."""
    layout = (
        device,
        heads,
        head_dim,
        state_size,
        groups,
        chunk_size,
        d_dtype,
        dt_bias_dtype,
        combined_input,
        nemotron_scan_bwd_precision(),
    )
    pending = [
        (dtype, chunks_target, softplus)
        for dtype in dict.fromkeys(dtypes)
        for chunks_target, softplus in _WARM_SHAPES
        if (softplus or not softplus_only) and (*layout, dtype, chunks_target, softplus) not in _warmed_keys
    ]
    if not pending:
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
        A = -torch.ones(heads, device=device, dtype=torch.float32, requires_grad=True)
        D = torch.ones(heads, device=device, dtype=d_dtype, requires_grad=True)
        dt_bias = torch.zeros(heads, device=device, dtype=dt_bias_dtype, requires_grad=True)
        for dtype, chunks_target, softplus in pending:
            # The short case is the smallest two-chunk scan that can retain the carried projection.
            actual_len = (chunks_target - 1) * chunk_size + 1
            opts = {"device": device, "dtype": dtype, "requires_grad": True}
            dt = torch.zeros((1, actual_len, heads), **opts)
            if combined_input:
                # Match B/C and gradient pointer alignment even for odd state widths.
                hidden = torch.zeros((1, actual_len, heads * head_dim + 2 * groups * state_size), **opts)
                B = C = None
                scan_kwargs = {"conv_layout": (groups, state_size)}
            else:
                hidden = torch.zeros((1, actual_len, heads, head_dim), **opts)
                B = torch.zeros((1, actual_len, groups, state_size), **opts)
                C = torch.zeros((1, actual_len, groups, state_size), **opts)
                scan_kwargs = {}
            split = max(1, actual_len // 2)
            warm_seq_idx = torch.cat(
                [
                    torch.zeros(split, device=device, dtype=torch.int32),
                    torch.ones(actual_len - split, device=device, dtype=torch.int32),
                ]
            ).unsqueeze(0)
            for seq_arg in (None, warm_seq_idx):
                if seq_arg is not None:
                    mark_canonical_seq_idx(seq_arg)
                # Frozen inputs need both dx variants, with and without the saved state projection.
                for train_static, ret_final in ((False, False), (False, True), (True, True)):
                    A_cur = A if train_static else A.detach()
                    D_cur = D if train_static else D.detach()
                    dtb_cur = dt_bias if train_static else dt_bias.detach()
                    out, _ = mamba_grouped_chunk_scan(
                        hidden,
                        dt,
                        A_cur,
                        B,
                        C,
                        chunk_size,
                        D_cur,
                        dtb_cur,
                        None,
                        softplus,
                        (0.0, float("inf")),
                        seq_idx=seq_arg,
                        return_final_states=ret_final,
                        **scan_kwargs,
                    )
                    targets = tuple(
                        t for t in (hidden, dt, A_cur, B, C, D_cur, dtb_cur) if t is not None and t.requires_grad
                    )
                    torch.autograd.grad(out.sum(), targets)
            _warmed_keys.add((*layout, dtype, chunks_target, softplus))
