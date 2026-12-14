"""Rowwise E4M3 casts, fused softcapped SwiGLU-to-E4M3, and Triton FP8 grouped GEMMs for SM90+ and SM120."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["total_rows"])
def cast_fp8_rows_kernel(
    x_ptr,
    ids_ptr,
    weight_scales_ptr,
    out_ptr,
    scales_ptr,
    total_rows,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAX: tl.constexpr,
    HAS_WEIGHT_SCALES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < total_rows
    if HAS_WEIGHT_SCALES:
        experts = tl.load(ids_ptr + rows, mask=row_mask, other=0).to(tl.int64)

    cols = tl.arange(0, BLOCK_K)
    if K <= BLOCK_K:
        col_mask = cols < K
        mask = row_mask[:, None] & col_mask[None, :]
        offsets = rows[:, None] * K + cols[None, :]
        values = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT_SCALES:
            ws = tl.load(
                weight_scales_ptr + experts[:, None] * K + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            values = values * ws
        peak = tl.max(tl.abs(values), axis=1)
        scale = tl.where(peak == 0.0, 1.0, peak / MAX)
        encoded = tl.clamp(values / scale[:, None], -MAX, MAX, propagate_nan=tl.PropagateNan.ALL)
        tl.store(out_ptr + offsets, encoded.to(tl.float8e4nv), mask=mask)
        tl.store(scales_ptr + rows, scale, mask=row_mask)
    else:
        maxima = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            c = k0 + cols
            mask = row_mask[:, None] & (c[None, :] < K)
            v = tl.load(x_ptr + rows[:, None] * K + c[None, :], mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT_SCALES:
                ws = tl.load(
                    weight_scales_ptr + experts[:, None] * K + c[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                v = v * ws
            maxima = tl.maximum(maxima, tl.abs(v))
        peak = tl.max(maxima, axis=1)
        scale = tl.where(peak == 0.0, 1.0, peak / MAX)
        tl.store(scales_ptr + rows, scale, mask=row_mask)
        for k0 in range(0, K, BLOCK_K):
            c = k0 + cols
            mask = row_mask[:, None] & (c[None, :] < K)
            offsets = rows[:, None] * K + c[None, :]
            v = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT_SCALES:
                ws = tl.load(
                    weight_scales_ptr + experts[:, None] * K + c[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                v = v * ws
            encoded = tl.clamp(v / scale[:, None], -MAX, MAX, propagate_nan=tl.PropagateNan.ALL)
            tl.store(out_ptr + offsets, encoded.to(tl.float8e4nv), mask=mask)


@triton.jit(do_not_specialize=["total_rows", "gate_softcap", "up_softcap"])
def softcapped_swiglu_fp8_fwd_kernel(
    gate_up_ptr,
    out_fp8_ptr,
    scales_ptr,
    total_rows,
    gate_softcap,
    up_softcap,
    H: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MAX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < total_rows
    cols = tl.arange(0, BLOCK_H)
    if H <= BLOCK_H:
        col_mask = cols < H
        mask = row_mask[:, None] & col_mask[None, :]
        src_base = rows[:, None] * (2 * H) + cols[None, :]
        g0 = tl.load(gate_up_ptr + src_base, mask=mask, other=0.0).to(tl.float32)
        u0 = tl.load(gate_up_ptr + src_base + H, mask=mask, other=0.0).to(tl.float32)
        g = gate_softcap * (2.0 * tl.sigmoid(2.0 * (g0 / gate_softcap)) - 1.0)
        s = tl.sigmoid(g0)
        u = up_softcap * (2.0 * tl.sigmoid(2.0 * (u0 / up_softcap)) - 1.0)
        act = tl.where(mask, g * s * u, 0.0)
        peak = tl.max(tl.abs(act), axis=1)
        scale = tl.where(peak == 0.0, 1.0, peak / MAX)
        encoded = tl.clamp(act / scale[:, None], -MAX, MAX, propagate_nan=tl.PropagateNan.ALL)
        tl.store(out_fp8_ptr + rows[:, None] * H + cols[None, :], encoded.to(tl.float8e4nv), mask=mask)
        tl.store(scales_ptr + rows, scale, mask=row_mask)
    else:
        maxima = tl.zeros((BLOCK_R, BLOCK_H), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            c = h0 + cols
            mask = row_mask[:, None] & (c[None, :] < H)
            src_base = rows[:, None] * (2 * H) + c[None, :]
            g0 = tl.load(gate_up_ptr + src_base, mask=mask, other=0.0).to(tl.float32)
            u0 = tl.load(gate_up_ptr + src_base + H, mask=mask, other=0.0).to(tl.float32)
            act = tl.where(
                mask,
                (gate_softcap * (2.0 * tl.sigmoid(2.0 * (g0 / gate_softcap)) - 1.0))
                * tl.sigmoid(g0)
                * (up_softcap * (2.0 * tl.sigmoid(2.0 * (u0 / up_softcap)) - 1.0)),
                0.0,
            )
            maxima = tl.maximum(maxima, tl.abs(act))
        peak = tl.max(maxima, axis=1)
        scale = tl.where(peak == 0.0, 1.0, peak / MAX)
        tl.store(scales_ptr + rows, scale, mask=row_mask)
        for h0 in range(0, H, BLOCK_H):
            c = h0 + cols
            mask = row_mask[:, None] & (c[None, :] < H)
            src_base = rows[:, None] * (2 * H) + c[None, :]
            g0 = tl.load(gate_up_ptr + src_base, mask=mask, other=0.0).to(tl.float32)
            u0 = tl.load(gate_up_ptr + src_base + H, mask=mask, other=0.0).to(tl.float32)
            act = (
                (gate_softcap * (2.0 * tl.sigmoid(2.0 * (g0 / gate_softcap)) - 1.0))
                * tl.sigmoid(g0)
                * (up_softcap * (2.0 * tl.sigmoid(2.0 * (u0 / up_softcap)) - 1.0))
            )
            encoded = tl.clamp(act / scale[:, None], -MAX, MAX, propagate_nan=tl.PropagateNan.ALL)
            tl.store(out_fp8_ptr + rows[:, None] * H + c[None, :], encoded.to(tl.float8e4nv), mask=mask)


@triton.jit
def fp8_grouped_fwd_kernel(
    x_ptr,
    sx_ptr,
    weight_ptr,
    w_scales_ptr,
    ends_ptr,
    out_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Grouped E4M3 forward: ``out = (X8 @ W8.T) * sx[:, None] * sw[e, None, :]`` for ``W8[E, N, K]``."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    tile = pid // n_tiles
    groups = tl.arange(0, E_PAD)
    limits = tl.load(ends_ptr + groups, mask=groups < E, other=0)
    expert = tl.sum(((groups < E) & (tile >= tl.cdiv(limits, BM) + groups + 1)).to(tl.int32), axis=0)
    if expert >= E:
        return
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends_ptr + expert)
    first = start + (tile - tl.cdiv(start, BM) - expert) * BM
    if first >= end:
        return

    rows = (first + tl.arange(0, BM)).to(tl.int64)
    cols = ((pid % n_tiles) * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < end
    col_mask = cols < N
    w_base = weight_ptr + expert.to(tl.int64) * N * K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        a = tl.load(x_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_base + cols[None, :] * K + k[:, None], mask=col_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

    sx = tl.load(sx_ptr + rows, mask=row_mask, other=0.0)
    sw = tl.load(w_scales_ptr + expert.to(tl.int64) * N + cols, mask=col_mask, other=0.0)
    scaled = acc * sx[:, None] * sw[None, :]
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], scaled.to(out_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def fp8_grouped_dgrad_kernel(
    dy_ptr,
    sy_ptr,
    weight_ptr,
    ends_ptr,
    dx_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Grouped E4M3 dgrad: ``dx = (dY8 @ W8) * sy[:, None]`` for ``W8[E, K, N]`` (``w_scales`` folded into ``dY8``)."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    tile = pid // n_tiles
    groups = tl.arange(0, E_PAD)
    limits = tl.load(ends_ptr + groups, mask=groups < E, other=0)
    expert = tl.sum(((groups < E) & (tile >= tl.cdiv(limits, BM) + groups + 1)).to(tl.int32), axis=0)
    if expert >= E:
        return
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends_ptr + expert)
    first = start + (tile - tl.cdiv(start, BM) - expert) * BM
    if first >= end:
        return

    rows = (first + tl.arange(0, BM)).to(tl.int64)
    cols = ((pid % n_tiles) * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < end
    col_mask = cols < N
    w_base = weight_ptr + expert.to(tl.int64) * K * N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        a = tl.load(dy_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_base + k[:, None] * N + cols[None, :], mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

    sy = tl.load(sy_ptr + rows, mask=row_mask, other=0.0)
    tl.store(dx_ptr + rows[:, None] * N + cols[None, :], (acc * sy[:, None]).to(dx_ptr.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def fp8_grouped_dgrad_bf16_kernel(
    dy_ptr,
    weight_ptr,
    w_scales_ptr,
    ends_ptr,
    dx_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Grouped dgrad ``(dY * w_scales[e]) @ W8`` via pipelined bf16 TC without E4M3 transpose stalls on SM90."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    tile = pid // n_tiles
    groups = tl.arange(0, E_PAD)
    limits = tl.load(ends_ptr + groups, mask=groups < E, other=0)
    expert = tl.sum(((groups < E) & (tile >= tl.cdiv(limits, BM) + groups + 1)).to(tl.int32), axis=0)
    if expert >= E:
        return
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends_ptr + expert)
    first = start + (tile - tl.cdiv(start, BM) - expert) * BM
    if first >= end:
        return

    rows = (first + tl.arange(0, BM)).to(tl.int64)
    cols = ((pid % n_tiles) * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < end
    col_mask = cols < N
    w_base = weight_ptr + expert.to(tl.int64) * K * N
    ws_base = w_scales_ptr + expert.to(tl.int64) * K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        a = tl.load(dy_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0).to(
            tl.float32
        )
        ws = tl.load(ws_base + k, mask=k_mask, other=0.0).to(tl.float32)
        a_scaled = (a * ws[None, :]).to(tl.bfloat16)
        b = tl.load(w_base + k[:, None] * N + cols[None, :], mask=k_mask[:, None] & col_mask[None, :], other=0.0).to(
            tl.bfloat16
        )
        acc = tl.dot(a_scaled, b, acc)

    tl.store(
        dx_ptr + rows[:, None] * N + cols[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def build_grouped_tile_table_kernel(
    ends_ptr,
    tile_ends_ptr,
    total_m_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    BM: tl.constexpr,
):
    """Build prefix sum of exact active-expert M-tiles on device with zero host syncs."""
    groups = tl.arange(0, E_PAD)
    valid = groups < E
    end = tl.load(ends_ptr + groups, mask=valid, other=0)
    start = tl.load(ends_ptr + groups - 1, mask=valid & (groups > 0), other=0)
    counts = tl.where(valid, tl.maximum(0, end - start), 0)
    m_tiles = tl.cdiv(counts, BM)
    tile_ends = tl.cumsum(m_tiles, axis=0)
    tl.store(tile_ends_ptr + groups, tile_ends, mask=valid)
    tl.store(total_m_ptr, tl.sum(m_tiles, axis=0))


@triton.jit
def fp8_grouped_fwd_exact_kernel(
    x_ptr,
    sx_ptr,
    weight_ptr,
    w_scales_ptr,
    ends_ptr,
    tile_ends_ptr,
    total_m_ptr,
    out_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Grouped E4M3 forward using exact active-expert tile table (zero empty-expert CTAs)."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    total_m = tl.load(total_m_ptr)
    total_tiles = total_m * n_tiles
    if pid >= total_tiles:
        return
    if GROUP_M > 1:
        width = GROUP_M * n_tiles
        group_id = pid // width
        first_m = group_id * GROUP_M
        group_m = tl.minimum(total_m - first_m, GROUP_M)
        in_group = pid % width
        n_tile = in_group // group_m
        m_tile = first_m + (in_group % group_m)
    else:
        m_tile = pid // n_tiles
        n_tile = pid % n_tiles

    groups = tl.arange(0, E_PAD)
    valid_e = groups < E
    tile_ends = tl.load(tile_ends_ptr + groups, mask=valid_e, other=total_m)
    expert = tl.sum((valid_e & (m_tile >= tile_ends)).to(tl.int32), axis=0)
    if expert >= E:
        return
    prev_tile_end = tl.load(tile_ends_ptr + expert - 1, mask=expert > 0, other=0)
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends_ptr + expert)
    first = start + (m_tile - prev_tile_end) * BM

    rows = (first + tl.arange(0, BM)).to(tl.int64)
    cols = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < end
    col_mask = cols < N
    w_base = weight_ptr + expert.to(tl.int64) * N * K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        a = tl.load(x_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_base + cols[None, :] * K + k[:, None], mask=col_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

    sx = tl.load(sx_ptr + rows, mask=row_mask, other=0.0)
    sw = tl.load(w_scales_ptr + expert.to(tl.int64) * N + cols, mask=col_mask, other=0.0)
    scaled = acc * sx[:, None] * sw[None, :]
    tl.store(
        out_ptr + rows[:, None] * N + cols[None, :],
        scaled.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def fp8_grouped_fwd_persistent_kernel(
    x_ptr,
    sx_ptr,
    weight_ptr,
    w_scales_ptr,
    ends_ptr,
    tile_ends_ptr,
    total_m_ptr,
    out_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_CTAS: tl.constexpr,
):
    """Persistent-CTA grouped E4M3 forward over exact active-expert tile queue."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    total_m = tl.load(total_m_ptr)
    total_tiles = total_m * n_tiles
    if pid >= total_tiles:
        return
    groups = tl.arange(0, E_PAD)
    valid_e = groups < E
    tile_ends = tl.load(tile_ends_ptr + groups, mask=valid_e, other=total_m)
    width = GROUP_M * n_tiles

    for idx in range(pid, total_tiles, NUM_CTAS):
        if GROUP_M > 1:
            group_id = idx // width
            first_m = group_id * GROUP_M
            group_m = tl.minimum(total_m - first_m, GROUP_M)
            in_group = idx % width
            n_tile = in_group // group_m
            m_tile = first_m + (in_group % group_m)
        else:
            m_tile = idx // n_tiles
            n_tile = idx % n_tiles

        expert = tl.sum((valid_e & (m_tile >= tile_ends)).to(tl.int32), axis=0)
        prev_tile_end = tl.load(tile_ends_ptr + expert - 1, mask=expert > 0, other=0)
        start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
        end = tl.load(ends_ptr + expert)
        first = start + (m_tile - prev_tile_end) * BM

        rows = (first + tl.arange(0, BM)).to(tl.int64)
        cols = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
        row_mask = rows < end
        col_mask = cols < N
        w_base = weight_ptr + expert.to(tl.int64) * N * K
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            k_mask = k < K
            a = tl.load(x_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(w_base + cols[None, :] * K + k[:, None], mask=col_mask[None, :] & k_mask[:, None], other=0.0)
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

        sx = tl.load(sx_ptr + rows, mask=row_mask, other=0.0)
        sw = tl.load(w_scales_ptr + expert.to(tl.int64) * N + cols, mask=col_mask, other=0.0)
        scaled = acc * sx[:, None] * sw[None, :]
        tl.store(
            out_ptr + rows[:, None] * N + cols[None, :],
            scaled.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )


@triton.jit
def fp8_grouped_dgrad_exact_kernel(
    dy_ptr,
    sy_ptr,
    weight_ptr,
    ends_ptr,
    tile_ends_ptr,
    total_m_ptr,
    dx_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Grouped E4M3 dgrad using exact active-expert tile table."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    total_m = tl.load(total_m_ptr)
    total_tiles = total_m * n_tiles
    if pid >= total_tiles:
        return
    if GROUP_M > 1:
        width = GROUP_M * n_tiles
        group_id = pid // width
        first_m = group_id * GROUP_M
        group_m = tl.minimum(total_m - first_m, GROUP_M)
        in_group = pid % width
        n_tile = in_group // group_m
        m_tile = first_m + (in_group % group_m)
    else:
        m_tile = pid // n_tiles
        n_tile = pid % n_tiles

    groups = tl.arange(0, E_PAD)
    valid_e = groups < E
    tile_ends = tl.load(tile_ends_ptr + groups, mask=valid_e, other=total_m)
    expert = tl.sum((valid_e & (m_tile >= tile_ends)).to(tl.int32), axis=0)
    if expert >= E:
        return
    prev_tile_end = tl.load(tile_ends_ptr + expert - 1, mask=expert > 0, other=0)
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends_ptr + expert)
    first = start + (m_tile - prev_tile_end) * BM

    rows = (first + tl.arange(0, BM)).to(tl.int64)
    cols = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
    row_mask = rows < end
    col_mask = cols < N
    w_base = weight_ptr + expert.to(tl.int64) * K * N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        a = tl.load(dy_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_base + k[:, None] * N + cols[None, :], mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

    sy = tl.load(sy_ptr + rows, mask=row_mask, other=0.0)
    tl.store(
        dx_ptr + rows[:, None] * N + cols[None, :],
        (acc * sy[:, None]).to(dx_ptr.dtype.element_ty),
        mask=row_mask[:, None] & col_mask[None, :],
    )


@triton.jit
def fp8_grouped_dgrad_persistent_kernel(
    dy_ptr,
    sy_ptr,
    weight_ptr,
    ends_ptr,
    tile_ends_ptr,
    total_m_ptr,
    dx_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_CTAS: tl.constexpr,
):
    """Persistent-CTA grouped E4M3 dgrad over exact active-expert tile queue."""
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BN)
    total_m = tl.load(total_m_ptr)
    total_tiles = total_m * n_tiles
    if pid >= total_tiles:
        return
    groups = tl.arange(0, E_PAD)
    valid_e = groups < E
    tile_ends = tl.load(tile_ends_ptr + groups, mask=valid_e, other=total_m)
    width = GROUP_M * n_tiles

    for idx in range(pid, total_tiles, NUM_CTAS):
        if GROUP_M > 1:
            group_id = idx // width
            first_m = group_id * GROUP_M
            group_m = tl.minimum(total_m - first_m, GROUP_M)
            in_group = idx % width
            n_tile = in_group // group_m
            m_tile = first_m + (in_group % group_m)
        else:
            m_tile = idx // n_tiles
            n_tile = idx % n_tiles

        expert = tl.sum((valid_e & (m_tile >= tile_ends)).to(tl.int32), axis=0)
        prev_tile_end = tl.load(tile_ends_ptr + expert - 1, mask=expert > 0, other=0)
        start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0)
        end = tl.load(ends_ptr + expert)
        first = start + (m_tile - prev_tile_end) * BM

        rows = (first + tl.arange(0, BM)).to(tl.int64)
        cols = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
        row_mask = rows < end
        col_mask = cols < N
        w_base = weight_ptr + expert.to(tl.int64) * K * N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            k_mask = k < K
            a = tl.load(dy_ptr + rows[:, None] * K + k[None, :], mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(w_base + k[:, None] * N + cols[None, :], mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=BK)

        sy = tl.load(sy_ptr + rows, mask=row_mask, other=0.0)
        tl.store(
            dx_ptr + rows[:, None] * N + cols[None, :],
            (acc * sy[:, None]).to(dx_ptr.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )


@triton.jit
def transpose_fp8_3d_kernel(
    src_ptr,
    dst_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_nk = tl.program_id(1)
    k_tiles = tl.cdiv(K, BK)
    pid_n = pid_nk // k_tiles
    pid_k = pid_nk % k_tiles
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    n_mask = offs_n < N
    k_mask = offs_k < K
    base = pid_e.to(tl.int64) * N * K
    tile = tl.load(
        src_ptr + base + offs_n[:, None] * K + offs_k[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0,
    )
    tl.store(
        dst_ptr + base + offs_k[:, None] * N + offs_n[None, :],
        tl.trans(tile),
        mask=k_mask[:, None] & n_mask[None, :],
    )
