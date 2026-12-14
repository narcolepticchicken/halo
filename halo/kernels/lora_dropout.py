"""Lossless 1-bit LoRA masks and grouped projections with optional row-scaled input retention."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_BLOCK_BYTES = 256
_SWAR_BLOCK_U32 = 256
_BWD_BLOCK_U32 = 64
_BWD_BLOCK_ELEMS = 1024
LORA_DX_ROWS = 16
LORA_DX_COLS = 64
_LORA_ADD_ROWS = 32
_LORA_ADD_COLS = 64
_PAIR_TILE = 32
_PAIR_REDUCTION = 64
_PAIR_MAX_STEPS = 128


@triton.jit
def pack_mask_byte(word):
    """Gather the low bit of each little-endian boolean byte into an eight-bit mask."""
    return ((word * tl.full((), 0x0102040810204080, dtype=tl.uint64)) >> 56).to(tl.uint32)


@triton.jit
def _pack_u32_from_u64(ptr, base_u64, mask_u32):
    w0 = tl.load(ptr + base_u64, mask=mask_u32, other=0)
    w1 = tl.load(ptr + base_u64 + 1, mask=mask_u32, other=0)
    w2 = tl.load(ptr + base_u64 + 2, mask=mask_u32, other=0)
    w3 = tl.load(ptr + base_u64 + 3, mask=mask_u32, other=0)
    b0 = pack_mask_byte(w0)
    b1 = pack_mask_byte(w1)
    b2 = pack_mask_byte(w2)
    b3 = pack_mask_byte(w3)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


@triton.jit(do_not_specialize=["n_u32"])
def _pack_bool_masks_swar_u32_kernel(
    m0_ptr,
    m1_ptr,
    m2_ptr,
    out_u32_ptr,
    n_u32,
    COUNT: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    u32_offs = tl.program_id(0).to(tl.int64) * BLOCK_U32 + tl.arange(0, BLOCK_U32).to(tl.int64)
    mask_u32 = u32_offs < n_u32
    base_u64 = u32_offs * 4
    n_u32_i64 = tl.full((), 0, dtype=tl.int64) + n_u32

    if COUNT >= 1:
        tl.store(out_u32_ptr + u32_offs, _pack_u32_from_u64(m0_ptr, base_u64, mask_u32), mask=mask_u32)
    if COUNT >= 2:
        tl.store(
            out_u32_ptr + n_u32_i64 + u32_offs,
            _pack_u32_from_u64(m1_ptr, base_u64, mask_u32),
            mask=mask_u32,
        )
    if COUNT >= 3:
        tl.store(
            out_u32_ptr + 2 * n_u32_i64 + u32_offs,
            _pack_u32_from_u64(m2_ptr, base_u64, mask_u32),
            mask=mask_u32,
        )


@triton.jit(do_not_specialize=["n_elements", "n_bytes"])
def _pack_bool_masks_1bit_kernel(
    m0_ptr,
    m1_ptr,
    m2_ptr,
    out_ptr,
    n_elements,
    n_bytes,
    COUNT: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    byte_offs = tl.program_id(0).to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    byte_mask = byte_offs < n_bytes
    bit_pos = tl.arange(0, 8).to(tl.int64)
    elem_offs = byte_offs[:, None] * 8 + bit_pos[None, :]
    elem_mask = elem_offs < n_elements
    weights = (1 << bit_pos)[None, :].to(tl.int32)
    n_bytes_i64 = tl.full((), 0, dtype=tl.int64) + n_bytes

    if COUNT >= 1:
        vals0 = tl.load(m0_ptr + elem_offs, mask=elem_mask, other=0)
        packed0 = tl.sum(tl.where(vals0 != 0, weights, 0), axis=1).to(tl.uint8)
        tl.store(out_ptr + byte_offs, packed0, mask=byte_mask)
    if COUNT >= 2:
        vals1 = tl.load(m1_ptr + elem_offs, mask=elem_mask, other=0)
        packed1 = tl.sum(tl.where(vals1 != 0, weights, 0), axis=1).to(tl.uint8)
        tl.store(out_ptr + n_bytes_i64 + byte_offs, packed1, mask=byte_mask)
    if COUNT >= 3:
        vals2 = tl.load(m2_ptr + elem_offs, mask=elem_mask, other=0)
        packed2 = tl.sum(tl.where(vals2 != 0, weights, 0), axis=1).to(tl.uint8)
        tl.store(out_ptr + 2 * n_bytes_i64 + byte_offs, packed2, mask=byte_mask)


@triton.jit(do_not_specialize=["n_elements", "n_bytes"])
def _unpack_bool_mask_1bit_kernel(
    packed_ptr,
    out_mask_ptr,
    n_elements,
    n_bytes,
    BLOCK_BYTES: tl.constexpr,
):
    byte_offs = tl.program_id(0).to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    byte_mask = byte_offs < n_bytes
    packed = tl.load(packed_ptr + byte_offs, mask=byte_mask, other=0).to(tl.int32)
    bit_pos = tl.arange(0, 8).to(tl.int32)
    bits = ((packed[:, None] >> bit_pos[None, :]) & 1).to(tl.uint8)
    elem_offs = byte_offs[:, None] * 8 + tl.arange(0, 8).to(tl.int64)[None, :]
    tl.store(out_mask_ptr + elem_offs, bits, mask=elem_offs < n_elements)


@triton.jit(do_not_specialize=["n_elements", "n_bytes"])
def _unpack_and_dropout_mul_fwd_kernel(
    x_ptr,
    packed_ptr,
    out_ptr,
    n_elements,
    n_bytes,
    scale,
    BLOCK_BYTES: tl.constexpr,
):
    byte_offs = tl.program_id(0).to(tl.int64) * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES).to(tl.int64)
    byte_mask = byte_offs < n_bytes
    packed = tl.load(packed_ptr + byte_offs, mask=byte_mask, other=0).to(tl.int32)
    bit_pos = tl.arange(0, 8).to(tl.int32)
    kept = ((packed[:, None] >> bit_pos[None, :]) & 1) != 0
    elem_offs = byte_offs[:, None] * 8 + tl.arange(0, 8).to(tl.int64)[None, :]
    elem_mask = elem_offs < n_elements
    out_dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    zeros = tl.zeros((BLOCK_BYTES, 8), dtype=out_dtype)
    z = tl.where(kept, (x * scale).to(out_dtype), zeros)
    tl.store(out_ptr + elem_offs, z, mask=elem_mask)


@triton.jit(do_not_specialize=["n_u32"])
def _packed_dropout_mul_u32_kernel(
    x_ptr,
    packed_u32_ptr,
    out_ptr,
    n_u32,
    scale,
    COUNT: tl.constexpr,
    BLOCK_U32: tl.constexpr,
    ROW_WIDTH: tl.constexpr = 0,
):
    u32_offs = tl.program_id(0).to(tl.int64) * BLOCK_U32 + tl.arange(0, BLOCK_U32).to(tl.int64)
    u32_mask = u32_offs < n_u32
    bit_pos = tl.arange(0, 32).to(tl.uint32)
    elem_offs = u32_offs[:, None] * 32 + bit_pos[None, :].to(tl.int64)
    elem_mask = u32_mask[:, None]
    out_dtype = out_ptr.dtype.element_ty
    if ROW_WIDTH:
        values = tl.load(x_ptr[0] + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
        if ROW_WIDTH % 32 == 0:
            sx = tl.load(x_ptr[1] + u32_offs // (ROW_WIDTH // 32), mask=u32_mask, other=0.0)[:, None]
        else:
            sx = tl.load(x_ptr[1] + elem_offs // ROW_WIDTH, mask=elem_mask, other=0.0)
        x = (values * sx).to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(x_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    scaled = (x * scale).to(out_dtype)
    zeros = tl.zeros((BLOCK_U32, 32), dtype=out_dtype)
    words = tl.full((), 0, dtype=tl.int64) + n_u32
    for i in tl.static_range(COUNT):
        packed = tl.load(packed_u32_ptr + i * words + u32_offs, mask=u32_mask, other=0)
        kept = ((packed[:, None] >> bit_pos[None, :]) & 1) != 0
        tl.store(out_ptr + i * words * 32 + elem_offs, tl.where(kept, scaled, zeros), mask=elem_mask)


@triton.jit
def _store_dropout_grad(out_ptr, residual_ptr, offs, mask, acc):
    # Autograd adds the frozen gradient only after the adapter sum has rounded to the activation dtype.
    if residual_ptr is not None:
        residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
        acc = (residual.to(tl.float32) + acc.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def lora_dx_tile(DH, A, row, col, rows, WIDTH: tl.constexpr, RANK: tl.constexpr):
    """One rank-wide contraction, rounded before applying the dropout multiplier."""
    k = tl.arange(0, RANK)
    g = tl.load(DH + row * RANK + k[None, :], row < rows, other=0.0)
    a = tl.load(A + k[:, None] * WIDTH + col, col < WIDTH, other=0.0)
    return tl.dot(g, a, out_dtype=tl.float32).to(tl.bfloat16)


@triton.jit
def masked_lora_tile(v, Packed, offset, mask, scale):
    if Packed is not None:
        bits = tl.load(Packed + (offset >> 3), mask, other=0).to(tl.int32)
        keep = ((bits >> ((offset & 7).to(tl.int32))) & 1) != 0
        v = tl.where(keep, v.to(tl.float32) * scale, 0.0).to(tl.bfloat16)
    return v


@triton.jit(do_not_specialize=["rows"])
def _group_dx_kernel(
    DH,
    A,
    Packed,
    Residual,
    Out,
    rows,
    scale,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)[:, None]
    col = tl.program_id(1) * N + tl.arange(0, N)[None, :]
    mask = (row < rows) & (col < WIDTH)
    offset = row * WIDTH + col
    mask_stride = (tl.full((), 0, dtype=tl.int64) + rows) * (WIDTH // 8)
    acc = tl.zeros((M, N), dtype=tl.bfloat16)
    for i in tl.static_range(COUNT):
        v = lora_dx_tile(DH[i], A[i], row, col, rows, WIDTH, RANK)
        v = masked_lora_tile(v, Packed + i * mask_stride, offset, mask, scale)
        acc = v if i == 0 else (acc.to(tl.float32) + v.to(tl.float32)).to(tl.bfloat16)
    _store_dropout_grad(Out, Residual, offset, mask, acc)


def _supports_rank_tile(h: torch.Tensor, weight: torch.Tensor, rank: int) -> bool:
    return (
        weight.is_cuda
        and h.device == weight.device
        and h.dtype == weight.dtype == torch.bfloat16
        and 16 <= rank <= 128
        and rank & (rank - 1) == 0
        and h.is_contiguous()
        and weight.is_contiguous()
    )


def supports_lora_dx(dh: torch.Tensor, weight: torch.Tensor) -> bool:
    """Bound each contraction to one tensor-core tile along the rank dimension."""
    return _supports_rank_tile(dh, weight, weight.size(0))


def group_lora_dx(grads, weights, packed, residual, scale):
    """Read independent adapter tensors in place, summing their masked input gradients in order."""
    rows, width = residual.shape
    out = torch.empty_like(residual)
    grid = (triton.cdiv(rows, LORA_DX_ROWS), triton.cdiv(width, LORA_DX_COLS))
    _group_dx_kernel[grid](
        tuple(grads),
        tuple(weights),
        packed,
        residual,
        out,
        rows,
        scale,
        len(weights),
        width,
        weights[0].size(0),
        LORA_DX_ROWS,
        LORA_DX_COLS,
    )
    return out


@triton.jit(do_not_specialize=["rows", "stride"])
def _group_addmm_kernel(
    H, B, Out, rows, stride, scale, WIDTHS: tl.constexpr, RANK: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)[:, None]
    tile = tl.program_id(1)
    k = tl.arange(0, RANK)
    # Each tile uses a single source pair even when the projections have unequal widths.
    for i in tl.static_range(len(WIDTHS)):
        if (tile >= 0) & (tile < tl.cdiv(WIDTHS[i], N)):
            col = tile * N + tl.arange(0, N)[None, :]
            h = tl.load(H[i] + row * RANK + k[None, :], row < rows, other=0.0)
            b = tl.load(B[i] + col * RANK + k[:, None], col < WIDTHS[i], other=0.0)
            update = tl.dot(h, b, out_dtype=tl.float32)
            mask = (row < rows) & (col < WIDTHS[i])
            dst = Out[i] + row * stride + col
            base = tl.load(dst, mask, other=0.0)
            tl.store(dst, base.to(tl.float32) + scale * update, mask)
        tile -= tl.cdiv(WIDTHS[i], N)


def add_lora_group(outputs, hiddens, weights, scalings, *, packed: bool) -> None:
    """Add independent B projections directly to the adapted prefix of a frozen projection."""
    scale = scalings[0]
    rows, rank = hiddens[0].shape
    if (
        packed
        and 2 <= len(weights) <= 3
        and outputs[0].is_cuda
        and rows
        and 0.5 <= abs(scale) <= 256
        and math.frexp(abs(scale))[0] == 0.5
        and all(s == scale for s in scalings)
        and all(
            h.shape == (rows, rank)
            and y.shape == (rows, b.size(0))
            and b.size(1) == rank
            and y.device == b.device
            and y.stride() == outputs[0].stride()
            and y.stride(1) == 1
            and y.dtype == torch.bfloat16
            and _supports_rank_tile(h, b, rank)
            for y, h, b in zip(outputs, hiddens, weights, strict=True)
        )
    ):
        widths = tuple(b.size(0) for b in weights)
        grid = (triton.cdiv(rows, _LORA_ADD_ROWS), sum(triton.cdiv(w, _LORA_ADD_COLS) for w in widths))
        _group_addmm_kernel[grid](
            tuple(hiddens),
            tuple(weights),
            tuple(outputs),
            rows,
            outputs[0].stride(0),
            scale,
            widths,
            rank,
            _LORA_ADD_ROWS,
            _LORA_ADD_COLS,
            num_warps=4,
        )
    else:
        for y, h, b, s in zip(outputs, hiddens, weights, scalings, strict=True):
            y.addmm_(h, b.t(), beta=1.0, alpha=s)


@triton.jit(do_not_specialize=["strides", "rows"])
def _paired_lora_grads_kernel(
    G,
    H,
    B,
    DH,
    DB,
    strides,
    rows,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    block = tl.program_id(0)
    tile = tl.program_id(1)
    if block % 2 == 0:
        grad, hidden, weight, dh, stride = G[0], H[0], B[0], DH[0], strides[0]
    else:
        grad, hidden, weight, dh, stride = G[1], H[1], B[1], DH[1], strides[1]
    rank = (block // 2) * N + tl.arange(0, N)[None, :]
    acc = tl.zeros((M, N), dtype=tl.float32)
    # Start the longer dB reductions first so they can overlap the independent dH tiles.
    if tile < tl.cdiv(WIDTH, M):
        col = tile * M + tl.arange(0, M)[:, None]
        for start in tl.range(0, rows, K):
            row = start + tl.arange(0, K).to(tl.int64)
            g = tl.load(grad + row[None, :] * stride + col, (row[None, :] < rows) & (col < WIDTH), other=0.0)
            h = tl.load(hidden + row[:, None] * RANK + rank, row[:, None] < rows, other=0.0)
            acc = tl.dot(g, h, acc=acc, out_dtype=tl.float32)
        tl.store(DB + ((block % 2) * WIDTH + col) * RANK + rank, acc.to(tl.bfloat16), col < WIDTH)
    else:
        row = (tile - tl.cdiv(WIDTH, M)) * M + tl.arange(0, M).to(tl.int64)[:, None]
        for start in tl.range(0, WIDTH, K):
            col = start + tl.arange(0, K)
            g = tl.load(grad + row * stride + col[None, :], (row < rows) & (col[None, :] < WIDTH), other=0.0)
            b = tl.load(weight + col[:, None] * RANK + rank, col[:, None] < WIDTH, other=0.0)
            acc = tl.dot(g, b, acc=acc, out_dtype=tl.float32)
        tl.store(dh + row * RANK + rank, acc.to(tl.bfloat16), row < rows)


def paired_lora_grads(grads, hiddens, weights, dh_views):
    """Fill adjacent dH views and return dB for two narrow projections, or leave both products to GEMM."""
    if not len(grads) == len(hiddens) == len(weights) == len(dh_views) == 2:
        return None
    rows, width = grads[0].shape
    rank = hiddens[0].size(1)
    if (
        not 0 < width <= 8 * _PAIR_REDUCTION
        or not 0 < rows <= _PAIR_MAX_STEPS * _PAIR_REDUCTION
        or any(
            g.shape != (rows, width)
            or g.stride(1) != 1
            or g.stride(0) < width
            or g.dtype != torch.bfloat16
            or g.device != h.device
            or g.device != grads[0].device
            or h.shape != (rows, rank)
            or b.shape != (width, rank)
            or out.shape != h.shape
            or out.dtype != h.dtype
            or out.device != h.device
            or not out.is_contiguous()
            or not _supports_rank_tile(h, b, rank)
            or any(t.is_neg() or t.data_ptr() % 16 for t in (g, h, b, out))
            for g, h, b, out in zip(grads, hiddens, weights, dh_views, strict=True)
        )
    ):
        return None
    db = weights[0].new_empty((2, width, rank))
    n = min(rank, _PAIR_TILE)
    grid = (2 * (rank // n), triton.cdiv(width, _PAIR_TILE) + triton.cdiv(rows, _PAIR_TILE))
    _paired_lora_grads_kernel[grid](
        grads,
        hiddens,
        weights,
        dh_views,
        db,
        (grads[0].stride(0), grads[1].stride(0)),
        rows,
        width,
        rank,
        _PAIR_TILE,
        n,
        _PAIR_REDUCTION,
        num_warps=2,
    )
    return db.unbind()


def warm_lora_group(widths, rank, x):
    """Compile the packed group add and eligible paired gradients at the live rank."""
    ys = x.new_zeros((2, sum(widths))).split(widths, 1)
    weights = tuple(x.new_zeros((width, rank)) for width in widths)
    h = x.new_zeros((2, rank))
    add_lora_group(ys, (h,) * len(widths), weights, (1.0,) * len(widths), packed=True)
    # Backward can supply independently aligned gradients even for misaligned forward splits.
    grads = tuple(x.new_zeros((2, width)) for width in widths[-2:])
    paired_lora_grads(grads, (h, h), weights[-2:], h.new_empty((2, *h.shape)).unbind())


@triton.jit(do_not_specialize=["n_u32"])
def _fused_packed_dropout_bwd_sum_u32_kernel(
    g0_ptr,
    g1_ptr,
    g2_ptr,
    p0_u32_ptr,
    p1_u32_ptr,
    p2_u32_ptr,
    residual_ptr,
    out_ptr,
    n_u32,
    s0,
    s1,
    s2,
    COUNT: tl.constexpr,
    BLOCK_U32: tl.constexpr,
):
    u32_offs = tl.program_id(0).to(tl.int64) * BLOCK_U32 + tl.arange(0, BLOCK_U32).to(tl.int64)
    u32_mask = u32_offs < n_u32
    bit_pos = tl.arange(0, 32).to(tl.uint32)
    elem_offs = u32_offs[:, None] * 32 + bit_pos[None, :].to(tl.int64)
    elem_mask = u32_mask[:, None]
    out_dtype = out_ptr.dtype.element_ty
    zeros = tl.zeros((BLOCK_U32, 32), dtype=out_dtype)

    k0 = ((tl.load(p0_u32_ptr + u32_offs, mask=u32_mask, other=0)[:, None] >> bit_pos[None, :]) & 1) != 0
    g0 = tl.load(g0_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    acc = tl.where(k0, (g0 * s0).to(out_dtype), zeros)

    if COUNT >= 2:
        k1 = ((tl.load(p1_u32_ptr + u32_offs, mask=u32_mask, other=0)[:, None] >> bit_pos[None, :]) & 1) != 0
        g1 = tl.load(g1_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
        dx1 = tl.where(k1, (g1 * s1).to(out_dtype), zeros)
        acc = (acc.to(tl.float32) + dx1.to(tl.float32)).to(out_dtype)

    if COUNT >= 3:
        k2 = ((tl.load(p2_u32_ptr + u32_offs, mask=u32_mask, other=0)[:, None] >> bit_pos[None, :]) & 1) != 0
        g2 = tl.load(g2_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
        dx2 = tl.where(k2, (g2 * s2).to(out_dtype), zeros)
        acc = (acc.to(tl.float32) + dx2.to(tl.float32)).to(out_dtype)

    _store_dropout_grad(out_ptr, residual_ptr, elem_offs, elem_mask, acc)


@triton.jit(do_not_specialize=["n_elements"])
def _fused_packed_dropout_bwd_sum_1d_kernel(
    g0_ptr,
    g1_ptr,
    g2_ptr,
    p0_ptr,
    p1_ptr,
    p2_ptr,
    residual_ptr,
    out_ptr,
    n_elements,
    s0,
    s1,
    s2,
    COUNT: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    mask = offs < n_elements
    byte_offs = offs >> 3
    bit_shift = (offs & 7).to(tl.int32)
    out_dtype = out_ptr.dtype.element_ty
    zeros = tl.zeros((BLOCK_ELEMS,), dtype=out_dtype)

    k0 = ((tl.load(p0_ptr + byte_offs, mask=mask, other=0).to(tl.int32) >> bit_shift) & 1) != 0
    g0 = tl.load(g0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.where(k0, (g0 * s0).to(out_dtype), zeros)

    if COUNT >= 2:
        k1 = ((tl.load(p1_ptr + byte_offs, mask=mask, other=0).to(tl.int32) >> bit_shift) & 1) != 0
        g1 = tl.load(g1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx1 = tl.where(k1, (g1 * s1).to(out_dtype), zeros)
        acc = (acc.to(tl.float32) + dx1.to(tl.float32)).to(out_dtype)

    if COUNT >= 3:
        k2 = ((tl.load(p2_ptr + byte_offs, mask=mask, other=0).to(tl.int32) >> bit_shift) & 1) != 0
        g2 = tl.load(g2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx2 = tl.where(k2, (g2 * s2).to(out_dtype), zeros)
        acc = (acc.to(tl.float32) + dx2.to(tl.float32)).to(out_dtype)

    _store_dropout_grad(out_ptr, residual_ptr, offs, mask, acc)


def _pack_bool_masks_cpu(masks: Sequence[torch.Tensor]) -> torch.Tensor:
    count = len(masks)
    n_elements = masks[0].numel()
    n_bytes = (n_elements + 7) // 8
    out = torch.empty((count, n_bytes), dtype=torch.uint8, device=masks[0].device)
    if n_elements == 0:
        return out
    pad = n_bytes * 8 - n_elements
    bit_weights = (1 << torch.arange(8, dtype=torch.int16, device=masks[0].device)).view(1, 8)
    for idx, mask in enumerate(masks):
        flat = mask.reshape(-1).to(torch.uint8)
        if pad:
            flat = F.pad(flat, (0, pad))
        packed = (flat.view(n_bytes, 8).to(torch.int16) * bit_weights).sum(dim=1).to(torch.uint8)
        out[idx].copy_(packed)
    return out


def _unpack_bool_mask_cpu(packed_row: torch.Tensor, shape: tuple[int, ...], n_elements: int) -> torch.Tensor:
    if n_elements == 0:
        return torch.empty(shape, dtype=torch.bool, device=packed_row.device)
    bit_pos = torch.arange(8, dtype=torch.int16, device=packed_row.device).view(1, 8)
    bits = ((packed_row.to(torch.int16).unsqueeze(1) >> bit_pos) & 1).to(torch.bool).reshape(-1)
    return bits[:n_elements].reshape(shape)


def _fused_dropout_bwd_sum_cpu(
    grads: Sequence[torch.Tensor],
    packed_rows: Sequence[torch.Tensor],
    scales: Sequence[float],
) -> torch.Tensor:
    acc = None
    for grad, packed_row, scale in zip(grads, packed_rows, scales, strict=True):
        mask_bool = _unpack_bool_mask_cpu(packed_row, grad.shape, grad.numel())
        dx = torch.ops.aten.native_dropout_backward.default(grad, mask_bool, float(scale))
        acc = dx if acc is None else acc + dx
    return acc


def pack_bool_masks_1bit(masks: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pack ``K`` contiguous boolean masks of identical shape into ``(K, ceil(N / 8))`` ``uint8``."""
    if not masks:
        raise ValueError("Expected at least one mask to pack.")
    n_elements = masks[0].numel()
    n_bytes = (n_elements + 7) // 8
    device = masks[0].device
    if device.type != "cuda" or n_elements == 0:
        return _pack_bool_masks_cpu([m.contiguous() for m in masks])

    out = torch.empty((len(masks), n_bytes), dtype=torch.uint8, device=device)
    swar_out_ok = n_elements % 32 == 0 and out.data_ptr() % 4 == 0
    grid = (triton.cdiv(n_bytes, _BLOCK_BYTES),)
    for start in range(0, len(masks), 3):
        raw_chunk = [m.contiguous() for m in masks[start : start + 3]]
        count = len(raw_chunk)
        if swar_out_ok and all(c.data_ptr() % 8 == 0 for c in raw_chunk):
            n_u32 = n_bytes // 4
            u64_chunk = [c.view(torch.uint64) for c in raw_chunk]
            m0 = u64_chunk[0]
            m1 = u64_chunk[1] if count >= 2 else m0
            m2 = u64_chunk[2] if count >= 3 else m0
            _pack_bool_masks_swar_u32_kernel[(triton.cdiv(n_u32, _SWAR_BLOCK_U32),)](
                m0,
                m1,
                m2,
                out[start : start + count].view(torch.uint32),
                n_u32,
                COUNT=count,
                BLOCK_U32=_SWAR_BLOCK_U32,
                num_warps=4,
            )
            continue
        u8_chunk = [c.view(torch.uint8) for c in raw_chunk]
        m0 = u8_chunk[0]
        m1 = u8_chunk[1] if count >= 2 else m0
        m2 = u8_chunk[2] if count >= 3 else m0
        _pack_bool_masks_1bit_kernel[grid](
            m0,
            m1,
            m2,
            out[start : start + count],
            n_elements,
            n_bytes,
            COUNT=count,
            BLOCK_BYTES=_BLOCK_BYTES,
        )
    return out


def unpack_bool_mask_1bit(packed_row: torch.Tensor, shape: tuple[int, ...], n_elements: int) -> torch.Tensor:
    """Unpack one ``(n_bytes,)`` ``uint8`` row into boolean tensor of ``shape``."""
    if not packed_row.is_cuda or n_elements == 0:
        return _unpack_bool_mask_cpu(packed_row, shape, n_elements)
    n_bytes = packed_row.numel()
    out = torch.empty(shape, dtype=torch.bool, device=packed_row.device)
    grid = (triton.cdiv(n_bytes, _BLOCK_BYTES),)
    _unpack_bool_mask_1bit_kernel[grid](
        packed_row.contiguous(),
        out.view(torch.uint8),
        n_elements,
        n_bytes,
        BLOCK_BYTES=_BLOCK_BYTES,
    )
    return out


def _reconstruct_aligned(
    x: torch.Tensor, packed: torch.Tensor, scale: float, count: int, row_scales: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply equal-scale masks to a single read of the clean, contiguous input."""
    shape = (count, *x.shape) if count > 1 else x.shape
    out = x.new_empty(shape, dtype=torch.bfloat16 if row_scales is not None else x.dtype)
    n_u32 = x.numel() // 32
    _packed_dropout_mul_u32_kernel[(triton.cdiv(n_u32, _BWD_BLOCK_U32),)](
        x if row_scales is None else (x, row_scales),
        packed.view(torch.uint32),
        out,
        n_u32,
        float(scale),
        COUNT=count,
        BLOCK_U32=_BWD_BLOCK_U32,
        ROW_WIDTH=0 if row_scales is None else x.size(1),
        num_warps=8,
    )
    return out


def warm_retained_lora_inputs(q: torch.Tensor, scales: torch.Tensor, count: int) -> None:
    """Compile grouped dA reconstruction at the packed slab's width without drawing dropout masks."""
    packed = torch.zeros((count, q.numel() // 8), device=q.device, dtype=torch.uint8)
    _reconstruct_aligned(q, packed, 1.0, count, scales)


def reconstruct_dropout_input(x: torch.Tensor, packed_row: torch.Tensor, scale: float) -> torch.Tensor:
    """Reconstruct dropped-out ``z`` from clean ``x`` and its 1-bit packed mask without allocating a bool tensor."""
    n_elements = x.numel()
    if n_elements == 0:
        return torch.empty_like(x)
    if not x.is_cuda:
        mask_bool = _unpack_bool_mask_cpu(packed_row, x.shape, n_elements)
        scale_t = torch.tensor(float(scale), dtype=x.dtype, device=x.device)
        return (x * scale_t) * mask_bool
    x_c = x if x.is_contiguous() else x.contiguous()
    packed_c = packed_row if packed_row.is_contiguous() else packed_row.contiguous()
    if n_elements % 32 == 0 and packed_c.data_ptr() % 4 == 0:
        return _reconstruct_aligned(x_c, packed_c, scale, 1)
    out = torch.empty_like(x_c)
    n_bytes = packed_c.numel()
    grid = (triton.cdiv(n_bytes, _BLOCK_BYTES),)
    _unpack_and_dropout_mul_fwd_kernel[grid](
        x_c,
        packed_c,
        out,
        n_elements,
        n_bytes,
        float(scale),
        BLOCK_BYTES=_BLOCK_BYTES,
    )
    return out


def fused_packed_dropout_bwd_sum(
    grads: Sequence[torch.Tensor],
    packed_rows: Sequence[torch.Tensor],
    scales: Sequence[float],
    *,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum masked gradients in order, then add the frozen projection's optional input gradient."""
    if not (len(grads) == len(packed_rows) == len(scales)) or not grads:
        raise ValueError(
            f"Expected non-empty matching sequences, got {len(grads)}, {len(packed_rows)}, {len(scales)}."
        )
    first = grads[0]
    if residual is not None and (
        residual.shape != first.shape or residual.dtype != first.dtype or residual.device != first.device
    ):
        raise ValueError("The dropout residual must match the input gradient shape, dtype and device.")
    if len(grads) > 3:
        acc = fused_packed_dropout_bwd_sum(grads[:3], packed_rows[:3], scales[:3])
        for start in range(3, len(grads), 3):
            acc = acc + fused_packed_dropout_bwd_sum(
                grads[start : start + 3], packed_rows[start : start + 3], scales[start : start + 3]
            )
        return acc if residual is None else residual + acc

    grads_c = [g if g.is_contiguous() else g.contiguous() for g in grads]
    n_elements = grads_c[0].numel()
    if n_elements == 0:
        return torch.empty_like(grads_c[0])
    packed_c = [p if p.is_contiguous() else p.contiguous() for p in packed_rows]
    if not first.is_cuda:
        acc = _fused_dropout_bwd_sum_cpu(grads_c, packed_c, scales)
        return acc if residual is None else residual + acc
    if residual is not None:
        residual = residual.contiguous()

    count = len(grads_c)
    out = torch.empty_like(grads_c[0])
    g0 = grads_c[0]
    g1 = grads_c[1] if count >= 2 else g0
    g2 = grads_c[2] if count >= 3 else g0
    s0 = float(scales[0])
    s1 = float(scales[1]) if count >= 2 else 1.0
    s2 = float(scales[2]) if count >= 3 else 1.0

    if n_elements % 32 == 0 and all(p.data_ptr() % 4 == 0 for p in packed_c):
        n_u32 = packed_c[0].numel() // 4
        p0_u32 = packed_c[0].view(torch.uint32)
        p1_u32 = packed_c[1].view(torch.uint32) if count >= 2 else p0_u32
        p2_u32 = packed_c[2].view(torch.uint32) if count >= 3 else p0_u32
        _fused_packed_dropout_bwd_sum_u32_kernel[(triton.cdiv(n_u32, _BWD_BLOCK_U32),)](
            g0,
            g1,
            g2,
            p0_u32,
            p1_u32,
            p2_u32,
            residual,
            out,
            n_u32,
            s0,
            s1,
            s2,
            COUNT=count,
            BLOCK_U32=_BWD_BLOCK_U32,
            num_warps=8,
        )
        return out

    p0 = packed_c[0]
    p1 = packed_c[1] if count >= 2 else p0
    p2 = packed_c[2] if count >= 3 else p0
    _fused_packed_dropout_bwd_sum_1d_kernel[(triton.cdiv(n_elements, _BWD_BLOCK_ELEMS),)](
        g0,
        g1,
        g2,
        p0,
        p1,
        p2,
        residual,
        out,
        n_elements,
        s0,
        s1,
        s2,
        COUNT=count,
        BLOCK_ELEMS=_BWD_BLOCK_ELEMS,
        num_warps=8,
    )
    return out


class BitPackedLoRADropoutFunction(torch.autograd.Function):
    """ATen ``native_dropout`` compressing its saved mask 8:1 into ``uint8`` for backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        out, mask_bool = torch.ops.aten.native_dropout.default(x_c, float(p), True)
        packed = pack_bool_masks_1bit((mask_bool,))
        del mask_bool
        ctx.save_for_backward(packed)
        ctx.orig_shape = x_c.shape
        ctx.n_elements = x_c.numel()
        ctx.scale = 1.0 / (1.0 - float(p))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (packed,) = ctx.saved_tensors
        grad_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        if grad_c.is_cuda:
            return fused_packed_dropout_bwd_sum((grad_c,), (packed[0],), (ctx.scale,)), None
        mask_bool = unpack_bool_mask_1bit(packed[0], ctx.orig_shape, ctx.n_elements)
        grad_x = torch.ops.aten.native_dropout_backward.default(grad_c, mask_bool, ctx.scale)
        return grad_x, None


def bit_packed_lora_dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Dropout with 1-bit packed mask storage when active, else identity passthrough."""
    if not training or p == 0.0 or x.numel() == 0:
        return x
    return BitPackedLoRADropoutFunction.apply(x, float(p))


class CompactLoRAAFunction(torch.autograd.Function):
    """Retain the activation's operands and one dropout bit per element instead of the dropped matrix."""

    @staticmethod
    def forward(ctx, x, weight, p, activation, left, right, return_input=False):
        packed = None
        dropped = x
        if p:
            dropped, mask = torch.ops.aten.native_dropout.default(x.contiguous(), p, True)
            packed = pack_bool_masks_1bit((mask,))[0]
            del mask
        ctx.save_for_backward(weight, packed, left, right)
        ctx.activation = activation
        ctx.scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0
        h = F.linear(dropped, weight)
        if return_input and not x.requires_grad:
            ctx.mark_non_differentiable(x)
        return (x, h) if return_input else h

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        residual, grad = grads if len(grads) == 2 else (None, grads[0])
        weight, packed, left, right = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[1]:
            x = ctx.activation(left, right).reshape(-1, weight.shape[1])
            if packed is not None:
                x = reconstruct_dropout_input(x, packed, ctx.scale)
            dw = torch.mm(grad.t(), x)
            del x
        if ctx.needs_input_grad[0]:
            dx = torch.mm(grad, weight)
            if packed is not None:
                dx = fused_packed_dropout_bwd_sum((dx,), (packed,), (ctx.scale,), residual=residual)
            elif residual is not None:
                dx = residual + dx
        return (dx, dw, None, None, None, None, None)[: len(ctx.needs_input_grad)]


def scale_lora_grads(grads: tuple[torch.Tensor | None, ...], scalings: tuple[float, ...]) -> None:
    """Scale dH and dB after GEMM rounding, sharing a launch when the scalar is exact."""
    scale = scalings[0]
    # Foreach can round the scalar to bf16 first. Integers through 2**8 are exact in every adapter dtype.
    if scale.is_integer() and abs(scale) <= 2**8 and all(s == scale for s in scalings):
        if scale != 1.0 and (active := [g for g in grads if g is not None]):
            torch._foreach_mul_(active, scale)
    else:
        for g, s in zip(grads, scalings * 2, strict=True):
            if g is not None:
                g.mul_(s)


def _batch_hidden_grads(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    """Reuse consecutive dH views from the B projections when autograd delivered them unchanged."""
    first = grads[0]
    batch = first._base
    if (
        batch is not None
        and batch.shape == (len(grads), *first.shape)
        and batch.dtype == first.dtype
        and batch.is_contiguous()
        and all(
            g._base is batch
            and g.is_contiguous()
            and not g.is_neg()
            and g.storage_offset() == batch.storage_offset() + i * first.numel()
            for i, g in enumerate(grads)
        )
    ):
        return batch
    return torch.stack(grads)


class SharedInputLoRAGroupFunction(torch.autograd.Function):
    """Shared clean-input ``lora_A(dropout_i(x))`` group compressing active dropout masks 8:1."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        probs: tuple[float, ...],
        training: bool,
        retain_dropped: bool,
        retained_rows: tuple[torch.Tensor, torch.Tensor] | None,
        *weights_a: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if len(probs) != len(weights_a):
            raise ValueError(f"Expected matching probs ({len(probs)}) and weights ({len(weights_a)}).")
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        n_elements = x_c.numel()
        active_masks: list[torch.Tensor] = []
        dropped: list[torch.Tensor] = []
        mask_slot: list[int] = []
        outputs: list[torch.Tensor | None] = [None] * len(weights_a)
        unmasked_indices: list[int] = []

        for idx, (p_i, w_i) in enumerate(zip(probs, weights_a, strict=True)):
            p_f = float(p_i)
            if training and p_f > 0.0 and n_elements > 0:
                z_i, mask_i = torch.ops.aten.native_dropout.default(x_c, p_f, True)
                active_masks.append(mask_i)
                mask_slot.append(len(active_masks) - 1)
                outputs[idx] = F.linear(z_i, w_i)
                if retain_dropped:
                    dropped.append(z_i)
                del z_i
            else:
                mask_slot.append(-1)
                unmasked_indices.append(idx)

        if len(unmasked_indices) >= 2 and x_c.shape[0] > 64 and all(
            weights_a[idx].dtype == x_c.dtype and weights_a[idx].ndim == 2 for idx in unmasked_indices
        ):
            w_cat = torch.cat([weights_a[idx] for idx in unmasked_indices], dim=0)
            out_cat = F.linear(x_c, w_cat)
            split_outs = out_cat.split([weights_a[idx].shape[0] for idx in unmasked_indices], dim=-1)
            for idx, out_i in zip(unmasked_indices, split_outs, strict=True):
                outputs[idx] = out_i
        else:
            for idx in unmasked_indices:
                outputs[idx] = F.linear(x_c, weights_a[idx])

        packed = pack_bool_masks_1bit(active_masks) if active_masks else None
        del active_masks
        # When every adapter saved its dropped input, no gradient needs the clean matrix.
        clean = x_c if unmasked_indices or not dropped else None
        row_scales = None
        if retained_rows is not None and not retain_dropped:
            clean, row_scales = retained_rows
        ctx.save_for_backward(clean, packed, row_scales, *weights_a, *dropped)
        ctx.input_shape = x_c.shape
        ctx.probs = tuple(float(p) for p in probs)
        ctx.mask_slot = tuple(mask_slot)
        ctx.return_input = False
        return tuple(out for out in outputs if out is not None)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor):
        residual = None
        if ctx.return_input:
            residual, *grad_outputs = grad_outputs
        saved = ctx.saved_tensors
        x_c, packed, row_scales = saved[:3]
        weights_a = saved[3 : 3 + len(ctx.probs)]
        dropped = saved[3 + len(ctx.probs) :]
        needs_x = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[5:]
        count = len(weights_a)
        grouped = (
            2 <= count <= 3
            and packed is not None
            and packed.size(0) == count
            and all(p == ctx.probs[0] for p in ctx.probs)
            and all(w.shape == weights_a[0].shape and w.dtype == torch.bfloat16 for w in weights_a)
            and all(gh is not None and gh.dtype == torch.bfloat16 for gh in grad_outputs)
        )
        fuse_dx = (
            grouped
            and needs_x
            and residual is not None
            and residual.is_cuda
            and residual.is_contiguous()
            and residual.dtype == torch.bfloat16
            and residual.size(1) % 8 == 0
            and all(supports_lora_dx(g, w) for g, w in zip(grad_outputs, weights_a, strict=True))
        )
        if grouped:
            scale = 1.0 / (1.0 - ctx.probs[0]) if ctx.probs[0] < 1.0 else 0.0
        batched_da = (
            grouped
            and not dropped
            and (row_scales is not None or x_c.dtype == torch.bfloat16)
            and x_c.device.type in ("cpu", "cuda")
            and x_c.numel() % 32 == 0
            and packed.data_ptr() % 4 == 0
            and all(needs_weights)
        )
        if row_scales is not None and not (batched_da and x_c.is_cuda):
            x_c = (x_c.float() * row_scales).bfloat16()
        if batched_da:
            gh_batch = _batch_hidden_grads(grad_outputs)
            if x_c.is_cuda:
                z_batch = _reconstruct_aligned(x_c, packed, scale, count, row_scales)
            else:
                z_batch = torch.stack([reconstruct_dropout_input(x_c, row, scale) for row in packed.unbind()])
            dw = torch.bmm(gh_batch.transpose(1, 2), z_batch)
            del z_batch
            dx = None
            if fuse_dx:
                dx = group_lora_dx(grad_outputs, weights_a, packed, residual, scale)
            elif needs_x:
                dx_batch = torch.bmm(gh_batch, torch.stack(weights_a))
                dx = fused_packed_dropout_bwd_sum(dx_batch.unbind(), packed.unbind(), (scale,) * count, residual=residual)
            return dx, None, None, None, None, *dw.unbind()

        dx_acc = None
        masked_grads: list[torch.Tensor] = []
        masked_rows: list[torch.Tensor] = []
        masked_scales: list[float] = []
        unmasked_dw_items: list[tuple[int, torch.Tensor]] = []
        unmasked_dx_items: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        dw_grads: list[torch.Tensor | None] = [None] * len(weights_a)

        for idx, (gh, w_i, p_i, slot) in enumerate(
            zip(grad_outputs, weights_a, ctx.probs, ctx.mask_slot, strict=True)
        ):
            needs_w = needs_weights[idx]
            if gh is None:
                if needs_w:
                    dw_grads[idx] = torch.zeros_like(w_i)
                continue
            gh2 = gh if gh.stride(-1) == 1 else gh.contiguous()
            if ctx.input_shape[0] == 0:
                if needs_w:
                    dw_grads[idx] = torch.zeros_like(w_i)
                if needs_x and dx_acc is None:
                    dx_acc = torch.empty_like(x_c)
                continue

            if slot < 0:
                if needs_w:
                    unmasked_dw_items.append((idx, gh2))
                if needs_x:
                    unmasked_dx_items.append((idx, gh2, w_i))
                continue

            scale_i = 1.0 / (1.0 - p_i) if p_i < 1.0 else 0.0
            if needs_w:
                z_i = dropped[slot] if dropped else reconstruct_dropout_input(x_c, packed[slot], scale_i)
                z_mat = z_i if z_i.dtype == gh2.dtype else z_i.to(gh2.dtype)
                dw_grads[idx] = torch.mm(gh2.t(), z_mat)
                del z_i, z_mat

            if needs_x and not fuse_dx:
                w_mat = w_i if w_i.dtype == gh2.dtype else w_i.to(gh2.dtype)
                masked_grads.append(torch.mm(gh2, w_mat))
                masked_rows.append(packed[slot])
                masked_scales.append(scale_i)

        gh_dw_cat = None
        if unmasked_dw_items:
            if len(unmasked_dw_items) >= 2 and all(
                gh_u.dtype == unmasked_dw_items[0][1].dtype for _, gh_u in unmasked_dw_items
            ):
                gh_dtype = unmasked_dw_items[0][1].dtype
                gh_dw_cat = torch.cat([gh_u for _, gh_u in unmasked_dw_items], dim=-1)
                x_mat = x_c if x_c.dtype == gh_dtype else x_c.to(gh_dtype)
                dw_cat = torch.mm(gh_dw_cat.t(), x_mat)
                splits = dw_cat.split([gh_u.shape[-1] for _, gh_u in unmasked_dw_items], dim=0)
                for (idx, _), dw_i in zip(unmasked_dw_items, splits, strict=True):
                    dw_grads[idx] = dw_i
            else:
                for idx, gh_u in unmasked_dw_items:
                    x_mat = x_c if x_c.dtype == gh_u.dtype else x_c.to(gh_u.dtype)
                    dw_grads[idx] = torch.mm(gh_u.t(), x_mat)

        if fuse_dx:
            dx_acc = group_lora_dx(grad_outputs, weights_a, packed, residual, scale)
        elif needs_x and ctx.input_shape[0] > 0:
            if masked_grads:
                dx_acc = fused_packed_dropout_bwd_sum(masked_grads, masked_rows, masked_scales, residual=residual)
                del masked_grads, masked_rows
            if unmasked_dx_items:
                first_dtype = unmasked_dx_items[0][1].dtype
                if len(unmasked_dx_items) >= 2 and all(
                    gh_k.dtype == first_dtype and wk.dtype == first_dtype for _, gh_k, wk in unmasked_dx_items
                ):
                    if (
                        gh_dw_cat is not None
                        and [idx for idx, _ in unmasked_dw_items] == [idx for idx, _, _ in unmasked_dx_items]
                    ):
                        gh_dx_cat = gh_dw_cat
                    else:
                        gh_dx_cat = torch.cat([gh_k for _, gh_k, _ in unmasked_dx_items], dim=-1)
                    w_dx_cat = torch.cat([wk for _, _, wk in unmasked_dx_items], dim=0)
                    if dx_acc is None:
                        dx_acc = torch.mm(gh_dx_cat, w_dx_cat)
                    elif dx_acc.dtype == first_dtype:
                        dx_acc.addmm_(gh_dx_cat, w_dx_cat, beta=1.0, alpha=1.0)
                    else:
                        dx_acc = dx_acc + torch.mm(gh_dx_cat, w_dx_cat)
                else:
                    for _, gh_k, w_k in unmasked_dx_items:
                        wk_mat = w_k if w_k.dtype == gh_k.dtype else w_k.to(gh_k.dtype)
                        if dx_acc is None:
                            dx_acc = torch.mm(gh_k, wk_mat)
                        elif dx_acc.dtype == gh_k.dtype:
                            dx_acc.addmm_(gh_k, wk_mat, beta=1.0, alpha=1.0)
                        else:
                            dx_acc = dx_acc + torch.mm(gh_k, wk_mat)

        return dx_acc, None, None, None, None, *dw_grads


class _LoRAGroupWithInput(SharedInputLoRAGroupFunction):
    """Route the frozen projection through the adapter's backward without retaining another activation."""

    @staticmethod
    def forward(ctx, x_2d, *args):
        outputs = SharedInputLoRAGroupFunction.forward(ctx, x_2d, *args)
        ctx.return_input = True
        return (x_2d, *outputs)


def shared_input_lora_group_a(
    x_2d: torch.Tensor,
    probs: tuple[float, ...],
    weights_a: Sequence[torch.Tensor],
    training: bool,
    *,
    retain_dropped: bool = False,
    return_input: bool = False,
    retained_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Retain dropped inputs, owned E4M3 norm rows or one clean matrix for the A gradients."""
    if retained_rows is not None:
        q, sx = retained_rows
        if (
            x_2d.dtype != torch.bfloat16
            or q.shape != x_2d.shape
            or q.dtype != torch.float8_e4m3fn
            or sx.shape != (x_2d.size(0), 1)
            or sx.dtype != torch.float32
            or not (x_2d.device == q.device == sx.device and q.is_contiguous() and sx.is_contiguous())
        ):
            raise ValueError("LoRA input retention needs contiguous E4M3 rows and one FP32 scale per BF16 row.")
    args = (x_2d, tuple(float(p) for p in probs), bool(training), retain_dropped, retained_rows, *weights_a)
    # With an unmasked adapter the sum is incomplete until its addmm, so leave the final add to autograd.
    if return_input and training and x_2d.requires_grad and x_2d.numel() and probs and all(p > 0 for p in probs):
        return _LoRAGroupWithInput.apply(*args)
    outputs = SharedInputLoRAGroupFunction.apply(*args)
    return (x_2d, *outputs) if return_input else outputs


def warm_lora_dropout_kernels(device: torch.device, dtype: torch.dtype, hidden_dim: int) -> None:
    """Precompile SWAR/u32 and fallback 1-bit pack, unpack, reconstruct, and fused backward Triton kernels."""
    for rows, width in ((2, hidden_dim), (1, 17)):
        x = torch.zeros((rows, width), device=device, dtype=dtype, requires_grad=True)
        bit_packed_lora_dropout(x, 0.05, True).sum().backward()
        for group_size in (1, 2, 3):
            weights_a = [
                torch.zeros((4, width), device=device, dtype=dtype, requires_grad=True) for _ in range(group_size)
            ]
            outs = shared_input_lora_group_a(x, (0.05,) * group_size, weights_a, True)
            sum(o.sum() for o in outs).backward()

    # Aligned u32 and byte-tail layouts, with no additional RNG draws.
    for n_elements in (128, 17):
        grad = torch.zeros(n_elements, device=device, dtype=dtype)
        packed = torch.zeros((3, (n_elements + 7) // 8), device=device, dtype=torch.uint8)
        masks = packed.unbind()
        for count in (1, 2, 3):
            if grad.is_cuda and n_elements % 32 == 0 and dtype == torch.bfloat16:
                _reconstruct_aligned(grad, packed[:count], 1.0, count)
            fused_packed_dropout_bwd_sum((grad,) * count, masks[:count], (1.0,) * count, residual=grad)
