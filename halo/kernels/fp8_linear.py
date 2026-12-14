"""Hopper bias-free projections with rowwise FP8 or partitioned FP8 gradients only."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.optim.optimizer import register_optimizer_step_post_hook

_TILE_ROWS = 128
_TILE_COLS = 64
_MAX_SPLITS = 16
_SINGLE_CTA_ROWS = 1024
_SINGLE_CTA_COLS = 32
_DUAL_TILE = 128
_PARTITION = 128
_PRODUCT_TILE = 64

_step_epoch = 0


def advance_fp8_epoch() -> None:
    """Invalidate derived weights even when an optimizer wrote through a device pointer."""
    global _step_epoch
    _step_epoch += 1


def _after_step(optimizer, _args, _kwargs):
    if not getattr(optimizer, "advances_fp8_epoch", False):
        advance_fp8_epoch()


@functools.cache
def _install_step_hook():
    return register_optimizer_step_post_hook(_after_step)


class FP8Weight(NamedTuple):
    rows: torch.Tensor
    scales: torch.Tensor
    columns: torch.Tensor
    column_scales: torch.Tensor


@triton.jit
def _dequant_scale(amax):
    # 448 is E4M3FN's largest finite value. Keep the reciprocal finite even on a subnormal gradient.
    scale = tl.maximum(amax * (1.0 / 448.0), 1.1754943508222875e-38)
    return tl.where(amax == 0.0, 1.0, scale)


@triton.jit(do_not_specialize=["rows"])
def _quantize_rows_kernel(x, out, scales, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    offsets = row * width + cols
    values = tl.load(x + offsets, mask=(row < rows) & (cols < width), other=0.0).to(tl.float32)
    scale = _dequant_scale(tl.max(tl.abs(values), axis=0))
    tl.store(out + offsets, (values * (1.0 / scale)).to(tl.float8e4nv), mask=cols < width)
    tl.store(scales + row, scale)


@triton.jit
def _column_tile(x, r, c, rows, width):
    offsets = r[:, None].to(tl.int64) * width + c[None, :]
    return tl.load(x + offsets, mask=(r[:, None] < rows) & (c[None, :] < width), other=0.0).to(tl.float32)


@triton.jit
def _store_transpose_tile(x, out, r, cols, active, width, padded, inv_scale):
    values = _column_tile(x, r, cols, active, width)
    quantized = (values * inv_scale[None, :]).to(tl.float8e4nv)
    offsets = cols[:, None].to(tl.int64) * padded + r[None, :]
    tl.store(out + offsets, tl.trans(quantized), mask=(cols[:, None] < width) & (r[None, :] < padded))


@triton.jit(do_not_specialize=["rows"])
def _quantize_columns_kernel(x, out, scales, valid_rows, rows, width, R: tl.constexpr, C: tl.constexpr):
    cols = tl.program_id(0) * C + tl.arange(0, C)
    active = rows if valid_rows is None else tl.minimum(rows, tl.load(valid_rows))
    # Reduce across warps only once, after tracking each lane's maxima across tiles.
    maxima = tl.full((R, C), 0.0, tl.float32)
    for start in range(0, active, R):
        values = _column_tile(x, start + tl.arange(0, R), cols, active, width)
        maxima = tl.maximum(maxima, tl.abs(values))
    scale = _dequant_scale(tl.max(maxima, axis=0))
    tl.store(scales + cols, scale, mask=cols < width)

    # Revisit the most recently loaded tiles first. Write through the padded extent even for an empty prefix.
    padded = tl.cdiv(rows, 16) * 16
    inv_scale = 1.0 / scale
    tiles = tl.cdiv(rows, R)
    for tile in range(tiles):
        r = (tiles - 1 - tile) * R + tl.arange(0, R)
        _store_transpose_tile(x, out, r, cols, active, width, padded, inv_scale)


@triton.jit(do_not_specialize=["rows"])
def _column_amax_kernel(x, partials, valid_rows, rows, width, R: tl.constexpr, C: tl.constexpr):
    split = tl.program_id(0)
    cols = tl.program_id(1) * C + tl.arange(0, C)
    active = rows if valid_rows is None else tl.minimum(rows, tl.load(valid_rows))
    maxima = tl.full((C,), 0.0, tl.float32)
    for start in range(split * R, active, tl.num_programs(0) * R):
        values = _column_tile(x, start + tl.arange(0, R), cols, active, width)
        maxima = tl.maximum(maxima, tl.max(tl.abs(values), axis=0))
    tl.store(partials + split * width + cols, maxima, mask=cols < width)


@triton.jit
def _split_scales(partials, cols, width, count, SPLITS: tl.constexpr):
    # The reduction table has at most SPLITS rows, so a single load covers every partial.
    splits = tl.arange(0, SPLITS)
    partial = tl.load(
        partials + splits[:, None] * width + cols[None, :],
        mask=(splits[:, None] < count) & (cols[None, :] < width),
        other=0.0,
    )
    return _dequant_scale(tl.max(partial, axis=0))


@triton.jit(do_not_specialize=["rows"])
def _quantize_transpose_kernel(
    x, partials, out, scales, valid_rows, rows, width, R: tl.constexpr, C: tl.constexpr, SPLITS: tl.constexpr
):
    cols = tl.program_id(1) * C + tl.arange(0, C)
    scale = _split_scales(partials, cols, width, tl.num_programs(0), SPLITS)
    if tl.program_id(0) == 0:
        tl.store(scales + cols, scale, mask=cols < width)
    r = tl.program_id(0) * R + tl.arange(0, R)
    active = rows if valid_rows is None else tl.minimum(rows, tl.load(valid_rows))
    _store_transpose_tile(x, out, r, cols, active, width, tl.cdiv(rows, 16) * 16, 1.0 / scale)


def _validate_matrix(x):
    if x.ndim != 2 or not x.is_contiguous() or not x.numel() or x.dtype != torch.bfloat16:
        raise ValueError("FP8 quantization requires a nonempty contiguous bf16 matrix.")


def _validate_valid_rows(x, valid_rows):
    if valid_rows is not None and (
        valid_rows.ndim != 0 or valid_rows.dtype != torch.int32 or valid_rows.device != x.device
    ):
        raise ValueError("FP8 linear needs the valid row count as an int32 scalar on the activation device.")


def quantize_fp8_rows(
    x: torch.Tensor, *, transpose: bool = False, valid_rows: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale each row of x or x.T, zero-padding x's first axis to 16. A device length excludes graph padding."""
    _validate_matrix(x)
    rows, width = x.shape
    padded = (rows + 15) // 16 * 16
    shape = (width, padded) if transpose else (padded, width)
    out = x.new_empty(shape, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((shape[0], 1), dtype=torch.float32)
    if not transpose:
        if valid_rows is not None:
            raise ValueError("Only column scaling takes a valid row count.")
        block = triton.next_power_of_2(width)
        warps = 4 if block <= 4096 else 8 if block <= 16384 else 16
        _quantize_rows_kernel[(padded,)](x, out, scales, rows, width, block, num_warps=warps)
    elif rows <= _SINGLE_CTA_ROWS:
        _quantize_columns_kernel[(triton.cdiv(width, _SINGLE_CTA_COLS),)](
            x, out, scales, valid_rows, rows, width, _TILE_ROWS, _SINGLE_CTA_COLS
        )
    else:
        # A causal padding query can still attend to live values. Its activation must not set the dW scale.
        tiles, groups = triton.cdiv(rows, _TILE_ROWS), triton.cdiv(width, _TILE_COLS)
        splits = min(tiles, _MAX_SPLITS)
        partials = x.new_empty((splits, width), dtype=torch.float32)
        _column_amax_kernel[(splits, groups)](x, partials, valid_rows, rows, width, _TILE_ROWS, _TILE_COLS)
        _quantize_transpose_kernel[(tiles, groups)](
            x, partials, out, scales, valid_rows, rows, width, _TILE_ROWS, _TILE_COLS, _MAX_SPLITS
        )
    return out, scales


@triton.jit
def _tile_maxima(x, col_max, valid_rows, r, c, rows, width):
    values = tl.abs(_column_tile(x, r, c, rows, width))
    row_max = tl.max(values, axis=1)
    if valid_rows is not None:
        values = tl.where(r[:, None] < tl.load(valid_rows), values, 0.0)
    tl.store(col_max + tl.program_id(0) * width + c, tl.max(values, axis=0), mask=c < width)
    return row_max


@triton.jit
def _weight_amax_kernel(weight, row_max, col_max, rows, width, TILE: tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    maxima = _tile_maxima(weight, col_max, None, r, c, rows, width)
    tl.store(row_max + tl.program_id(1) * rows + r, maxima, mask=r < rows)


@triton.jit(do_not_specialize=["rows"])
def _gradient_amax_kernel(x, row_max, col_max, valid_rows, rows, width, TILE: tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # Bound the row table even for wide gate/up projections. Each column belongs to exactly one split.
    maxima = tl.full((TILE,), 0.0, tl.float32)
    for start in range(tl.program_id(1) * TILE, width, tl.num_programs(1) * TILE):
        c = start + tl.arange(0, TILE)
        maxima = tl.maximum(maxima, _tile_maxima(x, col_max, valid_rows, r, c, rows, width))
    padded = tl.cdiv(rows, 16) * 16
    tl.store(row_max + tl.program_id(1) * padded + r, maxima, mask=r < padded)


@triton.jit
def _partial_scales(partials, cols, count, splits, C: tl.constexpr):
    maxima = tl.full((32, C), 0.0, tl.float32)
    for i in range(0, splits, 32):
        s = i + tl.arange(0, 32)
        values = tl.load(
            partials + s[:, None] * count + cols[None, :],
            mask=(s[:, None] < splits) & (cols[None, :] < count),
            other=0.0,
        )
        maxima = tl.maximum(maxima, values)
    return _dequant_scale(tl.max(maxima, axis=0))


@triton.jit
def _weight_scales_kernel(row_max, col_max, scales, column_scales, rows, width, TILE: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    row_groups = tl.cdiv(rows, C)
    if pid < row_groups:
        partials, out, count, splits, start = row_max, scales, rows, tl.cdiv(width, TILE), pid * C
    else:
        partials, out, count, splits, start = (
            col_max,
            column_scales,
            width,
            tl.cdiv(rows, TILE),
            (pid - row_groups) * C,
        )
    cols = start + tl.arange(0, C)
    tl.store(out + cols, _partial_scales(partials, cols, count, splits, C), mask=cols < count)


@triton.jit(do_not_specialize=["rows"])
def _quantize_both_kernel(
    x,
    out,
    scales,
    transposed,
    column_scales,
    row_max,
    col_max,
    valid_rows,
    rows,
    width,
    R: tl.constexpr,
    C: tl.constexpr,
    SPLITS: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * C + tl.arange(0, C)
    padded = tl.cdiv(rows, 16) * 16
    if row_max is None:
        a = tl.load(scales + r, mask=r < rows, other=1.0)
        b = tl.load(column_scales + c, mask=c < width, other=1.0)
    else:
        # Finish the reductions locally. Only the first tile publishes each scale for scaled_mm.
        a = _split_scales(row_max, r, padded, tl.num_programs(1), SPLITS)
        b = _partial_scales(col_max, c, width, tl.num_programs(0), C)
        if tl.program_id(1) == 0:
            tl.store(scales + r, a, mask=r < padded)
        if tl.program_id(0) == 0:
            tl.store(column_scales + c, b, mask=c < width)
    values = _column_tile(x, r, c, rows, width)
    offsets = r[:, None].to(tl.int64) * width + c[None, :]
    offsets_t = c[:, None].to(tl.int64) * padded + r[None, :]
    mask = (r[:, None] < padded) & (c[None, :] < width)
    tl.store(out + offsets, (values * (1.0 / a[:, None])).to(tl.float8e4nv), mask=mask)
    if valid_rows is not None:
        values = tl.where(r[:, None] < tl.load(valid_rows), values, 0.0)
    quantized = (values * (1.0 / b[None, :])).to(tl.float8e4nv)
    tl.store(transposed + offsets_t, tl.trans(quantized), mask=tl.trans(mask))


def _empty_layouts(x, padded):
    width = x.size(1)
    return (
        x.new_empty((padded, width), dtype=torch.float8_e4m3fn),
        x.new_empty((padded, 1), dtype=torch.float32),
        x.new_empty((width, padded), dtype=torch.float8_e4m3fn),
        x.new_empty((width, 1), dtype=torch.float32),
    )


def quantize_fp8_both_rows(
    x: torch.Tensor, *, valid_rows: torch.Tensor | None = None
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Encode x for dX and x.T for dW in two reads. Only dW excludes rows beyond the device length."""
    _validate_matrix(x)
    _validate_valid_rows(x, valid_rows)
    if not x.is_cuda and not getattr(triton.knobs.runtime, "interpret", False):
        return quantize_fp8_rows(x), quantize_fp8_rows(x, transpose=True, valid_rows=valid_rows)
    rows, width = x.shape
    padded = (rows + 15) // 16 * 16
    tiles = triton.cdiv(rows, _DUAL_TILE), triton.cdiv(width, _DUAL_TILE)
    splits = min(tiles[1], _MAX_SPLITS)
    # The cast reads partials across blocks, so they cannot alias either destination.
    row_max = x.new_empty((splits, padded), dtype=torch.float32)
    col_max = x.new_empty((tiles[0], width), dtype=torch.float32)
    _gradient_amax_kernel[(tiles[0], splits)](x, row_max, col_max, valid_rows, rows, width, _DUAL_TILE, num_warps=8)
    out = _empty_layouts(x, padded)
    _quantize_both_kernel[tiles](
        x, *out, row_max, col_max, valid_rows, rows, width, _DUAL_TILE, _DUAL_TILE, _MAX_SPLITS, num_warps=8
    )
    return out[:2], out[2:]


def warm_fp8_transpose(device: torch.device) -> None:
    """Warm both transpose reductions and both gradient layouts with and without a device length."""
    x = torch.zeros((_SINGLE_CTA_ROWS + _TILE_ROWS, _DUAL_TILE), device=device, dtype=torch.bfloat16)
    for valid in (None, torch.full((), _TILE_ROWS, device=device, dtype=torch.int32)):
        quantize_fp8_rows(x, transpose=True, valid_rows=valid)
        quantize_fp8_rows(x[:_TILE_ROWS], transpose=True, valid_rows=valid)
        quantize_fp8_both_rows(x, valid_rows=valid)


def _validate_weight(weight: torch.Tensor) -> None:
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.size(0) % 16
        or weight.size(1) % 16
    ):
        raise ValueError("FP8 linear requires contiguous bf16 weights with both dimensions divisible by 16.")


def require_fp8_linear(weight: torch.Tensor) -> torch.Tensor:
    """Check the projection before warm-up so an unsupported FP8 request fails at configuration."""
    if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (9, 0):
        raise RuntimeError("FP8 linear requires an NVIDIA Hopper SM90 device.")
    _validate_weight(weight)
    return weight


@torch.no_grad()
def _write_weight(weight: torch.Tensor, out: FP8Weight) -> None:
    if not weight.is_cuda:
        encoded = (*quantize_fp8_rows(weight), *quantize_fp8_rows(weight, transpose=True))
        for dst, src in zip(out, encoded, strict=True):
            dst.copy_(src)
        return
    rows, width = weight.shape
    grid = triton.cdiv(rows, _DUAL_TILE), triton.cdiv(width, _DUAL_TILE)
    # The two FP8 destinations are unused until the cast. Each partial needs four bytes per 128 values.
    row_max, col_max = out.rows.view(torch.float32), out.columns.view(torch.float32)
    _weight_amax_kernel[grid](weight, row_max, col_max, rows, width, _DUAL_TILE, num_warps=8)
    groups = triton.cdiv(rows, 32) + triton.cdiv(width, 32)
    _weight_scales_kernel[(groups,)](row_max, col_max, out.scales, out.column_scales, rows, width, _DUAL_TILE, 32)
    _quantize_both_kernel[(triton.cdiv(rows, 64), triton.cdiv(width, 128))](
        weight, *out, None, None, None, rows, width, 64, 128, _MAX_SPLITS
    )


def quantize_weight_fp8_both(weight: torch.Tensor) -> FP8Weight:
    """Reduce both axes together, then encode both layouts from one load of each tile with the final scales."""
    _validate_weight(weight)
    out = FP8Weight(*_empty_layouts(weight, weight.size(0)))
    _write_weight(weight, out)
    return out


class FP8WeightCache:
    """One set of live FP8 matrices shared by all decoder shapes, including eager recomputation."""

    def __init__(self, *, capture: bool):
        _install_step_hook()
        self._capture = capture
        self._stream = None
        self._layout = None
        self._stamp = None
        self._graph = None
        self._values = ()

    def refresh(self, weights, leaves=()) -> tuple[FP8Weight, ...]:
        """Refresh before forward. Packed leaves share storage but have independent version counters."""
        if weights[0].is_cuda:
            stream = torch.cuda.current_stream(weights[0].device)
            # An external capture has no Python refresh between replays. A second stream must not overwrite
            # the owner's matrices while the owner's backward still reads them.
            if torch.cuda.is_current_stream_capturing() or (self._stream is not None and self._stream != stream):
                return tuple(quantize_weight_fp8_both(w) for w in weights)
            self._stream = stream
        layout = tuple((w.data_ptr(), w.shape, w.stride(), w.dtype, w.device) for w in weights)
        stamp = (_step_epoch, tuple(w._version for w in weights), tuple(w._version for w in leaves))
        if layout != self._layout:
            self._graph = None
            self._values = tuple(quantize_weight_fp8_both(w) for w in weights)
            if self._capture and weights[0].is_cuda:
                # One independent replay updates every bucket's inputs without recording casts in either graph.
                with torch.cuda.device(weights[0].device):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._update(weights)
                    self._graph = graph
            self._layout = layout
        elif stamp != self._stamp:
            if self._graph is None:
                self._update(weights)
            else:
                self._graph.replay()
        self._stamp = stamp
        return self._values

    def _update(self, weights):
        for weight, buffers in zip(weights, self._values, strict=True):
            _write_weight(weight, buffers)


def _scaled_product(a, b, destination=None):
    lhs, scale_a = a
    rhs, scale_b = b
    return torch._scaled_mm(
        lhs, rhs.t(), scale_a, scale_b.t(), out_dtype=torch.bfloat16, use_fast_accum=True, out=destination
    )


class _FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, destination, valid_rows, encoded):
        ctx.save_for_backward(x, weight, valid_rows, encoded.columns, encoded.column_scales)
        ctx.destination = destination
        rows = x.flatten(0, -2).contiguous()
        out = _scaled_product(quantize_fp8_rows(rows), (encoded.rows, encoded.scales))
        return out[: rows.size(0)].view(*x.shape[:-1], weight.size(0))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, _, valid_rows, columns, scales = ctx.saved_tensors
        rows = dy.flatten(0, -2).contiguous()
        dy_rows, dy_columns = quantize_fp8_both_rows(rows, valid_rows=valid_rows)
        dx = _scaled_product(dy_rows, (columns, scales))
        del dy_rows  # The activation transpose can reuse this storage.
        dw = _scaled_product(
            dy_columns,
            quantize_fp8_rows(x.flatten(0, -2).contiguous(), transpose=True, valid_rows=valid_rows),
            ctx.destination,
        )
        return dx[: rows.size(0)].view_as(x), dw, None, None, None


def _validate_projection(x, weight, destination, valid_rows):
    if x.ndim < 2 or x.size(-1) != weight.size(1) or x.device != weight.device:
        raise ValueError("FP8 linear needs activations matching the projection's input width and device.")
    if destination is not None and (
        destination.shape != weight.shape
        or destination.dtype != weight.dtype
        or destination.device != weight.device
        or destination.requires_grad
        or not destination.is_contiguous()
    ):
        raise ValueError(
            "The FP8 weight gradient destination must match the projection and be contiguous and detached."
        )
    _validate_valid_rows(x, valid_rows)


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    destination: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    encoded: FP8Weight | None = None,
) -> torch.Tensor:
    """Project bf16 rows using a checked weight and optionally write dW into a graph-owned buffer."""
    _validate_projection(x, weight, destination, valid_rows)
    # Standalone captures have no decoder to refresh inputs between replays.
    if encoded is None:
        encoded = quantize_weight_fp8_both(weight)
    return _FP8Linear.apply(x, weight, destination, valid_rows, encoded)


@triton.jit(do_not_specialize=["rows"])
def _partition_rows_kernel(
    x, out, scales, valid_rows, rows, width, TRANSPOSE: tl.constexpr, R: tl.constexpr, K: tl.constexpr
):
    # Transposing before scaling puts the contracted dimension last in both operands.
    r = tl.program_id(0) * R + tl.arange(0, R)
    part = tl.program_id(1)
    k = part * K + tl.arange(0, K)
    if TRANSPOSE:
        active = rows if valid_rows is None else tl.minimum(rows, tl.load(valid_rows))
        values = tl.trans(_column_tile(x, k, r, active, width))
        count = width
    else:
        values = _column_tile(x, r, k, rows, width)
        count = rows
    scale = _dequant_scale(tl.max(tl.abs(values), axis=1))
    tl.store(scales + part * count + r, scale, mask=r < count)
    offsets = r[:, None].to(tl.int64) * (tl.num_programs(1) * K) + k[None, :]
    tl.store(out + offsets, (values * (1.0 / scale[:, None])).to(tl.float8e4nv), mask=r[:, None] < count)


@triton.jit(do_not_specialize=["m", "parts"])
def _partitioned_product_kernel(a, sa, b, sb, out, m, n, parts, TILE: tl.constexpr, K: tl.constexpr):
    # Group output rows so neighboring programs can reuse both operands in L2.
    row, col = tl.swizzle2d(tl.program_id(1), tl.program_id(0), tl.num_programs(1), tl.num_programs(0), 8)
    r = row * TILE + tl.arange(0, TILE)
    c = col * TILE + tl.arange(0, TILE)
    k = tl.arange(0, K)
    lhs = a + r[:, None].to(tl.int64) * (parts * K) + k[None, :]
    rhs = b + c[:, None].to(tl.int64) * (parts * K) + k[None, :]
    acc = tl.full((TILE, TILE), 0.0, tl.float32)
    for part in range(parts):
        left = tl.load(lhs + part * K, mask=r[:, None] < m, other=0.0)
        right = tl.load(rhs + part * K, mask=c[:, None] < n, other=0.0)
        ls = tl.load(sa + part * m + r, mask=r < m, other=0.0)
        rs = tl.load(sb + part * n + c, mask=c < n, other=0.0)
        product = tl.dot(left, tl.trans(right), out_dtype=tl.float32, max_num_imprecise_acc=32)
        acc += product * (ls[:, None] * rs[None, :])
    # Reduce in registers so a large dW never needs a full fp32 scratch matrix per partition.
    offsets = r[:, None].to(tl.int64) * n + c[None, :]
    tl.store(out + offsets, acc, mask=(r[:, None] < m) & (c[None, :] < n))


def _partition_rows(x, transpose, valid_rows):
    count, length = x.shape[::-1] if transpose else x.shape
    parts = triton.cdiv(length, _PARTITION)
    out = x.new_empty((count, parts * _PARTITION), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((parts, count), dtype=torch.float32)
    _partition_rows_kernel[(triton.cdiv(count, _PRODUCT_TILE), parts)](
        x, out, scales, valid_rows, *x.shape, transpose, _PRODUCT_TILE, _PARTITION
    )
    return out, scales


def _partitioned_product(a, b, *, weight_grad=False, valid_rows=None, destination=None):
    """Compute G @ W in output-channel partitions or G.T @ X in token partitions."""
    lhs, sa = _partition_rows(a, weight_grad, valid_rows)
    rhs, sb = _partition_rows(b, True, valid_rows)
    m, n = lhs.size(0), rhs.size(0)
    out = a.new_empty((m, n)) if destination is None else destination
    _partitioned_product_kernel[(triton.cdiv(n, _PRODUCT_TILE), triton.cdiv(m, _PRODUCT_TILE))](
        lhs, sa, rhs, sb, out, m, n, sa.size(0), _PRODUCT_TILE, _PARTITION, num_stages=3
    )
    return out


def warm_fp8_backward(device: torch.device) -> None:
    """Warm both operand layouts and the device-length variant used by graph replay."""
    x = torch.zeros((_PARTITION, _PARTITION), device=device, dtype=torch.bfloat16)
    valid = torch.full((), _PARTITION, device=device, dtype=torch.int32)
    _partitioned_product(x, x)
    _partitioned_product(x, x, weight_grad=True, valid_rows=valid)


class _FP8BackwardLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, destination, valid_rows):
        ctx.save_for_backward(x, weight, valid_rows)
        ctx.destination = destination
        return F.linear(x, weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, valid_rows = ctx.saved_tensors
        grad = dy.flatten(0, -2).contiguous()
        dx = _partitioned_product(grad, weight).view_as(x)
        dw = _partitioned_product(
            grad, x.flatten(0, -2).contiguous(), weight_grad=True, valid_rows=valid_rows, destination=ctx.destination
        )
        return dx, dw, None, None


def fp8_backward_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    destination: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    encoded: None = None,
) -> torch.Tensor:
    """Keep the projection in bf16 and partition each FP8 gradient along its contraction axis."""
    _validate_projection(x, weight, destination, valid_rows)
    _validate_weight(weight)
    if encoded is not None or x.dtype != torch.bfloat16 or not x.numel():
        raise ValueError("Backward-only FP8 requires nonempty bf16 activations and uncached bf16 weights.")
    return _FP8BackwardLinear.apply(x, weight, destination, valid_rows)
