"""E4M3 frozen projections for Muse Glimmer LoRA.

One scale per weight row, one per token. Backward folds the weight scales into the
output gradient. A stream-local workspace shares storage between row quantization
and transposition, retaining transposes only when the activation plan has room.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels import lora_dropout
from halo.kernels.centered_rms_norm import SCALE_FLOOR as _SCALE_FLOOR
from halo.kernels.centered_rms_norm import magnitude as _magnitude
from halo.kernels.centered_rms_norm import muse_gate_grads, muse_gate_product, quantize_rows_cpu
from halo.kernels.centered_rms_norm import round_row as _round_row
from halo.kernels.centered_rms_norm import row_scale as _row_scale
from halo.kernels.lowp.quantization import E4M3_MAX

logger = logging.getLogger(__name__)

_FP8 = torch.float8_e4m3fn
_ROW_TILE = 2048
_ROW_VALUES_PER_LANE = 40
_TRANSPOSE_TILE = 128
_MAX_GATE_WIDTH = 32768
_GATE_TILE = 2048


@triton.jit
def _read_row(X, W, col, START: tl.constexpr, END: tl.constexpr):
    v = tl.load(X + col, col < END - START, other=0.0).to(tl.float32)
    if W is not None:
        v *= tl.load(W + START + col, col < END - START, other=0.0)
    return v


@triton.jit(do_not_specialize=["strides"])
def _quantize_rows_kernel(
    Inputs,
    W,
    Out,
    Scales,
    strides,
    OFFSETS: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    maxima = tl.full((BLOCK,), 0.0, tl.float32)
    tiles = ()
    # Every tile has a single source pointer. Only the last tile of each split can be ragged.
    for i in tl.static_range(len(OFFSETS) - 1):
        x = Inputs[i] + row * strides[i]
        if KEEP:
            for start in tl.static_range(0, OFFSETS[i + 1] - OFFSETS[i], BLOCK):
                v = _read_row(x, W, start + cols, OFFSETS[i], OFFSETS[i + 1])
                maxima = tl.maximum(maxima, _magnitude(v))
                tiles += (v,)
        else:
            for start in tl.range(0, OFFSETS[i + 1] - OFFSETS[i], BLOCK, num_stages=2):
                v = _read_row(x, W, start + cols, OFFSETS[i], OFFSETS[i + 1])
                maxima = tl.maximum(maxima, _magnitude(v))
    scale = _row_scale(tl.max(maxima, 0), LIMIT, FLOOR)
    tl.store(Scales + row, scale)
    dst = Out + row * OFFSETS[-1]
    for i in tl.static_range(len(OFFSETS) - 1):
        if KEEP:
            for start in tl.static_range(0, OFFSETS[i + 1] - OFFSETS[i], BLOCK):
                col = start + cols
                tl.store(dst + OFFSETS[i] + col, _round_row(tiles[0], scale, LIMIT), col < OFFSETS[i + 1] - OFFSETS[i])
                tiles = tiles[1:]
        else:
            x = Inputs[i] + row * strides[i]
            for start in tl.range(0, OFFSETS[i + 1] - OFFSETS[i], BLOCK, num_stages=2):
                col = start + cols
                v = _read_row(x, W, col, OFFSETS[i], OFFSETS[i + 1])
                tl.store(dst + OFFSETS[i] + col, _round_row(v, scale, LIMIT), col < OFFSETS[i + 1] - OFFSETS[i])


@triton.jit(do_not_specialize=["stride"])
def _quantize_with_scales_kernel(
    X, W, Out, Scales, stride, WIDTH: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    v = _read_row(X + row * stride, W, col, 0, WIDTH)
    tl.store(Out + row * WIDTH + col, _round_row(v, tl.load(Scales + row), LIMIT), col < WIDTH)


@triton.jit
def _gate_tile(Gate, Value, row, col, sg, sv, WIDTH: tl.constexpr, SILU: tl.constexpr):
    g = tl.load(Gate + row * sg + col, col < WIDTH, other=0.0).to(tl.float32)
    u = tl.load(Value + row * sv + col, col < WIDTH, other=0.0).to(tl.float32)
    return muse_gate_product(g, u, SILU, True, tl.bfloat16).to(tl.bfloat16)


@triton.jit(do_not_specialize=["sg", "sv"])
def _gate_quantize_kernel(
    Gate,
    Value,
    Act,
    Quant,
    Scales,
    sg,
    sv,
    WIDTH: tl.constexpr,
    SILU: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    base = row * WIDTH
    if WIDTH <= BLOCK:
        v = _gate_tile(Gate, Value, row, cols, sg, sv, WIDTH, SILU)
        tl.store(Act + base + cols, v, cols < WIDTH)
        amax = tl.max(_magnitude(v.to(tl.float32)), 0)
    else:
        # The BF16 adapter operand already holds each rounded tile. Keep only the running maxima live.
        maxima = tl.full((BLOCK,), 0.0, tl.float32)
        for start in tl.range(0, WIDTH, BLOCK, num_stages=1):
            col = cols + start
            part = _gate_tile(Gate, Value, row, col, sg, sv, WIDTH, SILU)
            tl.store(Act + base + col, part, col < WIDTH)
            maxima = tl.maximum(maxima, _magnitude(part.to(tl.float32)))
        amax = tl.max(maxima, 0)
    scale = _row_scale(amax, LIMIT, FLOOR)
    tl.store(Scales + row, scale)
    if Quant is not None:
        if WIDTH <= BLOCK:
            tl.store(Quant + base + cols, _round_row(v.to(tl.float32), scale, LIMIT), cols < WIDTH)
        else:
            tl.debug_barrier()
            for start in tl.range(0, WIDTH, BLOCK, num_stages=1):
                col = cols + start
                part = tl.load(Act + base + col, col < WIDTH, other=0.0).to(tl.float32)
                tl.store(Quant + base + col, _round_row(part, scale, LIMIT), col < WIDTH)


@triton.jit
def _gate_quantize_pack_kernel(
    Act, Scales, Mask, Quant, Packed, WIDTH: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * BLOCK
    col = start + tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    scale = tl.load(Scales + row)
    v = tl.load(Act + offset, col < WIDTH, other=0.0).to(tl.float32)
    tl.store(Quant + offset, _round_row(v, scale, LIMIT), col < WIDTH)
    # One aligned uint64 contains eight native boolean mask bytes in little-endian order.
    word = start // 8 + tl.arange(0, BLOCK // 8)
    index = row * (WIDTH // 8) + word
    bits = tl.load(Mask + index, word < WIDTH // 8, other=0)
    tl.store(Packed + index, lora_dropout.pack_mask_byte(bits), word < WIDTH // 8)


@triton.jit(do_not_specialize=["sg", "sv"])
def _gate_dropout_kernel(
    Gate,
    Value,
    Packed,
    Dropped,
    sg,
    sv,
    scale,
    WIDTH: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    v = _gate_tile(Gate, Value, row, col, sg, sv, WIDTH, SILU)
    offset = row * WIDTH + col
    tl.store(Dropped + offset, lora_dropout.masked_lora_tile(v, Packed, offset, col < WIDTH, scale), col < WIDTH)


@triton.jit(do_not_specialize=["sg", "sv", "rows"])
def _gate_backward_kernel(
    Inputs,
    Packed,
    Frozen,
    Adapter,
    DH,
    A,
    rows,
    sg,
    sv,
    scale,
    WIDTH: tl.constexpr,
    SILU: tl.constexpr,
    RANK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    if RANK:
        row = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)[:, None]
        col = tl.program_id(1) * N + tl.arange(0, N)[None, :]
        mask = (row < rows) & (col < WIDTH)
        adapter = lora_dropout.lora_dx_tile(DH, A, row, col, rows, WIDTH, RANK)
    else:
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * N + tl.arange(0, N)
        mask = col < WIDTH
        adapter = tl.load(Adapter + row * WIDTH + col, mask, other=0.0)
    offset = row * WIDTH + col
    # Two operands, optional FP8 scales and an optional final pointer for the reconstructed dropout input.
    g = tl.load(Inputs[0] + row * sg + col, mask, other=0.0).to(tl.float32)
    u = tl.load(Inputs[1] + row * sv + col, mask, other=0.0).to(tl.float32)
    if len(Inputs) >= 4:
        g = (g * tl.load(Inputs[2] + row, row < rows, other=0.0)).to(tl.bfloat16).to(tl.float32)
        u = (u * tl.load(Inputs[3] + row, row < rows, other=0.0)).to(tl.bfloat16).to(tl.float32)
    frozen = tl.load(Frozen + offset, mask, other=0.0)
    masked = lora_dropout.masked_lora_tile(adapter, Packed, offset, mask, scale)
    dout = (frozen.to(tl.float32) + masked.to(tl.float32)).to(tl.bfloat16)
    dg, du = muse_gate_grads(g, u, dout.to(tl.float32), SILU, True, tl.bfloat16)
    if len(Inputs) % 2:
        act = muse_gate_product(g, u, SILU, True, tl.bfloat16).to(tl.bfloat16)
        tl.store(Inputs[-1] + offset, lora_dropout.masked_lora_tile(act, Packed, offset, mask, scale), mask)
    # The frozen gradient is private. Its storage can hold the first derivative.
    tl.store(Frozen + offset, dg, mask)
    tl.store(Adapter + offset, du.to(tl.bfloat16), mask)


@triton.jit
def _restore_rows_kernel(Q, Scales, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    values = tl.load(Q + offset, col < WIDTH, other=0.0).to(tl.float32)
    tl.store(Out + offset, values * tl.load(Scales + row), col < WIDTH)


@triton.jit
def _transpose_kernel(W, T, N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr):
    n = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    k = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    tile = tl.load(W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), other=0)
    tl.store(T + k[:, None] * N + n[None, :], tl.trans(tile), (k[:, None] < K) & (n[None, :] < N))


def _quantize_into(
    parts: tuple[torch.Tensor, ...],
    out: torch.Tensor,
    scales: torch.Tensor,
    fold: torch.Tensor | None = None,
) -> None:
    if not out.numel():
        return
    if not out.is_cuda:
        quantize_rows_cpu(parts, out, scales, fold)
        return

    rows, width = out.shape
    sizes = tuple(p.size(1) for p in parts)
    inputs = tuple(p if p.stride(1) == 1 else p.contiguous() for p in parts)
    # Smaller tiles limit padding on the narrow key and value splits.
    block = _ROW_TILE // 2 if len(parts) > 2 else _ROW_TILE
    if len(parts) == 1 and width <= 8192:
        block = triton.next_power_of_2(width)
    # Bound live FP32 tiles per thread. Oversized rows (including the output head) stream twice.
    padded = sum(triton.cdiv(size, block) for size in sizes) * block
    keep = padded < 16 * 32 * _ROW_VALUES_PER_LANE
    warps = 16 if keep and padded > 8 * 32 * _ROW_VALUES_PER_LANE else 8
    if not keep:
        # A pipelined read of both the gradient and its fold must fit alongside the running maximum.
        block = _ROW_TILE // 2
    _quantize_rows_kernel[(rows,)](
        inputs,
        fold,
        out,
        scales,
        tuple(p.stride(0) for p in inputs),
        tuple(accumulate(sizes, initial=0)),
        E4M3_MAX,
        _SCALE_FLOOR,
        block,
        keep,
        num_warps=warps,
    )


def _row_storage(x, width, workspace, reserved=0, scales=None):
    if workspace is not None:
        if workspace.scratch.device != x.device or reserved < 0:
            raise ValueError("Muse FP8 needs a workspace on the input device with a nonnegative reservation.")
        if not torch.is_grad_enabled() and (pair := workspace.row_buffers(x.shape[0], width, reserved)) is not None:
            return pair if scales is None else (pair[0], scales)
    if scales is None:
        scales = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
    return torch.empty((x.shape[0], width), device=x.device, dtype=_FP8), scales


def quantize_muse_rows(
    parts: tuple[torch.Tensor, ...],
    fold: torch.Tensor | None = None,
    *,
    workspace: MuseFP8Workspace | None = None,
    reserved: int = 0,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize up to four splits, or one matrix with precomputed scales. Scratch lasts until the next GEMM."""
    if not 1 <= len(parts) <= 4:
        raise ValueError("Muse FP8 expects one to four input matrices.")
    x = parts[0]
    if any(p.ndim != 2 or p.shape[0] != x.shape[0] or p.device != x.device for p in parts):
        raise ValueError("Muse FP8 needs matrices on one device with the same token count.")
    width = sum(p.shape[1] for p in parts)
    if fold is not None and (fold.shape != (1, width) or fold.device != x.device or not fold.is_contiguous()):
        raise ValueError("Muse FP8 needs a contiguous row of weight scales matching the gradient columns.")
    if scales is not None and (
        len(parts) != 1
        or scales.shape != (x.size(0), 1)
        or scales.dtype != torch.float32
        or scales.device != x.device
        or not scales.is_contiguous()
    ):
        raise ValueError("Precomputed Muse scales require one matrix and a contiguous FP32 column on its device.")
    out, row_scales = _row_storage(x, width, workspace, reserved, scales)
    if scales is None:
        _quantize_into(parts, out, row_scales, fold)
    elif x.is_cuda and out.numel():
        src = x if x.stride(1) == 1 else x.contiguous()
        grid = (x.size(0), triton.cdiv(width, _ROW_TILE))
        _quantize_with_scales_kernel[grid](
            src, fold, out, scales, src.stride(0), width, E4M3_MAX, _ROW_TILE, num_warps=8
        )
    elif not x.is_cuda:
        v = x.float() if fold is None else x.float() * fold
        out.copy_((v / scales).clamp(-E4M3_MAX, E4M3_MAX))
    return out, row_scales


def restore_muse_rows(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand an owned, row-scaled E4M3 checkpoint split directly into its BF16 replay buffer."""
    if not q.is_cuda:
        return (q.float() * scales).bfloat16()
    out = torch.empty_like(q, dtype=torch.bfloat16)
    rows, width = q.shape
    block = min(1024, triton.next_power_of_2(width))
    _restore_rows_kernel[(rows, triton.cdiv(width, block))](q, scales, out, width, block, num_warps=4)
    return out


def _check_mm_out(out: torch.Tensor, a: torch.Tensor, bt: torch.Tensor, dtype: torch.dtype) -> None:
    if out.shape != (a.size(0), bt.size(0)) or out.dtype != dtype or out.device != a.device or not out.is_contiguous():
        raise ValueError("Muse FP8 needs a contiguous GEMM destination matching the result shape, dtype and device.")


def _scaled_mm(
    a: torch.Tensor,
    bt: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    fast_accum: bool,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        _check_mm_out(out, a, bt, out_dtype)
    if a.size(0) == 0:
        return out if out is not None else a.new_empty((0, bt.size(0)), dtype=out_dtype)
    if a.device.type == "cpu":
        with torch.autocast("cpu", enabled=False):
            y = ((a.float() @ bt.float().t()) * sa * sb).to(out_dtype)
    else:
        # Meta has only the functional overload. CUDA writes directly into the caller's chunk.
        y = torch._scaled_mm(
            a,
            bt.t(),
            scale_a=sa,
            scale_b=sb,
            out_dtype=out_dtype,
            use_fast_accum=fast_accum,
            out=None if a.is_meta else out,
        )
    return y if out is None or y is out else out.copy_(y)


def _quantize_gate(gate, value, act, q, sx, silu):
    rows, width = gate.shape
    # A single tile needs no second read. Wider rows use a bounded streaming loop.
    block = triton.next_power_of_2(width) if width <= 2 * _GATE_TILE else _GATE_TILE
    _gate_quantize_kernel[(rows,)](
        gate,
        value,
        act,
        q,
        sx,
        gate.stride(0),
        value.stride(0),
        width,
        silu,
        E4M3_MAX,
        _SCALE_FLOOR,
        block,
        num_warps=8,
    )


def _quantize_and_pack(act, sx, mask, q):
    rows, width = act.shape
    packed = torch.empty(act.numel() // 8, dtype=torch.uint8, device=act.device)
    block = min(_GATE_TILE, triton.next_power_of_2(width))
    _gate_quantize_pack_kernel[(rows, triton.cdiv(width, block))](
        act, sx, mask.view(torch.uint64), q, packed, width, E4M3_MAX, block, num_warps=4
    )
    return packed


def _gate_activation(left, right, silu, *, workspace=None, packed=None, scale=1.0, p=0.0):
    """Produce both GEMM inputs, or reconstruct only the masked BF16 input during compact backward."""
    gate, value = (left, right) if silu else (right, left)
    rows, width = gate.shape
    if not gate.is_cuda:
        act = (F.silu(gate) if silu else gate.sigmoid()) * value
        if workspace is None:
            return act if packed is None else lora_dropout.reconstruct_dropout_input(act, packed, scale)
        q, sx = quantize_muse_rows((act,), workspace=workspace)
        if p:
            act, mask = torch.ops.aten.native_dropout.default(act, p, True)
            packed = lora_dropout.pack_bool_masks_1bit((mask,))[0]
        return act, q, sx, packed

    act = torch.empty_like(gate, memory_format=torch.contiguous_format)
    if workspace is None:
        block = 1024
        _gate_dropout_kernel[(rows, triton.cdiv(width, block))](
            gate, value, packed, act, gate.stride(0), value.stride(0), scale, width, silu, block, num_warps=4
        )
        return act
    q, sx = _row_storage(gate, width, workspace)
    fuse_pack = bool(p) and width > 2 * _GATE_TILE and width % 8 == 0
    _quantize_gate(gate, value, act, None if fuse_pack else q, sx, silu)
    if p:
        # Keep ATen in charge of the RNG counter, including under checkpoint replay.
        dropped, mask = torch.ops.aten.native_dropout.default(act, p, True)
        packed = _quantize_and_pack(act, sx, mask, q) if fuse_pack else lora_dropout.pack_bool_masks_1bit((mask,))[0]
        act = dropped
    return act, q, sx, packed


def _gate_backward(left, right, silu, frozen, dh, wa, packed, scale, *, scales=(None, None), dropped=None):
    """Fold the adapter contraction into both gate derivatives when its rank fits one tile."""
    gate, value = (left, right) if silu else (right, left)
    fused = lora_dropout.supports_lora_dx(dh, wa)
    adapter = torch.empty_like(frozen) if fused else dh @ wa
    if gate.is_cuda:
        rows, width = gate.shape
        m, n = (lora_dropout.LORA_DX_ROWS, lora_dropout.LORA_DX_COLS) if fused else (1, 1024)
        dg, du = frozen, adapter
        inputs = (gate, value)
        if scales[0] is not None:
            # Sigmoid takes (value, gate), whereas the kernel always reads the gate first.
            inputs += scales if silu else scales[::-1]
        if dropped is not None:
            inputs += (dropped,)
        _gate_backward_kernel[(triton.cdiv(rows, m), triton.cdiv(width, n))](
            inputs,
            packed,
            dg,
            du,
            dh if fused else None,
            wa if fused else None,
            rows,
            gate.stride(0),
            value.stride(0),
            scale,
            width,
            silu,
            wa.size(0) if fused else 0,
            m,
            n,
            num_warps=4,
        )
    else:
        dx = (
            frozen + adapter
            if packed is None
            else lora_dropout.fused_packed_dropout_bwd_sum((adapter,), (packed,), (scale,), residual=frozen)
        )
        if silu:
            dg = torch.ops.aten.silu_backward.default(dx * value, gate)
            du = dx * F.silu(gate)
        else:
            sigmoid = gate.sigmoid()
            dg = torch.ops.aten.sigmoid_backward.default(dx * value, sigmoid)
            du = dx * sigmoid
    return (dg, du) if silu else (du, dg)


@dataclass
class _RetainedTranspose:
    data: torch.Tensor
    sources: tuple[torch.Tensor, ...]
    versions: tuple[int, ...]


class MuseFP8Workspace:
    """One stream consumes both borrowed GEMM operands before the next projection can reuse them."""

    def __init__(self, device: torch.device, capacity: int, max_inputs: int):
        self.fast_accum = env_flag("HALO_MUSE_FP8_FAST_ACCUM", device.type == "cuda")
        self.bwd_fp16 = env_flag("HALO_MUSE_FP8_BWD_FP16")
        self.scratch = torch.empty(capacity, device=device, dtype=_FP8)
        self.ones = torch.ones((1, max_inputs), device=device, dtype=torch.float32)
        self.stream = torch.cuda.current_stream(device) if self.scratch.is_cuda else None
        self._rows: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._transposes: dict[torch.Tensor, _RetainedTranspose] = {}
        self.storage_generation = 0
        self._reset_dropout_budget()

    def row_buffers(self, rows: int, width: int, reserved: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Borrow aligned views after the live weight transpose. Oversized operands need their own storage."""
        self._check_stream()
        key = (width, reserved)
        pair = self._rows.get(key)
        if pair is not None and pair[0].size(0) == rows:
            return pair
        start = (reserved + 15) // 16 * 16
        end = start + rows * width
        scale_start = (end + 15) // 16 * 16
        scale_end = scale_start + rows * torch.float32.itemsize
        if scale_end > self.scratch.numel() or not rows:
            return None
        out = self.scratch[start:end].view(rows, width)
        scales = self.scratch[scale_start:scale_end].view(torch.float32).view(rows, 1)
        self._rows[key] = (out, scales)
        return out, scales

    @property
    def retained_bytes(self) -> int:
        return sum(entry.data.nbytes for entry in self._transposes.values())

    @torch.no_grad()
    def retain_transposes(self, groups: dict[MuseFP8Slab, list[torch.Tensor]], budget_bytes: int) -> int:
        """Resize within an absolute budget, preserving allocations common to both plans."""
        self._check_stream()
        slabs = list(groups)
        if sum(s.weight.nbytes for s in slabs) > budget_bytes:
            # Keeping a wide slab also frees its scratch prefix for the folded gradient.
            slabs.sort(key=lambda s: s.weight.nbytes, reverse=True)
        selected = {}
        used = 0
        for slab in slabs:
            weight = slab.weight
            if used + weight.nbytes <= budget_bytes:
                selected[weight] = (weight, *groups[slab])
                used += weight.nbytes
        self.storage_generation += 1
        self._reset_dropout_budget()
        for weight in tuple(self._transposes):
            if weight not in selected:
                del self._transposes[weight]
        for weight, sources in selected.items():
            if weight in self._transposes:
                entry = self._transposes[weight]
                if tuple(map(id, entry.sources)) != tuple(map(id, sources)):
                    entry.sources = sources
                    entry.versions = ()
                continue
            try:
                data = weight.new_empty(weight.shape[::-1])
            except torch.OutOfMemoryError:
                self.clear_transposes()
                logger.warning("Insufficient contiguous memory for Muse FP8 transposes. Using shared scratch.")
                return 0
            self._transpose_into(weight, data)
            self._transposes[weight] = _RetainedTranspose(data, sources, tuple(t._version for t in sources))
        # Dropout retention is workspace-wide. The frozen attention gate has no adapter or dropout.
        if len(self._transposes) == len(groups):
            self.group_input_bytes_per_token = sum(
                slab.adapter_count * slab.weight.size(1) * torch.bfloat16.itemsize
                for slab in slabs
                if slab.adapter_count > 1
            )
            self.gated_input_bytes_per_token = sum(
                slab.weight.size(1) * torch.bfloat16.itemsize
                for slab in slabs
                if len(slab.sizes) == slab.adapter_count == 1 and slab.weight.size(1) <= _MAX_GATE_WIDTH
            )
        return used

    def clear_transposes(self) -> None:
        self.storage_generation += 1
        self._transposes.clear()
        self._reset_dropout_budget()

    def _reset_dropout_budget(self) -> None:
        self.group_input_bytes_per_token = 0
        self.gated_input_bytes_per_token = 0
        self.retain_group_inputs = False
        self.retain_gated_inputs = False

    def transpose(self, weight: torch.Tensor) -> torch.Tensor:
        """Return a contiguous [K, N] operand, borrowed until the next workspace use."""
        return self.transpose_for_grad(weight)[0]

    def owned_transpose(self, weight: torch.Tensor) -> torch.Tensor:
        """One temporary transpose for all CE chunks. Quantizing the next chunk can overwrite scratch."""
        self._check_stream()
        dst = weight.new_empty(weight.shape[::-1])
        self._transpose_into(weight, dst)
        return dst

    def retained_transpose(self, weight: torch.Tensor) -> torch.Tensor | None:
        """Refresh a retained slab after a write through the slab or any parameter alias."""
        self._check_stream()
        cached = self._transposes.get(weight)
        if cached is not None:
            versions = tuple(t._version for t in cached.sources)
            if cached.versions != versions:
                self._transpose_into(weight, cached.data)
                cached.versions = versions
            return cached.data
        return None

    def transpose_for_grad(self, weight: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return the operand and the scratch prefix that the gradient quantizer must preserve."""
        cached = self.retained_transpose(weight)
        if cached is not None:
            return cached, 0
        n, k = weight.shape
        if weight.numel() > self.scratch.numel():
            return self.owned_transpose(weight), 0
        dst = self.scratch[: weight.numel()].view(k, n)
        self._transpose_into(weight, dst)
        return dst, dst.numel()

    def _check_stream(self) -> None:
        if (
            self.stream is not None
            and torch.cuda.current_stream(self.scratch.device) != self.stream
            and not torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Muse FP8 shares one workspace. Use the training stream or disable FP8.")

    @staticmethod
    def _transpose_into(weight: torch.Tensor, dst: torch.Tensor) -> None:
        if weight.is_cuda:
            n, k = weight.shape
            tile = _TRANSPOSE_TILE
            grid = (triton.cdiv(n, tile), triton.cdiv(k, tile))
            _transpose_kernel[grid](weight.view(torch.uint8), dst.view(torch.uint8), n, k, tile, num_warps=8)
        else:
            dst.copy_(weight.t())


@dataclass(frozen=True, eq=False)
class MuseFP8Slab:
    """Row-packed frozen bases and their [1, N] dequantization scales."""

    weight: torch.Tensor
    scale: torch.Tensor
    sizes: tuple[int, ...]
    workspace: MuseFP8Workspace
    unadapted_tail: int = 0
    gate_up: bool = False

    @property
    def adapter_count(self) -> int:
        return len(self.sizes) - self.unadapted_tail

    def project(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Consume dense rows or a borrowed (FP8 matrix, per-token scale) pair immediately."""
        q, sx = x if isinstance(x, tuple) else quantize_muse_rows((x,), workspace=self.workspace)
        return _scaled_mm(q, self.weight, sx, self.scale, self.workspace.fast_accum, out=out)

    def project_gated(self, left: torch.Tensor, right: torch.Tensor, silu: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume borrowed FP8 rows before the next projection can reuse their storage."""
        act, q, sx, _ = _gate_activation(left, right, silu, workspace=self.workspace)
        return act, self.project((q, sx))

    def input_grad(
        self,
        grads: tuple[torch.Tensor, ...],
        *,
        transposed: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        wt, reserved = self.workspace.transpose_for_grad(self.weight) if transposed is None else (transposed, 0)
        g, sg = quantize_muse_rows(grads, self.scale, workspace=self.workspace, reserved=reserved, scales=scales)
        ones = self.workspace.ones[:, : self.weight.shape[1]]
        if self.gate_up and self.workspace.bwd_fp16:
            if out is not None:
                _check_mm_out(out, g, wt, torch.bfloat16)
            # An FP16 epilogue can overflow. Keep infinities visible to the non-finite step guard.
            dx = _scaled_mm(g, wt, sg, ones, self.workspace.fast_accum, out_dtype=torch.float16)
            return dx.bfloat16() if out is None else out.copy_(dx)
        return _scaled_mm(g, wt, sg, ones, self.workspace.fast_accum, out=out)


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, slab: MuseFP8Slab):
        ctx.slab = slab
        return slab.project(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        return ctx.slab.input_grad((grad,)), None


class MuseGatedLoRAFunction(torch.autograd.Function):
    """One node for the gated product, frozen projection and a single BF16 adapter."""

    @staticmethod
    def forward(ctx, left, right, wa, wb, slab, silu, p, scaling, compact, retain_fp8=False):
        act, q, sx, packed = _gate_activation(left, right, silu, workspace=slab.workspace, p=p)
        out = slab.project((q, sx))
        del q, sx
        h = F.linear(act, wa)
        out.addmm_(h, wb.t(), alpha=scaling)
        retain = wa.requires_grad and (not compact or slab.workspace.retain_gated_inputs)
        left_scale = right_scale = None
        if retain_fp8 and compact:
            # The forward and B gradient still use the original BF16 product. Never save a scratch view.
            left, left_scale = quantize_muse_rows((left,))
            right, right_scale = quantize_muse_rows((right,))
        ctx.save_for_backward(left, right, wa, wb, h, packed, act if retain else None, left_scale, right_scale)
        ctx.slab = slab
        ctx.silu = silu
        ctx.scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0
        ctx.scaling = scaling
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        left, right, wa, wb, h, packed, dropped, left_scale, right_scale = ctx.saved_tensors
        need_inputs = any(ctx.needs_input_grad[:2])
        dh = grad @ wb if need_inputs or ctx.needs_input_grad[2] else None
        db = grad.t() @ h if ctx.needs_input_grad[3] else None
        lora_dropout.scale_lora_grads((dh, db), (ctx.scaling,))
        dl = dr = da = None
        if dh is not None:
            fused = left.is_cuda and need_inputs
            if left_scale is not None and not fused:
                left = restore_muse_rows(left, left_scale)
                right = restore_muse_rows(right, right_scale)
            rebuild = ctx.needs_input_grad[2] and dropped is None
            if rebuild and not fused:
                dropped = _gate_activation(left, right, ctx.silu, packed=packed, scale=ctx.scale)
            if ctx.needs_input_grad[2] and not (rebuild and fused):
                da = dh.t() @ dropped
                # Release BF16 replay before either wide input gradient is allocated.
                del dropped
            if need_inputs:
                frozen = ctx.slab.input_grad((grad,))
                replay = torch.empty_like(frozen) if rebuild and fused else None
                dl, dr = _gate_backward(
                    left,
                    right,
                    ctx.silu,
                    frozen,
                    dh,
                    wa,
                    packed,
                    ctx.scale,
                    scales=(left_scale, right_scale),
                    dropped=replay,
                )
                if replay is not None:
                    da = dh.t() @ replay
        return (dl, dr, da, db, None, None, None, None, None, None)[: len(ctx.needs_input_grad)]


class MuseFP8Linear(nn.Linear):
    """Preserve the PEFT base and its hooks, including standalone calls on a slab slice."""

    slab: MuseFP8Slab
    slab_index: int
    scale: torch.Tensor

    @property
    def supports_gated_projection(self) -> bool:
        return len(self.slab.sizes) == 1 and self.in_features <= _MAX_GATE_WIDTH

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        slab = self.slab
        if len(slab.sizes) != 1:
            slab = MuseFP8Slab(self.weight, self.scale, (self.out_features,), slab.workspace)
        y = _FrozenProjection.apply(input.reshape(-1, self.in_features), slab)
        return y.view(*input.shape[:-1], self.out_features)


def retain_muse_fp8_transposes(model: nn.Module, budget_bytes: int) -> MuseFP8Workspace | None:
    """Share the single-device budget across decoder slabs and the frozen output head."""
    groups: dict[MuseFP8Slab, list[torch.Tensor]] = {}
    workspace = None
    for module in model.modules():
        if isinstance(module, MuseFP8Linear):
            slab = module.slab
            if workspace is not None and slab.workspace is not workspace:
                return None
            workspace = slab.workspace
            groups.setdefault(slab, []).append(module.weight)
    if workspace is not None and workspace.retain_transposes(groups, budget_bytes):
        return workspace
    return None


@torch.no_grad()
def pack_muse_fp8_group(
    bases: tuple[nn.Linear, ...], workspace: MuseFP8Workspace, *, unadapted_tail: int = 0, gate_up: bool = False
) -> MuseFP8Slab:
    """Pack eligible linears directly into one slab, releasing each original parameter's storage."""
    sizes = tuple(b.out_features for b in bases)
    first = bases[0].weight
    weight = torch.empty((sum(sizes), first.size(1)), device=first.device, dtype=_FP8)
    scale = torch.empty((1, sum(sizes)), device=first.device, dtype=torch.float32)
    slab = MuseFP8Slab(weight, scale, sizes, workspace, unadapted_tail, gate_up)
    for i, (base, rows, sw) in enumerate(zip(bases, weight.split(sizes), scale.split(sizes, dim=1), strict=True)):
        _quantize_into((base.weight,), rows, sw.t())
        vars(base).pop("_halo_stacked_pack", None)
        base.weight.data = rows
        base.__class__ = MuseFP8Linear
        base.register_buffer("scale", sw, persistent=False)
        base.slab = slab
        base.slab_index = i
    return slab


@torch.no_grad()
def warm_muse_fp8_kernels(slab: MuseFP8Slab, rows: int, *, silu: bool | None = None, rank: int = 0) -> None:
    """Launch the training GEMMs, including folded-gradient quantization, without consuming RNG."""
    x = torch.zeros((rows, slab.weight.size(1)), device=slab.weight.device, dtype=torch.bfloat16)
    slab.project(x)
    grads = tuple(x.new_zeros((rows, size)) for size in slab.sizes)
    slab.input_grad(grads)
    # Two rows keep the masks word-aligned even for widths that are only a multiple of 16.
    operands = x[:2] if rows >= 2 else x.new_zeros((2, x.size(1)))
    count = slab.adapter_count
    dh = x.new_zeros((operands.size(0), rank))
    wa = x.new_zeros((rank, x.size(1)))
    if count > 1 and lora_dropout.supports_lora_dx(dh, wa):
        lora_dropout.warm_lora_group(slab.sizes[:count], rank, x)
        masks = torch.zeros((count, operands.numel() // 8), device=x.device, dtype=torch.uint8)
        lora_dropout.group_lora_dx((dh,) * count, (wa,) * count, masks, operands, 1.0)
    if count:
        for width in set(slab.sizes):
            restore_muse_rows(*quantize_muse_rows((x.new_zeros((operands.size(0), width)),)))
        q, sx = quantize_muse_rows((operands,))
        restore_muse_rows(q, sx)
        if count > 1:
            lora_dropout.warm_retained_lora_inputs(q, sx, count)
    if silu is not None and x.size(1) <= _MAX_GATE_WIDTH:
        act, q, sx, _ = _gate_activation(operands, operands, silu, workspace=slab.workspace)
        if act.size(1) > 2 * _GATE_TILE and act.size(1) % 8 == 0:
            _quantize_gate(operands, operands, act, None, sx, silu)
            _quantize_and_pack(act, sx, torch.zeros_like(act, dtype=torch.bool), q)
        mask = torch.zeros((operands.numel() + 7) // 8, device=x.device, dtype=torch.uint8)
        for packed in (None, mask):
            _gate_activation(operands, operands, silu, packed=packed)
            for dropped in (None, act):
                _gate_backward(operands, operands, silu, operands.clone(), dh, wa, packed, 1.0, dropped=dropped)
                _gate_backward(q, q, silu, operands.clone(), dh, wa, packed, 1.0, scales=(sx, sx), dropped=dropped)
