"""Triton centered RMSNorm kernel for Muse Glimmer: ``y = (x.float() * rsqrt(mean(x.float()**2) + eps) * (1.0 + w.float())).to(x.dtype)``.
Computes forward and backward in fp32 with 64-bit offsets and atomic-free 2-stage fp32 weight-gradient reduction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.lowp.quantization import E4M3_MAX

SCALE_FLOOR = 1e-12

_MAX_BLOCK = 1024
_DW_BLOCK_W = 128
_DW_ROW_TILE = 32
_DW_ROWS_PER_BLOCK = 64
_MAX_DW_ROW_BLOCKS = 128
_ELEMENTWISE_BLOCK = 1024
# Below |z| = 0.005, tanh(z) == z bit-for-bit in both bf16 and fp16 (and preserves subnormals against libdevice FTZ).
_TANH_SMALL_Z = tl.constexpr(0.005)


@triton.jit
def _mul_rn(a, b):
    """IEEE fp32 multiply preserving subnormals (avoids Triton FTZ)."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _div_rn(a, b):
    """IEEE fp32 division preserving subnormals (avoids Triton FTZ)."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


def _row_block(width: int) -> int:
    return min(_MAX_BLOCK, max(16, triton.next_power_of_2(max(1, width))))


def _norm_launch_params(width: int) -> tuple[int, int]:
    """Return ``(BLOCK, SINGLE_PASS_CHUNKS)``; uses register-resident single-pass for widths in ``[5120, 8192]``."""
    if 5120 <= width <= 8192:
        return _MAX_BLOCK, triton.cdiv(width, _MAX_BLOCK)
    return _row_block(width), 0


@triton.jit
def magnitude(v):
    # Never turn a nonfinite gradient into a finite update through a saturating cast.
    return tl.where(v != v, float("inf"), tl.abs(v))


@triton.jit
def round_row(v, scale, LIMIT: tl.constexpr):
    return tl.clamp(tl.math.div_rn(v, scale), -LIMIT, LIMIT, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def row_scale(amax, LIMIT: tl.constexpr, FLOOR: tl.constexpr):
    return tl.where(amax == float("inf"), float("nan"), tl.maximum(tl.math.div_rn(amax, LIMIT), FLOOR))


def quantize_rows_cpu(
    parts: tuple[torch.Tensor, ...], out: torch.Tensor, scales: torch.Tensor, fold: torch.Tensor | None = None
) -> None:
    """Quantize a matrix of column splits using the same E4M3 rounding as the fused epilogues."""
    data = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).float()
    if fold is not None:
        data = data * fold
    amax = data.abs().amax(dim=1, keepdim=True)
    scales.copy_((amax / E4M3_MAX).clamp_min(SCALE_FLOOR).masked_fill(~amax.isfinite(), torch.nan))
    out.copy_((data / scales).clamp(-E4M3_MAX, E4M3_MAX))


@triton.jit
def _load_norm_row(x_ptr, base, width, eps, BLOCK: tl.constexpr, CHUNKS: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    tiles = ()
    if CHUNKS:
        for i in tl.static_range(CHUNKS):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
            squares += x * x
            tiles += (x,)
    else:
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
            squares += x * x
    return tiles, tl.rsqrt(tl.sum(squares, axis=0) / width + eps)


@triton.jit
def _store_norm_row(
    tiles,
    x_ptr,
    weight_ptr,
    out_ptr,
    q_ptr,
    scales_ptr,
    row,
    width,
    rstd,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
):
    base = row * width
    out_dtype = out_ptr.dtype.element_ty
    maxima = tl.zeros((BLOCK,), dtype=tl.float32)
    rounded = ()
    if CHUNKS:
        for i in tl.static_range(CHUNKS):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            weight = tl.load(weight_ptr + cols, mask=cols < width, other=0.0).to(tl.float32)
            y = (tiles[i] * rstd * (1.0 + weight)).to(out_dtype)
            tl.store(out_ptr + base + cols, y, mask=cols < width)
            if q_ptr is not None:
                # Scale the exact values seen by the adapters, after the BF16 rounding boundary.
                maxima = tl.maximum(maxima, magnitude(y.to(tl.float32)))
                rounded += (y,)
    else:
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=cols < width, other=0.0).to(tl.float32)
            y = (x * rstd * (1.0 + weight)).to(out_dtype)
            tl.store(out_ptr + base + cols, y, mask=cols < width)
            if q_ptr is not None:
                maxima = tl.maximum(maxima, magnitude(y.to(tl.float32)))
    if q_ptr is not None:
        scale = row_scale(tl.max(maxima, 0), LIMIT, FLOOR)
        tl.store(scales_ptr + row, scale)
        if CHUNKS:
            for i in tl.static_range(CHUNKS):
                cols = i * BLOCK + tl.arange(0, BLOCK)
                tl.store(q_ptr + base + cols, round_row(rounded[i].to(tl.float32), scale, LIMIT), mask=cols < width)
        else:
            tl.debug_barrier()
            for start in range(0, width, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                y = tl.load(out_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
                tl.store(q_ptr + base + cols, round_row(y, scale, LIMIT), mask=cols < width)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    scales_ptr,
    n_rows,
    width,
    eps,
    BLOCK: tl.constexpr,
    SINGLE_PASS_CHUNKS: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    tiles, rstd = _load_norm_row(x_ptr, row * width, width, eps, BLOCK, SINGLE_PASS_CHUNKS)
    tl.store(rstd_ptr + row, rstd)
    _store_norm_row(
        tiles, x_ptr, weight_ptr, out_ptr, q_ptr, scales_ptr, row, width, rstd, BLOCK, SINGLE_PASS_CHUNKS, LIMIT, FLOOR
    )


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    add_grad_ptr,
    n_rows,
    width,
    BLOCK: tl.constexpr,
    SINGLE_PASS_CHUNKS: tl.constexpr,
    HAS_ADD_GRAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * width
    rstd = tl.load(rstd_ptr + row)
    dx_dtype = dx_ptr.dtype.element_ty
    if SINGLE_PASS_CHUNKS > 0:
        c0 = tl.arange(0, BLOCK)
        g0 = tl.load(grad_ptr + base + c0, mask=c0 < width, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + base + c0, mask=c0 < width, other=0.0).to(tl.float32)
        w0 = tl.load(weight_ptr + c0, mask=c0 < width, other=0.0).to(tl.float32)
        gw0 = g0 * (1.0 + w0)
        dot = gw0 * x0
        if SINGLE_PASS_CHUNKS >= 2:
            c1 = BLOCK + c0
            g1 = tl.load(grad_ptr + base + c1, mask=c1 < width, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base + c1, mask=c1 < width, other=0.0).to(tl.float32)
            w1 = tl.load(weight_ptr + c1, mask=c1 < width, other=0.0).to(tl.float32)
            gw1 = g1 * (1.0 + w1)
            dot = dot + gw1 * x1
        if SINGLE_PASS_CHUNKS >= 3:
            c2 = 2 * BLOCK + c0
            g2 = tl.load(grad_ptr + base + c2, mask=c2 < width, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + c2, mask=c2 < width, other=0.0).to(tl.float32)
            w2 = tl.load(weight_ptr + c2, mask=c2 < width, other=0.0).to(tl.float32)
            gw2 = g2 * (1.0 + w2)
            dot = dot + gw2 * x2
        if SINGLE_PASS_CHUNKS >= 4:
            c3 = 3 * BLOCK + c0
            g3 = tl.load(grad_ptr + base + c3, mask=c3 < width, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + base + c3, mask=c3 < width, other=0.0).to(tl.float32)
            w3 = tl.load(weight_ptr + c3, mask=c3 < width, other=0.0).to(tl.float32)
            gw3 = g3 * (1.0 + w3)
            dot = dot + gw3 * x3
        if SINGLE_PASS_CHUNKS >= 5:
            c4 = 4 * BLOCK + c0
            g4 = tl.load(grad_ptr + base + c4, mask=c4 < width, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + base + c4, mask=c4 < width, other=0.0).to(tl.float32)
            w4 = tl.load(weight_ptr + c4, mask=c4 < width, other=0.0).to(tl.float32)
            gw4 = g4 * (1.0 + w4)
            dot = dot + gw4 * x4
        if SINGLE_PASS_CHUNKS >= 6:
            c5 = 5 * BLOCK + c0
            g5 = tl.load(grad_ptr + base + c5, mask=c5 < width, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + base + c5, mask=c5 < width, other=0.0).to(tl.float32)
            w5 = tl.load(weight_ptr + c5, mask=c5 < width, other=0.0).to(tl.float32)
            gw5 = g5 * (1.0 + w5)
            dot = dot + gw5 * x5
        if SINGLE_PASS_CHUNKS >= 7:
            c6 = 6 * BLOCK + c0
            g6 = tl.load(grad_ptr + base + c6, mask=c6 < width, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + base + c6, mask=c6 < width, other=0.0).to(tl.float32)
            w6 = tl.load(weight_ptr + c6, mask=c6 < width, other=0.0).to(tl.float32)
            gw6 = g6 * (1.0 + w6)
            dot = dot + gw6 * x6
        if SINGLE_PASS_CHUNKS >= 8:
            c7 = 7 * BLOCK + c0
            g7 = tl.load(grad_ptr + base + c7, mask=c7 < width, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + base + c7, mask=c7 < width, other=0.0).to(tl.float32)
            w7 = tl.load(weight_ptr + c7, mask=c7 < width, other=0.0).to(tl.float32)
            gw7 = g7 * (1.0 + w7)
            dot = dot + gw7 * x7
        coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) / width

        dx0 = (gw0 * rstd - x0 * coeff).to(dx_dtype).to(tl.float32)
        if HAS_ADD_GRAD:
            dx0 = dx0 + tl.load(add_grad_ptr + base + c0, mask=c0 < width, other=0.0).to(tl.float32)
        tl.store(dx_ptr + base + c0, dx0.to(dx_dtype), mask=c0 < width)
        if SINGLE_PASS_CHUNKS >= 2:
            dx1 = (gw1 * rstd - x1 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx1 = dx1 + tl.load(add_grad_ptr + base + c1, mask=c1 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c1, dx1.to(dx_dtype), mask=c1 < width)
        if SINGLE_PASS_CHUNKS >= 3:
            dx2 = (gw2 * rstd - x2 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx2 = dx2 + tl.load(add_grad_ptr + base + c2, mask=c2 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c2, dx2.to(dx_dtype), mask=c2 < width)
        if SINGLE_PASS_CHUNKS >= 4:
            dx3 = (gw3 * rstd - x3 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx3 = dx3 + tl.load(add_grad_ptr + base + c3, mask=c3 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c3, dx3.to(dx_dtype), mask=c3 < width)
        if SINGLE_PASS_CHUNKS >= 5:
            dx4 = (gw4 * rstd - x4 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx4 = dx4 + tl.load(add_grad_ptr + base + c4, mask=c4 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c4, dx4.to(dx_dtype), mask=c4 < width)
        if SINGLE_PASS_CHUNKS >= 6:
            dx5 = (gw5 * rstd - x5 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx5 = dx5 + tl.load(add_grad_ptr + base + c5, mask=c5 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c5, dx5.to(dx_dtype), mask=c5 < width)
        if SINGLE_PASS_CHUNKS >= 7:
            dx6 = (gw6 * rstd - x6 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx6 = dx6 + tl.load(add_grad_ptr + base + c6, mask=c6 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c6, dx6.to(dx_dtype), mask=c6 < width)
        if SINGLE_PASS_CHUNKS >= 8:
            dx7 = (gw7 * rstd - x7 * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx7 = dx7 + tl.load(add_grad_ptr + base + c7, mask=c7 < width, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + c7, dx7.to(dx_dtype), mask=c7 < width)
    else:
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += grad * (1.0 + weight) * x
        coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) / width
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dx = (grad * (1.0 + weight) * rstd - x * coeff).to(dx_dtype).to(tl.float32)
            if HAS_ADD_GRAD:
                dx = dx + tl.load(add_grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + cols, dx.to(dx_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "rows_per_block"])
def _centered_rms_norm_bwd_dw_partial_kernel(
    grad_ptr,
    x_ptr,
    rstd_ptr,
    partial_dw_ptr,
    n_rows,
    rows_per_block,
    width,
    ROW_TILE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    in_col = cols < width
    row_start = group_id * rows_per_block
    row_end = tl.minimum(row_start + rows_per_block, n_rows)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for step in range(0, rows_per_block, ROW_TILE):
        rows = row_start + step + tl.arange(0, ROW_TILE)
        in_row = rows < row_end
        mask = in_row[:, None] & in_col[None, :]
        offsets = rows[:, None] * width + cols[None, :]
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0).to(tl.float32)
        acc += tl.sum(grad * x * rstd[:, None], axis=0)
    tl.store(partial_dw_ptr + group_id * width + cols, acc, mask=in_col)


@triton.jit(do_not_specialize=["n_groups"])
def _centered_rms_norm_bwd_dw_reduce_kernel(
    partial_dw_ptr,
    dw_ptr,
    n_groups,
    width,
    BLOCK_W: tl.constexpr,
):
    cols = tl.program_id(0).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    in_col = cols < width
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for group in range(0, n_groups):
        acc += tl.load(partial_dw_ptr + group * tl.full((), width, dtype=tl.int64) + cols, mask=in_col, other=0.0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=in_col)


def _compute_dw(
    grad_out_2d: torch.Tensor, x_2d: torch.Tensor, rstd: torch.Tensor, weight_template: torch.Tensor
) -> torch.Tensor:
    """2-stage atomic-free fp32 weight-gradient reduction."""
    n_rows, width = x_2d.shape
    n_groups = min(triton.cdiv(n_rows, _DW_ROWS_PER_BLOCK), _MAX_DW_ROW_BLOCKS)
    rows_per_block = triton.cdiv(n_rows, n_groups)
    partial_dw = torch.empty((n_groups, width), device=x_2d.device, dtype=torch.float32)
    col_blocks = triton.cdiv(width, _DW_BLOCK_W)
    _centered_rms_norm_bwd_dw_partial_kernel[(n_groups, col_blocks)](
        grad_out_2d,
        x_2d,
        rstd,
        partial_dw,
        n_rows,
        rows_per_block,
        width,
        ROW_TILE=_DW_ROW_TILE,
        BLOCK_W=_DW_BLOCK_W,
    )
    grad_w = torch.empty_like(weight_template)
    _centered_rms_norm_bwd_dw_reduce_kernel[(col_blocks,)](
        partial_dw,
        grad_w,
        n_groups,
        width,
        BLOCK_W=_DW_BLOCK_W,
    )
    return grad_w


def _norm_fp8_rows(x_2d: torch.Tensor, ctx=None) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty(x_2d.shape, dtype=torch.float8_e4m3fn, device=x_2d.device)
    scales = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x_2d.device)
    if ctx is not None:
        ctx.mark_non_differentiable(q, scales)
        ctx.set_materialize_grads(False)
    else:
        quantize_rows_cpu((x_2d.detach(),), q, scales)
    return q, scales


class CenteredRMSNormFunction(torch.autograd.Function):
    """Autograd function for CUDA Triton centered RMSNorm."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float, return_fp8: bool = False):
        orig_shape = hidden_states.shape
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        width = orig_shape[-1]
        x_2d = hidden_states.view(-1, width)
        n_rows = x_2d.shape[0]
        pair = _norm_fp8_rows(x_2d, ctx) if return_fp8 else ()
        ctx.orig_shape = orig_shape
        out_2d = torch.empty_like(x_2d)
        if n_rows == 0:
            ctx.save_for_backward(x_2d, weight)
            return (out_2d.view(orig_shape), *pair) if pair else out_2d.view(orig_shape)

        rstd = torch.empty(n_rows, device=hidden_states.device, dtype=torch.float32)
        block, sp_chunks = _norm_launch_params(width)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x_2d,
            weight,
            out_2d,
            rstd,
            *(pair or (None, None)),
            n_rows,
            width,
            eps,
            BLOCK=block,
            SINGLE_PASS_CHUNKS=sp_chunks,
            LIMIT=E4M3_MAX,
            FLOOR=SCALE_FLOOR,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        return (out_2d.view(orig_shape), *pair) if pair else out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, *_):
        saved = ctx.saved_tensors
        if len(saved) == 2:
            x_2d, weight = saved
            grad_x = (
                torch.empty(ctx.orig_shape, device=grad_out.device, dtype=x_2d.dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return grad_x, grad_w, None, None

        x_2d, weight, rstd = saved
        n_rows, width = x_2d.shape
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        grad_out_2d = grad_out.view(n_rows, width)

        grad_x = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            block, sp_chunks = _norm_launch_params(width)
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                grad_out_2d,
                x_2d,
                weight,
                rstd,
                dx_2d,
                grad_out_2d,
                n_rows,
                width,
                BLOCK=block,
                SINGLE_PASS_CHUNKS=sp_chunks,
                HAS_ADD_GRAD=False,
            )
            grad_x = dx_2d.view(ctx.orig_shape)

        grad_w = _compute_dw(grad_out_2d, x_2d, rstd, weight) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, None, None


def centered_rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float, *, return_fp8: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the centered norm and optionally its detached FP8 rows and per-token scales."""
    if not hidden_states.is_cuda:
        norm = F.rms_norm(
            hidden_states.float(), (hidden_states.shape[-1],), weight=1.0 + weight.float(), eps=eps
        ).type_as(hidden_states)
        if return_fp8:
            return norm, *_norm_fp8_rows(norm.reshape(-1, norm.shape[-1]))
        return norm
    if return_fp8:
        return CenteredRMSNormFunction.apply(hidden_states, weight, eps, True)
    return CenteredRMSNormFunction.apply(hidden_states, weight, eps)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_residual_fwd_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    width,
    eps,
    BLOCK: tl.constexpr,
    SINGLE_PASS_CHUNKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * width
    out_dtype = out_ptr.dtype.element_ty
    if SINGLE_PASS_CHUNKS > 0:
        c0 = tl.arange(0, BLOCK)
        x0 = tl.load(x_ptr + base + c0, mask=c0 < width, other=0.0).to(tl.float32)
        squares = x0 * x0
        if SINGLE_PASS_CHUNKS >= 2:
            c1 = BLOCK + c0
            x1 = tl.load(x_ptr + base + c1, mask=c1 < width, other=0.0).to(tl.float32)
            squares = squares + x1 * x1
        if SINGLE_PASS_CHUNKS >= 3:
            c2 = 2 * BLOCK + c0
            x2 = tl.load(x_ptr + base + c2, mask=c2 < width, other=0.0).to(tl.float32)
            squares = squares + x2 * x2
        if SINGLE_PASS_CHUNKS >= 4:
            c3 = 3 * BLOCK + c0
            x3 = tl.load(x_ptr + base + c3, mask=c3 < width, other=0.0).to(tl.float32)
            squares = squares + x3 * x3
        if SINGLE_PASS_CHUNKS >= 5:
            c4 = 4 * BLOCK + c0
            x4 = tl.load(x_ptr + base + c4, mask=c4 < width, other=0.0).to(tl.float32)
            squares = squares + x4 * x4
        if SINGLE_PASS_CHUNKS >= 6:
            c5 = 5 * BLOCK + c0
            x5 = tl.load(x_ptr + base + c5, mask=c5 < width, other=0.0).to(tl.float32)
            squares = squares + x5 * x5
        if SINGLE_PASS_CHUNKS >= 7:
            c6 = 6 * BLOCK + c0
            x6 = tl.load(x_ptr + base + c6, mask=c6 < width, other=0.0).to(tl.float32)
            squares = squares + x6 * x6
        if SINGLE_PASS_CHUNKS >= 8:
            c7 = 7 * BLOCK + c0
            x7 = tl.load(x_ptr + base + c7, mask=c7 < width, other=0.0).to(tl.float32)
            squares = squares + x7 * x7
        rstd = tl.rsqrt(tl.sum(squares, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)

        w0 = tl.load(weight_ptr + c0, mask=c0 < width, other=0.0).to(tl.float32)
        r0 = tl.load(residual_ptr + base + c0, mask=c0 < width, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + c0, (r0 + (x0 * rstd * (1.0 + w0)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c0 < width)
        if SINGLE_PASS_CHUNKS >= 2:
            w1 = tl.load(weight_ptr + c1, mask=c1 < width, other=0.0).to(tl.float32)
            r1 = tl.load(residual_ptr + base + c1, mask=c1 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c1, (r1 + (x1 * rstd * (1.0 + w1)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c1 < width)
        if SINGLE_PASS_CHUNKS >= 3:
            w2 = tl.load(weight_ptr + c2, mask=c2 < width, other=0.0).to(tl.float32)
            r2 = tl.load(residual_ptr + base + c2, mask=c2 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c2, (r2 + (x2 * rstd * (1.0 + w2)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c2 < width)
        if SINGLE_PASS_CHUNKS >= 4:
            w3 = tl.load(weight_ptr + c3, mask=c3 < width, other=0.0).to(tl.float32)
            r3 = tl.load(residual_ptr + base + c3, mask=c3 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c3, (r3 + (x3 * rstd * (1.0 + w3)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c3 < width)
        if SINGLE_PASS_CHUNKS >= 5:
            w4 = tl.load(weight_ptr + c4, mask=c4 < width, other=0.0).to(tl.float32)
            r4 = tl.load(residual_ptr + base + c4, mask=c4 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c4, (r4 + (x4 * rstd * (1.0 + w4)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c4 < width)
        if SINGLE_PASS_CHUNKS >= 6:
            w5 = tl.load(weight_ptr + c5, mask=c5 < width, other=0.0).to(tl.float32)
            r5 = tl.load(residual_ptr + base + c5, mask=c5 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c5, (r5 + (x5 * rstd * (1.0 + w5)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c5 < width)
        if SINGLE_PASS_CHUNKS >= 7:
            w6 = tl.load(weight_ptr + c6, mask=c6 < width, other=0.0).to(tl.float32)
            r6 = tl.load(residual_ptr + base + c6, mask=c6 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c6, (r6 + (x6 * rstd * (1.0 + w6)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c6 < width)
        if SINGLE_PASS_CHUNKS >= 8:
            w7 = tl.load(weight_ptr + c7, mask=c7 < width, other=0.0).to(tl.float32)
            r7 = tl.load(residual_ptr + base + c7, mask=c7 < width, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + c7, (r7 + (x7 * rstd * (1.0 + w7)).to(out_dtype).to(tl.float32)).to(out_dtype), mask=c7 < width)
    else:
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            squares += x * x
        rstd = tl.rsqrt(tl.sum(squares, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            res = tl.load(residual_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            y = (x * rstd * (1.0 + weight)).to(out_dtype).to(tl.float32)
            tl.store(out_ptr + base + cols, (res + y).to(out_dtype), mask=in_col)


class CenteredRMSNormResidualFunction(torch.autograd.Function):
    """Autograd function for fused centered RMSNorm + residual addition (``residual + norm(x)``)."""

    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, eps: float
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        if residual.shape != orig_shape:
            raise ValueError(
                f"Expected matching hidden_states and residual shapes, got {tuple(orig_shape)} and {tuple(residual.shape)}."
            )
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        width = orig_shape[-1]
        x_2d = hidden_states.view(-1, width)
        res_2d = residual.view(-1, width)
        n_rows = x_2d.shape[0]
        ctx.orig_shape = orig_shape
        ctx.eps = eps
        ctx.res_dtype = residual.dtype
        if n_rows == 0:
            ctx.save_for_backward(x_2d, weight)
            return torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype)

        out_2d = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=hidden_states.device, dtype=torch.float32)
        block, sp_chunks = _norm_launch_params(width)
        _centered_rms_norm_residual_fwd_kernel[(n_rows,)](
            x_2d,
            weight,
            res_2d,
            out_2d,
            rstd,
            n_rows,
            width,
            eps,
            BLOCK=block,
            SINGLE_PASS_CHUNKS=sp_chunks,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        return out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        grad_res = None
        if ctx.needs_input_grad[2]:
            grad_res = grad_out if grad_out.dtype == ctx.res_dtype else grad_out.to(ctx.res_dtype)
        if len(saved) == 2:
            x_2d, weight = saved
            grad_x = (
                torch.empty(ctx.orig_shape, device=grad_out.device, dtype=x_2d.dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return grad_x, grad_w, grad_res, None

        x_2d, weight, rstd = saved
        n_rows, width = x_2d.shape
        grad_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        grad_out_2d = grad_c.view(n_rows, width)

        grad_x = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            block, sp_chunks = _norm_launch_params(width)
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                grad_out_2d,
                x_2d,
                weight,
                rstd,
                dx_2d,
                grad_out_2d,
                n_rows,
                width,
                BLOCK=block,
                SINGLE_PASS_CHUNKS=sp_chunks,
                HAS_ADD_GRAD=False,
            )
            grad_x = dx_2d.view(ctx.orig_shape)

        grad_w = _compute_dw(grad_out_2d, x_2d, rstd, weight) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, grad_res, None


def centered_rms_norm_residual(
    hidden_states: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(hidden_states, weight, eps)`` saving no ``residual`` for backward."""
    if not hidden_states.is_cuda:
        normed = F.rms_norm(
            hidden_states.float(), (hidden_states.shape[-1],), weight=1.0 + weight.float(), eps=eps
        ).type_as(hidden_states)
        return residual + normed
    return CenteredRMSNormResidualFunction.apply(hidden_states, weight, residual, eps)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_residual_and_next_fwd_kernel(
    x_ptr,
    w1_ptr,
    residual_ptr,
    w2_ptr,
    res_next_ptr,
    norm2_ptr,
    rstd1_ptr,
    rstd2_ptr,
    q_ptr,
    scales_ptr,
    n_rows,
    width,
    eps1,
    eps2,
    BLOCK: tl.constexpr,
    SINGLE_PASS_CHUNKS: tl.constexpr,
    LIMIT: tl.constexpr,
    FLOOR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * width
    out_dtype = res_next_ptr.dtype.element_ty
    tiles, rstd1 = _load_norm_row(x_ptr, base, width, eps1, BLOCK, SINGLE_PASS_CHUNKS)
    tl.store(rstd1_ptr + row, rstd1)

    squares2 = tl.zeros((BLOCK,), dtype=tl.float32)
    residual_tiles = ()
    if SINGLE_PASS_CHUNKS:
        for i in tl.static_range(SINGLE_PASS_CHUNKS):
            cols = i * BLOCK + tl.arange(0, BLOCK)
            w1 = tl.load(w1_ptr + cols, mask=cols < width, other=0.0).to(tl.float32)
            res = tl.load(residual_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
            y1 = (tiles[i] * rstd1 * (1.0 + w1)).to(out_dtype).to(tl.float32)
            rn = (res + y1).to(out_dtype)
            tl.store(res_next_ptr + base + cols, rn, mask=cols < width)
            rn_f = rn.to(tl.float32)
            squares2 += rn_f * rn_f
            residual_tiles += (rn_f,)
    else:
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            w1 = tl.load(w1_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            res = tl.load(residual_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            y1 = (x * rstd1 * (1.0 + w1)).to(out_dtype).to(tl.float32)
            rn = (res + y1).to(out_dtype)
            tl.store(res_next_ptr + base + cols, rn, mask=in_col)
            rn_f = rn.to(tl.float32)
            squares2 += tl.where(in_col, rn_f * rn_f, 0.0)
        tl.debug_barrier()
    rstd2 = tl.rsqrt(tl.sum(squares2, axis=0) / width + eps2)
    tl.store(rstd2_ptr + row, rstd2)
    _store_norm_row(
        residual_tiles,
        res_next_ptr,
        w2_ptr,
        norm2_ptr,
        q_ptr,
        scales_ptr,
        row,
        width,
        rstd2,
        BLOCK,
        SINGLE_PASS_CHUNKS,
        LIMIT,
        FLOOR,
    )


class CenteredRMSNormResidualAndNextFunction(torch.autograd.Function):
    """Fused ``res_next = residual + norm1(x, w1, eps1)`` and ``norm2 = norm2(res_next, w2, eps2)``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight1: torch.Tensor,
        residual: torch.Tensor,
        eps1: float,
        weight2: torch.Tensor,
        eps2: float,
        return_fp8: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        orig_shape = hidden_states.shape
        if residual.shape != orig_shape:
            raise ValueError(
                f"Expected matching hidden_states and residual shapes, got {tuple(orig_shape)} and {tuple(residual.shape)}."
            )
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        if not weight1.is_contiguous():
            weight1 = weight1.contiguous()
        if not weight2.is_contiguous():
            weight2 = weight2.contiguous()

        width = orig_shape[-1]
        x_2d = hidden_states.view(-1, width)
        res_2d = residual.view(-1, width)
        n_rows = x_2d.shape[0]
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        pair = _norm_fp8_rows(x_2d, ctx) if return_fp8 else ()
        if n_rows == 0:
            ctx.save_for_backward(x_2d, weight1, weight2)
            return (
                torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype),
                torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype),
                *pair,
            )

        res_next_2d = torch.empty_like(x_2d)
        norm2_2d = torch.empty_like(x_2d)
        rstd1 = torch.empty(n_rows, device=hidden_states.device, dtype=torch.float32)
        rstd2 = torch.empty(n_rows, device=hidden_states.device, dtype=torch.float32)
        block, sp_chunks = _norm_launch_params(width)
        _centered_rms_norm_residual_and_next_fwd_kernel[(n_rows,)](
            x_2d,
            weight1,
            res_2d,
            weight2,
            res_next_2d,
            norm2_2d,
            rstd1,
            rstd2,
            *(pair or (None, None)),
            n_rows,
            width,
            float(eps1),
            float(eps2),
            BLOCK=block,
            SINGLE_PASS_CHUNKS=sp_chunks,
            LIMIT=E4M3_MAX,
            FLOOR=SCALE_FLOOR,
            num_warps=8 if sp_chunks > 0 else 4,
        )
        ctx.save_for_backward(x_2d, weight1, rstd1, res_next_2d, weight2, rstd2)
        return res_next_2d.view(orig_shape), norm2_2d.view(orig_shape), *pair

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_res_next: torch.Tensor | None, grad_norm2: torch.Tensor | None, *_):
        saved = ctx.saved_tensors
        if len(saved) == 3:
            x_2d, w1, w2 = saved
            gx = torch.empty(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if ctx.needs_input_grad[0] else None
            gw1 = torch.zeros_like(w1) if ctx.needs_input_grad[1] else None
            gres = (
                torch.empty(ctx.orig_shape, device=x_2d.device, dtype=ctx.res_dtype)
                if ctx.needs_input_grad[2]
                else None
            )
            gw2 = torch.zeros_like(w2) if ctx.needs_input_grad[4] else None
            return gx, gw1, gres, None, gw2, None, None

        x_2d, w1, rstd1, res_next_2d, w2, rstd2 = saved
        n_rows, width = x_2d.shape
        block, sp_chunks = _norm_launch_params(width)

        grad_res_next_2d = None
        if grad_res_next is not None:
            grn_c = grad_res_next if grad_res_next.is_contiguous() else grad_res_next.contiguous()
            grad_res_next_2d = grn_c.view(n_rows, width)

        grad_w2 = None
        if grad_norm2 is not None:
            gn2_c = grad_norm2 if grad_norm2.is_contiguous() else grad_norm2.contiguous()
            gn2_2d = gn2_c.view(n_rows, width)
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                grad_total_2d = torch.empty_like(res_next_2d)
                _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                    gn2_2d,
                    res_next_2d,
                    w2,
                    rstd2,
                    grad_total_2d,
                    grad_res_next_2d if grad_res_next_2d is not None else gn2_2d,
                    n_rows,
                    width,
                    BLOCK=block,
                    SINGLE_PASS_CHUNKS=sp_chunks,
                    HAS_ADD_GRAD=grad_res_next_2d is not None,
                )
            else:
                grad_total_2d = None
            if ctx.needs_input_grad[4]:
                grad_w2 = _compute_dw(gn2_2d, res_next_2d, rstd2, w2)
        else:
            grad_total_2d = grad_res_next_2d

        if grad_total_2d is None:
            return None, None, None, None, grad_w2, None, None

        grad_x = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty_like(x_2d)
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                grad_total_2d,
                x_2d,
                w1,
                rstd1,
                dx_2d,
                grad_total_2d,
                n_rows,
                width,
                BLOCK=block,
                SINGLE_PASS_CHUNKS=sp_chunks,
                HAS_ADD_GRAD=False,
            )
            grad_x = dx_2d.view(ctx.orig_shape)

        grad_w1 = _compute_dw(grad_total_2d, x_2d, rstd1, w1) if ctx.needs_input_grad[1] else None
        grad_res = None
        if ctx.needs_input_grad[2]:
            grad_res = grad_total_2d.view(ctx.orig_shape)
            if grad_res.dtype != ctx.res_dtype:
                grad_res = grad_res.to(ctx.res_dtype)

        return grad_x, grad_w1, grad_res, None, grad_w2, None, None


def centered_rms_norm_residual_and_next(
    hidden_states: torch.Tensor,
    weight1: torch.Tensor,
    residual: torch.Tensor,
    eps1: float,
    weight2: torch.Tensor,
    eps2: float,
    *,
    return_fp8: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Return the updated residual and its centered norm, optionally followed by detached FP8 rows and scales."""
    if not hidden_states.is_cuda:
        res_next = centered_rms_norm_residual(hidden_states, weight1, residual, eps1)
        if return_fp8:
            return res_next, *centered_rms_norm(res_next, weight2, eps2, return_fp8=True)
        return res_next, centered_rms_norm(res_next, weight2, eps2)
    return CenteredRMSNormResidualAndNextFunction.apply(
        hidden_states, weight1, residual, float(eps1), weight2, float(eps2), return_fp8
    )


def warm_centered_rms_norm_residual_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    width: int,
    eps: float,
) -> None:
    """Precompile forward and backward Triton kernels for fused centered RMSNorm + residual on ``device``."""
    x = torch.zeros((2, width), device=device, dtype=x_dtype, requires_grad=True)
    w = torch.zeros((width,), device=device, dtype=weight_dtype, requires_grad=True)
    r = torch.zeros((2, width), device=device, dtype=x_dtype, requires_grad=True)
    centered_rms_norm_residual(x, w, r, eps).sum().backward()


def warm_centered_rms_norm_residual_and_next_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    width: int,
    eps1: float,
    eps2: float,
    *,
    return_fp8: bool = False,
) -> None:
    """Precompile forward and backward Triton kernels for fused residual+norm+next-norm on ``device``."""
    x = torch.zeros((2, width), device=device, dtype=x_dtype, requires_grad=True)
    w1 = torch.zeros((width,), device=device, dtype=weight_dtype, requires_grad=True)
    r = torch.zeros((2, width), device=device, dtype=x_dtype, requires_grad=True)
    w2 = torch.zeros((width,), device=device, dtype=weight_dtype, requires_grad=True)
    res_next, norm2 = centered_rms_norm_residual_and_next(x, w1, r, eps1, w2, eps2)
    (res_next.sum() + norm2.sum()).backward()
    if return_fp8:
        centered_rms_norm_residual_and_next(x, w1, r, eps1, w2, eps2, return_fp8=True)


def warm_centered_rms_norm_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    width: int,
    eps: float,
    *,
    return_fp8: bool = False,
) -> None:
    """Precompile forward and backward Triton kernels for ``(x_dtype, weight_dtype, width)`` on ``device``."""
    x = torch.zeros((2, width), device=device, dtype=x_dtype, requires_grad=True)
    w = torch.zeros((width,), device=device, dtype=weight_dtype, requires_grad=True)
    centered_rms_norm(x, w, eps).sum().backward()
    if return_fp8:
        centered_rms_norm(x, w, eps, return_fp8=True)


@triton.jit
def _muse_gate_values(g, SILU: tl.constexpr, ROUND_LOWP: tl.constexpr, GATE_DTYPE: tl.constexpr):
    one = tl.full(g.shape, 1.0, dtype=tl.float32)
    s = _div_rn(one, 1.0 + libdevice.exp(-g))
    act = _mul_rn(g, s) if SILU else s
    if ROUND_LOWP:
        act = act.to(GATE_DTYPE).to(tl.float32)
    return s, act


@triton.jit
def muse_gate_product(g, u, SILU: tl.constexpr, ROUND_LOWP: tl.constexpr, GATE_DTYPE: tl.constexpr):
    """Round the nonlinear intermediate before the product, including during FP8 dropout replay."""
    _, act = _muse_gate_values(g, SILU, ROUND_LOWP, GATE_DTYPE)
    return _mul_rn(act, u)


@triton.jit
def muse_gate_grads(g, u, dout, SILU: tl.constexpr, ROUND_LOWP: tl.constexpr, GATE_DTYPE: tl.constexpr):
    """SiLU uses the unrounded sigmoid in backward. Sigmoid uses the saved-precision result."""
    s, act = _muse_gate_values(g, SILU, ROUND_LOWP, GATE_DTYPE)
    dact = _mul_rn(dout, u)
    if ROUND_LOWP:
        dact = dact.to(GATE_DTYPE).to(tl.float32)
    if SILU:
        derivative = _mul_rn(s, 1.0 + g * (1.0 - s))
    else:
        complement = 1.0 - act
        if ROUND_LOWP:
            complement = complement.to(GATE_DTYPE).to(tl.float32)
        derivative = _mul_rn(act, complement)
    return _mul_rn(dact, derivative).to(GATE_DTYPE), _mul_rn(dout, act)


@triton.jit(do_not_specialize=["n_elements"])
def _muse_silu_mul_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g_dtype = gate_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = muse_gate_product(g, u, True, ROUND_LOWP, g_dtype).to(out_dtype)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _muse_silu_mul_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_elements,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g_dtype = gate_ptr.dtype.element_ty
    u_dtype = up_ptr.dtype.element_ty
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dgate, dup = muse_gate_grads(g, u, dout, True, ROUND_LOWP, g_dtype)
    dup = dup.to(u_dtype)
    tl.store(dgate_ptr + offs, dgate, mask=mask)
    tl.store(dup_ptr + offs, dup, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "out_stride"])
def _muse_silu_mul_fwd_strided_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    gate_stride,
    up_stride,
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
    g_dtype = gate_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    g = tl.load(gate_ptr + row * gate_stride + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * up_stride + cols, mask=mask, other=0.0).to(tl.float32)
    out = muse_gate_product(g, u, True, ROUND_LOWP, g_dtype).to(out_dtype)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "dout_stride", "dgate_stride", "dup_stride"])
def _muse_silu_mul_bwd_strided_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    gate_stride,
    up_stride,
    dout_stride,
    dgate_stride,
    dup_stride,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1).to(tl.int64) * BLOCK_SIZE
    if row >= n_rows:
        return
    cols = col_start + tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    g_dtype = gate_ptr.dtype.element_ty
    u_dtype = up_ptr.dtype.element_ty
    g = tl.load(gate_ptr + row * gate_stride + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * up_stride + cols, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * dout_stride + cols, mask=mask, other=0.0).to(tl.float32)
    dgate, dup = muse_gate_grads(g, u, dout, True, ROUND_LOWP, g_dtype)
    dup = dup.to(u_dtype)
    tl.store(dgate_ptr + row * dgate_stride + cols, dgate, mask=mask)
    tl.store(dup_ptr + row * dup_stride + cols, dup, mask=mask)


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


class MuseSiLUMulFunction(torch.autograd.Function):
    """Bit-exact fused ``F.silu(gate) * up`` preserving low-precision intermediate rounding and strided row views."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.shape != up.shape:
            raise ValueError(f"Expected matching gate and up shapes, got {tuple(gate.shape)} and {tuple(up.shape)}.")
        gate_2d = _view_row_strided_2d(gate)
        up_2d = _view_row_strided_2d(up)
        ctx.save_for_backward(gate_2d, up_2d)
        ctx.orig_shape = gate.shape
        round_lowp = gate_2d.dtype in (torch.bfloat16, torch.float16)
        ctx.round_lowp = round_lowp
        n_elements = gate_2d.numel()
        if not gate_2d.is_cuda or n_elements == 0:
            return (F.silu(gate_2d) * up_2d).view(gate.shape)
        out_dtype = torch.promote_types(gate_2d.dtype, up_2d.dtype)
        out = torch.empty(gate.shape, device=gate_2d.device, dtype=out_dtype)
        n_rows, width = gate_2d.shape
        if gate_2d.stride(0) == width and up_2d.stride(0) == width:
            grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
            _muse_silu_mul_fwd_kernel[grid](
                gate_2d,
                up_2d,
                out,
                n_elements,
                ROUND_LOWP=round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        else:
            grid = (n_rows, triton.cdiv(width, _ELEMENTWISE_BLOCK))
            _muse_silu_mul_fwd_strided_kernel[grid](
                gate_2d,
                up_2d,
                out,
                n_rows,
                width,
                gate_2d.stride(0),
                up_2d.stride(0),
                width,
                ROUND_LOWP=round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate_2d, up_2d = ctx.saved_tensors
        needs_g, needs_u = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_g or needs_u):
            return None, None
        n_elements = gate_2d.numel()
        if n_elements == 0:
            return (
                (torch.empty(ctx.orig_shape, device=gate_2d.device, dtype=gate_2d.dtype) if needs_g else None),
                (torch.empty(ctx.orig_shape, device=up_2d.device, dtype=up_2d.dtype) if needs_u else None),
            )
        if not gate_2d.is_cuda:
            grad_2d = grad_out.reshape_as(gate_2d)
            with torch.enable_grad():
                g = gate_2d.detach().requires_grad_(needs_g)
                u = up_2d.detach().requires_grad_(needs_u)
                out = F.silu(g) * u
            grads = torch.autograd.grad(out, [t for t, need in ((g, needs_g), (u, needs_u)) if need], grad_2d)
            it = iter(grads)
            return (
                (next(it).view(ctx.orig_shape) if needs_g else None),
                (next(it).view(ctx.orig_shape) if needs_u else None),
            )
        grad_2d = _view_row_strided_2d(grad_out)
        n_rows, width = gate_2d.shape
        dgate = torch.empty(ctx.orig_shape, device=gate_2d.device, dtype=gate_2d.dtype)
        dup = torch.empty(ctx.orig_shape, device=up_2d.device, dtype=up_2d.dtype)
        if gate_2d.stride(0) == width and up_2d.stride(0) == width and grad_2d.stride(0) == width:
            grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
            _muse_silu_mul_bwd_kernel[grid](
                gate_2d,
                up_2d,
                grad_2d,
                dgate,
                dup,
                n_elements,
                ROUND_LOWP=ctx.round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        else:
            grid = (n_rows, triton.cdiv(width, _ELEMENTWISE_BLOCK))
            _muse_silu_mul_bwd_strided_kernel[grid](
                gate_2d,
                up_2d,
                grad_2d,
                dgate,
                dup,
                n_rows,
                width,
                gate_2d.stride(0),
                up_2d.stride(0),
                grad_2d.stride(0),
                width,
                width,
                ROUND_LOWP=ctx.round_lowp,
                BLOCK_SIZE=_ELEMENTWISE_BLOCK,
            )
        return (dgate if needs_g else None), (dup if needs_u else None)


def muse_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``F.silu(gate) * up`` using a single fused kernel on CUDA."""
    return MuseSiLUMulFunction.apply(gate, up)


@triton.jit(do_not_specialize=["n_elements"])
def _muse_scale_softcap_to_fp32_fwd_kernel(
    raw_ptr,
    out_ptr,
    n_elements,
    mult,
    softcap,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    raw_dtype = raw_ptr.dtype.element_ty
    x = tl.load(raw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mult_v = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + mult).to(tl.float32)
    cap_v = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + softcap).to(tl.float32)
    if ROUND_LOWP:
        s = _mul_rn(x, mult_v).to(raw_dtype).to(tl.float32)
        z = _div_rn(s, cap_v).to(raw_dtype).to(tl.float32)
        t_raw = tl.where(tl.abs(z) < _TANH_SMALL_Z, z, libdevice.tanh(z))
        t = t_raw.to(raw_dtype).to(tl.float32)
        y = _mul_rn(t, cap_v).to(raw_dtype).to(tl.float32)
    else:
        y = libdevice.tanh((x * mult) / softcap) * softcap
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _muse_scale_softcap_to_fp32_bwd_kernel(
    raw_ptr,
    grad_out_ptr,
    grad_in_ptr,
    n_elements,
    mult,
    softcap,
    ROUND_LOWP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    raw_dtype = raw_ptr.dtype.element_ty
    x = tl.load(raw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mult_v = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + mult).to(tl.float32)
    cap_v = (tl.zeros((BLOCK_SIZE,), dtype=tl.float32) + softcap).to(tl.float32)
    if ROUND_LOWP:
        s = _mul_rn(x, mult_v).to(raw_dtype).to(tl.float32)
        z = _div_rn(s, cap_v).to(raw_dtype).to(tl.float32)
        t_raw = tl.where(tl.abs(z) < _TANH_SMALL_Z, z, libdevice.tanh(z))
        t = t_raw.to(raw_dtype).to(tl.float32)
        dy_lowp = dy.to(raw_dtype).to(tl.float32)
        dt = _mul_rn(dy_lowp, cap_v).to(raw_dtype).to(tl.float32)
        # Match PyTorch CUDA tanh_backward_kernel: `dt * (scalar_t(1) - t * t)` in scalar_t (bf16/fp16).
        t_sq = _mul_rn(t, t).to(raw_dtype).to(tl.float32)
        one_minus_t2 = (1.0 - t_sq).to(raw_dtype).to(tl.float32)
        dz = _mul_rn(dt, one_minus_t2).to(raw_dtype).to(tl.float32)
        ds = _div_rn(dz, cap_v).to(raw_dtype).to(tl.float32)
        dx = _mul_rn(ds, mult_v).to(raw_dtype)
    else:
        t = libdevice.tanh((x * mult) / softcap)
        dx = (dy * (1.0 - t * t) * mult).to(grad_in_ptr.dtype.element_ty)
    tl.store(grad_in_ptr + offs, dx, mask=mask)


class MuseScaleSoftcapToFp32Function(torch.autograd.Function):
    """Bit-exact ``(tanh((raw_logits * output_multiplier) / softcap) * softcap).float()`` saving only ``raw_logits``."""

    @staticmethod
    def forward(ctx, raw_logits: torch.Tensor, output_multiplier: float, softcap: float) -> torch.Tensor:
        mult = float(output_multiplier)
        cap = float(softcap)
        if cap <= 0.0:
            raise ValueError(f"Expected positive softcap, got {softcap}.")
        round_lowp = raw_logits.dtype in (torch.bfloat16, torch.float16)
        ctx.output_multiplier = mult
        ctx.softcap = cap
        ctx.round_lowp = round_lowp
        if not raw_logits.is_cuda or raw_logits.numel() == 0:
            ctx.save_for_backward(raw_logits)
            base = raw_logits if round_lowp else raw_logits.float()
            return (torch.tanh((base * mult) / cap) * cap).float()

        raw_c = raw_logits.contiguous()
        ctx.save_for_backward(raw_c)
        out = torch.empty(raw_c.shape, device=raw_c.device, dtype=torch.float32)
        n_elements = raw_c.numel()
        grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
        _muse_scale_softcap_to_fp32_fwd_kernel[grid](
            raw_c,
            out,
            n_elements,
            mult,
            cap,
            ROUND_LOWP=round_lowp,
            BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (raw_c,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        mult = ctx.output_multiplier
        cap = ctx.softcap
        round_lowp = ctx.round_lowp
        if raw_c.numel() == 0:
            return torch.empty_like(raw_c), None, None
        if not raw_c.is_cuda:
            if round_lowp:
                s = (raw_c.float() * mult).to(raw_c.dtype)
                z = (s.float() / cap).to(raw_c.dtype)
                t = torch.tanh(z.float()).to(raw_c.dtype)
                dy_lowp = grad_out.to(raw_c.dtype)
                dt = (dy_lowp.float() * cap).to(raw_c.dtype)
                dz = (dt.float() * (1.0 - t.float() * t.float())).to(raw_c.dtype)
                ds = (dz.float() / cap).to(raw_c.dtype)
                dx = (ds.float() * mult).to(raw_c.dtype)
                return dx, None, None
            t = torch.tanh((raw_c.float() * mult) / cap)
            dx = (grad_out.float() * (1.0 - t * t) * mult).to(raw_c.dtype)
            return dx, None, None

        grad_c = grad_out.contiguous()
        grad_in = torch.empty_like(raw_c)
        n_elements = raw_c.numel()
        grid = (triton.cdiv(n_elements, _ELEMENTWISE_BLOCK),)
        _muse_scale_softcap_to_fp32_bwd_kernel[grid](
            raw_c,
            grad_c,
            grad_in,
            n_elements,
            mult,
            cap,
            ROUND_LOWP=round_lowp,
            BLOCK_SIZE=_ELEMENTWISE_BLOCK,
        )
        return grad_in, None, None


def muse_scale_softcap_to_fp32(raw_logits: torch.Tensor, output_multiplier: float, softcap: float) -> torch.Tensor:
    """Apply Muse Glimmer ``output_multiplier`` and logit softcap and cast to fp32 in one pass."""
    return MuseScaleSoftcapToFp32Function.apply(raw_logits, float(output_multiplier), float(softcap))
