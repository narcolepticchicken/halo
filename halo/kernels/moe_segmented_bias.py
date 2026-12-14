"""Segmented expert biases and clamped SwiGLU over GPT-OSS grouped GEMM outputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.grouped_mm import grouped_mm_grads

_BLOCK_M = 64
_BLOCK_D = 32


def _expert_grid(n_rows: int, width: int, n_experts: int) -> tuple[tuple[int, int], dict]:
    """Each expert has room for its full tiles and one partial tile, without reading offsets on the host."""
    return (n_rows // _BLOCK_M + n_experts, triton.cdiv(width, _BLOCK_D)), {
        "BLOCK_M": _BLOCK_M,
        "BLOCK_D": _BLOCK_D,
        "E_PAD": triton.next_power_of_2(n_experts),
    }


def _offs_to_eids(offs: torch.Tensor) -> torch.Tensor:
    """Convert cumulative expert end offsets ``int32 [E_local]`` into per-row expert ids ``[N_sorted]``."""
    if offs.numel() == 0:
        return offs.new_empty((0,), dtype=torch.long)
    offs_long = offs.long()
    starts = torch.cat([offs_long.new_zeros(1), offs_long[:-1]])
    counts = offs_long - starts
    return torch.repeat_interleave(torch.arange(offs.shape[0], device=offs.device, dtype=torch.long), counts)


@triton.jit
def _expert_tile(offs_ptr, n_experts, n_rows, E_PAD: tl.constexpr, BLOCK_M: tl.constexpr):
    # Expert e owns programs [start // BLOCK_M + e, end // BLOCK_M + e], including any empty tail.
    # Counting earlier ends gives one bias row for the whole tile, even across consecutive empty experts.
    pid = tl.program_id(0)
    ids = tl.arange(0, E_PAD)
    ends = tl.load(offs_ptr + ids, mask=ids < n_experts, other=n_rows)
    expert = tl.sum((ends // BLOCK_M + ids < pid).to(tl.int32), axis=0)
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.minimum(tl.load(offs_ptr + expert), n_rows)
    first = start + (pid - start // BLOCK_M - expert) * BLOCK_M
    return expert, first, end


@triton.jit
def _biased_tile(
    x_ptr,
    bias_ptr,
    rows,
    cols,
    mask,
    expert,
    width,
    stride_x,
    stride_bias,
    HAS_BIAS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    x = tl.load(x_ptr + rows[:, None].to(tl.int64) * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + expert.to(tl.int64) * stride_bias + cols, mask=cols < width, other=0.0)
        x = x + bias[None, :].to(tl.float32)
        if ROUND_BF16:
            x = x.to(tl.bfloat16).to(tl.float32)
    return x


# ``n_rows`` and row strides change across receives; keep one compiled binary per layer width.
@triton.jit(do_not_specialize=["n_rows", "stride_row"])
def _segmented_row_sum_kernel(
    grad_ptr,
    offs_ptr,
    grad_bias_ptr,
    n_rows,
    width,
    stride_row,
    stride_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    expert = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < width

    start_e = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end_e = tl.load(offs_ptr + expert)
    start_e = tl.maximum(start_e, 0)
    end_e = tl.minimum(end_e, n_rows)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row_offsets = tl.arange(0, BLOCK_M)
    for r0 in range(start_e, end_e, BLOCK_M):
        rows = r0 + row_offsets
        mask = (rows < end_e)[:, None] & col_mask[None, :]
        vals = tl.load(
            grad_ptr + rows[:, None].to(tl.int64) * stride_row + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(vals, axis=0)

    tl.store(
        grad_bias_ptr + expert.to(tl.int64) * stride_bias + cols,
        acc,
        mask=col_mask,
    )


@triton.jit(do_not_specialize=["n_rows", "stride_x", "stride_out"])
def _moe_segmented_bias_add_fwd_kernel(
    x_ptr,
    bias_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    n_experts,
    stride_x,
    stride_bias,
    stride_out,
    E_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    expert, first, end = _expert_tile(offs_ptr, n_experts, n_rows, E_PAD, BLOCK_M)
    if first >= end:
        return
    rows = first + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (rows < end)[:, None] & (cols < width)[None, :]
    out = _biased_tile(x_ptr, bias_ptr, rows, cols, mask, expert, width, stride_x, stride_bias, True, False)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * stride_out + cols[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_gate", "stride_up", "stride_out"])
def _fused_gptoss_biased_glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    n_experts,
    stride_gate,
    stride_up,
    stride_gb,
    stride_ub,
    stride_out,
    alpha,
    limit,
    HAS_GATE_BIAS: tl.constexpr,
    HAS_UP_BIAS: tl.constexpr,
    ROUND_GATE_BF16: tl.constexpr,
    ROUND_UP_BF16: tl.constexpr,
    E_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    expert, first, end = _expert_tile(offs_ptr, n_experts, n_rows, E_PAD, BLOCK_M)
    if first >= end:
        return
    rows = first + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (rows < end)[:, None] & (cols < width)[None, :]
    g = _biased_tile(
        gate_ptr,
        gate_bias_ptr,
        rows,
        cols,
        mask,
        expert,
        width,
        stride_gate,
        stride_gb,
        HAS_GATE_BIAS,
        ROUND_GATE_BF16,
    )
    u = _biased_tile(
        up_ptr, up_bias_ptr, rows, cols, mask, expert, width, stride_up, stride_ub, HAS_UP_BIAS, ROUND_UP_BF16
    )
    gate_a = tl.minimum(g, limit)
    up_g = tl.minimum(tl.maximum(u, -limit), limit) + 1.0
    out = gate_a * tl.sigmoid(gate_a * alpha) * up_g
    tl.store(out_ptr + rows[:, None].to(tl.int64) * stride_out + cols[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_gate", "stride_up", "stride_dout", "stride_dgate", "stride_dup"])
def _fused_gptoss_biased_glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    offs_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    gate_sums_ptr,
    up_sums_ptr,
    n_rows,
    width,
    n_experts,
    stride_gate,
    stride_up,
    stride_gb,
    stride_ub,
    stride_dout,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    HAS_GATE_BIAS: tl.constexpr,
    HAS_UP_BIAS: tl.constexpr,
    ROUND_GATE_BF16: tl.constexpr,
    ROUND_UP_BF16: tl.constexpr,
    REPLAY: tl.constexpr,
    E_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    expert, first, end = _expert_tile(offs_ptr, n_experts, n_rows, E_PAD, BLOCK_M)
    if first >= end:
        return
    rows = first + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (rows < end)[:, None] & (cols < width)[None, :]
    g = _biased_tile(
        gate_ptr,
        gate_bias_ptr,
        rows,
        cols,
        mask,
        expert,
        width,
        stride_gate,
        stride_gb,
        HAS_GATE_BIAS,
        ROUND_GATE_BF16,
    )
    u = _biased_tile(
        up_ptr, up_bias_ptr, rows, cols, mask, expert, width, stride_up, stride_ub, HAS_UP_BIAS, ROUND_UP_BF16
    )
    dout = tl.load(dout_ptr + rows[:, None].to(tl.int64) * stride_dout + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    gate_a = tl.minimum(g, limit)
    up_g = tl.minimum(tl.maximum(u, -limit), limit) + 1.0
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    dglu = s + gate_a * alpha * s * (1.0 - s)
    # Match GluCombine.gptoss / torch.clamp exact boundary inequalities.
    gate_in = tl.where(g <= limit, 1.0, 0.0)
    up_in = tl.where((u >= -limit) & (u <= limit), 1.0, 0.0)
    dgate = dout * up_g * dglu * gate_in
    dup = dout * glu * up_in

    if REPLAY:
        # Each tile has consumed its part of the down GEMM's private input gradient.
        tl.store(dout_ptr + rows[:, None].to(tl.int64) * stride_dout + cols[None, :], glu * up_g, mask=mask)

    # Sum the rounded GEMM gradients, exactly the values the separate bias reduction would read.
    dgate = dgate.to(dgate_ptr.dtype.element_ty)
    dup = dup.to(dup_ptr.dtype.element_ty)
    tl.store(dgate_ptr + rows[:, None].to(tl.int64) * stride_dgate + cols[None, :], dgate, mask=mask)
    tl.store(dup_ptr + rows[:, None].to(tl.int64) * stride_dup + cols[None, :], dup, mask=mask)
    offset = tl.program_id(0).to(tl.int64) * width + cols
    if gate_sums_ptr is not None:
        tile_gate = tl.sum(tl.where(mask, dgate.to(tl.float32), 0.0), axis=0)
        tl.store(gate_sums_ptr + offset, tile_gate, mask=cols < width)
    if up_sums_ptr is not None:
        tile_up = tl.sum(tl.where(mask, dup.to(tl.float32), 0.0), axis=0)
        tl.store(up_sums_ptr + offset, tile_up, mask=cols < width)


@triton.jit
def _bias_grad_kernel(
    offs_ptr, gate_sums_ptr, up_sums_ptr, dgb_ptr, dub_ptr, width, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr
):
    expert = tl.program_id(0)
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    first = start // BLOCK_M + expert
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < width
    gate = tl.zeros((BLOCK_D,), dtype=tl.float32)
    up = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for tile in range(first, first + tl.cdiv(end - start, BLOCK_M)):
        pos = tile * tl.cast(width, tl.int64) + cols
        if gate_sums_ptr is not None:
            gate += tl.load(gate_sums_ptr + pos, mask=mask, other=0.0)
        if up_sums_ptr is not None:
            up += tl.load(up_sums_ptr + pos, mask=mask, other=0.0)
    if dgb_ptr is not None:
        tl.store(dgb_ptr + expert * width + cols, gate, mask=mask)
    if dub_ptr is not None:
        tl.store(dub_ptr + expert * width + cols, up, mask=mask)


def _segmented_row_sum(grad: torch.Tensor, offs: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Segmented fp32 sum of ``grad[start_e:end_e]`` per expert ``e`` into ``[E_local, D]`` of ``out_dtype``."""
    n_experts = offs.shape[0]
    n_rows, width = grad.shape
    if n_rows == 0 or n_experts == 0 or width == 0:
        return grad.new_zeros((n_experts, width), dtype=out_dtype)
    grad_bias = grad.new_empty((n_experts, width), dtype=out_dtype)
    grad_contig = grad.contiguous()
    offs_contig = offs.contiguous().to(torch.int32)
    grid = (n_experts, triton.cdiv(width, 128))
    _segmented_row_sum_kernel[grid](
        grad_contig,
        offs_contig,
        grad_bias,
        n_rows,
        width,
        grad_contig.stride(0),
        grad_bias.stride(0),
        BLOCK_M=_BLOCK_M,
        BLOCK_D=128,
    )
    return grad_bias


def _as_unit_inner(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


class MoESegmentedBiasAdd(torch.autograd.Function):
    """Segmented ``out[start_e:end_e] = x[start_e:end_e] + bias[e]`` without onehot materialization."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, offs: torch.Tensor, inplace: bool) -> torch.Tensor:
        offs_i32 = offs.contiguous().to(torch.int32)
        ctx.x_dtype = x.dtype
        ctx.bias_dtype = bias.dtype
        ctx.num_experts = bias.shape[0]
        ctx.save_for_backward(offs_i32)

        n_rows, width = x.shape
        out_dtype = torch.promote_types(x.dtype, bias.dtype)
        if inplace:
            if not x.is_contiguous() or out_dtype != x.dtype:
                raise ValueError("In-place expert bias requires contiguous input and no dtype promotion.")
            ctx.mark_dirty(x)
        if n_rows == 0 or width == 0:
            return x if inplace else torch.empty((n_rows, width), device=x.device, dtype=out_dtype)
        if not x.is_cuda:
            rows = bias.index_select(0, _offs_to_eids(offs_i32))
            return x.add_(rows) if inplace else x + rows

        x_in = _as_unit_inner(x)
        bias_in = bias.contiguous()
        out = x if inplace else torch.empty((n_rows, width), device=x.device, dtype=out_dtype)
        n_experts = bias_in.shape[0]
        grid, tile = _expert_grid(n_rows, width, n_experts)
        _moe_segmented_bias_add_fwd_kernel[grid](
            x_in,
            bias_in,
            offs_i32,
            out,
            n_rows,
            width,
            n_experts,
            x_in.stride(0),
            bias_in.stride(0),
            out.stride(0),
            **tile,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs,) = ctx.saved_tensors
        grad_x = (
            (grad_out if grad_out.dtype == ctx.x_dtype else grad_out.to(ctx.x_dtype))
            if ctx.needs_input_grad[0]
            else None
        )
        if not ctx.needs_input_grad[1]:
            return grad_x, None, None, None
        n_rows, width = grad_out.shape
        if n_rows == 0 or ctx.num_experts == 0 or width == 0:
            return grad_x, grad_out.new_zeros((ctx.num_experts, width), dtype=ctx.bias_dtype), None, None
        if not grad_out.is_cuda:
            eids = _offs_to_eids(offs)
            grad_bias = (
                torch.zeros((ctx.num_experts, width), device=grad_out.device, dtype=torch.float32)
                .index_add_(0, eids, grad_out.float())
                .to(ctx.bias_dtype)
            )
        else:
            grad_bias = _segmented_row_sum(grad_out, offs, out_dtype=ctx.bias_dtype)
        return grad_x, grad_bias, None, None


class FusedGptOssBiasedGlu(torch.autograd.Function):
    """Clamped SwiGLU, optionally replaying its output for the grouped down projection's weight gradient."""

    @staticmethod
    def forward(
        ctx,
        gate_mm: torch.Tensor,
        up_mm: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
        down_proj: torch.Tensor | None,
    ) -> torch.Tensor:
        gate_in = _as_unit_inner(gate_mm)
        up_in = _as_unit_inner(up_mm)
        gb_in = None if gate_bias is None else gate_bias.contiguous()
        ub_in = None if up_bias is None else up_bias.contiguous()
        offs_i32 = offs.contiguous().to(torch.int32)
        alpha_f = float(alpha)
        limit_f = float(limit)

        g_work_dtype = torch.promote_types(gate_in.dtype, gb_in.dtype) if gb_in is not None else gate_in.dtype
        u_work_dtype = torch.promote_types(up_in.dtype, ub_in.dtype) if ub_in is not None else up_in.dtype
        round_g_bf16 = gb_in is not None and g_work_dtype == torch.bfloat16
        round_u_bf16 = ub_in is not None and u_work_dtype == torch.bfloat16

        out_dtype = torch.promote_types(g_work_dtype, u_work_dtype)

        ctx.save_for_backward(gate_in, up_in, gb_in, ub_in, offs_i32, down_proj)
        ctx.alpha = alpha_f
        ctx.limit = limit_f
        ctx.g_work_dtype = g_work_dtype
        ctx.u_work_dtype = u_work_dtype
        ctx.round_g_bf16 = round_g_bf16
        ctx.round_u_bf16 = round_u_bf16

        n_rows, width = gate_in.shape
        if n_rows == 0 or width == 0:
            out = torch.empty((n_rows, width), device=gate_in.device, dtype=out_dtype)
        elif not gate_in.is_cuda:
            eids = _offs_to_eids(offs_i32)
            g = gate_in.float()
            u = up_in.float()
            if gb_in is not None:
                g = g + gb_in.index_select(0, eids).float()
                if round_g_bf16:
                    g = g.to(torch.bfloat16).float()
            if ub_in is not None:
                u = u + ub_in.index_select(0, eids).float()
                if round_u_bf16:
                    u = u.to(torch.bfloat16).float()
            gate_a = g.clamp(max=limit_f)
            up_g = u.clamp(min=-limit_f, max=limit_f) + 1.0
            out = (gate_a * torch.sigmoid(gate_a * alpha_f) * up_g).to(out_dtype)
        else:
            out = torch.empty((n_rows, width), device=gate_in.device, dtype=out_dtype)
            n_experts = offs_i32.shape[0]
            grid, tile = _expert_grid(n_rows, width, n_experts)
            _fused_gptoss_biased_glu_fwd_kernel[grid](
                gate_in,
                up_in,
                gb_in if gb_in is not None else gate_in,
                ub_in if ub_in is not None else up_in,
                offs_i32,
                out,
                n_rows,
                width,
                n_experts,
                gate_in.stride(0),
                up_in.stride(0),
                gb_in.stride(0) if gb_in is not None else 0,
                ub_in.stride(0) if ub_in is not None else 0,
                out.stride(0),
                alpha_f,
                limit_f,
                HAS_GATE_BIAS=gb_in is not None,
                HAS_UP_BIAS=ub_in is not None,
                ROUND_GATE_BF16=round_g_bf16,
                ROUND_UP_BF16=round_u_bf16,
                num_warps=8,
                **tile,
            )
        return out if down_proj is None else F.grouped_mm(out, down_proj, offs=offs_i32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, gb, ub, offs, down = ctx.saved_tensors
        if down is None:
            grad_glu = grad_out
        else:
            grad_glu, _ = grouped_mm_grads(None, down, grad_out, offs, True, False)
        dg, du, dgb, dub, replay = FusedGptOssBiasedGlu._backward_glu(
            ctx, grad_glu, gate, up, gb, ub, offs, down is not None
        )
        ddown = None
        if down is not None and ctx.needs_input_grad[7]:
            _, ddown = grouped_mm_grads(replay, None, grad_out, offs, False, True)
        return dg, du, dgb, dub, None, None, None, ddown

    @staticmethod
    def _backward_glu(ctx, grad_out, gate_in, up_in, gb_in, ub_in, offs_i32, replay):
        alpha_f = ctx.alpha
        limit_f = ctx.limit
        g_work_dtype = ctx.g_work_dtype
        u_work_dtype = ctx.u_work_dtype
        round_g_bf16 = ctx.round_g_bf16
        round_u_bf16 = ctx.round_u_bf16
        n_rows, width = gate_in.shape
        needs_g, needs_u, needs_gb, needs_ub = ctx.needs_input_grad[:4]

        if n_rows == 0 or width == 0:
            dg = torch.empty_like(gate_in) if needs_g else None
            du = torch.empty_like(up_in) if needs_u else None
            dgb = torch.zeros_like(gb_in) if (gb_in is not None and needs_gb) else None
            dub = torch.zeros_like(ub_in) if (ub_in is not None and needs_ub) else None
            return dg, du, dgb, dub, gate_in if replay else None

        if not grad_out.is_cuda:
            eids = _offs_to_eids(offs_i32)
            g = gate_in.float()
            u = up_in.float()
            if gb_in is not None:
                g = g + gb_in.index_select(0, eids).float()
                if round_g_bf16:
                    g = g.to(torch.bfloat16).float()
            if ub_in is not None:
                u = u + ub_in.index_select(0, eids).float()
                if round_u_bf16:
                    u = u.to(torch.bfloat16).float()
            dout = grad_out.float()
            gate_a = g.clamp(max=limit_f)
            up_g = u.clamp(min=-limit_f, max=limit_f) + 1.0
            s = torch.sigmoid(gate_a * alpha_f)
            glu = gate_a * s
            dglu = s + gate_a * alpha_f * s * (1.0 - s)
            dgate_f = dout * up_g * dglu * (g <= limit_f).to(torch.float32)
            dup_f = dout * glu * ((u >= -limit_f) & (u <= limit_f)).to(torch.float32)
            dgate = dgate_f.to(g_work_dtype)
            dup = dup_f.to(u_work_dtype)
            dgb = None
            if gb_in is not None and needs_gb:
                dgb = torch.zeros_like(gb_in, dtype=torch.float32).index_add_(0, eids, dgate.float()).to(gb_in.dtype)
            dub = None
            if ub_in is not None and needs_ub:
                dub = torch.zeros_like(ub_in, dtype=torch.float32).index_add_(0, eids, dup.float()).to(ub_in.dtype)
            return (
                (dgate.to(gate_in.dtype) if needs_g else None),
                (dup.to(up_in.dtype) if needs_u else None),
                dgb,
                dub,
                (glu * up_g).to(gate_in.dtype) if replay else None,
            )

        grad_out_contig = grad_out.contiguous()
        dgate = torch.empty((n_rows, width), device=grad_out.device, dtype=g_work_dtype)
        dup = torch.empty((n_rows, width), device=grad_out.device, dtype=u_work_dtype)
        n_experts = offs_i32.shape[0]
        grid, tile = _expert_grid(n_rows, width, n_experts)
        partial_shape = (grid[0], width)
        gate_sums = dgate.new_empty(partial_shape, dtype=torch.float32) if needs_gb else None
        up_sums = dup.new_empty(partial_shape, dtype=torch.float32) if needs_ub else None
        _fused_gptoss_biased_glu_bwd_kernel[grid](
            gate_in,
            up_in,
            gb_in if gb_in is not None else gate_in,
            ub_in if ub_in is not None else up_in,
            offs_i32,
            grad_out_contig,
            dgate,
            dup,
            gate_sums,
            up_sums,
            n_rows,
            width,
            n_experts,
            gate_in.stride(0),
            up_in.stride(0),
            gb_in.stride(0) if gb_in is not None else 0,
            ub_in.stride(0) if ub_in is not None else 0,
            grad_out_contig.stride(0),
            dgate.stride(0),
            dup.stride(0),
            alpha_f,
            limit_f,
            HAS_GATE_BIAS=gb_in is not None,
            HAS_UP_BIAS=ub_in is not None,
            ROUND_GATE_BF16=round_g_bf16,
            ROUND_UP_BF16=round_u_bf16,
            REPLAY=replay,
            num_warps=8,
            **tile,
        )
        dgb = torch.empty_like(gb_in) if needs_gb else None
        dub = torch.empty_like(ub_in) if needs_ub else None
        if needs_gb or needs_ub:
            _bias_grad_kernel[(n_experts, triton.cdiv(width, 128))](
                offs_i32, gate_sums, up_sums, dgb, dub, width, BLOCK_M=_BLOCK_M, BLOCK_D=128
            )
        return (
            (dgate.to(gate_in.dtype) if needs_g else None),
            (dup.to(up_in.dtype) if needs_u else None),
            dgb,
            dub,
            grad_out_contig if replay else None,
        )


def moe_segmented_bias_add(
    x: torch.Tensor, bias: torch.Tensor, offs: torch.Tensor, *, inplace: bool = False
) -> torch.Tensor:
    """Add ``bias[e]`` to ``x[start_e:end_e]``. Only a private projection result can be reused in place."""
    if x.ndim != 2 or bias.ndim != 2 or offs.ndim != 1:
        raise ValueError(
            f"moe_segmented_bias_add expects 2D x, 2D bias, 1D offs; got {tuple(x.shape)}, "
            f"{tuple(bias.shape)}, {tuple(offs.shape)}."
        )
    if x.shape[1] != bias.shape[1] or bias.shape[0] != offs.shape[0]:
        raise ValueError(
            f"Shape mismatch in moe_segmented_bias_add: x={tuple(x.shape)}, bias={tuple(bias.shape)}, "
            f"offs={tuple(offs.shape)}."
        )
    return MoESegmentedBiasAdd.apply(x, bias, offs, inplace)


def fused_gptoss_biased_glu(
    gate_mm: torch.Tensor,
    up_mm: torch.Tensor,
    gate_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    offs: torch.Tensor,
    alpha: float,
    limit: float,
    *,
    down_proj: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the biased GLU. With a bf16 down bank, project immediately and replay the activation in backward."""
    if gate_mm.ndim != 2 or up_mm.ndim != 2 or offs.ndim != 1 or gate_mm.shape != up_mm.shape:
        raise ValueError(
            f"fused_gptoss_biased_glu expects matching 2D gate_mm/up_mm and 1D offs; got "
            f"{tuple(gate_mm.shape)}, {tuple(up_mm.shape)}, {tuple(offs.shape)}."
        )
    if gate_bias is not None and (gate_bias.ndim != 2 or gate_bias.shape != (offs.shape[0], gate_mm.shape[1])):
        raise ValueError(f"gate_bias {tuple(gate_bias.shape)} must match (E={offs.shape[0]}, D={gate_mm.shape[1]}).")
    if up_bias is not None and (up_bias.ndim != 2 or up_bias.shape != (offs.shape[0], up_mm.shape[1])):
        raise ValueError(f"up_bias {tuple(up_bias.shape)} must match (E={offs.shape[0]}, D={up_mm.shape[1]}).")
    if down_proj is not None and any(
        t is not None and t.dtype != torch.bfloat16 for t in (gate_mm, up_mm, gate_bias, up_bias, down_proj)
    ):
        raise ValueError(
            "GLU replay requires bf16 projections and biases. Use a separate down projection for other dtypes."
        )
    return FusedGptOssBiasedGlu.apply(gate_mm, up_mm, gate_bias, up_bias, offs, alpha, limit, down_proj)
