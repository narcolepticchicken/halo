"""Fused Triton kernels for Inkling 2's static and dynamic causal short convolutions with packed-document isolation."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK_T = 64
_BLOCK_H = 64
_MAX_K = 16


def fused_short_conv_enabled() -> bool:
    """Whether to dispatch Inkling 2 short convolutions to fused Triton kernels on CUDA."""
    return os.environ.get("HALO_INKLING_FUSED_CONV", "1") != "0"


@triton.jit(do_not_specialize=["seq_len", "n_t_blocks"])
def _static_short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    batch_size,
    seq_len,
    n_t_blocks,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESTART: tl.constexpr,
    HAS_MASK: tl.constexpr,
    inv_sqrt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // n_t_blocks
    if b >= batch_size:
        return
    t_block = pid_bt - b * n_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < seq_len
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x_base = x_ptr + b * seq_len * H
    res = tl.load(x_base + t_offs[:, None] * H + h_offs[None, :], mask=t_mask[:, None] & h_mask[None, :], other=0.0).to(
        tl.float32
    )
    if HAS_BIAS:
        b_vec = tl.load(bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(b_vec[None, :], (BLOCK_T, BLOCK_H))
    else:
        acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)

    pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64) if HAS_RESTART else t_offs

    for lag in tl.static_range(K):
        src_t = t_offs - lag
        in_bounds = t_mask & (src_t >= 0)
        allow = in_bounds & (pos >= lag) if HAS_RESTART else in_bounds
        if HAS_MASK:
            src_valid = tl.load(mask_ptr + b * seq_len + src_t, mask=in_bounds, other=0) != 0
            allow = allow & src_valid
        if lag == 0:
            x_src = tl.where(allow[:, None], res, 0.0)
        else:
            x_src = tl.load(
                x_base + src_t[:, None] * H + h_offs[None, :],
                mask=allow[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        w_lag = tl.load(w_ptr + h_offs * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
        acc += x_src * w_lag[None, :]

    out = (acc + res) * inv_sqrt
    tl.store(
        out_ptr + b * seq_len * H + t_offs[:, None] * H + h_offs[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "n_t_blocks"])
def _static_short_conv_bwd_kernel(
    x_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    dx_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    batch_size,
    seq_len,
    n_t_blocks,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESTART: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEEDS_X: tl.constexpr,
    NEEDS_W: tl.constexpr,
    NEEDS_B: tl.constexpr,
    inv_sqrt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // n_t_blocks
    if b >= batch_size:
        return
    t_block = pid_bt - b * n_t_blocks
    s_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    s_mask = s_offs < seq_len
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    dout_base = dout_ptr + b * seq_len * H
    x_base = x_ptr + b * seq_len * H
    dy_s = (
        tl.load(dout_base + s_offs[:, None] * H + h_offs[None, :], mask=s_mask[:, None] & h_mask[None, :], other=0.0).to(
            tl.float32
        )
        * inv_sqrt
    )
    if NEEDS_B:
        tl.store(db_partial_ptr + pid_bt * H + h_offs, tl.sum(dy_s, axis=0), mask=h_mask)

    s_valid = tl.load(mask_ptr + b * seq_len + s_offs, mask=s_mask, other=0) != 0 if HAS_MASK else s_mask

    if NEEDS_X:
        dx = dy_s
        s_pos = tl.load(pos_ptr + s_offs, mask=s_mask, other=0).to(tl.int64) if HAS_RESTART else s_offs
        for lag in tl.static_range(K):
            dst_t = s_offs + lag
            in_bounds = s_mask & (dst_t < seq_len) & s_valid
            if lag == 0:
                allow = in_bounds & (s_pos >= 0) if HAS_RESTART else in_bounds
                dy_dst = tl.where(allow[:, None], dy_s, 0.0)
            else:
                if HAS_RESTART:
                    dst_pos = tl.load(pos_ptr + dst_t, mask=in_bounds, other=0).to(tl.int64)
                    allow = in_bounds & (dst_pos >= lag)
                else:
                    allow = in_bounds
                dy_dst = (
                    tl.load(
                        dout_base + dst_t[:, None] * H + h_offs[None, :],
                        mask=allow[:, None] & h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * inv_sqrt
                )
            w_lag = tl.load(w_ptr + h_offs * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
            dx += dy_dst * w_lag[None, :]
        tl.store(
            dx_ptr + b * seq_len * H + s_offs[:, None] * H + h_offs[None, :],
            dx.to(dx_ptr.dtype.element_ty),
            mask=s_mask[:, None] & h_mask[None, :],
        )

    if NEEDS_W:
        pos_t = tl.load(pos_ptr + s_offs, mask=s_mask, other=0).to(tl.int64) if HAS_RESTART else s_offs
        for lag in tl.static_range(K):
            src_t = s_offs - lag
            in_bounds = s_mask & (src_t >= 0)
            allow = in_bounds & (pos_t >= lag) if HAS_RESTART else in_bounds
            if HAS_MASK:
                src_valid = tl.load(mask_ptr + b * seq_len + src_t, mask=in_bounds, other=0) != 0
                allow = allow & src_valid
            x_src = tl.load(
                x_base + src_t[:, None] * H + h_offs[None, :],
                mask=allow[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dw_vec = tl.sum(dy_s * x_src, axis=0)
            tl.store(
                dw_partial_ptr + (pid_bt * H + h_offs) * K + (K - 1 - lag),
                dw_vec,
                mask=h_mask,
            )


@triton.jit(do_not_specialize=["seq_len", "n_t_blocks"])
def _dynamic_short_conv_fwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    batch_size,
    seq_len,
    n_t_blocks,
    n_heads,
    head_dim,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESTART: tl.constexpr,
    HAS_MASK: tl.constexpr,
    inv_sqrt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // n_t_blocks
    if b >= batch_size:
        return
    t_block = pid_bt - b * n_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < seq_len
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    head_idx = h_offs // head_dim

    x_base = x_ptr + b * seq_len * H
    dyn_base = dyn_w_ptr + b * seq_len * n_heads * K
    res = tl.load(x_base + t_offs[:, None] * H + h_offs[None, :], mask=t_mask[:, None] & h_mask[None, :], other=0.0).to(
        tl.float32
    )
    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)

    pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64) if HAS_RESTART else t_offs

    for lag in tl.static_range(K):
        src_t = t_offs - lag
        in_bounds = t_mask & (src_t >= 0)
        allow = in_bounds & (pos >= lag) if HAS_RESTART else in_bounds
        if HAS_MASK:
            src_valid = tl.load(mask_ptr + b * seq_len + src_t, mask=in_bounds, other=0) != 0
            allow = allow & src_valid
        if lag == 0:
            x_src = tl.where(allow[:, None], res, 0.0)
        else:
            x_src = tl.load(
                x_base + src_t[:, None] * H + h_offs[None, :],
                mask=allow[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        sw = tl.load(static_w_ptr + lag * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dw = tl.load(
            dyn_base + (t_offs[:, None] * n_heads + head_idx[None, :]) * K + lag,
            mask=t_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x_src * (sw[None, :] + dw)

    out = (acc + res) * inv_sqrt
    tl.store(
        out_ptr + b * seq_len * H + t_offs[:, None] * H + h_offs[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "n_t_blocks"])
def _dynamic_short_conv_bwd_dx_kernel(
    dyn_w_ptr,
    static_w_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    dx_ptr,
    batch_size,
    seq_len,
    n_t_blocks,
    n_heads,
    head_dim,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESTART: tl.constexpr,
    HAS_MASK: tl.constexpr,
    inv_sqrt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // n_t_blocks
    if b >= batch_size:
        return
    t_block = pid_bt - b * n_t_blocks
    s_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    s_mask = s_offs < seq_len
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    head_idx = h_offs // head_dim

    dout_base = dout_ptr + b * seq_len * H
    dyn_base = dyn_w_ptr + b * seq_len * n_heads * K
    dx = (
        tl.load(dout_base + s_offs[:, None] * H + h_offs[None, :], mask=s_mask[:, None] & h_mask[None, :], other=0.0).to(
            tl.float32
        )
        * inv_sqrt
    )
    s_valid = tl.load(mask_ptr + b * seq_len + s_offs, mask=s_mask, other=0) != 0 if HAS_MASK else s_mask

    s_pos = tl.load(pos_ptr + s_offs, mask=s_mask, other=0).to(tl.int64) if HAS_RESTART else s_offs
    for lag in tl.static_range(K):
        dst_t = s_offs + lag
        in_bounds = s_mask & (dst_t < seq_len) & s_valid
        if lag == 0:
            allow = in_bounds & (s_pos >= 0) if HAS_RESTART else in_bounds
            dy_dst = tl.where(allow[:, None], dx, 0.0)
        else:
            if HAS_RESTART:
                dst_pos = tl.load(pos_ptr + dst_t, mask=in_bounds, other=0).to(tl.int64)
                allow = in_bounds & (dst_pos >= lag)
            else:
                allow = in_bounds
            dy_dst = (
                tl.load(
                    dout_base + dst_t[:, None] * H + h_offs[None, :],
                    mask=allow[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_sqrt
            )
        sw = tl.load(static_w_ptr + lag * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dw = tl.load(
            dyn_base + (dst_t[:, None] * n_heads + head_idx[None, :]) * K + lag,
            mask=allow[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dx += dy_dst * (sw[None, :] + dw)

    tl.store(
        dx_ptr + b * seq_len * H + s_offs[:, None] * H + h_offs[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=s_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "n_t_blocks"])
def _dynamic_short_conv_bwd_dw_kernel(
    x_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    ddyn_ptr,
    dstatic_partial_ptr,
    batch_size,
    seq_len,
    n_t_blocks,
    n_heads,
    head_dim,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_G: tl.constexpr,
    HAS_RESTART: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEEDS_DYN: tl.constexpr,
    NEEDS_STATIC: tl.constexpr,
    inv_sqrt,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = pid_bt // n_t_blocks
    if b >= batch_size:
        return
    t_block = pid_bt - b * n_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < seq_len

    x_base = x_ptr + b * seq_len * H
    dout_base = dout_ptr + b * seq_len * H
    pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64) if HAS_RESTART else t_offs

    for lag in tl.static_range(K):
        src_t = t_offs - lag
        in_bounds = t_mask & (src_t >= 0)
        allow = in_bounds & (pos >= lag) if HAS_RESTART else in_bounds
        if HAS_MASK:
            src_valid = tl.load(mask_ptr + b * seq_len + src_t, mask=in_bounds, other=0) != 0
            allow = allow & src_valid

        ddyn_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for g_start in range(0, head_dim, BLOCK_G):
            g_offs = g_start + tl.arange(0, BLOCK_G)
            g_mask = g_offs < head_dim
            h_offs = head * head_dim + g_offs
            dy_t = (
                tl.load(
                    dout_base + t_offs[:, None] * H + h_offs[None, :],
                    mask=t_mask[:, None] & g_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_sqrt
            )
            x_src = tl.load(
                x_base + src_t[:, None] * H + h_offs[None, :],
                mask=allow[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            prod = dy_t * x_src
            if NEEDS_DYN:
                ddyn_acc += tl.sum(prod, axis=1)
            if NEEDS_STATIC:
                tl.store(
                    dstatic_partial_ptr + (pid_bt * K + lag) * H + h_offs,
                    tl.sum(prod, axis=0),
                    mask=g_mask,
                )

        if NEEDS_DYN:
            tl.store(
                ddyn_ptr + ((b * seq_len + t_offs) * n_heads + head) * K + lag,
                ddyn_acc.to(ddyn_ptr.dtype.element_ty),
                mask=t_mask,
            )


_DUMMY_TENSORS: dict[tuple[int | None, torch.dtype], torch.Tensor] = {}


def _dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device.index, dtype)
    cached = _DUMMY_TENSORS.get(key)
    if cached is None:
        cached = torch.empty((1,), device=device, dtype=dtype)
        _DUMMY_TENSORS[key] = cached
    return cached


def _prepare_mask_and_pos(
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    apply_restart_mask: bool,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[bool, torch.Tensor, bool, torch.Tensor]:
    has_restart = bool(apply_restart_mask and position_ids is not None)
    if has_restart:
        p0 = position_ids[0]
        pos_1d = p0 if p0.is_contiguous() else p0.contiguous()
    else:
        pos_1d = _dummy_tensor(device, torch.int64)
    has_mask = conv_mask is not None
    if has_mask:
        mask_u8 = (conv_mask.bool().to(torch.uint8)).contiguous().reshape(batch_size, seq_len)
    else:
        mask_u8 = _dummy_tensor(device, torch.uint8)
    return has_restart, pos_1d, has_mask, mask_u8


def _eager_static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    apply_restart_mask: bool,
) -> torch.Tensor:
    kernel_size = weight.shape[1]
    residual = hidden_states.float()
    ctx_val = residual if conv_mask is None else torch.where(conv_mask.bool()[..., None], residual, 0.0)
    padded = F.pad(ctx_val.transpose(1, 2), (kernel_size - 1, 0))
    windows = padded.unfold(-1, kernel_size, 1).flip(-1)
    if apply_restart_mask and position_ids is not None:
        reach = position_ids[0, :, None] >= torch.arange(kernel_size, device=position_ids.device)[None, :]
        windows = windows * reach[None, None, :, :]
    conv = (windows * weight.float().flip(-1)[None, :, None, :]).sum(dim=-1).transpose(1, 2)
    if bias is not None:
        conv = conv + bias.float()[None, None, :]
    return ((conv + residual) / math.sqrt(kernel_size + 1)).to(hidden_states.dtype)


def _eager_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    num_heads: int,
    apply_restart_mask: bool,
) -> torch.Tensor:
    batch_size, seq_len, hidden_size = hidden_states.shape
    kernel_size = static_weight.shape[0]
    dyn = dynamic_weights.float().view(batch_size, seq_len, num_heads, 1, kernel_size)
    weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dyn
    if apply_restart_mask and position_ids is not None:
        reach = position_ids[0, :, None] >= torch.arange(kernel_size, device=position_ids.device)[None, :]
        weights = weights * reach[None, :, None, None, :]
    residual = hidden_states.float()
    ctx_val = residual if conv_mask is None else torch.where(conv_mask.bool()[..., None], residual, 0.0)
    padded = F.pad(ctx_val.transpose(1, 2), (kernel_size - 1, 0))
    windows = padded.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(batch_size, seq_len, num_heads, -1, kernel_size)
    out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(hidden_states.dtype)


class _StaticShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        apply_restart_mask: bool,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        kernel_size = weight.shape[1]
        x_c = hidden_states.contiguous()
        w_c = weight.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else x_c.new_empty((1,))
        has_restart, pos_1d, has_mask, mask_u8 = _prepare_mask_and_pos(
            position_ids, conv_mask, apply_restart_mask, batch_size, seq_len, x_c.device
        )
        out = torch.empty_like(x_c)
        inv_sqrt = 1.0 / math.sqrt(kernel_size + 1)
        if batch_size > 0 and seq_len > 0:
            n_t_blocks = triton.cdiv(seq_len, _BLOCK_T)
            grid = (batch_size * n_t_blocks, triton.cdiv(hidden_size, _BLOCK_H))
            _static_short_conv_fwd_kernel[grid](
                x_c,
                w_c,
                bias_c,
                pos_1d,
                mask_u8,
                out,
                batch_size,
                seq_len,
                n_t_blocks,
                H=hidden_size,
                K=kernel_size,
                BLOCK_T=_BLOCK_T,
                BLOCK_H=_BLOCK_H,
                HAS_BIAS=has_bias,
                HAS_RESTART=has_restart,
                HAS_MASK=has_mask,
                inv_sqrt=inv_sqrt,
                num_warps=4,
            )
        save_x = weight.requires_grad or (bias is not None and bias.requires_grad)
        ctx.save_for_backward(x_c if save_x else None, w_c, pos_1d, mask_u8)
        ctx.saved_x = save_x
        ctx.x_shape = x_c.shape
        ctx.x_dtype = x_c.dtype
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias.dtype if has_bias else None
        ctx.has_restart = has_restart
        ctx.has_mask = has_mask
        ctx.inv_sqrt = inv_sqrt
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, pos_1d, mask_u8 = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        if not (need_x or need_w or need_b):
            return None, None, None, None, None, None
        if (need_w or need_b) and not ctx.saved_x:
            raise RuntimeError("Static short conv backward requested weight/bias grad without saved input activation.")

        batch_size, seq_len, hidden_size = ctx.x_shape
        kernel_size = w_c.shape[1]
        x_dev = w_c.device
        dx = torch.empty(ctx.x_shape, device=x_dev, dtype=ctx.x_dtype) if need_x else grad_out.new_empty((1,), dtype=ctx.x_dtype)
        if batch_size == 0 or seq_len == 0:
            dw = torch.zeros_like(w_c) if need_w else None
            db = torch.zeros((hidden_size,), device=x_dev, dtype=ctx.bias_dtype) if need_b else None
            return (dx if need_x else None), dw, db, None, None, None

        dout_c = grad_out.contiguous()
        n_t_blocks = triton.cdiv(seq_len, _BLOCK_T)
        total_t_blocks = batch_size * n_t_blocks
        dw_partial = (
            torch.empty((total_t_blocks, hidden_size, kernel_size), device=x_dev, dtype=torch.float32)
            if need_w
            else grad_out.new_empty((1,), dtype=torch.float32)
        )
        db_partial = (
            torch.empty((total_t_blocks, hidden_size), device=x_dev, dtype=torch.float32)
            if need_b
            else grad_out.new_empty((1,), dtype=torch.float32)
        )
        x_arg = x_c if x_c is not None else dx
        grid = (total_t_blocks, triton.cdiv(hidden_size, _BLOCK_H))
        _static_short_conv_bwd_kernel[grid](
            x_arg,
            w_c,
            pos_1d,
            mask_u8,
            dout_c,
            dx,
            dw_partial,
            db_partial,
            batch_size,
            seq_len,
            n_t_blocks,
            H=hidden_size,
            K=kernel_size,
            BLOCK_T=_BLOCK_T,
            BLOCK_H=_BLOCK_H,
            HAS_RESTART=ctx.has_restart,
            HAS_MASK=ctx.has_mask,
            NEEDS_X=need_x,
            NEEDS_W=need_w,
            NEEDS_B=need_b,
            inv_sqrt=ctx.inv_sqrt,
            num_warps=4,
        )
        dw = dw_partial.sum(dim=0).to(w_c.dtype) if need_w else None
        db = db_partial.sum(dim=0).to(ctx.bias_dtype) if need_b else None
        return (dx if need_x else None), dw, db, None, None, None


class _DynamicShortConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        num_heads: int,
        apply_restart_mask: bool,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        kernel_size = static_weight.shape[0]
        head_dim = hidden_size // num_heads
        x_c = hidden_states.contiguous()
        dyn_c = dynamic_weights.contiguous()
        sw_c = static_weight.contiguous()
        has_restart, pos_1d, has_mask, mask_u8 = _prepare_mask_and_pos(
            position_ids, conv_mask, apply_restart_mask, batch_size, seq_len, x_c.device
        )
        out = torch.empty_like(x_c)
        inv_sqrt = 1.0 / math.sqrt(2 * kernel_size + 1)
        if batch_size > 0 and seq_len > 0:
            n_t_blocks = triton.cdiv(seq_len, _BLOCK_T)
            grid = (batch_size * n_t_blocks, triton.cdiv(hidden_size, _BLOCK_H))
            _dynamic_short_conv_fwd_kernel[grid](
                x_c,
                dyn_c,
                sw_c,
                pos_1d,
                mask_u8,
                out,
                batch_size,
                seq_len,
                n_t_blocks,
                num_heads,
                head_dim,
                H=hidden_size,
                K=kernel_size,
                BLOCK_T=_BLOCK_T,
                BLOCK_H=_BLOCK_H,
                HAS_RESTART=has_restart,
                HAS_MASK=has_mask,
                inv_sqrt=inv_sqrt,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, dyn_c, sw_c, pos_1d, mask_u8)
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.has_restart = has_restart
        ctx.has_mask = has_mask
        ctx.inv_sqrt = inv_sqrt
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, dyn_c, sw_c, pos_1d, mask_u8 = ctx.saved_tensors
        need_x, need_dyn, need_sw = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_x or need_dyn or need_sw):
            return None, None, None, None, None, None, None

        batch_size, seq_len, hidden_size = x_c.shape
        kernel_size = sw_c.shape[0]
        dx = torch.empty_like(x_c) if need_x else x_c.new_empty((1,))
        ddyn = torch.empty_like(dyn_c) if need_dyn else dyn_c.new_empty((1,))
        if batch_size == 0 or seq_len == 0:
            dsw = torch.zeros_like(sw_c) if need_sw else None
            return (dx if need_x else None), (ddyn if need_dyn else None), dsw, None, None, None, None

        dout_c = grad_out.contiguous()
        n_t_blocks = triton.cdiv(seq_len, _BLOCK_T)
        total_t_blocks = batch_size * n_t_blocks
        if need_x:
            _dynamic_short_conv_bwd_dx_kernel[(total_t_blocks, triton.cdiv(hidden_size, _BLOCK_H))](
                dyn_c,
                sw_c,
                pos_1d,
                mask_u8,
                dout_c,
                dx,
                batch_size,
                seq_len,
                n_t_blocks,
                ctx.num_heads,
                ctx.head_dim,
                H=hidden_size,
                K=kernel_size,
                BLOCK_T=_BLOCK_T,
                BLOCK_H=_BLOCK_H,
                HAS_RESTART=ctx.has_restart,
                HAS_MASK=ctx.has_mask,
                inv_sqrt=ctx.inv_sqrt,
                num_warps=4,
            )

        dsw = None
        if need_dyn or need_sw:
            dsw_partial = (
                torch.empty((total_t_blocks, kernel_size, hidden_size), device=x_c.device, dtype=torch.float32)
                if need_sw
                else x_c.new_empty((1,), dtype=torch.float32)
            )
            block_g = min(64, max(16, triton.next_power_of_2(ctx.head_dim)))
            _dynamic_short_conv_bwd_dw_kernel[(total_t_blocks, ctx.num_heads)](
                x_c,
                pos_1d,
                mask_u8,
                dout_c,
                ddyn,
                dsw_partial,
                batch_size,
                seq_len,
                n_t_blocks,
                ctx.num_heads,
                ctx.head_dim,
                H=hidden_size,
                K=kernel_size,
                BLOCK_T=_BLOCK_T,
                BLOCK_G=block_g,
                HAS_RESTART=ctx.has_restart,
                HAS_MASK=ctx.has_mask,
                NEEDS_DYN=need_dyn,
                NEEDS_STATIC=need_sw,
                inv_sqrt=ctx.inv_sqrt,
                num_warps=4,
            )
            if need_sw:
                dsw = dsw_partial.sum(dim=0).to(sw_c.dtype)
        return (dx if need_x else None), (ddyn if need_dyn else None), dsw, None, None, None, None


def static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    *,
    apply_restart_mask: bool = False,
) -> torch.Tensor:
    """Fused static causal short convolution ``(conv1d + residual) / sqrt(K + 1)``."""
    kernel_size = weight.shape[1]
    if (
        not hidden_states.is_cuda
        or not fused_short_conv_enabled()
        or kernel_size > _MAX_K
        or hidden_states.device != weight.device
    ):
        return _eager_static_short_conv(hidden_states, weight, bias, position_ids, conv_mask, apply_restart_mask)
    return _StaticShortConvFunction.apply(hidden_states, weight, bias, position_ids, conv_mask, apply_restart_mask)


def dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    *,
    num_heads: int,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    apply_restart_mask: bool = False,
) -> torch.Tensor:
    """Fused dynamic causal short convolution ``(conv + residual) / sqrt(2K + 1)``."""
    kernel_size = static_weight.shape[0]
    hidden_size = hidden_states.shape[-1]
    if (
        not hidden_states.is_cuda
        or not fused_short_conv_enabled()
        or kernel_size > _MAX_K
        or hidden_size % num_heads != 0
        or hidden_states.device != static_weight.device
    ):
        return _eager_dynamic_short_conv(
            hidden_states, dynamic_weights, static_weight, position_ids, conv_mask, num_heads, apply_restart_mask
        )
    return _DynamicShortConvFunction.apply(
        hidden_states, dynamic_weights, static_weight, position_ids, conv_mask, num_heads, apply_restart_mask
    )
