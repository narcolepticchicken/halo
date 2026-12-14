"""Frozen-weight width-4 causal Conv1d + SiLU autograd wrapper for Nemotron-H Mamba-2 mixers under LoRA.

Forward delegates directly to ``causal_conv1d_fn`` for bitwise forward parity; backward computes ``dX`` directly over
strided channels-last ``[B, T, D]`` views without ``causal_conv1d``'s unused ``dW`` / ``dbias`` reductions."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_BLOCK_T = 16
_BLOCK_D = 128
_warmed_keys: set[tuple[torch.device, int]] = set()


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_xb",
        "stride_xt",
        "stride_dob",
        "stride_dot",
        "stride_dxb",
        "stride_dxt",
        "stride_sb",
    ]
)
def _frozen_causal_conv1d_silu_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    seq_idx_ptr,
    dout_ptr,
    dx_ptr,
    T,
    D,
    stride_xb,
    stride_xt,
    stride_wd,
    stride_dob,
    stride_dot,
    stride_dxb,
    stride_dxt,
    stride_sb,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    s_xb = stride_xb.to(tl.int64)
    s_xt = stride_xt.to(tl.int64)
    s_wd = stride_wd.to(tl.int64)
    s_dob = stride_dob.to(tl.int64)
    s_dot = stride_dot.to(tl.int64)
    s_dxb = stride_dxb.to(tl.int64)
    s_dxt = stride_dxt.to(tl.int64)
    s_sb = stride_sb.to(tl.int64)

    w0 = tl.load(w_ptr + offs_d * s_wd + 0, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_d * s_wd + 1, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_d * s_wd + 2, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_d * s_wd + 3, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:  # noqa: SIM108  tl.constexpr branch in a @triton.jit kernel; keep explicit for codegen
        bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_D,), dtype=tl.float32)

    x_b_ptr = x_ptr + b * s_xb
    dout_b_ptr = dout_ptr + b * s_dob
    dx_b_ptr = dx_ptr + b * s_dxb
    seq_b_ptr = seq_idx_ptr + b * s_sb

    # Walk the input once, keeping three prior samples and SiLU derivatives in registers.
    # At t the newest derivative completes dx[t - 3]. The two halos stay local to the tile.
    zero = tl.zeros((BLOCK_D,), dtype=tl.float32)
    x0, x1, x2 = zero, zero, zero
    du0, du1, du2 = zero, zero, zero
    sentinel = tl.full((), -1, dtype=tl.int64)
    s0, s1, s2 = sentinel, sentinel, sentinel
    for i in range(0, BLOCK_T + 6):
        t = pid_t * BLOCK_T + i - 3
        valid = (t >= 0) & (t < T)
        x3 = tl.load(x_b_ptr + t * s_xt + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
        if HAS_SEQ_IDX:
            s3 = tl.load(seq_b_ptr + t, mask=valid, other=-1).to(tl.int64)
            u = bias + w0 * tl.where(s0 == s3, x0, 0.0)
            u += w1 * tl.where(s1 == s3, x1, 0.0)
            u += w2 * tl.where(s2 == s3, x2, 0.0)
        else:
            s3 = sentinel
            u = bias + w0 * x0
            u += w1 * x1
            u += w2 * x2
        u += w3 * x3
        dy = tl.load(dout_b_ptr + t * s_dot + offs_d, mask=mask_d & valid, other=0.0).to(tl.float32)
        sig = 1.0 / (1.0 + libdevice.exp(-u))
        du3 = tl.where(valid, dy * sig * (1.0 + u * (1.0 - sig)), 0.0)
        if i >= 6:
            dx = du0 * w3
            if HAS_SEQ_IDX:
                dx += tl.where(s1 == s0, du1, 0.0) * w2
                dx += tl.where(s2 == s0, du2, 0.0) * w1
                dx += tl.where(s3 == s0, du3, 0.0) * w0
            else:
                dx += du1 * w2
                dx += du2 * w1
                dx += du3 * w0
            tl.store(dx_b_ptr + (t - 3) * s_dxt + offs_d, dx, mask=mask_d & (t - 3 < T))
        x0, x1, x2 = x1, x2, x3
        du0, du1, du2 = du1, du2, du3
        s0, s1, s2 = s1, s2, s3


class _FrozenCausalConv1dSiLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_btd: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        conv_fn: Callable,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        with torch.no_grad():
            kwargs = {"seq_idx": seq_idx} if seq_idx is not None else {}
            out_bdt = conv_fn(x_btd.transpose(1, 2), weight, bias, activation="silu", **kwargs)
            out_btd = out_bdt.transpose(1, 2)
        if ctx.needs_input_grad[0]:
            x_saved = x_btd if x_btd.stride(-1) == 1 else x_btd.contiguous()
            w_saved = weight if weight.stride(-1) == 1 else weight.contiguous()
            b_saved = bias.contiguous() if bias is not None else x_btd.new_empty(0)
            s_saved = (
                seq_idx
                if (seq_idx is not None and seq_idx.stride(-1) == 1)
                else (seq_idx.contiguous() if seq_idx is not None else x_btd.new_empty(0, dtype=torch.int32))
            )
            ctx.save_for_backward(x_saved, w_saved, b_saved, s_saved)
            ctx.has_bias = bias is not None
            ctx.has_seq_idx = seq_idx is not None
        return out_btd

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_btd: torch.Tensor | None):
        if not ctx.needs_input_grad[0] or dout_btd is None:
            return None, None, None, None, None
        x_saved, w_saved, b_saved, s_saved = ctx.saved_tensors
        batch, seq_len, channels = x_saved.shape
        dx = torch.empty((batch, seq_len, channels), device=x_saved.device, dtype=x_saved.dtype)
        if batch == 0 or seq_len == 0 or channels == 0:
            return dx, None, None, None, None
        dout_c = dout_btd if dout_btd.stride(-1) == 1 else dout_btd.contiguous()
        grid = (triton.cdiv(seq_len, _BLOCK_T), triton.cdiv(channels, _BLOCK_D), batch)
        _frozen_causal_conv1d_silu_bwd_dx_kernel[grid](
            x_saved,
            w_saved,
            b_saved if ctx.has_bias else x_saved,
            s_saved,
            dout_c,
            dx,
            seq_len,
            channels,
            x_saved.stride(0),
            x_saved.stride(1),
            w_saved.stride(0),
            dout_c.stride(0),
            dout_c.stride(1),
            dx.stride(0),
            dx.stride(1),
            s_saved.stride(0) if ctx.has_seq_idx else 0,
            HAS_BIAS=ctx.has_bias,
            HAS_SEQ_IDX=ctx.has_seq_idx,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=_BLOCK_D,
            num_warps=4,
        )
        return dx, None, None, None, None


def frozen_causal_conv1d_silu_btd(
    x_btd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    conv_fn: Callable,
) -> torch.Tensor:
    """``causal_conv1d_fn(x_btd.transpose(1, 2), weight, bias, activation='silu', ...).transpose(1, 2)`` with a fast
    frozen-weight ``dX``-only backward when ``weight`` (width 4) and ``bias`` do not require gradients."""
    return _FrozenCausalConv1dSiLU.apply(x_btd, weight, bias, seq_idx, conv_fn)


def warm_frozen_causal_conv1d_kernels(device: torch.device, *, channels: int = 6144) -> None:
    key = (device, channels)
    if device.type != "cuda" or key in _warmed_keys:
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
        x = torch.zeros((1, 8, channels), device=device, dtype=torch.bfloat16)
        w = torch.zeros((channels, 4), device=device, dtype=torch.bfloat16)
        b = torch.zeros((channels,), device=device, dtype=torch.bfloat16)
        dout = torch.zeros((1, 8, channels), device=device, dtype=torch.bfloat16)
        dx = torch.empty_like(x)
        seq = torch.zeros((1, 8), device=device, dtype=torch.int32)
        grid = (1, triton.cdiv(channels, _BLOCK_D), 1)
        for has_b in (True, False):
            for has_s in (True, False):
                _frozen_causal_conv1d_silu_bwd_dx_kernel[grid](
                    x,
                    w,
                    b,
                    seq,
                    dout,
                    dx,
                    8,
                    channels,
                    x.stride(0),
                    x.stride(1),
                    w.stride(0),
                    dout.stride(0),
                    dout.stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    seq.stride(0),
                    HAS_BIAS=has_b,
                    HAS_SEQ_IDX=has_s,
                    BLOCK_T=_BLOCK_T,
                    BLOCK_D=_BLOCK_D,
                    num_warps=4,
                )
    _warmed_keys.add(key)
