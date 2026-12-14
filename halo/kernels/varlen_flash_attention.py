"""Varlen FlashAttention forward and backward over flattened ``[tokens, heads, head_dim]`` segments: Hopper-native
FlashAttention-3 (``flash_attn_interface`` / ``flash_attn_3``) on SM90 when installed, falling back to PyTorch's ATen
varlen FlashAttention-2 kernel, with GQA, causal or sliding-window masking, and value-width padding."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.hardware import is_hopper_gpu
from halo.kernels.jit_cache import flash_attention_deterministic, resolve_flash_kernel_entry

ATEN_FLASH_MAX_HEAD_DIM = 256
_ATEN_FLASH_DTYPES = (torch.float16, torch.bfloat16)


@functools.cache
def _hopper_fa3_varlen_kernel() -> tuple[Callable | None, frozenset[str]]:
    """Probe the installed SM90 Hopper FlashAttention-3 varlen entry point and its parameter names once."""
    if not is_hopper_gpu():
        return None, frozenset()
    try:
        fn = resolve_flash_kernel_entry("flash_attention_3", varlen=True)
    except Exception:
        return None, frozenset()
    try:
        params = frozenset(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = frozenset()
    return fn, params


def supports_hopper_fa3_varlen(dtype: torch.dtype, head_dim: int) -> bool:
    """Whether Hopper-native FlashAttention-3 varlen can serve ``dtype`` at ``head_dim`` on this CUDA device."""
    return (
        torch.cuda.is_available()
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= ATEN_FLASH_MAX_HEAD_DIM
        and _hopper_fa3_varlen_kernel()[0] is not None
    )


def supports_aten_varlen_flash_attention(dtype: torch.dtype, head_dim: int) -> bool:
    """Whether PyTorch's built-in C++ varlen FlashAttention-2 kernel can serve ``dtype`` at ``head_dim`` on CUDA."""
    return (
        torch.cuda.is_available()
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= ATEN_FLASH_MAX_HEAD_DIM
        and hasattr(torch.ops.aten, "_flash_attention_forward")
        and hasattr(torch.ops.aten, "_flash_attention_backward")
    )


def supports_varlen_flash_attention(dtype: torch.dtype, head_dim: int) -> bool:
    """Whether either Hopper FlashAttention-3 or ATen varlen FlashAttention-2 can serve ``dtype`` at ``head_dim``."""
    return supports_hopper_fa3_varlen(dtype, head_dim) or supports_aten_varlen_flash_attention(dtype, head_dim)


class _ATenVarlenFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        scale: float,
        is_causal: bool,
        window_size_left: int | None,
    ) -> torch.Tensor:
        window_right = 0 if is_causal and window_size_left is not None else None
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            0.0,
            is_causal,
            False,
            scale=scale,
            window_size_left=window_size_left,
            window_size_right=window_right,
        )
        ctx.save_for_backward(query, key, value, out, lse, cu_seqlens_q, cu_seqlens_k, rng_state, unused)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scale = scale
        ctx.is_causal = is_causal
        ctx.window_size_left = window_size_left
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse, cu_seqlens_q, cu_seqlens_k, rng_state, unused = ctx.saved_tensors
        window_right = 0 if ctx.is_causal and ctx.window_size_left is not None else None
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            query,
            key,
            value,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            0.0,
            ctx.is_causal,
            rng_state,
            unused,
            scale=ctx.scale,
            window_size_left=ctx.window_size_left,
            window_size_right=window_right,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def _prepare_varlen_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float | None,
    sliding_window: int | None,
):
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    window_left = (int(sliding_window) - 1) if sliding_window is not None else None
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
    cu_q = cu_q.contiguous()
    cu_k = (
        cu_q
        if cu_seqlens_k is cu_seqlens_q
        else (cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)).contiguous()
    )
    return q, k, v, cu_q, cu_k, head_dim, v_head_dim, softmax_scale, window_left


def aten_varlen_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    is_causal: bool = True,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Varlen FlashAttention-2 via PyTorch ATen over ``[tokens, heads, head_dim]`` tensors; pads ``value`` when
    ``v_head_dim`` is narrower than ``head_dim`` and crops the output back."""
    q, k, v, cu_q, cu_k, head_dim, v_head_dim, softmax_scale, window_left = _prepare_varlen_inputs(
        query, key, value, cu_seqlens_q, cu_seqlens_k, scale, sliding_window
    )
    out = _ATenVarlenFlashAttention.apply(
        q, k, v, cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k), softmax_scale, is_causal, window_left
    )
    return out[..., :v_head_dim] if v_head_dim != head_dim else out


def varlen_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    is_causal: bool = True,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Hopper-native FlashAttention-3 varlen when available on SM90, else PyTorch ATen varlen FlashAttention-2."""
    q, k, v, cu_q, cu_k, head_dim, v_head_dim, softmax_scale, window_left = _prepare_varlen_inputs(
        query, key, value, cu_seqlens_q, cu_seqlens_k, scale, sliding_window
    )
    if supports_hopper_fa3_varlen(q.dtype, head_dim):
        fa3_fn, fa3_params = _hopper_fa3_varlen_kernel()
        assert fa3_fn is not None
        extra: dict[str, object] = {}
        if window_left is not None and "window_size" in fa3_params:
            extra["window_size"] = (window_left, 0 if is_causal else -1)
        if flash_attention_deterministic() and "deterministic" in fa3_params:
            extra["deterministic"] = True
        out = fa3_fn(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
            softmax_scale=softmax_scale,
            causal=is_causal,
            **extra,
        )
        if isinstance(out, tuple):
            out = out[0]
        return out[..., :v_head_dim] if v_head_dim != head_dim else out
    out = _ATenVarlenFlashAttention.apply(
        q, k, v, cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k), softmax_scale, is_causal, window_left
    )
    return out[..., :v_head_dim] if v_head_dim != head_dim else out
