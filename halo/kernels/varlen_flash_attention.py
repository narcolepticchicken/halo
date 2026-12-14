"""Varlen and dense FlashAttention forward and backward over ``[tokens, heads, head_dim]`` and ``[B, S, heads, head_dim]``
tensors, with GQA, causal or sliding-window masking, MLA value-width padding, Hopper (SM90) FlashAttention-3 dispatch
when installed, and PyTorch ATen FlashAttention-2 fallback."""

from __future__ import annotations

import functools
import importlib
import inspect
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.env import mistral_fa3_enabled

ATEN_FLASH_MAX_HEAD_DIM = 256
_ATEN_FLASH_DTYPES = (torch.float16, torch.bfloat16)
_HOPPER_CAPABILITY = (9, 0)
_FA3_MODULES = ("flash_attn_interface", "flash_attn_3")
_FLASH_DETERMINISTIC_ENV = "FLASH_ATTENTION_DETERMINISTIC"


@functools.cache
def _resolve_fa3_kernel(varlen: bool) -> tuple[Callable | None, frozenset[str]]:
    """Resolve Hopper FlashAttention-3 entry point in transformers' dispatch order (``flash_attn_interface`` first)."""
    fn_name = "flash_attn_varlen_func" if varlen else "flash_attn_func"
    for module_name in _FA3_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        fn = getattr(module, fn_name, None)
        if callable(fn):
            try:
                params = frozenset(inspect.signature(fn).parameters)
            except (TypeError, ValueError):
                params = frozenset()
            return fn, params
    return None, frozenset()


def _is_hopper_cuda_device(device: torch.device | None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    try:
        cap = torch.cuda.get_device_capability(device) if device is not None else torch.cuda.get_device_capability()
    except Exception:
        return False
    return cap == _HOPPER_CAPABILITY


def supports_hopper_fa3_attention(
    dtype: torch.dtype,
    head_dim: int,
    device: torch.device | None = None,
    *,
    varlen: bool = True,
    sliding_window: int | None = None,
) -> bool:
    """Whether pre-installed Hopper SM90 FlashAttention-3 can serve ``dtype`` at ``head_dim`` on ``device``."""
    if not (
        mistral_fa3_enabled()
        and _is_hopper_cuda_device(device)
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= ATEN_FLASH_MAX_HEAD_DIM
        and head_dim % 8 == 0
    ):
        return False
    fn, params = _resolve_fa3_kernel(varlen)
    if fn is None:
        return False
    return sliding_window is None or "window_size" in params


def _fa3_call_kwargs(
    params: frozenset[str],
    *,
    softmax_scale: float,
    is_causal: bool,
    sliding_window: int | None,
    max_seqlen_k: int,
) -> dict:
    kwargs: dict = {
        "softmax_scale": softmax_scale,
        "causal": is_causal,
    }
    if sliding_window is not None and max_seqlen_k > int(sliding_window):
        window_left = int(sliding_window) - 1
        kwargs["window_size"] = (window_left, 0 if is_causal else window_left)
    if "deterministic" in params:
        kwargs["deterministic"] = os.environ.get(_FLASH_DETERMINISTIC_ENV, "0") == "1"
    return kwargs


def supports_aten_varlen_flash_attention(dtype: torch.dtype, head_dim: int) -> bool:
    """Whether Hopper FA3 or PyTorch's built-in C++ varlen FlashAttention-2 kernel can serve ``dtype`` at ``head_dim``
    on CUDA."""
    if supports_hopper_fa3_attention(dtype, head_dim, varlen=True):
        return True
    return (
        torch.cuda.is_available()
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= ATEN_FLASH_MAX_HEAD_DIM
        and hasattr(torch.ops.aten, "_flash_attention_forward")
        and hasattr(torch.ops.aten, "_flash_attention_backward")
    )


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
    """Varlen FlashAttention over ``[tokens, heads, head_dim]`` tensors: dispatches to Hopper SM90 FlashAttention-3
    when installed and falls back to PyTorch ATen FlashAttention-2 elsewhere. Pads ``value`` when ``v_head_dim`` is
    narrower than ``head_dim`` (MLA) and crops the output back."""
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    max_q = int(max_seqlen_q)
    max_k = int(max_seqlen_k)
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
    cu_k = cu_q if cu_seqlens_k is cu_seqlens_q else (
        cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)
    )
    if supports_hopper_fa3_attention(q.dtype, head_dim, q.device, varlen=True, sliding_window=sliding_window):
        fa3_fn, params = _resolve_fa3_kernel(True)
        assert fa3_fn is not None
        fa3_kwargs = _fa3_call_kwargs(
            params,
            softmax_scale=softmax_scale,
            is_causal=is_causal,
            sliding_window=sliding_window,
            max_seqlen_k=max_k,
        )
        out = fa3_fn(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k, **fa3_kwargs)
        out = out[0] if isinstance(out, tuple) else out
    else:
        window_left = (int(sliding_window) - 1) if sliding_window is not None else None
        out = _ATenVarlenFlashAttention.apply(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale, is_causal, window_left)
    return out[..., :v_head_dim] if v_head_dim != head_dim else out


def hopper_fa3_dense_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = True,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Dense Hopper SM90 FlashAttention-3 over ``[B, S, heads, head_dim]`` tensors (single unmasked documents without
    ``[B, S, H, D] <-> [B, H, S, D]`` transposes). Pads ``value`` when ``v_head_dim`` < ``head_dim`` and crops back."""
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    fa3_fn, params = _resolve_fa3_kernel(False)
    if fa3_fn is None:
        raise RuntimeError("hopper_fa3_dense_attention called without an installed FlashAttention-3 kernel")
    fa3_kwargs = _fa3_call_kwargs(
        params,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        sliding_window=sliding_window,
        max_seqlen_k=int(k.shape[1]),
    )
    out = fa3_fn(q, k, v, **fa3_kwargs)
    out = out[0] if isinstance(out, tuple) else out
    return out[..., :v_head_dim] if v_head_dim != head_dim else out
