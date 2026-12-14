"""Varlen and dense FlashAttention dispatch over ``[tokens, heads, head_dim]`` and ``[batch, seq, heads, head_dim]``
tensors: Hopper SM90 FlashAttention-3 (``flash_attn_interface`` / ``flash_attn_3``) with functional
``torch.library.custom_op`` wrappers for zero-graph-break ``torch.compile`` support, and PyTorch ATen varlen
FlashAttention-2 fallback on non-SM90 CUDA."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.env import qwen3_fa3_dense_enabled, qwen3_fa3_enabled

ATEN_FLASH_MAX_HEAD_DIM = 256
FA3_MAX_HEAD_DIM = 256
_ATEN_FLASH_DTYPES = (torch.float16, torch.bfloat16)
_FA3_MODULES = ("flash_attn_interface", "flash_attn_3")
_FA3_CAPABILITY = (9, 0)


class _FA3VarlenEntry(NamedTuple):
    func: Callable
    params: frozenset[str]


class _FA3CustomOpEntry(NamedTuple):
    fwd: Callable
    bwd: Callable
    fwd_causal_kw: str
    bwd_causal_kw: str
    bwd_has_deterministic: bool


def _callable_params(fn: Callable) -> frozenset[str]:
    target = getattr(fn, "_init_fn", fn)
    try:
        return frozenset(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return frozenset()


@functools.lru_cache(maxsize=1)
def _resolve_fa3_module():
    for module_name in _FA3_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if module is not None:
            return module
    return None


@functools.lru_cache(maxsize=1)
def _resolve_fa3_varlen_func() -> _FA3VarlenEntry | None:
    module = _resolve_fa3_module()
    if module is None:
        return None
    func = getattr(module, "flash_attn_varlen_func", None)
    if func is None or not callable(func):
        return None
    return _FA3VarlenEntry(func=func, params=_callable_params(func))


@functools.lru_cache(maxsize=1)
def _resolve_fa3_ops() -> _FA3CustomOpEntry | None:
    module = _resolve_fa3_module()
    if module is None:
        return None
    fwd = getattr(module, "_flash_attn_forward", None)
    bwd = getattr(module, "_flash_attn_backward", None)
    if fwd is None or bwd is None or not callable(fwd) or not callable(bwd):
        return None
    fwd_params = _callable_params(fwd)
    bwd_params = _callable_params(bwd)
    fwd_causal_kw = "causal" if "causal" in fwd_params else ("is_causal" if "is_causal" in fwd_params else "")
    bwd_causal_kw = "is_causal" if "is_causal" in bwd_params else ("causal" if "causal" in bwd_params else "")
    required_fwd = {
        "softmax_scale",
        "window_size_left",
        "window_size_right",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "max_seqlen_q",
        "max_seqlen_k",
    }
    required_bwd = {
        "dq",
        "dk",
        "dv",
        "softmax_scale",
        "window_size_left",
        "window_size_right",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "max_seqlen_q",
        "max_seqlen_k",
    }
    if not (fwd_causal_kw and bwd_causal_kw and required_fwd <= fwd_params and required_bwd <= bwd_params):
        return None
    return _FA3CustomOpEntry(
        fwd=fwd,
        bwd=bwd,
        fwd_causal_kw=fwd_causal_kw,
        bwd_causal_kw=bwd_causal_kw,
        bwd_has_deterministic="deterministic" in bwd_params,
    )


def clear_fa3_cache() -> None:
    """Clear cached FA3 module and kernel probes (for tests swapping mocked FA3 modules)."""
    _resolve_fa3_module.cache_clear()
    _resolve_fa3_varlen_func.cache_clear()
    _resolve_fa3_ops.cache_clear()


def _is_hopper_cuda_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return tuple(torch.cuda.get_device_capability(device)) == _FA3_CAPABILITY


def supports_fa3_varlen_attention(dtype: torch.dtype, head_dim: int, *, device: torch.device | None = None) -> bool:
    """Whether Hopper SM90 FlashAttention-3 varlen (``flash_attn_varlen_func``) can serve ``dtype`` at ``head_dim``."""
    return (
        qwen3_fa3_enabled()
        and _is_hopper_cuda_device(device)
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= FA3_MAX_HEAD_DIM
        and _resolve_fa3_varlen_func() is not None
    )


def supports_fa3_custom_op(
    dtype: torch.dtype, head_dim: int, *, device: torch.device | None = None, dense: bool = False
) -> bool:
    """Check the Hopper custom operators and, for a dense call, its separate opt-in."""
    return (
        (not dense or qwen3_fa3_dense_enabled())
        and qwen3_fa3_enabled()
        and _is_hopper_cuda_device(device)
        and dtype in _ATEN_FLASH_DTYPES
        and 0 < head_dim <= FA3_MAX_HEAD_DIM
        and _resolve_fa3_ops() is not None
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


def supports_varlen_flash_attention(dtype: torch.dtype, head_dim: int, *, device: torch.device | None = None) -> bool:
    """Whether either Hopper SM90 FlashAttention-3 or ATen varlen FlashAttention-2 can serve ``dtype`` at
    ``head_dim``."""
    return supports_fa3_varlen_attention(dtype, head_dim, device=device) or supports_aten_varlen_flash_attention(
        dtype, head_dim
    )


def _window_bounds(sliding_window: int | None, is_causal: bool) -> tuple[int, int]:
    if sliding_window is None:
        return -1, -1
    left = int(sliding_window) - 1
    right = 0 if is_causal else left
    return left, right


def _require_fa3_ops() -> _FA3CustomOpEntry:
    ops = _resolve_fa3_ops()
    if ops is None:
        raise RuntimeError(
            "Hopper FlashAttention-3 custom ops (_flash_attn_forward/_flash_attn_backward) are unavailable."
        )
    return ops


@torch.library.custom_op("halo::fa3_dense_fwd", mutates_args=())
def _halo_fa3_dense_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del deterministic
    ops = _require_fa3_ops()
    out, softmax_lse, *_ = ops.fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        softmax_scale=softmax_scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        **{ops.fwd_causal_kw: is_causal},
    )
    return out.contiguous(), softmax_lse.contiguous()


@_halo_fa3_dense_fwd.register_fake
def _halo_fa3_dense_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, softmax_scale, is_causal, window_size_left, window_size_right, deterministic
    batch_size, seqlen_q, num_heads, _ = q.shape
    out = torch.empty((batch_size, seqlen_q, num_heads, v.shape[-1]), dtype=q.dtype, device=q.device)
    softmax_lse = torch.empty((batch_size, num_heads, seqlen_q), dtype=torch.float32, device=q.device)
    return out, softmax_lse


@torch.library.custom_op("halo::fa3_dense_bwd", mutates_args=())
def _halo_fa3_dense_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ops = _require_fa3_ops()
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    dq = torch.empty_like(q_c, memory_format=torch.contiguous_format)
    dk = torch.empty_like(k_c, memory_format=torch.contiguous_format)
    dv = torch.empty_like(v_c, memory_format=torch.contiguous_format)
    bwd_kwargs = {
        "dq": dq,
        "dk": dk,
        "dv": dv,
        "softmax_scale": softmax_scale,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        ops.bwd_causal_kw: is_causal,
    }
    if ops.bwd_has_deterministic:
        bwd_kwargs["deterministic"] = deterministic
    ops.bwd(dout.contiguous(), q_c, k_c, v_c, out.contiguous(), softmax_lse.contiguous(), **bwd_kwargs)
    return dq, dk, dv


@_halo_fa3_dense_bwd.register_fake
def _halo_fa3_dense_bwd_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dout, out, softmax_lse, softmax_scale, is_causal, window_size_left, window_size_right, deterministic
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _halo_fa3_dense_setup_context(ctx, inputs, output) -> None:
    q, k, v, softmax_scale, is_causal, window_size_left, window_size_right, deterministic = inputs
    out, softmax_lse = output
    ctx.save_for_backward(q, k, v, out, softmax_lse)
    ctx.softmax_scale = softmax_scale
    ctx.is_causal = is_causal
    ctx.window_size_left = window_size_left
    ctx.window_size_right = window_size_right
    ctx.deterministic = deterministic


def _halo_fa3_dense_autograd_bwd(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor):
    q, k, v, out, softmax_lse = ctx.saved_tensors
    dq, dk, dv = _halo_fa3_dense_bwd(
        grad_out,
        q,
        k,
        v,
        out,
        softmax_lse,
        ctx.softmax_scale,
        ctx.is_causal,
        ctx.window_size_left,
        ctx.window_size_right,
        ctx.deterministic,
    )
    return dq, dk, dv, None, None, None, None, None


_halo_fa3_dense_fwd.register_autograd(_halo_fa3_dense_autograd_bwd, setup_context=_halo_fa3_dense_setup_context)


@torch.library.custom_op("halo::fa3_varlen_fwd", mutates_args=())
def _halo_fa3_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del deterministic
    ops = _require_fa3_ops()
    out, softmax_lse, *_ = ops.fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cu_seqlens_q=cu_seqlens_q.contiguous(),
        cu_seqlens_k=cu_seqlens_k.contiguous(),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        **{ops.fwd_causal_kw: is_causal},
    )
    return out.contiguous(), softmax_lse.contiguous()


@_halo_fa3_varlen_fwd.register_fake
def _halo_fa3_varlen_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        k,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        deterministic,
    )
    total_q, num_heads, _ = q.shape
    out = torch.empty((total_q, num_heads, v.shape[-1]), dtype=q.dtype, device=q.device)
    softmax_lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
    return out, softmax_lse


@torch.library.custom_op("halo::fa3_varlen_bwd", mutates_args=())
def _halo_fa3_varlen_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ops = _require_fa3_ops()
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    dq = torch.empty_like(q_c, memory_format=torch.contiguous_format)
    dk = torch.empty_like(k_c, memory_format=torch.contiguous_format)
    dv = torch.empty_like(v_c, memory_format=torch.contiguous_format)
    bwd_kwargs = {
        "cu_seqlens_q": cu_seqlens_q.contiguous(),
        "cu_seqlens_k": cu_seqlens_k.contiguous(),
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "dq": dq,
        "dk": dk,
        "dv": dv,
        "softmax_scale": softmax_scale,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        ops.bwd_causal_kw: is_causal,
    }
    if ops.bwd_has_deterministic:
        bwd_kwargs["deterministic"] = deterministic
    ops.bwd(dout.contiguous(), q_c, k_c, v_c, out.contiguous(), softmax_lse.contiguous(), **bwd_kwargs)
    return dq, dk, dv


@_halo_fa3_varlen_bwd.register_fake
def _halo_fa3_varlen_bwd_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        dout,
        out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        deterministic,
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _halo_fa3_varlen_setup_context(ctx, inputs, output) -> None:
    (
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        deterministic,
    ) = inputs
    out, softmax_lse = output
    ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k)
    ctx.max_seqlen_q = max_seqlen_q
    ctx.max_seqlen_k = max_seqlen_k
    ctx.softmax_scale = softmax_scale
    ctx.is_causal = is_causal
    ctx.window_size_left = window_size_left
    ctx.window_size_right = window_size_right
    ctx.deterministic = deterministic


def _halo_fa3_varlen_autograd_bwd(ctx, grad_out: torch.Tensor, _grad_lse: torch.Tensor):
    q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
    dq, dk, dv = _halo_fa3_varlen_bwd(
        grad_out,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_k,
        ctx.max_seqlen_q,
        ctx.max_seqlen_k,
        ctx.softmax_scale,
        ctx.is_causal,
        ctx.window_size_left,
        ctx.window_size_right,
        ctx.deterministic,
    )
    return dq, dk, dv, None, None, None, None, None, None, None, None, None


_halo_fa3_varlen_fwd.register_autograd(_halo_fa3_varlen_autograd_bwd, setup_context=_halo_fa3_varlen_setup_context)


def fa3_dense_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = True,
    sliding_window: int | None = None,
    deterministic: bool,
) -> torch.Tensor:
    """Dense ``[batch, seq, heads, head_dim]`` FlashAttention-3 through functional ``halo::fa3_dense_fwd`` custom op."""
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    window_left, window_right = _window_bounds(sliding_window, is_causal)
    out, _ = _halo_fa3_dense_fwd(q, k, v, softmax_scale, is_causal, window_left, window_right, deterministic)
    return out[..., :v_head_dim] if v_head_dim != head_dim else out


def fa3_varlen_attention_op(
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
    deterministic: bool,
) -> torch.Tensor:
    """Varlen ``[tokens, heads, head_dim]`` FlashAttention-3 through functional ``halo::fa3_varlen_fwd`` custom op."""
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    window_left, window_right = _window_bounds(sliding_window, is_causal)
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
    cu_k = (
        cu_q
        if cu_seqlens_k is cu_seqlens_q
        else (cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32))
    )
    out, _ = _halo_fa3_varlen_fwd(
        q,
        k,
        v,
        cu_q.contiguous(),
        cu_k.contiguous(),
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        is_causal,
        window_left,
        window_right,
        deterministic,
    )
    return out[..., :v_head_dim] if v_head_dim != head_dim else out


def _fa3_varlen_value(value: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Keep the V slice of a packed projection when FA3 can read each head directly."""
    if value.shape[-1] != head_dim:
        return F.pad(value, (0, head_dim - value.shape[-1])).contiguous()
    if value.is_contiguous() or torch.compiler.is_compiling():
        return value.contiguous()
    # FA3 forward and backward take the token stride in elements. Keep every row and head 16-byte aligned.
    row, head, lane = value.stride()
    if (
        lane == 1
        and head == head_dim
        and row >= value.shape[-2] * head
        and head * value.element_size() % 16 == 0
        and row * value.element_size() % 16 == 0
        and value.data_ptr() % 16 == 0
    ):
        return value
    return value.contiguous()


def _fa3_varlen_flash_attention(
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
    deterministic: bool,
) -> torch.Tensor | None:
    entry = _resolve_fa3_varlen_func()
    if entry is None:
        return None
    if sliding_window is not None and "window_size" not in entry.params:
        return None
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = _fa3_varlen_value(value, head_dim)
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
    cu_k = (
        cu_q
        if cu_seqlens_k is cu_seqlens_q
        else (cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32))
    )
    kwargs: dict[str, object] = {
        "softmax_scale": softmax_scale,
        "causal": is_causal,
    }
    if "window_size" in entry.params:
        kwargs["window_size"] = _window_bounds(sliding_window, is_causal)
    if "deterministic" in entry.params:
        kwargs["deterministic"] = deterministic
    out = entry.func(
        q,
        k,
        v,
        cu_q.contiguous(),
        cu_k.contiguous(),
        int(max_seqlen_q),
        int(max_seqlen_k),
        **kwargs,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out[..., :v_head_dim] if v_head_dim != head_dim else out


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
    """Varlen FlashAttention-2 over ``[tokens, heads, head_dim]`` tensors; pads ``value`` when ``v_head_dim`` is
    narrower than ``head_dim`` and crops the output back."""
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    q = query.contiguous()
    k = key.contiguous()
    v = F.pad(value, (0, head_dim - v_head_dim)).contiguous() if v_head_dim != head_dim else value.contiguous()
    softmax_scale = (head_dim**-0.5) if scale is None else float(scale)
    window_left = (int(sliding_window) - 1) if sliding_window is not None else None
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
    cu_k = (
        cu_q
        if cu_seqlens_k is cu_seqlens_q
        else (cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32))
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
    deterministic: bool,
) -> torch.Tensor:
    """Varlen FlashAttention over ``[tokens, heads, head_dim]`` tensors: prefers Hopper SM90 FlashAttention-3
    (``flash_attn_interface.flash_attn_varlen_func``) when available and falls back to ATen FlashAttention-2."""
    if supports_fa3_varlen_attention(query.dtype, query.shape[-1], device=query.device):
        out = _fa3_varlen_flash_attention(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            scale=scale,
            is_causal=is_causal,
            sliding_window=sliding_window,
            deterministic=deterministic,
        )
        if out is not None:
            return out
    return aten_varlen_flash_attention(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        is_causal=is_causal,
        sliding_window=sliding_window,
    )
