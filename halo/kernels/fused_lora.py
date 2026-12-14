"""Frozen-base PEFT LoRA linear projection with in-place ``addmm_`` epilogue and rank-first backward.

Eliminates materialization of full ``[T, N]`` LoRA ``delta``, ``delta * scaling``, and ``d_delta`` intermediates as well
as the ``[T, H]`` ``dx_lora`` buffer, using pure cuBLAS/ATen ``mm`` and ``addmm_`` with zero JIT compile overhead.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from halo.env import mistral_fused_lora_enabled

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MULTI_RESERVE_BYTES = 8 * 1024**3


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_full_backward_hooks", None)
        or getattr(module, "_full_backward_pre_hooks", None)
    )


def extract_fused_lora_params(
    module: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(W_base, W_A, W_B, scaling)`` when ``module`` is a plain frozen-base vanilla PEFT ``LoraLinear``
    eligible for the fused ``addmm_`` epilogue, else ``None``."""
    if not mistral_fused_lora_enabled() or x.ndim < 2 or x.numel() == 0:
        return None
    base_layer = getattr(module, "base_layer", None)
    if type(base_layer) is not nn.Linear or base_layer.bias is not None:
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    if getattr(module, "fan_in_fan_out", False):
        return None
    active_adapters = getattr(module, "active_adapters", None)
    if not active_adapters or len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    scaling_map = getattr(module, "scaling", None)
    dropout_map = getattr(module, "lora_dropout", None)
    if (
        lora_a_map is None
        or lora_b_map is None
        or scaling_map is None
        or dropout_map is None
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or adapter not in scaling_map
        or adapter not in dropout_map
    ):
        return None
    if adapter in (getattr(module, "lora_variant", None) or ()):
        return None
    if (getattr(module, "use_dora", None) or {}).get(adapter, False):
        return None
    if (getattr(module, "lora_magnitude_vector", None) or {}).get(adapter) is not None:
        return None
    if (getattr(module, "lora_bias", None) or {}).get(adapter, False):
        return None

    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if type(lora_a) is not nn.Linear or lora_a.bias is not None:
        return None
    if type(lora_b) is not nn.Linear or lora_b.bias is not None:
        return None
    if (
        _has_module_hooks(module)
        or _has_module_hooks(base_layer)
        or _has_module_hooks(lora_a)
        or _has_module_hooks(lora_b)
    ):
        return None

    dropout = dropout_map[adapter]
    if not (
        isinstance(dropout, nn.Identity)
        or (isinstance(dropout, nn.Dropout) and (dropout.p == 0.0 or not dropout.training))
    ):
        return None

    w = base_layer.weight
    a = lora_a.weight
    b = lora_b.weight
    if w.requires_grad:
        return None
    if type(w.data) is not torch.Tensor or type(a.data) is not torch.Tensor or type(b.data) is not torch.Tensor:
        return None
    if w.dtype not in _SUPPORTED_DTYPES or x.dtype != w.dtype or a.dtype != w.dtype or b.dtype != w.dtype:
        return None
    if x.device != w.device or a.device != w.device or b.device != w.device:
        return None
    device_type = x.device.type
    if torch.is_autocast_enabled(device_type) and w.dtype != torch.get_autocast_dtype(device_type):
        return None

    return w, a, b, float(scaling_map[adapter])


class _FusedLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_base: torch.Tensor,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        h = torch.mm(x_2d, weight_a.t())
        out = torch.mm(x_2d, weight_base.t())
        if scaling != 0.0:
            out.addmm_(h, weight_b.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, h, weight_base, weight_a, weight_b)
        ctx.orig_shape = orig_shape
        ctx.scaling = scaling
        return out.view(*orig_shape[:-1], weight_base.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, weight_base, weight_a, weight_b = ctx.saved_tensors
        need_x, _need_base, need_a, need_b = ctx.needs_input_grad[:4]
        scaling = ctx.scaling
        dy = grad_out.reshape(-1, weight_base.shape[0])

        gh = None
        if (need_a or need_x) and scaling != 0.0:
            gh = torch.mm(dy, weight_b)
            if scaling != 1.0:
                gh.mul_(scaling)

        grad_x = None
        if need_x:
            dx = torch.mm(dy, weight_base)
            if gh is not None:
                dx.addmm_(gh, weight_a, beta=1.0, alpha=1.0)
            grad_x = dx.view(ctx.orig_shape)

        grad_a = None
        if need_a:
            grad_a = torch.mm(gh.t(), x_2d) if gh is not None else torch.zeros_like(weight_a)

        grad_b = None
        if need_b:
            if scaling != 0.0:
                grad_b = torch.mm(dy.t(), h)
                if scaling != 1.0:
                    grad_b.mul_(scaling)
            else:
                grad_b = torch.zeros_like(weight_b)

        return grad_x, None, grad_a, grad_b, None


def fused_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``module(x)`` using the in-place ``addmm_`` LoRA epilogue when ``module`` is an eligible frozen-base PEFT
    ``LoraLinear``; falls back to ``module(x)`` for plain ``nn.Linear``, disabled/merged adapters, dropout, hooks,
    DTensors, quantized weights, or LoRA variants."""
    params = extract_fused_lora_params(module, x)
    if params is None:
        return module(x)
    w, a, b, scaling = params
    if not torch.is_grad_enabled():
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        h = torch.mm(x_2d, a.t())
        out = torch.mm(x_2d, w.t())
        if scaling != 0.0:
            out.addmm_(h, b.t(), beta=1.0, alpha=scaling)
        return out.view(*orig_shape[:-1], w.shape[0])
    return _FusedLoraLinearFn.apply(x, w, a, b, scaling)


@dataclass
class _MultiLoraCache:
    key: tuple
    declined: bool
    w_aug: torch.Tensor | None = None
    w_cat_data: torch.Tensor | None = None
    a_dst_slices: tuple[torch.Tensor, ...] = ()
    a_versions: list[int] | None = None
    n_total: int = 0
    r_total: int = 0
    n_splits: tuple[int, ...] = ()
    r_splits: tuple[int, ...] = ()


_MULTI_LORA_CACHE: weakref.WeakKeyDictionary[nn.Module, _MultiLoraCache] = weakref.WeakKeyDictionary()


def _get_multi_lora_cache(
    anchor: nn.Module,
    params: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]],
    x: torch.Tensor,
) -> _MultiLoraCache | None:
    in_features = params[0][0].shape[1]
    dtype = params[0][0].dtype
    device = params[0][0].device
    for w, a, b, _ in params:
        if w.shape[1] != in_features or w.dtype != dtype or w.device != device:
            return None
        if a.dtype != dtype or b.dtype != dtype or a.device != device or b.device != device:
            return None

    key = (
        tuple((id(w), id(a), id(b), w.shape[0], a.shape[0], w._version) for w, a, b, _ in params),
        in_features,
        dtype,
        device,
    )
    cached = _MULTI_LORA_CACHE.get(anchor)
    if cached is not None and cached.key == key:
        return None if cached.declined else cached

    n_splits = tuple(int(w.shape[0]) for w, _, _, _ in params)
    r_splits = tuple(int(a.shape[0]) for _, a, _, _ in params)
    n_total = sum(n_splits)
    r_total = sum(r_splits)

    if device.type == "cuda":
        # Guard against OOM on smaller GPUs or tight memory budgets: skip packing if headroom is narrow.
        needed_bytes = (n_total + r_total) * in_features * params[0][0].element_size()
        free_driver, _ = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        if free_driver + int(cached_free * 0.9) < needed_bytes + _MULTI_RESERVE_BYTES:
            _MULTI_LORA_CACHE[anchor] = _MultiLoraCache(key=key, declined=True)
            return None

    w_aug = torch.empty((n_total + r_total, in_features), dtype=dtype, device=device)
    with torch.no_grad():
        offset = 0
        for (w, _, _, _), n_i in zip(params, n_splits, strict=True):
            w_aug.data[offset : offset + n_i].copy_(w.detach())
            offset += n_i
        a_slices: list[torch.Tensor] = []
        a_versions: list[int] = []
        r_offset = n_total
        for (_, a, _, _), r_i in zip(params, r_splits, strict=True):
            dst = w_aug.data[r_offset : r_offset + r_i]
            dst.copy_(a.detach())
            a_slices.append(dst)
            a_versions.append(a._version)
            r_offset += r_i

    entry = _MultiLoraCache(
        key=key,
        declined=False,
        w_aug=w_aug,
        w_cat_data=w_aug.data[:n_total],
        a_dst_slices=tuple(a_slices),
        a_versions=a_versions,
        n_total=n_total,
        r_total=r_total,
        n_splits=n_splits,
        r_splits=r_splits,
    )
    _MULTI_LORA_CACHE[anchor] = entry
    return entry


class _FusedLoraMultiLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_aug_data: torch.Tensor,
        w_cat_data: torch.Tensor,
        a_dst_slices: tuple[torch.Tensor, ...],
        a_versions: list[int],
        n_splits: tuple[int, ...],
        r_splits: tuple[int, ...],
        scalings: tuple[float, ...],
        *ab_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        n_mods = len(n_splits)
        n_total = sum(n_splits)

        with torch.no_grad():
            for i, dst in enumerate(a_dst_slices):
                a_i = ab_flat[2 * i]
                ver = a_i._version
                if ver != a_versions[i]:
                    dst.copy_(a_i.detach())
                    a_versions[i] = ver

        aug_out = torch.mm(x_2d, w_aug_data.t())
        base_cat = aug_out[:, :n_total]
        h_cat = aug_out[:, n_total:]

        n_offset = 0
        r_offset = 0
        outputs: list[torch.Tensor] = []
        for i in range(n_mods):
            n_i = n_splits[i]
            r_i = r_splits[i]
            out_i = base_cat[:, n_offset : n_offset + n_i]
            h_i = h_cat[:, r_offset : r_offset + r_i]
            scaling_i = scalings[i]
            if scaling_i != 0.0:
                b_i = ab_flat[2 * i + 1]
                out_i.addmm_(h_i, b_i.t(), beta=1.0, alpha=scaling_i)
            outputs.append(out_i.reshape(*orig_shape[:-1], n_i))
            n_offset += n_i
            r_offset += r_i

        ctx.save_for_backward(x_2d, h_cat, *ab_flat)
        ctx.w_cat_data = w_cat_data
        ctx.n_splits = n_splits
        ctx.r_splits = r_splits
        ctx.scalings = scalings
        ctx.orig_shape = orig_shape
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d = saved[0]
        h_cat = saved[1]
        ab_flat = saved[2:]
        n_splits = ctx.n_splits
        r_splits = ctx.r_splits
        scalings = ctx.scalings
        n_mods = len(n_splits)

        need_x = ctx.needs_input_grad[0]
        ab_needs = ctx.needs_input_grad[8:]

        dy_parts = [g.reshape(-1, n_i) for g, n_i in zip(grad_outs, n_splits, strict=True)]
        dy_cat = torch.cat(dy_parts, dim=1) if n_mods > 1 else dy_parts[0]

        any_need_a = any(ab_needs[2 * i] for i in range(n_mods))
        need_gh = need_x or any_need_a

        gh_parts: list[torch.Tensor] = []
        a_parts: list[torch.Tensor] = []
        has_nonzero_gh = False
        if need_gh:
            for i in range(n_mods):
                a_i = ab_flat[2 * i]
                b_i = ab_flat[2 * i + 1]
                scaling_i = scalings[i]
                a_parts.append(a_i)
                if (need_x or ab_needs[2 * i]) and scaling_i != 0.0:
                    gh_i = torch.mm(dy_parts[i], b_i)
                    if scaling_i != 1.0:
                        gh_i.mul_(scaling_i)
                    has_nonzero_gh = True
                else:
                    gh_i = dy_parts[i].new_zeros((x_2d.shape[0], r_splits[i]))
                gh_parts.append(gh_i)
            gh_cat = torch.cat(gh_parts, dim=1) if n_mods > 1 else gh_parts[0]
        else:
            gh_cat = None

        grad_x = None
        if need_x:
            dx = torch.mm(dy_cat, ctx.w_cat_data)
            if has_nonzero_gh and gh_cat is not None:
                a_cat = torch.cat(a_parts, dim=0) if n_mods > 1 else a_parts[0]
                dx.addmm_(gh_cat, a_cat, beta=1.0, alpha=1.0)
            grad_x = dx.view(ctx.orig_shape)

        grad_a_parts: tuple[torch.Tensor, ...] | None = None
        if any_need_a and gh_cat is not None:
            if has_nonzero_gh:
                grad_a_cat = torch.mm(gh_cat.t(), x_2d)
                grad_a_parts = grad_a_cat.split(r_splits, dim=0)
            else:
                grad_a_parts = tuple(torch.zeros_like(ab_flat[2 * i]) for i in range(n_mods))

        ab_grads: list[torch.Tensor | None] = []
        r_offset = 0
        for i in range(n_mods):
            r_i = r_splits[i]
            ab_grads.append(grad_a_parts[i] if (ab_needs[2 * i] and grad_a_parts is not None) else None)
            if ab_needs[2 * i + 1]:
                scaling_i = scalings[i]
                if scaling_i != 0.0:
                    h_i = h_cat[:, r_offset : r_offset + r_i]
                    gb = torch.mm(dy_parts[i].t(), h_i)
                    if scaling_i != 1.0:
                        gb.mul_(scaling_i)
                    ab_grads.append(gb)
                else:
                    ab_grads.append(torch.zeros_like(ab_flat[2 * i + 1]))
            else:
                ab_grads.append(None)
            r_offset += r_i

        return (grad_x, None, None, None, None, None, None, None, *ab_grads)


def fused_lora_linear_multi(modules: Sequence[nn.Module], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Run multiple frozen-base PEFT ``LoraLinear`` projections sharing ``x`` with one augmented GEMM for ``[W; A]``."""
    if len(modules) < 2:
        return tuple(fused_lora_linear(m, x) for m in modules)
    extracted: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
    for mod in modules:
        params = extract_fused_lora_params(mod, x)
        if params is None:
            return tuple(fused_lora_linear(m, x) for m in modules)
        extracted.append(params)

    cache = _get_multi_lora_cache(modules[0], extracted, x)
    if cache is None:
        return tuple(fused_lora_linear(m, x) for m in modules)
    assert cache.w_aug is not None and cache.w_cat_data is not None and cache.a_versions is not None

    scalings = tuple(s for _, _, _, s in extracted)
    if not torch.is_grad_enabled():
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        for i, ((_, a_i, _, _), dst) in enumerate(zip(extracted, cache.a_dst_slices, strict=True)):
            ver = a_i._version
            if ver != cache.a_versions[i]:
                dst.copy_(a_i.detach())
                cache.a_versions[i] = ver
        aug_out = torch.mm(x_2d, cache.w_aug.data.t())
        base_cat = aug_out[:, : cache.n_total]
        h_cat = aug_out[:, cache.n_total :]
        n_offset = 0
        r_offset = 0
        outs: list[torch.Tensor] = []
        for (_, _, b_i, scaling_i), n_i, r_i in zip(extracted, cache.n_splits, cache.r_splits, strict=True):
            out_i = base_cat[:, n_offset : n_offset + n_i]
            h_i = h_cat[:, r_offset : r_offset + r_i]
            if scaling_i != 0.0:
                out_i.addmm_(h_i, b_i.t(), beta=1.0, alpha=scaling_i)
            outs.append(out_i.reshape(*orig_shape[:-1], n_i))
            n_offset += n_i
            r_offset += r_i
        return tuple(outs)

    ab_flat: list[torch.Tensor] = []
    for _, a_i, b_i, _ in extracted:
        ab_flat.append(a_i)
        ab_flat.append(b_i)
    return _FusedLoraMultiLinearFn.apply(
        x,
        cache.w_aug.data,
        cache.w_cat_data,
        cache.a_dst_slices,
        cache.a_versions,
        cache.n_splits,
        cache.r_splits,
        scalings,
        *ab_flat,
    )
