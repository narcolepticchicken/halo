"""Single-device frozen linear packs for Inkling 2 Mini attention and message gates."""

from __future__ import annotations

import functools
import inspect
from contextvars import ContextVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    frozen_fp8_linear,
    quantize_linear_weight_fp8,
    supports_frozen_fp8_linear,
)

_QUERY_PROJECTIONS = 3  # Q, relative position, and output gate all read hidden_states; sink stays separate for %16 FP8 alignment.

# Only the base linears consume the slices. PEFT runs its own adapters and casts as usual.
_projections: ContextVar[dict[nn.Module, tuple[torch.Tensor, torch.Tensor]] | None] = ContextVar(
    "inkling2_projections", default=None
)


class _FrozenLinear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        active = _projections.get()
        if active is not None and (pair := active.get(self)) is not None and pair[0] is input:
            return pair[1]
        return super().forward(input)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or "forward" in vars(module)
    )


def _frozen_bases(linears: tuple[nn.Module, ...]) -> list[nn.Linear] | None:
    bases = []
    for linear in linears:
        if type(linear) is LoraLinear:
            if linear.merged or linear.lora_variant or _has_hooks(linear):
                return None
            linear = linear.base_layer
        if (
            type(linear) not in (nn.Linear, _FrozenLinear)
            or type(linear.weight) is not nn.Parameter
            or linear.weight.requires_grad
            or linear.weight.is_meta
            or linear.bias is not None
            or _has_hooks(linear)
        ):
            return None
        bases.append(linear)
    return bases


def _attention_linears(attention: nn.Module) -> tuple[nn.Module, ...]:
    return (
        attention.q_proj.linear,
        attention.relative_position_bias.linear,
        attention.o_proj.gate_proj,
        attention.k_proj.linear,
        attention.v_proj.linear,
    )


def _has_projection_hooks(attention: nn.Module) -> bool:
    return any(
        _has_hooks(proj)
        for proj in (
            attention,
            attention.q_proj,
            attention.relative_position_bias,
            attention.o_proj,
            attention.sink_proj,
            attention.k_proj,
            attention.v_proj,
        )
    )


@torch.no_grad()
def pack_inkling2_projections(module: nn.Module, *, attention: bool) -> bool:
    """Give existing frozen parameters disjoint rows of one allocation, keeping all state-dict names."""
    if hasattr(module, "_packed_projection_weight"):
        return True
    if attention:
        if _has_projection_hooks(module):
            return False
        o_proj = getattr(module, "o_proj", None)
        if o_proj is not None and getattr(o_proj, "linear", None) is not None:
            w_o = getattr(o_proj.linear, "weight", None)
            if w_o is not None and w_o.is_cuda and torch.cuda.get_device_capability(w_o.device)[0] >= 12:
                install_fp8_base_linear(o_proj.linear)
        if not getattr(module, "is_sliding", False):
            if getattr(module, "k_proj", None) is not None and getattr(module.k_proj, "linear", None) is not None:
                install_fp8_base_linear(module.k_proj.linear)
            if getattr(module, "v_proj", None) is not None and getattr(module.v_proj, "linear", None) is not None:
                install_fp8_base_linear(module.v_proj.linear)
        linears = _attention_linears(module)
        if not module.is_sliding:
            linears = linears[:_QUERY_PROJECTIONS]
    else:
        linears = (module.forget_gate_proj, module.message_gate_proj)
        if any(type(linear) is not nn.Linear for linear in linears):
            return False
    bases = _frozen_bases(linears)
    if bases is None:
        return False
    weights = [base.weight for base in bases]
    if len({(w.device, w.dtype, w.shape[1]) for w in weights}) != 1 or len(set(weights)) != len(weights):
        return False
    packed = torch.cat(weights)
    widths = tuple(w.shape[0] for w in weights)
    for base, rows in zip(bases, packed.split(widths), strict=True):
        base.weight.set_(rows)
        if attention:
            base.__class__ = _FrozenLinear
    module.register_buffer("_packed_projection_weight", packed, persistent=False)
    module._packed_projection_widths = widths
    return True


def _packed_weight(module: nn.Module, bases: list[nn.Linear]) -> torch.Tensor | None:
    """A device move or a parameter replacement can break the shared storage. Use live linears then."""
    packed = module._packed_projection_weight
    widths = module._packed_projection_widths
    pointer = packed.data_ptr()
    for base, width in zip(bases, widths[: len(bases)], strict=True):
        weight = base.weight
        if (
            weight.data_ptr() != pointer
            or weight.shape != (width, packed.shape[1])
            or weight.dtype != packed.dtype
            or not weight.is_contiguous()
        ):
            return None
        pointer += weight.numel() * weight.element_size()
    return packed if len(bases) == len(widths) else packed[: sum(widths[: len(bases)])]


def packed_message_logits(gate: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Expand both frozen message gates from the same low-rank input."""
    if not hasattr(gate, "_packed_projection_weight"):
        return None
    bases = (gate.forget_gate_proj, gate.message_gate_proj)
    if any(type(base) is not nn.Linear for base in bases):
        return None
    if (plain := _frozen_bases(bases)) is None or (weight := _packed_weight(gate, plain)) is None:
        return None
    return F.linear(x.to(weight.dtype), weight).chunk(2, dim=-1)


def get_precomputed_gate_logits(attention: nn.Module) -> torch.Tensor | None:
    """Return precomputed ``o_proj.gate_proj(hidden_states)`` if safe to fuse with sink scaling."""
    active = _projections.get()
    if active is None or attention is None:
        return None
    o_proj = getattr(attention, "o_proj", None)
    if o_proj is None or _has_hooks(o_proj):
        return None
    gate_proj = getattr(o_proj, "gate_proj", None)
    if type(gate_proj) not in (nn.Linear, _FrozenLinear) or _has_hooks(gate_proj):
        return None
    pair = active.get(gate_proj)
    if pair is None:
        return None
    return pair[1]


def _run_packed_projection(
    module: nn.Module, weight: torch.Tensor, x: torch.Tensor, num_bases: int
) -> torch.Tensor:
    out_dim = sum(module._packed_projection_widths[:num_bases])
    k_dim = weight.shape[1]
    w_slice = weight if num_bases == len(module._packed_projection_widths) else weight[:out_dim]
    if supports_frozen_fp8_linear(x, out_dim, k_dim):
        cache = getattr(module, "_packed_fp8_cache", None)
        if cache is None:
            cache = {}
            module._packed_fp8_cache = cache
        ptr = weight.data_ptr()
        dev = weight.device
        key = (num_bases, ptr, dev)
        entry = cache.get(key)
        if entry is None:
            for stale_key in [k for k in cache if k[1] != ptr or k[2] != dev]:
                del cache[stale_key]
            full_key = (len(module._packed_projection_widths), ptr, dev)
            full_entry = cache.get(full_key)
            if full_entry is not None and num_bases < len(module._packed_projection_widths):
                w_q = full_entry[0][:out_dim]
                w_s = full_entry[1][:, :out_dim]
                wt_q, wt_s = cast_fp8_rows(w_slice.t().contiguous())
                entry = (w_q, w_s, wt_q, wt_s.unsqueeze(0).contiguous())
            else:
                entry = quantize_linear_weight_fp8(w_slice)
            cache[key] = entry
        return frozen_fp8_linear(x, *entry, fallback_weight=w_slice)
    return F.linear(x, w_slice)


def _frozen_fp8_linear_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if self.bias is None and supports_frozen_fp8_linear(input, weight.shape[0], weight.shape[1]):
        cache = getattr(self, "_halo_fp8_cache", None)
        if cache is None:
            cache = {}
            self._halo_fp8_cache = cache
        key = (weight.data_ptr(), weight.device)
        entry = cache.get(key)
        if entry is None:
            entry = quantize_linear_weight_fp8(weight)
            cache.clear()
            cache[key] = entry
        return frozen_fp8_linear(input, *entry, fallback_weight=weight)
    return F.linear(input, weight, self.bias)


def install_fp8_base_linear(linear: nn.Module) -> bool:
    """Route a frozen ``nn.Linear`` (or PEFT ``base_layer``) through rowwise FP8 ``_scaled_mm`` on CUDA SM90+."""
    base = getattr(linear, "base_layer", linear)
    if type(base) is not nn.Linear or base.weight.requires_grad or base.bias is not None:
        return False
    out_features, in_features = base.weight.shape
    if out_features % 16 != 0 or in_features % 16 != 0:
        return False
    base.forward = functools.partial(_frozen_fp8_linear_forward, base)
    return True


def packed_attention_forward(upstream):
    """Pack Q, relative, gate, sink and, on shared sliding inputs, K/V for one uncached decoder call."""
    signature = inspect.signature(upstream)

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if not hasattr(self, "_packed_projection_weight") or "past_key_values" in kwargs:
            return upstream(self, *args, **kwargs)
        params = signature.bind(self, *args, **kwargs).arguments if args else kwargs
        x = params.get("hidden_states")
        if x is None or params.get("cache") is not None or _has_projection_hooks(self):
            return upstream(self, *args, **kwargs)
        key, value = params.get("key_hidden_states"), params.get("value_hidden_states")
        shared = self.is_sliding and (
            ((key is None or key is x) and (value is None or value is x)) or getattr(self, "_shared_loop_input", False)
        )
        linears = _attention_linears(self)
        if not shared:
            linears = linears[:_QUERY_PROJECTIONS]
        bases = _frozen_bases(linears)
        if bases is None or (weight := _packed_weight(self, bases)) is None:
            return upstream(self, *args, **kwargs)
        inputs = (x, x, x)
        if shared:
            inputs += (x if key is None else key, x if value is None else value)
        parts = _run_packed_projection(self, weight, x, len(bases)).split(
            self._packed_projection_widths[: len(bases)], dim=-1
        )
        token = _projections.set({base: (arg, part) for base, arg, part in zip(bases, inputs, parts, strict=True)})
        try:
            return upstream(self, *args, **kwargs)
        finally:
            self.o_proj._pre_gated_storage = None
            _projections.reset(token)

    return forward
