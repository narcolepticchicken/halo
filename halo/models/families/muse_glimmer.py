"""Muse Glimmer load-time patches: fused RMSNorm, Triton centered RMSNorm, fused SiLU GLU, and skip-logits fused CE."""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import pairwise

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag, muse_fp8_projections
from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual,
    centered_rms_norm_residual_and_next,
    muse_scale_softcap_to_fp32,
    muse_silu_mul,
    warm_centered_rms_norm_kernels,
    warm_centered_rms_norm_residual_and_next_kernels,
    warm_centered_rms_norm_residual_kernels,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.liger_cross_entropy import liger_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.lora_dropout import (
    CompactLoRAAFunction,
    add_lora_group,
    bit_packed_lora_dropout,
    scale_lora_grads,
    shared_input_lora_group_a,
    warm_lora_dropout_kernels,
)
from halo.kernels.muse_attention import muse_qk_norm_rope, muse_sigmoid_mul, warm_muse_attention_kernels
from halo.kernels.muse_fp8 import (
    MuseFP8Linear,
    MuseFP8Workspace,
    MuseGatedLoRAFunction,
    pack_muse_fp8_group,
    quantize_muse_rows,
    restore_muse_rows,
    warm_muse_fp8_kernels,
)
from halo.kernels.muse_head_ce import (
    DEFAULT_HEAD_CHUNK_ROWS,
    muse_frozen_head_ce_sum,
    warm_muse_fp8_head_ce_kernels,
    warm_muse_frozen_head_ce_kernels,
)
from halo.models.families.muse_decoder_graph import MUSE_VARLEN_KEYS, uniform_muse_offsets, with_muse_decoder_graph
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.gradient_checkpointing_plan import (
    local_attn_projections,
    local_mlp_projections,
    plan_layers,
    supports_fused_muse_norm,
)
from halo.models.head_transform import HeadTransform, MuseHeadTransform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_patched"
_DIRECT_HEAD_MAX_ROWS = 2048
_CHECKPOINT_HEAD_CHUNK_ROWS = 1024


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused RMSNorm with optional scale weight matching stock ``MuseGlimmerRMSNorm``."""
    weight = self.weight if self.with_scale else None
    if hidden_states.is_cuda and (weight is None or weight.dtype == hidden_states.dtype):
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight=weight, eps=self.eps)
    weight_fp32 = weight.float() if weight is not None else None
    return F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight=weight_fp32, eps=self.eps).type_as(
        hidden_states
    )


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Centered RMSNorm via Triton on CUDA and fused ``F.rms_norm`` on CPU."""
    return centered_rms_norm(x, self.weight, self.eps)


def _stack_group_enabled() -> bool:
    """Opt-in frozen base weight concatenation across grouped projections (default off to preserve contiguous addmm_)."""
    return env_flag("HALO_MUSE_STACK_GROUP")


def _allow_inplace_lora_b(
    module: nn.Module,
    base_layer: nn.Linear,
    result_2d: torch.Tensor,
    h_2d: torch.Tensor,
    lora_b: nn.Module,
) -> bool:
    """In-place ``result.addmm_`` is safe unless selective SAC caches ``base_layer`` or ``base_layer`` has grads."""
    return (
        not getattr(module, "_halo_selective_cached", False)
        and not base_layer.weight.requires_grad
        and result_2d.is_contiguous()
        and not result_2d.is_inference()
        and not torch.is_inference_mode_enabled()
        and isinstance(lora_b, nn.Linear)
        and lora_b.bias is None
        and h_2d.numel() > 0
        and h_2d.dtype == result_2d.dtype == lora_b.weight.dtype
    )


def _addmm_lora_b(
    result_2d: torch.Tensor,
    h_2d: torch.Tensor,
    lora_b: nn.Linear,
    scaling: float,
    *,
    allow_inplace: bool,
) -> torch.Tensor:
    if allow_inplace:
        return result_2d.addmm_(h_2d, lora_b.weight.t(), beta=1.0, alpha=float(scaling))
    return torch.addmm(result_2d, h_2d, lora_b.weight.t(), beta=1.0, alpha=float(scaling))


def _projection_slot(owner: object, tag: str) -> dict | None:
    """Return active checkpoint scope slot when explicit frozen projection caching is enabled on ``owner``."""
    if not getattr(owner, "_halo_local_cache", False):
        return None
    scope = active_recompute_scope()
    return None if scope is None else (scope, scope.slot(owner, tag))


def _apply_frozen_linear_cached(
    x_2d: torch.Tensor, base_layer: nn.Linear, owner: nn.Module
) -> torch.Tensor:
    """Execute a single frozen ``nn.Linear`` with optional explicit ``RecomputeScope`` caching."""
    if (
        x_2d.numel() > 0
        and torch.is_grad_enabled()
        and x_2d.requires_grad
        and not isinstance(base_layer, MuseFP8Linear)
        and _is_eligible_frozen_base(base_layer, x_2d.dtype)
        and (scope_pair := _projection_slot(owner, "frozen_linear")) is not None
    ):
        scope, slot = scope_pair
        return _FrozenCachedLinearFunction.apply(
            x_2d, base_layer.weight, base_layer.bias, scope.is_recompute, slot
        )
    return base_layer(x_2d)


class _FrozenCachedLinearFunction(torch.autograd.Function):
    """Frozen single-linear autograd with explicit ``RecomputeScope`` output caching across replay."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        is_recompute: bool,
        slot: dict,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight)
        if is_recompute:
            return slot.pop("y")
        out = F.linear(x_2d, weight, bias)
        slot["y"] = out.detach()
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        (weight,) = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not g_2d.is_contiguous():
            g_2d = g_2d.contiguous()
        w = weight if weight.dtype == g_2d.dtype else weight.to(g_2d.dtype)
        return torch.mm(g_2d, w), None, None, None, None


def _packed_group_outputs(x, bases: Sequence[nn.Linear], quantized=None) -> tuple[torch.Tensor, ...]:
    """Keep the attention gate in the same profiling and replay scope for both weight layouts."""
    slab = bases[0].slab
    out = slab.project(x if quantized is None else quantized)
    return (*out.split(slab.sizes, dim=1), *(b(x) for b in bases[len(slab.sizes) :]))


class _CachedAdaptedGroupFunction(torch.autograd.Function):
    """Apply the LoRA B tails inside the split, caching the final adapted outputs when a scope is active."""

    @staticmethod
    def forward(ctx, x_2d, meta, is_recompute, slot, *flat_tensors):
        bases, scalings, measure, quantized = meta
        n = len(scalings)
        h_list = flat_tensors[:n]
        lora_b_weights = flat_tensors[n:]
        slab = bases[0].slab if isinstance(bases[0], MuseFP8Linear) else None
        ctx.slab = slab
        ctx.scalings = scalings
        n_packed = len(slab.sizes) if slab is not None else 0
        ctx.save_for_backward(*flat_tensors, *(b.weight for b in bases[n_packed:]))
        if is_recompute:
            if "fp8_outs" in slot:
                return tuple(restore_muse_rows(q, scale) for q, scale in slot.pop("fp8_outs"))
            return slot.pop("outs")
        if slab is None:
            outs = tuple(F.linear(x_2d, b.weight, b.bias) for b in bases)
        elif measure is None:
            outs = _packed_group_outputs(x_2d, bases, quantized)
        else:
            outs = measure(_packed_group_outputs, x_2d, bases)
        add_lora_group(outs[:n], h_list, lora_b_weights, scalings, packed=slab is not None)
        if slot is not None:
            if slab is not None and getattr(bases[0], "_halo_fp8_retention", False):
                slot["fp8_outs"] = tuple(quantize_muse_rows((o,)) for o in outs)
            else:
                slot["outs"] = tuple(o.detach() for o in outs)
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor):
        scalings = ctx.scalings
        n_adapted = len(scalings)
        saved = ctx.saved_tensors
        h_list = saved[:n_adapted]
        lora_b_weights = saved[n_adapted : 2 * n_adapted]
        weights = saved[2 * n_adapted :]
        # Both GEMMs and the row quantizer accept column splits with a padded leading stride.
        g_list = tuple(g if g.stride(1) == 1 else g.contiguous() for g in grad_outputs)

        dx = None
        if ctx.needs_input_grad[0]:
            n_packed = len(ctx.slab.sizes) if ctx.slab is not None else 0
            if n_packed:
                dx = ctx.slab.input_grad(g_list[:n_packed])
            for g, w in zip(g_list[n_packed:], weights, strict=True):
                if w.dtype != g.dtype:
                    w = w.to(g.dtype)
                dx = torch.mm(g, w) if dx is None else dx.addmm_(g, w)

        dh_grads: list[torch.Tensor | None] = []
        db_grads: list[torch.Tensor | None] = []
        dh_views = None
        if (
            ctx.slab is not None
            and 2 <= n_adapted <= 3
            and not ctx.slab.workspace.retain_group_inputs
            and all(ctx.needs_input_grad[4:])
            and all(
                h.shape == h_list[0].shape and h.dtype == b.dtype == g.dtype == torch.bfloat16
                for h, b, g in zip(h_list, lora_b_weights, g_list[:n_adapted], strict=True)
            )
        ):
            # Write dH straight into the operand of the batched A-weight gradient.
            dh_views = h_list[0].new_empty((n_adapted, *h_list[0].shape)).unbind()
        for idx, (g, h, lbw) in enumerate(zip(g_list[:n_adapted], h_list, lora_b_weights, strict=True)):
            needs_h = ctx.needs_input_grad[4 + idx]
            needs_b = ctx.needs_input_grad[4 + n_adapted + idx]
            if dh_views is not None:
                dh_grads.append(torch.mm(g, lbw, out=dh_views[idx]))
            elif needs_h:
                lb = lbw if lbw.dtype == g.dtype else lbw.to(g.dtype)
                dh_grads.append(torch.mm(g, lb))
            else:
                dh_grads.append(None)
            if needs_b:
                hm = h if h.dtype == g.dtype else h.to(g.dtype)
                db_grads.append(torch.mm(g.t(), hm))
            else:
                db_grads.append(None)

        grads = (*dh_grads, *db_grads)
        scale_lora_grads(grads, scalings)
        if dh_views is not None:
            return dx, None, None, None, *grads
        converted = (
            g.to(t.dtype) if g is not None and g.dtype != t.dtype else g
            for g, t in zip(grads, saved[: 2 * n_adapted], strict=True)
        )
        return (dx, None, None, None, *converted)


class _SingleFrozenLoRAFunction(torch.autograd.Function):
    """Unmasked single-adapter frozen linear + LoRA with in-place ``addmm_`` forward and backward ``dx`` fusion."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        h_2d = F.linear(x_c, lora_a_weight)
        out = F.linear(x_c, base_weight, base_bias)
        s = float(scaling)
        out.addmm_(h_2d, lora_b_weight.t(), beta=1.0, alpha=s)
        ctx.save_for_backward(x_c, h_2d, base_weight, lora_a_weight, lora_b_weight)
        ctx.scaling = s
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, h_2d, base_weight, lora_a_weight, lora_b_weight = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not g_2d.is_contiguous():
            g_2d = g_2d.contiguous()
        needs_x, needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        s = ctx.scaling
        dh = (torch.mm(g_2d, lora_b_weight) * s).to(h_2d.dtype) if (needs_x or needs_a) else None
        da = torch.mm(dh.t(), x_c) if (needs_a and dh is not None) else None
        db = (torch.mm(g_2d.t(), h_2d) * s).to(lora_b_weight.dtype) if needs_b else None
        dx = None
        if needs_x:
            dx = torch.mm(g_2d, base_weight)
            if dh is not None:
                dx.addmm_(dh, lora_a_weight, beta=1.0, alpha=1.0)
        return dx, None, None, da, db, None


class _CompactZeroDropLoRAFunction(torch.autograd.Function):
    """Compact activation recompute around ``act_fn -> lora_A -> base+lora_B`` without ``torch_checkpoint`` overhead."""

    @staticmethod
    def forward(
        ctx,
        a_in: torch.Tensor,
        b_in: torch.Tensor,
        act_fn,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        with torch.no_grad():
            act_out = act_fn(a_in, b_in)
            act_2d = act_out.reshape(-1, act_out.shape[-1])
            if not act_2d.is_contiguous():
                act_2d = act_2d.contiguous()
            h_2d = F.linear(act_2d, lora_a_weight)
            out = F.linear(act_2d, base_weight, base_bias)
            s = float(scaling)
            out.addmm_(h_2d, lora_b_weight.t(), beta=1.0, alpha=s)
        ctx.save_for_backward(a_in, b_in, h_2d, base_weight, lora_a_weight, lora_b_weight)
        ctx.act_fn = act_fn
        ctx.scaling = s
        return out.view(*act_out.shape[:-1], base_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_in, b_in, h_2d, base_weight, lora_a_weight, lora_b_weight = ctx.saved_tensors
        needs_a_in, needs_b_in = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        needs_la, needs_lb = ctx.needs_input_grad[5], ctx.needs_input_grad[6]
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not g_2d.is_contiguous():
            g_2d = g_2d.contiguous()
        s = ctx.scaling
        db = (torch.mm(g_2d.t(), h_2d) * s).to(lora_b_weight.dtype) if needs_lb else None
        dh = (torch.mm(g_2d, lora_b_weight) * s).to(h_2d.dtype) if (needs_a_in or needs_b_in or needs_la) else None
        da_in = db_in = d_la = None
        if needs_a_in or needs_b_in or needs_la:
            d_act = torch.mm(g_2d, base_weight)
            if dh is not None:
                d_act.addmm_(dh, lora_a_weight, beta=1.0, alpha=1.0)
            with torch.enable_grad():
                a_det = a_in.detach().requires_grad_(needs_a_in)
                b_det = b_in.detach().requires_grad_(needs_b_in)
                act_rec = ctx.act_fn(a_det, b_det)
            if needs_la and dh is not None:
                act_rec_2d = act_rec.detach().reshape(-1, act_rec.shape[-1])
                if not act_rec_2d.is_contiguous():
                    act_rec_2d = act_rec_2d.contiguous()
                d_la = torch.mm(dh.t(), act_rec_2d)
            if needs_a_in or needs_b_in:
                req_vars = [t for t, need in ((a_det, needs_a_in), (b_det, needs_b_in)) if need]
                grads = torch.autograd.grad(act_rec, req_vars, d_act.view_as(act_rec))
                it = iter(grads)
                da_in = next(it) if needs_a_in else None
                db_in = next(it) if needs_b_in else None
        return da_in, db_in, None, None, None, d_la, db, None


def _lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Linear projection with 1-bit packed LoRA dropout, Strategy-2 Y replay cache, and in-place ``result.addmm_``."""
    base_layer = getattr(module, "base_layer", None)
    if (
        base_layer is None
        or getattr(module, "disable_adapters", False)
        or getattr(module, "merged", False)
        or getattr(module, "lora_variant", None)
        or not isinstance(base_layer, nn.Linear)
        or not hasattr(module, "lora_A")
        or not hasattr(module, "lora_B")
    ):
        return module(x)

    check_args = getattr(module, "_check_forward_args", None)
    if check_args is not None:
        check_args(x)
    out_prefix = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    active_adapters = [a for a in module.active_adapters if a in module.lora_A]
    if (
        len(active_adapters) == 1
        and x_2d.numel() > 0
        and torch.is_grad_enabled()
        and (x_2d.requires_grad or isinstance(base_layer, MuseFP8Linear))
        and _is_eligible_frozen_base(base_layer, x_2d.dtype)
        and (not isinstance(base_layer, MuseFP8Linear) or len(base_layer.slab.sizes) == 1)
    ):
        adapter = active_adapters[0]
        lora_a = module.lora_A[adapter]
        lora_b = module.lora_B[adapter]
        dropout = module.lora_dropout[adapter]
        scaling = float(module.scaling[adapter])
        single_eligible = (
            isinstance(lora_a, nn.Linear)
            and lora_a.bias is None
            and isinstance(lora_b, nn.Linear)
            and lora_b.bias is None
            and isinstance(dropout, (nn.Dropout, nn.Identity))
            and lora_a.weight.dtype == lora_b.weight.dtype == x_2d.dtype
            and not getattr(lora_a, "_forward_hooks", None)
            and not getattr(lora_a, "_forward_pre_hooks", None)
            and not getattr(lora_b, "_forward_hooks", None)
            and not getattr(lora_b, "_forward_pre_hooks", None)
        )
        scope_pair = _projection_slot(module, "adapted_linear") if single_eligible else None
        fuse_dx = (
            single_eligible
            and isinstance(base_layer, MuseFP8Linear)
            and x_2d.requires_grad
            and isinstance(dropout, nn.Dropout)
            and dropout.training
            and dropout.p > 0
            and not module._forward_hooks
            and not module._forward_pre_hooks
        )
        if fuse_dx or scope_pair is not None:
            if fuse_dx:
                x_2d, h_2d = shared_input_lora_group_a(
                    x_2d, (dropout.p,), (lora_a.weight,), True, retain_dropped=True, return_input=True
                )
            else:
                x_a = module._cast_input_dtype(x_2d, lora_a.weight.dtype)
                dropped = (
                    bit_packed_lora_dropout(x_a, dropout.p, dropout.training)
                    if isinstance(dropout, nn.Dropout)
                    else dropout(x_a)
                )
                h_2d = lora_a(dropped)
            if scope_pair is None:
                result = base_layer(x_2d)
                inplace = _allow_inplace_lora_b(module, base_layer, result, h_2d, lora_b)
                result = _addmm_lora_b(result, h_2d, lora_b, scaling, allow_inplace=inplace)
                return result.view(*out_prefix, base_layer.out_features)
            if h_2d.dtype == x_2d.dtype:
                scope, slot = scope_pair
                meta = ((base_layer,), (scaling,), None, None)
                (result_2d,) = _CachedAdaptedGroupFunction.apply(
                    x_2d, meta, scope.is_recompute, slot, h_2d, lora_b.weight
                )
                return result_2d.view(*out_prefix, base_layer.out_features)
        if (
            single_eligible
            and not isinstance(base_layer, MuseFP8Linear)
            and not getattr(module, "_halo_selective_cached", False)
            and not getattr(module, "_forward_hooks", None)
            and not getattr(module, "_forward_pre_hooks", None)
            and (isinstance(dropout, nn.Identity) or dropout.p == 0.0 or not dropout.training)
        ):
            result_2d = _SingleFrozenLoRAFunction.apply(
                x_2d,
                base_layer.weight,
                base_layer.bias,
                lora_a.weight,
                lora_b.weight,
                scaling,
            )
            return result_2d.view(*out_prefix, base_layer.out_features)

    result_2d = _apply_frozen_linear_cached(x_2d, base_layer, module)
    torch_result_dtype = result_2d.dtype
    for active_adapter in active_adapters:
        lora_a = module.lora_A[active_adapter]
        lora_b = module.lora_B[active_adapter]
        dropout = module.lora_dropout[active_adapter]
        scaling = module.scaling[active_adapter]
        x_a = module._cast_input_dtype(x_2d, lora_a.weight.dtype)
        dropped = (
            bit_packed_lora_dropout(x_a, dropout.p, dropout.training)
            if isinstance(dropout, nn.Dropout)
            else dropout(x_a)
        )
        h_2d = lora_a(dropped)
        if (
            isinstance(lora_b, nn.Linear)
            and lora_b.bias is None
            and h_2d.numel() > 0
            and h_2d.dtype == result_2d.dtype == lora_b.weight.dtype
        ):
            result_2d = _addmm_lora_b(
                result_2d,
                h_2d,
                lora_b,
                scaling,
                allow_inplace=_allow_inplace_lora_b(module, base_layer, result_2d, h_2d, lora_b),
            )
        else:
            result_2d = result_2d + lora_b(h_2d) * scaling
    return result_2d.view(*out_prefix, base_layer.out_features).to(torch_result_dtype)


class _BaseLinearGroupFunction(torch.autograd.Function):
    """Run >=2 frozen ``nn.Linear`` layers sharing ``x_2d`` and accumulate ``dx`` via in-place ``addmm_``."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, biases: tuple[torch.Tensor | None, ...], *weights: torch.Tensor):
        ctx.save_for_backward(*weights)
        ctx.num_weights = len(weights)
        return tuple(F.linear(x_2d, w, b) for w, b in zip(weights, biases, strict=True))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        nones = (None,) * ctx.num_weights
        if not ctx.needs_input_grad[0]:
            return (None, None, *nones)
        weights = ctx.saved_tensors
        pairs = [
            (g.reshape(-1, g.shape[-1]), w)
            for g, w in zip(grad_outputs, weights, strict=True)
            if g is not None
        ]
        if not pairs:
            return (None, None, *nones)
        g0, w0 = pairs[0]
        g0_2d = g0 if g0.is_contiguous() else g0.contiguous()
        dx = torch.mm(g0_2d, w0 if w0.dtype == g0_2d.dtype else w0.to(g0_2d.dtype))
        for gk, wk in pairs[1:]:
            gk_2d = gk if gk.is_contiguous() else gk.contiguous()
            dx.addmm_(gk_2d, wk if wk.dtype == gk_2d.dtype else wk.to(gk_2d.dtype), beta=1.0, alpha=1.0)
        return (dx, None, *nones)


class _CachedBaseLinearGroupFunction(torch.autograd.Function):
    """Cached multi-linear frozen group using ``RecomputeScope`` to skip replay GEMMs."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        biases: tuple[torch.Tensor | None, ...],
        is_recompute: bool,
        slot: dict,
        *weights: torch.Tensor,
    ):
        ctx.save_for_backward(*weights)
        ctx.num_weights = len(weights)
        if is_recompute:
            return slot.pop("outs")
        outs = tuple(F.linear(x_2d, w, b) for w, b in zip(weights, biases, strict=True))
        slot["outs"] = tuple(o.detach() for o in outs)
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        nones = (None,) * ctx.num_weights
        if not ctx.needs_input_grad[0]:
            return (None, None, None, None, *nones)
        weights = ctx.saved_tensors
        pairs = [
            (g.reshape(-1, g.shape[-1]), w)
            for g, w in zip(grad_outputs, weights, strict=True)
            if g is not None
        ]
        if not pairs:
            return (None, None, None, None, *nones)
        g0, w0 = pairs[0]
        g0_2d = g0 if g0.is_contiguous() else g0.contiguous()
        dx = torch.mm(g0_2d, w0 if w0.dtype == g0_2d.dtype else w0.to(g0_2d.dtype))
        for gk, wk in pairs[1:]:
            gk_2d = gk if gk.is_contiguous() else gk.contiguous()
            dx.addmm_(gk_2d, wk if wk.dtype == gk_2d.dtype else wk.to(gk_2d.dtype), beta=1.0, alpha=1.0)
        return (dx, None, None, None, *nones)


class _StackedFrozenGroupFunction(torch.autograd.Function):
    """Run >=2 bias-free frozen linears sharing ``x_2d`` as ONE contiguous ``F.linear`` with optional caching."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        stacked_w: torch.Tensor,
        split_sizes: tuple[int, ...],
        is_recompute: bool,
        slot: dict | None,
    ):
        ctx.save_for_backward(stacked_w)
        ctx.split_sizes = split_sizes
        if slot is not None and is_recompute:
            y_stacked = slot.pop("y")
        else:
            y_stacked = F.linear(x_2d, stacked_w)
            if slot is not None:
                slot["y"] = y_stacked.detach()
        return y_stacked.split(split_sizes, dim=-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        (stacked_w,) = ctx.saved_tensors
        split_sizes = ctx.split_sizes
        all_present = all(g is not None for g in grad_outputs)
        if all_present and min(split_sizes) < 2048:
            dy_cat = torch.cat([g.reshape(-1, g.shape[-1]) for g in grad_outputs], dim=-1)
            w = stacked_w if stacked_w.dtype == dy_cat.dtype else stacked_w.to(dy_cat.dtype)
            return torch.mm(dy_cat, w), None, None, None, None
        weights = stacked_w.split(split_sizes, dim=0)
        pairs = [
            (g.reshape(-1, g.shape[-1]), w)
            for g, w in zip(grad_outputs, weights, strict=True)
            if g is not None
        ]
        if not pairs:
            return None, None, None, None, None
        g0, w0 = pairs[0]
        g0_2d = g0 if g0.is_contiguous() else g0.contiguous()
        dx = torch.mm(g0_2d, w0 if w0.dtype == g0_2d.dtype else w0.to(g0_2d.dtype))
        for gk, wk in pairs[1:]:
            gk_2d = gk if gk.is_contiguous() else gk.contiguous()
            dx.addmm_(gk_2d, wk if wk.dtype == gk_2d.dtype else wk.to(gk_2d.dtype), beta=1.0, alpha=1.0)
        return dx, None, None, None, None


def _is_eligible_frozen_base(b: nn.Module, x_dtype: torch.dtype) -> bool:
    return (
        isinstance(b, nn.Linear)
        and "forward" not in b.__dict__
        and (type(b).forward is nn.Linear.forward or type(b) is MuseFP8Linear)
        and len(b._forward_pre_hooks) == 0
        and len(b._forward_hooks) == 0
        and not b.weight.requires_grad
        and (b.bias is None or not b.bias.requires_grad)
        and (b.weight.dtype == x_dtype or (type(b) is MuseFP8Linear and x_dtype == torch.bfloat16))
        and (b.bias is None or b.bias.dtype == x_dtype)
    )


def _pack_stacked_frozen_weights(bases: Sequence[nn.Module], *, allow_cpu: bool = False) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """Pack eligible bias-free frozen ``nn.Linear`` weights into one contiguous storage so each ``b.weight`` views it."""
    if len(bases) < 2:
        return None
    w0 = bases[0].weight
    if not allow_cpu and not w0.is_cuda:
        return None
    in_features = w0.shape[1]
    for b in bases:
        w = b.weight
        if (
            b.bias is not None
            or type(w.data) is not torch.Tensor
            or w.ndim != 2
            or w.shape[1] != in_features
            or w.device != w0.device
            or w.dtype != w0.dtype
        ):
            return None
    owner = bases[0]
    cached = getattr(owner, "_halo_stacked_pack", None)
    base_ids = tuple(id(b) for b in bases)
    if cached is not None:
        c_ids, stacked, sizes, storage_ptr, data_ptrs = cached
        if (
            c_ids == base_ids
            and stacked.device == w0.device
            and stacked.dtype == w0.dtype
            and all(
                b.weight.untyped_storage().data_ptr() == storage_ptr
                and b.weight.data_ptr() == ptr
                and b.weight.is_contiguous()
                for b, ptr in zip(bases, data_ptrs, strict=True)
            )
        ):
            return stacked, sizes

    sizes = tuple(int(b.weight.shape[0]) for b in bases)
    stacked = torch.cat([b.weight.detach() for b in bases], dim=0).contiguous()
    offset = 0
    for b, rows in zip(bases, sizes, strict=True):
        b.weight.data = stacked[offset : offset + rows]
        offset += rows
    owner._halo_stacked_pack = (
        base_ids,
        stacked,
        sizes,
        stacked.untyped_storage().data_ptr(),
        tuple(int(b.weight.data_ptr()) for b in bases),
    )
    return stacked, sizes


def _base_linear_group(
    x_2d: torch.Tensor,
    bases: Sequence[nn.Module],
    *,
    scope_pair: tuple[object, dict] | None = None,
    allow_cpu_stack: bool = False,
) -> tuple[torch.Tensor, ...]:
    if (
        len(bases) >= 2
        and x_2d.numel() > 0
        and torch.is_grad_enabled()
        and x_2d.requires_grad
        and all(not isinstance(b, MuseFP8Linear) and _is_eligible_frozen_base(b, x_2d.dtype) for b in bases)
    ):
        packed = _pack_stacked_frozen_weights(bases, allow_cpu=allow_cpu_stack) if (allow_cpu_stack or _stack_group_enabled()) else None
        if packed is not None:
            stacked, split_sizes = packed
            is_rec = False if scope_pair is None else scope_pair[0].is_recompute
            slot = None if scope_pair is None else scope_pair[1]
            return _StackedFrozenGroupFunction.apply(x_2d, stacked, split_sizes, is_rec, slot)
        biases = tuple(b.bias for b in bases)
        weights = tuple(b.weight for b in bases)
        if scope_pair is not None:
            scope, slot = scope_pair
            return _CachedBaseLinearGroupFunction.apply(x_2d, biases, scope.is_recompute, slot, *weights)
        return _BaseLinearGroupFunction.apply(x_2d, biases, *weights)
    return tuple(b(x_2d) for b in bases)


def _lora_group_linear_with_extra_bases(
    modules: Sequence[nn.Module],
    x: torch.Tensor,
    extra_bases: Sequence[nn.Module] = (),
    *,
    quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    retain_qk_fp8: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute single-adapter LoRA projections plus optional frozen base projections sharing ``x``."""
    if len(modules) < 2 or x.numel() == 0:
        return [_lora_linear(m, x) for m in modules], [_lora_linear(b, x) for b in extra_bases]

    specs = []
    probs: list[float] = []
    weights_a: list[torch.Tensor] = []
    for m in modules:
        base_layer = getattr(m, "base_layer", None)
        if (
            base_layer is None
            or getattr(m, "disable_adapters", False)
            or getattr(m, "merged", False)
            or getattr(m, "lora_variant", None)
            or not isinstance(base_layer, nn.Linear)
            or not hasattr(m, "lora_A")
            or not hasattr(m, "lora_B")
        ):
            return [_lora_linear(mod, x) for mod in modules], [_lora_linear(b, x) for b in extra_bases]
        active = [a for a in m.active_adapters if a in m.lora_A]
        if len(active) != 1:
            return [_lora_linear(mod, x) for mod in modules], [_lora_linear(b, x) for b in extra_bases]
        adapter = active[0]
        lora_a = m.lora_A[adapter]
        lora_b = m.lora_B[adapter]
        dropout = m.lora_dropout[adapter]
        if (
            not isinstance(lora_a, nn.Linear)
            or not isinstance(lora_b, nn.Linear)
            or lora_a.bias is not None
            or lora_b.bias is not None
            or not isinstance(dropout, (nn.Dropout, nn.Identity))
            or lora_a.weight.dtype != x.dtype
            or lora_b.weight.dtype != x.dtype
            or (base_layer.weight.dtype != x.dtype and not isinstance(base_layer, MuseFP8Linear))
        ):
            return [_lora_linear(mod, x) for mod in modules], [_lora_linear(b, x) for b in extra_bases]
        eff_p = float(dropout.p) if (isinstance(dropout, nn.Dropout) and dropout.training) else 0.0
        probs.append(eff_p)
        weights_a.append(lora_a.weight)
        specs.append((m, base_layer, lora_b, float(m.scaling[adapter])))

    if sum(1 for p in probs if p > 0.0) > 3:
        return [_lora_linear(mod, x) for mod in modules], [_lora_linear(b, x) for b in extra_bases]

    fuse_extra = bool(extra_bases) and all(_is_eligible_frozen_base(b, x.dtype) for b in extra_bases)
    bases = [base_layer for _, base_layer, _, _ in specs] + (list(extra_bases) if fuse_extra else [])
    packed = any(isinstance(b, MuseFP8Linear) for b in bases)
    retain_dropped = False
    if packed:
        slab = getattr(specs[0][1], "slab", None)
        if slab is None or slab.adapter_count != len(specs) or len(slab.sizes) > len(bases) or any(
            not _is_eligible_frozen_base(b, x.dtype)
            or (i < len(slab.sizes) and (getattr(b, "slab", None) is not slab or b.slab_index != i))
            or (i >= len(slab.sizes) and isinstance(b, MuseFP8Linear))
            for i, b in enumerate(bases)
        ):
            return [_lora_linear(m, x) for m in modules], [_lora_linear(b, x) for b in extra_bases]
        retain_dropped = slab.workspace.retain_group_inputs

    for m, _base, _lb, _s in specs:
        check_args = getattr(m, "_check_forward_args", None)
        if check_args is not None:
            check_args(x)

    out_prefix = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    measure = getattr(modules[0], "_halo_measure_pair", None)
    scope_pair = None
    if (
        measure is None
        and torch.is_grad_enabled()
        and (x_2d.requires_grad or packed)
        and (not extra_bases or fuse_extra)
        and all(getattr(m, "_halo_local_cache", False) for m, _, _, _ in specs)
        and all(_is_eligible_frozen_base(base_layer, x_2d.dtype) for _, base_layer, _, _ in specs)
    ):
        scope_pair = _projection_slot(modules[0], "adapted_group")
    if packed or scope_pair is not None:
        fuse_dx = packed and torch.is_grad_enabled() and x_2d.requires_grad and all(p > 0 for p in probs)
        retained_rows = None
        if packed and not retain_dropped and getattr(modules[0], "_halo_fp8_retention", False):
            # Fused norms return owned rows. A standalone projection would otherwise borrow slab scratch.
            if quantized is None:
                quantized = quantize_muse_rows((x_2d.detach(),))
            retained_rows = quantized
        h_list = shared_input_lora_group_a(
            x_2d,
            tuple(probs),
            weights_a,
            any(p > 0.0 for p in probs),
            retain_dropped=retain_dropped,
            return_input=fuse_dx,
            retained_rows=retained_rows,
        )
        if fuse_dx:
            x_2d, *h_list = h_list
        if packed or all(h.dtype == x_2d.dtype for h in h_list):
            scope, slot = scope_pair or (None, None)
            extra_used = list(extra_bases) if fuse_extra else []
            meta = (bases, tuple(s for _, _, _, s in specs), measure, quantized)
            all_outs = _CachedAdaptedGroupFunction.apply(
                x_2d, meta, scope is not None and scope.is_recompute, slot, *h_list, *(lb.weight for _, _, lb, _ in specs)
            )
            if packed and slot is None:
                if retain_qk_fp8:
                    # Attention saves V. A view would pin the entire BF16 projection after Q/K are packed.
                    value = all_outs[2].clone(memory_format=torch.contiguous_format)
                    all_outs = (*all_outs[:2], value, *all_outs[3:])
                elif slab.unadapted_tail and getattr(bases[0], "_halo_fp8_retention", False):
                    n = len(specs)
                    qkv = torch.cat(all_outs[:n], dim=1)
                    all_outs = (*qkv.split(slab.sizes[:n], dim=1), *all_outs[n:])
            outputs = [
                out_2d.view(*out_prefix, bl.out_features)
                for (_, bl, _, _), out_2d in zip(specs, all_outs[: len(specs)], strict=True)
            ]
            extra_outputs = [
                extra_2d.view(*out_prefix, eb.out_features)
                for eb, extra_2d in zip(extra_used, all_outs[len(specs) :], strict=True)
            ]
            if not fuse_extra:
                extra_outputs = [_lora_linear(b, x) for b in extra_bases]
            return outputs, extra_outputs

    if measure is not None:
        base_outs = measure(_base_linear_group, x_2d, bases)
    else:
        scope_pair = _projection_slot(modules[0], "frozen_group")
        base_outs = _base_linear_group(x_2d, bases, scope_pair=scope_pair)
    h_list = shared_input_lora_group_a(x_2d, tuple(probs), weights_a, any(p > 0.0 for p in probs))

    outputs: list[torch.Tensor] = []
    for (m, base_layer, lora_b, scaling), base_2d, h_2d in zip(specs, base_outs[: len(specs)], h_list, strict=True):
        torch_result_dtype = base_2d.dtype
        allow_inplace = _allow_inplace_lora_b(m, base_layer, base_2d, h_2d, lora_b)
        result_2d = _addmm_lora_b(base_2d, h_2d, lora_b, scaling, allow_inplace=allow_inplace)
        outputs.append(result_2d.view(*out_prefix, base_layer.out_features).to(torch_result_dtype))

    if fuse_extra:
        extra_outputs = [
            extra_2d.view(*out_prefix, b.out_features)
            for b, extra_2d in zip(extra_bases, base_outs[len(specs) :], strict=True)
        ]
    else:
        extra_outputs = [_lora_linear(b, x) for b in extra_bases]
    return outputs, extra_outputs


def _lora_group_linear(modules: Sequence[nn.Module], x: torch.Tensor) -> list[torch.Tensor]:
    """Compute multiple single-adapter LoRA projections sharing ``x`` and packed dropout masks."""
    outputs, _ = _lora_group_linear_with_extra_bases(modules, x)
    return outputs


def _gated_projection_eligible(module: nn.Module, a_in: torch.Tensor, b_in: torch.Tensor) -> bool:
    """Keep selective replay and the memory probe on the original projection path."""
    base_layer = getattr(module, "base_layer", None)
    if not getattr(module, "_halo_compact_mode2", False) and not isinstance(base_layer, MuseFP8Linear):
        return False
    if not torch.is_grad_enabled() or getattr(module, "_halo_selective_cached", False):
        return False
    if not (a_in.requires_grad or b_in.requires_grad) or a_in.numel() == 0 or a_in.dtype != b_in.dtype:
        return False
    if (
        base_layer is None
        or not _is_eligible_frozen_base(base_layer, a_in.dtype)
        or getattr(module, "disable_adapters", False)
        or getattr(module, "merged", False)
        or getattr(module, "lora_variant", None)
        or not hasattr(module, "lora_A")
        or not hasattr(module, "lora_B")
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    ):
        return False
    for adapter in module.active_adapters:
        if adapter not in module.lora_A:
            continue
        lora_a = module.lora_A[adapter]
        lora_b = module.lora_B[adapter]
        dropout = module.lora_dropout[adapter]
        if (
            not isinstance(lora_a, nn.Linear)
            or lora_a.bias is not None
            or not isinstance(lora_b, nn.Linear)
            or lora_b.bias is not None
            or not isinstance(dropout, (nn.Dropout, nn.Identity))
            or getattr(lora_a, "_forward_hooks", None)
            or getattr(lora_a, "_forward_pre_hooks", None)
            or getattr(lora_b, "_forward_hooks", None)
            or getattr(lora_b, "_forward_pre_hooks", None)
            or lora_a.weight.dtype != a_in.dtype
            or lora_b.weight.dtype != a_in.dtype
        ):
            return False
    return True


def _run_compact_fused_proj(
    act_fn, a_in: torch.Tensor, b_in: torch.Tensor, module: nn.Module, *, compact: bool = True
) -> torch.Tensor:
    """In compact mode reconstruct the dropped input for dA using the original mask."""
    base_layer = module.base_layer
    adapters: list[tuple[float, bool, nn.Linear, float]] = []
    wa_tensors: list[torch.Tensor] = []
    for adapter in module.active_adapters:
        if adapter not in module.lora_A:
            continue
        lora_a = module.lora_A[adapter]
        lora_b = module.lora_B[adapter]
        dropout = module.lora_dropout[adapter]
        p = float(dropout.p) if isinstance(dropout, nn.Dropout) else 0.0
        train_drop = bool(isinstance(dropout, nn.Dropout) and dropout.training)
        adapters.append((p, train_drop, lora_b, float(module.scaling[adapter])))
        wa_tensors.append(lora_a.weight)

    if len(adapters) == 1:
        p, train_drop, lora_b, scaling = adapters[0]
        w_a = wa_tensors[0]
        if (
            isinstance(base_layer, MuseFP8Linear)
            and base_layer.supports_gated_projection
            and act_fn in (muse_silu_mul, muse_sigmoid_mul)
            and a_in.shape == b_in.shape
            and a_in.shape[-1] == base_layer.in_features
            and a_in.stride(-1) == b_in.stride(-1) == 1
        ):
            check_args = getattr(module, "_check_forward_args", None)
            if check_args is not None:
                check_args(a_in)
            out = MuseGatedLoRAFunction.apply(
                a_in.reshape(-1, base_layer.in_features),
                b_in.reshape(-1, base_layer.in_features),
                w_a,
                lora_b.weight,
                base_layer.slab,
                act_fn is muse_silu_mul,
                p if train_drop else 0.0,
                scaling,
                compact,
                getattr(module, "_halo_fp8_retention", False),
            )
            return out.view(*a_in.shape[:-1], base_layer.out_features)
        if (
            (p == 0.0 or not train_drop)
            and base_layer.weight.dtype == w_a.dtype == lora_b.weight.dtype == a_in.dtype
            and not getattr(lora_b, "_forward_hooks", None)
            and not getattr(lora_b, "_forward_pre_hooks", None)
        ):
            check_args = getattr(module, "_check_forward_args", None)
            if check_args is not None:
                check_args(a_in)
            return _CompactZeroDropLoRAFunction.apply(
                a_in,
                b_in,
                act_fn,
                base_layer.weight,
                base_layer.bias,
                w_a,
                lora_b.weight,
                scaling,
            )

    if not compact:
        return _lora_linear(module, act_fn(a_in, b_in))

    def _segment(t_a: torch.Tensor, t_b: torch.Tensor, *weights_a: torch.Tensor):
        act_out = act_fn(t_a, t_b)
        act_2d = act_out.reshape(-1, act_out.shape[-1])
        h_outs = []
        for (p, train_drop, _lb, _s), w_a in zip(adapters, weights_a, strict=True):
            dropped = bit_packed_lora_dropout(act_2d, p, train_drop) if p > 0.0 and train_drop else act_2d
            h_outs.append(F.linear(dropped, w_a))
        return (act_out, *h_outs)

    if isinstance(base_layer, MuseFP8Linear) and len(adapters) == 1:
        act_out = act_fn(a_in, b_in)
        act_2d = act_out.reshape(-1, act_out.shape[-1])
        p, train_drop, _, _ = adapters[0]
        if train_drop and p > 0 and act_2d.requires_grad:
            act_2d, h = CompactLoRAAFunction.apply(act_2d, wa_tensors[0], p, act_fn, a_in, b_in, True)
        else:
            h = CompactLoRAAFunction.apply(act_2d, wa_tensors[0], p if train_drop else 0.0, act_fn, a_in, b_in)
        h_list = (h,)
    else:
        act_out, *h_list = torch_checkpoint(_segment, a_in, b_in, *wa_tensors, use_reentrant=False, preserve_rng_state=True)
        act_2d = act_out.reshape(-1, act_out.shape[-1])
    check_args = getattr(module, "_check_forward_args", None)
    if check_args is not None:
        check_args(act_out)
    out_prefix = act_out.shape[:-1]
    result_2d = base_layer(act_2d)
    torch_result_dtype = result_2d.dtype
    for (_p, _td, lora_b, scaling), h_2d in zip(adapters, h_list, strict=True):
        result_2d = _addmm_lora_b(
            result_2d,
            h_2d,
            lora_b,
            scaling,
            allow_inplace=_allow_inplace_lora_b(module, base_layer, result_2d, h_2d, lora_b),
        )
    return result_2d.view(*out_prefix, base_layer.out_features).to(torch_result_dtype)


def _gated_projection(act_fn, left: torch.Tensor, right: torch.Tensor, module: nn.Module) -> torch.Tensor:
    if _gated_projection_eligible(module, left, right):
        compact = getattr(module, "_halo_compact_mode2", False) and active_recompute_scope() is None
        return _run_compact_fused_proj(act_fn, left, right, module, compact=compact)
    return _lora_linear(module, act_fn(left, right))


def _mlp_forward(self, x: torch.Tensor, *, quantized=None) -> torch.Tensor:
    """Call ``gate_proj`` and ``up_proj`` as a shared-input LoRA group and fuse SiLU*up when enabled."""
    (gate, up), _ = _lora_group_linear_with_extra_bases((self.gate_proj, self.up_proj), x, quantized=quantized)
    hidden_act = getattr(self.config, "hidden_activation", None)
    if hidden_act is None:
        hidden_act = getattr(self.config, "hidden_act", None)
    if fused_glu_enabled() and hidden_act in ("silu", "swish"):
        return _gated_projection(muse_silu_mul, gate, up, self.down_proj)
    return _lora_linear(self.down_proj, self.act_fn(gate) * up)


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache: Cache | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused QK-norm + query scaling + RoPE, preserved attention backend dispatch, and fused sigmoid gating."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    retain_fp8 = (
        getattr(self.q_proj, "_halo_fp8_retention", False)
        and torch.is_grad_enabled()
        and active_recompute_scope() is None
    )

    (q_raw, k_raw, v_raw), (attn_gate,) = _lora_group_linear_with_extra_bases(
        (self.q_proj, self.k_proj, self.v_proj),
        hidden_states,
        (self.gate_proj,),
        quantized=kwargs.pop("quantized", None),
        retain_qk_fp8=retain_fp8,
    )
    q = q_raw.view(hidden_shape)
    k = k_raw.view(hidden_shape)
    value_states = v_raw.view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states, key_states = muse_qk_norm_rope(
        q,
        k,
        cos,
        sin,
        eps=self.qk_norm.eps,
        q_scale=self.qk_scale_factor,
        retain_fp8=retain_fp8,
    )

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = _gated_projection(muse_sigmoid_mul, attn_output, attn_gate, self.o_proj)
    return attn_output, attn_weights


def _uses_fp8_rows(group: nn.Module, hidden_states: torch.Tensor, *, attention: bool) -> bool:
    # The SAC probe measures a standalone frozen projection. Cached replay skips that projection entirely.
    projection = getattr(group, "q_proj" if attention else "gate_proj", None)
    return (
        isinstance(getattr(projection, "base_layer", None), MuseFP8Linear)
        and hidden_states.dtype == torch.bfloat16
        and not group._forward_pre_hooks
        and getattr(group.forward, "_halo_local_attn_sac" if attention else "_halo_local_mlp_sac", False)
        and not hasattr(projection, "_halo_measure_pair")
        and not getattr(projection, "_halo_local_cache", False)
    )


def _pack_norm_input(tensor):
    # The fused residual norms save flat BF16 rows, vectors of weights and FP32 inverse RMS values.
    # The CPU norm instead saves the same input widened to FP32 and a trailing singleton statistic.
    if tensor.ndim < 2 or tensor.size(-1) == 1 or (tensor.is_cuda and tensor.dtype != torch.bfloat16):
        return tensor.detach()
    q, scale = quantize_muse_rows((tensor.detach().reshape(-1, tensor.size(-1)),))
    return q, scale, tensor.shape, tensor.dtype


def _unpack_norm_input(saved):
    if isinstance(saved, torch.Tensor):
        return saved
    q, scale, shape, dtype = saved
    return restore_muse_rows(q, scale).view(shape).to(dtype)


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    **kwargs,
) -> torch.Tensor:
    """Muse Glimmer decoder layer with fused post-norm + residual additions (and fused pre-FFN norm)."""
    # Only uncheckpointed layers own these saves. Both live residuals stay in BF16.
    norm_saves = (
        torch.autograd.graph.saved_tensors_hooks(_pack_norm_input, _unpack_norm_input)
        if (
            getattr(self.mlp.gate_proj, "_halo_fp8_retention", False)
            and torch.is_grad_enabled()
            and active_recompute_scope() is None
        )
        else nullcontext()
    )
    residual = hidden_states
    with norm_saves:
        if _uses_fp8_rows(self.self_attn, hidden_states, attention=True) and supports_fused_muse_norm(
            self.input_layernorm
        ):
            norm = self.input_layernorm
            hidden_states, q, scale = centered_rms_norm(hidden_states, norm.weight, norm.eps, return_fp8=True)
            kwargs["quantized"] = (q, scale)
            del q, scale
        else:
            hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    kwargs.pop("quantized", None)
    quantized = None
    if supports_fused_muse_norm(self.pre_feedforward_layernorm):
        with norm_saves:
            outputs = centered_rms_norm_residual_and_next(
                hidden_states,
                self.post_attention_layernorm.weight,
                residual,
                self.post_attention_layernorm.eps,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm.eps,
                return_fp8=_uses_fp8_rows(self.mlp, hidden_states, attention=False),
            )
        residual, hidden_states = outputs[:2]
        if len(outputs) == 4:
            quantized = outputs[2:]
        del outputs
    else:
        residual = centered_rms_norm_residual(
            hidden_states,
            self.post_attention_layernorm.weight,
            residual,
            self.post_attention_layernorm.eps,
        )
        hidden_states = self.pre_feedforward_layernorm(residual)

    hidden_states = self.mlp(hidden_states) if quantized is None else self.mlp(hidden_states, quantized=quantized)
    with norm_saves:
        hidden_states = centered_rms_norm_residual(
            hidden_states,
            self.post_feedforward_layernorm.weight,
            residual,
            self.post_feedforward_layernorm.eps,
        )
    return hidden_states


def _muse_head_ce_sum(
    head: nn.Linear,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    output_multiplier: float,
    softcap: float,
    frozen_head: bool,
    return_preds: bool,
    all_active: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute summed fp32 scaled/softcapped CE over active tokens."""
    if frozen_head and (hidden.is_cuda or isinstance(head, MuseFP8Linear)):
        return muse_frozen_head_ce_sum(
            head,
            hidden,
            targets,
            output_multiplier=output_multiplier,
            softcap=softcap,
            return_preds=return_preds,
            all_active=all_active,
        )

    def _project_and_score(h_in: torch.Tensor, w_in: torch.Tensor, b_in: torch.Tensor | None, t_in: torch.Tensor, cb):
        raw = F.linear(h_in, w_in, b_in)
        capped_fp32 = muse_scale_softcap_to_fp32(raw, output_multiplier, softcap)
        if cb is not None:
            cb(capped_fp32.detach().argmax(dim=-1))
        return liger_cross_entropy(capped_fp32, t_in, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")

    weight = head.weight.detach() if frozen_head else head.weight
    bias = None if head.bias is None else (head.bias.detach() if frozen_head else head.bias)

    if hidden.shape[0] <= _DIRECT_HEAD_MAX_ROWS:
        raw = head(hidden) if not frozen_head else F.linear(hidden, weight, bias)
        capped_fp32 = muse_scale_softcap_to_fp32(raw, output_multiplier, softcap)
        preds = capped_fp32.detach().argmax(dim=-1) if return_preds else None
        ce_sum = liger_cross_entropy(capped_fp32, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
        return ce_sum, preds

    preds_chunks: list[torch.Tensor] = []
    total_ce = hidden.new_zeros((), dtype=torch.float32)
    needs_grad = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    for idx, (h_chunk, t_chunk) in enumerate(
        zip(hidden.split(_CHECKPOINT_HEAD_CHUNK_ROWS), targets.split(_CHECKPOINT_HEAD_CHUNK_ROWS), strict=True)
    ):

        def _chunk_fn(
            h_in: torch.Tensor,
            w_in: torch.Tensor,
            b_in: torch.Tensor | None,
            t_in: torch.Tensor,
            _idx: int = idx,
        ) -> torch.Tensor:
            cb = (lambda p: preds_chunks.append(p)) if (return_preds and len(preds_chunks) == _idx) else None
            return _project_and_score(h_in, w_in, b_in, t_in, cb)

        if needs_grad:
            total_ce = total_ce + torch_checkpoint(
                _chunk_fn, h_chunk, weight, bias, t_chunk, use_reentrant=False
            )
        else:
            total_ce = total_ce + _chunk_fn(h_chunk, weight, bias, t_chunk)
    preds = torch.cat(preds_chunks, dim=0) if return_preds else None
    return total_ce, preds


_DEFAULT_MUSE_HEAD_CE_SUM = _muse_head_ce_sum


def _cpu_chunked_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy sum and greedy predictions over active tokens on CPU."""
    chunk_rows = logit_chunk_rows(head.out_features)
    project = head
    if frozen_head:
        weight = head.weight.detach()
        bias = None if head.bias is None else head.bias.detach()
        project = functools.partial(F.linear, weight=weight, bias=bias)

    def chunk_ce(chunk_hidden: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        return cross_entropy_sum(transform.project(project, chunk_hidden), chunk_targets)

    if targets.numel() <= chunk_rows:
        logits = transform.project(project, hidden)
        loss_sum = cross_entropy_sum(logits, targets)
        with torch.no_grad():
            pred_tokens = logits.argmax(dim=-1)
        return loss_sum, pred_tokens

    loss_sum = chunked_token_sum(chunk_ce, hidden, targets, chunk_rows)
    with torch.no_grad():
        pred_chunks = [
            transform.project(project, chunk_hidden).argmax(dim=-1) for chunk_hidden in hidden.split(chunk_rows)
        ]
    return loss_sum, torch.cat(pred_chunks, dim=0)


def _loss_prefix_length(labels, shift_labels, active_shift):
    """On CUDA, read a column only for sparse host-counted targets and keep a tile-aligned prefix."""
    batch, length = labels.shape
    if labels.is_cuda and (shift_labels is not None or active_shift is None or length < 64 + 128):
        return length
    if active_shift is not None:
        indices, targets, all_active, total = active_shift
        if all_active or not indices.numel() or total != batch * (length - 1):
            return length
        if labels.is_cuda and (
            targets.numel() != indices.numel()
            or 10 * targets.numel() > 9 * total
            or torch.cuda.is_current_stream_capturing()
        ):
            return length
        # Indices address labels[:, 1:] flattened with the original row stride.
        columns = indices if batch == 1 else indices.remainder(length - 1)
        keep = int(columns.amax()) + 2
        if labels.is_cuda:
            keep = min(length, ((keep + 63) // 64) * 64)
            return keep if keep <= length - 128 else length
        return keep
    targets = labels[:, 1:] if shift_labels is None else shift_labels
    columns = torch.arange(length - targets.size(1) + 1, length + 1, device=targets.device)
    return int(torch.where((targets != LABEL_IGNORE_INDEX).any(0), columns, 0).amax()) or length


def _clip_varlen(kwargs, labels, keep):
    """Clip only matching self-attention segments. Preserve every boundary inside the kept prefix."""
    if MUSE_VARLEN_KEYS.isdisjoint(kwargs):
        return True
    if not MUSE_VARLEN_KEYS.issubset(kwargs):
        return False
    batch, length = labels.shape
    if batch > 1:
        if uniform_muse_offsets(labels, kwargs) is None:
            return False
        offsets = torch.arange(batch + 1, dtype=torch.int32, device=labels.device) * keep
        kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = offsets
        kwargs["max_length_q"] = kwargs["max_length_k"] = keep
        return True
    q, k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
    if not all(isinstance(t, torch.Tensor) and t.ndim == 1 and t.dtype == torch.int32 for t in (q, k)):
        return False
    if q.shape != k.shape or q.device != k.device or q.numel() < 2:
        return False
    if q is k:
        bounds = q.tolist()
    else:
        bounds, keys = torch.stack((q, k)).tolist()
        if bounds != keys:
            return False
    if bounds[0] != 0 or bounds[-1] != length:
        return False
    sizes = [end - start for start, end in pairwise(bounds)]
    if min(sizes) <= 0 or any(
        type(kwargs[name]) is not int or kwargs[name] != max(sizes) for name in ("max_length_q", "max_length_k")
    ):
        return False
    clipped = [start for start in bounds if start < keep] + [keep]
    offsets = q[: len(clipped)].clone()
    offsets[-1].fill_(keep)
    kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = offsets
    kwargs["max_length_q"] = kwargs["max_length_k"] = max(end - start for start, end in pairwise(clipped))
    return True


@can_return_tuple
@takes_legacy_cache_names
def _conditional_generation_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
    **kwargs,
) -> tuple | modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast:
    """Forward with active-token fused CE when ``skip_logits=True``, else stock logits and loss."""
    skip_logits = bool(kwargs.pop("skip_logits", False))
    return_token_accuracy = kwargs.pop("return_token_accuracy", None)
    use_token_scaling = bool(kwargs.pop("use_token_scaling", False))
    active_shift_meta = kwargs.pop("_halo_active_shift", None)
    loss_kwargs = {k: kwargs.pop(k) for k in ("num_items_in_batch", "shift_labels") if k in kwargs}
    shift_labels = loss_kwargs.get("shift_labels")
    text_cfg = text_config(self.config)
    use_fused = (
        skip_logits
        and labels is not None
        and not use_token_scaling
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and isinstance(self.lm_head, nn.Linear)
        and (type(self.lm_head).forward is nn.Linear.forward or type(self.lm_head) is MuseFP8Linear)
        and not hasattr(self.lm_head, "base_layer")
    )
    if (
        use_fused
        # The trainer already knows the common fully supervised case on the host.
        and not (shift_labels is None and active_shift_meta is not None and active_shift_meta[2])
        and cache is None
        and not (getattr(text_cfg, "use_cache", False) if use_cache is None else use_cache)
        and all(
            t is None for t in (pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, mm_encoder_outputs)
        )
        and labels.ndim == 2
        and labels.size(1) > 1
        and not labels.is_meta
        and (shift_labels is None or shift_labels.shape == labels.shape)
        and (input_ids is None) != (inputs_embeds is None)
        and (input_ids.shape if input_ids is not None else inputs_embeds.shape[:-1]) == labels.shape
        and (
            attention_mask is None or (isinstance(attention_mask, torch.Tensor) and attention_mask.shape == labels.shape)
        )
        and (position_ids is None or position_ids.shape in (labels.shape, (1, labels.size(1))))
        and kwargs.keys() - MUSE_VARLEN_KEYS <= {"output_hidden_states", "output_attentions", "is_causal"}
        and not (kwargs.get("output_hidden_states") or getattr(text_cfg, "output_hidden_states", False))
        and not (kwargs.get("output_attentions") or getattr(text_cfg, "output_attentions", False))
        and kwargs.get("is_causal", True)
        and getattr(text_cfg, "is_causal", True)
        and (getattr(text_cfg, "rope_parameters", None) or {}).get("rope_type", "default") == "default"
        and not torch.compiler.is_compiling()
        # Other ranks can need this suffix as context or require matching collective shapes.
        and not is_multi_rank_run()
    ):
        batch, length = labels.shape
        if shift_labels is not None or (active_shift_meta is not None and active_shift_meta[3] != batch * (length - 1)):
            active_shift_meta = None
        keep = _loss_prefix_length(labels, shift_labels, active_shift_meta)
        if keep < length and _clip_varlen(kwargs, labels, keep):
            if input_ids is not None:
                input_ids = input_ids[:, :keep]
            else:
                inputs_embeds = inputs_embeds[:, :keep].contiguous()
            if attention_mask is not None:
                attention_mask = attention_mask[:, :keep]
            if position_ids is not None:
                position_ids = position_ids[:, :keep]
            labels = labels[:, :keep]
            if shift_labels is not None:
                shift_labels = shift_labels[:, :keep]
            if active_shift_meta is not None:
                idx, targets, all_active, _ = active_shift_meta
                if batch > 1:
                    idx = idx - (idx // (length - 1)) * (length - keep)
                active_shift_meta = idx, targets, all_active, batch * (keep - 1)

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)

    token_accuracy = None
    if use_fused:
        logits = None
        num_items_in_batch = loss_kwargs.get("num_items_in_batch")
        if shift_labels is not None:
            shift_hidden = hidden_states
            target_labels = shift_labels
        else:
            shift_hidden = hidden_states[:, :-1, :]
            target_labels = labels[:, 1:]

        flat_hidden = shift_hidden.reshape(-1, shift_hidden.shape[-1])
        use_precomputed = (
            shift_labels is None
            and active_shift_meta is not None
            and shift_hidden.shape[0] * shift_hidden.shape[1] == active_shift_meta[3]
        )
        if use_precomputed:
            idx_dev, active_targets, all_active_flag, _total_shift = active_shift_meta
            active_count = active_targets.numel()
            valid_denom: int | torch.Tensor = max(active_count, 1)
        else:
            flat_targets = target_labels.reshape(-1).to(flat_hidden.device)
            active_mask = flat_targets != LABEL_IGNORE_INDEX
            valid_denom = active_mask.sum().clamp(min=1).to(torch.float32)
            active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            active_targets = flat_targets[active_idx]
            active_count = active_targets.numel()

        if active_count == 0:
            loss = (shift_hidden.sum() * 0.0).float()
            if self.lm_head.weight.requires_grad:
                loss = loss + (self.lm_head.weight.sum() * 0.0).float()
            if getattr(self.lm_head, "bias", None) is not None and self.lm_head.bias.requires_grad:
                loss = loss + (self.lm_head.bias.sum() * 0.0).float()
            token_accuracy = shift_hidden.new_zeros((), dtype=torch.float32)
        else:
            active_hidden = (
                flat_hidden if (use_precomputed and all_active_flag) else flat_hidden.index_select(0, idx_dev)
            ) if use_precomputed else flat_hidden[active_idx]
            transform = MuseHeadTransform.transform(self.config)
            frozen_head = not self.lm_head.weight.requires_grad
            if active_hidden.is_cuda or isinstance(self.lm_head, MuseFP8Linear):
                if _muse_head_ce_sum is _DEFAULT_MUSE_HEAD_CE_SUM:
                    loss_sum, pred_tokens = _muse_head_ce_sum(
                        self.lm_head,
                        active_hidden,
                        active_targets,
                        output_multiplier=text_cfg.output_multiplier,
                        softcap=text_cfg.final_logit_softcapping,
                        frozen_head=frozen_head,
                        return_preds=return_token_accuracy is not False,
                        all_active=True,
                    )
                else:
                    loss_sum, pred_tokens = _muse_head_ce_sum(
                        self.lm_head,
                        active_hidden,
                        active_targets,
                        output_multiplier=text_cfg.output_multiplier,
                        softcap=text_cfg.final_logit_softcapping,
                        frozen_head=frozen_head,
                        return_preds=return_token_accuracy is not False,
                    )
            else:
                loss_sum, pred_tokens = _cpu_chunked_head_ce_sum(
                    self.lm_head,
                    transform,
                    active_hidden,
                    active_targets,
                    frozen_head=frozen_head,
                )
            if num_items_in_batch is not None:
                divisor = (
                    num_items_in_batch.to(loss_sum.device)
                    if torch.is_tensor(num_items_in_batch)
                    else num_items_in_batch
                )
                loss = loss_sum / divisor
            else:
                loss = loss_sum / active_count
            token_accuracy = (
                (pred_tokens == active_targets).sum().to(torch.float32) / valid_denom
                if pred_tokens is not None
                else None
            )
    else:
        logits = self.lm_head(hidden_states)
        logits = logits * text_cfg.output_multiplier
        logits = logits / text_cfg.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * text_cfg.final_logit_softcapping
        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, text_cfg.vocab_size, **loss_kwargs, **kwargs)

    out = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )
    if token_accuracy is not None and return_token_accuracy is not False:
        out["token_accuracy"] = token_accuracy
    return out


def _supports_fp8_base(base: nn.Module, device: torch.device) -> bool:
    return (
        type(base) is nn.Linear
        and base.bias is None
        and type(base.weight) is nn.Parameter
        and base.weight.device == device
        and base.weight.dtype == torch.bfloat16
        and base.in_features % 16 == base.out_features % 16 == 0
        and _is_eligible_frozen_base(base, torch.bfloat16)
    )


def _supports_fp8_adapter(proj: nn.Module, device: torch.device) -> bool:
    if (
        not _supports_fp8_base(getattr(proj, "base_layer", None), device)
        or len(proj.active_adapters) != 1
        or proj._forward_pre_hooks
        or proj._forward_hooks
    ):
        return False
    adapter = proj.active_adapters[0]
    if adapter not in proj.lora_A or not isinstance(proj.lora_dropout[adapter], (nn.Identity, nn.Dropout)):
        return False
    return all(
        type(lin) is nn.Linear
        and lin.bias is None
        and lin.weight.dtype == torch.bfloat16
        and lin.weight.device == device
        and not lin._forward_hooks
        and not lin._forward_pre_hooks
        for lin in (proj.lora_A[adapter], proj.lora_B[adapter])
    )


def apply_muse_fp8_backbone(
    model: nn.Module, *, emulate: bool = False, warmup_rows: int = 1024, pack_gate: bool = False, pack_head: bool = False
) -> int:
    """Pack the single-device Muse text decoder after PEFT alignment. CPU emulation is explicit."""
    mlp, attn = muse_fp8_projections()
    if not (mlp or attn) or getattr(model.config, "model_type", None) != "muse_glimmer":
        return 0
    layers = plan_layers(model)
    if not layers or not isinstance(layers[0], modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
        return 0
    device = next(layers[0].parameters()).device
    if device.type == "cuda":
        if torch.version.hip or torch.cuda.get_device_capability(device)[0] < 9:
            return 0
    elif device.type != "cpu" or not emulate:
        return 0
    if any(isinstance(m, MuseFP8Linear) for m in layers[0].modules()):
        return 0

    # Each group holds an adapted prefix and any plain projections that share its input.
    groups = []
    gated = {}
    for layer in layers:
        if mlp:
            projs = local_mlp_projections(layer)
            if not projs:
                logger.info("Muse FP8 disabled for an unsupported MLP adapter layout.")
                return 0
            groups.append((projs[:2], ()))
            groups.append((projs[2:], ()))
            gated[projs[-1]] = True
        if attn:
            projs = local_attn_projections(layer)
            if len(projs) != 5 or type(projs[3]) is not nn.Linear:
                logger.info("Muse FP8 disabled for an unsupported attention adapter layout.")
                return 0
            groups.append((projs[:3], projs[3:4] if pack_gate else ()))
            groups.append((projs[-1:], ()))
            gated[projs[-1]] = False

    # Validate the whole layout before changing any parameter storage.
    if not all(_supports_fp8_adapter(p, device) for adapters, _ in groups for p in adapters):
        logger.info("Muse FP8 needs plain, bias-free, aligned bf16 projections and one bf16 adapter per base.")
        return 0
    head = getattr(base_transformers_model(model), "lm_head", None) if pack_head else None
    if (pack_head and not _supports_fp8_base(head, device)) or not all(
        _supports_fp8_base(b, device) for _, tail in groups for b in tail
    ):
        logger.warning("Muse FP8 requires frozen, bias-free, aligned bf16 weights for the requested gate and head.")
        return 0
    bases = [tuple(p.base_layer for p in adapters) + tail for adapters, tail in groups]
    weights = [b.weight for group in bases for b in group]
    if head is not None:
        weights.append(head.weight)
    storage = {w.untyped_storage().data_ptr() for w in weights}
    if (
        any(len({b.in_features for b in group}) != 1 for group in bases)
        or len(storage) != len(weights)
        or sum(
            p.device == device and p.untyped_storage().data_ptr() in storage
            for _, p in model.named_parameters(remove_duplicate=False)
        ) != len(weights)
    ):
        logger.warning("Muse FP8 requires untied weights with a common input width per slab.")
        return 0
    capacity = max(sum(b.weight.numel() for b in group) for group in bases)
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        workspace = MuseFP8Workspace(device, capacity, max(w.size(1) for w in weights))
        warmups = {}
        for group, (adapters, tail) in zip(bases, groups, strict=True):
            slab = pack_muse_fp8_group(group, workspace, unadapted_tail=len(tail), gate_up=len(adapters) == 2)
            silu = gated.get(adapters[0])
            weights_a = (proj.lora_A[proj.active_adapters[0]].weight for proj in adapters)
            ranks = {w.size(0) if len(adapters) > 1 or w.is_contiguous() else 0 for w in weights_a}
            rank = ranks.pop() if len(ranks) == 1 else 0
            warmups.setdefault((slab.weight.shape, slab.sizes, silu, rank), slab)
        if head is not None:
            pack_muse_fp8_group((head,), workspace, unadapted_tail=1)
        if device.type == "cuda":
            for (_, _, silu, rank), slab in warmups.items():
                warm_muse_fp8_kernels(slab, warmup_rows, silu=silu, rank=rank)
            if head is not None:
                warm_muse_fp8_kernels(head.slab, min(warmup_rows, DEFAULT_HEAD_CHUNK_ROWS))
                warm_muse_fp8_head_ce_kernels(head.slab)
            # The adaptive budget charges unused reserved segments as fragmentation.
            torch.cuda.empty_cache()
    count = len(weights)
    logger.info(
        "Muse FP8 packed %d frozen projections (MLP=%s, attention=%s, gate=%s, head=%s, fast_accum=%s, gate_up_fp16_dx=%s).",
        count,
        mlp,
        attn,
        attn and pack_gate,
        pack_head,
        workspace.fast_accum,
        mlp and workspace.bwd_fp16,
    )
    return count


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile centered RMSNorm, residual+next norm, LoRA dropout, SiLU-mul, attention, and head CE kernels."""
    if not torch.cuda.is_available():
        return
    centered_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    cg_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    norm_specs = {
        (m.weight.device, m.weight.dtype, m.weight.shape[0], m.eps)
        for m in model.modules()
        if isinstance(m, centered_cls) and m.weight.device.type == "cuda"
    }
    if not norm_specs:
        return

    norm_pair_specs = set()
    for m in model.modules():
        if isinstance(m, layer_cls):
            pa = m.post_attention_layernorm
            pf = m.pre_feedforward_layernorm
            if isinstance(pa, centered_cls) and isinstance(pf, centered_cls) and pa.weight.device.type == "cuda":
                norm_pair_specs.add((pa.weight.device, pa.weight.dtype, pa.weight.shape[0], pa.eps, pf.eps))

    mlp_specs = set()
    lora_dropout_specs = set()
    for m in model.modules():
        if isinstance(m, mlp_cls):
            gate_lin = getattr(m.gate_proj, "base_layer", m.gate_proj)
            down_lin = getattr(m.down_proj, "base_layer", m.down_proj)
            if gate_lin.weight.device.type == "cuda":
                mlp_specs.add((gate_lin.weight.device, gate_lin.weight.dtype, gate_lin.out_features))
                lora_dropout_specs.add((gate_lin.weight.device, gate_lin.weight.dtype, gate_lin.in_features))
            if down_lin.weight.device.type == "cuda":
                lora_dropout_specs.add((down_lin.weight.device, down_lin.weight.dtype, down_lin.in_features))

    attn_specs = set()
    for m in model.modules():
        if isinstance(m, attn_cls):
            q_lin = getattr(m.q_proj, "base_layer", m.q_proj)
            k_lin = getattr(m.k_proj, "base_layer", m.k_proj)
            gate_lin = getattr(m.gate_proj, "base_layer", m.gate_proj)
            if q_lin.weight.device.type == "cuda":
                num_q = q_lin.out_features // m.head_dim
                num_kv = k_lin.out_features // m.head_dim
                attn_specs.add(
                    (
                        q_lin.weight.device,
                        q_lin.weight.dtype,
                        m.head_dim,
                        num_q,
                        num_kv,
                        gate_lin.out_features,
                        m.qk_norm.eps,
                        m.qk_scale_factor,
                    )
                )

    head_specs = set()
    for m in model.modules():
        if isinstance(m, cg_cls) and isinstance(m.lm_head, nn.Linear) and m.lm_head.weight.device.type == "cuda":
            cfg = text_config(m.config)
            head_specs.add(
                (
                    m.lm_head.weight.device,
                    m.lm_head.weight.dtype,
                    m.lm_head.in_features,
                    m.lm_head.out_features,
                    float(getattr(cfg, "output_multiplier", 0.2)),
                    float(getattr(cfg, "final_logit_softcapping", 20.0)),
                )
            )

    act_dtypes_by_device: dict[torch.device, set[torch.dtype]] = {}
    for device, dtype, _width in mlp_specs:
        act_dtypes_by_device.setdefault(device, set()).add(dtype)

    def fp8_supported(device, dtype):
        return dtype == torch.bfloat16 and not torch.version.hip and torch.cuda.get_device_capability(device)[0] >= 9

    with torch.inference_mode(False), torch.enable_grad():
        fp8_mlp, fp8_attn = muse_fp8_projections()
        for device, weight_dtype, width, eps in sorted(norm_specs, key=str):
            x_dtypes = act_dtypes_by_device.get(device, {weight_dtype}) | {weight_dtype}
            for x_dtype in sorted(x_dtypes, key=str):
                warm_centered_rms_norm_kernels(
                    device, x_dtype, weight_dtype, width, eps, return_fp8=fp8_attn and fp8_supported(device, x_dtype)
                )
                warm_centered_rms_norm_residual_kernels(device, x_dtype, weight_dtype, width, eps)

        for device, weight_dtype, width, eps1, eps2 in sorted(norm_pair_specs, key=str):
            x_dtypes = act_dtypes_by_device.get(device, {weight_dtype}) | {weight_dtype}
            for x_dtype in sorted(x_dtypes, key=str):
                warm_centered_rms_norm_residual_and_next_kernels(
                    device, x_dtype, weight_dtype, width, eps1, eps2, return_fp8=fp8_mlp and fp8_supported(device, x_dtype)
                )

        for device, dtype, width in sorted(lora_dropout_specs, key=str):
            warm_lora_dropout_kernels(device, dtype, width)

        if fused_glu_enabled():
            glu_targets = mlp_specs or {(device, weight_dtype, width) for device, weight_dtype, width, _eps in norm_specs}
            for device, dtype, width in sorted(glu_targets, key=str):
                gate = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
                up = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
                muse_silu_mul(gate, up).sum().backward()
                stacked = torch.zeros((2, 2 * width), device=device, dtype=dtype, requires_grad=True)
                g_view, u_view = stacked.split((width, width), dim=-1)
                muse_silu_mul(g_view, u_view).sum().backward()

        for device, dtype, head_dim, num_q, num_kv, gate_dim, eps, q_scale in sorted(attn_specs, key=str):
            warm_muse_attention_kernels(
                device,
                dtype,
                head_dim,
                num_q,
                num_kv,
                gate_dim,
                eps,
                q_scale,
                retain_fp8=fp8_attn and fp8_supported(device, dtype),
            )

        for device, head_dtype, hidden_dim, vocab_size, mult, softcap in sorted(head_specs, key=str):
            warm_muse_frozen_head_ce_kernels(
                device,
                head_dtype,
                hidden_dim,
                vocab_size,
                output_multiplier=mult,
                softcap=softcap,
            )
            raw = torch.zeros((2, vocab_size), device=device, dtype=head_dtype, requires_grad=True)
            capped = muse_scale_softcap_to_fp32(raw, mult, softcap)
            targets = torch.zeros((2,), device=device, dtype=torch.long)
            ce = liger_cross_entropy(capped, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
            torch.autograd.grad(ce, [raw])


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Install Muse Glimmer norm, MLP, attention, decoder layer, skip-logits head patches, and warmup."""
    rms_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    centered_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    text_cls = modeling_muse_glimmer.MuseGlimmerTextModel
    cg_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration

    patch = "apply_muse_glimmer_patches"
    if not getattr(text_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            text_cls.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            patch,
        )
        text_forward = with_muse_decoder_graph(text_cls.forward)
        setattr(text_forward, _PATCHED_ATTR, True)
        patch_layer_forward(text_cls, text_forward)

    if not getattr(rms_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), patch)
        setattr(_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(rms_cls, _rms_norm_forward)

    if not getattr(centered_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(centered_cls.forward, ("self", "x"), patch)
        setattr(_centered_rms_norm_forward, _PATCHED_ATTR, True)
        centered_cls._halo_muse_centered_norm = _centered_rms_norm_forward
        patch_layer_forward(centered_cls, _centered_rms_norm_forward)

    if not getattr(mlp_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(mlp_cls.forward, ("self", "x"), patch)
        setattr(_mlp_forward, _PATCHED_ATTR, True)
        _mlp_forward._halo_local_mlp_sac = True
        patch_layer_forward(mlp_cls, _mlp_forward)

    if not getattr(attn_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            patch,
        )
        setattr(_attention_forward, _PATCHED_ATTR, True)
        _attention_forward._halo_local_attn_sac = True
        patch_layer_forward(attn_cls, _attention_forward)

    if not getattr(layer_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            layer_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            patch,
        )
        setattr(_decoder_layer_forward, _PATCHED_ATTR, True)
        patch_layer_forward(layer_cls, _decoder_layer_forward)

    if not getattr(cg_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            cg_cls.forward,
            (
                "self",
                "input_ids",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "labels",
                "use_cache",
                "logits_to_keep",
                "mm_encoder_outputs",
                "kwargs",
            ),
            patch,
        )
        setattr(_conditional_generation_forward, _PATCHED_ATTR, True)
        patch_layer_forward(cg_cls, _conditional_generation_forward)
    cg_cls._supports_skip_logits = True
    register_kernel_warmup(warm_muse_glimmer_kernels)
