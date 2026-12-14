"""Choose which text decoder layers to checkpoint from one fully checkpointed step.

Muse FP8 retention under pressure can round the tensors used by backward.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.utils.checkpoint import CheckpointPolicy
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_float
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.muse_fp8 import MuseFP8Linear
from halo.models.gradient_checkpointing import _declares_non_reentrant, scoped_checkpoint_func
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
SAC_FULL_CHECKPOINT = 0
SAC_SELECTIVE_DOWN_PROJ = 1
SAC_NO_CHECKPOINT = 2
SAC_SELECTIVE_MLP = 3
SAC_SELECTIVE_ALL_PROJ = 4
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
DENSE_ADAPTIVE_SAC_FRACTION = 0.94
DENSE_ADAPTIVE_FP8_FRACTION = 0.96
DENSE_ADAPTIVE_FRAG_MIN_FRACTION = 0.03
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class LayerProfile:
    """Per-layer replay cost and retention bytes for adaptive SAC planning."""

    delta_bytes: int
    input_bytes: int
    replay_ms: float
    selective_bytes: int = 0
    selective_saved_ms: float = 0.0
    selective_eligible: bool = False
    mlp_bytes: int = 0
    mlp_saved_ms: float = 0.0
    all_proj_bytes: int = 0
    all_proj_saved_ms: float = 0.0
    compact_saved_bytes: int = 0
    fp8_gate_saved_bytes: int = 0
    fp8_extra_saved_bytes: int = 0
    fp8_all_proj_bytes: int = 0


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the final
    replay (or optimizer step if that boundary was absent). ``layer_recompute_bytes`` is what a replay leaves (the saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    head_entry_bytes: int | None = None

    def sac_baseline_peak(self, head_workspace_reserve: int) -> int:
        """A chunk can raise the peak only to the extent the observed head did not already use it."""
        entry = self.head_phase_peak if self.head_entry_bytes is None else self.head_entry_bytes
        return max(self.peak, self.backward_peak, self.head_phase_peak, entry + head_workspace_reserve)


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)
    adaptive_sac: bool = False


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    layer_modes: tuple[int, ...] | None = None


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and not ctx.adaptive_sac:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute. The step peak covers
    the embedding gradient and optimizer after the decoder activations are freed."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        _clear_mlp_sac(layer)
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
        mlp = getattr(layer, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
        if down_proj is not None:
            down_proj._halo_selective_cached = False
    return sum(layer.gradient_checkpointing for layer in layers)


def dense_adaptive_sac_budget_bytes(
    step: StepMemory, total_device_bytes: int, ep_group_size: int, *, packed_fp8: bool = False
) -> int:
    """Single-GPU allocation limit after fragmentation and memory outside PyTorch."""
    if ep_group_size > 1:
        return plan_budget_bytes(step, total_device_bytes, ep_group_size)
    frac = env_float("HALO_SAC_DENSE_FRACTION", None)
    minimum = int(total_device_bytes * DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
    frag_reserve = max(step.reserved_peak - step.peak, minimum)
    if frac is None or not 0.50 <= frac <= DENSE_ADAPTIVE_FP8_FRACTION:
        frac = DENSE_ADAPTIVE_FP8_FRACTION if packed_fp8 else DENSE_ADAPTIVE_SAC_FRACTION
        if packed_fp8:
            # The packed default includes the minimum cushion. Charge any excess fragmentation in full.
            frag_reserve -= minimum
    budget = int(total_device_bytes * frac) - max(0, step.non_torch_bytes) - frag_reserve
    return max(0, budget)


def live_sac_budget_bytes(
    measured: StepMemory,
    total_device_bytes: int,
    free_bytes: int,
    reserved_bytes: int,
    ep_group_size: int = 1,
    *,
    adaptive_dense: bool = False,
    packed_fp8: bool = False,
) -> int:
    """Live conservative allocator budget ``C`` using live ``(free, reserved)`` and measured fragmentation."""
    non_torch = max(0, (total_device_bytes - free_bytes) - reserved_bytes)
    live_step = StepMemory(
        peak=measured.peak,
        head_phase_peak=measured.head_phase_peak,
        backward_peak=measured.backward_peak,
        layer_recompute_bytes=measured.layer_recompute_bytes,
        layer_input_bytes=measured.layer_input_bytes,
        reserved_peak=measured.reserved_peak,
        non_torch_bytes=non_torch,
    )
    if adaptive_dense and ep_group_size == 1 and non_torch <= int(total_device_bytes * 0.10):
        return dense_adaptive_sac_budget_bytes(live_step, total_device_bytes, ep_group_size, packed_fp8=packed_fp8)
    return plan_budget_bytes(live_step, total_device_bytes, ep_group_size)


def compute_sac_extra_budget(
    step: StepMemory,
    total_device_bytes: int,
    ep_group_size: int = 1,
    *,
    head_workspace_reserve: int = 0,
    budget_scale: float = 1.0,
    adaptive_dense: bool = False,
    packed_fp8: bool = False,
) -> tuple[int, int]:
    """Allocator budget ``C`` and available extra activation headroom after baseline & optimizer peaks."""
    raw_budget = (
        dense_adaptive_sac_budget_bytes(step, total_device_bytes, ep_group_size, packed_fp8=packed_fp8)
        if adaptive_dense and ep_group_size == 1
        else plan_budget_bytes(step, total_device_bytes, ep_group_size)
    )
    budget_bytes = int(raw_budget * budget_scale)
    baseline_peak = step.sac_baseline_peak(head_workspace_reserve)
    extra_budget = max(0, budget_bytes - baseline_peak)
    return extra_budget, budget_bytes


def sum_sac_extra_bytes(
    profiles: Sequence[LayerProfile],
    layer_modes: Sequence[int],
    *,
    compact_layers: Sequence[bool] | None = None,
) -> int:
    """Total extra activation bytes retained by ``layer_modes`` beyond full checkpointing."""
    total = 0
    for idx, (profile, mode) in enumerate(zip(profiles, layer_modes, strict=True)):
        if mode == SAC_SELECTIVE_DOWN_PROJ:
            total += max(0, profile.selective_bytes)
        elif mode == SAC_SELECTIVE_MLP:
            total += max(0, profile.mlp_bytes)
        elif mode == SAC_SELECTIVE_ALL_PROJ:
            total += max(0, profile.all_proj_bytes)
        elif mode == SAC_NO_CHECKPOINT:
            extra = max(0, profile.delta_bytes)
            if compact_layers is not None and not compact_layers[idx]:
                extra += max(0, profile.compact_saved_bytes)
            total += extra
    return total


def resolve_compact_mode2_layers(
    profiles: Sequence[LayerProfile],
    layer_modes: Sequence[int],
    extra_budget_bytes: int,
) -> tuple[bool, ...]:
    """Keep compact Mode 2 only where full non-compact retention would exceed ``extra_budget_bytes``."""
    n = len(profiles)
    if not compact_mode2_enabled() or n == 0:
        return (False,) * n
    compact = [
        mode == SAC_NO_CHECKPOINT and profile.compact_saved_bytes > 0
        for profile, mode in zip(profiles, layer_modes, strict=True)
    ]
    slack = extra_budget_bytes - sum_sac_extra_bytes(profiles, layer_modes, compact_layers=compact)
    if slack <= 0:
        return tuple(compact)
    candidates = sorted(
        (profile.compact_saved_bytes, idx)
        for idx, (profile, mode, is_compact) in enumerate(zip(profiles, layer_modes, compact, strict=True))
        if mode == SAC_NO_CHECKPOINT and is_compact
    )
    for cost, idx in candidates:
        if cost <= slack:
            compact[idx] = False
            slack -= cost
    return tuple(compact)


def resolve_fp8_retention(
    profiles: tuple[LayerProfile, ...], extra_budget_bytes: int
) -> tuple[tuple[LayerProfile, ...], tuple[bool, ...] | None]:
    """Price compressed backward operands and replay caches only when compact BF16 would force replay."""
    if (
        sum(p.delta_bytes for p in profiles) <= extra_budget_bytes
        or not any(p.fp8_gate_saved_bytes for p in profiles)
        or not env_flag("HALO_MUSE_FP8_RETENTION", True)
    ):
        return profiles, None
    priced = []
    for p in profiles:
        saved = p.fp8_gate_saved_bytes
        if not (p.compact_saved_bytes and 0 < saved < p.mlp_bytes - p.selective_bytes <= p.delta_bytes):
            priced.append(p)
            continue
        # Selective replay owns only projection outputs. A retained layer also owns the backward inputs.
        extra = p.fp8_extra_saved_bytes
        if extra < 0 or saved + extra >= p.delta_bytes or not 0 <= p.fp8_all_proj_bytes <= p.all_proj_bytes:
            priced.append(p)
            continue
        all_proj = p.fp8_all_proj_bytes or (p.all_proj_bytes - saved if p.all_proj_bytes else 0)
        priced.append(
            replace(
                p,
                delta_bytes=p.delta_bytes - saved - extra,
                mlp_bytes=p.mlp_bytes - saved,
                all_proj_bytes=all_proj,
            )
        )
    flags = tuple(a is not b for a, b in zip(priced, profiles, strict=True))
    return (tuple(priced), flags) if any(flags) else (profiles, None)


def solve_sac_knapsack(profiles: Sequence[LayerProfile], extra_budget_bytes: int) -> tuple[int, ...]:
    """Choose the modes that save the most replay time within budget."""
    n = len(profiles)
    if n == 0:
        return ()
    if extra_budget_bytes <= 0:
        return (SAC_FULL_CHECKPOINT,) * n

    if (
        all(p.replay_ms >= 0.0 for p in profiles)
        and sum(max(0, p.delta_bytes) for p in profiles) <= extra_budget_bytes
        and any(p.replay_ms > 0.0 or p.delta_bytes == 0 for p in profiles)
    ):
        return (SAC_NO_CHECKPOINT,) * n

    max_units = 2048
    unit = max(1, extra_budget_bytes // max_units)
    cap = extra_budget_bytes // unit

    dp = [0.0] * (cap + 1)
    choice_table: list[list[int]] = []
    cost_units_per_layer: list[tuple[int, int, int, int, int]] = []

    for p in profiles:
        sel_cost = max(0, p.selective_bytes)
        full_cost = max(0, p.delta_bytes)
        all_cost = max(0, p.all_proj_bytes)
        sel_u = (sel_cost + unit - 1) // unit if sel_cost > 0 else 0
        full_u = (full_cost + unit - 1) // unit if full_cost > 0 else 0
        mlp_u = (p.mlp_bytes + unit - 1) // unit if p.mlp_bytes > 0 else 0
        all_u = (all_cost + unit - 1) // unit if all_cost > 0 else 0
        cost_units_per_layer.append((0, sel_u, full_u, mlp_u, all_u))

        options: list[tuple[int, int, float]] = []
        if p.selective_eligible and p.selective_saved_ms > 0.0 and sel_cost < full_cost and sel_u <= cap:
            options.append((SAC_SELECTIVE_DOWN_PROJ, sel_u, p.selective_saved_ms))
        if p.selective_eligible and sel_cost < p.mlp_bytes < full_cost and p.mlp_saved_ms > 0 and mlp_u <= cap:
            options.append((SAC_SELECTIVE_MLP, mlp_u, p.mlp_saved_ms))
        if p.selective_eligible and p.mlp_bytes < all_cost < full_cost and p.all_proj_saved_ms > 0 and all_u <= cap:
            options.append((SAC_SELECTIVE_ALL_PROJ, all_u, p.all_proj_saved_ms))
        if p.replay_ms > 0.0 and full_u <= cap:
            options.append((SAC_NO_CHECKPOINT, full_u, p.replay_ms))

        new_dp = list(dp)
        row_choice = [SAC_FULL_CHECKPOINT] * (cap + 1)
        for mode, u, gain in options:
            for w in range(u, cap + 1):
                cand = dp[w - u] + gain
                if cand > new_dp[w]:
                    new_dp[w] = cand
                    row_choice[w] = mode
        dp = new_dp
        choice_table.append(row_choice)

    modes = [SAC_FULL_CHECKPOINT] * n
    w = cap
    for i in range(n - 1, -1, -1):
        mode = choice_table[i][w]
        modes[i] = mode
        w -= cost_units_per_layer[i][mode]

    # Greedy exact-byte refill of slack left unused by quantized DP units.
    layer_opts: list[list[tuple[int, int, float]]] = []
    for p in profiles:
        opts: list[tuple[int, int, float]] = [(SAC_FULL_CHECKPOINT, 0, 0.0)]
        sel_cost = max(0, p.selective_bytes)
        full_cost = max(0, p.delta_bytes)
        all_cost = max(0, p.all_proj_bytes)
        if p.selective_eligible and p.selective_saved_ms > 0.0 and sel_cost < full_cost:
            opts.append((SAC_SELECTIVE_DOWN_PROJ, sel_cost, p.selective_saved_ms))
        if p.selective_eligible and sel_cost < p.mlp_bytes < full_cost and p.mlp_saved_ms > 0:
            opts.append((SAC_SELECTIVE_MLP, p.mlp_bytes, p.mlp_saved_ms))
        if p.selective_eligible and p.mlp_bytes < all_cost < full_cost and p.all_proj_saved_ms > 0:
            opts.append((SAC_SELECTIVE_ALL_PROJ, all_cost, p.all_proj_saved_ms))
        if p.replay_ms > 0.0:
            opts.append((SAC_NO_CHECKPOINT, full_cost, p.replay_ms))
        layer_opts.append(opts)

    slack = extra_budget_bytes - sum_sac_extra_bytes(profiles, modes)
    while slack > 0:
        best: tuple[float, int, int, int] | None = None
        for idx, opts in enumerate(layer_opts):
            cur_mode = modes[idx]
            cur_bytes, cur_ms = next((b, ms) for m, b, ms in opts if m == cur_mode)
            for cand_mode, cand_bytes, cand_ms in opts:
                delta_b = cand_bytes - cur_bytes
                delta_ms = cand_ms - cur_ms
                if 0 <= delta_b <= slack and delta_ms > 0.0:
                    score = (delta_ms / delta_b) if delta_b > 0 else float("inf")
                    if best is None or score > best[0]:
                        best = (score, idx, cand_mode, delta_b)
        if best is None:
            break
        _, idx, cand_mode, delta_b = best
        modes[idx] = cand_mode
        slack -= delta_b

    return tuple(modes)


def find_frozen_down_proj_base_weight(layer: nn.Module) -> torch.Tensor | None:
    """Return the frozen ``mlp.down_proj`` base weight tensor for selective checkpointing, or ``None``."""
    mlp = getattr(layer, "mlp", None)
    down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
    if down_proj is None:
        return None
    base = getattr(down_proj, "base_layer", down_proj)
    if isinstance(base, nn.Linear) and not base.weight.requires_grad:
        return base.weight
    return None


def _is_eligible_local_projection(proj: object, *, require_lora: bool = True) -> bool:
    base = getattr(proj, "base_layer", proj)
    if (
        type(base) not in (nn.Linear, MuseFP8Linear)
        or "forward" in base.__dict__
        or base._forward_hooks
        or base._forward_pre_hooks
        or base.weight.requires_grad
        or (base.bias is not None and base.bias.requires_grad)
    ):
        return False
    if getattr(proj, "base_layer", None) is None:
        return (
            not require_lora
            and "forward" not in proj.__dict__
            and not getattr(proj, "_forward_hooks", None)
            and not getattr(proj, "_forward_pre_hooks", None)
        )
    return (
        not getattr(proj, "disable_adapters", False)
        and not getattr(proj, "merged", False)
        and not getattr(proj, "lora_variant", None)
        and hasattr(proj, "lora_A")
        and hasattr(proj, "lora_B")
    )


def local_mlp_projections(layer: nn.Module) -> tuple[nn.Module, ...]:
    """Opt in a patched LoRA MLP with three distinct frozen bases, including packed projections."""
    mlp = getattr(layer, "mlp", None)
    if not getattr(getattr(mlp, "forward", None), "_halo_local_mlp_sac", False):
        return ()
    projections = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    if len({id(p) for p in projections}) != 3:
        return ()
    if not all(_is_eligible_local_projection(proj, require_lora=True) for proj in projections):
        return ()
    return projections


def local_attn_projections(layer: nn.Module) -> tuple[nn.Module, ...]:
    """Opt in a patched attention block's eligible frozen projections (Q/K/V, optional gate, O)."""
    attn = getattr(layer, "self_attn", None)
    if not getattr(getattr(attn, "forward", None), "_halo_local_attn_sac", False):
        return ()
    candidates = [attn.q_proj, attn.k_proj, attn.v_proj]
    gate = getattr(attn, "gate_proj", None)
    if gate is not None:
        candidates.append(gate)
    candidates.append(attn.o_proj)
    if len({id(p) for p in candidates}) != len(candidates):
        return ()
    if not all(_is_eligible_local_projection(proj, require_lora=(proj is not gate)) for proj in candidates):
        return ()
    return tuple(candidates)


def compact_mode2_enabled() -> bool:
    """Enable narrow micro-checkpointing over SiLU/Sigmoid->dropout->lora_A on uncheckpointed layers."""
    return env_flag("HALO_MUSE_COMPACT_MODE2", True)


def _supports_retained_adapter(proj: nn.Module) -> bool:
    if not isinstance(proj.base_layer, MuseFP8Linear) or len(proj.active_adapters) != 1:
        return False
    adapter = proj.active_adapters[0]
    return (
        adapter in proj.lora_A
        and adapter in proj.lora_B
        and isinstance(proj.lora_dropout[adapter], (nn.Dropout, nn.Identity))
        and all(
            type(linear) is nn.Linear
            and linear.weight.dtype == torch.bfloat16
            and linear.bias is None
            and not linear._forward_hooks
            and not linear._forward_pre_hooks
            for linear in (proj.lora_A[adapter], proj.lora_B[adapter])
        )
        and not proj._forward_hooks
        and not proj._forward_pre_hooks
    )


def supports_fp8_gate_retention(layer: nn.Module) -> bool:
    """Only the fused down projection can release the entire packed gate/up allocation."""
    projections = local_mlp_projections(layer)
    if not projections or not fused_glu_enabled():
        return False
    gate, up, down = projections
    config = getattr(layer.mlp, "config", None)
    activation = getattr(config, "hidden_activation", None)
    if activation is None:
        activation = getattr(config, "hidden_act", None)
    return (
        activation in ("silu", "swish")
        and isinstance(gate.base_layer, MuseFP8Linear)
        and gate.base_layer.slab is getattr(up.base_layer, "slab", None)
        and _supports_retained_adapter(down)
        and down.base_layer.supports_gated_projection
        and gate.out_features == up.out_features == down.in_features
    )


def supports_fused_muse_norm(norm: nn.Module) -> bool:
    """Only the unmodified centered norm can be folded into the preceding residual."""
    return (
        "forward" not in norm.__dict__
        and type(norm).forward is getattr(type(norm), "_halo_muse_centered_norm", None)
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
    )


def supports_fp8_projection_retention(layer: nn.Module) -> bool:
    """Check the remaining packed projections and both input norms before charging their savings."""
    attn = local_attn_projections(layer)
    mlp = local_mlp_projections(layer)
    if (
        len(attn) != 5
        or not mlp
        or getattr(layer, "input_layernorm", None) is None
        or getattr(layer, "pre_feedforward_layernorm", None) is None
    ):
        return False
    q, k, v, gate, out = attn
    return (
        all(_supports_retained_adapter(p) for p in (*mlp[:2], q, k, v, out))
        and q.base_layer.slab is k.base_layer.slab is v.base_layer.slab
        and out.base_layer.supports_gated_projection
        and gate.out_features == q.out_features == out.in_features
        and supports_fused_muse_norm(layer.input_layernorm)
        and supports_fused_muse_norm(layer.pre_feedforward_layernorm)
    )


def _clear_mlp_sac(layer: nn.Module) -> None:
    for container_name, attrs in (
        ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ("self_attn", ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")),
    ):
        container = getattr(layer, container_name, None)
        for name in attrs:
            proj = getattr(container, name, None)
            for target in (proj, getattr(proj, "base_layer", None)):
                if getattr(target, "_halo_fp8_retention", False):
                    target._halo_fp8_retention = False
            if (
                getattr(proj, "_halo_local_cache", False)
                or getattr(proj, "_halo_selective_cached", False)
                or getattr(proj, "_halo_compact_mode2", False)
            ):
                proj._halo_local_cache = False
                proj._halo_selective_cached = False
                proj._halo_compact_mode2 = False


def make_down_proj_selective_context_fn(layer: nn.Module) -> Callable | None:
    """Selective checkpoint ``context_fn`` retaining only the frozen ``mlp.down_proj`` base linear output."""
    weight = find_frozen_down_proj_base_weight(layer)
    if weight is None or weight.dtype == torch.float8_e4m3fn:
        return None
    target_ptr = weight.untyped_storage().data_ptr()
    expected_transposed_shape = (weight.shape[1], weight.shape[0])

    def _policy_fn(ctx, op, *args, **kwargs):
        if op in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.bmm.default):
            for arg in args:
                if (
                    isinstance(arg, torch.Tensor)
                    and arg.shape == expected_transposed_shape
                    and arg.untyped_storage().data_ptr() == target_ptr
                ):
                    return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return functools.partial(torch.utils.checkpoint.create_selective_checkpoint_contexts, _policy_fn)


def _wrap_selective_checkpoint_func(base_checkpoint_func: Callable, context_fn: Callable) -> Callable:
    """Wrap ``base_checkpoint_func`` passing ``context_fn`` while preserving ``_ep_scoped`` and ``__wrapped__``."""

    @functools.wraps(base_checkpoint_func)
    def selective_checkpoint(function: Callable, *args, **kwargs):
        kwargs.setdefault("context_fn", context_fn)
        return base_checkpoint_func(function, *args, **kwargs)

    if getattr(base_checkpoint_func, "_ep_scoped", False):
        selective_checkpoint._ep_scoped = True
    return selective_checkpoint


def apply_sac_policy(
    model: torch.nn.Module,
    layer_modes: Sequence[int],
    base_checkpoint_funcs: dict[GradientCheckpointingLayer, Callable] | None = None,
    compact_layers: Sequence[bool] | None = None,
    *,
    fp8_layers: Sequence[bool] | None = None,
    fp8_profiles: Sequence[LayerProfile] | None = None,
) -> tuple[int, int, int]:
    """Apply per-layer SAC modes, preserving installed scoped checkpoint wrappers.

    Returns ``(full_count, selective_count, retained_count)``.
    """
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layer_modes) != len(layers):
        raise ValueError(f"Expected {len(layers)} layer modes, got {len(layer_modes)}.")
    if compact_layers is not None and len(compact_layers) != len(layers):
        raise ValueError(f"Expected {len(layers)} compact flags, got {len(compact_layers)}.")

    if fp8_layers is not None and len(fp8_layers) != len(layers):
        raise ValueError(f"Expected {len(layers)} gate retention flags, got {len(fp8_layers)}.")
    if fp8_profiles is not None and len(fp8_profiles) != len(layers):
        raise ValueError(f"Expected {len(layers)} retention profiles, got {len(fp8_profiles)}.")

    full_count = selective_count = retained_count = 0
    for layer_idx, (layer, mode) in enumerate(zip(layers, layer_modes, strict=True)):
        orig_ckpt = (
            base_checkpoint_funcs[layer]
            if base_checkpoint_funcs is not None and layer in base_checkpoint_funcs
            else getattr(layer, "_halo_base_checkpoint_func", layer._gradient_checkpointing_func)
        )
        if not hasattr(layer, "_halo_base_checkpoint_func"):
            layer._halo_base_checkpoint_func = orig_ckpt

        mlp = getattr(layer, "mlp", None)
        down_proj = getattr(mlp, "down_proj", None) if mlp is not None else None

        _clear_mlp_sac(layer)
        compress = fp8_layers is not None and fp8_layers[layer_idx]
        if compress and not supports_fp8_gate_retention(layer):
            raise ValueError(f"Layer {layer_idx} no longer supports compressed Muse gate retention.")
        extended = compress and mode in (SAC_NO_CHECKPOINT, SAC_SELECTIVE_ALL_PROJ)
        if extended and fp8_profiles is not None:
            profile = fp8_profiles[layer_idx]
            extended = bool(profile.fp8_extra_saved_bytes if mode == SAC_NO_CHECKPOINT else profile.fp8_all_proj_bytes)
        if extended and not supports_fp8_projection_retention(layer):
            raise ValueError(f"Layer {layer_idx} no longer supports compressed Muse projection retention.")
        mlp_projs = (
            local_mlp_projections(layer)
            if mode in (SAC_SELECTIVE_DOWN_PROJ, SAC_SELECTIVE_MLP, SAC_SELECTIVE_ALL_PROJ)
            else ()
        )
        attn_projs = local_attn_projections(layer) if mode == SAC_SELECTIVE_ALL_PROJ else ()
        if mlp_projs and _declares_non_reentrant(orig_ckpt):
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = scoped_checkpoint_func(orig_ckpt)
            cached_projs = mlp_projs[-1:] if mode == SAC_SELECTIVE_DOWN_PROJ else (*mlp_projs, *attn_projs)
            for proj in cached_projs:
                proj._halo_selective_cached = True
                proj._halo_local_cache = True
            if compress and mode != SAC_SELECTIVE_DOWN_PROJ:
                mlp_projs[0].base_layer._halo_fp8_retention = True
                if extended:
                    for proj in (mlp_projs[-1], attn_projs[0], attn_projs[-1]):
                        proj.base_layer._halo_fp8_retention = True
            selective_count += 1
        elif mode == SAC_NO_CHECKPOINT:
            layer.gradient_checkpointing = False
            layer._gradient_checkpointing_func = orig_ckpt
            if down_proj is not None:
                down_proj._halo_selective_cached = False
            use_compact = compact_mode2_enabled() if compact_layers is None else compact_layers[layer_idx]
            if use_compact:
                if local_mlp_projections(layer) and down_proj is not None:
                    down_proj._halo_compact_mode2 = True
                    if compress:
                        down_proj._halo_fp8_retention = True
                if attn_full_projs := local_attn_projections(layer):
                    attn_full_projs[-1]._halo_compact_mode2 = True
                    if extended:
                        for proj in (mlp.gate_proj, attn_full_projs[0], attn_full_projs[-1]):
                            proj._halo_fp8_retention = True
                        attn_full_projs[0].base_layer._halo_fp8_retention = True
            retained_count += 1
        elif mode == SAC_SELECTIVE_DOWN_PROJ:
            context_fn = make_down_proj_selective_context_fn(layer)
            if context_fn is not None and _declares_non_reentrant(orig_ckpt):
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = _wrap_selective_checkpoint_func(orig_ckpt, context_fn)
                if down_proj is not None:
                    down_proj._halo_selective_cached = True
                selective_count += 1
            else:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = orig_ckpt
                if down_proj is not None:
                    down_proj._halo_selective_cached = False
                full_count += 1
        else:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = orig_ckpt
            if down_proj is not None:
                down_proj._halo_selective_cached = False
            full_count += 1
    return full_count, selective_count, retained_count


def sac_summary_every_n(layer_modes: Sequence[int]) -> int:
    """Coarse ``every_n_layers`` tag for ``GradientCheckpointingPlan`` persistence (0=none, 1=any checkpoint)."""
    if all(mode == SAC_NO_CHECKPOINT for mode in layer_modes):
        return CHECKPOINTING_OFF
    return 1
