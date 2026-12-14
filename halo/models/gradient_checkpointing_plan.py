"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.logprobs import logit_chunk_rows
from halo.models.introspection.config_access import text_config
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
DENSE_ADAPTIVE_SAC_FRACTION = 0.94
DENSE_ADAPTIVE_FRAG_MIN_FRACTION = 0.03
EP_BUDGET_FRACTION = 0.75
LOOPED_SAC_FULL_CHECKPOINT_TOKENS = 16384
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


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


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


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
    if not ctx.packed_rows:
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
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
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
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


@dataclass(frozen=True)
class VisitSpec:
    """One forward visit in a looped or plain decoder execution order."""

    visit_index: int
    layer_index: int
    pass_index: int
    is_sliding: bool


@dataclass(frozen=True)
class VisitMeasurement:
    """Step-2 measurement for one visit during fully checkpointed replay."""

    visit_index: int
    layer_index: int
    pass_index: int
    is_sliding: bool
    recompute_bytes: int
    input_bytes: int
    replay_ns: int
    attention_bytes: int = 0
    attention_ns: int = 0

    @property
    def additional_bytes(self) -> int:
        return max(0, self.recompute_bytes - self.input_bytes)


@dataclass(frozen=True)
class LoopedSacPreflight:
    """Shape-aware memory preflight for single-GPU reentrant LoRA looped SAC."""

    batch_size: int
    seq_len: int
    tokens: int
    effective_capacity_bytes: int
    budget_bytes: int
    weights_bytes: int
    optimizer_bytes: int
    checkpoint_inputs_bytes: int
    largest_replay_bytes: int
    head_workspace_bytes: int
    non_torch_bytes: int
    projected_full_checkpoint_bytes: int
    projected_offloaded_bytes: int
    force_full_checkpoint: bool
    offload_checkpoint_inputs: bool


@dataclass(frozen=True)
class LoopedSacPlan:
    """Per-visit retention schedule resolved from step-2 measurements."""

    retain_visits: tuple[bool, ...]
    predicted_peak_bytes: int
    budget_bytes: int
    retained_count: int
    offload_checkpoint_inputs: bool
    retain_attention: tuple[bool, ...] = ()

    @property
    def has_retention(self) -> bool:
        return self.retained_count > 0 or any(self.retain_attention)


def looped_visit_schedule(config) -> tuple[VisitSpec, ...]:
    """Ordered visit schedule across pre-loop, repeated loop passes, and post-loop decoder layers."""
    text = text_config(config)
    passes = layer_passes(config)
    if not passes:
        return ()
    depth = len(passes)
    layer_types = tuple(getattr(text, "layer_types", ()) or ())

    def is_sliding(layer_idx: int) -> bool:
        if layer_idx < len(layer_types):
            return "sliding" in str(layer_types[layer_idx])
        return False

    loop_passes = getattr(text, "loop_num_passes", None) or 1
    loop_start = getattr(text, "loop_layer_index_start", None)
    loop_end = getattr(text, "loop_layer_index_end", None)
    if loop_passes <= 1 or loop_start is None or loop_end is None:
        return tuple(
            VisitSpec(visit_index=i, layer_index=i, pass_index=0, is_sliding=is_sliding(i)) for i in range(depth)
        )

    visits: list[VisitSpec] = []
    for layer_idx in range(loop_start):
        visits.append(VisitSpec(len(visits), layer_idx, 0, is_sliding(layer_idx)))
    for pass_idx in range(loop_passes):
        for layer_idx in range(loop_start, loop_end):
            visits.append(VisitSpec(len(visits), layer_idx, pass_idx, is_sliding(layer_idx)))
    for layer_idx in range(loop_end, depth):
        visits.append(VisitSpec(len(visits), layer_idx, 0, is_sliding(layer_idx)))
    return tuple(visits)


def preflight_looped_sac(
    config,
    *,
    batch_size: int,
    seq_len: int,
    total_device_bytes: int,
    weights_bytes: int,
    optimizer_bytes: int,
    memory_fraction: float = 1.0,
    non_torch_bytes: int = 0,
) -> LoopedSacPreflight:
    """Validate single-GPU looped LoRA memory feasibility before running the step, enabling lossless input offload
    when full checkpointing alone exceeds the 85% conservative budget and rejecting unsafe allocations up front."""
    text = text_config(config)
    tokens = batch_size * seq_len
    effective_capacity = int(total_device_bytes * memory_fraction)
    budget_bytes = max(0, int(effective_capacity * DENSE_BUDGET_FRACTION) - non_torch_bytes)

    hidden_size = int(getattr(text, "hidden_size", 2304))
    num_heads = int(getattr(text, "num_attention_heads", 24))
    rel_extent = int(getattr(text, "rel_extent", None) or getattr(text, "sliding_window_size", 1024) or 1024)
    top_k = int(getattr(text, "num_experts_per_tok", 8))
    moe_intermediate = int(getattr(text, "moe_intermediate_size", 1152))
    unpadded_vocab = int(getattr(text, "unpadded_vocab_size", None) or getattr(text, "vocab_size", 200058))
    loop_passes = int(getattr(text, "loop_num_passes", 1) or 1)
    num_visits = len(looped_visit_schedule(config)) or len(layer_passes(config))

    h_bytes = 2 * tokens * hidden_size
    checkpoint_inputs_bytes = num_visits * 2 * h_bytes + max(0, loop_passes - 1) * 2 * h_bytes
    single_visit_input_bytes = 2 * h_bytes
    largest_replay_bytes = (
        2 * tokens * num_heads * rel_extent
        + 4 * tokens * top_k * moe_intermediate
        + 2 * tokens * top_k * hidden_size
        + 24 * tokens * hidden_size
    )
    chunk_rows = min(max(tokens, 1), logit_chunk_rows(unpadded_vocab))
    head_workspace_bytes = 8 * chunk_rows * unpadded_vocab + 4 * tokens * hidden_size

    projected_full = (
        weights_bytes + optimizer_bytes + checkpoint_inputs_bytes + largest_replay_bytes + head_workspace_bytes
    )
    projected_offloaded = (
        weights_bytes + optimizer_bytes + single_visit_input_bytes + largest_replay_bytes + head_workspace_bytes
    )
    force_full = tokens >= LOOPED_SAC_FULL_CHECKPOINT_TOKENS
    offload_inputs = projected_full > budget_bytes
    if offload_inputs and projected_offloaded > max(0, effective_capacity - non_torch_bytes):
        gib = 1024**3
        raise ValueError(
            f"Single-GPU looped LoRA shape B={batch_size}, T={seq_len} exceeds safe device capacity even with "
            f"lossless checkpoint-input offloading: projected {projected_offloaded / gib:.2f} GiB vs "
            f"{(effective_capacity - non_torch_bytes) / gib:.2f} GiB available capacity "
            f"(weights={weights_bytes / gib:.2f} GiB, replay={largest_replay_bytes / gib:.2f} GiB, "
            f"head={head_workspace_bytes / gib:.2f} GiB)."
        )
    return LoopedSacPreflight(
        batch_size=batch_size,
        seq_len=seq_len,
        tokens=tokens,
        effective_capacity_bytes=effective_capacity,
        budget_bytes=budget_bytes,
        weights_bytes=weights_bytes,
        optimizer_bytes=optimizer_bytes,
        checkpoint_inputs_bytes=checkpoint_inputs_bytes,
        largest_replay_bytes=largest_replay_bytes,
        head_workspace_bytes=head_workspace_bytes,
        non_torch_bytes=non_torch_bytes,
        projected_full_checkpoint_bytes=projected_full,
        projected_offloaded_bytes=projected_offloaded,
        force_full_checkpoint=force_full,
        offload_checkpoint_inputs=offload_inputs,
    )


def looped_sac_allows_retention(preflight: LoopedSacPreflight | None) -> bool:
    """Whether dynamic visit retention may run for this preflight (blocked only when input offloading is required)."""
    return preflight is None or not preflight.offload_checkpoint_inputs


def looped_sac_budget_bytes(
    effective_capacity_bytes: int,
    non_torch_bytes: int,
    peak: int,
    reserved_peak: int,
) -> int:
    """Allocator budget for single-GPU Looped SAC, using additive fragmentation reserve under normal non-torch load."""
    clean_non_torch = max(0, non_torch_bytes)
    if clean_non_torch <= int(effective_capacity_bytes * 0.10):
        raw = os.environ.get("HALO_SAC_DENSE_FRACTION")
        frac = DENSE_ADAPTIVE_SAC_FRACTION
        if raw:
            try:
                parsed = float(raw)
            except ValueError:
                parsed = frac
            if 0.50 <= parsed <= 0.96:
                frac = parsed
        min_frag = int(effective_capacity_bytes * DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
        frag_reserve = max(max(0, reserved_peak - peak), min_frag) if peak > 0 and reserved_peak > 0 else min_frag
        return max(0, int(effective_capacity_bytes * frac) - clean_non_torch - frag_reserve)
    device_share = max(0, int(effective_capacity_bytes * DENSE_BUDGET_FRACTION) - clean_non_torch)
    if peak > 0 and reserved_peak > 0:
        return device_share * peak // max(reserved_peak, peak, 1)
    return device_share


def select_retained_visits(
    visits: list[VisitMeasurement] | tuple[VisitMeasurement, ...],
    *,
    head_phase_peak: int,
    backward_peak: int,
    base_peak: int,
    budget_bytes: int,
    offload_checkpoint_inputs: bool = False,
    force_full_checkpoint: bool = False,
) -> LoopedSacPlan:
    """Price each attention result and the rest of its visit by measured replay time per extra byte."""
    count = len(visits)
    peak = max(head_phase_peak, backward_peak, base_peak)
    if count == 0 or offload_checkpoint_inputs or peak > budget_bytes:
        return LoopedSacPlan(
            retain_visits=(False,) * count,
            predicted_peak_bytes=peak,
            budget_bytes=budget_bytes,
            retained_count=0,
            offload_checkpoint_inputs=offload_checkpoint_inputs,
            retain_attention=(False,) * count,
        )

    all_extra = sum(visit.additional_bytes for visit in visits)
    max_recompute = max((visit.recompute_bytes for visit in visits), default=0)
    all_retained_peak = max(head_phase_peak + all_extra, backward_peak + all_extra - max_recompute, base_peak)
    if all_retained_peak <= budget_bytes:
        return LoopedSacPlan(
            retain_visits=(True,) * count,
            predicted_peak_bytes=all_retained_peak,
            budget_bytes=budget_bytes,
            retained_count=count,
            offload_checkpoint_inputs=False,
            retain_attention=(False,) * count,
        )

    options: list[tuple[VisitMeasurement, bool]] = []
    for visit in visits:
        if visit.attention_bytes > 0 and visit.attention_ns > 0:
            options.append((visit, False))
        if not force_full_checkpoint:
            options.append((visit, True))

    def priority(option: tuple[VisitMeasurement, bool]) -> tuple[float, int, int]:
        visit, whole = option
        if not whole:
            return visit.attention_ns / visit.attention_bytes, visit.attention_ns, -visit.visit_index
        extra, ns = visit.additional_bytes, visit.replay_ns
        if 0 < visit.attention_bytes < extra and visit.attention_ns * extra > ns * visit.attention_bytes:
            extra -= visit.attention_bytes
            ns = max(0, ns - visit.attention_ns)
        return ns / extra if extra else float("inf"), ns, -visit.visit_index

    retained = [False] * count
    attention = [False] * count
    for visit, whole in sorted(options, key=priority, reverse=True):
        index = visit.visit_index
        if retained[index]:
            continue
        extra = visit.additional_bytes if whole else visit.attention_bytes
        if attention[index]:
            extra -= visit.attention_bytes
        if peak + extra <= budget_bytes:
            retained[index], attention[index] = whole, not whole
            peak += extra

    return LoopedSacPlan(
        retain_visits=tuple(retained),
        predicted_peak_bytes=peak,
        budget_bytes=budget_bytes,
        retained_count=sum(retained),
        offload_checkpoint_inputs=False,
        retain_attention=tuple(attention),
    )
