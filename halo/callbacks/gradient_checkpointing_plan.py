"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.kernels.muse_fp8 import MuseFP8Linear, MuseFP8Workspace, retain_muse_fp8_transposes
from halo.kernels.muse_head_ce import DEFAULT_HEAD_CHUNK_ROWS
from halo.models.families.muse_decoder_graph import MuseDecoderGraph, allows_muse_graph
from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    DENSE_ADAPTIVE_FRAG_MIN_FRACTION,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    GradientCheckpointingPlan,
    LayerProfile,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_sac_policy,
    candidate_policies,
    compact_mode2_enabled,
    compute_sac_extra_budget,
    find_frozen_down_proj_base_weight,
    fingerprint_mismatches,
    live_sac_budget_bytes,
    local_attn_projections,
    local_mlp_projections,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_compact_mode2_layers,
    resolve_fp8_retention,
    resolve_policy,
    sac_summary_every_n,
    solve_sac_knapsack,
    sum_sac_extra_bytes,
    supports_fp8_gate_retention,
    supports_fp8_projection_retention,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    reserved: Callable[[], int] | None = None
    free_total: Callable[[], tuple[int, int]] | None = None


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max(0, (total - free) - torch.cuda.memory_reserved())


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
    torch.cuda.memory_reserved,
    torch.cuda.mem_get_info,
)


def _extract_input_shape(args, kwargs) -> tuple[int, int]:
    """Return ``(tokens, seq_len)`` from backbone or layer forward arguments, or ``(0, 0)``."""
    tensor = None
    if args and isinstance(args[0], torch.Tensor):
        tensor = args[0]
    elif isinstance(kwargs, dict):
        for key in ("input_ids", "inputs_embeds", "hidden_states"):
            val = kwargs.get(key)
            if isinstance(val, torch.Tensor):
                tensor = val
                break
    if tensor is None:
        return 0, 0
    if tensor.dim() >= 2:
        return int(tensor.shape[0]) * int(tensor.shape[1]), int(tensor.shape[1])
    if tensor.dim() == 1:
        return int(tensor.shape[0]), int(tensor.shape[0])
    return 0, 0


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the final replay.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(
        self,
        model,
        reader: MemoryReader,
        *,
        collect_layer_profiles: bool = False,
        timer_ms: Callable[[], float] | None = None,
    ):
        self._reader = reader
        self._collect_layer_profiles = collect_layer_profiles
        self._record_profile = False
        self._timer_ms = timer_ms
        self._head_phase_peak = 0
        packed = collect_layer_profiles and any(isinstance(m, MuseFP8Linear) for m in model.modules())
        self._head_entry_bytes: int | None = 0 if packed else None
        self._backward_peak: int | None = None
        self._before_final_replay: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._alloc_at_fwd_start: int | None = None
        self._observed_tokens = 0
        self._observed_seq_len = 0
        self._layer_input_bytes: dict[int, int] = {}
        self._layer_recompute: dict[int, tuple[int, Any, Any, bool]] = {}
        self._down_proj_recompute: dict[int, tuple[int, Any, Any, bool]] = {}
        self._down_proj_pending_start: dict[int, tuple[Any, bool]] = {}
        self._down_proj_handles: list[Any] = []
        self._o_proj_recompute: dict[int, tuple[int, Any, Any, bool]] = {}
        self._o_proj_pending_start: dict[int, tuple[Any, bool]] = {}
        self._compact_mode2_saved: dict[int, int] = {}
        self._has_cuda_events = False
        self._pair_modules: list[torch.nn.Module] = []
        self._pair_events: dict[int, tuple[int, Any, Any, bool]] = {}
        self._gate_savings: dict[int, int] = {}
        self._fp8_cache_bytes: dict[int, int] = {}
        self._fp8_extra_savings: dict[int, int] = {}
        self._attn_pair_events: dict[int, tuple[int, Any, Any, bool]] = {}

        self._layers = plan_layers(model)
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in self._layers}
        for idx, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(idx, checkpoint)
            if collect_layer_profiles and find_frozen_down_proj_base_weight(layer) is not None:
                if projections := local_mlp_projections(layer):
                    gate = projections[0]
                    gate._halo_measure_pair = functools.partial(self._measure_pair, idx, self._pair_events)
                    self._pair_modules.append(gate)
                if attn_projs := local_attn_projections(layer):
                    q_proj = attn_projs[0]
                    q_proj._halo_measure_pair = functools.partial(self._measure_pair, idx, self._attn_pair_events)
                    self._pair_modules.append(q_proj)
                    o_proj = attn_projs[-1]
                    o_base = getattr(o_proj, "base_layer", o_proj)
                    self._install_linear_recompute_hooks(
                        idx, o_base, self._o_proj_pending_start, self._o_proj_recompute
                    )
                down_proj = layer.mlp.down_proj
                base = getattr(down_proj, "base_layer", down_proj)
                self._install_linear_recompute_hooks(
                    idx, base, self._down_proj_pending_start, self._down_proj_recompute
                )

        self.layer_profiles: tuple[LayerProfile, ...] = ()
        self.observed_tokens = 0
        self.observed_seq_len = 0
        self.alloc_at_fwd_start = 0

        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    @staticmethod
    def _unique_storage_bytes(outputs) -> int:
        seen: set[int] = set()
        total = 0
        for o in outputs:
            if isinstance(o, torch.Tensor):
                storage = o.untyped_storage()
                ptr = storage.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    total += storage.nbytes()
        return total

    @staticmethod
    def _fp8_bytes(tensor: torch.Tensor) -> int:
        rows = tensor.numel() // tensor.size(-1)
        return tensor.numel() * torch.float8_e4m3fn.itemsize + rows * torch.float32.itemsize

    def _measure_pair(self, idx, target_map, run, x, bases):
        """Bracket grouped frozen base GEMMs, deduplicating shared output storage."""
        if not self._record_profile or not in_backward_pass() or len(bases) < 2:
            return run(x, bases)
        use_cuda_evt = x.is_cuda and self._timer_ms is None
        start = self._timestamp(use_cuda_evt)
        outputs = run(x, bases)
        end = self._timestamp(use_cuda_evt)
        storage = self._unique_storage_bytes(outputs)
        target_map[idx] = (storage, start, end, use_cuda_evt)
        if isinstance(bases[0], MuseFP8Linear):
            packed = sum(self._fp8_bytes(o) for o in outputs)
            self._fp8_cache_bytes[idx] += packed
            # Each group saves its clean input. The preceding norm can also release its BF16 residual.
            clean = x.nbytes - self._fp8_bytes(x)
            if target_map is self._pair_events and bases[0].slab.gate_up:
                self._gate_savings[idx] = max(0, min(storage, sum(o.nbytes for o in outputs)) - packed)
                self._fp8_extra_savings[idx] += 2 * clean
            elif target_map is self._attn_pair_events:
                # Only the fused CUDA input norm saves the BF16 layer input. Eager RMSNorm widens it first.
                inputs = 2 * clean if x.is_cuda else clean
                # The gate storage can be released, but attention backward can still pin its BF16 output.
                gate = outputs[-1]
                self._fp8_extra_savings[idx] += inputs + gate.nbytes - 2 * self._fp8_bytes(gate)
                q, k = outputs[:2]
                if q.is_cuda and k.is_cuda:
                    # Only retained backward owns these rows. Projection replay still scales per token.
                    head_dim = self._layers[idx].self_attn.head_dim
                    self._fp8_extra_savings[idx] += sum(
                        t.nbytes - self._fp8_bytes(t.unflatten(-1, (-1, head_dim))) for t in (q, k)
                    )
        return outputs

    def _timestamp(self, use_cuda_evt: bool):
        if not use_cuda_evt:
            return self._timer_ms() if self._timer_ms is not None else time.perf_counter() * 1000.0
        evt = torch.cuda.Event(enable_timing=True)
        evt.record()
        self._has_cuda_events = True
        return evt

    @staticmethod
    def _elapsed(start, end, is_event: bool) -> float:
        return float(start.elapsed_time(end)) if is_event else max(0.0, float(end - start))

    def _install_linear_recompute_hooks(
        self, layer_idx: int, base_linear: torch.nn.Module, pending_map: dict, recompute_map: dict
    ) -> None:
        def pre_hook(_mod, args):
            if not self._record_profile or not in_backward_pass():
                return
            if args and isinstance(args[0], torch.Tensor) and args[0].numel() > 0:
                self._compact_mode2_saved[layer_idx] = (
                    self._compact_mode2_saved.get(layer_idx, 0) + args[0].nbytes
                )
            use_cuda_evt = (
                self._timer_ms is None
                and torch.cuda.is_available()
                and any(isinstance(a, torch.Tensor) and a.is_cuda for a in args)
            )
            pending_map[layer_idx] = (self._timestamp(use_cuda_evt), use_cuda_evt)

        def post_hook(_mod, _args, output):
            if not in_backward_pass():
                return
            pending = pending_map.pop(layer_idx, None)
            if pending is None:
                return
            start_token, use_cuda_evt = pending
            out_bytes = output.untyped_storage().nbytes() if isinstance(output, torch.Tensor) else 0
            recompute_map[layer_idx] = (out_bytes, start_token, self._timestamp(use_cuda_evt), use_cuda_evt)
            if isinstance(_mod, MuseFP8Linear):
                # The single-projection output is also the input saved by its residual norm.
                packed = self._fp8_bytes(output)
                self._fp8_cache_bytes[layer_idx] += packed
                self._fp8_extra_savings[layer_idx] += output.nbytes - packed

        self._down_proj_handles.append(base_linear.register_forward_pre_hook(pre_hook))
        self._down_proj_handles.append(base_linear.register_forward_hook(post_hook))

    def mark_backward_end(self) -> None:
        """Only the part of backward still holding decoder activations grows when checkpoints are removed."""
        self._backward_peak = self._reader.peak() if self._before_final_replay is None else self._before_final_replay

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for handle in self._down_proj_handles:
            handle.remove()
        self._down_proj_handles.clear()
        for gate in self._pair_modules:
            del gate._halo_measure_pair
        self._pair_modules.clear()
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None

        if self._has_cuda_events and torch.cuda.is_available():
            torch.cuda.synchronize()

        if self._collect_layer_profiles:
            profiles: list[LayerProfile] = []
            for idx, (layer, ckpt_fn) in enumerate(self._checkpoint_funcs.items()):
                input_bytes_i = self._layer_input_bytes.get(idx, self._layer_input)
                rec = self._layer_recompute.get(idx)
                if rec is not None:
                    delta_alloc_i, t_start, t_end, is_evt = rec
                    replay_ms = self._elapsed(t_start, t_end, is_evt)
                    d_i = max(0, delta_alloc_i - input_bytes_i)
                else:
                    d_i = 0
                    replay_ms = 0.0

                compact_saved = self._compact_mode2_saved.get(idx, 0) if compact_mode2_enabled() else 0
                d_i = max(0, d_i - compact_saved)

                down_rec = self._down_proj_recompute.get(idx)
                if down_rec is not None and _declares_non_reentrant(ckpt_fn):
                    sel_bytes, d_start, d_end, d_is_evt = down_rec
                    down_ms = self._elapsed(d_start, d_end, d_is_evt)
                    mlp_bytes, mlp_saved_ms = 0, 0.0
                    if pair := self._pair_events.get(idx):
                        pair_bytes, start, end, is_event = pair
                        mlp_bytes = pair_bytes + sel_bytes
                        mlp_saved_ms = min(replay_ms, down_ms + self._elapsed(start, end, is_event))
                    all_proj_bytes, all_proj_saved_ms = 0, 0.0
                    if mlp_bytes > 0 and (attn_pair := self._attn_pair_events.get(idx)) and (
                        o_rec := self._o_proj_recompute.get(idx)
                    ):
                        attn_bytes, a_start, a_end, a_is_evt = attn_pair
                        o_bytes, o_start, o_end, o_is_evt = o_rec
                        o_ms = self._elapsed(o_start, o_end, o_is_evt)
                        all_proj_bytes = mlp_bytes + attn_bytes + o_bytes
                        all_proj_saved_ms = min(replay_ms, mlp_saved_ms + o_ms + self._elapsed(a_start, a_end, a_is_evt))
                    gate_saved = self._gate_savings.get(idx, 0) if supports_fp8_gate_retention(layer) else 0
                    extended = gate_saved and all_proj_bytes and supports_fp8_projection_retention(layer)
                    profiles.append(
                        LayerProfile(
                            delta_bytes=d_i,
                            input_bytes=input_bytes_i,
                            replay_ms=replay_ms,
                            mlp_bytes=mlp_bytes,
                            mlp_saved_ms=mlp_saved_ms,
                            selective_bytes=sel_bytes,
                            selective_saved_ms=min(replay_ms, down_ms) if replay_ms > 0.0 else down_ms,
                            selective_eligible=True,
                            all_proj_bytes=all_proj_bytes,
                            all_proj_saved_ms=all_proj_saved_ms,
                            compact_saved_bytes=compact_saved,
                            fp8_gate_saved_bytes=gate_saved,
                            fp8_extra_saved_bytes=self._fp8_extra_savings[idx] if extended else 0,
                            fp8_all_proj_bytes=self._fp8_cache_bytes[idx] if extended else 0,
                        )
                    )
                else:
                    profiles.append(
                        LayerProfile(
                            delta_bytes=d_i,
                            input_bytes=input_bytes_i,
                            replay_ms=replay_ms,
                            compact_saved_bytes=compact_saved,
                        )
                    )
            self.layer_profiles = tuple(profiles)
            self.observed_tokens = self._observed_tokens
            self.observed_seq_len = self._observed_seq_len
            self.alloc_at_fwd_start = 0 if self._alloc_at_fwd_start is None else self._alloc_at_fwd_start

        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            head_entry_bytes=self._head_entry_bytes,
        )

    def _measuring(self, layer_idx: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, layer_idx, function), *args, **kwargs)

        return measuring

    def _measure(self, layer_idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            self._before_final_replay = None
            if self._collect_layer_profiles and self._alloc_at_fwd_start is None:
                self._alloc_at_fwd_start = self._reader.allocated()
            if args and isinstance(args[0], torch.Tensor):
                nbytes = args[0].untyped_storage().nbytes()
                if not self._collect_layer_profiles:
                    self._layer_input = nbytes
                elif (shape := _extract_input_shape(args, kwargs)) >= (self._observed_tokens, self._observed_seq_len):
                    # Keep one real shape. A smaller final microbatch must not reprice the larger one's plan.
                    self._observed_tokens, self._observed_seq_len = shape
                    self._layer_input = nbytes
                    self._layer_input_bytes[layer_idx] = nbytes
            output = function(*args, **kwargs)
            if self._head_entry_bytes is not None and layer_idx == len(self._checkpoint_funcs) - 1:
                self._head_entry_bytes = max(self._head_entry_bytes, self._reader.allocated())
            return output
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        # Once only layer zero remains, its own saved tensors replace its replay and every higher
        # layer's are gone. The whole-step peak still covers this layer, embedding gradients and Adam.
        if layer_idx == 0 and (len(self._recompute) + 1) % len(self._checkpoint_funcs) == 0:
            self._before_final_replay = self._reader.peak()

        start = self._reader.allocated()
        self._record_profile = self._collect_layer_profiles and _extract_input_shape(args, kwargs) == (
            self._observed_tokens, self._observed_seq_len
        )
        if self._record_profile:
            use_cuda_evt = (
                self._timer_ms is None
                and torch.cuda.is_available()
                and any(isinstance(a, torch.Tensor) and a.is_cuda for a in args)
            )
            # Match the retained-byte delta of this microbatch, even under gradient accumulation.
            self._compact_mode2_saved[layer_idx] = 0
            self._fp8_cache_bytes[layer_idx] = 0
            self._fp8_extra_savings[layer_idx] = 0
            t0 = self._timestamp(use_cuda_evt)

        output = function(*args, **kwargs)
        delta = self._reader.allocated() - start
        self._recompute.append(delta)

        if self._record_profile:
            self._layer_recompute[layer_idx] = (delta, t0, self._timestamp(use_cuda_evt), use_cuda_evt)
            self._record_profile = False
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    if raw.get("layer_modes") is not None:
        raw["layer_modes"] = tuple(raw["layer_modes"])
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    adaptive_sac: bool = False,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        adaptive_sac=adaptive_sac,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
        timer_ms: Callable[[], float] | None = None,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self._timer_ms = timer_ms
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._reprobe_pending = False
        self._invalidated_in_step = False
        self._backbone_hook_handle = None
        self._head_hook_handle = None
        self._base_checkpoint_funcs: dict = {}
        self._layer_profiles: tuple[LayerProfile, ...] = ()
        self._bf16_profiles: tuple[LayerProfile, ...] = ()
        self._bf16_bytes = 0
        self._bf16_subbatch = False
        self._upgrade_budget: int | None = None
        self._fp8_layers: tuple[bool, ...] | None = None
        self._measured_step: StepMemory | None = None
        self._measured_tokens = 0
        self._measured_seq_len = 0
        self._baseline_delta_from_fwd_start = 0
        self._planned_extra_bytes = 0
        self._compact_layers: tuple[bool, ...] = ()
        self._head_reserve = 0
        self._fp8_transpose_capacity = 0
        self._fp8_spare_bytes: int | None = None
        self._fp8_step_start: int | None = None
        self._fp8_head_floor = 0
        self._fp8_peak_delta: int | None = None
        self._fp8_last_budget = 0
        self._transpose_bytes = 0
        self._fp8_workspace: MuseFP8Workspace | None = None
        self._graph: MuseDecoderGraph | None = None
        self._graph_pending = False

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and (self._steps_begun == MEASURE_STEP or self._reprobe_pending):
            self._reprobe_pending = False
            self._probe = StepMemoryProbe(
                model,
                self.reader,
                collect_layer_profiles=self.context.adaptive_sac,
                timer_ms=self._timer_ms,
            )

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def _release_transposes(self, *, resume: bool = False) -> None:
        self._release_graph()
        if not resume:
            self._fp8_spare_bytes = None
            self._fp8_peak_delta = None
        self._fp8_step_start = None
        self._fp8_head_floor = 0
        self._fp8_last_budget = 0
        self._transpose_bytes = 0
        if self._fp8_workspace is not None:
            self._fp8_workspace.clear_transposes()
            self._fp8_workspace = None

    def _release_graph(self) -> None:
        self._graph_pending = False
        if self._graph is not None:
            self._graph.close()
            self._graph = None

    def _resolve_compact(self, modes, budget):
        # Restore compact FP8 gates only from the live budget. With no measured saving the probe already priced them.
        return resolve_compact_mode2_layers(self._layer_profiles, modes, 0 if self._fp8_transpose_capacity else budget)

    def _resolve_modes(self, budget):
        # Compare measured replay savings at the full activation budget. No transpose has a prior claim.
        self._layer_profiles, self._fp8_layers = self._bf16_profiles, None
        if self._fp8_transpose_capacity:
            self._layer_profiles, self._fp8_layers = resolve_fp8_retention(self._bf16_profiles, budget)
        modes = solve_sac_knapsack(self._layer_profiles, budget)
        self._upgrade_budget = None
        if self._fp8_layers:
            # A recovered budget can buy another retained layer before all BF16 layers fit.
            used = sum_sac_extra_bytes(self._layer_profiles, modes)
            self._upgrade_budget = self._bf16_bytes
            for p, mode in zip(self._layer_profiles, modes, strict=True):
                if mode != SAC_NO_CHECKPOINT:
                    threshold = used + p.delta_bytes - sum_sac_extra_bytes((p,), (mode,))
                    if budget < threshold < self._upgrade_budget:
                        self._upgrade_budget = threshold
        return modes

    def _observe_fp8_peak(self) -> None:
        """Price an unchanged SAC plan at the largest shape, excluding transposes already live at entry."""
        start, self._fp8_step_start = self._fp8_step_start, None
        if start is None:
            return
        delta = self.reader.peak() - start
        if delta > 0:
            self._fp8_peak_delta = max(
                self._fp8_peak_delta or 0, self._baseline_delta_from_fwd_start, self._fp8_head_floor, delta
            )
        self._fp8_head_floor = 0

    def _reserve_fp8_storage(self, model, cap: int, allocated: int, available: int, planned: int) -> int:
        """Reserve transposes and dropout copies first. Only the remaining slack can fund graph capture."""
        if (self._graph is not None or self._graph_pending) and not allows_muse_graph(
            self._measured_tokens, self._measured_seq_len
        ):
            self._release_graph()
        if self._fp8_spare_bytes is None:
            return allocated
        needed = self._fp8_peak_delta if self._fp8_peak_delta is not None else planned
        base = max(0, allocated - self._transpose_bytes)
        reserve = int(self.total_device_bytes * DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
        spare = min(
            self._fp8_spare_bytes + planned - needed,
            cap - base - needed,
            self._transpose_bytes + max(0, available - reserve),
        )
        if spare <= 0:
            if self._graph_pending:
                logger.info("Muse decoder graph skipped because the activation plan used all spare memory.")
            if self._fp8_workspace is not None or self._graph is not None:
                self._release_transposes(resume=True)
                return self.reader.allocated()
            return allocated
        workspace = self._fp8_workspace
        can_grow = workspace is None or not workspace.group_input_bytes_per_token
        resize = spare < self._transpose_bytes or (can_grow and spare > self._fp8_last_budget)
        if resize:
            if self._graph is not None:
                self._release_graph()
            self._fp8_step_start = None
            self._fp8_head_floor = 0
            self._fp8_last_budget = spare
            self._fp8_workspace = workspace = retain_muse_fp8_transposes(model, spare)
            allocated = self.reader.allocated()
            if workspace is None:
                self._transpose_bytes = 0
                return allocated
            # Allocator rounding can charge more than the tensors' logical sizes.
            self._transpose_bytes = max(workspace.retained_bytes, allocated - base)
            if self._transpose_bytes > spare:
                self._release_transposes()
                if is_global_main_process():
                    logger.info("Adaptive SAC released Muse FP8 transposes after allocator rounding exceeded spare memory.")
                return self.reader.allocated()
        if workspace is None:
            return allocated
        remaining = spare - self._transpose_bytes
        gate_bytes = workspace.gated_input_bytes_per_token * self._measured_tokens if any(self._compact_layers) else 0
        group_bytes = workspace.group_input_bytes_per_token * self._measured_tokens
        gated = 0 < gate_bytes <= remaining
        if gated:
            remaining -= gate_bytes
        grouped = 0 < group_bytes <= remaining
        if grouped:
            remaining -= group_bytes
        changed = (gated, grouped) != (workspace.retain_gated_inputs, workspace.retain_group_inputs)
        if self._graph is not None and (changed or max(self._graph.reserve, self._graph.resident_bytes) > remaining):
            self._release_graph()
        if (resize or changed) and is_global_main_process():
            logger.info(
                f"Adaptive SAC retained {self._transpose_bytes / 2**30:.2f} GiB of Muse FP8 transposes "
                f"and budgeted {(gate_bytes if gated else 0) / 2**30:.2f} GiB for gated and "
                f"{(group_bytes if grouped else 0) / 2**30:.2f} GiB for grouped dropout outputs."
            )
        workspace.retain_gated_inputs = gated
        workspace.retain_group_inputs = grouped
        if self._graph_pending:
            self._graph_pending = False
            if workspace.stream is not None and self.plan is not None:
                self._graph = MuseDecoderGraph.install(
                    backbone_with_layers(base_transformers_model(model)),
                    self.plan.layer_modes,
                    self._layer_profiles,
                    workspace,
                    remaining,
                    reserve,
                    tokens=self._measured_tokens,
                    seq_len=self._measured_seq_len,
                )
        return allocated

    def _install_backbone_pre_hook(self, model) -> None:
        if self._backbone_hook_handle is not None:
            return
        backbone = backbone_with_layers(base_transformers_model(model))
        if backbone is None:
            return

        def pre_hook(module, hook_args, hook_kwargs):
            if in_backward_pass():
                return
            if not (module.training and torch.is_grad_enabled()):
                self._release_transposes(resume=True)
                return
            if self.plan is None or self._invalidated_in_step:
                return
            if self._graph is not None and (
                getattr(module, "_halo_muse_graph", None) is not self._graph or self.plan.layer_modes != self._graph.modes
            ):
                self._release_graph()
            cur_tokens, cur_seq = _extract_input_shape(hook_args, hook_kwargs)
            if cur_tokens > self._measured_tokens or cur_seq > self._measured_seq_len:
                self._release_transposes()
                apply_sac_policy(
                    model,
                    (SAC_FULL_CHECKPOINT,) * len(self._layer_profiles),
                    base_checkpoint_funcs=self._base_checkpoint_funcs,
                )
                self._invalidated_in_step = True
                if is_global_main_process():
                    logger.info(
                        f"Adaptive SAC invalidated before shape growth "
                        f"({cur_tokens} tokens, seq={cur_seq} > measured {self._measured_tokens} tokens, "
                        f"seq={self._measured_seq_len}); falling back to full checkpointing and scheduling replan."
                    )
                return

            if (
                self.reader.free_total is not None
                and self.reader.reserved is not None
                and self._measured_step is not None
                and self.plan.layer_modes is not None
            ):
                free, total = self.reader.free_total()
                reserved = self.reader.reserved()
                allocated = self.reader.allocated()
                available = free + max(0, reserved - allocated)
                if self._graph is not None:
                    # Graph-resident buffers are charged once, against the post-activation reserve.
                    available += self._graph.resident_bytes
                    allocated = max(0, allocated - self._graph.resident_bytes)
                scaled_cap = live_sac_budget_bytes(
                    self._measured_step,
                    total,
                    free,
                    reserved,
                    self.context.ep_group_size,
                    adaptive_dense=self.context.adaptive_sac and self.context.ep_group_size == 1,
                    packed_fp8=bool(self._fp8_transpose_capacity),
                )
                needed_bytes = self._baseline_delta_from_fwd_start + self._planned_extra_bytes
                # A measured peak can leave room for more layers than the sum of independent probe charges.
                # Use that difference for upgrades before letting the transpose cache grow.
                recovered = max(0, needed_bytes - self._fp8_peak_delta) if self._fp8_peak_delta is not None else 0
                remaining_headroom = scaled_cap - max(0, allocated - self._transpose_bytes)
                if self._fp8_layers and 0 < cur_tokens < self._measured_tokens:
                    # A short microbatch can fit every BF16 layer. Keep the full-size baseline and head reserve.
                    extra = remaining_headroom - self._baseline_delta_from_fwd_start
                    if self._bf16_bytes * cur_tokens <= extra * self._measured_tokens:
                        if not self._bf16_subbatch:
                            self._release_transposes(resume=True)
                            apply_sac_policy(
                                model,
                                (SAC_NO_CHECKPOINT,) * len(self._bf16_profiles),
                                base_checkpoint_funcs=self._base_checkpoint_funcs,
                            )
                            self._bf16_subbatch = True
                        return
                if self._bf16_subbatch:
                    apply_sac_policy(
                        model,
                        self.plan.layer_modes,
                        base_checkpoint_funcs=self._base_checkpoint_funcs,
                        compact_layers=self._compact_layers,
                        fp8_layers=self._fp8_layers,
                        fp8_profiles=self._layer_profiles,
                    )
                    self._bf16_subbatch = False
                pressure = remaining_headroom < needed_bytes - recovered
                if pressure:
                    recovered = 0
                live_budget = max(0, remaining_headroom - self._baseline_delta_from_fwd_start + recovered)
                upgrade = self._upgrade_budget is not None and live_budget >= self._upgrade_budget
                if pressure or upgrade:
                    self._release_transposes(resume=True)
                    old_flags = self._fp8_layers
                    new_modes = self._resolve_modes(live_budget)
                    new_compact = self._resolve_compact(new_modes, live_budget)
                    if (
                        new_modes != self.plan.layer_modes
                        or new_compact != self._compact_layers
                        or old_flags != self._fp8_layers
                    ):
                        apply_sac_policy(
                            model,
                            new_modes,
                            base_checkpoint_funcs=self._base_checkpoint_funcs,
                            compact_layers=new_compact,
                            fp8_layers=self._fp8_layers,
                            fp8_profiles=self._layer_profiles,
                        )
                        self._compact_layers = new_compact
                        self.plan = replace(
                            self.plan,
                            layer_modes=new_modes,
                            every_n_layers=sac_summary_every_n(new_modes),
                        )
                        self._planned_extra_bytes = sum_sac_extra_bytes(
                            self._layer_profiles, new_modes, compact_layers=new_compact
                        )
                        # Charge every added activation byte. The next equal-shape peak can reduce this allowance.
                        self._fp8_peak_delta = (
                            self._baseline_delta_from_fwd_start + self._planned_extra_bytes - recovered
                            if upgrade and recovered
                            else None
                        )
                        if self._fp8_spare_bytes is not None:
                            self._fp8_spare_bytes = max(0, live_budget - recovered - self._planned_extra_bytes)
                        if is_global_main_process():
                            gib = 2**30
                            logger.info(
                                f"Adaptive SAC repriced activations at {live_budget / gib:.2f} GiB, "
                                f"retained={new_modes.count(SAC_NO_CHECKPOINT)}, FP8 gates={bool(self._fp8_layers)}."
                            )
                elif self._fp8_spare_bytes is not None:
                    same_shape = (cur_tokens, cur_seq) == (self._measured_tokens, self._measured_seq_len)
                    if not same_shape:
                        self._release_graph()
                    allocated = self._reserve_fp8_storage(model, scaled_cap, allocated, available, needed_bytes)
                    self._graph_pending = False
                    if (
                        same_shape
                        and self._graph is None
                        and (self._fp8_workspace is None or not (
                            self._fp8_workspace.retain_group_inputs or self._fp8_workspace.retain_gated_inputs
                        ))
                        and (self._fp8_step_start is None or allocated < self._fp8_step_start)
                    ):
                        self._fp8_step_start = allocated

        self._backbone_hook_handle = backbone.register_forward_pre_hook(pre_hook, with_kwargs=True)
        if self._fp8_transpose_capacity and self._head_reserve:
            self._head_hook_handle = backbone.register_forward_hook(self._observe_head_entry)

    def _observe_head_entry(self, _module, _args, _output) -> None:
        """Cover a full logits chunk even if this microbatch has few active labels."""
        if self._fp8_step_start is not None and not in_backward_pass():
            floor = self.reader.allocated() - self._fp8_step_start + self._head_reserve
            self._fp8_head_floor = max(self._fp8_head_floor, floor)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._invalidated_in_step:
            self._invalidated_in_step = False
            self.plan = None
            self._reprobe_pending = True
            return
        if self._probe is None:
            self._observe_fp8_peak()
            return
        probe = self._probe
        reading, self._probe = probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        if self.context.adaptive_sac:
            self._bf16_profiles = probe.layer_profiles
            self._bf16_subbatch = False
            self._bf16_bytes = sum(p.delta_bytes for p in self._bf16_profiles)
            self._measured_step = reading
            self._measured_tokens = probe.observed_tokens
            self._measured_seq_len = probe.observed_seq_len
            if not self._base_checkpoint_funcs:
                self._base_checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}

            vocab_size = int(self.context.fingerprint.get("vocab_size", 0))
            self._head_reserve = DEFAULT_HEAD_CHUNK_ROWS * max(0, vocab_size) * torch.bfloat16.itemsize
            self._fp8_transpose_capacity = 0
            if (
                not self.floor_index
                and probe.observed_tokens
                and self.context.ep_group_size == 1
                and self.reader.free_total is not None
                and self.reader.reserved is not None
            ):
                slabs = {m.slab for m in model.modules() if isinstance(m, MuseFP8Linear)}
                self._fp8_transpose_capacity = sum(s.weight.nbytes for s in slabs)
                if slabs:
                    self._fp8_workspace = next(iter(slabs)).workspace
            budget_scale = max(0.5, 1.0 - 0.1 * self.floor_index) if self.floor_index else 1.0
            extra_budget, budget = compute_sac_extra_budget(
                reading,
                self.total_device_bytes,
                self.context.ep_group_size,
                head_workspace_reserve=self._head_reserve,
                budget_scale=budget_scale,
                adaptive_dense=self.context.adaptive_sac and self.context.ep_group_size == 1,
                packed_fp8=bool(self._fp8_transpose_capacity),
            )
            layer_modes = self._resolve_modes(extra_budget)
            profiles = self._layer_profiles
            # Optional copies of dropped activations come after avoiding replay and retaining frozen transposes.
            compact_layers = self._resolve_compact(layer_modes, extra_budget)
            full_n, sel_n, ret_n = apply_sac_policy(
                model,
                layer_modes,
                base_checkpoint_funcs=self._base_checkpoint_funcs,
                compact_layers=compact_layers,
                fp8_layers=self._fp8_layers,
                fp8_profiles=profiles,
            )
            self._compact_layers = compact_layers
            self._planned_extra_bytes = sum_sac_extra_bytes(profiles, layer_modes, compact_layers=compact_layers)
            if self._fp8_transpose_capacity:
                self._fp8_spare_bytes = max(0, extra_budget - self._planned_extra_bytes)
                # Never introduce capture overhead on a later replan after shape growth.
                self._graph_pending = (
                    self._steps_begun <= MEASURE_STEP
                    and not self.context.packed_rows
                    and not self.context.multimodal_rows
                    and getattr(args, "gradient_accumulation_steps", 1) == 1
                    and allows_muse_graph(self._measured_tokens, self._measured_seq_len)
                )
            baseline_peak = reading.sac_baseline_peak(self._head_reserve)
            self._baseline_delta_from_fwd_start = max(0, baseline_peak - probe.alloc_at_fwd_start)
            self.plan = GradientCheckpointingPlan(
                every_n_layers=sac_summary_every_n(layer_modes),
                fingerprint=self.context.fingerprint,
                layer_modes=layer_modes,
            )
            self._install_backbone_pre_hook(model)
            save_gradient_checkpointing_plan(args.output_dir, self.plan)
            if is_global_main_process():
                gib = 2**30
                mlp_n = layer_modes.count(SAC_SELECTIVE_MLP)
                all_proj_n = layer_modes.count(SAC_SELECTIVE_ALL_PROJ)
                saved_ms = sum(
                    {
                        SAC_NO_CHECKPOINT: p.replay_ms,
                        SAC_SELECTIVE_DOWN_PROJ: p.selective_saved_ms,
                        SAC_SELECTIVE_MLP: p.mlp_saved_ms,
                        SAC_SELECTIVE_ALL_PROJ: p.all_proj_saved_ms,
                    }.get(m, 0.0)
                    for p, m in zip(profiles, layer_modes, strict=True)
                )
                value = saved_ms * gib / self._planned_extra_bytes if self._planned_extra_bytes else 0.0
                logger.info(
                    f"Adaptive SAC plan at step {state.global_step}: full={full_n}, selective={sel_n}, "
                    f"retained={ret_n}, mlp_subset={mlp_n}, all_proj_subset={all_proj_n}, "
                    f"FP8 gates={bool(self._fp8_layers)}, BF16 all-retained={self._bf16_bytes / gib:.2f} GiB "
                    f"(extra {self._planned_extra_bytes / gib:.2f}/{extra_budget / gib:.2f} GiB, "
                    f"est. {saved_ms:.1f} ms replay saved at {value:.2f} ms/GiB, budget {budget / gib:.2f} GiB)."
                )
            return

        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        self._release_transposes()
        if self._backbone_hook_handle is not None:
            self._backbone_hook_handle.remove()
            self._backbone_hook_handle = None
        if self._head_hook_handle is not None:
            self._head_hook_handle.remove()
            self._head_hook_handle = None
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    adaptive_sac: bool = False,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        adaptive_sac=adaptive_sac,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)
