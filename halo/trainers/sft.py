"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import contextlib
import functools
import inspect
import logging
import time
from collections.abc import Callable, Mapping, MutableMapping
from functools import cached_property
from typing import Any, ClassVar

import datasets
import torch
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MEASURE_STEP, MemoryReader
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.distributed.expert_parallel.families.inkling2 import install_inkling2_fp8_experts
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.frozen_fp8 import clear_fp8_w_t_cache, set_fp8_w_t_cache_budget_bytes
from halo.kernels.relative_logit_attention import FactorizedAttentionVisit
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.families.inkling2 import install_inkling2_projections
from halo.models.families.inkling2_graph import in_inkling2_graph_capture, inkling2_cuda_graph_enabled
from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass, scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    LoopedSacPlan,
    LoopedSacPreflight,
    VisitMeasurement,
    VisitSpec,
    looped_sac_allows_retention,
    looped_sac_budget_bytes,
    looped_visit_schedule,
    plan_layers,
    preflight_looped_sac,
    select_retained_visits,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.models.segment_markers import positions_restart
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.world_metrics import WorldMetrics

_INKLING2_RESTARTS_ATTR = "_inkling2_restarts"
_INKLING2_NO_CROSSING_TAPS_ATTR = "_inkling2_no_crossing_taps"
_INKLING2_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"


def _model_has_flag(model, attr: str) -> bool:
    if model is None:
        return False
    if getattr(model, attr, False):
        return True
    if isinstance(model, torch.nn.Module):
        return bool(getattr(base_transformers_model(model), attr, False))
    return False


def _model_supports_skip_logits(model) -> bool:
    """Whether ``model`` (or its unwrapped transformers base) supports ``skip_logits`` active-token fused CE."""
    return _model_has_flag(model, "_supports_skip_logits")


def _model_supports_active_shift(model) -> bool:
    """Whether ``model`` consumes host-precomputed ``_halo_active_shift`` to avoid GPU ``nonzero`` syncs."""
    return _model_has_flag(model, "_supports_active_shift")


@contextlib.contextmanager
def _lossless_offload_checkpoint_inputs():
    """Offload CUDA activation checkpoint inputs to CPU RAM and restore them on backward unpack."""

    def pack(tensor: torch.Tensor):
        if isinstance(tensor, torch.nn.Parameter) or not tensor.is_cuda:
            return (None, tensor)
        return (tensor.device, tensor.to("cpu"))

    def unpack(packed):
        device, tensor = packed
        return tensor if device is None else tensor.to(device)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


def _model_weights_and_optimizer_bytes(model: torch.nn.Module) -> tuple[int, int]:
    """Unique parameter + buffer storage bytes on ``model``, plus conservative AdamW state estimate."""
    seen: set[int] = set()
    weights_bytes = 0
    trainable_numel = 0
    for tensor in (*model.parameters(), *model.buffers()):
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            weights_bytes += storage.nbytes()
        if isinstance(tensor, torch.nn.Parameter) and tensor.requires_grad:
            trainable_numel += tensor.numel()
    return weights_bytes, 16 * trainable_numel


def _batch_seq_from_inputs(inputs: dict[str, Any]) -> tuple[int, int] | None:
    tensor = inputs.get("input_ids")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
        tensor = inputs.get("inputs_embeds")
    if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
        return int(tensor.shape[0]), int(tensor.shape[1])
    return None


class LoopedSacController:
    """Single-GPU reentrant LoRA dynamic selective activation checkpointing across all looped visits.

    Follows the ``StepMemoryProbe`` pattern on step 2 across every visit in ``layer_passes()`` (e.g. 48 visits for
    looped models: 40 sliding + 8 full), then retains high-ROI visits within the 85% fragmentation-adjusted budget.
    At ``tokens >= 16384``, ``force_full_checkpoint`` bypasses measurement and visit retention immediately.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        reader: MemoryReader = CUDA_MEMORY,
        total_device_bytes: int | None = None,
        memory_fraction: float | None = None,
        timer_ns: Callable[[], int] | None = None,
        cuda_sync: bool | None = None,
    ):
        self.model = model
        self.base_model = base_transformers_model(model)
        self.layers = plan_layers(model)
        self.schedule: tuple[VisitSpec, ...] = looped_visit_schedule(self.base_model.config)
        self.reader = reader
        self.total_device_bytes = total_device_bytes
        self.memory_fraction = memory_fraction
        self.timer_ns = timer_ns or time.perf_counter_ns
        self.cuda_sync = torch.cuda.is_available() if cuda_sync is None else cuda_sync

        self._underlying_funcs: dict[object, Callable] = {}
        self._step_count = 0
        self._shape_step_count = 0
        self._visit_cursor = 0
        self._measuring = False
        self._early_stop = None
        self._in_backward_recompute = False
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._last_peak = 0
        self._last_reserved_peak = 0
        self._forward_inputs: dict[int, int] = {}
        self._input_storages: set[int] = set()
        self._recompute_bytes: dict[int, int] = {}
        self._replay_ns: dict[int, int] = {}
        self._cuda_events: list[tuple[int, Any, Any]] = []
        self._attention_probes: dict[int, FactorizedAttentionVisit] = {}
        self._last_shape: tuple[int, int] | None = None
        self.preflight: LoopedSacPreflight | None = None
        self.plan: LoopedSacPlan | None = None
        self._deterministic_ckpt = not any(
            isinstance(m, torch.nn.Dropout) and getattr(m, "p", 0.0) > 0 for m in model.modules()
        ) and float(getattr(self.base_model.config, "attention_dropout", 0.0) or 0.0) == 0.0

    def ensure_wrapped(self) -> None:
        """Wrap each decoder layer's ``_gradient_checkpointing_func`` before HF/TRL invokes it."""
        for layer in self.layers:
            fn = getattr(layer, "_gradient_checkpointing_func", None)
            if fn is None or getattr(fn, "_halo_looped_sac_controller", None) is self:
                continue
            self._underlying_funcs[layer] = fn
            layer._gradient_checkpointing_func = self._wrap_checkpoint_func(layer, fn)

    def _wrap_checkpoint_func(self, layer: torch.nn.Module, underlying: Callable) -> Callable:
        accepts_rng = False
        if self._deterministic_ckpt:
            try:
                sig = inspect.signature(underlying)
                accepts_rng = "preserve_rng_state" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_rng = False
        ckpt_fn = (
            functools.partial(underlying, preserve_rng_state=False)
            if self._deterministic_ckpt and accepts_rng
            else underlying
        )

        def looped_sac_checkpoint(function: Callable, *args, **kwargs):
            if in_backward_pass() or not layer.training or not torch.is_grad_enabled():
                return ckpt_fn(function, *args, **kwargs)
            visit_idx = self._visit_cursor
            self._visit_cursor += 1
            if not looped_sac_allows_retention(self.preflight):
                with _lossless_offload_checkpoint_inputs():
                    return ckpt_fn(function, *args, **kwargs)
            if self._measuring and visit_idx < len(self.schedule):
                self._in_backward_recompute = False
                if args and isinstance(args[0], torch.Tensor):
                    storage = args[0].untyped_storage()
                    if storage.data_ptr() not in self._input_storages:
                        self._forward_inputs[visit_idx] = storage.nbytes()
                        self._input_storages.add(storage.data_ptr())
                measured = functools.partial(self._measure_replay, visit_idx, function)
                return ckpt_fn(measured, *args, **kwargs)

            if self.plan is not None and visit_idx < len(self.plan.retain_visits):
                if self.plan.retain_visits[visit_idx]:
                    return function(*args, **kwargs)
                if self.plan.retain_attention and self.plan.retain_attention[visit_idx]:
                    function = FactorizedAttentionVisit().wrap(function)
            if in_inkling2_graph_capture():
                non_re_kw = {k: v for k, v in kwargs.items() if k != "use_reentrant"}
                if self._deterministic_ckpt and accepts_rng:
                    non_re_kw["preserve_rng_state"] = False
                try:
                    return underlying(function, *args, use_reentrant=False, **non_re_kw)
                except TypeError:
                    ckpt = (
                        scoped_checkpoint_func(torch.utils.checkpoint.checkpoint)
                        if getattr(underlying, "_ep_scoped", False)
                        else torch.utils.checkpoint.checkpoint
                    )
                    return ckpt(function, *args, use_reentrant=False, **non_re_kw)
            return ckpt_fn(function, *args, **kwargs)

        looped_sac_checkpoint._ep_scoped = getattr(underlying, "_ep_scoped", False)
        looped_sac_checkpoint.__wrapped__ = underlying
        looped_sac_checkpoint._halo_looped_sac_controller = self
        return looped_sac_checkpoint

    def _measure_replay(self, visit_idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self.reader.peak())
            self._in_backward_recompute = True
        start_bytes = self.reader.allocated()
        if self.cuda_sync:
            probe = FactorizedAttentionVisit(measure=True)
            self._attention_probes[visit_idx] = probe
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            output = probe.wrap(function)(*args, **kwargs)
            end_evt.record()
            self._cuda_events.append((visit_idx, start_evt, end_evt))
        else:
            start_ns = self.timer_ns()
            output = function(*args, **kwargs)
            self._replay_ns[visit_idx] = max(1, self.timer_ns() - start_ns)
        self._recompute_bytes[visit_idx] = max(0, self.reader.allocated() - start_bytes)
        return output

    def _resolve_device_capacity(self) -> tuple[int, float]:
        total = self.total_device_bytes
        if total is None:
            total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        fraction = self.memory_fraction
        if fraction is None:
            fraction = (
                float(torch.cuda.get_per_process_memory_fraction())
                if torch.cuda.is_available() and hasattr(torch.cuda, "get_per_process_memory_fraction")
                else 1.0
            )
        return total, fraction

    def _forced_full_plan(self, preflight: LoopedSacPreflight) -> LoopedSacPlan:
        predicted = (
            preflight.projected_offloaded_bytes
            if preflight.offload_checkpoint_inputs
            else preflight.projected_full_checkpoint_bytes
        )
        return LoopedSacPlan(
            retain_visits=(False,) * len(self.schedule),
            predicted_peak_bytes=predicted,
            budget_bytes=preflight.budget_bytes,
            retained_count=0,
            offload_checkpoint_inputs=preflight.offload_checkpoint_inputs,
            retain_attention=(False,) * len(self.schedule),
        )

    def _run_preflight(self, batch_size: int, seq_len: int) -> None:
        set_fp8_w_t_cache_budget_bytes(0)
        clear_fp8_w_t_cache()
        if hasattr(self.base_model, "modules"):
            for mod in self.base_model.modules():
                runner = getattr(mod, "_halo_graph_runner", None)
                if runner is not None:
                    runner.reset()
        total, fraction = self._resolve_device_capacity()
        weights_bytes, optimizer_bytes = _model_weights_and_optimizer_bytes(self.model)
        non_torch = self.reader.non_torch()
        self.preflight = preflight_looped_sac(
            self.base_model.config,
            batch_size=batch_size,
            seq_len=seq_len,
            total_device_bytes=total,
            weights_bytes=weights_bytes,
            optimizer_bytes=optimizer_bytes,
            memory_fraction=fraction,
            non_torch_bytes=non_torch,
        )
        self._last_shape = (batch_size, seq_len)
        self._shape_step_count = 0
        self._last_peak = 0
        self._last_reserved_peak = 0
        if not looped_sac_allows_retention(self.preflight):
            self.plan = self._forced_full_plan(self.preflight)
        else:
            self.plan = None

    def _start_measurement(self) -> None:
        self._measuring = True
        self._in_backward_recompute = False
        self._head_phase_peak = 0
        self._backward_peak = None
        self._forward_inputs.clear()
        self._input_storages.clear()
        self._recompute_bytes.clear()
        self._replay_ns.clear()
        self._cuda_events.clear()
        self._attention_probes.clear()
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        self.reader.reset_peak()

    def before_forward(self, inputs: dict[str, Any]) -> None:
        """Prepare wrapping, run shape preflight, invalidate stale plans, and arm step-2 probe when unforced."""
        if self._measuring:
            self.finish_measurement_if_armed()
        self.ensure_wrapped()
        if not self.layers or not self.schedule:
            return
        shape = _batch_seq_from_inputs(inputs)
        if shape is not None and shape != self._last_shape:
            self._run_preflight(*shape)
        elif shape is not None and self.preflight is not None:
            if not looped_sac_allows_retention(self.preflight):
                if self.plan is None or self.plan.has_retention:
                    self.plan = self._forced_full_plan(self.preflight)
            elif self.plan is not None and self.plan.has_retention:
                live_non_torch = self.reader.non_torch()
                live_budget = looped_sac_budget_bytes(
                    self.preflight.effective_capacity_bytes,
                    live_non_torch,
                    self._last_peak,
                    self._last_reserved_peak,
                )
                if self.plan.predicted_peak_bytes > live_budget:
                    self._run_preflight(*shape)
        self._step_count += 1
        self._shape_step_count += 1
        self._visit_cursor = 0
        if (
            self.plan is None
            and self.preflight is not None
            and looped_sac_allows_retention(self.preflight)
            and self._shape_step_count == MEASURE_STEP
        ):
            self._start_measurement()

    def after_backward(self) -> None:
        """Capture backward peak before optimizer step and finalize step-2 dynamic SAC plan."""
        if not self._measuring:
            return
        self._backward_peak = self.reader.peak()
        self.finish_measurement_if_armed()

    def finish_measurement_if_armed(self) -> None:
        """Finalize step-2 readings into a per-visit retention plan."""
        if not self._measuring:
            return
        self._measuring = False
        if self._early_stop is not None:
            self._early_stop.__exit__(None, None, None)
            self._early_stop = None
        if self._cuda_events:
            torch.cuda.synchronize()
            for visit_idx, start_evt, end_evt in self._cuda_events:
                self._replay_ns[visit_idx] = max(1, int(start_evt.elapsed_time(end_evt) * 1e6))
            self._cuda_events.clear()

        if not looped_sac_allows_retention(self.preflight):
            self.plan = self._forced_full_plan(self.preflight)
            return

        if len(self._recompute_bytes) != len(self.schedule) or self.preflight is None:
            if is_global_main_process():
                logger.warning(
                    f"Looped SAC step-2 probe recorded {len(self._recompute_bytes)}/{len(self.schedule)} visits; "
                    "keeping full checkpointing."
                )
            return

        peak = self.reader.peak()
        reserved_peak = self.reader.reserved_peak()
        non_torch = self.reader.non_torch()
        self._last_peak = peak
        self._last_reserved_peak = reserved_peak
        backward_peak = peak if self._backward_peak is None else self._backward_peak
        capacity = self.preflight.effective_capacity_bytes
        budget_bytes = looped_sac_budget_bytes(capacity, non_torch, peak, reserved_peak)
        if self.preflight.force_full_checkpoint:
            budget_bytes = min(budget_bytes, self.preflight.budget_bytes)
        if inkling2_cuda_graph_enabled():
            tokens = self.preflight.tokens
            if 4096 < tokens < 16384 and capacity < (120 << 30):
                graph_reserve = min(16 << 30, int(capacity * 0.14))
                budget_bytes = max(0, budget_bytes - graph_reserve)

        visits = []
        for spec in self.schedule:
            index = spec.visit_index
            probe = self._attention_probes.get(index)
            visits.append(
                VisitMeasurement(
                    visit_index=index,
                    layer_index=spec.layer_index,
                    pass_index=spec.pass_index,
                    is_sliding=spec.is_sliding,
                    recompute_bytes=self._recompute_bytes[index],
                    input_bytes=self._forward_inputs.get(index, 0),
                    replay_ns=self._replay_ns.get(index, 1),
                    attention_bytes=probe.nbytes if probe is not None else 0,
                    attention_ns=probe.elapsed_ns if probe is not None else 0,
                )
            )
        self._attention_probes.clear()
        self.plan = select_retained_visits(
            visits,
            head_phase_peak=self._head_phase_peak,
            backward_peak=backward_peak,
            base_peak=peak,
            budget_bytes=budget_bytes,
            offload_checkpoint_inputs=self.preflight.offload_checkpoint_inputs,
            force_full_checkpoint=False,
        )
        set_fp8_w_t_cache_budget_bytes(max(0, budget_bytes - self.plan.predicted_peak_bytes - 4 * (1024**3)))
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Looped SAC plan: retained {self.plan.retained_count}/{len(visits)} visits and "
                f"{sum(self.plan.retain_attention)} attention results "
                f"(predicted {self.plan.predicted_peak_bytes / gib:.2f} GiB, budget {budget_bytes / gib:.2f} GiB, "
                f"offload_inputs={self.plan.offload_checkpoint_inputs})"
            )

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._looped_sac: LoopedSacController | None = self._maybe_build_looped_sac_controller()

    def _conv_kernel_sizes_on_model(self) -> tuple[int, ...]:
        cached = getattr(self, "_cached_conv_kernel_sizes", None)
        if cached is not None:
            return cached
        sizes: set[int] = set()
        model = getattr(self, "model", None)
        if isinstance(model, torch.nn.Module):
            for module in model.modules():
                k = getattr(module, "conv_kernel_size", None)
                if isinstance(k, int) and k > 1:
                    sizes.add(k)
        cached = tuple(sorted(sizes))
        self._cached_conv_kernel_sizes = cached
        return cached

    def _maybe_build_looped_sac_controller(self) -> LoopedSacController | None:
        """Enable 48-visit dynamic SAC only on single-GPU reentrant LoRA looped runs on CUDA."""
        if not torch.cuda.is_available():
            return None
        pc = self.parallelism_config
        if pc.world_size != 1 or pc.has_ep_group or pc.is_cp_mode or pc.is_pp_mode or pc.is_tp_mode:
            return None
        model = self._top_level_model()
        if find_peft_model(model) is None:
            return None
        base_config = getattr(base_transformers_model(model), "config", None)
        if base_config is None or not is_looped(base_config):
            return None
        gc_kwargs = getattr(self.args, "gradient_checkpointing_kwargs", None) or {}
        if "every_n_layers" in gc_kwargs:
            return None
        layers = plan_layers(model)
        if not layers:
            return None
        checkpoint_active = bool(getattr(self.args, "gradient_checkpointing", False)) or any(
            layer.gradient_checkpointing for layer in layers
        )
        if not checkpoint_active:
            return None
        if gc_kwargs.get("use_reentrant") is False:
            return None
        for layer in layers:
            fn = getattr(layer, "_gradient_checkpointing_func", None)
            if fn is not None and _declares_non_reentrant(fn):
                return None
        if not (self._fsdp_wrapped or self._accelerate_manages_fsdp or self.is_deepspeed_enabled):
            fp8_layers = 0 if pc.lowp.enabled else install_inkling2_fp8_experts(model)
            packed_layers = install_inkling2_projections(model)
            logger.info(
                "Looped LoRA uses %d FP8 expert layers and %d packed attention layers.", fp8_layers, packed_layers
            )
        controller = LoopedSacController(model)
        controller.ensure_wrapped()
        return controller

    def _prepare_inputs(self, inputs):
        """Precompute active shifted-label indices and position restart/crossing-tap metadata on CPU before H2D."""
        model = getattr(self, "model", None)
        is_cp_mode = self.parallelism_config.is_cp_mode
        cpu_labels = inputs.get("labels") if isinstance(inputs, Mapping) else None
        precomputed_shift = None
        if (
            isinstance(cpu_labels, torch.Tensor)
            and cpu_labels.device.type == "cpu"
            and cpu_labels.ndim == 2
            and cpu_labels.shape[1] >= 1
            and "shift_labels" not in inputs
            and not is_cp_mode
            and _model_supports_active_shift(model)
        ):
            shift_cpu = cpu_labels[:, 1:].reshape(-1)
            total_shift = shift_cpu.numel()
            valid_cpu = shift_cpu != LABEL_IGNORE_INDEX
            all_active = bool(valid_cpu.all().item()) if total_shift > 0 else True
            if all_active:
                precomputed_shift = (None, shift_cpu.contiguous(), True, total_shift)
            else:
                active_idx_cpu = torch.nonzero(valid_cpu, as_tuple=False).squeeze(-1)
                active_targets_cpu = shift_cpu.index_select(0, active_idx_cpu)
                precomputed_shift = (active_idx_cpu, active_targets_cpu, False, total_shift)

        cpu_positions = inputs.get("position_ids") if isinstance(inputs, Mapping) else None
        precomputed_pos_meta = None
        if (
            isinstance(cpu_positions, torch.Tensor)
            and cpu_positions.device.type == "cpu"
            and cpu_positions.ndim == 2
            and not is_cp_mode
            and _model_supports_active_shift(model)
        ):
            restarts = positions_restart(cpu_positions)
            no_crossing = False
            cpu_taps: dict[int, tuple[tuple[int, torch.Tensor], ...]] = {}
            if cpu_positions.shape[0] == 1:
                pos0 = cpu_positions[0]
                idx0 = torch.arange(pos0.shape[0])
                if not restarts and bool((pos0 >= idx0).all()):
                    no_crossing = True
                else:
                    for ksize in self._conv_kernel_sizes_on_model():
                        taps = []
                        for lag in range(1, ksize):
                            tokens = torch.nonzero((pos0 < lag) & (idx0 >= lag)).squeeze(-1)
                            if tokens.numel():
                                taps.append((lag, tokens))
                        cpu_taps[ksize] = tuple(taps)
            precomputed_pos_meta = (restarts, no_crossing, cpu_taps)

        prepared = super()._prepare_inputs(inputs)
        if precomputed_shift is not None and isinstance(prepared, MutableMapping) and "labels" in prepared:
            dev = prepared["labels"].device
            non_blocking = dev.type == "cuda"
            idx_cpu, tgt_cpu, all_active, total_shift = precomputed_shift
            prepared["_halo_active_shift"] = (
                None if idx_cpu is None else idx_cpu.to(dev, non_blocking=non_blocking),
                tgt_cpu.to(dev, non_blocking=non_blocking),
                all_active,
                total_shift,
            )
        if (
            precomputed_pos_meta is not None
            and isinstance(prepared, Mapping)
            and isinstance(prepared.get("position_ids"), torch.Tensor)
        ):
            pos_tensor = prepared["position_ids"]
            restarts, no_crossing, cpu_taps = precomputed_pos_meta
            setattr(pos_tensor, _INKLING2_RESTARTS_ATTR, restarts)
            if no_crossing:
                setattr(pos_tensor, _INKLING2_NO_CROSSING_TAPS_ATTR, True)
            elif cpu_taps:
                dev = pos_tensor.device
                non_blocking = dev.type == "cuda"
                dev_taps = {
                    ksize: tuple((lag, tok.to(dev, non_blocking=non_blocking)) for lag, tok in lags)
                    for ksize, lags in cpu_taps.items()
                }
                setattr(pos_tensor, _INKLING2_CROSSING_TAPS_ATTR, dev_taps)
        return prepared

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        controller = getattr(self, "_looped_sac", None)
        if controller is not None:
            controller.after_backward()
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        controller = getattr(self, "_looped_sac", None)
        if controller is not None and model.training and torch.is_grad_enabled():
            controller.before_forward(inputs)
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel or self._model_supports_skip_logits:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"
            if not inputs["skip_logits"] or inputs["use_token_scaling"]:
                inputs.pop("_halo_active_shift", None)
        else:
            inputs.pop("_halo_active_shift", None)

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @property
    def _model_supports_skip_logits(self) -> bool:
        """Whether the underlying model declares ``_supports_skip_logits`` for its own fused-CE path."""
        return _model_supports_skip_logits(getattr(self, "model", None))

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward`` or ``_supports_skip_logits``; read at the first eval
        step, so both the class-level patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        if _model_supports_skip_logits(model):
            return True
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and (self.args.use_liger_kernel or _model_supports_skip_logits(model))
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
