"""Hand-captured forward+backward CUDA graph runner for Inkling 2 looped text backbones."""

from __future__ import annotations

import contextlib
import gc
import logging
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.relative_logit_attention import compute_first_keys, compute_last_queries

logger = logging.getLogger(__name__)

_IN_GRAPH_CAPTURE: ContextVar[bool] = ContextVar("inkling2_in_graph_capture", default=False)


def in_inkling2_graph_capture() -> bool:
    """True while capturing paired forward/backward CUDA graphs (uses non-reentrant checkpointing for ``autograd.grad``)."""
    return _IN_GRAPH_CAPTURE.get()

_FIRST_KEYS_ATTR = "_halo_first_keys"
_LAST_QUERIES_ATTR = "_halo_last_queries"
_RESTARTS_ATTR = "_inkling2_restarts"
_NO_CROSSING_TAPS_ATTR = "_inkling2_no_crossing_taps"
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"


def inkling2_cuda_graph_enabled() -> bool:
    """Whether to capture and replay paired forward/backward CUDA graphs for the Inkling 2 backbone."""
    return env_flag("HALO_INKLING_CUDA_GRAPH", True)


def _unique_trainable_params(module: nn.Module) -> tuple[nn.Parameter, ...]:
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for p in module.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            params.append(p)
    return tuple(params)


def _swap_trainable_aliases(
    module: nn.Module,
    params: tuple[nn.Parameter, ...],
) -> tuple[list[tuple[nn.Module, str, nn.Parameter]], tuple[torch.Tensor, ...]]:
    """Replace trainable leaf Parameters with detached Tensor aliases for graph capture only."""
    aliases = tuple(p.detach().requires_grad_(True) for p in params)
    alias_by_id = {id(p): alias for p, alias in zip(params, aliases, strict=True)}
    swaps: list[tuple[nn.Module, str, nn.Parameter]] = []
    seen_mods: set[int] = set()
    for mod in module.modules():
        if id(mod) in seen_mods:
            continue
        seen_mods.add(id(mod))
        for attr_name, p in list(mod._parameters.items()):
            if p is not None and id(p) in alias_by_id:
                swaps.append((mod, attr_name, p))
                mod._parameters[attr_name] = alias_by_id[id(p)]  # type: ignore[assignment]
    return swaps, aliases


def _restore_trainable_aliases(swaps: list[tuple[nn.Module, str, nn.Parameter]]) -> None:
    for mod, attr_name, orig_param in reversed(swaps):
        mod._parameters[attr_name] = orig_param


@dataclass
class _CapturedPlan:
    key: tuple
    forward_graph: torch.cuda.CUDAGraph
    backward_graph: torch.cuda.CUDAGraph
    stream: torch.cuda.Stream
    static_embeds: torch.Tensor
    static_pos: torch.Tensor
    static_masks: dict[str, torch.Tensor | None]
    static_rel_dists: dict[str, torch.Tensor]
    static_out: torch.Tensor
    static_dh: torch.Tensor
    static_emb_grad: torch.Tensor | None
    emb_requires_grad: bool
    params: tuple[nn.Parameter, ...]
    param_ptrs: tuple[int, ...]
    used_param_mask: tuple[bool, ...]
    flat_grad_buf: torch.Tensor | None
    flat_grad_slices: tuple[tuple[int, int, tuple[int, ...]], ...]
    raw_param_grads: tuple[torch.Tensor | None, ...]
    static_fk_full: torch.Tensor
    static_fk_win: torch.Tensor | None
    static_lq: torch.Tensor
    sliding_window: int | None


class _GraphedBackboneFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runner: Inkling2BackboneGraphRunner, plan: _CapturedPlan, embeds: torch.Tensor, *params: torch.Tensor):
        ctx.plan = plan
        if plan.static_embeds.data_ptr() != embeds.data_ptr():
            plan.static_embeds.copy_(embeds)
        plan.forward_graph.replay()
        return plan.static_out.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        plan: _CapturedPlan = ctx.plan
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        plan.static_dh.copy_(grad_out)
        plan.backward_graph.replay()
        emb_grad = plan.static_emb_grad.clone() if plan.emb_requires_grad and plan.static_emb_grad is not None else None
        if plan.flat_grad_buf is not None:
            cloned = plan.flat_grad_buf.clone()
            param_grads = tuple(
                cloned[start:end].view(shape) if used else None
                for (start, end, shape), used in zip(plan.flat_grad_slices, plan.used_param_mask, strict=True)
            )
        elif plan.raw_param_grads:
            param_grads = tuple(None if g is None else g.clone() for g in plan.raw_param_grads)
        else:
            param_grads = ()
        return (None, None, emb_grad, *param_grads)


def _refresh_position_buffers(
    plan: _CapturedPlan,
    position_ids: torch.Tensor,
) -> None:
    if plan.static_pos.data_ptr() != position_ids.data_ptr():
        plan.static_pos.copy_(position_ids)
    batch, seq_len = position_ids.shape
    fk_cache = getattr(position_ids, _FIRST_KEYS_ATTR, None)
    fk_full = fk_cache.get((None, batch, seq_len)) if isinstance(fk_cache, dict) else None
    if fk_full is None:
        fk_full = compute_first_keys(position_ids, None, batch, seq_len)
    plan.static_fk_full.copy_(fk_full)

    if plan.static_fk_win is not None and plan.sliding_window is not None:
        fk_win = fk_cache.get((plan.sliding_window, batch, seq_len)) if isinstance(fk_cache, dict) else None
        if fk_win is None:
            fk_win = compute_first_keys(position_ids, plan.sliding_window, batch, seq_len)
        plan.static_fk_win.copy_(fk_win)

    lq_cache = getattr(position_ids, _LAST_QUERIES_ATTR, None)
    lq = lq_cache.get((batch, seq_len)) if isinstance(lq_cache, dict) else None
    if lq is None:
        lq = compute_last_queries(position_ids, batch, seq_len)
    plan.static_lq.copy_(lq)

    for attr in (_RESTARTS_ATTR, _NO_CROSSING_TAPS_ATTR, _CROSSING_TAPS_ATTR):
        if hasattr(position_ids, attr):
            setattr(plan.static_pos, attr, getattr(position_ids, attr))
        elif hasattr(plan.static_pos, attr):
            delattr(plan.static_pos, attr)


def _copy_masks(
    plan: _CapturedPlan,
    causal_mask_mapping: dict[str, torch.Tensor | None],
) -> None:
    for k, dst in plan.static_masks.items():
        src = causal_mask_mapping.get(k)
        if dst is not None and src is not None and dst.data_ptr() != src.data_ptr():
            dst.copy_(src)


class Inkling2BackboneGraphRunner:
    """Manages warmup, capture, invalidation, and replay of Inkling 2's looped text backbone."""

    def __init__(self, text_model: nn.Module):
        self.text_model = text_model
        self._plans: dict[tuple, _CapturedPlan] = {}
        self._disabled_keys: set[tuple] = set()
        self._warmup_counts: dict[tuple, int] = {}
        self._stream: torch.cuda.Stream | None = None
        self._sac_controller = None
        self._mempool = None

    def attach_sac_controller(self, controller) -> None:
        self._sac_controller = controller

    def _discover_sac_controller(self):
        if self._sac_controller is not None:
            return self._sac_controller
        layers = getattr(self.text_model, "layers", None)
        if layers:
            ckpt_fn = getattr(layers[0], "_gradient_checkpointing_func", None)
            ctrl = getattr(ckpt_fn, "_halo_looped_sac_controller", None)
            if ctrl is not None:
                self._sac_controller = ctrl
        return self._sac_controller

    def reset(self) -> None:
        self._plans.clear()
        self._disabled_keys.clear()
        self._warmup_counts.clear()
        self._mempool = None

    def _get_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._stream is None or self._stream.device != device:
            self._stream = torch.cuda.Stream(device=device)
        return self._stream

    def _ready_for_capture(self, key: tuple) -> tuple[bool, bool]:
        """Return ``(use_capture_stream_warmup, should_capture_now)``."""
        ctrl = self._discover_sac_controller()
        if ctrl is not None:
            if ctrl.plan is None or ctrl._measuring or ctrl.plan.offload_checkpoint_inputs:
                return False, False
            if ctrl._shape_step_count == 4:
                return True, False
            if ctrl._shape_step_count >= 5:
                return True, True
            return False, False
        seen = self._warmup_counts.get(key, 0) + 1
        self._warmup_counts[key] = seen
        if seen == 2:
            return True, False
        if seen >= 3:
            return True, True
        return False, False

    def _make_key(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        relative_distance_mapping: dict[str, torch.Tensor],
    ) -> tuple:
        mask_sig = tuple(
            (k, None if v is None else (tuple(v.shape), v.dtype))
            for k, v in sorted(causal_mask_mapping.items())
        )
        rel_sig = tuple(
            (k, tuple(v.shape), tuple(v.stride()), v.dtype)
            for k, v in sorted(relative_distance_mapping.items())
        )
        restarts = bool(getattr(position_ids, _RESTARTS_ATTR, False))
        no_cross = bool(getattr(position_ids, _NO_CROSSING_TAPS_ATTR, False))
        return (
            tuple(inputs_embeds.shape),
            inputs_embeds.dtype,
            bool(inputs_embeds.requires_grad),
            tuple(position_ids.shape),
            position_ids.dtype,
            mask_sig,
            rel_sig,
            restarts,
            no_cross,
            int(inputs_embeds.device.index or 0),
        )

    def run(
        self,
        *,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        relative_distance_mapping: dict[str, torch.Tensor],
        run_eager_backbone: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None], dict[str, torch.Tensor]], torch.Tensor],
        sliding_window: int | None,
    ) -> torch.Tensor | None:
        if not inkling2_cuda_graph_enabled() or not inputs_embeds.is_cuda:
            return None
        tokens = inputs_embeds.shape[0] * inputs_embeds.shape[1]
        if tokens >= 16384 and torch.cuda.get_device_properties(inputs_embeds.device).total_memory < (160 << 30):
            return None
        key = self._make_key(inputs_embeds, position_ids, causal_mask_mapping, relative_distance_mapping)
        if key in self._disabled_keys:
            return None

        plan = self._plans.get(key)
        if plan is not None:
            current_ptrs = tuple(p.data_ptr() for p in plan.params)
            if current_ptrs != plan.param_ptrs:
                self._plans.pop(key, None)
                plan = None
            else:
                _refresh_position_buffers(plan, position_ids)
                _copy_masks(plan, causal_mask_mapping)
                return _GraphedBackboneFunction.apply(self, plan, inputs_embeds, *plan.params)

        use_stream, capture_now = self._ready_for_capture(key)
        if not use_stream:
            return None

        stream = self._get_stream(inputs_embeds.device)
        if not capture_now:
            # Warm allocations and kernels on the side stream before capture.
            stream.wait_stream(torch.cuda.current_stream(inputs_embeds.device))
            with torch.cuda.stream(stream):
                out = run_eager_backbone(inputs_embeds, position_ids, causal_mask_mapping, relative_distance_mapping)
            torch.cuda.current_stream(inputs_embeds.device).wait_stream(stream)
            return out

        # Attempt paired forward/backward capture on `stream`.
        tokens = inputs_embeds.shape[0] * inputs_embeds.shape[1]
        max_cached_plans = 1 if tokens >= 6144 else 2
        if len(self._plans) >= max_cached_plans:
            while len(self._plans) >= max_cached_plans:
                oldest = next(iter(self._plans))
                self._plans.pop(oldest, None)
            gc.collect()
            torch.cuda.empty_cache()
        try:
            plan = self._capture(
                key=key,
                stream=stream,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                causal_mask_mapping=causal_mask_mapping,
                relative_distance_mapping=relative_distance_mapping,
                run_eager_backbone=run_eager_backbone,
                sliding_window=sliding_window,
            )
            self._plans[key] = plan
            _refresh_position_buffers(plan, position_ids)
            _copy_masks(plan, causal_mask_mapping)
            return _GraphedBackboneFunction.apply(self, plan, inputs_embeds, *plan.params)
        except Exception as exc:
            logger.error(
                "Inkling2 CUDA graph capture disabled for key=%s: %s: %s",
                key[:2],
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            self._disabled_keys.add(key)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                self._plans.clear()
                self._mempool = None
            gc.collect()
            torch.cuda.empty_cache()
            return None

    def _capture(
        self,
        *,
        key: tuple,
        stream: torch.cuda.Stream,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor | None],
        relative_distance_mapping: dict[str, torch.Tensor],
        run_eager_backbone: Callable[[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None], dict[str, torch.Tensor]], torch.Tensor],
        sliding_window: int | None,
    ) -> _CapturedPlan:
        t0 = time.perf_counter()
        dev = inputs_embeds.device
        batch, seq_len = position_ids.shape
        params = _unique_trainable_params(self.text_model)
        param_ptrs = tuple(p.data_ptr() for p in params)
        emb_req = bool(inputs_embeds.requires_grad)

        static_embeds = inputs_embeds.detach().clone().requires_grad_(emb_req)
        static_pos = position_ids.detach().clone()
        static_masks = {k: (None if v is None else v.detach().clone()) for k, v in causal_mask_mapping.items()}
        static_rel_dists = dict(relative_distance_mapping)

        static_fk_full = compute_first_keys(position_ids, None, batch, seq_len)
        static_fk_win = compute_first_keys(position_ids, sliding_window, batch, seq_len) if sliding_window is not None else None
        static_lq = compute_last_queries(position_ids, batch, seq_len)
        fk_dict: dict[tuple[int | None, int, int], torch.Tensor] = {(None, batch, seq_len): static_fk_full}
        if static_fk_win is not None and sliding_window is not None:
            fk_dict[(sliding_window, batch, seq_len)] = static_fk_win
        setattr(static_pos, _FIRST_KEYS_ATTR, fk_dict)
        setattr(static_pos, _LAST_QUERIES_ATTR, {(batch, seq_len): static_lq})
        for attr in (_RESTARTS_ATTR, _NO_CROSSING_TAPS_ATTR, _CROSSING_TAPS_ATTR):
            if hasattr(position_ids, attr):
                setattr(static_pos, attr, getattr(position_ids, attr))

        dtypes = {p.dtype for p in params}
        if len(dtypes) == 1 and params:
            grad_dtype = next(iter(dtypes))
            total_numel = sum(p.numel() for p in params)
            flat_grad_buf = torch.empty((total_numel,), device=dev, dtype=grad_dtype)
            static_param_grads: list[torch.Tensor] = []
            slices: list[tuple[int, int, tuple[int, ...]]] = []
            off = 0
            for p in params:
                end = off + p.numel()
                shape = tuple(p.shape)
                static_param_grads.append(flat_grad_buf[off:end].view(shape))
                slices.append((off, end, shape))
                off = end
            flat_grad_slices = tuple(slices)
        else:
            flat_grad_buf = None
            static_param_grads = []
            flat_grad_slices = ()

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

        if self._mempool is None:
            self._mempool = torch.cuda.graph_pool_handle()
        mempool = self._mempool
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()

        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else torch.bfloat16

        ctrl = self._sac_controller
        saved_cursor = ctrl._visit_cursor if ctrl is not None else 0

        fwd_capturing = False
        bwd_capturing = False
        static_emb_grad: torch.Tensor | None = None
        raw_param_grads: tuple[torch.Tensor | None, ...] = ()
        used_param_mask: tuple[bool, ...] = ()
        cap_tok = _IN_GRAPH_CAPTURE.set(True)
        alias_swaps, alias_params = _swap_trainable_aliases(self.text_model, params)
        stream.wait_stream(torch.cuda.current_stream(dev))
        try:
            with torch.cuda.stream(stream):
                with (
                    torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype, cache_enabled=False),
                    torch.enable_grad(),
                ):
                    if ctrl is not None:
                        ctrl._visit_cursor = 0
                    fwd_graph.capture_begin(pool=mempool)
                    fwd_capturing = True
                    static_out = run_eager_backbone(static_embeds, static_pos, static_masks, static_rel_dists)
                    fwd_graph.capture_end()
                    fwd_capturing = False

                static_dh = torch.empty_like(static_out)
                grad_targets = (static_embeds, *alias_params) if emb_req else alias_params

                with torch.amp.autocast("cuda", enabled=False):
                    bwd_graph.capture_begin(pool=mempool)
                    bwd_capturing = True
                    grad_inputs = torch.autograd.grad(
                        outputs=static_out,
                        inputs=grad_targets,
                        grad_outputs=static_dh,
                        only_inputs=True,
                        allow_unused=True,
                    )
                    static_emb_grad = grad_inputs[0] if emb_req else None
                    raw_param_grads = tuple(grad_inputs[1:] if emb_req else grad_inputs)
                    used_param_mask = tuple(g is not None for g in raw_param_grads)
                    if flat_grad_buf is not None:
                        dsts = [sg for sg, g in zip(static_param_grads, raw_param_grads, strict=True) if g is not None]
                        srcs = [g for g in raw_param_grads if g is not None]
                        if dsts:
                            torch._foreach_copy_(dsts, srcs)
                        raw_param_grads = ()
                    bwd_graph.capture_end()
                    bwd_capturing = False
        finally:
            _restore_trainable_aliases(alias_swaps)
            _IN_GRAPH_CAPTURE.reset(cap_tok)
            if fwd_capturing or bwd_capturing:
                with contextlib.suppress(Exception), torch.cuda.stream(stream):
                    if bwd_capturing:
                        bwd_graph.capture_end()
                    if fwd_capturing:
                        fwd_graph.capture_end()
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(dev)
            if ctrl is not None:
                ctrl._visit_cursor = saved_cursor

        torch.cuda.current_stream(dev).wait_stream(stream)
        cap_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("Inkling2 CUDA graph captured key=%s in %.1f ms", key[:2], cap_ms)
        return _CapturedPlan(
            key=key,
            forward_graph=fwd_graph,
            backward_graph=bwd_graph,
            stream=stream,
            static_embeds=static_embeds,
            static_pos=static_pos,
            static_masks=static_masks,
            static_rel_dists=static_rel_dists,
            static_out=static_out,
            static_dh=static_dh,
            static_emb_grad=static_emb_grad,
            emb_requires_grad=emb_req,
            params=params,
            param_ptrs=param_ptrs,
            used_param_mask=used_param_mask,
            flat_grad_buf=flat_grad_buf,
            flat_grad_slices=flat_grad_slices,
            raw_param_grads=raw_param_grads,
            static_fk_full=static_fk_full,
            static_fk_win=static_fk_win,
            static_lq=static_lq,
            sliding_window=sliding_window,
        )
