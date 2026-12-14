"""The trainer side of the rollout-engine weight sync: every rank gathers the EP experts, the buffers a family declares
and the dense shards, and the forwarding rank streams them under hub names, PEFT folded out of place."""

from __future__ import annotations

import inspect
import itertools
import logging
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from enum import IntEnum
from functools import lru_cache, partial
from typing import Protocol

import torch
import torch.distributed as dist
from accelerate.utils import is_peft_model
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Shard
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import rename_source_key

from halo.checkpoint.hub_layout import export_conversions, reversed_export_transforms, revert_conversions
from halo.diagnostics.profiling import log_cuda_memory
from halo.distributed.expert_parallel.families.roster import ep_layer_classes, ep_layer_classes_for_config
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.lora_fold import lora_folded_data
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, iter_hand_sliced_full
from halo.env import env_flag, env_str, weight_sync_gather_ahead
from halo.model_loading.dtype import has_packed_quantized_params
from halo.models.attention.gpt_oss_sinks import SinksPolicy, neutralized_gpt_oss_sinks, stamped_sinks_policy
from halo.models.fp8_rollout import Fp8RolloutPlan, RolloutWeightPrecision, fp8_rollout_refusal
from halo.models.introspection.config_access import config_model_types, get_config_field, text_config
from halo.models.introspection.model_classes import transformers_model_class
from halo.models.introspection.unwrapping import (
    base_transformers_model,
    plain_peft_param_name,
    unwrap_framework_wrappers,
)
from halo.models.moe.balancing import (
    NATIVE_BALANCING_BIAS_ADOPTED_ATTR,
    is_transient_balancing_router,
    iter_balancing_routers,
    resolve_balancing_slot,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.models.moe.family_specs import find_moe_family_spec, moe_family_spellings
from halo.models.peft_adapters import LoraFolds, adapted_tied_embeddings, has_adapter_layers, lora_fold_targets
from halo.runtime.collectives import collective_side_stream
from halo.runtime.consensus import DeferredRankFailure, barrier_on_exit, rank_max
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import is_global_main_process
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.expert_stream import (
    BANKS_PER_LAYER,
    EXPERT_STARTUP_SLOTS,
    ExpertStream,
    agree_peer_ring,
    peer_proposal,
    release_peer_ring,
)
from halo.weight_sync.registry import resolve_weight_sync_client
from halo.weight_sync.transport.packed_broadcast import packed_bytes

logger = logging.getLogger(__name__)

# The rank the push sends from: accelerate's main process, which `sync_weights_to_client` takes as the forwarding rank.
FORWARDING_RANK = 0
_direct_layouts: weakref.WeakKeyDictionary[torch.nn.Module, _DirectLayout] = weakref.WeakKeyDictionary()


class WeightSyncSender(Protocol):
    """What a push sends through: one engine client, or a pool of them."""

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None: ...

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None: ...

    def finish_weight_update(self) -> None: ...

    def abort_weight_update(self) -> None: ...


class _DirectLayout:
    """Registration order for an unadapted EP model. Rebind every slot after reshard, including tied weights."""

    @staticmethod
    def supports(model: torch.nn.Module) -> bool:
        # Wrappers can override traversal on the instance, including between pushes.
        return all(
            getattr(getattr(model, name, None), "__func__", None) is getattr(torch.nn.Module, name)
            for name in ("named_parameters", "buffers", "named_buffers", "_named_members", "named_modules")
        )

    @staticmethod
    def standard_walk(module: torch.nn.Module) -> bool:
        return type(module).named_modules is torch.nn.Module.named_modules and "named_modules" not in module.__dict__

    def __init__(self, model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]):
        self.layers = {path: (weakref.ref(layer), layer.FAMILY) for path, layer in ep_layers.items()}
        self.identity_export = False
        self.export_sources = []
        self.bucket_specs = {}
        self.wire_banks = None
        self.expert_roots = frozenset(
            f"{path}.{name}" for path, layer in ep_layers.items() for name in layer.FAMILY.expert_weight_roots
        )
        self.modules = []
        for path, module in model.named_modules():
            original = transformers_model_class(module)
            if original is not None:
                self.export_sources.append((weakref.ref(module), original.__name__))
            names = tuple(module._parameters)
            qualified = tuple(f"{path}.{name}" for name in names) if path else names
            dense = set(_dense_indices(qualified, self.expert_roots, ()))
            slots = tuple((name, i in dense) for i, name in enumerate(qualified))
            self.modules.append((weakref.ref(module), type(module), self._children(module), names, slots))

    def has_identity_export(self) -> bool:
        # A later model load can register a mapping for a class or a nested config.
        return self.identity_export and not any(
            get_checkpoint_conversion_mapping(key)
            for ref, cls_name in self.export_sources
            for key in (cls_name, ref().config.model_type)
        )

    @staticmethod
    def _children(module):
        # All non-null children also have weak references in the plan. An expired one invalidates it.
        if not module._modules:
            return (), ()
        return tuple(module._modules), tuple(map(id, module._modules.values()))

    def bind(self, model: torch.nn.Module):
        if hand_sliced_suffixes(model):
            return None
        params, buffers, dense = [], [], []
        seen = {None}
        for ref, cls, children, names, slots in self.modules:
            module = ref()
            if (
                type(module) is not cls
                or not self.standard_walk(module)
                or self._children(module) != children
                or tuple(module._parameters) != names
            ):
                return None
            if module._buffers:
                buffers.extend(buf for buf in module._buffers.values() if buf is not None)
            if not slots:
                continue
            for (name, is_dense), param in zip(slots, module._parameters.values(), strict=True):
                if param not in seen:
                    seen.add(param)
                    params.append((name, param))
                    if is_dense:
                        dense.append(params[-1])
        layers = {}
        for name, (ref, family) in self.layers.items():
            layer = ref()
            if not _direct_wire_layer(layer) or layer.FAMILY is not family or layer._expert_lora_attrs:
                return None
            layers[name] = layer
        return layers, params, buffers, dense


@lru_cache(maxsize=8)
def _dense_indices(
    names: tuple[str, ...], expert_roots: frozenset[str], hand_sliced: tuple[str, ...]
) -> tuple[int, ...]:
    """Cache only positions. A reshard can replace every tensor and storage without changing a single name."""
    indices = []
    for index, name in enumerate(names):
        if hand_sliced and name.endswith(hand_sliced):
            continue
        path = name
        while path and path not in expert_roots:
            path = path.rpartition(".")[0]
        if not path:
            indices.append(index)
    return tuple(indices)


def _dense_params(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    params: list[tuple[str, torch.nn.Parameter]] | None = None,
) -> Iterator[tuple[str, torch.nn.Parameter]]:
    """All but the EP experts and the hand-sliced TP shards, which are not DTensors and go gathered through the
    drain."""
    hand_sliced = hand_sliced_suffixes(model)
    if not ep_layers:
        for name, param in model.named_parameters():
            if not hand_sliced or not name.endswith(hand_sliced):
                yield name, param
        return
    roots = frozenset(f"{root}.{attr}" for root, layer in ep_layers.items() for attr, _ in layer.expert_named_params())
    if params is None:
        params = list(model.named_parameters())
    for index in _dense_indices(tuple(name for name, _ in params), roots, hand_sliced):
        yield params[index]


def _reject_unpushed_folds(model: torch.nn.Module, folds: LoraFolds, pushed: set[int]) -> None:
    unpushed = folds.keys() - pushed
    if unpushed:
        names = sorted(name for name, param in model.named_parameters() if id(param) in unpushed)
        raise ValueError(
            f"PEFT LoRA adapts {names}, which the weight sync does not send through its dense push, the "
            f"only path that folds PEFT adapters: the served weights would miss their delta. EP expert "
            f"weights take native expert LoRA (list the expert projections in lora_target_modules)."
        )


def _reject_adapted_tied_embeddings(model: torch.nn.Module) -> None:
    adapted = adapted_tied_embeddings(model)
    if adapted:
        leaves = sorted({path.rpartition(".")[2] for path in adapted})
        raise ValueError(
            f"PEFT adapts the {' and '.join(adapted.values())} ({', '.join(adapted)}) of a tied embedding "
            f"pair (tie_word_embeddings): training computes the two halves with different weights, while a rollout "
            f"server launched from this checkpoint holds them as one tensor, so no weight sync can serve the trained "
            f"policy. Remove {', '.join(leaves)} from lora_target_modules and lora_modules_to_save."
        )


def _reject_model_state(model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]) -> None:
    _reject_adapted_tied_embeddings(model)
    if has_packed_quantized_params(model):
        raise ValueError(
            "QLoRA (quantized base weights) is not supported with rollout-engine weight sync: the sync forwards "
            "raw parameter storage under base-weight names, and bnb-packed non-floating-point tensors "
            "corrupt the served policy. Use plain LoRA (use_peft without load_in_4bit/load_in_8bit) "
            "or full fine-tuning."
        )
    folds = lora_fold_targets(model)
    if folds:
        _reject_unpushed_folds(model, folds, {id(param) for _, param in _dense_params(model, ep_layers)})
    # Refused rather than repaired: every checkpoint writer re-emits neutralized sinks, but this sync
    # forwards named_parameters and has no such seam.
    if neutralized_gpt_oss_sinks(model):
        raise ValueError(
            "GptOss weight sync with sinks removed by the flash_attention_2 reset_sinks reset: the "
            "sync sends named_parameters only, so the removed sinks are never pushed and the rollout "
            "engine keeps generating with the pretrained sinks while the trainer runs without them — "
            "permanently off-policy with no error at sync time. On-policy RL for GptOss requires "
            "reset_sinks: false with a sink-carrying attention implementation (flash_attention_4 / "
            "eager), which is what the shipped GRPO configs set."
        )
    if stamped_sinks_policy(model) is SinksPolicy.TRAINABLE:
        raise ValueError(
            "train_sinks: true is SFT-only: no rollout engine has a validated end-to-end sync for sinks "
            "that change every step, so the trainer would drift from its generator with no error at sync "
            "time. On-policy GptOss RL keeps the pretrained sinks live and frozen (reset_sinks: false)."
        )


def _engine_loaded_buffer_attrs(layer: EPMoELayerBase, config) -> tuple[str, ...]:
    buffers = layer.FAMILY.engine_loaded_buffers
    return buffers.attrs if buffers is not None and get_config_field(config, buffers.config_flag, False) else ()


def _engine_loaded_buffer(layer: EPMoELayerBase, attr: str) -> torch.Tensor:
    """Read through the owner: ``lora_modules_to_save`` may wrap it, and the wrapper answers with the copy that routes.
    A parameter is refused, as the dense push already sends it."""
    owner, _, leaf = attr.rpartition(".")
    buffer = getattr(layer.get_submodule(owner), leaf)
    if not isinstance(buffer, torch.Tensor) or isinstance(buffer, torch.nn.Parameter):
        raise AttributeError(f"{attr!r} is {type(buffer).__name__}, not a buffer")
    return buffer


_TRAIN_OFFLINE = (
    "Online and environmental GRPO cannot train it. Train it offline: offline GRPO needs no server "
    "(agent-docs/training-methods/grpo/offline.md)."
)
_PUSH_THE_BASE = "Set rollout_adapter_sync: false: a full-weight sync into it is validated on both engines."


def _synced_dense_tower(config) -> bool:
    """A dense text tower its composite's family lists in ``MoEFamilySpec.synced_dense_towers``."""
    tower = text_config(config)
    spec = find_moe_family_spec(getattr(config, "model_type", None))
    return tower is not config and spec is not None and getattr(tower, "model_type", None) in spec.synced_dense_towers


def dense_tower_refusal(config, *, adapter_sync: bool = False) -> str | None:
    """Why no weight sync takes ``config``, read off the config alone: a dense model under a spelling a MoE family
    claims, other than a tower its family lists in ``synced_dense_towers`` (``ministral3`` under ``mistral3``: Ministral
    3, run, and Devstral Small 2, admitted by type), which ``adapter_sync`` still refuses. ``None`` for any other config. The caller adds the
    remedy that fits it (:func:`dense_tower_remedy` for a GRPO run)."""
    spellings = moe_family_spellings(config)
    if not spellings or has_routed_experts(config):
        return None
    synced = _synced_dense_tower(config)
    if synced and not adapter_sync:
        return None
    family_layers = sorted(cls.__name__ for cls in ep_layer_classes() if vars(cls).get("FAMILY") in spellings)
    tower = text_config(config)
    dense = f"its {getattr(tower, 'model_type', None)} text tower is dense" if tower is not config else "it is dense"
    route = "no rollout_adapter_sync" if synced else "no weight sync"
    return (
        f"model_type {sorted(config_model_types(config))} is a spelling of the MoE family {', '.join(family_layers)}, "
        f"but this checkpoint has no routed experts: {dense}, and {route} into a dense model under that "
        f"spelling has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates)."
    )


def dense_tower_remedy(config) -> str:
    """What a GRPO run :func:`dense_tower_refusal` refuses can do instead."""
    return _PUSH_THE_BASE if _synced_dense_tower(config) else _TRAIN_OFFLINE


def _reject_dense_tower_of_a_family_spelling(config, *, adapter_sync: bool) -> None:
    """Ahead of the load :func:`_reject_stock_tree` would refuse after."""
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")


def _reject_stock_tree(config, family_layers: list[str], client_cls, *, adapter_sync: bool) -> None:
    """A model with no live EP layer forwards its stock module tree, whose expert names no validated sync reads. Only a
    dense model passes, under no MoE family's spelling or a composite one validated for it
    (:func:`dense_tower_refusal`)."""
    model_types = sorted(config_model_types(config))
    routed = has_routed_experts(config)
    if family_layers and routed:
        raise ValueError(
            f"{', '.join(family_layers)} resolves for model_type {model_types}, but the model carries no live EP "
            f"layer (expert_parallel_size 1 with use_grouped_gemm: false): weight sync ships experts in the layout "
            f"the family's gather_expert_state_dict emits, and without an EP layer it would forward the stock "
            f"module tree's fused expert tensors under module names, which {client_cls.ENGINE_RELEASE}'s loader drops "
            f"with no error, so attention, norms and routers would sync while the experts keep serving launch "
            f"weights. Set use_grouped_gemm: true (the torchrun default), which installs the EP layers at "
            f"expert_parallel_size 1 too."
        )
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")
    if routed:
        raise ValueError(
            f"model_type {model_types} is a MoE with no Halo EP family, so no expert layout has been validated against "
            f"{client_cls.ENGINE_RELEASE}: SGLang's loaders drop the stock tree's fused experts with no error, vLLM takes "
            f"them only where the checkpoint spells gate_proj/up_proj and drops w1/w3 names, and no sync into such a "
            f"family has run, so experts could keep serving launch weights while the rest syncs. Train it offline "
            f"(offline GRPO needs no server), or add the family (agent-docs/models/adding-a-model.md)."
        )


def _reject_unservable_model_types(config, backend: str, client_cls) -> None:
    unservable = sorted(client_cls.UNSERVABLE_MODEL_TYPES.keys() & config_model_types(config))
    if unservable:
        facts = "; ".join(
            f"{model_type}: {client_cls.UNSERVABLE_MODEL_TYPES[model_type]}" for model_type in unservable
        )
        raise ValueError(
            f"rollout_backend={backend!r} cannot serve model_type {unservable}, so the weight sync has "
            f"no served model to land in — {facts}. See {client_cls.__name__}.UNSERVABLE_MODEL_TYPES."
        )


def _reject_refused_families(
    families: list[tuple[str, type[EPMoELayerBase]]], client_cls, *, adapter_sync: bool = False
) -> None:
    """Refuses a family with a ``weight_sync_refusal``. Under ``adapter_sync`` no base is pushed, so a family validated
    as an adapter on this engine (``adapter_sync_backends``) passes."""
    for where, cls in families:
        if cls.FAMILY.weight_sync_refusal is None:
            continue
        if adapter_sync and client_cls.BACKEND_KEY in cls.FAMILY.adapter_sync_backends:
            continue
        validated = ", ".join(cls.FAMILY.adapter_sync_backends)
        adapter_route = (
            f" rollout_adapter_sync serves its LoRA adapters beside the launch base on rollout_backend: {validated}."
            if validated
            else ""
        )
        raise ValueError(
            f"{cls.__name__} (at {where!r}) does not support weight sync, which feeds "
            f"{client_cls.ENGINE_RELEASE}'s model.load_weights directly: {cls.FAMILY.weight_sync_refusal}."
            f"{adapter_route} Online and environmental GRPO cannot train this model otherwise. Train it offline: "
            f"offline GRPO needs no server (agent-docs/training-methods/grpo/offline.md)."
        )


def serves_family_as_adapter(config, backend: str) -> bool:
    """Whether ``config`` is a family an engine run validated ``rollout_adapter_sync`` on for ``backend``."""
    if config is None:
        return False
    return any(backend in cls.FAMILY.adapter_sync_backends for cls in ep_layer_classes_for_config(config))


def _named_families(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> list[tuple[str, type[EPMoELayerBase]]]:
    """Each live EP layer's class by its path; without live layers (the stock module tree), the registry's classes for
    the model's config, which carry the same contract."""
    if ep_layers:
        return [(name, type(module)) for name, module in ep_layers.items()]
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    return [(f"model_type registry for {type(model).__name__}", cls) for cls in ep_layer_classes_for_config(config)]


def base_push_refusal(model: torch.nn.Module) -> str | None:
    """Why no engine takes this model's full weights (its family's ``weight_sync_refusal``), ``None`` where they push."""
    families = _named_families(model, dict(named_ep_layers(model)))
    return next((cls.FAMILY.weight_sync_refusal for _where, cls in families if cls.FAMILY.weight_sync_refusal), None)


def pushes_base(model: torch.nn.Module, *, adapter_sync: bool) -> bool:
    """Whether a sync writes the served base. ``False`` for an adapter-synced policy over a base no push carries: its
    servers keep the launch base and form no weight-sync group."""
    return not (adapter_sync and base_push_refusal(model) is not None)


def _reject_unquantizable_rollout(config, backend: str, precision: RolloutWeightPrecision) -> None:
    """Refuses ``rollout_weight_precision: fp8_block`` on a family no GPU row has validated it for."""
    if precision == "bf16":
        return
    if (reason := fp8_rollout_refusal(config)) is not None:
        raise ValueError(
            f"rollout_weight_precision={precision!r} with rollout_backend={backend!r} and model_type "
            f"{sorted(config_model_types(config))} is refused: {reason}. Set rollout_weight_precision: bf16."
        )


def reject_unsyncable_config(
    config, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """What ``config`` alone settles, for a script to raise before the load and the server preflights a refused family
    would pay for first. ``None`` for a config no rank could read, which the trainer's gate still sees as a model.
    ``adapter_sync`` pushes no base, so a refused family validated as an adapter on ``backend`` passes."""
    if config is None:
        return
    client_cls = resolve_weight_sync_client(backend)
    _reject_unservable_model_types(config, backend, client_cls)
    registry = f"model_type registry for {config.model_type}"
    _reject_refused_families(
        [(registry, cls) for cls in ep_layer_classes_for_config(config)], client_cls, adapter_sync=adapter_sync
    )
    _reject_dense_tower_of_a_family_spelling(config, adapter_sync=adapter_sync)
    _reject_unquantizable_rollout(config, backend, precision)


def _reject_engine_fit(
    model: torch.nn.Module, backend: str, ep_layers: dict[str, EPMoELayerBase], *, adapter_sync: bool
) -> None:
    """Refuses an unservable family, one with a ``weight_sync_refusal``, a stock tree whose experts or spelling no engine
    layout covers (:func:`_reject_stock_tree`), and one missing a buffer the push must carry."""
    client_cls = resolve_weight_sync_client(backend)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unservable_model_types(config, backend, client_cls)
    families = _named_families(model, ep_layers)
    _reject_refused_families(families, client_cls, adapter_sync=adapter_sync)
    if not ep_layers:
        _reject_stock_tree(
            config, sorted({cls.__name__ for _where, cls in families}), client_cls, adapter_sync=adapter_sync
        )
    for where, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            try:
                _engine_loaded_buffer(layer, attr)
            except AttributeError as missing:
                raise ValueError(
                    f"{type(layer).__name__} (at {where!r}) declares the buffer {attr!r} the weight sync must carry, "
                    f"but the layer holds none: the family moved or renamed it upstream, and {client_cls.ENGINE_RELEASE} "
                    f"would keep a value the trainer does not route with. Update {layer.FAMILY.model_types[0]}'s "
                    f"engine_loaded_buffers."
                ) from missing
    _warn_on_a_bias_the_engine_drops(ep_layers, client_cls, config)


def _warn_on_a_bias_the_engine_drops(ep_layers: dict[str, EPMoELayerBase], client_cls, config) -> None:
    """COLLECTIVE for a sharded slot. A checkpoint trained with bias balancing routes on its bias here while this engine
    never loads it, a systematic difference on every prompt. A warning, since ``routing_replay: rollout`` closes it."""
    if not client_cls.DROPPED_BALANCING_BIAS_MODEL_TYPES & set(config_model_types(config)):
        return
    carrying = 0
    for layer in ep_layers.values():
        slots = (resolve_balancing_slot(layer, attr) for attr in layer.FAMILY.balancing_slot.attrs)
        slot = next((slot for slot in slots if slot is not None), None)
        carrying += slot is not None and bool(materialize_dtensor(getattr(*slot)).any())
    if carrying and is_global_main_process():
        logger.warning(
            f"{carrying} MoE layers of this checkpoint hold a nonzero router bias, and {client_cls.ENGINE_RELEASE}'s "
            f"loader drops it: the trainer routes on the bias and the engine does not, a systematic gap on every "
            f"prompt rather than rounding noise. Set routing_replay: rollout, so the update trains through the "
            f"engine's selection."
        )


def _reject_balancing_state(model: torch.nn.Module) -> None:
    """Refuse enabled bias-update balancing state: the payload is parameters, plus the buffers a family declares at
    the value they loaded with, and no bias that moves between pushes."""
    # Enabled state, not the mode string, which the shipped scripts downgrade first; Zaya's native buffer is
    # neither adopted nor transient.
    balancing = sorted(
        {
            type(m).__name__
            for m in iter_balancing_routers(model)
            if getattr(m, NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False) or is_transient_balancing_router(m)
        }
    )
    if balancing:
        raise ValueError(
            f"router bias-update balancing is enabled on {', '.join(balancing)} while weight sync to an "
            f"external rollout engine is configured: the sync payload carries no bias that moves (an adopted "
            f"buffer or a transient side-buffer), so trainer routing drifts from the generator producing the "
            f"trajectories. Run weight-sync RL with "
            f"moe_balancing: none — the shipped GRPO scripts downgrade it automatically."
        )


def reject_unsyncable_model(
    model: torch.nn.Module, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """Refuses at construction; structural, so every rank raises alike. ``adapter_sync`` pushes no base, so a refused
    family validated as an adapter on ``backend`` passes; :func:`pushes_base` holds it to its launch base."""
    ep_layers = dict(named_ep_layers(model))
    _reject_model_state(model, ep_layers)
    _reject_engine_fit(model, backend, ep_layers, adapter_sync=adapter_sync)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unquantizable_rollout(config, backend, precision)
    _reject_balancing_state(model)


def _takes_owned(update: Callable) -> bool:
    try:
        params = inspect.signature(update).parameters
        return "owned" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


# A bound method would retain the whole client, including its communicator.
_method_takes_owned = lru_cache(maxsize=16)(_takes_owned)


class _HubForwarder:
    """The engine skips an unknown name silently, hence the hub keys. A tensor a reverse ``WeightConverter`` claims is
    held until :meth:`flush`, as a many-to-one revert needs all its sources."""

    def __init__(
        self,
        client: WeightSyncSender,
        model: torch.nn.Module,
        ep_layers: dict[str, EPMoELayerBase],
        peft_prefix: str | None,
        guard: DeferredRankFailure,
        fp8_plan: Fp8RolloutPlan | None = None,
        *,
        base: torch.nn.Module | None = None,
        params: list[tuple[str, torch.nn.Parameter]] | None = None,
        buffers: list[torch.Tensor] | None = None,
        layout: _DirectLayout | None = None,
    ):
        self._client = client
        self._guard = guard
        self._fp8_plan = fp8_plan
        self._renames = [
            (f"{name}.", layer.FAMILY) for name, layer in ep_layers.items() if layer.FAMILY.export_key_renames
        ]
        self._assembled_experts = bool(ep_layers) and all(
            getattr(getattr(layer, "ep_config", None), "ep_size", 1) > 1 for layer in ep_layers.values()
        )
        self._peft_prefix = peft_prefix
        self._held: dict[str, torch.Tensor] = {}
        self._held_bytes = 0
        self._model = base_transformers_model(model) if base is None else base
        # An explicit load record may change in place. Only reuse a proven identity mapping on a bare tree.
        implicit = layout is not None and getattr(self._model, "_weight_conversions", None) is None
        self._conversions = [] if implicit and layout.has_identity_export() else export_conversions(self._model)
        self.direct_layout = layout if not self._renames and not self._conversions else None
        if layout is not None:
            layout.identity_export = implicit and not self._conversions
        self._renamings, self._converters = reversed_export_transforms(self._conversions)
        # Veto set of live model parameter/buffer storages so ``owned=True`` never skips copying an alias of a live weight.
        live_params = model.parameters() if params is None else (param for _, param in params)
        self._live_storage_keys: frozenset[tuple[torch.device, int]] = frozenset(
            (local.device, local.untyped_storage().data_ptr())
            for local in map(to_local, itertools.chain(live_params, model.buffers() if buffers is None else buffers))
            if local.numel() > 0
        )
        update = client.update_named_param
        self._client_takes_owned = (
            _method_takes_owned(update.__func__) if inspect.ismethod(update) else _takes_owned(update)
        )

    def _is_exclusively_owned(self, tensor: torch.Tensor, provenance_owned: bool) -> bool:
        if not provenance_owned or not tensor.is_contiguous() or tensor.numel() == 0:
            return False
        return (tensor.device, tensor.untyped_storage().data_ptr()) not in self._live_storage_keys

    def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True, owned: bool = False) -> None:
        """``bounded=False`` for a tensor the caller keeps alive and flushes itself, whose hold adds no bytes."""
        fresh_gather = not bounded and self._assembled_experts
        self._guard.run(partial(self._forward, name, tensor, bounded, owned or fresh_gather))

    def flush(self) -> None:
        self._guard.run(self._revert_held)

    def _spell(self, name: str) -> tuple[str | None, bool]:
        """``name`` as the engine is told it: ``(None, False)`` when PEFT drops it, and ``(key, True)`` when a reverse
        converter holds it under ``key`` until its sources are complete."""
        for prefix, family in self._renames:
            if name.startswith(prefix):
                name = prefix + family.to_hub_key(name[len(prefix) :])
                break
        if self._peft_prefix is not None:
            name = plain_peft_param_name(name, self._peft_prefix)
            if name is None:
                return None, False
        if not self._conversions:
            return name, False
        renamed, claimed_by = rename_source_key(name, self._renamings, self._converters, reverse=True)
        if claimed_by is None:
            return renamed, False
        return name, True

    def exported_name(self, name: str) -> str | None:
        """The name the engine receives for the tensor sent as ``name`` and passed through unchanged, ``None`` when it
        is dropped, held for a converter, or re-expanded (block-FP8)."""
        if self._fp8_plan is not None:
            return None
        spelled, claimed = self._spell(name)
        return None if claimed else spelled

    def expert_wire(self):
        """The client's expert stream for this push when it takes experts gathered into its wire slots, else ``None``
        (a pool, another engine, the push that learns the template)."""
        begin = getattr(self._client, "begin_expert_wire", None)
        return begin() if begin is not None and self._fp8_plan is None else None

    def _forward(self, name: str, tensor: torch.Tensor, bounded: bool, owned: bool = False) -> None:
        name, claimed = self._spell(name)
        if name is None:
            return
        if not claimed:
            self._emit(name, tensor, owned=owned)
            return
        self._held[name] = tensor
        if not bounded:
            return
        self._held_bytes += tensor.nbytes
        if self._held_bytes > WEIGHT_SYNC_CHUNK_BYTES:
            raise RuntimeError(
                f"weight sync is holding {self._held_bytes / 2**30:.2f} GiB on the forwarding rank: "
                f"{len(self._held)} tensors up to {name!r} are claimed by a reverse WeightConverter of "
                f"{type(self._model).__name__} and cannot be sent until their sources are complete. The "
                f"held set lives on that one rank's GPU beside the gather, so it is bounded at "
                f"{WEIGHT_SYNC_CHUNK_BYTES / 2**30:.2f} GiB (HALO_WEIGHT_SYNC_CHUNK_MB) — a converter claiming "
                f"per-decoder-layer tensors needs a flush per layer, not one per gather phase."
            )

    def _revert_held(self) -> None:
        if not self._held:
            return
        held, self._held, self._held_bytes = self._held, {}, 0
        held_storages = {(t.device, t.untyped_storage().data_ptr()) for t in held.values() if t.numel() > 0}
        for hub_name, hub_tensor in revert_conversions(self._model, held, self._conversions).items():
            fresh_from_converter = (
                hub_tensor.numel() > 0
                and (hub_tensor.device, hub_tensor.untyped_storage().data_ptr()) not in held_storages
            )
            self._emit(hub_name, hub_tensor, owned=fresh_from_converter)

    def _emit(self, hub_name: str, tensor: torch.Tensor, *, owned: bool = False) -> None:
        """Under block-FP8 rollouts a selected weight goes out as the fp8 values and scales the server stores."""
        verified_owned = self._is_exclusively_owned(tensor, owned)
        if self._fp8_plan is None:
            if verified_owned and self._client_takes_owned:
                self._client.update_named_param(hub_name, tensor, owned=True)
            else:
                self._client.update_named_param(hub_name, tensor)
            return
        for sent_name, sent in self._fp8_plan.expand(hub_name, tensor):
            # A tensor the plan made is nobody else's; one it passed through still aliases the live weight.
            sent_owned = (sent is not tensor) or verified_owned
            if self._client_takes_owned:
                self._client.update_named_param(sent_name, sent, owned=sent_owned)
            else:
                self._client.update_named_param(sent_name, sent)


def _direct_wire_layer(layer: EPMoELayerBase) -> bool:
    """EP2 with no expert TP and the interleaved gate/up layout: the one export whose assembly is the wire bytes."""
    return (
        getattr(layer, "expert_tp_size", None) == 1
        and getattr(getattr(layer, "ep_config", None), "ep_size", None) == 2
        and getattr(getattr(layer, "FAMILY", None), "expert_layout", None) is not None
        and layer.FAMILY.expert_layout.kind is ExpertLayoutKind.INTERLEAVED_GLU
    )


def _expert_wire_targets(
    forwarder: _HubForwarder | None,
    layers: list[tuple[str, EPMoELayerBase]],
    ahead: int,
    origin: torch.cuda.Event | None = None,
) -> ExpertStream | None:
    """Where the forwarding rank gathers each layer's banks so the pack finds them on the wire, or ``None`` for the
    ordinary assembly. Planned before the first gather from what the last push proved: every layer must be an EP2
    interleaved export whose four banks are, by name and in order, the next four of the stream, and the ring of wire
    slots must hold the layers gathered ahead. A peer never calls this: it joins the same collectives with no
    destination."""
    expert_wire = getattr(forwarder, "expert_wire", None)
    stream = expert_wire() if expert_wire is not None else None
    if stream is not None and origin is not None:
        stream.set_origin(origin)
    layout = getattr(forwarder, "direct_layout", None)
    if stream is None or (layout is None and not all(_direct_wire_layer(layer) for _, layer in layers)):
        return None
    if len(stream.banks) != len(layers) * BANKS_PER_LAYER:
        forwarder._client.relearn_expert_wire()
        return None
    if layout is not None and layout.wire_banks is stream.banks:
        return stream if stream.window_fits(ahead) else None
    for index, (layer_name, layer) in enumerate(layers):
        prefix = layer.FAMILY.expert_layout.key_prefix
        for bank in stream.banks[index * BANKS_PER_LAYER : (index + 1) * BANKS_PER_LAYER]:
            sent_as = forwarder.exported_name(f"{layer_name}.{prefix}{bank.name.rsplit('.', 1)[-1]}")
            if sent_as != bank.name:
                forwarder._client.relearn_expert_wire()
                return None
    if layout is not None:
        layout.wire_banks = stream.banks
    return stream if stream.window_fits(ahead) else None


class _DenseSchedule(IntEnum):
    AFTER_EXPERTS = 0
    EARLY = 1
    DIRECT = 2


def _send_ep_expert_weights(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    guard: DeferredRankFailure,
    *,
    forwarding_rank: int = FORWARDING_RANK,
    profile: list | None = None,
    cuda_origin: torch.cuda.Event | None = None,
    prepare_dense: Callable[[], None] | None = None,
    dense_bytes: int = 0,
) -> _DenseSchedule:
    """COLLECTIVE. Each layer is delivered to ``forwarding_rank`` alone, and layer k+1's gather is issued before layer k
    is forwarded (``HALO_WEIGHT_SYNC_GATHER_AHEAD`` layers ahead, 0 for strictly in turn), in one order on every rank.
    The retained assembly is the sync's largest rank-local allocation, so it runs under ``guard`` and retaining stops
    after a failure. The gather stays in step through a failed retained receive
    (:meth:`~halo.distributed.expert_parallel.moe_layer.gather.EPGatherMixin.gather_expert_tensors`)."""
    ahead = weight_sync_gather_ahead()
    layers = list(ep_layers.items())
    issued: deque = deque()
    wire = guard.run(partial(_expert_wire_targets, forwarder, layers, ahead, cuda_origin)) if forwarder else None
    overlap = _DenseSchedule.AFTER_EXPERTS
    if wire is not None and prepare_dense is not None:
        if ahead == 1 and not env_str("HALO_WEIGHT_SYNC_GATHER_AHEAD") and wire.window_fits(wire.default_ahead):
            ahead = wire.default_ahead
        if not forwarder._converters and guard.run(partial(forwarder._client.defer_first_expert_group, dense_bytes)):
            direct = forwarder.direct_layout is not None and wire.whole_layers
            overlap = _DenseSchedule.DIRECT if direct else _DenseSchedule.EARLY
    ring = None
    if prepare_dense is not None:
        # Only the sender knows the learned wire layout. Every rank must insert the dense
        # collectives at exactly the same layer boundary, including during a failed open.
        vote = [ahead, int(overlap)]
        if layers and dist.is_initialized() and dist.get_world_size() == 2 and dist.get_backend() == dist.Backend.NCCL:
            group = layers[0][1].ep_config.dispatch_ep_group or dist.group.WORLD
            eligible = (
                forwarding_rank == 0
                and torch.cuda.is_available()
                and dist.get_process_group_ranks(group) == [0, 1]
                and all((layer.ep_config.dispatch_ep_group or dist.group.WORLD) is group for _, layer in layers)
            )
            proposal = peer_proposal(wire if overlap == _DenseSchedule.DIRECT else None, group) if eligible else [0, 0]
            vote += [int(not eligible), *proposal]
        ahead, overlap, *proposal = rank_max(vote)
        if proposal and overlap == _DenseSchedule.DIRECT and not proposal[0]:
            ring = agree_peer_ring(wire, group, *proposal[1:])
            if ring is not None:
                ahead = len(ring.local) - 1
                if wire is not None:
                    forwarder._client.record_peer_window()
        else:
            release_peer_ring()
    else:
        release_peer_ring()
    stream = collective_side_stream() if ahead else None
    if ring is not None and ring.rank:
        # Interleave and issue DMA on the same private stream. The allocator can immediately
        # reuse its temporary on the next layer without retaining a full window of shards.
        stream = ring.copy_stream
    wire_target = wire.wire_target if wire is not None else None

    def issue(index: int) -> None:
        # Only the forwarding rank needs the assembled layer, and only while it can still send it.
        retain = forwarder is not None and guard.reason is None
        # The native expert LoRA is folded here; the PEFT adapters, never on experts, fold in the dense push.
        extra = (
            {"timed": True, **({"origin": cuda_origin} if cuda_origin is not None else {})}
            if profile is not None
            else {}
        )
        gather = partial(
            _start_gather,
            layers[index][1],
            wire_target if retain else None,
            index,
            device="cuda",
            merge_lora=True,
            retain=retain,
            dst=forwarding_rank,
            stream=stream,
            **extra,
        )
        # Guarded only where it retains: elsewhere a raise is a group-wide failure, not this rank's own.
        if ring is None:
            pending = guard.run(gather) if retain else gather()
        else:

            def exchange():
                with ring.layer(index) as peer:
                    result = gather(peer=peer)
                    if wire is not None and peer.copied and wire.timed:
                        wire.record_peer_layer(result.ready_event)
                    return result

            drain = guard if guard.reason is None else DeferredRankFailure(guard.what)
            pending = drain.run(exchange)
        if profile is not None and pending is not None:
            profile.append(pending)
        issued.append((layers[index][0], pending))

    def finish_one() -> tuple[str, dict | None]:
        layer_name, pending = issued.popleft()
        gathered = guard.run(pending.finish) if forwarder is not None and pending is not None else None
        return layer_name, gathered

    def forward_one(layer_name: str, gathered: dict | None) -> None:
        if gathered:
            for param_name, param_data in gathered.items():
                # Alive in ``gathered`` until the flush below, so a hub split's hold costs nothing here; Step-3.7's
                # fused bank alone is 5.6 GiB per layer at its release shape.
                forwarder.send(f"{layer_name}.{param_name}", param_data, bounded=False)
            # Per layer, so a hub split of these experts never outlives the next gather.
            forwarder.flush()

    # The dense insertion point is fixed across ranks. Only the sender's forwarding
    # cursor depends on HTTP progress, never the order or count of collective calls.
    window = min(ahead + 1, len(layers))
    initial = min(window, EXPERT_STARTUP_SLOTS) if overlap else window
    paced = overlap == _DenseSchedule.DIRECT and wire is not None and wire.online_depth is not None
    opening = None
    for index in range(len(layers)):
        issue(index)
        if index + 1 < initial:
            continue
        if index + 1 == initial and overlap:
            forward_one(*finish_one())
            if forwarder is not None:
                guard.run(forwarder._client.start_dense_preparation)
            prepare_dense()
            if forwarder is not None:
                opening = guard.run(forwarder._client.finish_dense_preparation)
        if opening is not None:
            # Keep the first snapshot event intact until the irreversible declaration.
            # The next gather after a full window reuses slot zero and needs its reader.
            if index + 1 < window and guard.reason is None and opening.is_alive():
                continue
            # Finish the exports already in private slots while HTTP is in flight.
            # Buffering them in the client would re-record the first snapshot event.
            ready = deque()
            while paced and issued and guard.reason is None and opening.is_alive():
                ready.append(finish_one())
            guard.run(forwarder._client.send_first_expert_layer)
            while ready:
                forward_one(*ready.popleft())
            opening = None
        if paced or window > initial:
            while issued:
                forward_one(*finish_one())
        elif len(issued) == window:
            forward_one(*finish_one())
    while issued:
        forward_one(*finish_one())
    return _DenseSchedule(overlap)


def _start_gather(layer: EPMoELayerBase, wire_target, index: int, **kwargs):
    """The layer's gather, received into its wire slots when ``wire_target`` offers them (no argument at all otherwise,
    so a layer type without the keyword is untouched)."""
    destination = wire_target(index) if wire_target is not None else None
    if destination is not None:
        kwargs["destination"] = destination
    return layer.start_gather_expert_state_dict(**kwargs)


def _send_engine_loaded_buffers(ep_layers: dict[str, EPMoELayerBase], forwarder: _HubForwarder | None, config) -> None:
    """COLLECTIVE for a sharded buffer, so every rank walks them. Run before the dense push, whose flush ends the
    forwarder's holding."""
    for layer_name, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            data = materialize_dtensor(_engine_loaded_buffer(layer, attr))
            if forwarder is not None:
                forwarder.send(f"{layer_name}.{attr}", data)


_DENSE_BUCKET_LOCAL_BYTES = 64 * 1024 * 1024


def _dense_bucket_spec(tensor: torch.Tensor, *, name: str = "", plans: dict | None = None):
    """Return ``(key, local_tensor, local_shape)`` when ``tensor`` is an evenly ``Shard(0)`` 1D DTensor eligible for
    flat-bucket ``all_gather_into_tensor`` without changing storage dtype or collective order, else ``None``."""
    if (
        not isinstance(tensor, DTensor)
        or not (dist.is_available() and dist.is_initialized())
        or tensor.device_mesh.ndim != 1
        or tensor.ndim < 1
        or tensor.numel() == 0
    ):
        return None
    mesh = tensor.device_mesh
    if len(tensor.placements) != 1:
        return None
    placement = tensor.placements[0]
    if not isinstance(placement, Shard) or placement.dim != 0:
        return None
    local_t = to_local(tensor)
    if plans is not None:
        # FSDP can replace the local shard without replacing its DTensor. Bind its live
        # value, reusing only the group and geometry of an identical even shard.
        signature = (tensor.shape, tensor.dtype, local_t.shape, local_t.dtype, local_t.device)
        plan = plans.get(name)
        if plan is not None and plan[0]() is mesh and plan[1] == signature:
            return plan[2], local_t, plan[3]
    world = mesh.size()
    if (
        world <= 1
        or local_t.numel() == 0
        or local_t.dtype != tensor.dtype
        or local_t.shape[0] * world != tensor.shape[0]
        or tuple(local_t.shape[1:]) != tuple(tensor.shape[1:])
        or local_t.nbytes > _DENSE_BUCKET_LOCAL_BYTES
    ):
        return None
    group = mesh.get_group(0)
    key = (group, world, local_t.dtype, str(local_t.device))
    shape = tuple(local_t.shape)
    if plans is not None:
        plans[name] = weakref.ref(mesh), signature, key, shape
    return key, local_t, shape


def _flush_dense_bucket(
    bucket: list[tuple[str, torch.Tensor, tuple[int, ...], int]],
    key,
    forwarder: _HubForwarder | None,
    guard: DeferredRankFailure | None = None,
    parts: list[tuple[torch.Tensor, ...]] | None = None,
) -> None:
    if not bucket:
        return
    group, world, dtype, device_str = key
    if len(bucket) == 1:
        # Single-item bucket avoids flat pack copy; rank 0 builds contiguous full tensor in one all_gather.
        b_name, local_t, local_shape, _ = bucket[0]
        local_c = local_t.contiguous()
        recv = torch.empty((world * local_shape[0], *local_shape[1:]), dtype=dtype, device=device_str)
        dist.all_gather_into_tensor(recv, local_c, group=group)
        if parts is not None:
            guard.run(lambda: parts.append((recv.view(-1).view(torch.uint8),)))
        elif forwarder is not None:
            forwarder.send(b_name, recv, owned=True)
        del recv, local_c
        bucket.clear()
        return

    send_flat = torch.cat([local_t.contiguous().view(-1) for _, local_t, _, _ in bucket], dim=0)
    recv_flat = torch.empty(world * send_flat.numel(), dtype=dtype, device=device_str)
    dist.all_gather_into_tensor(recv_flat, send_flat, group=group)

    def emit() -> None:
        if parts is not None:
            # A bucket arrives rank-major. Zip views of its rows into parameter order
            # without materializing a full tensor per parameter before the wire pack.
            sizes = [numel * dtype.itemsize for _, _, _, numel in bucket]
            rows = recv_flat.view(torch.uint8).view(world, -1).unbind()
            parts.extend(zip(*(row.split(sizes) for row in rows), strict=True))
            return
        recv_mat = recv_flat.view(world, -1)
        offset = 0
        for b_name, _, local_shape, local_numel in bucket:
            full_t = torch.cat(
                [recv_mat[r, offset : offset + local_numel].view(local_shape) for r in range(world)],
                dim=0,
            )
            forwarder.send(b_name, full_t, owned=True)
            offset += local_numel

    if forwarder is not None:
        # Only the sender allocates reconstructed tensors. A failure cannot skip peer gathers.
        if guard is None:
            emit()
        else:
            guard.run(emit)
    bucket.clear()


def _send_dense_weights(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    folds: LoraFolds,
    *,
    params: list[tuple[str, torch.nn.Parameter]] | None = None,
    guard: DeferredRankFailure | None = None,
    bucket_specs: dict | None = None,
) -> None:
    """COLLECTIVE. Coalesces compatible even ``Shard(0)`` 1D FSDP2 DTensors into ``<=64 MiB`` local flat buckets,
    falls back to ``materialize_dtensor`` for other dense tensors and hand-sliced TP shards; refuses an unpushed PEFT
    fold target."""
    folded: set[int] = set()
    bucket: list[tuple[str, torch.Tensor, tuple[int, ...], int]] = []
    bucket_key = None
    bucket_bytes = 0
    parts = None
    if (
        params is not None
        and forwarder is not None
        and forwarder.direct_layout is not None
        and guard is not None
        and not folds
    ):
        begin = getattr(forwarder._client, "dense_wire_parts", None)
        if begin is not None:
            parts = guard.run(partial(begin, params, forwarder._live_storage_keys))
            if parts is not None and not any(isinstance(param, DTensor) for _, param in params):
                # No collectives, folds or converters. Stage the entire live registration in one guarded step.
                guard.run(lambda: parts.extend((packed_bytes(param.detach()),) for _, param in params))
                return

    for name, param in params if params is not None else _dense_params(model, ep_layers):
        is_folded = id(param) in folds
        if is_folded:
            folded.add(id(param))
        # Detach the local shard directly to avoid one DTensor dispatch per bucket member.
        spec = None if is_folded else _dense_bucket_spec(param, name=name, plans=bucket_specs)
        if spec is not None:
            key, local_t, local_shape = spec
            item_bytes = local_t.nbytes
            if bucket and (key != bucket_key or bucket_bytes + item_bytes > _DENSE_BUCKET_LOCAL_BYTES):
                _flush_dense_bucket(bucket, bucket_key, forwarder, guard, parts)
                bucket_key = None
                bucket_bytes = 0
            bucket.append((name, local_t.detach(), local_shape, local_t.numel()))
            bucket_key = key
            bucket_bytes += item_bytes
            continue

        if bucket:
            _flush_dense_bucket(bucket, bucket_key, forwarder, guard, parts)
            bucket_key = None
            bucket_bytes = 0

        if parts is not None:
            # Unbucketed DTensors still take the same collective on every rank.
            data = materialize_dtensor(param.data) if isinstance(param, DTensor) else param.detach()
            guard.run(lambda value=data: parts.append((packed_bytes(value),)))
            continue
        folded_or_param = lora_folded_data(param, folds)
        sharded_dtensor = (
            isinstance(folded_or_param, DTensor)
            and folded_or_param.device_mesh.size() > 1
            and any(p.is_shard() for p in folded_or_param.placements)
        )
        data = materialize_dtensor(folded_or_param)
        if forwarder is not None:
            # An unfolded unsharded param aliases the live weight; a freshly folded or sharded-all-gathered tensor owns
            # its storage exclusively (double-checked against _live_storage_keys inside _HubForwarder).
            forwarder.send(name, data, owned=(is_folded or sharded_dtensor))
        # Dropped before the next gather, so two full tensors are never alive at once.
        del data, folded_or_param

    if bucket:
        _flush_dense_bucket(bucket, bucket_key, forwarder, guard, parts)

    _reject_unpushed_folds(model, folds, folded)

    for name, full_tensor in iter_hand_sliced_full(model):
        if forwarder is not None:
            forwarder.send(name, full_tensor)
    if forwarder is not None:
        forwarder.flush()


def gather_and_send_weights(
    model: torch.nn.Module,
    sender: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    timings: dict[str, float] | None = None,
    profile: list | None = None,
    join_at_close: bool = False,
) -> None:
    """COLLECTIVE. A send can fail on the forwarding rank alone, so each runs under a deferred failure: a rank raising
    mid-loop would leave every peer blocked in the next gather until the watchdog fires. The caller closes the
    update. Only a caller that joins every rank on both success and failure can set ``join_at_close``.
    ``fold_adapters=False`` sends the frozen base alone, for an engine that serves the adapters apart.
    ``precision="fp8_block"`` quantizes the selected weights after the adapters are folded."""
    guard = DeferredRankFailure("weight-sync push to the rollout engine")
    start = getattr(sender, "start_expert_update", None)
    if start is not None and precision == "bf16":
        guard.run(start)
    # Only the HTTP worker can run before reshard. No forward's transient parameters may enter the push.
    t0 = time.perf_counter() if timings is not None else 0.0
    reshard_fsdp2_modules(model)
    t_reshard = time.perf_counter() if timings is not None else 0.0
    cacheable = precision == "bf16" and _DirectLayout.supports(model)
    layout = _direct_layouts.get(model) if cacheable else None
    bound = layout.bind(model) if layout is not None else None
    t_bind = time.perf_counter() if timings is not None else 0.0
    if bound is not None:
        # The same bare, adapter-free tree still owns every registration. Recursive unwrapping
        # would visit (and reassign) all its children again.
        ep_layers, params, buffers, dense = bound
        base, peft, folds, fp8_plan = model, False, {}, None
    else:
        layout = None
        peft = is_peft_model(model)
        ep_layers = dict(named_ep_layers(model))
        params = buffers = dense = None
        base = base_transformers_model(model)
        fp8_plan = Fp8RolloutPlan.for_config(base.config) if precision == "fp8_block" else None
        # Out of place, not PEFT's merge/unmerge, whose bf16 unmerge misses the frozen base by a rounding step.
        folds = lora_fold_targets(model) if fold_adapters else {}
    config = getattr(base, "config", None)
    if (
        bound is None
        and ep_layers
        and not peft
        and not folds
        and fp8_plan is None
        and not hand_sliced_suffixes(model)
        and all(
            _direct_wire_layer(layer) and not _engine_loaded_buffer_attrs(layer, config)
            for layer in ep_layers.values()
        )
    ):
        params = list(model.named_parameters())
        if (
            cacheable
            and base is model
            and all(
                isinstance(layer, EPMoELayerBase)
                and not layer._expert_lora_attrs
                and layer.FAMILY.engine_loaded_buffers is None
                for layer in ep_layers.values()
            )
            and not has_adapter_layers(model)
            # Check children through their parents. A custom iterator can omit its own subtree.
            and all(
                _DirectLayout.standard_walk(child)
                for module in model.modules()
                for child in module._modules.values()
                if child is not None
            )
        ):
            layout = _direct_layouts[model] = _DirectLayout(model, ep_layers)
        dense = list(_dense_params(model, ep_layers, params))
    t_plan = time.perf_counter() if timings is not None else 0.0
    forwarder = None
    if sender is not None:
        forwarder = guard.run(
            partial(
                _HubForwarder,
                sender,
                model,
                ep_layers,
                model.prefix if peft else None,
                guard,
                fp8_plan,
                base=base,
                params=params,
                buffers=buffers,
                layout=layout,
            )
        )

    def prepare_dense() -> None:
        started = time.perf_counter() if timings is not None else 0.0
        _send_dense_weights(
            model,
            ep_layers,
            forwarder,
            folds,
            params=dense,
            guard=guard,
            bucket_specs=layout.bucket_specs if layout is not None else None,
        )
        if timings is not None:
            timings["dense_ms"] = (time.perf_counter() - started) * 1e3

    t_ep0 = time.perf_counter() if timings is not None else 0.0
    cuda_origin = torch.cuda.Event(enable_timing=True) if timings is not None and torch.cuda.is_available() else None
    if cuda_origin is not None:
        cuda_origin.record()
    prepared = _send_ep_expert_weights(
        ep_layers,
        forwarder,
        guard,
        profile=profile,
        cuda_origin=cuda_origin,
        prepare_dense=prepare_dense if dense is not None else None,
        dense_bytes=sum(p.nbytes for _, p in dense) if dense is not None else 0,
    )
    if cuda_origin is not None and sender is not None:
        experts = getattr(sender, "_experts", None)
        set_done = getattr(experts, "set_ep_host_done_event", None) if experts is not None else None
        if set_done is not None:
            done_ev = torch.cuda.Event(enable_timing=True)
            done_ev.record()
            set_done(done_ev)
    t_buf0 = time.perf_counter() if timings is not None else 0.0
    if dense is None:
        _send_engine_loaded_buffers(ep_layers, forwarder, config)
    t_dense0 = time.perf_counter() if timings is not None else 0.0
    if not prepared:
        prepare_dense()
    t_dense1 = time.perf_counter() if timings is not None else 0.0
    prestage = getattr(sender, "prestage_pending_tail", None) if sender is not None else None
    if prestage is not None:
        guard.run(prestage)
    t_rej0 = time.perf_counter() if timings is not None else 0.0
    if prepared == _DenseSchedule.DIRECT and join_at_close:
        # Only the sender retains assemblies or runs guarded steps on this path.
        # Carry its first error through the close fence, never close a failed push.
        if guard.reason is not None:
            raise RuntimeError(f"{guard.what} failed on rank {FORWARDING_RANK}: {guard.reason}")
    elif prepared:
        # All ranks agreed on the early gather. A GPU verdict here would queue behind the unfinished sends.
        guard.store_reject("weight-sync-prepared")
    else:
        guard.reject()
    t_rej1 = time.perf_counter() if timings is not None else 0.0
    if timings is not None:
        timings["reshard_ms"] = (t_reshard - t0) * 1e3
        timings["ep_setup_ms"] = (t_ep0 - t_reshard) * 1e3
        timings["ep_setup_bind_ms"] = (t_bind - t_reshard) * 1e3
        timings["ep_setup_plan_ms"] = (t_plan - t_bind) * 1e3
        timings["ep_setup_forwarder_ms"] = (t_ep0 - t_plan) * 1e3
        timings["ep_setup_cached"] = float(bound is not None)
        timings["ep_ms"] = (t_buf0 - t_ep0) * 1e3 - (timings["dense_ms"] if prepared else 0.0)
        timings["client_early_dense"] = float(bool(prepared))
        timings["buffers_ms"] = (t_dense0 - t_buf0) * 1e3
        timings["prestage_ms"] = (t_rej0 - t_dense1) * 1e3 if prestage is not None else 0.0
        timings["guard_reject_ms"] = (t_rej1 - t_rej0) * 1e3


def _reject_missing_client() -> None:
    raise RuntimeError(
        "The weight-sync push reached its forwarding rank with no engine client: the gather would run and "
        "send nothing, leaving the engine serving the old weights. The client must be formed before a push "
        "(the environmental trainer's _form_weight_sync_group; online GRPO's TRL vllm_client)."
    )


def _intervals_overlap_ms(a_intervals: list[tuple[float, float]], b_intervals: list[tuple[float, float]]) -> float:
    """Total intersecting milliseconds between two interval lists."""
    total = 0.0
    for s0, e0 in a_intervals:
        for s1, e1 in b_intervals:
            lo = s0 if s0 > s1 else s1
            hi = e0 if e0 < e1 else e1
            if hi > lo:
                total += hi - lo
    return total


def _add_expert_timings(timings: dict[str, float], profile: list | None, sender: WeightSyncSender | None) -> None:
    """The CUDA-event time of this push's expert gathers and the expert stream's own spans (``expert_*`` keys, ms),
    both read once the push completed. The gather figure is the sum of per-layer stream times, which overlap the
    sends, so it is not a share of ``ep_ms``."""
    gathers = [ms for gather in profile or () if (ms := getattr(gather, "elapsed_ms", lambda: None)()) is not None]
    if gathers:
        timings["expert_gather_cuda_ms"] = sum(gathers)
    gather_intervals = [
        iv for gather in profile or () if (iv := getattr(gather, "interval_ms", lambda: None)()) is not None
    ]
    spans = getattr(sender, "last_expert_timing", None)
    for key, value in spans.items() if isinstance(spans, dict) else ():
        timings[f"expert_{key}"] = value
    send_intervals = getattr(sender, "_last_expert_send_intervals", None)
    if gather_intervals and isinstance(send_intervals, list) and send_intervals:
        timings["expert_gather_send_overlap_ms"] = _intervals_overlap_ms(gather_intervals, send_intervals)
    client_spans = getattr(sender, "last_client_timing", None)
    for key, value in client_spans.items() if isinstance(client_spans, dict) else ():
        timings[f"client_{key}"] = value


@contextmanager
def _push_verdict(what: str):
    """COLLECTIVE. Retire an interrupted ring only once every rank has left the push."""
    try:
        with barrier_on_exit(what):
            yield
    except BaseException:
        release_peer_ring()
        raise


def sync_weights_to_client(
    model: torch.nn.Module,
    client: WeightSyncSender | None,
    is_main: bool,
    is_tp_main: bool,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    timings: dict[str, float] | None = None,
) -> None:
    """COLLECTIVE. Only the forwarding rank (global main, TP rank 0) sends; its missing ``client`` is refused on every
    rank at the close's verdict."""
    forwarding = is_main and is_tp_main
    sender = client if forwarding else None
    profile: list | None = [] if timings is not None else None
    flush = DeferredRankFailure("weight-sync flush to the rollout engine")
    if forwarding and client is None:
        flush.run(_reject_missing_client)
    if sender is not None:
        t_scope0 = time.perf_counter() if timings is not None else 0.0
        flush.run(lambda: sender.scope_co_load_groups(name for name, _ in model.named_modules()))
        if timings is not None:
            timings["scope_ms"] = (time.perf_counter() - t_scope0) * 1e3
    # The verdict on the close also fences the next rollout. Even a direct caller
    # must join it on failure, after the sender has unwound the interrupted update.
    with _push_verdict(flush.what):
        try:
            gather_and_send_weights(
                model,
                sender if flush.reason is None else None,
                fold_adapters=fold_adapters,
                precision=precision,
                timings=timings,
                profile=profile,
                join_at_close=True,
            )
            t_fin0 = time.perf_counter() if timings is not None else 0.0
            if sender is not None:
                flush.run(sender.finish_weight_update)
            if flush.reason is not None:
                raise RuntimeError(f"{flush.what} failed on rank {FORWARDING_RANK}: {flush.reason}")
        except BaseException:
            if sender is not None:
                sender.abort_weight_update()
            raise
        if timings is not None:
            timings["finish_ms"] = (time.perf_counter() - t_fin0) * 1e3
            _add_expert_timings(timings, profile, sender)
        t_fl0 = time.perf_counter() if timings is not None else 0.0
    if timings is not None:
        timings["barrier_ms"] = (time.perf_counter() - t_fl0) * 1e3


def sync_trainer_weights(
    trainer, client: WeightSyncSender | None, *, fold_adapters: bool = True, precision: RolloutWeightPrecision = "bf16"
) -> None:
    """COLLECTIVE. ``client`` is the caller's handle on the main process."""
    model = unwrap_framework_wrappers(trainer.model)
    config = trainer.parallelism_config
    is_main = trainer.accelerator.is_main_process
    is_tp_main = (trainer._get_tp_rank() == 0) if config.is_tp_mode else True

    log_memory = env_flag("HALO_WEIGHT_SYNC_MEM_LOG")
    timings: dict[str, float] | None = {} if env_flag("HALO_WEIGHT_SYNC_TIMING_LOG") else None
    if log_memory:
        log_cuda_memory("weight-sync pre")

    t_sync0 = time.perf_counter() if timings is not None else 0.0
    sync_weights_to_client(
        model,
        client,
        is_main,
        is_tp_main,
        fold_adapters=fold_adapters,
        precision=precision,
        timings=timings,
    )

    if timings is not None and is_main:
        t_end = time.perf_counter()
        extra_keys = sorted(
            k for k in timings if k.startswith(("expert_", "client_", "ep_setup", "prestage", "guard_reject", "scope"))
        )
        logger.info(
            "weight-sync timing step=%s total_ms=%.1f reshard_ms=%.1f ep_ms=%.1f buffers_ms=%.1f "
            "dense_ms=%.1f finish_ms=%.1f barrier_ms=%.1f%s",
            trainer.state.global_step,
            (t_end - t_sync0) * 1e3,
            timings.get("reshard_ms", 0.0),
            timings.get("ep_ms", 0.0),
            timings.get("buffers_ms", 0.0),
            timings.get("dense_ms", 0.0),
            timings.get("finish_ms", 0.0),
            timings["barrier_ms"],
            "".join(f" {key}={timings[key]:.1f}" for key in extra_keys),
        )

    if log_memory:
        log_cuda_memory("weight-sync post")

    logger.debug(
        f"Synced distributed weights to the rollout engine at step {trainer.state.global_step} "
        f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
        f"expert_tp={config.is_expert_tp_mode}, peft={is_peft_model(model)})"
    )
