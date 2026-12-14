"""Toolkit attention, rotary, norm, and MLP patches for Qwen3: fused fp32 Triton per-head QK-RMSNorm + split-half
RoPE, varlen ATen FlashAttention-2 dispatch under ``sdpa`` when ``cu_seq_lens_q`` is supplied, fused RMSNorm
and ``GluCombine.silu()`` when upstream Liger did not replace them, and load-time kernel warm-up. Idempotent; a
changed upstream signature fails loud."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import logging
from collections import Counter
from collections.abc import Callable, Iterator
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch import nn

from halo.env import (
    env_str,
    grpo_head_compaction_enabled,
    qwen3_auto_checkpoint_relax_enabled,
    qwen3_bwd_mlp_fp8_enabled,
    qwen3_compiled_decoder_enabled,
    qwen3_compiled_layer_enabled,
    qwen3_cpp_wrapper_enabled,
    qwen3_cuda_graph_enabled,
    qwen3_fa3_dense_enabled,
    qwen3_fa3_varlen_compile_enabled,
    qwen3_fp8_linear_enabled,
    qwen3_fused_layers_enabled,
    qwen3_fused_qk_rope_enabled,
    qwen3_graph_diag_enabled,
    qwen3_packed_cuda_graph_enabled,
    qwen3_packed_fp8_linear_enabled,
    qwen3_packed_offline_grpo_enabled,
)
from halo.kernels.active_logprobs import active_linear_logprobs, active_token_logprobs
from halo.kernels.fp8_linear import FP8WeightCache, require_fp8_linear, warm_fp8_backward, warm_fp8_transpose
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.packed_linear import bind_packed_weights, is_packed_weight_layout, packed_linear, packed_weight
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_norm_rope
from halo.kernels.qwen3_rms_norm import qwen3_rms_norm
from halo.kernels.qwen3_rms_norm import rms_norm_llama_pure as _rms_norm_llama_pure
from halo.kernels.varlen_flash_attention import (
    fa3_dense_attention,
    fa3_varlen_attention_op,
    supports_aten_varlen_flash_attention,
    supports_fa3_custom_op,
    supports_fa3_varlen_attention,
    varlen_flash_attention,
)
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.families.qwen3_cuda_graph import (
    CUDAGraphQwen3Decoder,
    Qwen3GraphLayer,
    Qwen3Segments,
    build_qwen3_decoder_graph,
    build_qwen3_layer_graph,
    qwen3_eager_decoder,
    qwen3_fp8_layers,
    signed_rotary_sine,
    warm_qwen3_decoder_graph,
    warm_qwen3_eager_layer,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import (
    resolve_cache_name,
    takes_legacy_cache_names,
    verify_upstream_parameters,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_WARMUP_TOKENS = 16
_WARMUP_VOCAB = 151936
_VARLEN_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_VARLEN_KEY_SET = frozenset(_VARLEN_KEYS)
_GLU_MUL_ATTR = "_halo_glu_mul"
_GLU_MUL_UNRESOLVED = object()
_CHECKPOINT_SAFETY_FACTOR = 2.5
_CHECKPOINT_RESERVE_BYTES = 12 * (1024**3)
_skip_sdpa_causal_mask: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_qwen3_skip_sdpa_causal_mask", default=False
)
_qwen3_mask_vetted: contextvars.ContextVar[bool] = contextvars.ContextVar("_qwen3_mask_vetted", default=False)
_checkpoint_relax_oom_ceiling: WeakKeyDictionary[nn.Module, int] = WeakKeyDictionary()
_COMPILED_QWEN3_LAYER_FN: Callable | None = None
_COMPILED_QWEN3_VARLEN_LAYER_FN: Callable | None = None


def _mark_dyn(tensor: torch.Tensor, dim: int) -> None:
    if tensor.dim() > dim and tensor.shape[dim] >= 2:
        torch._dynamo.mark_dynamic(tensor, dim)


def _tensor_is_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


UPSTREAM_QWEN3_MODEL_FORWARD = qwen3_modeling.Qwen3Model.forward
UPSTREAM_QWEN3_DECODER_LAYER_FORWARD = qwen3_modeling.Qwen3DecoderLayer.forward
UPSTREAM_QWEN3_ATTENTION_FORWARD = qwen3_modeling.Qwen3Attention.forward
UPSTREAM_QWEN3_RMS_NORM_FORWARD = qwen3_modeling.Qwen3RMSNorm.forward
UPSTREAM_QWEN3_MLP_FORWARD = qwen3_modeling.Qwen3MLP.forward
_FALLBACK_QWEN3_RMS_NORM_FORWARD = UPSTREAM_QWEN3_RMS_NORM_FORWARD
_FALLBACK_QWEN3_MLP_FORWARD = UPSTREAM_QWEN3_MLP_FORWARD
UPSTREAM_QWEN3_CREATE_CAUSAL_MASK = qwen3_modeling.create_causal_mask
UPSTREAM_QWEN3_CREATE_SLIDING_MASK = getattr(qwen3_modeling, "create_sliding_window_causal_mask", None)
_MODEL_CACHE_PARAM = resolve_cache_name(UPSTREAM_QWEN3_MODEL_FORWARD)
_ATTN_CACHE_PARAM = resolve_cache_name(UPSTREAM_QWEN3_ATTENTION_FORWARD)


def _has_varlen_kwargs(kwargs: dict) -> bool:
    return all(kwargs.get(key) is not None for key in _VARLEN_KEYS)


def _has_only_varlen_kwargs(kwargs: dict) -> bool:
    return len(kwargs) == len(_VARLEN_KEYS) and _VARLEN_KEY_SET.issuperset(kwargs) and _has_varlen_kwargs(kwargs)


def _model_head_dim(config) -> int:
    head_dim = getattr(config, "head_dim", None)
    return int(head_dim) if head_dim is not None else int(config.hidden_size) // int(config.num_attention_heads)


def _positions_are_unpacked(position_ids: torch.Tensor | None) -> bool:
    """True when ``position_ids`` is absent or strictly increments by 1 within every row (no packed document boundary)."""
    if position_ids is None or position_ids.shape[-1] <= 1:
        return True
    return bool((torch.diff(position_ids, dim=-1) == 1).all())


def _model_skips_causal_mask(
    model: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> bool:
    if (
        attention_mask is not None
        or cache is not None
        or getattr(model.config, "_attn_implementation", None) != "sdpa"
        or not getattr(model.config, "is_causal", True)
    ):
        return False
    if model.training and getattr(model.config, "attention_dropout", 0.0):
        return False
    probe = inputs_embeds if inputs_embeds is not None else model.embed_tokens.weight
    tensor = input_ids if input_ids is not None else inputs_embeds
    if tensor is None or not _tensor_is_cuda(tensor):
        return False
    if _has_varlen_kwargs(kwargs):
        head_dim = _model_head_dim(model.config)
        return supports_fa3_varlen_attention(
            probe.dtype, head_dim, device=probe.device
        ) or supports_aten_varlen_flash_attention(probe.dtype, head_dim)
    return position_ids is None and tensor.shape[0] == 1 and not getattr(model, "has_sliding_layers", False)


def _uses_sdpa_varlen_call(
    config,
    query_bshd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    dropout: float,
    kwargs: dict,
) -> bool:
    return (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and getattr(config, "_attn_implementation", None) == "sdpa"
        and _has_varlen_kwargs(kwargs)
        and _tensor_is_cuda(query_bshd)
        and (
            supports_fa3_varlen_attention(query_bshd.dtype, query_bshd.shape[-1], device=query_bshd.device)
            or supports_aten_varlen_flash_attention(query_bshd.dtype, query_bshd.shape[-1])
        )
    )


def _wrap_causal_mask_fn(original_fn):
    @functools.wraps(original_fn)
    def wrapped(*args, **kwargs):
        if _skip_sdpa_causal_mask.get():
            return None
        return original_fn(*args, **kwargs)

    return wrapped


def _rotate(x: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor) -> torch.Tensor:
    # Swapping two lanes is its own adjoint, avoiding a full-width scatter for each slice in backward.
    swapped = x.unflatten(-1, (2, x.shape[-1] // 2)).flip(-2).flatten(-2)
    return x * cos + swapped * signed_sin


def _project_qkv(x, q, k, v, query_width, kv_width):
    if k is None:
        # Packed weights are ordinary tensors. Dynamo otherwise makes the model widths symbolic too.
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(q)
        return F.linear(x, q).split((query_width, kv_width, kv_width), dim=-1)
    return F.linear(x, q), F.linear(x, k), F.linear(x, v)


def _project_mlp(x, gate, up, down):
    if up is None:
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(gate)
        gate_x, up_x = F.linear(x, gate).chunk(2, dim=-1)
    else:
        gate_x, up_x = F.linear(x, gate), F.linear(x, up)
    return F.linear(F.silu(gate_x) * up_x, down)


def _qwen3_layer_pure_forward(
    hidden_states: torch.Tensor,
    cos_unsq: torch.Tensor,
    sin_unsq: torch.Tensor,
    input_ln_w: torch.Tensor,
    q_proj_w: torch.Tensor,
    k_proj_w: torch.Tensor | None,
    v_proj_w: torch.Tensor | None,
    o_proj_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    post_ln_w: torch.Tensor,
    gate_proj_w: torch.Tensor,
    up_proj_w: torch.Tensor | None,
    down_proj_w: torch.Tensor,
    rms_eps: float,
    q_norm_eps: float,
    k_norm_eps: float,
    scaling: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool = True,
    enable_gqa: bool = True,
    use_fa3: bool = False,
    fa3_deterministic: bool = False,
    *,
    sine_is_signed: bool = False,
) -> torch.Tensor:
    """Zero-graph-break pure-PyTorch ``Qwen3DecoderLayer`` forward for unpadded causal ``sdpa`` sequences."""
    batch, seq_len, _ = hidden_states.shape
    x_norm = _rms_norm_llama_pure(hidden_states, input_ln_w, rms_eps)

    q, k, v = _project_qkv(x_norm, q_proj_w, k_proj_w, v_proj_w, num_heads * head_dim, num_kv_heads * head_dim)
    q = _rms_norm_llama_pure(q.view(batch, seq_len, num_heads, head_dim), q_norm_w, q_norm_eps)
    k = _rms_norm_llama_pure(k.view(batch, seq_len, num_kv_heads, head_dim), k_norm_w, k_norm_eps)
    v = v.view(batch, seq_len, num_kv_heads, head_dim)
    signed_sin = sin_unsq if sine_is_signed else signed_rotary_sine(sin_unsq)
    if use_fa3:
        cos_bshd, sin_bshd = cos_unsq.transpose(1, 2), signed_sin.transpose(1, 2)
        q, k = _rotate(q, cos_bshd, sin_bshd), _rotate(k, cos_bshd, sin_bshd)
        attn_out = fa3_dense_attention(
            q,
            k,
            v,
            scale=scaling,
            is_causal=is_causal,
            deterministic=fa3_deterministic,
        )
        hidden = hidden_states + F.linear(attn_out.reshape(batch, seq_len, num_heads * head_dim), o_proj_w)
    else:
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _rotate(q, cos_unsq, signed_sin), _rotate(k, cos_unsq, signed_sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scaling,
            enable_gqa=enable_gqa,
        )
        hidden = hidden_states + F.linear(
            attn_out.transpose(1, 2).reshape(batch, seq_len, num_heads * head_dim), o_proj_w
        )
    h_norm = _rms_norm_llama_pure(hidden, post_ln_w, rms_eps)
    mlp_out = _project_mlp(h_norm, gate_proj_w, up_proj_w, down_proj_w)
    return hidden + mlp_out


def _qwen3_varlen_layer_pure_forward(
    hidden_states: torch.Tensor,
    cos_bshd: torch.Tensor,
    sin_bshd: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    input_ln_w: torch.Tensor,
    q_proj_w: torch.Tensor,
    k_proj_w: torch.Tensor | None,
    v_proj_w: torch.Tensor | None,
    o_proj_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    post_ln_w: torch.Tensor,
    gate_proj_w: torch.Tensor,
    up_proj_w: torch.Tensor | None,
    down_proj_w: torch.Tensor,
    rms_eps: float,
    q_norm_eps: float,
    k_norm_eps: float,
    scaling: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_causal: bool = True,
    fa3_deterministic: bool = False,
) -> torch.Tensor:
    """Zero-graph-break pure-PyTorch ``Qwen3DecoderLayer`` forward for packed varlen ``[1, T, H]`` sequences on
    Hopper FlashAttention-3."""
    batch, seq_len, _ = hidden_states.shape
    x_norm = _rms_norm_llama_pure(hidden_states, input_ln_w, rms_eps)

    q, k, v = _project_qkv(x_norm, q_proj_w, k_proj_w, v_proj_w, num_heads * head_dim, num_kv_heads * head_dim)
    q = _rms_norm_llama_pure(q.view(batch, seq_len, num_heads, head_dim), q_norm_w, q_norm_eps)
    k = _rms_norm_llama_pure(k.view(batch, seq_len, num_kv_heads, head_dim), k_norm_w, k_norm_eps)
    v = v.view(batch, seq_len, num_kv_heads, head_dim)
    signed_sin = signed_rotary_sine(sin_bshd)
    q, k = _rotate(q, cos_bshd, signed_sin), _rotate(k, cos_bshd, signed_sin)

    attn_out = fa3_varlen_attention_op(
        q.reshape(-1, num_heads, head_dim),
        k.reshape(-1, num_kv_heads, head_dim),
        v.reshape(-1, num_kv_heads, head_dim),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scaling,
        is_causal=is_causal,
        deterministic=fa3_deterministic,
    )
    hidden = hidden_states + F.linear(attn_out.reshape(batch, seq_len, num_heads * head_dim), o_proj_w)
    h_norm = _rms_norm_llama_pure(hidden, post_ln_w, rms_eps)
    mlp_out = _project_mlp(h_norm, gate_proj_w, up_proj_w, down_proj_w)
    return hidden + mlp_out


def _get_compiled_qwen3_layer_fn() -> Callable:
    global _COMPILED_QWEN3_LAYER_FN
    if _COMPILED_QWEN3_LAYER_FN is None:
        _COMPILED_QWEN3_LAYER_FN = build_qwen3_layer_graph(
            _qwen3_layer_pure_forward, cpp_wrapper=qwen3_cpp_wrapper_enabled() and torch.cuda.is_available()
        )
    return _COMPILED_QWEN3_LAYER_FN


def _get_compiled_qwen3_varlen_layer_fn() -> Callable:
    global _COMPILED_QWEN3_VARLEN_LAYER_FN
    if _COMPILED_QWEN3_VARLEN_LAYER_FN is None:
        _COMPILED_QWEN3_VARLEN_LAYER_FN = torch.compile(_qwen3_varlen_layer_pure_forward, fullgraph=True, dynamic=True)
    return _COMPILED_QWEN3_VARLEN_LAYER_FN


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_no_bias_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and type(module.weight) in (torch.Tensor, nn.Parameter)
        and not _has_module_hooks(module)
    )


def _is_plain_rms_norm(module: nn.Module) -> bool:
    return (
        isinstance(module, qwen3_modeling.Qwen3RMSNorm)
        and getattr(module, "offset", 0.0) == 0.0
        and type(module.weight) in (torch.Tensor, nn.Parameter)
        and not _has_module_hooks(module)
    )


def _is_compilable_qwen3_layer(layer: nn.Module) -> bool:
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if attn is None or mlp is None or type(attn) is not qwen3_modeling.Qwen3Attention:
        return False
    if type(mlp) is not qwen3_modeling.Qwen3MLP:
        return False
    if getattr(attn, "sliding_window", None) is not None:
        return False
    if getattr(attn, "attention_dropout", 0.0) != 0.0:
        return False
    if _has_module_hooks(layer) or _has_module_hooks(attn) or _has_module_hooks(mlp):
        return False
    if isinstance(getattr(mlp, "act_fn", None), nn.Module) and _has_module_hooks(mlp.act_fn):
        return False
    if getattr(attn.config, "hidden_act", "silu") != "silu":
        return False
    if not (
        _is_plain_rms_norm(layer.input_layernorm)
        and _is_plain_rms_norm(layer.post_attention_layernorm)
        and _is_plain_rms_norm(attn.q_norm)
        and _is_plain_rms_norm(attn.k_norm)
    ):
        return False
    return all(
        _is_plain_no_bias_linear(proj)
        for proj in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        )
    )


def _projection_groups(layer):
    attn, mlp = layer.self_attn, layer.mlp
    return ((attn, (attn.q_proj, attn.k_proj, attn.v_proj)), (mlp, (mlp.gate_proj, mlp.up_proj)))


def _live_slab(module, projections):
    shape = getattr(module, "_halo_projection_shape", None)
    if shape is None or not all(_is_plain_no_bias_linear(proj) for proj in projections):
        return None
    # Only the leaves own storage. A device move or assign=True restore can replace it at any time.
    first = projections[0].weight
    if first.storage_offset() == 0 and first.untyped_storage().nbytes() == shape.numel() * first.element_size():
        slab = first.detach().as_strided(shape, (shape[1], 1))
        if is_packed_weight_layout(slab, *(proj.weight for proj in projections)):
            return slab
    module._halo_projection_shape = None
    logger.warning("Qwen3 projection storage changed. Using the current individual projections.")
    return None


def _bind_qwen3_slabs(backbone: nn.Module) -> bool:
    """Pack complete, untied projections only. Aliasing a projection elsewhere would break independent updates."""
    groups = [group for layer in backbone.layers for group in _projection_groups(layer)]
    pending = [(module, ps) for module, ps in groups if _live_slab(module, ps) is None]
    if not pending:
        return True
    counts = Counter(p.untyped_storage().data_ptr() for _, p in backbone.named_parameters(remove_duplicate=False))
    for _, projections in pending:
        for proj in projections:
            w = proj.weight
            if counts[w.untyped_storage().data_ptr()] != 1 or not w.is_contiguous() or w.grad is not None:
                return False
    for module, projections in pending:
        module._halo_projection_shape = bind_packed_weights(*(proj.weight for proj in projections)).shape
        # Liger's SwiGLU has no act_fn. The plain-layer guard already checked the configured SiLU activation.
        if type(module) is qwen3_modeling.Qwen3MLP and not hasattr(module, "act_fn"):
            setattr(module, _GLU_MUL_ATTR, GluCombine.silu())
    return True


def _layer_leaves(layer: nn.Module) -> tuple:
    attn, mlp = layer.self_attn, layer.mlp
    return (
        layer.input_layernorm.weight,
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.v_proj.weight,
        attn.o_proj.weight,
        attn.q_norm.weight,
        attn.k_norm.weight,
        layer.post_attention_layernorm.weight,
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
    )


def _layer_weights(layer: nn.Module, *, require_packed: bool = False) -> tuple:
    qkv, gate_up = (_live_slab(module, ps) for module, ps in _projection_groups(layer))
    if require_packed and (qkv is None or gate_up is None):
        return ()
    norm, q, k, v, out, qn, kn, post, gate, up, down = _layer_leaves(layer)
    if qkv is not None:
        q, k, v = packed_weight(qkv, q, k, v), None, None
    if gate_up is not None:
        gate, up = packed_weight(gate_up, gate, up), None
    return norm, q, k, v, out, qn, kn, post, gate, up, down


def _layer_spec(layer: nn.Module) -> tuple:
    attn = layer.self_attn
    return (
        float(layer.input_layernorm.variance_epsilon),
        float(attn.q_norm.variance_epsilon),
        float(attn.k_norm.variance_epsilon),
        float(attn.scaling),
        attn.q_proj.weight.shape[0] // attn.head_dim,
        attn.k_proj.weight.shape[0] // attn.head_dim,
        attn.head_dim,
    )


def _decoder_inputs(backbone: nn.Module, *, first_only: bool = False) -> tuple[tuple, ...]:
    first = backbone.layers[0].self_attn
    w = first.q_proj.weight
    fa3 = supports_fa3_custom_op(w.dtype, first.head_dim, device=w.device, dense=True)
    deterministic = fa3 and flash_attention_deterministic()
    inputs = []
    layers = (backbone.layers[0],) if first_only else backbone.layers
    for layer in layers:
        weights = _layer_weights(layer, require_packed=True)
        if not weights:
            return ()
        spec = _layer_spec(layer)
        num_heads, num_kv_heads, _ = spec[-3:]
        inputs.append((*weights, *spec, True, num_heads != num_kv_heads, fa3, deterministic))
    return tuple(inputs)


def _cuda_graph_layers(layers, *, packed: bool = False, bwd_mlp_fp8: bool = False) -> tuple[Qwen3GraphLayer, ...]:
    if not layers:
        return ()
    inputs = []
    first = layers[0].self_attn
    w = first.q_proj.weight
    fa3 = (
        supports_fa3_varlen_attention(w.dtype, first.head_dim, device=w.device)
        if packed
        else supports_fa3_custom_op(w.dtype, first.head_dim, device=w.device, dense=True)
    )
    deterministic = fa3 and (flash_attention_deterministic() or torch.are_deterministic_algorithms_enabled())
    for layer in layers:
        qkv, gate_up = (_live_slab(module, ps) for module, ps in _projection_groups(layer))
        if qkv is None or gate_up is None or layer.self_attn.head_dim != first.head_dim:
            return ()
        inputs.append(
            Qwen3GraphLayer(
                _layer_leaves(layer),
                qkv,
                gate_up,
                *_layer_spec(layer),
                float(layer.post_attention_layernorm.variance_epsilon),
                fa3,
                deterministic,
                bwd_mlp_fp8,
            )
        )
    return tuple(inputs)


def _supports_decoder_stack(backbone: nn.Module) -> bool:
    return (
        qwen3_compiled_layer_enabled()
        and qwen3_compiled_decoder_enabled()
        and qwen3_fused_layers_enabled()
        and qwen3_fused_qk_rope_enabled()
        and not getattr(backbone.config, "output_hidden_states", False)
        and not getattr(backbone.config, "output_attentions", False)
        and backbone.config.return_dict
        and len(backbone.layers) == backbone.config.num_hidden_layers
        and all(
            type(layer) is qwen3_modeling.Qwen3DecoderLayer and _is_compilable_qwen3_layer(layer)
            for layer in backbone.layers
        )
    )


def _single_row_decoder(backbone, input_ids, *, position_ids=None, segments=None):
    """Run one physical row, either dense or flattened with explicit document boundaries."""
    decoder = getattr(backbone, "_halo_decoder_graph", None) if segments is None else None
    cuda_decoder = getattr(backbone, "_halo_cuda_graph_decoder", None) if qwen3_cuda_graph_enabled() else None
    fp8 = getattr(backbone, "_halo_fp8_linear", False)
    bwd_mlp_fp8 = getattr(backbone, "_halo_bwd_mlp_fp8", False)
    requires_stack = fp8 or bwd_mlp_fp8
    direct = requires_stack or getattr(backbone, "_halo_eager_decoder", False)
    if cuda_decoder is not None and cuda_decoder.packed != (segments is not None):
        # A short final batch can have just one sequence. Use the same precision without the packed graph.
        cuda_decoder.record_eager("layout change")
        cuda_decoder = None
    if (
        (decoder is None and cuda_decoder is None and not direct)
        or (segments is None) != (position_ids is None)
        or (
            position_ids is not None
            and (position_ids.shape != input_ids.shape or position_ids.device != input_ids.device)
        )
        or (segments is not None and not segments.supports_layout(input_ids.size(1), input_ids.device))
        or not qwen3_packed_offline_grpo_enabled()
        or not backbone.training
        or not torch.is_grad_enabled()
        or input_ids.shape[0] != 1
        or input_ids.shape[1] < 2
        or not _supports_decoder_stack(backbone)
    ):
        return None
    checkpointed = any(layer.gradient_checkpointing for layer in backbone.layers)
    if checkpointed and cuda_decoder is not None:
        cuda_decoder.record_eager("checkpointing")
    if checkpointed and not direct:
        return None
    layers = (
        _cuda_graph_layers(backbone.layers, packed=segments is not None, bwd_mlp_fp8=bwd_mlp_fp8)
        if cuda_decoder is not None or direct
        else _decoder_inputs(backbone)
    )
    if not layers:
        if requires_stack:
            raise RuntimeError("Qwen3 FP8 projection storage changed. Reconfigure before training.")
        return None
    x = backbone.embed_tokens(input_ids)
    positions = position_ids if position_ids is not None else torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    cos, sin = backbone.rotary_emb(x, positions)
    with torch.autocast(device_type="cuda", enabled=False):
        if fp8:
            layers = qwen3_fp8_layers(layers, backbone._halo_fp8_weights)
        if checkpointed:
            # Relaxation can leave just part of a long packed batch checkpointed. Respect that decision
            # without recording a graph or changing the projection precision during recomputation.
            out = x
            for module, spec in zip(backbone.layers, layers, strict=True):
                if module.gradient_checkpointing:
                    out = module._gradient_checkpointing_func(qwen3_eager_decoder, out, cos, sin, (spec,), segments)
                else:
                    out = qwen3_eager_decoder(out, cos, sin, (spec,), segments)
        elif cuda_decoder is not None or direct:
            out = cuda_decoder(x, cos, sin, layers, segments) if cuda_decoder is not None else None
            if out is None:
                out = qwen3_eager_decoder(x, cos, sin, layers, segments)
        else:
            out = decoder(x, cos.unsqueeze(1), sin.unsqueeze(1), layers)
    return qwen3_modeling.BaseModelOutputWithPast(last_hidden_state=backbone.norm(out))


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_QWEN3_MODEL_FORWARD)
def _qwen3_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.FloatTensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
):
    call_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        _MODEL_CACHE_PARAM: cache,
        "inputs_embeds": inputs_embeds,
        "use_cache": use_cache,
        **kwargs,
    }
    vetted_token = _qwen3_mask_vetted.set(True)
    try:
        skip_mask = _model_skips_causal_mask(
            self, input_ids, inputs_embeds, attention_mask, position_ids, cache, kwargs
        )
        if skip_mask and input_ids is not None and inputs_embeds is None and use_cache is False:
            output = None
            if not kwargs:
                output = _single_row_decoder(self, input_ids)
            elif (
                _has_only_varlen_kwargs(kwargs)
                and position_ids is not None
                and kwargs["cu_seq_lens_q"] is kwargs["cu_seq_lens_k"]
                and type(kwargs["max_length_q"]) is int
                and type(kwargs["max_length_k"]) is int
                and kwargs["max_length_q"] == kwargs["max_length_k"]
            ):
                segments = Qwen3Segments(kwargs["cu_seq_lens_q"], kwargs["max_length_q"])
                output = _single_row_decoder(self, input_ids, position_ids=position_ids, segments=segments)
            if output is not None:
                return output
        if (
            (getattr(self, "_halo_fp8_linear", False) or getattr(self, "_halo_bwd_mlp_fp8", False))
            and self.training
            and torch.is_grad_enabled()
        ):
            raise RuntimeError(
                "Qwen3 FP8 needs one dense row or explicit packed segments. "
                "Disable HALO_QWEN3_FP8_LINEAR and HALO_QWEN3_BWD_MLP_FP8 for other layouts."
            )
        if not skip_mask:
            return UPSTREAM_QWEN3_MODEL_FORWARD(self, **call_kwargs)
        token = _skip_sdpa_causal_mask.set(True)
        try:
            return UPSTREAM_QWEN3_MODEL_FORWARD(self, **call_kwargs)
        finally:
            _skip_sdpa_causal_mask.reset(token)
    finally:
        _qwen3_mask_vetted.reset(vetted_token)


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_QWEN3_DECODER_LAYER_FORWARD)
def _qwen3_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    if (
        _tensor_is_cuda(hidden_states)
        and hidden_states.shape[0] == 1
        and not getattr(self, "_halo_eager_layer", False)
        and (not kwargs or (qwen3_fa3_varlen_compile_enabled() and _has_only_varlen_kwargs(kwargs)))
        and qwen3_compiled_layer_enabled()
        and qwen3_fused_qk_rope_enabled()
        and qwen3_fused_layers_enabled()
        and not self.gradient_checkpointing
        and attention_mask is None
        and cache is None
        and not use_cache
        and position_embeddings is not None
        and getattr(self.self_attn.config, "_attn_implementation", None) == "sdpa"
        and getattr(self.self_attn.config, "is_causal", True)
        and _is_compilable_qwen3_layer(self)
    ):
        attn = self.self_attn
        cos, sin = position_embeddings
        q_proj_w = attn.q_proj.weight
        spec = _layer_spec(self)
        num_heads, num_kv_heads, head_dim = spec[-3:]
        use_fa3 = supports_fa3_custom_op(q_proj_w.dtype, head_dim, device=q_proj_w.device)
        use_fa3_dense = use_fa3 and qwen3_fa3_dense_enabled()
        fa3_det = flash_attention_deterministic() if use_fa3 else False
        if not kwargs and (_qwen3_mask_vetted.get() or _positions_are_unpacked(position_ids)):
            return _get_compiled_qwen3_layer_fn()(
                hidden_states,
                cos.unsqueeze(1),
                sin.unsqueeze(1),
                *_layer_weights(self),
                *spec,
                hidden_states.shape[1] > 1,
                num_heads != num_kv_heads,
                use_fa3_dense,
                fa3_det,
            )
        if use_fa3 and qwen3_fa3_varlen_compile_enabled() and _has_only_varlen_kwargs(kwargs):
            cu_q = kwargs["cu_seq_lens_q"]
            cu_k = kwargs["cu_seq_lens_k"]
            cu_q_i32 = cu_q if cu_q.dtype == torch.int32 else cu_q.to(torch.int32)
            cu_k_i32 = cu_q_i32 if cu_k is cu_q else (cu_k if cu_k.dtype == torch.int32 else cu_k.to(torch.int32))
            return _get_compiled_qwen3_varlen_layer_fn()(
                hidden_states,
                cos.unsqueeze(2),
                sin.unsqueeze(2),
                cu_q_i32,
                cu_k_i32,
                int(kwargs["max_length_q"]),
                int(kwargs["max_length_k"]),
                *_layer_weights(self),
                *spec,
                getattr(attn, "is_causal", True),
                fa3_det,
            )
    return UPSTREAM_QWEN3_DECODER_LAYER_FORWARD(
        self,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )


def _rms_norm_params(norm: nn.Module) -> tuple[torch.Tensor, float] | None:
    if getattr(norm, "offset", 0.0) != 0.0 or _has_module_hooks(norm):
        return None
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm, "eps", None)
    if weight is None or eps is None:
        return None
    return weight, float(eps)


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_QWEN3_ATTENTION_FORWARD)
def _qwen3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
):
    dropout = 0.0 if not self.training else self.attention_dropout
    q_norm_params = (
        _rms_norm_params(self.q_norm) if _tensor_is_cuda(hidden_states) and qwen3_fused_qk_rope_enabled() else None
    )
    k_norm_params = _rms_norm_params(self.k_norm) if q_norm_params is not None else None
    use_fused_qk_rope = q_norm_params is not None and k_norm_params is not None
    use_varlen_sdpa = (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and getattr(self.config, "_attn_implementation", None) == "sdpa"
        and _has_varlen_kwargs(kwargs)
        and _tensor_is_cuda(hidden_states)
    )
    if not use_fused_qk_rope and not use_varlen_sdpa:
        return UPSTREAM_QWEN3_ATTENTION_FORWARD(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            **{_ATTN_CACHE_PARAM: cache, **kwargs},
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    projections = self.q_proj, self.k_proj, self.v_proj
    slab = _live_slab(self, projections)
    if slab is None:
        query, key, value = (proj(hidden_states) for proj in projections)
    else:
        qkv = packed_linear(hidden_states, slab, *(proj.weight for proj in projections))
        query, key, value = qkv.split([proj.out_features for proj in projections], dim=-1)
    query_bshd, key_bshd, value_bshd = (t.view(hidden_shape) for t in (query, key, value))
    cos, sin = position_embeddings

    if use_fused_qk_rope:
        q_weight, eps_q = q_norm_params
        k_weight, eps_k = k_norm_params
        query_bshd, key_bshd = qwen3_qk_norm_rope(
            query_bshd, key_bshd, q_weight, k_weight, cos, sin, eps_q=eps_q, eps_k=eps_k
        )
    else:
        q_normed = self.q_norm(query_bshd).transpose(1, 2)
        k_normed = self.k_norm(key_bshd).transpose(1, 2)
        q_rot, k_rot = qwen3_modeling.apply_rotary_pos_emb(q_normed, k_normed, cos, sin)
        query_bshd, key_bshd = q_rot.transpose(1, 2), k_rot.transpose(1, 2)

    if _uses_sdpa_varlen_call(self.config, query_bshd, attention_mask, cache, dropout, kwargs):
        attn_output = varlen_flash_attention(
            query_bshd.reshape(-1, query_bshd.shape[2], self.head_dim),
            key_bshd.reshape(-1, key_bshd.shape[2], self.head_dim),
            value_bshd.reshape(-1, value_bshd.shape[2], self.head_dim),
            kwargs["cu_seq_lens_q"],
            kwargs["cu_seq_lens_k"],
            kwargs["max_length_q"],
            kwargs["max_length_k"],
            scale=self.scaling,
            is_causal=getattr(self, "is_causal", True),
            sliding_window=getattr(self, "sliding_window", None),
            deterministic=flash_attention_deterministic(),
        )
        return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), None

    if _has_varlen_kwargs(kwargs) and _skip_sdpa_causal_mask.get() and attention_mask is None:
        raise RuntimeError(
            "Qwen3 skipped causal mask creation for varlen attention, but varlen flash guards refused dispatch; "
            "refusing unmasked upstream fallback to prevent cross-document leaks."
        )

    if (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and hidden_states.shape[0] == 1
        and _qwen3_mask_vetted.get()
        and getattr(self.config, "_attn_implementation", None) == "sdpa"
        and getattr(self.config, "is_causal", True)
        and getattr(self, "sliding_window", None) is None
        and not kwargs
        and _tensor_is_cuda(hidden_states)
    ):
        if supports_fa3_custom_op(query_bshd.dtype, self.head_dim, device=query_bshd.device, dense=True):
            attn_output = fa3_dense_attention(
                query_bshd,
                key_bshd,
                value_bshd,
                scale=self.scaling,
                is_causal=query_bshd.shape[1] > 1,
                deterministic=flash_attention_deterministic(),
            )
            return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), None
        query_states = query_bshd.transpose(1, 2)
        key_states = key_bshd.transpose(1, 2)
        value_states = value_bshd.transpose(1, 2)
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=query_bshd.shape[1] > 1,
            scale=self.scaling,
            enable_gqa=query_states.shape[1] != key_states.shape[1],
        )
        return self.o_proj(attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

    query_states = query_bshd.transpose(1, 2)
    key_states = key_bshd.transpose(1, 2)
    value_states = value_bshd.transpose(1, 2)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

    attention_interface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, qwen3_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout,
        scaling=self.scaling,
        sliding_window=getattr(self, "sliding_window", None),
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def _qwen3_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fuse normalization and scaling on supported CUDA rows."""
    if not (hidden_states.is_cuda and qwen3_fused_layers_enabled()):
        return _FALLBACK_QWEN3_RMS_NORM_FORWARD(self, hidden_states)
    return qwen3_rms_norm(hidden_states, self.weight, self.variance_epsilon)


def _resolve_qwen3_mlp_combine(module: nn.Module) -> GluCombine | None:
    combine = module.__dict__.get(_GLU_MUL_ATTR, _GLU_MUL_UNRESOLVED)
    if combine is _GLU_MUL_UNRESOLVED:
        combine = resolve_fused_glu_mul(getattr(module, "act_fn", None))
        setattr(module, _GLU_MUL_ATTR, combine)
    return combine


def _qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused Triton SwiGLU combine via ``GluCombine`` when ``HALO_QWEN3_FUSED_LAYERS=1`` on CUDA."""
    if isinstance(getattr(self, "act_fn", None), nn.Module) and _has_module_hooks(self.act_fn):
        return _FALLBACK_QWEN3_MLP_FORWARD(self, x)
    if _tensor_is_cuda(x) and qwen3_fused_layers_enabled() and fused_glu_enabled():
        combine = _resolve_qwen3_mlp_combine(self)
        if combine is not None:
            slab = _live_slab(self, (self.gate_proj, self.up_proj))
            if slab is not None:
                gate_up = packed_linear(x, slab, self.gate_proj.weight, self.up_proj.weight)
                return self.down_proj(combine.packed(gate_up))
            return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))
    return _FALLBACK_QWEN3_MLP_FORWARD(self, x)


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor._local_tensor if hasattr(tensor, "_local_tensor") else tensor


def _warm_one_qk_norm_rope(
    device: torch.device, dtype: torch.dtype, n_q_heads: int, n_k_heads: int, head_dim: int
) -> None:
    q = torch.zeros((1, _WARMUP_TOKENS, n_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, _WARMUP_TOKENS, n_k_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    q_w = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
    k_w = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, _WARMUP_TOKENS, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, _WARMUP_TOKENS, head_dim), device=device, dtype=dtype)
    q_out, k_out = qwen3_qk_norm_rope(q, k, q_w, k_w, cos, sin, eps_q=1e-6, eps_k=1e-6)
    (q_out.sum() + k_out.sum()).backward()


def _warm_one_active_logprobs(device: torch.device, dtype: torch.dtype, vocab_size: int = _WARMUP_VOCAB) -> None:
    logits = torch.zeros((_WARMUP_TOKENS, vocab_size), device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros((_WARMUP_TOKENS,), device=device, dtype=torch.long)
    active_token_logprobs(logits, targets).sum().backward()
    if grpo_head_compaction_enabled():
        hidden = logits.new_zeros((_WARMUP_TOKENS, 16), requires_grad=True)
        weight = logits.new_zeros((vocab_size, 16), requires_grad=True)
        active_linear_logprobs(hidden, weight, targets).sum().backward()


def _warm_one_rms_norm(device, dtype, width) -> None:
    x = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
    w = torch.ones(width, device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(qwen3_rms_norm(x, w, 1e-6).sum(), (x, w))


def _uses_cuda_graph_kernels(weight) -> bool:
    return (
        weight.is_cuda
        and weight.dtype == torch.bfloat16
        and qwen3_cuda_graph_enabled()
        and qwen3_packed_offline_grpo_enabled()
        and qwen3_compiled_decoder_enabled()
        and not qwen3_fa3_varlen_compile_enabled()
    )


def _warm_one_compiled_qwen3_layer(
    layer: nn.Module,
    *,
    compile_fn: Callable[[], Callable] | None = None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None = None,
) -> bool:
    if not (
        qwen3_compiled_layer_enabled()
        and qwen3_fused_qk_rope_enabled()
        and qwen3_fused_layers_enabled()
        and _is_compilable_qwen3_layer(layer)
        and getattr(layer.self_attn.config, "_attn_implementation", None) == "sdpa"
    ):
        return False
    attn = layer.self_attn
    weights = _layer_weights(layer)
    q_w = attn.q_proj.weight
    if not _tensor_is_cuda(q_w) and compile_fn is None:
        return False
    if mem_info_fn is None:
        if not _tensor_is_cuda(q_w):
            return False
        mem_info_fn = torch.cuda.mem_get_info
    free_bytes, _ = mem_info_fn(q_w.device)
    if free_bytes < 512 * (1024**2):
        return False
    hidden_size = int(weights[0].shape[0])
    head_dim = attn.head_dim
    x = torch.zeros((1, _WARMUP_TOKENS, hidden_size), device=q_w.device, dtype=q_w.dtype, requires_grad=True)
    cos = torch.ones((1, _WARMUP_TOKENS, head_dim), device=q_w.device, dtype=q_w.dtype)
    sin = torch.zeros((1, _WARMUP_TOKENS, head_dim), device=q_w.device, dtype=q_w.dtype)
    num_heads = q_w.shape[0] // head_dim
    num_kv_heads = attn.k_proj.weight.shape[0] // head_dim
    use_fa3 = supports_fa3_custom_op(q_w.dtype, head_dim, device=q_w.device)
    use_fa3_dense = use_fa3 and qwen3_fa3_dense_enabled()
    fa3_det = flash_attention_deterministic() if use_fa3 else False
    fn = (compile_fn or _get_compiled_qwen3_layer_fn)()
    cos_unsq = cos.unsqueeze(1)
    sin_unsq = sin.unsqueeze(1)
    if compile_fn is None:
        _mark_dyn(x, 1)
        _mark_dyn(cos_unsq, 2)
        _mark_dyn(sin_unsq, 2)
    out = fn(
        x,
        cos_unsq,
        sin_unsq,
        *weights,
        *_layer_spec(layer),
        True,
        num_heads != num_kv_heads,
        use_fa3_dense,
        fa3_det,
    )
    grad_inputs = [x, *(w for w in weights if w is not None and w.requires_grad)]
    torch.autograd.grad(out.sum(), grad_inputs, allow_unused=True)
    if use_fa3 and qwen3_fa3_varlen_compile_enabled() and compile_fn is None:
        v_fn = _get_compiled_qwen3_varlen_layer_fn()
        half = _WARMUP_TOKENS // 2
        cu = torch.tensor([0, half, _WARMUP_TOKENS], device=q_w.device, dtype=torch.int32)
        cos_v = cos.unsqueeze(2)
        sin_v = sin.unsqueeze(2)
        _mark_dyn(x, 1)
        _mark_dyn(cos_v, 1)
        _mark_dyn(sin_v, 1)
        _mark_dyn(cu, 0)
        v_out = v_fn(
            x,
            cos_v,
            sin_v,
            cu,
            cu,
            half,
            half,
            *weights,
            *_layer_spec(layer),
            True,
            fa3_det,
        )
        torch.autograd.grad(v_out.sum(), grad_inputs, allow_unused=True)
    return True


def warm_qwen3_kernels(model: nn.Module) -> None:
    """Warm rank-local Qwen3 attention, RMSNorm, GLU, active log-probs and optional compiled layers."""
    if not torch.cuda.is_available():
        return
    warmed_qk_rope: set[tuple] = set()
    warmed_rms: set[tuple] = set()
    warmed_glu: set[tuple] = set()
    warmed_logprobs: set[tuple] = set()
    warmed_compiled: set[tuple] = set()
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    out_w = getattr(out_emb, "weight", None)
    cfg = getattr(model, "config", None)
    vocab_size = (
        int(_local_tensor(out_w).shape[0])
        if out_w is not None
        else int(getattr(text_config(cfg), "vocab_size", _WARMUP_VOCAB) or _WARMUP_VOCAB)
    )
    if vocab_size <= 0:
        vocab_size = _WARMUP_VOCAB
    # Only a plain trainable stack can be packed by configure_qwen3_offline after placement.
    eager_stack = (
        type(model) is qwen3_modeling.Qwen3ForCausalLM
        and _uses_cuda_graph_kernels(model.model.embed_tokens.weight)
        and _supports_decoder_stack(model.model)
        and all(type(p) is nn.Parameter and p.requires_grad for p in model.model.parameters())
    )
    for module in model.modules():
        if isinstance(module, qwen3_modeling.Qwen3Attention):
            q_w = _local_tensor(module.q_proj.weight)
            if not q_w.is_cuda:
                continue
            if qwen3_fused_qk_rope_enabled():
                q_heads = q_w.shape[0] // module.head_dim
                k_heads = _local_tensor(module.k_proj.weight).shape[0] // module.head_dim
                key = (q_w.device, q_w.dtype, q_heads, k_heads, module.head_dim)
                if key not in warmed_qk_rope:
                    warmed_qk_rope.add(key)
                    _warm_one_qk_norm_rope(*key)
            if qwen3_packed_offline_grpo_enabled():
                lp_key = (q_w.device, q_w.dtype, vocab_size)
                if lp_key not in warmed_logprobs:
                    warmed_logprobs.add(lp_key)
                    _warm_one_active_logprobs(*lp_key)
        elif qwen3_fused_layers_enabled() and isinstance(module, qwen3_modeling.Qwen3RMSNorm):
            w = _local_tensor(module.weight)
            key = (w.device, w.dtype, w.numel())
            if w.is_cuda and key not in warmed_rms:
                warmed_rms.add(key)
                _warm_one_rms_norm(*key)
        elif qwen3_fused_layers_enabled() and fused_glu_enabled() and type(module) is qwen3_modeling.Qwen3MLP:
            up_proj = getattr(module, "up_proj", None)
            if up_proj is None:
                continue
            up_w = _local_tensor(up_proj.weight)
            if not up_w.is_cuda:
                continue
            combine = _resolve_qwen3_mlp_combine(module)
            if isinstance(combine, GluCombine):
                key = (up_w.device, up_w.dtype, int(up_w.shape[0]), combine)
                if key not in warmed_glu:
                    warmed_glu.add(key)
                    gate = torch.zeros(
                        (_WARMUP_TOKENS, int(up_w.shape[0])), device=up_w.device, dtype=up_w.dtype, requires_grad=True
                    )
                    up = torch.zeros(
                        (_WARMUP_TOKENS, int(up_w.shape[0])), device=up_w.device, dtype=up_w.dtype, requires_grad=True
                    )
                    combine(gate, up).sum().backward()
        elif (
            qwen3_compiled_layer_enabled()
            and qwen3_fused_qk_rope_enabled()
            and qwen3_fused_layers_enabled()
            and type(module) is qwen3_modeling.Qwen3DecoderLayer
            and _is_compilable_qwen3_layer(module)
        ):
            attn = module.self_attn
            q_w = attn.q_proj.weight
            module._halo_eager_layer = eager_stack
            if eager_stack:
                continue
            grad_mask = tuple(p.requires_grad for p in _layer_leaves(module))
            key = (
                q_w.device,
                q_w.dtype,
                int(module.input_layernorm.weight.shape[0]),
                int(q_w.shape[0]),
                int(attn.k_proj.weight.shape[0]),
                int(module.mlp.up_proj.weight.shape[0]),
                grad_mask,
            )
            if key not in warmed_compiled and _warm_one_compiled_qwen3_layer(module):
                warmed_compiled.add(key)


def estimate_qwen3_activation_bytes(config, n_tokens: int, dtype_bytes: int = 2) -> int:
    """Conservative upper-bound activation memory (bytes) for running Qwen3 layers without checkpointing."""
    cfg = text_config(config)
    h = int(cfg.hidden_size)
    inter = int(getattr(cfg, "intermediate_size", 4 * h))
    nh = int(cfg.num_attention_heads)
    nkv = int(getattr(cfg, "num_key_value_heads", nh))
    hd = _model_head_dim(cfg)
    nl = int(cfg.num_hidden_layers)
    per_tok_per_layer = (4 * h + 2 * nh * hd + 2 * nkv * hd + 3 * inter) * dtype_bytes
    return int(n_tokens * nl * per_tok_per_layer * _CHECKPOINT_SAFETY_FACTOR)


def _cuda_available_bytes(device: torch.device) -> tuple[int, int]:
    """Free device memory plus PyTorch's reserved-but-unallocated caching-allocator pool."""
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return min(free_bytes + cached_free, total_bytes), total_bytes


@torch.enable_grad()
def configure_qwen3_offline(
    model: nn.Module, *, batch_size: int | None = None, single_row: bool | None = None
) -> None:
    """Bind projections before optimizer setup. A known training batch size enables adaptive graph admission."""
    if type(model) is not qwen3_modeling.Qwen3ForCausalLM:
        return
    if batch_size is not None:
        if batch_size < 1 or single_row is not None:
            raise ValueError("Specify a positive training batch_size or the standalone single_row layout.")
        single_row = batch_size == 1
    if single_row is None:
        raise ValueError("Qwen3 offline setup requires batch_size or single_row.")
    backbone = model.model
    weight = backbone.embed_tokens.weight
    # Reconfiguration can also disable a previously captured layout after a move or a change of precision.
    backbone._halo_decoder_graph = None
    backbone._halo_cuda_graph_decoder = None
    backbone._halo_eager_decoder = False
    backbone._halo_fp8_linear = False
    backbone._halo_bwd_mlp_fp8 = False
    backbone._halo_fp8_weights = None
    explicit_fp8 = qwen3_fp8_linear_enabled()
    auto_packed_fp8 = (
        not explicit_fp8
        and batch_size is not None
        and not single_row
        and qwen3_packed_fp8_linear_enabled()
        and not env_str("HALO_QWEN3_FP8_LINEAR", "").strip()
        and _tensor_is_cuda(weight)
        and torch.cuda.is_available()
        and weight.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(weight.device) == (9, 0)
        and getattr(backbone.config, "hidden_size", 0) >= 1024
    )
    fp8 = explicit_fp8 or auto_packed_fp8
    bwd_mlp_fp8 = not fp8 and qwen3_bwd_mlp_fp8_enabled()
    requires_stack = fp8 or bwd_mlp_fp8
    eligible = (
        _tensor_is_cuda(weight)
        and weight.dtype == torch.bfloat16
        and qwen3_packed_offline_grpo_enabled()
        and qwen3_fused_layers_enabled()
        and qwen3_fused_qk_rope_enabled()
        and getattr(backbone.config, "_attn_implementation", None) == "sdpa"
        and backbone.layers
        and all(_is_compilable_qwen3_layer(layer) for layer in backbone.layers)
        and all(
            type(p) is nn.Parameter and p.device == weight.device and p.dtype == weight.dtype and p.requires_grad
            for p in backbone.parameters()
        )
    )
    if not eligible:
        if requires_stack:
            raise RuntimeError("Qwen3 FP8 requires a trainable single-device bf16 SDPA stack with fused layers.")
        return
    compile_varlen = qwen3_fa3_varlen_compile_enabled()
    stack = not compile_varlen and _supports_decoder_stack(backbone)
    if requires_stack and not stack:
        raise RuntimeError("Qwen3 FP8 requires direct decoder dispatch with varlen compilation disabled.")
    direct = single_row and stack
    eager_stack = stack and _uses_cuda_graph_kernels(weight)
    for layer in backbone.layers:
        layer._halo_eager_layer = eager_stack or requires_stack
    _checkpoint_relax_oom_ceiling.pop(backbone, None)
    if not _bind_qwen3_slabs(backbone):
        if requires_stack:
            raise RuntimeError("Qwen3 FP8 requires independent projections with no live gradients at setup.")
        logger.warning("Qwen3 projections share storage or have live gradients. Keeping individual projections.")
        return

    layer = backbone.layers[0]
    capture = eager_stack and (single_row or qwen3_packed_cuda_graph_enabled(fp8=explicit_fp8))
    # Keep forward rounding identical when switching only the MLP backward, including recomputation.
    eager_decoder = batch_size is not None and eager_stack
    if capture or requires_stack or eager_decoder:
        layers = _cuda_graph_layers(backbone.layers, packed=not single_row, bwd_mlp_fp8=bwd_mlp_fp8)
        if not layers:
            raise RuntimeError("Qwen3 decoder requires packed projection storage and uniform attention head width.")
        if requires_stack:
            for spec in layers:
                for matrix in spec.projections if fp8 else spec.projections[2:]:
                    require_fp8_linear(matrix)
        with torch.autocast(device_type="cuda", enabled=False):
            if fp8:
                if weight.is_cuda:
                    warm_fp8_transpose(weight.device)
                backbone._halo_fp8_weights = FP8WeightCache(capture=weight.is_cuda)
                layers = qwen3_fp8_layers(layers, backbone._halo_fp8_weights)
            elif bwd_mlp_fp8 and weight.is_cuda:
                warm_fp8_backward(weight.device)
            warm_qwen3_eager_layer(layers[0], _WARMUP_TOKENS, packed=not single_row)
            if capture:
                graph = CUDAGraphQwen3Decoder(
                    activation_bytes_per_token=estimate_qwen3_activation_bytes(backbone.config, 1),
                    reserve_bytes=_CHECKPOINT_RESERVE_BYTES + 2 * sum(p.nbytes for p in model.parameters()),
                    packed=not single_row,
                    batch_size=batch_size,
                )
                if single_row:
                    graph.warm_dense(layers)
                elif batch_size is not None:
                    graph.warm_packed(layers)
                backbone._halo_cuda_graph_decoder = graph
        backbone._halo_eager_decoder = eager_decoder
        backbone._halo_fp8_linear = fp8
        backbone._halo_bwd_mlp_fp8 = bwd_mlp_fp8
        logger.info(
            "Warmed %d Qwen3 layers (packed=%s, FP8=%s, backward MLP FP8=%s, graphs=%s).",
            len(layers),
            not single_row,
            fp8,
            bwd_mlp_fp8,
            capture,
        )
        return
    if weight.is_cuda:
        _warm_one_rms_norm(weight.device, weight.dtype, weight.size(1))
    if fused_glu_enabled():
        combine = _resolve_qwen3_mlp_combine(layer.mlp)
        if isinstance(combine, GluCombine):
            gate_up = weight.new_zeros((_WARMUP_TOKENS, 2 * layer.mlp.up_proj.out_features), requires_grad=True)
            torch.autograd.grad(combine.packed(gate_up).sum(), gate_up)
    # The varlen warm-up also traces the dense layer, so use the model's own loop for both layouts.
    if direct:
        free, _ = _cuda_available_bytes(weight.device)
        if free >= sum(p.nbytes for p in layer.parameters()) + _CHECKPOINT_RESERVE_BYTES:
            decoder = build_qwen3_decoder_graph(_qwen3_layer_pure_forward, cpp_wrapper=qwen3_cpp_wrapper_enabled())
            with torch.autocast(device_type="cuda", enabled=False):
                warm_qwen3_decoder_graph(decoder, _decoder_inputs(backbone, first_only=True), _WARMUP_TOKENS)
            backbone._halo_decoder_graph = decoder
    if backbone._halo_decoder_graph is None and (single_row or compile_varlen):
        _warm_one_compiled_qwen3_layer(layer)
    logger.info(
        "Packed QKV and gate/up across %d Qwen3 layers (single-row layer loop=%s).",
        len(backbone.layers),
        backbone._halo_decoder_graph is not None,
    )


def _uses_reentrant_checkpoint(layer: nn.Module) -> bool:
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    keywords = getattr(inspect.unwrap(fn), "keywords", None)
    if isinstance(keywords, dict) and "use_reentrant" in keywords:
        return bool(keywords["use_reentrant"])
    return True


def _plan_checkpoint_relax_indices(
    free_bytes: int, est_bytes: int, n_layers: int, reserve_bytes: int = _CHECKPOINT_RESERVE_BYTES
) -> tuple[int, ...]:
    if n_layers <= 0 or free_bytes < reserve_bytes:
        return ()
    if free_bytes >= est_bytes + reserve_bytes:
        return tuple(range(n_layers))
    if free_bytes >= (est_bytes // 2) + reserve_bytes:
        return tuple(range(0, n_layers, 2))
    return ()


@contextlib.contextmanager
def maybe_relax_qwen3_checkpointing(
    unwrapped_model: nn.Module,
    n_tokens: int,
    *,
    device: torch.device | None = None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None = None,
) -> Iterator[None]:
    """Temporarily disable Qwen3 layer checkpointing when CUDA VRAM headroom safely accommodates activations."""
    if not (qwen3_auto_checkpoint_relax_enabled() and torch.is_grad_enabled() and unwrapped_model.training):
        yield
        return
    cfg = getattr(unwrapped_model, "config", None)
    if not model_type_matches(cfg, "qwen3"):
        yield
        return
    backbone = getattr(unwrapped_model, "model", unwrapped_model)
    layers = getattr(backbone, "layers", None)
    if not layers or not any(getattr(layer, "gradient_checkpointing", False) for layer in layers):
        yield
        return
    if getattr(text_config(cfg), "attention_dropout", 0.0):
        yield
        return
    if any(hasattr(p, "_local_tensor") or type(p.data) is not torch.Tensor for p in backbone.parameters()) or any(
        isinstance(mod, nn.Dropout) and mod.p > 0.0 for mod in backbone.modules()
    ):
        yield
        return
    probe_device = device or next((p.device for p in backbone.parameters()), torch.device("cpu"))
    if probe_device.type != "cuda":
        if mem_info_fn is None:
            yield
            return
    elif mem_info_fn is None:
        mem_info_fn = _cuda_available_bytes

    active_layers = [
        (idx, layer)
        for idx, layer in enumerate(layers)
        if getattr(layer, "gradient_checkpointing", False) and not _uses_reentrant_checkpoint(layer)
    ]
    if not active_layers:
        yield
        return
    oom_ceiling = _checkpoint_relax_oom_ceiling.get(backbone)
    if oom_ceiling is not None and n_tokens >= oom_ceiling:
        yield
        return
    free_bytes, _ = mem_info_fn(probe_device)
    probe_dtype = next((p.dtype for p in backbone.parameters()), torch.bfloat16)
    est_bytes = estimate_qwen3_activation_bytes(cfg, n_tokens, dtype_bytes=probe_dtype.itemsize)
    relax_set = set(_plan_checkpoint_relax_indices(free_bytes, est_bytes, len(layers)))
    relaxed = [(layer, layer.gradient_checkpointing) for idx, layer in active_layers if idx in relax_set]
    try:
        for layer, _ in relaxed:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, orig in relaxed:
            layer.gradient_checkpointing = orig


def forward_with_qwen3_checkpoint_relax(
    unwrapped_model: nn.Module,
    n_tokens: int,
    forward_fn: Callable[[], torch.Tensor],
    *,
    device: torch.device | None = None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Run ``forward_fn`` under :func:`maybe_relax_qwen3_checkpointing`, retrying once with full checkpointing if
    temporarily uncheckpointed layers hit ``torch.cuda.OutOfMemoryError``."""
    backbone = getattr(unwrapped_model, "model", unwrapped_model)
    layers = getattr(backbone, "layers", None) or ()
    checkpointed = sum(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)
    was_relaxed = False
    caught_oom = False
    try:
        with maybe_relax_qwen3_checkpointing(unwrapped_model, n_tokens, device=device, mem_info_fn=mem_info_fn):
            remaining = sum(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)
            was_relaxed = remaining < checkpointed
            if qwen3_graph_diag_enabled():
                logger.info(
                    "Qwen3 checkpoint tokens=%d relaxed=%d/%d remaining=%d",
                    n_tokens,
                    checkpointed - remaining,
                    len(layers),
                    remaining,
                )
            return forward_fn()
    except torch.cuda.OutOfMemoryError:
        if not was_relaxed:
            raise
        caught_oom = True

    assert caught_oom
    prev_ceiling = _checkpoint_relax_oom_ceiling.get(backbone)
    _checkpoint_relax_oom_ceiling[backbone] = n_tokens if prev_ceiling is None else min(prev_ceiling, n_tokens)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.warning(
        f"Qwen3 checkpoint relaxation hit CUDA OOM at n_tokens={n_tokens}; restoring full gradient checkpointing "
        f"and retrying."
    )
    return forward_fn()


def apply_qwen3_patches() -> None:
    """Install fused QK-RMSNorm+RoPE, varlen SDPA attention, and fused layer patches on Qwen3."""
    global _FALLBACK_QWEN3_RMS_NORM_FORWARD, _FALLBACK_QWEN3_MLP_FORWARD
    if qwen3_modeling.Qwen3Attention.forward is _qwen3_attention_forward:
        return
    patch = "apply_qwen3_patches"
    verify_upstream_parameters(
        qwen3_modeling.Qwen3Model.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            _MODEL_CACHE_PARAM,
            "inputs_embeds",
            "use_cache",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        qwen3_modeling.Qwen3DecoderLayer.forward,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            _MODEL_CACHE_PARAM,
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        qwen3_modeling.Qwen3Attention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", _ATTN_CACHE_PARAM, "kwargs"),
        patch,
    )
    verify_upstream_parameters(qwen3_modeling.Qwen3RMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(qwen3_modeling.Qwen3MLP.forward, ("self", "x"), patch)

    qwen3_modeling.create_causal_mask = _wrap_causal_mask_fn(UPSTREAM_QWEN3_CREATE_CAUSAL_MASK)
    if UPSTREAM_QWEN3_CREATE_SLIDING_MASK is not None:
        qwen3_modeling.create_sliding_window_causal_mask = _wrap_causal_mask_fn(UPSTREAM_QWEN3_CREATE_SLIDING_MASK)

    patch_layer_forward(qwen3_modeling.Qwen3Model, _qwen3_model_forward)
    patch_layer_forward(qwen3_modeling.Qwen3DecoderLayer, _qwen3_decoder_layer_forward)
    patch_layer_forward(qwen3_modeling.Qwen3Attention, _qwen3_attention_forward)
    if qwen3_modeling.Qwen3RMSNorm.forward is not _qwen3_rms_norm_forward:
        _FALLBACK_QWEN3_RMS_NORM_FORWARD = qwen3_modeling.Qwen3RMSNorm.forward
        patch_layer_forward(qwen3_modeling.Qwen3RMSNorm, _qwen3_rms_norm_forward)
    if qwen3_modeling.Qwen3MLP.forward is not _qwen3_mlp_forward:
        _FALLBACK_QWEN3_MLP_FORWARD = qwen3_modeling.Qwen3MLP.forward
        patch_layer_forward(qwen3_modeling.Qwen3MLP, _qwen3_mlp_forward)
    register_kernel_warmup(warm_qwen3_kernels)
    if is_global_main_process():
        logger.info(
            f"Applied Qwen3 patches (fused_qk_rope={qwen3_fused_qk_rope_enabled()}, "
            f"fused_layers={qwen3_fused_layers_enabled()})"
        )
