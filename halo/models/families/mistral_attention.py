"""Toolkit attention, rotary, LoRA, and dynamic checkpointing patches for Ministral 3 and Mistral 4: fused fp32 Triton
rotary + llama-4 query scaling, Hopper SM90 FlashAttention-3 / ATen FlashAttention-2 varlen and dense dispatch under
``sdpa``, in-place ``addmm_`` LoRA projections, VRAM-budgeted gradient checkpointing relaxation, and load-time kernel
warm-up. Idempotent; a changed upstream signature fails loud."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import weakref
from collections.abc import Callable, Iterator

import torch
import transformers.models.ministral3.modeling_ministral3 as ministral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
from torch import nn

from halo.env import mistral_auto_checkpoint_relax_enabled, mistral_cuda_graph_enabled, mistral_scaled_rope_enabled
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.fused_lora import extract_fused_lora_params, fused_lora_linear, fused_lora_linear_multi
from halo.kernels.mistral_scaled_rope import mistral_scaled_rope
from halo.kernels.varlen_flash_attention import (
    aten_varlen_flash_attention,
    hopper_fa3_dense_attention,
    supports_aten_varlen_flash_attention,
    supports_hopper_fa3_attention,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_WARMUP_TOKENS = 16
_VARLEN_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_MISTRAL_FUSED_MARKER = "_halo_mistral_fused_role"
_GLU_MUL_ATTR = "_halo_glu_mul"
_CHECKPOINT_SAFETY_FACTOR = 1.35
_CHECKPOINT_RESERVE_BYTES = 12 * 1024**3
_CACHED_FREE_CREDIT = 0.90
_logged_checkpoint_relax: set[tuple[str, int, int]] = set()
_skip_sdpa_causal_mask: contextvars.ContextVar[bool] = contextvars.ContextVar("_skip_sdpa_causal_mask", default=False)

UPSTREAM_MINISTRAL3_MODEL_FORWARD = ministral3_modeling.Ministral3Model.forward
UPSTREAM_MINISTRAL3_ATTENTION_FORWARD = ministral3_modeling.Ministral3Attention.forward
UPSTREAM_MINISTRAL3_CREATE_CAUSAL_MASK = ministral3_modeling.create_causal_mask
UPSTREAM_MINISTRAL3_CREATE_SLIDING_MASK = ministral3_modeling.create_sliding_window_causal_mask

UPSTREAM_MISTRAL4_MODEL_FORWARD = mistral4_modeling.Mistral4Model.forward
UPSTREAM_MISTRAL4_ATTENTION_FORWARD = mistral4_modeling.Mistral4Attention.forward
UPSTREAM_MISTRAL4_CREATE_CAUSAL_MASK = mistral4_modeling.create_causal_mask


def _has_varlen_kwargs(kwargs: dict) -> bool:
    return all(kwargs.get(key) is not None for key in _VARLEN_KEYS)


def _model_head_dim(config) -> int:
    qk_nope = getattr(config, "qk_nope_head_dim", None)
    qk_rope = getattr(config, "qk_rope_head_dim", None)
    if qk_nope is not None and qk_rope is not None:
        return int(qk_nope) + int(qk_rope)
    head_dim = getattr(config, "head_dim", None)
    return int(head_dim) if head_dim is not None else int(config.hidden_size) // int(config.num_attention_heads)


def _model_uses_sdpa_varlen(
    model: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> bool:
    if (
        attention_mask is not None
        or cache is not None
        or getattr(model.config, "_attn_implementation", None) != "sdpa"
        or not _has_varlen_kwargs(kwargs)
    ):
        return False
    if model.training and getattr(model.config, "attention_dropout", 0.0):
        return False
    probe = inputs_embeds if inputs_embeds is not None else model.embed_tokens.weight
    tensor = input_ids if input_ids is not None else inputs_embeds
    if tensor is None or not tensor.is_cuda:
        return False
    return supports_aten_varlen_flash_attention(probe.dtype, _model_head_dim(model.config))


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
        and query_bshd.is_cuda
        and supports_aten_varlen_flash_attention(query_bshd.dtype, query_bshd.shape[-1])
    )


def _uses_sdpa_fa3_dense_call(
    config,
    query_bshd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    dropout: float,
    sliding_window: int | None,
) -> bool:
    return (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and getattr(config, "_attn_implementation", None) == "sdpa"
        and query_bshd.is_cuda
        and supports_hopper_fa3_attention(
            query_bshd.dtype,
            query_bshd.shape[-1],
            query_bshd.device,
            varlen=False,
            sliding_window=sliding_window,
        )
    )


@contextlib.contextmanager
def single_document_sdpa_mask_skip(unwrapped_model: nn.Module) -> Iterator[None]:
    """Skip ``create_causal_mask``'s packed-sequence host probe when the caller guarantees a single contiguous
    unpadded ``[1, S]`` document (no restarts), provided SDPA/FA3 can serve it without a 4D mask."""
    cfg = getattr(unwrapped_model, "config", None)
    if cfg is None or not model_type_matches(cfg, "ministral3", "mistral4"):
        yield
        return
    tower = text_config(cfg)
    attn_impl = getattr(tower, "_attn_implementation", None) or getattr(cfg, "_attn_implementation", None)
    if attn_impl != "sdpa":
        yield
        return
    sliding_window = getattr(tower, "sliding_window", None)
    if sliding_window is not None:
        backbone = backbone_with_layers(base_transformers_model(unwrapped_model))
        probe = next((p for p in backbone.parameters()), None) if backbone is not None else None
        if probe is None or not supports_hopper_fa3_attention(
            probe.dtype, _model_head_dim(tower), probe.device, varlen=False, sliding_window=sliding_window
        ):
            yield
            return
    token = _skip_sdpa_causal_mask.set(True)
    try:
        yield
    finally:
        _skip_sdpa_causal_mask.reset(token)


def _wrap_causal_mask_fn(original_fn):
    @functools.wraps(original_fn)
    def wrapped(*args, **kwargs):
        if _skip_sdpa_causal_mask.get():
            return None
        return original_fn(*args, **kwargs)

    return wrapped


def _wrap_decoder_model_forward(original_forward):
    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if not _model_uses_sdpa_varlen(self, input_ids, inputs_embeds, attention_mask, cache, kwargs):
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        token = _skip_sdpa_causal_mask.set(True)
        try:
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        finally:
            _skip_sdpa_causal_mask.reset(token)

    return forward


@functools.wraps(UPSTREAM_MINISTRAL3_ATTENTION_FORWARD)
def _ministral3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    dropout = 0.0 if not self.training else self.attention_dropout
    sliding_window = getattr(self.config, "sliding_window", None)
    use_fused_rope = hidden_states.is_cuda and mistral_scaled_rope_enabled()
    can_sdpa_fast_attn = (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and getattr(self.config, "_attn_implementation", None) == "sdpa"
        and hidden_states.is_cuda
        and (
            _has_varlen_kwargs(kwargs)
            or supports_hopper_fa3_attention(
                hidden_states.dtype,
                self.head_dim,
                hidden_states.device,
                varlen=False,
                sliding_window=sliding_window,
            )
        )
    )
    use_fused_lora = extract_fused_lora_params(self.q_proj, hidden_states) is not None
    if not use_fused_rope and not can_sdpa_fast_attn and not use_fused_lora:
        return UPSTREAM_MINISTRAL3_ATTENTION_FORWARD(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache=cache,
            **kwargs,
        )

    batch_size, seq_length = hidden_states.shape[:-1]
    q_out, k_out, v_out = fused_lora_linear_multi((self.q_proj, self.k_proj, self.v_proj), hidden_states)
    query_bshd = q_out.view(batch_size, seq_length, -1, self.head_dim)
    key_bshd = k_out.view(batch_size, seq_length, -1, self.head_dim)
    value_bshd = v_out.view(batch_size, seq_length, -1, self.head_dim)

    cos, sin = position_embeddings
    rope_params = self.config.rope_parameters
    query_bshd, key_bshd = mistral_scaled_rope(
        query_bshd,
        key_bshd,
        cos,
        sin,
        position_ids,
        beta=rope_params.get("llama_4_scaling_beta"),
        max_position_embeddings=rope_params.get("original_max_position_embeddings"),
    )

    if _uses_sdpa_varlen_call(self.config, query_bshd, attention_mask, cache, dropout, kwargs):
        attn_output = aten_varlen_flash_attention(
            query_bshd.reshape(-1, query_bshd.shape[2], self.head_dim),
            key_bshd.reshape(-1, key_bshd.shape[2], self.head_dim),
            value_bshd.reshape(-1, value_bshd.shape[2], self.head_dim),
            kwargs["cu_seq_lens_q"],
            kwargs["cu_seq_lens_k"],
            kwargs["max_length_q"],
            kwargs["max_length_k"],
            scale=self.scaling,
            is_causal=self.is_causal,
            sliding_window=sliding_window,
        )
        return fused_lora_linear(self.o_proj, attn_output.view(batch_size, seq_length, -1)), None

    if _uses_sdpa_fa3_dense_call(self.config, query_bshd, attention_mask, cache, dropout, sliding_window):
        attn_output = hopper_fa3_dense_attention(
            query_bshd,
            key_bshd,
            value_bshd,
            scale=self.scaling,
            is_causal=self.is_causal,
            sliding_window=sliding_window,
        )
        return fused_lora_linear(self.o_proj, attn_output.reshape(batch_size, seq_length, -1)), None

    query_states = query_bshd.transpose(1, 2)
    key_states = key_bshd.transpose(1, 2)
    value_states = value_bshd.transpose(1, 2)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ministral3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, ministral3_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout,
        scaling=self.scaling,
        sliding_window=sliding_window,
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    return fused_lora_linear(self.o_proj, attn_output), attn_weights


@functools.wraps(UPSTREAM_MISTRAL4_ATTENTION_FORWARD)
def _mistral4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    dropout = 0.0 if not self.training else self.attention_dropout
    use_fused_rope = hidden_states.is_cuda and mistral_scaled_rope_enabled()
    can_sdpa_fast_attn = (
        attention_mask is None
        and dropout == 0.0
        and getattr(self.config, "_attn_implementation", None) == "sdpa"
        and hidden_states.is_cuda
        and (
            _has_varlen_kwargs(kwargs)
            or supports_hopper_fa3_attention(
                hidden_states.dtype, self.qk_head_dim, hidden_states.device, varlen=False
            )
        )
    )
    if cache is not None or (not use_fused_rope and not can_sdpa_fast_attn):
        return UPSTREAM_MISTRAL4_ATTENTION_FORWARD(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache=cache,
            **kwargs,
        )

    batch_size, seq_length = hidden_states.shape[:-1]
    if self.q_lora_rank is None:
        q_states = fused_lora_linear(self.q_proj, hidden_states)
        compressed_kv = fused_lora_linear(self.kv_a_proj_with_mqa, hidden_states)
    else:
        q_a_out, compressed_kv = fused_lora_linear_multi((self.q_a_proj, self.kv_a_proj_with_mqa), hidden_states)
        q_states = fused_lora_linear(self.q_b_proj, self.q_a_layernorm(q_a_out))
    query_bshd = q_states.view(batch_size, seq_length, -1, self.qk_head_dim)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
    k_rot_bshd = k_rot.view(batch_size, seq_length, 1, self.qk_rope_head_dim)

    cos, sin = position_embeddings
    rope_params = self.config.rope_parameters
    query_bshd, k_rot_bshd = mistral_scaled_rope(
        query_bshd,
        k_rot_bshd,
        cos,
        sin,
        position_ids,
        beta=rope_params.get("llama_4_scaling_beta"),
        max_position_embeddings=rope_params.get("original_max_position_embeddings"),
        nope_dim=self.qk_nope_head_dim,
        interleaved=bool(self.config.rope_interleave),
    )
    key_states, value_states = self.expand_kv(k_pass, k_rot_bshd.transpose(1, 2))

    if _uses_sdpa_varlen_call(self.config, query_bshd, attention_mask, cache, dropout, kwargs):
        attn_output = aten_varlen_flash_attention(
            query_bshd.reshape(-1, query_bshd.shape[2], self.qk_head_dim),
            key_states.transpose(1, 2).reshape(-1, key_states.shape[1], self.qk_head_dim),
            value_states.transpose(1, 2).reshape(-1, value_states.shape[1], self.v_head_dim),
            kwargs["cu_seq_lens_q"],
            kwargs["cu_seq_lens_k"],
            kwargs["max_length_q"],
            kwargs["max_length_k"],
            scale=self.scaling,
            is_causal=self.is_causal,
        )
        return fused_lora_linear(self.o_proj, attn_output.reshape(batch_size, seq_length, -1).contiguous()), None

    if _uses_sdpa_fa3_dense_call(self.config, query_bshd, attention_mask, cache, dropout, None):
        attn_output = hopper_fa3_dense_attention(
            query_bshd,
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            scale=self.scaling,
            is_causal=self.is_causal,
        )
        return fused_lora_linear(self.o_proj, attn_output.reshape(batch_size, seq_length, -1).contiguous()), None

    query_states = query_bshd.transpose(1, 2)
    attention_interface = mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, mistral4_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout,
        scaling=self.scaling,
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    return fused_lora_linear(self.o_proj, attn_output), attn_weights


def _warm_one_scaled_rope(
    device: torch.device,
    dtype: torch.dtype,
    n_q_heads: int,
    n_k_heads: int,
    nope_dim: int,
    rope_dim: int,
    beta: float | None,
    max_pos: int | None,
    interleaved: bool,
) -> None:
    q = torch.zeros(
        (1, _WARMUP_TOKENS, n_q_heads, nope_dim + rope_dim), device=device, dtype=dtype, requires_grad=True
    )
    k = torch.zeros((1, _WARMUP_TOKENS, n_k_heads, rope_dim), device=device, dtype=dtype, requires_grad=True)
    cos = torch.ones((1, _WARMUP_TOKENS, rope_dim), device=device, dtype=dtype)
    sin = torch.zeros((1, _WARMUP_TOKENS, rope_dim), device=device, dtype=dtype)
    pos = torch.arange(_WARMUP_TOKENS, device=device, dtype=torch.long).unsqueeze(0)
    q_out, k_out = mistral_scaled_rope(
        q,
        k,
        cos,
        sin,
        pos,
        beta=beta,
        max_position_embeddings=max_pos,
        nope_dim=nope_dim,
        interleaved=interleaved,
    )
    (q_out.sum() + k_out.sum()).backward()


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor._local_tensor if hasattr(tensor, "_local_tensor") else tensor


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _warm_one_flash_attention(
    device: torch.device,
    dtype: torch.dtype,
    n_q_heads: int,
    n_kv_heads: int,
    qk_dim: int,
    v_dim: int,
    scale: float,
    is_causal: bool,
    sliding_window: int | None,
) -> None:
    if supports_aten_varlen_flash_attention(dtype, qk_dim):
        half = _WARMUP_TOKENS // 2
        q = torch.zeros((_WARMUP_TOKENS, n_q_heads, qk_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((_WARMUP_TOKENS, n_kv_heads, qk_dim), device=device, dtype=dtype, requires_grad=True)
        v = torch.zeros((_WARMUP_TOKENS, n_kv_heads, v_dim), device=device, dtype=dtype, requires_grad=True)
        cu = torch.tensor([0, half, _WARMUP_TOKENS], device=device, dtype=torch.int32)
        out = aten_varlen_flash_attention(
            q,
            k,
            v,
            cu,
            cu,
            half,
            half,
            scale=scale,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )
        out.sum().backward()
    if supports_hopper_fa3_attention(dtype, qk_dim, device, varlen=False, sliding_window=sliding_window):
        qd = torch.zeros((1, _WARMUP_TOKENS, n_q_heads, qk_dim), device=device, dtype=dtype, requires_grad=True)
        kd = torch.zeros((1, _WARMUP_TOKENS, n_kv_heads, qk_dim), device=device, dtype=dtype, requires_grad=True)
        vd = torch.zeros((1, _WARMUP_TOKENS, n_kv_heads, v_dim), device=device, dtype=dtype, requires_grad=True)
        out_d = hopper_fa3_dense_attention(
            qd,
            kd,
            vd,
            scale=scale,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )
        out_d.sum().backward()


def warm_mistral_kernels(model: nn.Module) -> None:
    """Rank-local load-time warm-up for Ministral 3 and Mistral 4 scaled-RoPE, FA3/FA2 attention, and SwiGLU."""
    if not torch.cuda.is_available():
        return
    warmed_rope: set[tuple] = set()
    warmed_attn: set[tuple] = set()
    warmed_glu: set[tuple] = set()
    for module in model.modules():
        if isinstance(module, ministral3_modeling.Ministral3Attention):
            param = _local_tensor(module.q_proj.weight)
            if not _is_cuda_tensor(param):
                continue
            q_heads = param.shape[0] // module.head_dim
            k_heads = _local_tensor(module.k_proj.weight).shape[0] // module.head_dim
            if mistral_scaled_rope_enabled():
                rope_params = module.config.rope_parameters
                key = (
                    param.device,
                    param.dtype,
                    q_heads,
                    k_heads,
                    0,
                    module.head_dim,
                    False,
                    bool(rope_params.get("llama_4_scaling_beta")),
                )
                if key not in warmed_rope:
                    warmed_rope.add(key)
                    _warm_one_scaled_rope(
                        param.device,
                        param.dtype,
                        q_heads,
                        k_heads,
                        0,
                        module.head_dim,
                        rope_params.get("llama_4_scaling_beta"),
                        rope_params.get("original_max_position_embeddings"),
                        False,
                    )
            if (
                getattr(module.config, "_attn_implementation", None) == "sdpa"
                and getattr(module.config, "attention_dropout", 0.0) == 0.0
            ):
                sliding_window = getattr(module.config, "sliding_window", None)
                is_causal = bool(getattr(module, "is_causal", True))
                attn_key = (
                    param.device,
                    param.dtype,
                    q_heads,
                    k_heads,
                    module.head_dim,
                    module.head_dim,
                    is_causal,
                    sliding_window,
                )
                if attn_key not in warmed_attn:
                    warmed_attn.add(attn_key)
                    _warm_one_flash_attention(
                        param.device,
                        param.dtype,
                        q_heads,
                        k_heads,
                        module.head_dim,
                        module.head_dim,
                        float(module.scaling),
                        is_causal,
                        sliding_window,
                    )
        elif isinstance(module, mistral4_modeling.Mistral4Attention):
            proj = module.q_proj if module.q_lora_rank is None else module.q_b_proj
            param = _local_tensor(proj.weight)
            if not _is_cuda_tensor(param):
                continue
            q_heads = param.shape[0] // module.qk_head_dim
            if mistral_scaled_rope_enabled():
                rope_params = module.config.rope_parameters
                interleaved = bool(module.config.rope_interleave)
                key = (
                    param.device,
                    param.dtype,
                    q_heads,
                    1,
                    module.qk_nope_head_dim,
                    module.qk_rope_head_dim,
                    interleaved,
                    bool(rope_params.get("llama_4_scaling_beta")),
                )
                if key not in warmed_rope:
                    warmed_rope.add(key)
                    _warm_one_scaled_rope(
                        param.device,
                        param.dtype,
                        q_heads,
                        1,
                        module.qk_nope_head_dim,
                        module.qk_rope_head_dim,
                        rope_params.get("llama_4_scaling_beta"),
                        rope_params.get("original_max_position_embeddings"),
                        interleaved,
                    )
            if (
                getattr(module.config, "_attn_implementation", None) == "sdpa"
                and getattr(module.config, "attention_dropout", 0.0) == 0.0
            ):
                is_causal = bool(getattr(module, "is_causal", True))
                attn_key = (
                    param.device,
                    param.dtype,
                    q_heads,
                    q_heads,
                    module.qk_head_dim,
                    module.v_head_dim,
                    is_causal,
                    None,
                )
                if attn_key not in warmed_attn:
                    warmed_attn.add(attn_key)
                    _warm_one_flash_attention(
                        param.device,
                        param.dtype,
                        q_heads,
                        q_heads,
                        module.qk_head_dim,
                        module.v_head_dim,
                        float(module.scaling),
                        is_causal,
                        None,
                    )
        elif fused_glu_enabled() and type(module).__name__ in ("Ministral3MLP", "Mistral4MLP"):
            combine = getattr(module, "_halo_glu_mul", None)
            up_proj = getattr(module, "up_proj", None)
            if isinstance(combine, GluCombine) and up_proj is not None:
                up_w = _local_tensor(up_proj.weight)
                if not _is_cuda_tensor(up_w):
                    continue
                width = int(up_w.shape[0])
                key = (up_w.device, up_w.dtype, width, combine)
                if key not in warmed_glu:
                    warmed_glu.add(key)
                    gate = torch.zeros(
                        (_WARMUP_TOKENS, width), device=up_w.device, dtype=up_w.dtype, requires_grad=True
                    )
                    up = torch.zeros((_WARMUP_TOKENS, width), device=up_w.device, dtype=up_w.dtype, requires_grad=True)
                    combine(gate, up).sum().backward()


def _ministral3_native_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * w`` in llama casting mode via ``torch.nn.functional.rms_norm``."""
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    normed = torch.nn.functional.rms_norm(hidden_states, (hidden_states.shape[-1],), None, eps)
    return self.weight * normed


def apply_ministral3_liger_fusions(*, rms_norm: bool = True, swiglu: bool = True) -> list[str]:
    """Install native ``F.rms_norm`` on ``Ministral3RMSNorm`` and fused SwiGLU on ``Ministral3MLP`` when Liger is enabled."""
    patched: list[str] = []
    if rms_norm:
        norm_cls = ministral3_modeling.Ministral3RMSNorm
        if getattr(norm_cls, _MISTRAL_FUSED_MARKER, None) != "rms_norm":

            class _NativeMinistral3RMSNorm(norm_cls):
                forward = _ministral3_native_rms_norm_forward

            _NativeMinistral3RMSNorm.__name__ = norm_cls.__name__
            _NativeMinistral3RMSNorm.__qualname__ = norm_cls.__qualname__
            _NativeMinistral3RMSNorm.__module__ = norm_cls.__module__
            setattr(_NativeMinistral3RMSNorm, _MISTRAL_FUSED_MARKER, "rms_norm")
            ministral3_modeling.Ministral3RMSNorm = _NativeMinistral3RMSNorm
        patched.append("RMSNorm(Ministral3RMSNorm)")

    if swiglu:
        mlp_cls = ministral3_modeling.Ministral3MLP
        if getattr(mlp_cls, _MISTRAL_FUSED_MARKER, None) != "glu_mlp":
            orig_forward = mlp_cls.forward

            class _FusedMinistral3MLP(mlp_cls):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    combine = getattr(self, _GLU_MUL_ATTR, None)
                    if combine is None:
                        if extract_fused_lora_params(self.gate_proj, x) is None:
                            return orig_forward(self, x)
                        gate, up = fused_lora_linear_multi((self.gate_proj, self.up_proj), x)
                        return fused_lora_linear(self.down_proj, self.act_fn(gate) * up)
                    gate, up = fused_lora_linear_multi((self.gate_proj, self.up_proj), x)
                    return fused_lora_linear(self.down_proj, combine(gate, up))

            _FusedMinistral3MLP.__name__ = mlp_cls.__name__
            _FusedMinistral3MLP.__qualname__ = mlp_cls.__qualname__
            _FusedMinistral3MLP.__module__ = mlp_cls.__module__
            setattr(_FusedMinistral3MLP, _MISTRAL_FUSED_MARKER, "glu_mlp")
            ministral3_modeling.Ministral3MLP = _FusedMinistral3MLP
        patched.append("GLU(Ministral3MLP)")

    return patched


def estimate_mistral_layer_activation_bytes(config, n_tokens: int, dtype_bytes: int = 2) -> int:
    """Conservative upper-bound activation memory (bytes) per uncheckpointed Ministral 3 / Mistral 4 layer."""
    cfg = text_config(config)
    h = int(cfg.hidden_size)
    nh = int(cfg.num_attention_heads)
    nkv = int(getattr(cfg, "num_key_value_heads", nh))
    hd = _model_head_dim(cfg)
    inter = int(getattr(cfg, "intermediate_size", 4 * h))
    if getattr(cfg, "n_routed_experts", None):
        moe_inter = int(getattr(cfg, "moe_intermediate_size", inter))
        topk = int(getattr(cfg, "num_experts_per_tok", 1))
        inter = max(inter, moe_inter * topk)
    per_tok_per_layer = (4 * h + 2 * nh * hd + 2 * nkv * hd + 3 * inter) * dtype_bytes
    return max(1, int(n_tokens * per_tok_per_layer * _CHECKPOINT_SAFETY_FACTOR))


def _plan_checkpoint_relax_indices(
    free_bytes: int,
    per_layer_bytes: int,
    n_layers: int,
    reserve_bytes: int = _CHECKPOINT_RESERVE_BYTES,
) -> tuple[int, ...]:
    """Choose the largest layer subset whose estimated activations fit inside ``free_bytes - reserve_bytes``."""
    if n_layers <= 0 or per_layer_bytes <= 0 or free_bytes <= reserve_bytes:
        return ()
    count = min(n_layers, int((free_bytes - reserve_bytes) // per_layer_bytes))
    if count <= 0:
        return ()
    if count >= n_layers:
        return tuple(range(n_layers))
    return tuple((i * n_layers) // count for i in range(count))


def _effective_cuda_free_bytes(device: torch.device) -> tuple[int, int]:
    """Driver-free VRAM plus reusable caching-allocator blocks (discounted for fragmentation), zero stream sync."""
    free_driver, total = torch.cuda.mem_get_info(device)
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return free_driver + int(cached_free * _CACHED_FREE_CREDIT), total


_BACKBONE_STRUCT_CACHE: weakref.WeakKeyDictionary[nn.Module, tuple[int, bool, tuple[nn.Dropout, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _backbone_struct_info(backbone: nn.Module) -> tuple[bool, tuple[nn.Dropout, ...]]:
    """Cached structural properties of ``backbone``: plain-dense status and all ``nn.Dropout`` submodules."""
    params = list(backbone.parameters())
    n_params = len(params)
    cached = _BACKBONE_STRUCT_CACHE.get(backbone)
    if cached is not None and cached[0] == n_params:
        return cached[1], cached[2]
    dropouts: list[nn.Dropout] = []
    has_ep = False
    for mod in backbone.modules():
        if isinstance(mod, nn.Dropout):
            dropouts.append(mod)
        if hasattr(mod, "ep_config"):
            has_ep = True
    is_plain = not (has_ep or any(hasattr(p, "_local_tensor") or type(p.data) is not torch.Tensor for p in params))
    dropouts_tuple = tuple(dropouts)
    _BACKBONE_STRUCT_CACHE[backbone] = (n_params, is_plain, dropouts_tuple)
    return is_plain, dropouts_tuple


def _backbone_is_plain_dense(backbone: nn.Module) -> bool:
    """True when ``backbone`` has no DTensors, non-plain Parameter subclasses, or EP routing modules."""
    return _backbone_struct_info(backbone)[0]


def _has_active_dropout(backbone: nn.Module) -> bool:
    return any(mod.p > 0.0 and mod.training for mod in _backbone_struct_info(backbone)[1])


@contextlib.contextmanager
def maybe_relax_mistral_checkpointing(
    unwrapped_model: nn.Module,
    n_tokens: int,
    *,
    device: torch.device | None = None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None = None,
) -> Iterator[None]:
    """Temporarily disable gradient checkpointing on Ministral 3 / Mistral 4 decoder layers that safely fit inside
    live CUDA VRAM headroom, preserving exact math and restoring ``gradient_checkpointing`` on exit."""
    if not (
        mistral_auto_checkpoint_relax_enabled()
        and torch.is_grad_enabled()
        and unwrapped_model.training
        and n_tokens > 0
    ):
        yield
        return
    cfg = getattr(unwrapped_model, "config", None)
    if cfg is None or not model_type_matches(cfg, "ministral3", "mistral4"):
        yield
        return
    backbone = backbone_with_layers(base_transformers_model(unwrapped_model))
    layers = decoder_layers(backbone) if backbone is not None else None
    if not layers:
        yield
        return
    active_layers = [layer for layer in layers if getattr(layer, "gradient_checkpointing", False)]
    if not active_layers:
        yield
        return
    if getattr(text_config(cfg), "attention_dropout", 0.0):
        yield
        return
    if not _backbone_is_plain_dense(backbone) or _has_active_dropout(backbone):
        yield
        return
    probe_device = device or next((p.device for p in backbone.parameters()), torch.device("cpu"))
    if probe_device.type != "cuda":
        if mem_info_fn is None:
            yield
            return
    elif mem_info_fn is None:
        mem_info_fn = _effective_cuda_free_bytes

    free_bytes, _ = mem_info_fn(probe_device)
    probe_dtype = next((p.dtype for p in backbone.parameters()), torch.bfloat16)
    per_layer_bytes = estimate_mistral_layer_activation_bytes(cfg, n_tokens, dtype_bytes=probe_dtype.itemsize)
    relax_positions = set(_plan_checkpoint_relax_indices(free_bytes, per_layer_bytes, len(active_layers)))
    relaxed = [(layer, layer.gradient_checkpointing) for pos, layer in enumerate(active_layers) if pos in relax_positions]
    if relaxed:
        model_type = str(getattr(text_config(cfg), "model_type", getattr(cfg, "model_type", None)))
        log_key = (model_type, len(relaxed), len(active_layers))
        if log_key not in _logged_checkpoint_relax:
            _logged_checkpoint_relax.add(log_key)
            if is_global_main_process():
                gib = 1024**3
                logger.info(
                    f"Mistral dynamic checkpoint relaxation: {len(relaxed)}/{len(active_layers)} layers relaxed "
                    f"(model_type={model_type}, n_tokens={n_tokens}, est_total={len(relaxed) * per_layer_bytes / gib:.1f} GiB, "
                    f"free={free_bytes / gib:.1f} GiB)"
                )
    try:
        for layer, _ in relaxed:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, orig in relaxed:
            layer.gradient_checkpointing = orig


_SINGLE_DOC_GRAPH_BUCKETS = (512, 1024, 1536, 2048, 3072, 4096, 6144)


class _SingleDocBackboneModule(nn.Module):
    def __init__(self, unwrapped_model: nn.Module, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        # Keep non-submodule ref so lm_head/outer wrapper parameters are not registered in wrapper.parameters().
        self._unwrapped_ref = (unwrapped_model,)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        with single_document_sdpa_mask_skip(self._unwrapped_ref[0]):
            return self.backbone(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                use_cache=False,
            ).last_hidden_state


class _SingleDocGraphRunner:
    def __init__(self, unwrapped_model: nn.Module, backbone: nn.Module):
        self.unwrapped_model = unwrapped_model
        self.backbone = backbone
        self.pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
        self.buckets: dict[int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {}
        self.trainable_ptrs: tuple[int, ...] = ()
        self.adapter_mods = [m for m in backbone.modules() if isinstance(getattr(m, "disable_adapters", None), bool)]
        self.disabled = False

    def _current_trainable_ptrs(self) -> tuple[int, ...]:
        return tuple(p.data_ptr() for p in self.backbone.parameters() if p.requires_grad)

    def _get_or_capture(
        self, bucket_len: int, sample_ids: torch.Tensor, sample_pos: torch.Tensor
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
        if self.disabled:
            return None
        ptrs = self._current_trainable_ptrs()
        if not ptrs:
            return None
        if self.buckets and ptrs != self.trainable_ptrs:
            self.buckets.clear()
        self.trainable_ptrs = ptrs

        fn = self.buckets.get(bucket_len)
        if fn is not None:
            return fn

        wrapper = _SingleDocBackboneModule(self.unwrapped_model, self.backbone)
        s_ids = torch.zeros((1, bucket_len), dtype=sample_ids.dtype, device=sample_ids.device)
        s_pos = torch.zeros((1, bucket_len), dtype=sample_pos.dtype, device=sample_pos.device)
        try:
            graphed = torch.cuda.make_graphed_callables(
                wrapper,
                (s_ids, s_pos),
                num_warmup_iters=3,
                allow_unused_input=True,
                pool=self.pool,
            )
        except Exception as exc:
            self.disabled = True
            if is_global_main_process():
                logger.warning(f"Mistral single-doc CUDA graph disabled after capture fallback: {exc}")
            return None
        self.buckets[bucket_len] = graphed
        return graphed

    def run(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor | None:
        if any(m.disable_adapters or bool(getattr(m, "merged", False)) for m in self.adapter_mods):
            return None
        seq_len = int(input_ids.size(1))
        bucket_len = next((b for b in _SINGLE_DOC_GRAPH_BUCKETS if b >= seq_len), None)
        if bucket_len is None:
            return None
        fn = self._get_or_capture(bucket_len, input_ids, position_ids)
        if fn is None:
            return None
        if seq_len == bucket_len:
            return fn(input_ids, position_ids)
        padded_ids = input_ids.new_zeros((1, bucket_len))
        padded_pos = position_ids.new_zeros((1, bucket_len))
        padded_ids[:, :seq_len].copy_(input_ids)
        padded_pos[:, :seq_len].copy_(position_ids)
        return fn(padded_ids, padded_pos)[:, :seq_len, :]


_SINGLE_DOC_GRAPH_RUNNERS: weakref.WeakKeyDictionary[nn.Module, _SingleDocGraphRunner] = weakref.WeakKeyDictionary()


def forward_mistral_single_doc_backbone(
    unwrapped_model: nn.Module,
    backbone: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    kwargs: dict,
) -> torch.Tensor:
    """Run ``backbone`` for a packed/single-doc call, using a bucketed CUDA Graph when single-row & uncheckpointed."""
    cfg = getattr(unwrapped_model, "config", None)
    if (
        mistral_cuda_graph_enabled()
        and not kwargs
        and input_ids.size(0) == 1
        and input_ids.is_cuda
        and torch.is_grad_enabled()
        and unwrapped_model.training
        and cfg is not None
        and model_type_matches(cfg, "ministral3", "mistral4")
        and getattr(text_config(cfg), "attention_dropout", 0.0) == 0.0
        and _backbone_is_plain_dense(backbone)
        and not _has_active_dropout(backbone)
    ):
        layer_holder = backbone_with_layers(backbone)
        layers = decoder_layers(layer_holder) if layer_holder is not None else None
        if layers and all(not getattr(layer, "gradient_checkpointing", False) for layer in layers):
            runner = _SINGLE_DOC_GRAPH_RUNNERS.get(backbone)
            if runner is None:
                runner = _SingleDocGraphRunner(unwrapped_model, backbone)
                _SINGLE_DOC_GRAPH_RUNNERS[backbone] = runner
            out = runner.run(input_ids, position_ids)
            if out is not None:
                return out

    return backbone(
        input_ids=input_ids,
        attention_mask=None,
        position_ids=position_ids,
        use_cache=False,
        **kwargs,
    ).last_hidden_state


def apply_mistral_attention_patches() -> None:
    """Install fused scaled-RoPE and varlen SDPA attention patches on Ministral 3 and Mistral 4."""
    if ministral3_modeling.Ministral3Attention.forward is _ministral3_attention_forward:
        return
    patch = "apply_mistral_attention_patches"
    model_params = (
        "self",
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache",
        "inputs_embeds",
        "use_cache",
        "kwargs",
    )
    attn_params = ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs")
    verify_upstream_parameters(ministral3_modeling.Ministral3Model.forward, model_params, patch)
    verify_upstream_parameters(ministral3_modeling.Ministral3Attention.forward, attn_params, patch)
    verify_upstream_parameters(mistral4_modeling.Mistral4Model.forward, model_params, patch)
    verify_upstream_parameters(mistral4_modeling.Mistral4Attention.forward, attn_params, patch)

    ministral3_modeling.create_causal_mask = _wrap_causal_mask_fn(UPSTREAM_MINISTRAL3_CREATE_CAUSAL_MASK)
    ministral3_modeling.create_sliding_window_causal_mask = _wrap_causal_mask_fn(
        UPSTREAM_MINISTRAL3_CREATE_SLIDING_MASK
    )
    mistral4_modeling.create_causal_mask = _wrap_causal_mask_fn(UPSTREAM_MISTRAL4_CREATE_CAUSAL_MASK)

    patch_layer_forward(
        ministral3_modeling.Ministral3Model, _wrap_decoder_model_forward(UPSTREAM_MINISTRAL3_MODEL_FORWARD)
    )
    patch_layer_forward(ministral3_modeling.Ministral3Attention, _ministral3_attention_forward)
    patch_layer_forward(mistral4_modeling.Mistral4Model, _wrap_decoder_model_forward(UPSTREAM_MISTRAL4_MODEL_FORWARD))
    patch_layer_forward(mistral4_modeling.Mistral4Attention, _mistral4_attention_forward)
    register_kernel_warmup(warm_mistral_kernels)
    if is_global_main_process():
        logger.info(
            f"Applied Ministral 3 / Mistral 4 attention patches (scaled_rope_triton={mistral_scaled_rope_enabled()})"
        )
