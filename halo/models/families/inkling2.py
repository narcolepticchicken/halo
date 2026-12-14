"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import copy
import functools
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from halo.kernels.block_attention_residual import (
    block_attention_residual,
    fused_residuals_enabled,
    message_gate_mix,
    message_gate_pre_norm,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_sigmoid_gate_mul,
    fused_unweighted_rms_norm,
    fused_weighted_rms_norm,
    warm_inkling2_attention_ops,
)
from halo.kernels.inkling2_head_ce import (
    fused_inkling2_head_ce_enabled,
    inkling2_frozen_head_ce_sum,
    warm_inkling2_frozen_head_ce_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, logit_chunk_rows
from halo.kernels.relative_logit_attention import triton_relative_attention_enabled
from halo.kernels.short_convolution import (
    dynamic_short_conv,
    fused_short_conv_enabled,
    static_short_conv,
)
from halo.kernels.softcapped_swiglu import softcapped_swiglu, warm_softcapped_swiglu_kernels
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.attention.inkling2_projections import (
    pack_inkling2_projections,
    packed_attention_forward,
    packed_message_logits,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, warm_inkling2_relative_flex_kernels
from halo.models.families.inkling2_graph import Inkling2BackboneGraphRunner
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

# ``Inkling2TopKRouter``'s renormalization floor.
_ORIG_FUSED_HEAD_CE_SUM = fused_head_ce_sum
_TOPK_WEIGHT_NORM_EPS = 1e-20
_LOOP_ATTENTION_TYPES = (
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start,
# whether a row restarts, and whether generated monotone positions have zero crossing taps.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_NO_CROSSING_TAPS_ATTR = "_inkling2_no_crossing_taps"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, fused in Triton on CUDA to avoid fp32 stacked intermediates."""
    if partial_block_states.is_cuda and fused_residuals_enabled():
        return block_attention_residual(block_states, partial_block_states, self.query, self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def install_inkling2_projections(model: nn.Module) -> int:
    """Pack frozen Mini projections after single-device PEFT setup. Return the number of packed attention layers."""
    count = 0
    for module in model.modules():
        if type(module) in _LOOP_ATTENTION_TYPES:
            count += pack_inkling2_projections(module, attention=True)
        elif type(module) is inkling2_loop_modeling.Inkling2LoopMessageGate:
            pack_inkling2_projections(module, attention=False)
    return count


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _linear_input_dtype(linear: nn.Module) -> torch.dtype:
    weight = getattr(linear, "weight", None)
    if weight is not None:
        return weight.dtype
    base = getattr(linear, "base_layer", None)
    if base is not None and hasattr(base, "weight"):
        return base.weight.dtype
    return torch.float32


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Looped message gate ``(1 - forget) * hidden + gain * message``, fused in Triton on CUDA."""
    down_dtype = _linear_input_dtype(self.down_proj)
    if hidden_states.is_cuda and fused_residuals_enabled():
        gate_hidden = message_gate_pre_norm(hidden_states, message, self.norm.eps, down_dtype)
    else:
        gate_hidden = torch.cat([self.norm(hidden_states.float()), self.norm(message.float())], dim=-1).to(down_dtype)
    gate_hidden = self.down_proj(gate_hidden).float()
    logits = packed_message_logits(self, gate_hidden)
    if logits is None:
        forget_logits = self.forget_gate_proj(gate_hidden.to(_linear_input_dtype(self.forget_gate_proj)))
        message_logits = self.message_gate_proj(gate_hidden.to(_linear_input_dtype(self.message_gate_proj)))
        logits = (forget_logits, message_logits)
    if hidden_states.is_cuda and fused_residuals_enabled():
        return message_gate_mix(hidden_states, message, *logits)
    forget_gate = torch.tanh(logits[0].float())
    message_gate = torch.tanh(logits[1].float())
    return (1 - forget_gate) * hidden_states.float() + message_gate * message.float()


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Looped message attention residual, fused in Triton on CUDA without materializing fp32 stacked states."""
    if partial_block_states.is_cuda and fused_residuals_enabled():
        return block_attention_residual(
            block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        target = getattr(self, "_compact_rel_target", None)
        if target is not None:
            target._compact_rel_pair = (relative_states, self.proj)
            return relative_states.transpose(1, 2)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        message_input = kwargs.pop("_message_input", None)
        loop_layer_idx = kwargs.pop("_loop_layer_idx", None)
        if message_input is not None:
            if len(args) != 4:
                raise ValueError(
                    f"{type(self).__name__} expected 4 positional inputs with _message_input, got {len(args)}."
                )
            hidden_states, block_states, previous_block_states, previous_hidden_states = args
            messages = message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            args = (hidden_states, block_states, messages)

        attention = self.self_attn
        is_rel_flex = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        attention.relative_position_bias.emits_compact_logits = is_rel_flex
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        defer_rel_proj = (
            is_rel_flex
            and kwargs.get("cache") is None
            and args[0].is_cuda
            and triton_relative_attention_enabled()
        )
        attention.relative_position_bias._compact_rel_target = attention if defer_rel_proj else None
        attention._compact_rel_pair = None
        sliding_loop = type(self) is inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer
        if sliding_loop:
            attention._shared_loop_input = len(args) == 2 and kwargs.get("messages") is None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            if sliding_loop:
                attention._shared_loop_input = False
            attention.relative_position_bias._compact_rel_target = None
            attention._compact_rel_pair = None
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    if kernel_size <= 1 or getattr(position_ids, _NO_CROSSING_TAPS_ATTR, False):
        return ()
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _convolution_restart_state(convolution, hidden_states: torch.Tensor) -> tuple[bool, torch.Tensor | None]:
    """Validate document-restart invariants without triggering ``torch.nonzero`` device syncs."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2 or getattr(positions, _NO_CROSSING_TAPS_ATTR, False):
        return False, None
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return False, None
    if not _has_restart(positions):
        return False, None
    if hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return True, positions


def _short_convolution_forward(upstream):
    """On CUDA without a KV cache, run fused Triton causal short convolution (with inline restart isolation); on CPU
    or cache decode run upstream / nonzero-subtracted fallback."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            cache is None
            and not kwargs.get("seq_idx")
            and hidden_states.is_cuda
            and fused_short_conv_enabled()
        ):
            apply_restart, positions = _convolution_restart_state(self, hidden_states)
            return static_short_conv(
                hidden_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                positions,
                conv_mask,
                apply_restart_mask=apply_restart,
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a KV cache, run fused Triton dynamic short convolution (with inline restart isolation)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            cache is None
            and not kwargs.get("seq_idx")
            and hidden_states.is_cuda
            and fused_short_conv_enabled()
        ):
            apply_restart, positions = _convolution_restart_state(self, hidden_states)
            dynamic_weights = self.weight_proj(dynamic_input)
            return dynamic_short_conv(
                hidden_states,
                dynamic_weights,
                self.static_weight,
                num_heads=self.num_heads,
                position_ids=positions,
                conv_mask=conv_mask,
                apply_restart_mask=apply_restart,
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_CONDITIONAL_GEN_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)
_HEAD_TRANSFORM_CACHE_ATTR = "_halo_head_transform_cache"
_SUPPORTED_WARMUP_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TEXT_MODEL_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)


def _generated_monotone_position_ids(seq_len: int, device: torch.device, past_seen_tokens: int = 0) -> torch.Tensor:
    """Build monotone ``[1, seq_len]`` positions marked restart-free so convolutions skip GPU ``nonzero`` scans."""
    position_ids = (torch.arange(seq_len, device=device) + past_seen_tokens).unsqueeze(0)
    setattr(position_ids, _RESTARTS_ATTR, False)
    setattr(position_ids, _NO_CROSSING_TAPS_ATTR, True)
    return position_ids


def _text_model_forward(upstream):
    """Pre-seed generated monotone ``position_ids`` on ``Inkling2TextModel`` when ``position_ids`` is omitted."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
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
        if position_ids is None and (input_ids is None) != (inputs_embeds is None):
            source = input_ids if input_ids is not None else inputs_embeds
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = _generated_monotone_position_ids(source.shape[1], source.device, past_seen_tokens)
        return upstream(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    return forward


@merge_with_config_defaults
@capture_outputs
@takes_legacy_cache_names
def _loop_text_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
) -> inkling2_loop_modeling.MoeModelOutputWithPast:
    """Looped text backbone forward with later-pass ``message_input`` evaluated inside each looped layer's
    checkpoint frame (passing previous hidden and block states positionally and binding ``loop_layer_idx`` immutably)
    so the 24 FP32 message tensors are not retained across passes."""
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache and cache is None:
        cache = inkling2_loop_modeling.DynamicCache(config=self.config)

    if position_ids is None:
        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        position_ids = _generated_monotone_position_ids(
            inputs_embeds.shape[1], inputs_embeds.device, past_seen_tokens
        )

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": inkling2_loop_modeling.create_causal_mask(**mask_kwargs),
            "sliding_attention": inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs),
        }
    relative_distance_mapping = {
        "full_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }

    loop_start = self.config.loop_layer_index_start
    loop_end = self.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start

    if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

    def _run_eager_backbone(
        cur_embeds: torch.Tensor,
        cur_pos: torch.Tensor,
        cur_masks: dict[str, torch.Tensor | None],
        cur_rel_dists: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = cur_embeds
        block_states = cur_embeds.new_zeros(*cur_embeds.shape[:-1], 0, cur_embeds.shape[-1])

        # Pre-loop layers
        for decoder_layer in self.layers[:loop_start]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=cur_masks[decoder_layer.attention_type],
                relative_distance=cur_rel_dists[decoder_layer.attention_type],
                conv_mask=cur_masks["linear_attention"],
                cache=cache,
                position_ids=cur_pos,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        # First pass over loop layers
        for decoder_layer in self.layers[loop_start:loop_end]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=cur_masks[decoder_layer.attention_type],
                relative_distance=cur_rel_dists[decoder_layer.attention_type],
                conv_mask=cur_masks["linear_attention"],
                cache=cache,
                position_ids=cur_pos,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        # Remaining passes restart from the pre-loop states and compute FP32 messages inside each checkpointed layer.
        for loop_idx in range(1, self.config.loop_num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
                if decoder_layer.training and decoder_layer.gradient_checkpointing:
                    message_args = (previous_block_states, previous_hidden_states)
                    message_kwargs = {"_message_input": self.message_input, "_loop_layer_idx": int(loop_layer_idx)}
                else:
                    message_args = (self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx),)
                    message_kwargs = {}
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    *message_args,
                    **message_kwargs,
                    attention_mask=cur_masks[decoder_layer.attention_type],
                    relative_distance=cur_rel_dists[decoder_layer.attention_type],
                    conv_mask=cur_masks["linear_attention"],
                    cache=cache,
                    cache_offset=cache_offset,
                    position_ids=cur_pos,
                    **kwargs,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden_states

        # Post-loop layers
        for decoder_layer in self.layers[loop_end:]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=cur_masks[decoder_layer.attention_type],
                relative_distance=cur_rel_dists[decoder_layer.attention_type],
                conv_mask=cur_masks["linear_attention"],
                cache=cache,
                position_ids=cur_pos,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        hidden_states = self.final_input(block_states, hidden_states)[0]
        return self.norm(hidden_states).to(cur_embeds.dtype)

    hidden_states = None
    if (
        self.training
        and torch.is_grad_enabled()
        and cache is None
        and not use_cache
        and inputs_embeds.is_cuda
        and all(v in (None, False) for v in kwargs.values())
    ):
        runner = getattr(self, "_halo_graph_runner", None)
        if runner is None:
            runner = Inkling2BackboneGraphRunner(self)
            self._halo_graph_runner = runner
        hidden_states = runner.run(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            causal_mask_mapping=causal_mask_mapping,
            relative_distance_mapping=relative_distance_mapping,
            run_eager_backbone=_run_eager_backbone,
            sliding_window=getattr(self.config, "sliding_window", None),
        )
    if hidden_states is None:
        hidden_states = _run_eager_backbone(
            inputs_embeds, position_ids, causal_mask_mapping, relative_distance_mapping
        )
    return inkling2_loop_modeling.MoeModelOutputWithPast(
        last_hidden_state=hidden_states,
        cache=cache,
    )


_loop_text_model_forward._halo_loop_message_inside_checkpoint = True


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton RMSNorm in fp32 cast back to the input dtype."""
    if hidden_states.is_cuda and fused_residuals_enabled():
        return fused_unweighted_rms_norm(hidden_states, self.eps)
    return F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps).to(hidden_states.dtype)


def _rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and fused_residuals_enabled()
            and not self.weight.requires_grad
            and hidden_states.shape[-1] <= 4096
        ):
            return fused_weighted_rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return upstream(self, hidden_states)

    return forward


def _softcapped_swiglu_forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused softcapped SwiGLU saving only ``(gate, up)`` for backward."""
    return softcapped_swiglu(gate, up, self.gate_softcap, self.up_softcap)


_softcapped_swiglu_forward._halo_packed_glu = True


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused L2Clip saving only the input tensor for backward."""
    return fused_l2_clip(hidden_states, None, self.threshold)


def _scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Fused ScaledL2Clip saving only the input and scale for backward."""
    return fused_l2_clip(hidden_states, self.scale, self.threshold)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Fused LogScaledL2Clip combining scale, L2 clip, and log length scaling in one kernel."""
    return fused_l2_clip(
        hidden_states,
        self.scale,
        self.l2_clip.threshold,
        position_ids=position_ids,
        log_alpha=self.log_scale.log_scaling_alpha,
        log_floor=self.log_scale.log_scaling_n_floor,
    )


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused sigmoid attention output gating without fp32 intermediates."""
    pre_ptr = getattr(self, "_pre_gated_storage", None)
    if pre_ptr is not None:
        self._pre_gated_storage = None
        if attn_output.is_contiguous() and attn_output.untyped_storage().data_ptr() == pre_ptr:
            return self.linear(attn_output)
    return self.linear(fused_sigmoid_gate_mul(attn_output, self.gate_proj(hidden_states)))


_gated_output_projection_forward._halo_pre_gated_aware = True


def _cached_head_transform(model: nn.Module) -> HeadTransform:
    """Resolve and cache ``model``'s head transform so the meta-shell probe runs once per model."""
    text = text_config(model.config)
    key = (
        type(model),
        getattr(text, "final_logit_softcapping", None),
        getattr(text, "unpadded_vocab_size", None),
    )
    cached = getattr(model, _HEAD_TRANSFORM_CACHE_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    transform = resolve_head_transform(model)
    setattr(model, _HEAD_TRANSFORM_CACHE_ATTR, (key, transform))
    return transform


def _cpu_chunked_ce_and_correct(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked fp32 cross-entropy sum and correct-prediction count on CPU."""
    project = head
    if frozen_head:
        weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
        project = functools.partial(F.linear, weight=weight, bias=bias)

    def chunk_ce(chunk_hidden: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        logits = project(transform.scale_hidden(chunk_hidden)).float()
        if transform.vocab_size is not None:
            logits = logits[..., : transform.vocab_size]
        logits = transform.scale_logits(logits)
        return F.cross_entropy(logits, chunk_targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")

    vocab = transform.vocab_size or head.out_features
    chunk_rows = logit_chunk_rows(vocab)
    ce_sum = chunked_token_sum(chunk_ce, hidden, targets, chunk_rows)
    with torch.no_grad():
        correct = targets.new_zeros((), dtype=torch.float32)
        for chunk_hidden, chunk_targets in zip(hidden.split(chunk_rows), targets.split(chunk_rows), strict=True):
            logits = project(transform.scale_hidden(chunk_hidden)).float()
            if transform.vocab_size is not None:
                logits = logits[..., : transform.vocab_size]
            logits = transform.scale_logits(logits)
            correct = correct + (logits.argmax(dim=-1) == chunk_targets).sum().to(torch.float32)
    return ce_sum, correct


def _select_active_shift(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    active_shift_meta: tuple[torch.Tensor | None, torch.Tensor, bool, int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(shift_hidden, active_hidden, active_targets)`` without GPU boolean-mask ``nonzero`` sync when host
    active indices were precomputed by ``DistributedSFTTrainer._prepare_inputs``."""
    shift_hidden = hidden_states[..., :-1, :]
    if active_shift_meta is not None:
        active_idx, active_targets, all_active, expected_numel = active_shift_meta
        total_shift = shift_hidden.shape[0] * shift_hidden.shape[1]
        if total_shift == expected_numel:
            flat_hidden = shift_hidden.reshape(total_shift, shift_hidden.shape[-1])
            dev = hidden_states.device
            tgt_dev = active_targets if active_targets.device == dev else active_targets.to(dev)
            if all_active:
                return shift_hidden, flat_hidden, tgt_dev
            if active_idx is None:
                raise ValueError("_halo_active_shift omitted active_idx when all_active is False.")
            idx_dev = active_idx if active_idx.device == dev else active_idx.to(dev)
            return shift_hidden, flat_hidden.index_select(0, idx_dev), tgt_dev
    shift_targets = labels[..., 1:].to(shift_hidden.device)
    active_mask = shift_targets != LABEL_IGNORE_INDEX
    return shift_hidden, shift_hidden[active_mask], shift_targets[active_mask]


def _head_forward(upstream, output_cls, *, is_conditional: bool):
    """Fused active-token head cross-entropy when ``skip_logits=True``; stock projection and loss otherwise."""
    sig = inspect.signature(upstream)

    @takes_legacy_cache_names
    @can_return_tuple
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        skip_logits = bool(kwargs.pop("skip_logits", False))
        return_token_accuracy = kwargs.pop("return_token_accuracy", None)
        use_token_scaling = bool(kwargs.pop("use_token_scaling", False))
        active_shift_meta = kwargs.pop("_halo_active_shift", None)
        bound = sig.bind_partial(self, *args, **kwargs)
        bound.apply_defaults()
        labels = bound.arguments.get("labels")
        logits_to_keep = bound.arguments.get("logits_to_keep", 0)
        extra_kwargs = dict(bound.arguments.get("kwargs", {}))
        use_fused = (
            skip_logits
            and labels is not None
            and not use_token_scaling
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and "shift_labels" not in extra_kwargs
            and isinstance(self.lm_head, nn.Linear)
            and type(self.lm_head).forward is nn.Linear.forward
            and not hasattr(self.lm_head, "base_layer")
        )
        if not use_fused:
            return upstream(self, *args, **kwargs)

        num_items_in_batch = extra_kwargs.pop("num_items_in_batch", None)
        model_kwargs = {
            name: value
            for name, value in bound.arguments.items()
            if name not in ("self", "labels", "logits_to_keep", "kwargs")
        }
        outputs = self.model(**model_kwargs, **extra_kwargs)
        hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state

        shift_hidden, active_hidden, active_targets = _select_active_shift(
            hidden_states, labels, active_shift_meta
        )

        if active_targets.numel() == 0:
            loss = (shift_hidden.sum() * 0.0).float()
            if self.lm_head.weight.requires_grad:
                loss = loss + (self.lm_head.weight.sum() * 0.0).float()
            if getattr(self.lm_head, "bias", None) is not None and self.lm_head.bias.requires_grad:
                loss = loss + (self.lm_head.bias.sum() * 0.0).float()
            token_accuracy = shift_hidden.new_zeros((), dtype=torch.float32)
        else:
            transform = _cached_head_transform(self)
            frozen_head = not self.lm_head.weight.requires_grad
            if active_hidden.is_cuda:
                if (
                    frozen_head
                    and fused_head_ce_sum is _ORIG_FUSED_HEAD_CE_SUM
                    and fused_inkling2_head_ce_enabled()
                    and transform.softcap is not None
                    and float(transform.softcap) > 0.0
                ):
                    ce_sum, predicted_tokens = inkling2_frozen_head_ce_sum(
                        self.lm_head,
                        transform,
                        active_hidden,
                        active_targets,
                        return_preds=(return_token_accuracy is not False),
                    )
                    if return_token_accuracy is not False and predicted_tokens is not None:
                        token_accuracy = (
                            (predicted_tokens == active_targets).sum().to(torch.float32) / active_targets.numel()
                        )
                    else:
                        token_accuracy = shift_hidden.new_zeros((), dtype=torch.float32)
                else:
                    ce_sum, predicted_tokens = fused_head_ce_sum(
                        self.lm_head, transform, active_hidden, active_targets, frozen_head=frozen_head
                    )
                    token_accuracy = (predicted_tokens == active_targets).sum().to(torch.float32) / active_targets.numel()
            else:
                ce_sum, correct = _cpu_chunked_ce_and_correct(
                    self.lm_head, transform, active_hidden, active_targets, frozen_head=frozen_head
                )
                token_accuracy = correct / active_targets.numel()
            if num_items_in_batch is not None:
                divisor = num_items_in_batch.to(ce_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
                loss = ce_sum / divisor
            else:
                loss = ce_sum / active_targets.numel()

        out = output_cls(
            loss=loss,
            logits=None,
            cache=getattr(outputs, "cache", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            image_outputs=getattr(outputs, "image_outputs", None) if is_conditional else None,
            video_outputs=getattr(outputs, "video_outputs", None) if is_conditional else None,
            router_logits=getattr(outputs, "router_logits", None),
        )
        if return_token_accuracy is not False:
            out["token_accuracy"] = token_accuracy
        return out

    return forward


def warm_inkling2_softcapped_swiglu(model: nn.Module) -> None:
    """Compile softcapped SwiGLU Triton kernels for Inkling 2 models on CUDA."""
    if not fused_glu_enabled() or not torch.cuda.is_available():
        return
    swiglu_types = (
        inkling2_modeling.Inkling2SoftcappedSwiGLU,
        inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
    )
    caps = {
        (float(module.gate_softcap.softcap), float(module.up_softcap.softcap))
        for module in model.modules()
        if isinstance(module, swiglu_types)
    }
    if not caps:
        return
    device_dtypes = {
        (param.device, param.dtype)
        for param in model.parameters()
        if param.is_cuda and param.dtype in _SUPPORTED_WARMUP_DTYPES
    }
    if not device_dtypes:
        device_dtypes = {
            (buf.device, buf.dtype)
            for buf in model.buffers()
            if buf.is_cuda and buf.dtype in _SUPPORTED_WARMUP_DTYPES
        }
    for device, dtype in sorted(device_dtypes, key=str):
        for gate_softcap, up_softcap in sorted(caps):
            warm_softcapped_swiglu_kernels(device, dtype, gate_softcap, up_softcap)


def warm_inkling2_fused_kernels(model: nn.Module) -> None:
    """Precompile fused residual, message-gate, short-conv, and dynamic-width SwiGLU Triton binaries on CUDA."""
    if not torch.cuda.is_available():
        return
    res_types = (
        inkling2_modeling.Inkling2BlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
    )
    gate_types = (inkling2_loop_modeling.Inkling2LoopMessageGate,)
    static_conv_types = (
        inkling2_modeling.Inkling2ShortConvolution,
        inkling2_loop_modeling.Inkling2LoopShortConvolution,
    )
    dyn_conv_types = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    swiglu_types = (
        inkling2_modeling.Inkling2SoftcappedSwiGLU,
        inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
    )
    has_res = {
        (
            bool(m.query.requires_grad),
            1
            if m.query.ndim == 1
            else (
                m.query.shape[1]
                if isinstance(m, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual)
                else m.query.shape[0]
            ),
        )
        for m in model.modules()
        if isinstance(m, res_types)
    }
    has_gate = any(isinstance(m, gate_types) for m in model.modules())
    swiglu_caps = {
        (float(m.gate_softcap.softcap), float(m.up_softcap.softcap))
        for m in model.modules()
        if isinstance(m, swiglu_types)
    }
    text = text_config(getattr(model, "config", None)) if hasattr(model, "config") else None
    widths = tuple(
        sorted(
            {
                int(w)
                for w in (
                    getattr(text, "moe_intermediate_size", None),
                    getattr(text, "intermediate_size", None),
                )
                if isinstance(w, int) and w > 0
            }
        )
    )
    static_specs = {
        (
            m.conv1d.weight.shape[0],
            m.conv_kernel_size,
            m.conv1d.bias is not None,
            bool(m.conv1d.weight.requires_grad),
            bool(m.conv1d.bias is not None and m.conv1d.bias.requires_grad),
        )
        for m in model.modules()
        if isinstance(m, static_conv_types)
    }
    dyn_specs = {
        (
            m.static_weight.shape[1],
            m.num_heads,
            m.conv_kernel_size,
            bool(m.static_weight.requires_grad),
            bool(any(p.requires_grad for p in m.weight_proj.parameters())),
        )
        for m in model.modules()
        if isinstance(m, dyn_conv_types)
    }
    if not (has_res or has_gate or static_specs or dyn_specs or (fused_glu_enabled() and swiglu_caps and widths)):
        return
    device_dtypes = {
        (p.device, p.dtype)
        for p in model.parameters()
        if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)
    }
    if not device_dtypes:
        device_dtypes = {
            (p.device, p.dtype)
            for p in model.parameters()
            if p.is_cuda and p.dtype in _SUPPORTED_WARMUP_DTYPES
        }
    hidden_size = int(getattr(text, "hidden_size", 0) or 0)
    unpadded_vocab = int(getattr(text, "unpadded_vocab_size", 0) or getattr(text, "vocab_size", 0) or 0)
    head_softcap = getattr(text, "final_logit_softcapping", None)
    for device, dtype in sorted(device_dtypes, key=str):
        warm_inkling2_attention_ops(device, dtype)
        # The loader fences attention warm-up only when a process group spans multiple ranks.
        if not is_multi_rank_run():
            warm_inkling2_relative_flex_kernels(model, dtype=dtype, device=device, triton_only=True)
        if fused_inkling2_head_ce_enabled() and hidden_size > 0 and unpadded_vocab > 0 and head_softcap:
            warm_inkling2_frozen_head_ce_kernels(
                device, dtype, hidden_size, unpadded_vocab, softcap=float(head_softcap)
            )
        if fused_glu_enabled() and swiglu_caps and widths:
            for g_cap, u_cap in sorted(swiglu_caps):
                warm_softcapped_swiglu_kernels(device, dtype, g_cap, u_cap, packed_half_widths=widths)
        if has_res and fused_residuals_enabled() and hidden_size > 0:
            for q_req_grad, q_cnt in sorted(has_res):
                for m_prev in (0, 1):
                    bs = torch.zeros((1, 4, m_prev, hidden_size), device=device, dtype=dtype, requires_grad=True)
                    ps = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
                    q = torch.zeros((q_cnt, hidden_size), device=device, dtype=torch.float32, requires_grad=q_req_grad)
                    out = block_attention_residual(bs, ps, q)
                    out.sum().backward()
        if has_gate and fused_residuals_enabled() and hidden_size > 0:
            h = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
            msg = torch.zeros((1, 4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            pre = message_gate_pre_norm(h, msg, 1e-6, dtype)
            pre.sum().backward()
            fg = torch.zeros((1, 4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            mg = torch.zeros((1, 4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            mix = message_gate_mix(h, msg, fg, mg)
            mix.sum().backward()
        if fused_short_conv_enabled():
            pos = torch.arange(8, device=device).unsqueeze(0)
            for h_dim, k_size, has_b, w_rg, b_rg in sorted(static_specs):
                for apply_rst in (False, True):
                    x = torch.zeros((1, 8, h_dim), device=device, dtype=dtype, requires_grad=True)
                    w = torch.zeros((h_dim, k_size), device=device, dtype=dtype, requires_grad=w_rg)
                    b = torch.zeros((h_dim,), device=device, dtype=dtype, requires_grad=b_rg) if has_b else None
                    out = static_short_conv(x, w, b, pos, None, apply_restart_mask=apply_rst)
                    out.sum().backward()
            for h_dim, n_heads, k_size, sw_rg, dw_rg in sorted(dyn_specs):
                for apply_rst in (False, True):
                    x = torch.zeros((1, 8, h_dim), device=device, dtype=dtype, requires_grad=True)
                    dw = torch.zeros((1, 8, n_heads, k_size), device=device, dtype=dtype, requires_grad=dw_rg)
                    sw = torch.zeros((k_size, h_dim), device=device, dtype=dtype, requires_grad=sw_rg)
                    out = dynamic_short_conv(x, dw, sw, num_heads=n_heads, position_ids=pos, conv_mask=None, apply_restart_mask=apply_rst)
                    out.sum().backward()


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "rms_norm": cls("RMSNorm").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
        "causal_lm": cls("ForCausalLM").forward,
        "conditional_generation": cls("ForConditionalGeneration").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["rms_norm"], ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(upstream["causal_lm"], _CAUSAL_LM_PARAMETERS, "_head_forward")
    verify_upstream_parameters(upstream["conditional_generation"], _CONDITIONAL_GEN_PARAMETERS, "_head_forward")

    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward(upstream["rms_norm"]))
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward)
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward)
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)

    output_cls = cls("CausalLMOutputWithPast")
    causal_lm = cls("ForCausalLM")
    conditional_gen = cls("ForConditionalGeneration")
    patch_layer_forward(causal_lm, _head_forward(upstream["causal_lm"], output_cls, is_conditional=False))
    patch_layer_forward(
        conditional_gen, _head_forward(upstream["conditional_generation"], output_cls, is_conditional=True)
    )
    causal_lm._supports_skip_logits = True
    conditional_gen._supports_skip_logits = True
    causal_lm._supports_active_shift = True
    conditional_gen._supports_active_shift = True

    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    text_model = inkling2_modeling.Inkling2TextModel
    if not getattr(text_model.forward, "_halo_monotone_positions", False):
        verify_upstream_parameters(text_model.forward, _TEXT_MODEL_PARAMETERS, "_text_model_forward")
        wrapped_text_forward = _text_model_forward(text_model.forward)
        wrapped_text_forward._halo_monotone_positions = True
        patch_layer_forward(text_model, wrapped_text_forward)
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        for attention in _LOOP_ATTENTION_TYPES:
            patch_layer_forward(attention, packed_attention_forward(attention.forward))
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if not getattr(loop_text_model.forward, "_halo_loop_message_inside_checkpoint", False):
        verify_upstream_parameters(
            loop_text_model.forward, _TEXT_MODEL_PARAMETERS, "_loop_text_model_forward"
        )
        patch_layer_forward(loop_text_model, _loop_text_model_forward)
    register_kernel_warmup(warm_inkling2_softcapped_swiglu)
    register_kernel_warmup(warm_inkling2_fused_kernels)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
