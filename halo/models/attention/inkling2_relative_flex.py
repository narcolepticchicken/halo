"""Inkling 2 attention with compact relative logits, packed documents and query-dependent sinks.
CUDA uses Triton or compiled FlexAttention. KV-cache decode steps use eager attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.inkling2_attention_ops import (
    fused_gate_proj_enabled,
    fused_sink_scale_and_transpose,
    fused_sink_scale_enabled,
    fused_sink_scale_transpose_and_gate_mul,
)
from halo.kernels.relative_logit_attention import (
    can_tile_relative_projection,
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention,
    relative_logit_attention_factorized,
    triton_relative_attention_enabled,
)
from halo.models.attention.inkling2_projections import get_precomputed_gate_logits

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_FIRST_KEYS_ATTR = "_inkling2_relative_flex_first_keys"
_LAST_QUERIES_ATTR = "_inkling2_relative_flex_last_queries"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float
    relative_width: int


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _batched_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """One batched mask of ``B=batch, H=None`` over ``max(length, _MIN_ROW_LENGTH)`` tokens, indexing per-row
    ``first[b, q_idx]`` and ``valid[b, kv_idx] > 0``."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = ("batched", window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    first = first.contiguous()
    valid = valid.contiguous()
    padded_len = first.shape[1]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        block_mask = _compiled_block_mask(
            mask_mod, B=batch, H=None, Q_LEN=padded_len, KV_LEN=padded_len, device=first.device
        )
    cache[key] = (padding_mask, block_mask)
    return block_mask


class _CompactBiasAlias(torch.autograd.Function):
    """Expose compact logits as a non-view input to the compiled score modifier.

    AOTAutograd can omit the captured buffer's gradient for a transposed view.
    Keep its storage, strides and version counter. The identity VJP reconnects
    the exact cotangent to the original transpose and projection.
    """

    @staticmethod
    def forward(ctx, bias):
        return bias.detach()

    @staticmethod
    def backward(ctx, grad):
        return grad


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _cached_first_keys(
    position_ids: torch.Tensor, window: int | None, batch: int, length: int
) -> torch.Tensor:
    cache = getattr(position_ids, _FIRST_KEYS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _FIRST_KEYS_ATTR, cache)
    key = (window, batch, length)
    first = cache.get(key)
    if first is None:
        first = compute_first_keys(position_ids, window, batch, length)
        cache[key] = first
    return first


def _cached_last_queries(position_ids: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    cache = getattr(position_ids, _LAST_QUERIES_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _LAST_QUERIES_ATTR, cache)
    key = (batch, length)
    last = cache.get(key)
    if last is None:
        last = compute_last_queries(position_ids, batch, length)
        cache[key] = last
    return last


def _use_triton(device: torch.device, heads: int, kv_heads: int, head_dim: int) -> bool:
    if heads <= 0 or kv_heads <= 0:
        raise ValueError("Relative attention needs positive query and key/value head counts")
    return device.type == "cuda" and triton_relative_attention_enabled() and heads % kv_heads == 0 and head_dim <= 128


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, n_heads, length, head_dim = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    rel_pair = getattr(module, "_compact_rel_pair", None) if module is not None else None
    if rel_pair is not None:
        module._compact_rel_pair = None
        rel_states, rel_proj = rel_pair
        if rel_states.shape[:3] != (batch, length, n_heads):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} factorized relative states must have shape {(batch, length, n_heads, 'd_rel')}, "
                f"got {tuple(rel_states.shape)}."
            )
    else:
        extent = position_bias.shape[-1]
        if position_bias.shape != (batch, n_heads, length, extent):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
                f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
            )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")

    if _use_triton(query.device, n_heads, key.shape[1], head_dim):
        first_keys = _cached_first_keys(position_ids, sliding_window, batch, length)
        last_queries = _cached_last_queries(position_ids, batch, length)
        if rel_pair is not None:
            out, lse = relative_logit_attention_factorized(
                query,
                key,
                value,
                rel_pair[0],
                rel_pair[1],
                position_ids,
                attention_mask,
                scaling,
                sliding_window=sliding_window,
                first_keys=first_keys,
                last_queries=last_queries,
            )
        else:
            out, lse = relative_logit_attention(
                query,
                key,
                value,
                position_bias,
                position_ids,
                attention_mask,
                scaling,
                sliding_window=sliding_window,
                first_keys=first_keys,
                last_queries=last_queries,
            )
    else:
        if rel_pair is not None:
            rel_states, rel_proj = rel_pair
            proj = rel_proj if rel_proj.dtype == rel_states.dtype else rel_proj.to(rel_states.dtype)
            position_bias = (rel_states @ proj).transpose(1, 2)
        if query.is_cuda:
            if batch == 1:
                (block_mask,) = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
            else:
                block_mask = _batched_block_mask(position_ids, attention_mask, sliding_window, batch, length)
            padding = max(_MIN_ROW_LENGTH - length, 0)
            if padding:
                query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
                position_bias = torch.nn.functional.pad(
                    position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)
                ).transpose(1, 2)
            else:
                query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
            records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
            if records_grad:
                query, key, value, position_bias = (
                    t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
                )
                position_bias = _CompactBiasAlias.apply(position_bias)
            enable_gqa = key.shape[1] != query.shape[1]
            kernel_options = None if query.dtype == torch.float32 else _KERNEL_OPTIONS
            with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
                out, aux = _compiled_flex(
                    query,
                    key,
                    value,
                    score_mod=_relative_score_mod(position_bias),
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=enable_gqa,
                    return_aux=AuxRequest(lse=True),
                    kernel_options=kernel_options,
                )
                out = out[:, :, :length]
                lse = aux.lse[:, :, :length]
        else:
            # CPU reference / mock-verified path preserves row-by-row Flex calls and compiles cleanly.
            block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
            padding = max(_MIN_ROW_LENGTH - length, 0)
            if padding:
                query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
                position_bias = torch.nn.functional.pad(
                    position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)
                ).transpose(1, 2)
            else:
                query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
            records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
            if records_grad:
                query, key, value, position_bias = (
                    t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
                )
            enable_gqa = key.shape[1] != query.shape[1]
            kernel_options = None if query.dtype == torch.float32 else _KERNEL_OPTIONS
            outputs, normalizers = [], []
            with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
                for row, block_mask in enumerate(block_masks):
                    row_bias = position_bias[row : row + 1]
                    if records_grad:
                        row_bias = _CompactBiasAlias.apply(row_bias)
                    out_row, aux_row = _compiled_flex(
                        query[row : row + 1],
                        key[row : row + 1],
                        value[row : row + 1],
                        score_mod=_relative_score_mod(row_bias),
                        block_mask=block_mask,
                        scale=scaling,
                        enable_gqa=enable_gqa,
                        return_aux=AuxRequest(lse=True),
                        kernel_options=kernel_options,
                    )
                    outputs.append(out_row)
                    normalizers.append(aux_row.lse)
            if len(outputs) == 1:
                out = outputs[0][:, :, :length]
                lse = normalizers[0][:, :, :length]
            else:
                out = torch.cat(outputs)[:, :, :length]
                lse = torch.cat(normalizers)[:, :, :length]

    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    gate_logits = get_precomputed_gate_logits(module)
    if (
        gate_logits is not None
        and out.is_cuda
        and fused_sink_scale_enabled()
        and fused_gate_proj_enabled()
    ):
        gated = fused_sink_scale_transpose_and_gate_mul(out, lse, sinks, gate_logits)
        module.o_proj._pre_gated_storage = gated.untyped_storage().data_ptr()
        return gated, None
    return fused_sink_scale_and_transpose(out, lse, sinks), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info("Registered %s with compact relative logits and sinks", INKLING2_RELATIVE_FLEX)
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
            module.relative_position_bias.proj.shape[0],
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


@torch.inference_mode(False)
@torch.enable_grad()
def _warm_triton_attention(call: _WarmupCall, device: torch.device, dtype: torch.dtype, length: int) -> None:
    """Warm both projection layouts since adapters can freeze the basis after model load."""

    def heads(count: int, width: int) -> torch.Tensor:
        return torch.zeros(1, length, count, width, device=device, dtype=dtype, requires_grad=True).transpose(1, 2)

    positions = torch.arange(length, device=device).unsqueeze(0)
    valid = torch.ones_like(positions, dtype=torch.bool)
    for trainable in (False, True) if can_tile_relative_projection(call.relative_width) else (True,):
        proj = torch.zeros(call.relative_width, call.extent, device=device, dtype=dtype, requires_grad=trainable)
        for window in (None, call.extent):
            for mask in (None, valid):
                out, lse = relative_logit_attention_factorized(
                    heads(call.heads, call.head_dim),
                    heads(call.kv_heads, call.head_dim),
                    heads(call.kv_heads, call.head_dim),
                    heads(call.heads, call.relative_width).transpose(1, 2),
                    proj,
                    positions,
                    mask,
                    call.scaling,
                    sliding_window=window,
                )
                fused_sink_scale_and_transpose(out, lse, heads(call.heads, 1)).sum().backward()


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None, triton_only: bool = False
) -> None:
    """Compile relative attention at load. The rank-local family hook only warms Triton."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        short_seq = _TILE // 2
        if _use_triton(device, call.heads, call.kv_heads, call.head_dim):
            _warm_triton_attention(call, device, dtype, short_seq)
            continue
        if triton_only:
            continue
        span = max(call.extent, _TILE)
        long_seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        if device.type != "cuda":
            position_ids = torch.cat([torch.arange(span), torch.arange(long_seq - span)]).to(device).unsqueeze(0)
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(1, call.heads, long_seq, call.head_dim),
                    zeros(1, call.kv_heads, long_seq, call.head_dim),
                    zeros(1, call.kv_heads, long_seq, call.head_dim),
                    None,
                    call.scaling,
                    position_bias=zeros(1, long_seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(1, call.heads, long_seq, 1),
                    position_ids=position_ids,
                )
                if records_grad:
                    out.sum().backward()
            continue

        for batch_size in (1, 2):
            for seq in (long_seq, short_seq):
                if batch_size == 1 and seq > span:
                    position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
                else:
                    position_ids = torch.arange(seq, device=device).unsqueeze(0).expand(batch_size, -1).contiguous()
                for records_grad in (True, False):

                    def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                        return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                    out, _ = inkling2_relative_flex_attention(
                        None,
                        zeros(batch_size, call.heads, seq, call.head_dim),
                        zeros(batch_size, call.kv_heads, seq, call.head_dim),
                        zeros(batch_size, call.kv_heads, seq, call.head_dim),
                        None,
                        call.scaling,
                        # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                        position_bias=zeros(batch_size, seq, call.heads, call.extent).transpose(1, 2),
                        sinks=zeros(batch_size, call.heads, seq, 1),
                        position_ids=position_ids,
                    )
                    if records_grad:
                        out.sum().backward()
    logger.info("Finished %s attention warm-up for %d geometries", INKLING2_RELATIVE_FLEX, len(calls))
