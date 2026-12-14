#!/usr/bin/env python
"""CPU acceptance tests for Inkling 2 Round 2 batched FlexAttention, Looped SAC preflight/controller fixes,
zero-``nonzero`` crossing taps, host-derived ``_halo_active_shift``, and packed SwiGLU views."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_mask, flex_attention
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

import halo.models.families.inkling2 as inkling2_patches
from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.kernels.softcapped_swiglu import SoftcappedSwiGLUFunction, packed_softcapped_swiglu, softcapped_swiglu
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches, crossing_taps
from halo.models.gradient_checkpointing_plan import (
    LOOPED_SAC_FULL_CHECKPOINT_TOKENS,
    LoopedSacPlan,
    looped_visit_schedule,
    preflight_looped_sac,
)
from halo.trainers.sft import DistributedSFTTrainer, LoopedSacController
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LORA_TARGET_PATTERN = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@pytest.fixture(autouse=True)
def _patched_inkling2():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@contextlib.contextmanager
def _cpu_flex(calls: list[tuple[int, int, int]] | None = None):
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[0], query.shape[2], key.shape[2]))
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _dense_sink_reference_fp64(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 reference with document resets, window, padding, distance-bounded bias, and explicit sink column."""
    q64 = query.to(torch.float64)
    k64 = key.to(torch.float64)
    v64 = value.to(torch.float64)
    rel64 = position_bias.to(torch.float64)
    sinks64 = sinks.to(torch.float64).squeeze(-1)  # [B, H, Q]

    batch, heads, q_len, _ = q64.shape
    kv_heads = k64.shape[1]
    assert heads % kv_heads == 0
    gqa = heads // kv_heads
    if gqa > 1:
        k64 = k64.repeat_interleave(gqa, dim=1)
        v64 = v64.repeat_interleave(gqa, dim=1)

    extent = rel64.shape[-1]
    idx = torch.arange(q_len, device=q64.device)
    docs = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    valid_kv = torch.ones((batch, q_len), dtype=torch.bool, device=q64.device) if padding_mask is None else padding_mask.bool()
    allow = (idx[None, :, None] >= idx[None, None, :]) & (docs[:, :, None] == docs[:, None, :]) & valid_kv[:, None, :]
    if sliding_window is not None:
        allow = allow & ((idx[None, :, None] - idx[None, None, :]) < sliding_window)

    scores = torch.matmul(q64, k64.transpose(-2, -1)) * float(scaling)
    dist = idx[:, None] - idx[None, :]
    clamped = dist.clamp(0, extent - 1)
    gathered_rel = rel64[:, :, idx[:, None], clamped]
    in_extent = (dist >= 0) & (dist < extent)
    scores = scores + torch.where(in_extent[None, None, :, :], gathered_rel, torch.zeros_like(gathered_rel))
    scores = scores.masked_fill(~allow[:, None, :, :], float("-inf"))

    # Append sink column: logit = sinks64[..., None], value = 0
    scores_with_sink = torch.cat([scores, sinks64.unsqueeze(-1)], dim=-1)
    lse_keys = torch.logsumexp(scores, dim=-1)
    probs_with_sink = torch.softmax(scores_with_sink, dim=-1)
    probs_keys = probs_with_sink[..., :-1]
    out = torch.matmul(probs_keys, v64)
    return out.transpose(1, 2).contiguous(), lse_keys


def test_batched_flex_b1_preserves_single_row_route():
    torch.manual_seed(1)
    q = torch.randn(1, 4, 48, 32, requires_grad=True)
    k = torch.randn(1, 2, 48, 32, requires_grad=True)
    v = torch.randn(1, 2, 48, 32, requires_grad=True)
    rel = torch.randn(1, 48, 4, 16, requires_grad=True).transpose(1, 2)
    sinks = torch.randn(1, 4, 48, 1, requires_grad=True)
    pos = torch.arange(48).unsqueeze(0)

    calls: list[tuple[int, int, int]] = []
    with (
        _cpu_flex(calls),
        mock.patch.object(kernel, "_row_block_masks", wraps=kernel._row_block_masks) as row_spy,
        mock.patch.object(kernel, "_batched_block_mask", wraps=kernel._batched_block_mask) as batch_spy,
    ):
        out, _ = inkling2_relative_flex_attention(
            None, q, k, v, None, 32**-0.5, sliding_window=16, position_bias=rel, sinks=sinks, position_ids=pos
        )
        out.square().sum().backward()

    assert row_spy.call_count == 1
    assert batch_spy.call_count == 0
    assert calls == [(1, kernel._MIN_ROW_LENGTH, kernel._MIN_ROW_LENGTH)]


@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("seq_len", [1, 128, 129])
@pytest.mark.parametrize("sliding_window", [None, 16])
def test_batched_flex_single_call_and_fp64_sink_parity(batch_size: int, seq_len: int, sliding_window: int | None):
    torch.manual_seed(10 + batch_size * 100 + seq_len)
    heads, kv_heads, dim, extent = 6, 2, 16, 16
    scaling = dim**-0.5

    q = torch.randn(batch_size, heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    k = torch.randn(batch_size, kv_heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(batch_size, kv_heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    rel_base = torch.randn(batch_size, seq_len, heads, extent, dtype=torch.float64, requires_grad=True)
    rel = rel_base.transpose(1, 2)
    sinks = torch.randn(batch_size, heads, seq_len, 1, dtype=torch.float64, requires_grad=True)

    # Construct position_ids with packed restarts and padding_mask with ragged rows + an all-masked row.
    pos_rows = []
    for b in range(batch_size):
        if seq_len == 1:
            pos_rows.append(torch.zeros(1, dtype=torch.long))
        else:
            split = max(1, seq_len // (b + 2))
            pos_rows.append(torch.cat([torch.arange(split), torch.arange(seq_len - split)]))
    position_ids = torch.stack(pos_rows, dim=0)
    padding_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    if seq_len >= 4:
        padding_mask[0, :2] = 0  # left-padded head tokens (no valid keys for first 2 queries)
    padding_mask[1, :] = 0  # row with zero valid keys
    if batch_size == 3 and seq_len >= 4:
        padding_mask[2, -2:] = 0  # right padding

    # Verify batched BlockMask matches row-wise dense masks bit-for-bit, including self-only tail when padded.
    batched_bm = kernel._batched_block_mask(position_ids, padding_mask, sliding_window, batch_size, seq_len)
    row_bms = kernel._row_block_masks(position_ids, padding_mask, sliding_window, batch_size, seq_len)
    padded_len = max(seq_len, kernel._MIN_ROW_LENGTH)
    batched_dense = create_mask(batched_bm.mask_mod, batch_size, 1, padded_len, padded_len, device="cpu")
    for b in range(batch_size):
        row_dense = create_mask(row_bms[b].mask_mod, 1, 1, padded_len, padded_len, device="cpu")[0, 0]
        assert torch.equal(batched_dense[b, 0], row_dense)
        if seq_len < kernel._MIN_ROW_LENGTH:
            assert not batched_dense[b, 0, :seq_len, seq_len:].any()
            assert not batched_dense[b, 0, seq_len:, :seq_len].any()
            assert torch.equal(
                batched_dense[b, 0, seq_len:, seq_len:], torch.eye(padded_len - seq_len, dtype=torch.bool)
            )

    calls: list[tuple[int, int, int]] = []
    captured_lse: list[torch.Tensor] = []
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def spy_flex(query, key, value, **kwargs):
        calls.append((query.shape[0], query.shape[2], key.shape[2]))
        res_out, res_aux = compiled(query, key, value, **kwargs)
        captured_lse.append(res_aux.lse.detach()[:, :, :seq_len])
        return res_out, res_aux

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", spy_flex),
    ):
        actual_out, _ = inkling2_relative_flex_attention(
            None,
            q,
            k,
            v,
            padding_mask,
            scaling,
            sliding_window=sliding_window,
            position_bias=rel,
            sinks=sinks,
            position_ids=position_ids,
        )
        cotangent = torch.randn_like(actual_out)
        actual_grads = torch.autograd.grad(actual_out, (q, k, v, rel_base, sinks), cotangent)

    assert len(calls) == batch_size
    assert all(c == (1, padded_len, padded_len) for c in calls)
    # No-valid-keys row (row 1) produces exact zero outputs and zero/finite grads.
    assert torch.equal(actual_out[1], torch.zeros_like(actual_out[1]))
    assert torch.isfinite(actual_out).all()

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    rel_ref_base = rel_base.detach().clone().requires_grad_(True)
    sinks_ref = sinks.detach().clone().requires_grad_(True)
    expected_out, expected_lse = _dense_sink_reference_fp64(
        q_ref,
        k_ref,
        v_ref,
        rel_ref_base.transpose(1, 2),
        sinks_ref,
        position_ids,
        padding_mask,
        scaling,
        sliding_window,
    )
    expected_grads = torch.autograd.grad(expected_out, (q_ref, k_ref, v_ref, rel_ref_base, sinks_ref), cotangent)

    torch.testing.assert_close(actual_out.detach(), expected_out.detach(), rtol=1e-10, atol=1e-10)
    # Compare finite LSE positions (all-masked rows hold -inf on both paths).
    cat_lse = torch.cat(captured_lse, dim=0)
    finite_lse = torch.isfinite(expected_lse)
    assert torch.equal(torch.isfinite(cat_lse), finite_lse)
    if finite_lse.any():
        torch.testing.assert_close(cat_lse[finite_lse], expected_lse[finite_lse], rtol=1e-10, atol=1e-10)
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
        assert torch.isfinite(actual_g).all()
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("sliding_window", [None, 1024])
def test_batched_flex_shared_positions_and_distance_1023_vs_1024(sliding_window: int | None):
    torch.manual_seed(77)
    batch_size, heads, kv_heads, seq_len, dim, extent = 2, 3, 1, 1026, 8, 1024
    scaling = dim**-0.5
    q = torch.randn(batch_size, heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    k = torch.randn(batch_size, kv_heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(batch_size, kv_heads, seq_len, dim, dtype=torch.float64, requires_grad=True)
    rel_base = torch.randn(batch_size, seq_len, heads, extent, dtype=torch.float64, requires_grad=True)
    sinks = torch.randn(batch_size, heads, seq_len, 1, dtype=torch.float64, requires_grad=True)
    shared_positions = torch.arange(seq_len).unsqueeze(0)

    calls: list[tuple[int, int, int]] = []
    with _cpu_flex(calls):
        actual_out, _ = inkling2_relative_flex_attention(
            None,
            q,
            k,
            v,
            None,
            scaling,
            sliding_window=sliding_window,
            position_bias=rel_base.transpose(1, 2),
            sinks=sinks,
            position_ids=shared_positions,
        )
        cotangent = torch.randn_like(actual_out)
        actual_grads = torch.autograd.grad(actual_out, (q, k, v, rel_base, sinks), cotangent)

    assert len(calls) == batch_size
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    rel_ref_base = rel_base.detach().clone().requires_grad_(True)
    sinks_ref = sinks.detach().clone().requires_grad_(True)
    expected_out, _ = _dense_sink_reference_fp64(
        q_ref, k_ref, v_ref, rel_ref_base.transpose(1, 2), sinks_ref, shared_positions, None, scaling, sliding_window
    )
    expected_grads = torch.autograd.grad(expected_out, (q_ref, k_ref, v_ref, rel_ref_base, sinks_ref), cotangent)
    torch.testing.assert_close(actual_out.detach(), expected_out.detach(), rtol=1e-10, atol=1e-10)
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-10, atol=1e-10)


@pytest.mark.usefixtures("_fresh_dynamo")
def test_batched_flex_warmup_b1_b2_and_zero_recompile_on_b3():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.bfloat16).train()
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    calls: list[tuple[int, int, int]] = []
    with _cpu_flex(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        assert {(b, q_len) for b, q_len, _ in calls} == {(1, 259)}
        assert len(calls) == 2

        padded_ids = torch.randint(3, model.config.vocab_size, (3, 200))
        mask = torch.ones_like(padded_ids)
        mask[1, :9] = 0
        short_b3 = torch.randint(3, model.config.vocab_size, (3, 77))
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for inputs in (
                {"input_ids": padded_ids, "attention_mask": mask},
                {"input_ids": short_b3},
            ):
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**inputs, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    assert len(calls) == 3 * 16


def _fake_48_visit_config():
    return Inkling2LoopTextConfig(
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=24,
        swa_num_key_value_heads=8,
        swa_head_dim=128,
        num_hidden_layers=24,
        n_layers_per_attn_res_block=4,
        loop_layer_index_start=8,
        loop_layer_index_end=20,
        loop_num_passes=3,
        n_routed_experts=32,
        num_experts_per_tok=8,
        moe_intermediate_size=1152,
        rel_extent=1024,
        sliding_window_size=1024,
        unpadded_vocab_size=200058,
        vocab_size=201024,
        layer_types=["hybrid_sliding" if i % 6 != 5 else "hybrid" for i in range(24)],
    )


def test_looped_sac_preflight_16383_16384_65536_and_independent_offload():
    cfg = _fake_48_visit_config()
    schedule = looped_visit_schedule(cfg)
    assert len(schedule) == 48
    assert sum(1 for v in schedule if v.pass_index == 0 and v.layer_index < 8) == 8
    assert sum(1 for v in schedule if 8 <= v.layer_index < 20) == 36
    assert sum(1 for v in schedule if v.layer_index >= 20) == 4
    assert sum(1 for v in schedule if v.is_sliding) == 40
    assert sum(1 for v in schedule if not v.is_sliding) == 8

    cap_141g = 141 * 1024**3
    weights = int(52.8 * 1024**3)
    opt = int(0.6 * 1024**3)

    p_16383 = preflight_looped_sac(
        cfg, batch_size=1, seq_len=16383, total_device_bytes=cap_141g, weights_bytes=weights, optimizer_bytes=opt
    )
    assert p_16383.tokens == LOOPED_SAC_FULL_CHECKPOINT_TOKENS - 1
    assert p_16383.force_full_checkpoint is False
    assert p_16383.offload_checkpoint_inputs is False

    p_16384 = preflight_looped_sac(
        cfg, batch_size=1, seq_len=16384, total_device_bytes=cap_141g, weights_bytes=weights, optimizer_bytes=opt
    )
    assert p_16384.tokens == LOOPED_SAC_FULL_CHECKPOINT_TOKENS
    assert p_16384.force_full_checkpoint is True
    assert p_16384.offload_checkpoint_inputs is False  # independent of force_full_checkpoint

    p_65536 = preflight_looped_sac(
        cfg, batch_size=1, seq_len=65536, total_device_bytes=cap_141g, weights_bytes=weights, optimizer_bytes=opt
    )
    assert p_65536.force_full_checkpoint is True
    assert p_65536.offload_checkpoint_inputs is False

    # Tighter 100 GiB capacity forces checkpoint-input offloading at 65,536 tokens while staying independent of 16k gate.
    p_tight_65536 = preflight_looped_sac(
        cfg, batch_size=1, seq_len=65536, total_device_bytes=100 * 1024**3, weights_bytes=weights, optimizer_bytes=opt
    )
    assert p_tight_65536.force_full_checkpoint is True
    assert p_tight_65536.offload_checkpoint_inputs is True

    with pytest.raises(ValueError, match="exceeds safe device capacity"):
        preflight_looped_sac(
            cfg,
            batch_size=1,
            seq_len=65536,
            total_device_bytes=40 * 1024**3,
            weights_bytes=weights,
            optimizer_bytes=opt,
        )


def test_looped_sac_controller_enforces_full_checkpoint_handles_stale_plans_and_shape_changes():
    torch.manual_seed(0)
    cfg = _fake_48_visit_config()

    class _DummyLayer(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *args, **kwargs: torch.utils.checkpoint.checkpoint(
                fn, *args, use_reentrant=True, **kwargs
            )
            self.w = nn.Parameter(torch.randn(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.w.sum() * 0.0

    # Mock a lightweight model wrapper carrying the 24-layer looped config.
    layers = nn.ModuleList([_DummyLayer(i) for i in range(24)])
    backbone = SimpleNamespace(layers=layers)
    model = nn.Module()
    model.config = cfg
    model.model = backbone
    model.layers = layers
    for i, layer in enumerate(layers):
        model.add_module(f"layer_{i}", layer)

    non_torch_bytes = 0
    allocated_bytes = 1024
    peak_bytes = 10 * 1024**3
    reserved_bytes = 10 * 1024**3
    reader = MemoryReader(
        allocated=lambda: allocated_bytes,
        peak=lambda: peak_bytes,
        reserved_peak=lambda: reserved_bytes,
        reset_peak=lambda: None,
        non_torch=lambda: non_torch_bytes,
    )

    cap = 141 * 1024**3
    with (
        mock.patch("halo.models.gradient_checkpointing_plan.plan_layers", return_value=list(layers)),
        mock.patch("halo.trainers.sft.plan_layers", return_value=list(layers)),
        mock.patch("halo.trainers.sft.base_transformers_model", return_value=SimpleNamespace(config=cfg)),
    ):
        controller = LoopedSacController(
            model, reader=reader, total_device_bytes=cap, memory_fraction=1.0, cuda_sync=False
        )

    assert len(controller.schedule) == 48

    def _run_step(seq_len: int):
        nonlocal allocated_bytes
        controller.before_forward({"input_ids": torch.zeros((1, seq_len), dtype=torch.long)})
        x = torch.randn(1, 4, requires_grad=True)
        for spec in controller.schedule:
            layer = layers[spec.layer_index]
            if controller._measuring:
                allocated_bytes += 1024 * 1024
            x = layer._gradient_checkpointing_func(layer.forward, x)
        x.sum().backward()
        controller.after_backward()

    # Dynamic SAC allows probing at 16384 when offload is not needed, retaining visits within the 85% budget.
    with mock.patch.object(controller, "_start_measurement", wraps=controller._start_measurement) as probe_spy:
        _run_step(16384)
        assert probe_spy.call_count == 0
        controller.before_forward({"input_ids": torch.zeros((1, 16384), dtype=torch.long)})
        assert probe_spy.call_count == 1
        assert controller._measuring is True
        for spec in controller.schedule:
            controller._recompute_bytes[spec.visit_index] = 1024 * 1024
            controller._forward_inputs[spec.visit_index] = 256 * 1024
            controller._replay_ns[spec.visit_index] = 50_000
        controller.after_backward()
    assert controller.preflight is not None and controller.preflight.offload_checkpoint_inputs is False
    assert controller.plan is not None and controller.plan.retained_count == 48

    # Shrink to 8192 tokens: invalidates plan, re-arms Step-2 measurement cleanly.
    with mock.patch.object(controller, "_start_measurement", wraps=controller._start_measurement) as probe_spy:
        _run_step(8192)
        assert controller._measuring is False
        assert probe_spy.call_count == 0
        # Populate _recompute_bytes on Step-2 forward/backward simulation.
        controller.before_forward({"input_ids": torch.zeros((1, 8192), dtype=torch.long)})
        assert probe_spy.call_count == 1
        assert controller._measuring is True
        for spec in controller.schedule:
            controller._recompute_bytes[spec.visit_index] = 1024 * 1024
            controller._forward_inputs[spec.visit_index] = 256 * 1024
            controller._replay_ns[spec.visit_index] = 50_000
        controller.after_backward()
    assert controller.plan is not None
    assert controller.plan.retained_count == 48

    # Stale all-retain plan + falling headroom: forces invalidation and re-arming.
    controller.plan = LoopedSacPlan(
        retain_visits=(True,) * 48,
        predicted_peak_bytes=int(130 * 1024**3),
        budget_bytes=int(110 * 1024**3),
        retained_count=48,
        offload_checkpoint_inputs=False,
    )
    non_torch_bytes = int(30 * 1024**3)
    controller.before_forward({"input_ids": torch.zeros((1, 8192), dtype=torch.long)})
    assert controller.plan is None

    # Tighten available device budget at 65536 tokens so offload is required: forces full checkpointing without probing.
    non_torch_bytes = int(85 * 1024**3)
    with mock.patch.object(controller, "_start_measurement", wraps=controller._start_measurement) as probe_spy:
        controller.before_forward({"input_ids": torch.zeros((1, 65536), dtype=torch.long)})
        controller.before_forward({"input_ids": torch.zeros((1, 65536), dtype=torch.long)})
    assert probe_spy.call_count == 0
    assert controller.preflight.offload_checkpoint_inputs is True
    assert controller.plan is not None and controller.plan.retained_count == 0


def test_loop_message_input_inside_checkpoint_and_mixed_retention_rng_parity():
    torch.manual_seed(42)
    cfg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "attention_dropout": 0.1})

    def _run_model(retain_mask: tuple[bool, ...] | None):
        torch.manual_seed(99)
        m = Inkling2LoopForCausalLM(cfg).train()
        excite_messages(m)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        if retain_mask is not None:
            cursor = 0
            for layer in m.model.layers:
                orig_fn = layer._gradient_checkpointing_func

                def make_fn(orig=orig_fn):
                    def wrapped(func, *args, **kwargs):
                        nonlocal cursor
                        idx = cursor
                        cursor += 1
                        if retain_mask[idx]:
                            return func(*args, **kwargs)
                        return orig(func, *args, **kwargs)

                    return wrapped

                layer._gradient_checkpointing_func = make_fn()

        ids = torch.randint(3, cfg.unpadded_vocab_size, (1, 16))
        msg_calls = 0
        orig_msg = m.model.message_input.forward

        def spy_msg(*args, **kwargs):
            nonlocal msg_calls
            msg_calls += 1
            return orig_msg(*args, **kwargs)

        with mock.patch.object(m.model.message_input, "forward", spy_msg):
            out = m(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
            out.loss.backward()
        grads = {name: p.grad.clone() for name, p in m.named_parameters() if p.grad is not None}
        return out.loss.detach(), grads, msg_calls

    schedule = looped_visit_schedule(cfg)
    mixed = tuple(i % 2 == 0 for i in range(len(schedule)))
    loss_full, grads_full, msg_calls_full = _run_model(None)
    loss_mixed, grads_mixed, msg_calls_mixed = _run_model(mixed)

    # Full checkpointing runs message_input in forward + reentrant backward recompute (more than 1 pass of loop layers).
    num_loop_layers = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    later_passes = cfg.loop_num_passes - 1
    assert msg_calls_full == 2 * num_loop_layers * later_passes
    assert msg_calls_mixed < msg_calls_full
    torch.testing.assert_close(loss_mixed, loss_full, rtol=1e-6, atol=1e-7)
    for name in grads_full:
        torch.testing.assert_close(grads_mixed[name], grads_full[name], rtol=1e-5, atol=1e-6)


def test_crossing_taps_exact_zero_nonzero_on_generated_and_b_gt_1_rejection():
    # Exact tap rule: position < lag <= index
    pos = torch.cat([torch.arange(6), torch.arange(5), torch.arange(3)]).unsqueeze(0)
    idx = torch.arange(pos.shape[1])
    taps_4 = dict(crossing_taps(pos, 4))
    assert set(taps_4.keys()) == {1, 2, 3}
    for lag in range(1, 4):
        expected = torch.nonzero((pos[0] < lag) & (idx >= lag)).squeeze(-1)
        assert torch.equal(taps_4[lag], expected)
    assert crossing_taps(pos, 1) == ()

    # Generated monotone rows call zero torch.nonzero inside crossing_taps / text models.
    for family in ("inkling2_text", "inkling2_loop_text"):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES[family]).eval()
        excite_messages(model)
        ids = torch.randint(3, model.config.vocab_size, (2, 24))
        orig_nonzero = torch.nonzero
        conv_nonzero_calls = 0

        def counting_nonzero(*args, **kwargs):
            nonlocal conv_nonzero_calls
            conv_nonzero_calls += 1
            return orig_nonzero(*args, **kwargs)

        with mock.patch("halo.models.families.inkling2.torch.nonzero", side_effect=counting_nonzero):
            _ = model(input_ids=ids, use_cache=False)
        assert conv_nonzero_calls == 0

    # Unsupported packed B > 1 convolution still raises ValueError.
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).eval()
    packed_b2 = pos.expand(2, -1).contiguous()
    with pytest.raises(ValueError, match="restart inside a row"):
        model(input_ids=torch.randint(3, model.config.vocab_size, packed_b2.shape), position_ids=packed_b2, use_cache=False)


@pytest.mark.parametrize("mode", ["partial", "all_active", "all_ignored"])
def test_sft_prepare_inputs_active_shift_and_lora_grad_parity(mode: str):
    torch.manual_seed(0)
    cfg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": 30.0})
    base = Inkling2LoopForCausalLM(cfg)
    excite_messages(base)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGET_PATTERN, bias="none")
    peft_model = get_peft_model(base, lora_cfg).train()

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = peft_model
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.args = SimpleNamespace(use_liger_kernel=False, prediction_loss_only=False, loss_type="nll")
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.aux_loss_enabled = False
    # Delegate super()._prepare_inputs identity without full Accelerate initialization.
    with mock.patch("halo.trainers.sft.SFTTrainer._prepare_inputs", side_effect=lambda x: dict(x)):
        batch_rows = 1 if mode == "partial" else 2
        input_ids = torch.randint(3, cfg.unpadded_vocab_size, (batch_rows, 12))
        labels = input_ids.clone()
        if mode == "partial":
            labels[0, :4] = -100
            labels[0, -2:] = -100
        elif mode == "all_ignored":
            labels.fill_(-100)
        pos = torch.cat([torch.arange(6), torch.arange(6)]).unsqueeze(0)
        inputs = {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": pos if mode == "partial" else torch.arange(12).unsqueeze(0),
        }
        prepared = trainer._prepare_inputs(inputs)

    assert "_halo_active_shift" in prepared
    assert prepared["_halo_active_shift"][2] is (mode == "all_active")
    assert prepared["position_ids"]._inkling2_restarts is (mode == "partial")

    trainer._add_trl_forward_inputs(prepared, prediction_loss_only=None)
    assert prepared["skip_logits"] is True

    # Baseline unfused CE loss & grads (for modes with >= 1 active target; upstream returns 0/0=NaN on all-ignored).
    ref_out = None
    ref_grads = None
    if mode != "all_ignored":
        peft_model.zero_grad(set_to_none=True)
        ref_out = peft_model(
            input_ids=input_ids,
            labels=labels,
            position_ids=inputs["position_ids"],
            use_cache=False,
            skip_logits=False,
        )
        ref_out.loss.backward()
        ref_grads = {n: p.grad.detach().clone() for n, p in peft_model.named_parameters() if p.grad is not None}

    # Fused active_shift path must never invoke torch.nonzero inside _head_forward.
    peft_model.zero_grad(set_to_none=True)
    orig_select = inkling2_patches._select_active_shift
    head_nonzero = 0

    def checked_select(hidden_states, lbls, meta):
        nonlocal head_nonzero
        orig_nz = torch.nonzero

        def count_nz(*a, **kw):
            nonlocal head_nonzero
            head_nonzero += 1
            return orig_nz(*a, **kw)

        with mock.patch.object(torch, "nonzero", side_effect=count_nz):
            return orig_select(hidden_states, lbls, meta)

    with mock.patch.object(inkling2_patches, "_select_active_shift", side_effect=checked_select):
        fused_out = peft_model(**dict(prepared), use_cache=False)
        fused_out.loss.backward()
    assert head_nonzero == 0
    fused_grads = {n: p.grad.detach().clone() for n, p in peft_model.named_parameters() if p.grad is not None}

    if mode == "all_ignored":
        assert fused_out.loss.item() == 0.0
        assert all(torch.count_nonzero(g) == 0 for g in fused_grads.values())
    else:
        torch.testing.assert_close(fused_out.loss.detach(), ref_out.loss.detach(), rtol=1e-5, atol=1e-6)
        assert fused_grads.keys() == ref_grads.keys()
        for name in fused_grads:
            torch.testing.assert_close(fused_grads[name], ref_grads[name], rtol=1e-4, atol=1e-5)


def test_softcapped_swiglu_packed_views_parity():
    torch.manual_seed(5)
    gate_up = torch.randn(7, 2 * 16, dtype=torch.float64, requires_grad=True)
    g_view, u_view = gate_up.chunk(2, dim=-1)
    assert g_view.stride() == u_view.stride() == (32, 1)

    out_view = softcapped_swiglu(g_view, u_view, 4.0, 25.0)
    cotangent = torch.randn_like(out_view)
    (grad_packed,) = torch.autograd.grad(out_view, (gate_up,), cotangent)

    g_c = g_view.detach().clone().contiguous().requires_grad_(True)
    u_c = u_view.detach().clone().contiguous().requires_grad_(True)
    out_contig = SoftcappedSwiGLUFunction.apply(g_c, u_c, 4.0, 25.0)
    dg_c, du_c = torch.autograd.grad(out_contig, (g_c, u_c), cotangent)

    torch.testing.assert_close(out_view.detach(), out_contig.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad_packed, torch.cat([dg_c, du_c], dim=-1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("rows", [0, 1, 7])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_packed_softcapped_gradient_is_the_split_gradient(rows, dtype):
    torch.manual_seed(42)
    x = torch.randn(rows, 2304, dtype=dtype, requires_grad=True)
    old = softcapped_swiglu(*x.chunk(2, dim=-1), 4.0, 25.0)
    new = packed_softcapped_swiglu(x, 4.0, 25.0)
    torch.testing.assert_close(new, old, rtol=0, atol=0)
    old_grad = torch.autograd.grad(old.sum(), x)
    new_grad = torch.autograd.grad(new.sum(), x)
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2])
def test_sink_share_promotes_without_saving_a_full_fp32_copy(batch):
    torch.manual_seed(12)
    raw = torch.randn(batch, 6, 129, 16, dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn(raw.shape[:-1], requires_grad=True)
    sink = torch.randn(*raw.shape[:-1], 1, dtype=torch.bfloat16, requires_grad=True)
    rel = torch.empty(*raw.shape[:-1], 8, dtype=raw.dtype)
    share = torch.sigmoid(lse - sink.squeeze(-1).float())
    old = (raw.float() * share.unsqueeze(-1)).bfloat16().transpose(1, 2).contiguous()
    saved = []

    def pack(tensor):
        saved.append((tensor.untyped_storage().data_ptr(), tensor.shape, tensor.dtype))
        return tensor.detach()

    with (
        torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x),
        mock.patch.object(kernel, "_compiled_flex", return_value=(raw, SimpleNamespace(lse=lse))),
        mock.patch.object(kernel, "_row_block_masks", return_value=[None]),
        mock.patch.object(kernel, "_batched_block_mask", return_value=None),
    ):
        new, _ = inkling2_relative_flex_attention(
            None, raw, raw, raw, None, 0.25, position_bias=rel, sinks=sink
        )
    assert (raw.untyped_storage().data_ptr(), raw.shape, raw.dtype) in saved
    assert all(shape != raw.shape or dtype != torch.float32 for _, shape, dtype in saved)
    grad = torch.randn_like(new)
    tensors = (raw, lse, sink)
    torch.testing.assert_close(new, old, rtol=0, atol=0)
    got = torch.autograd.grad(new, tensors, grad)
    expected = torch.autograd.grad(old, tensors, grad)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
