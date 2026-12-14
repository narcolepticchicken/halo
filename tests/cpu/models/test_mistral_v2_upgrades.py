#!/usr/bin/env python
"""CPU unit and autograd parity tests for Ministral 3 / Mistral 4 v2 upgrades:
dynamic VRAM-aware gradient checkpointing relaxation, SM90 multi-tensor AdamWBF16,
Hopper FlashAttention-3 varlen/dense dispatch & fallback, CPU-prebuilt offline row spans
with zero-sync packed row construction, and in-place ``addmm_`` LoRA projections.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import transformers.models.ministral3.modeling_ministral3 as m3
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import (
    Ministral3Config,
    Ministral3ForCausalLM,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    Mistral4Config,
    Mistral4ForCausalLM,
)

from halo.data.collators.offline_grpo import OFFLINE_ROW_SPANS_KEY, OfflineGRPODataCollatorWithPadding
from halo.env import env_pinned
from halo.kernels import varlen_flash_attention as vfa
from halo.kernels.fused_lora import extract_fused_lora_params, fused_lora_linear
from halo.models.families import mistral_attention as ma_mod
from halo.models.families.mistral_attention import (
    _plan_checkpoint_relax_indices,
    apply_ministral3_liger_fusions,
    apply_mistral_attention_patches,
    estimate_mistral_layer_activation_bytes,
    maybe_relax_mistral_checkpointing,
    single_document_sdpa_mask_skip,
    warm_mistral_kernels,
)
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.optimizers import adamw_bf16
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin, dense_row_spans
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows

_SEED = 42
_STEPPED_ROPE = {
    "rope_type": "yarn",
    "type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}
_GIB = 1024**3


def _tiny_ministral3_config(num_layers: int = 4) -> Ministral3Config:
    cfg = Ministral3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        rope_parameters=dict(_STEPPED_ROPE),
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _build_peft_ministral(composite: bool, num_layers: int = 4, lora_dropout: float = 0.0) -> nn.Module:
    torch.manual_seed(_SEED)
    text_cfg = _tiny_ministral3_config(num_layers=num_layers)
    if composite:
        cfg = Mistral3Config(text_config=text_cfg)
        cfg._attn_implementation = "sdpa"
        base = Mistral3ForConditionalGeneration(cfg)
        target = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    else:
        base = Ministral3ForCausalLM(text_cfg)
        target = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(
        base,
        LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=target),
    )
    # Non-zero lora_B so adapter deltas actively contribute to forward and gradients.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    return model.float().train()


class _ScorerHost(LogprobScoringMixin):
    temperature = 1.0


def _stub_offline_trainer(model: nn.Module) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.ref_model = None
    trainer._use_chunked_grpo_logprobs = True
    trainer._pp_runner = None
    trainer._precompute_reference = False
    trainer.temperature = 1.0
    trainer.beta = 0.0
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 64
    trainer.min_log_prob = None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="reinforce",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=1,
    )
    trainer._sign_metrics = {"train": SimpleNamespace(moments=lambda *a, **kw: None), "eval": SimpleNamespace(moments=lambda *a, **kw: None)}
    return trainer


# ---------------------------------------------------------------------------
# 1. Dynamic VRAM-aware gradient checkpointing relaxation
# ---------------------------------------------------------------------------


def test_checkpoint_relax_planner_h200_and_tight_vram():
    """Ministral-3-8B relaxes all 34/34 layers on H200 at b=1..16, partially on 80 GB, and 0 under tight VRAM."""
    cfg_8b = Ministral3Config(
        vocab_size=131072,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=34,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    )
    for n_tokens in (600, 5253, 9912):
        per_layer = estimate_mistral_layer_activation_bytes(cfg_8b, n_tokens, dtype_bytes=2)
        indices = _plan_checkpoint_relax_indices(115 * _GIB, per_layer, 34)
        assert indices == tuple(range(34)), f"expected full 34/34 relaxation on H200 at {n_tokens} tokens"

    # Tight 80 GB GPU (~55 GiB free) at 9,912 tokens: gracefully relaxes a safe subset rather than all 34.
    per_layer_b16 = estimate_mistral_layer_activation_bytes(cfg_8b, 9912, dtype_bytes=2)
    partial = _plan_checkpoint_relax_indices(55 * _GIB, per_layer_b16, 34)
    assert 0 < len(partial) < 34 and len(set(partial)) == len(partial) and list(partial) == sorted(partial)

    # Free memory at or below reserve: relaxes 0 layers.
    assert _plan_checkpoint_relax_indices(10 * _GIB, per_layer_b16, 34) == ()


@pytest.mark.parametrize("composite", [False, True], ids=["causal_lm", "composite_vlm"])
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("budget_mode", ["full", "partial", "tight"])
def test_gc_relax_exact_loss_and_grad_parity_peft_ministral3(composite: bool, use_reentrant: bool, budget_mode: str):
    """Relaxing GC (all, partial, or none) on PEFT Ministral-3 matches GC-on loss and every LoRA gradient."""
    model = _build_peft_ministral(composite=composite, num_layers=4)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = decoder_layers(backbone)
    assert layers is not None and len(layers) == 4 and all(layer.gradient_checkpointing for layer in layers)

    torch.manual_seed(_SEED + 1)
    ids = torch.randint(3, 120, (2, 24))
    mask = torch.ones_like(ids)
    mask[0, :4] = 0
    mask[1, -3:] = 0
    keep = 10

    scorer = _ScorerHost()
    model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MISTRAL_AUTO_CHECKPOINT_RELAX", "0"):
        ref_logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        (ref_logps * mask[:, -keep:]).sum().backward()
    ref_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    assert len(ref_grads) == 4 * 7 * 2, f"expected 56 LoRA grads, got {len(ref_grads)}"

    per_layer = estimate_mistral_layer_activation_bytes(model.config, ids.numel(), dtype_bytes=4)
    if budget_mode == "full":
        free_bytes = 20 * _GIB + 4 * per_layer
        expected_relaxed = 4
    elif budget_mode == "partial":
        # Exactly 2 layers fit above the 12 GiB reserve.
        free_bytes = 12 * _GIB + 2 * per_layer + (per_layer // 2)
        expected_relaxed = 2
    else:
        free_bytes = 4 * _GIB
        expected_relaxed = 0

    observed_gc_states: list[bool] = []
    handle = layers[0].register_forward_pre_hook(
        lambda *_a: observed_gc_states.extend([bool(layer.gradient_checkpointing) for layer in layers])
    )
    try:
        model.zero_grad(set_to_none=True)
        with maybe_relax_mistral_checkpointing(model, ids.numel(), mem_info_fn=lambda _dev: (free_bytes, 140 * _GIB)):
            assert sum(not layer.gradient_checkpointing for layer in layers) == expected_relaxed
            logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        # Flags must be restored immediately after forward, before backward runs.
        assert all(layer.gradient_checkpointing for layer in layers)
        (logps * mask[:, -keep:]).sum().backward()
    finally:
        handle.remove()

    assert observed_gc_states[:4].count(False) == expected_relaxed
    torch.testing.assert_close(logps, ref_logps, atol=1e-6, rtol=1e-5)
    got_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    assert got_grads.keys() == ref_grads.keys()
    for name in ref_grads:
        torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=name)


def test_gc_relax_restores_flags_on_exception_and_honors_guards():
    model = _build_peft_ministral(composite=False, num_layers=2)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = decoder_layers(backbone_with_layers(base_transformers_model(model)))

    def huge_vram(_dev):
        return (120 * _GIB, 140 * _GIB)

    # Restores flags on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with maybe_relax_mistral_checkpointing(model, 128, mem_info_fn=huge_vram):
            assert all(not layer.gradient_checkpointing for layer in layers)
            raise RuntimeError("boom")
    assert all(layer.gradient_checkpointing for layer in layers)

    # Env knob off keeps GC enabled.
    with env_pinned("HALO_MISTRAL_AUTO_CHECKPOINT_RELAX", "0"):
        with maybe_relax_mistral_checkpointing(model, 128, mem_info_fn=huge_vram):
            assert all(layer.gradient_checkpointing for layer in layers)

    # Eval and no_grad keep GC untouched.
    model.eval()
    with maybe_relax_mistral_checkpointing(model, 128, mem_info_fn=huge_vram):
        assert all(layer.gradient_checkpointing for layer in layers)
    model.train()
    with torch.no_grad():
        with maybe_relax_mistral_checkpointing(model, 128, mem_info_fn=huge_vram):
            assert all(layer.gradient_checkpointing for layer in layers)

    # Active dropout disables relaxation to preserve dropout RNG parity.
    dropout_model = _build_peft_ministral(composite=False, num_layers=2, lora_dropout=0.1)
    dropout_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    d_layers = decoder_layers(backbone_with_layers(base_transformers_model(dropout_model)))
    with maybe_relax_mistral_checkpointing(dropout_model, 128, mem_info_fn=huge_vram):
        assert all(layer.gradient_checkpointing for layer in d_layers)


# ---------------------------------------------------------------------------
# 2. SM90 multi-tensor AdamWBF16
# ---------------------------------------------------------------------------


def test_adamw_bf16_sm90_multi_tensor_launch(monkeypatch):
    assert (9, 0) in adamw_bf16._MULTI_TENSOR_LAUNCH_CAPABILITIES
    adamw_bf16._tensors_per_launch.cache_clear()
    try:
        for cap, expected in [
            ((9, 0), adamw_bf16._MAX_TENSORS_PER_LAUNCH),
            ((10, 0), adamw_bf16._MAX_TENSORS_PER_LAUNCH),
            ((10, 3), adamw_bf16._MAX_TENSORS_PER_LAUNCH),
            ((8, 0), 1),
            ((12, 0), 1),
        ]:
            adamw_bf16._tensors_per_launch.cache_clear()
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
            assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == expected, cap
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


# ---------------------------------------------------------------------------
# 3. Hopper SM90 FlashAttention-3 varlen & dense dispatch + fallback
# ---------------------------------------------------------------------------


def _fake_fa3_module(calls: list[dict], *, return_tuple: bool = False, include_deterministic: bool = True):
    mod = types.ModuleType("flash_attn_interface")

    if include_deterministic:
        def flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
        ):
            calls.append({
                "fn": "varlen",
                "q_shape": tuple(q.shape),
                "v_shape": tuple(v.shape),
                "cu_dtype": cu_seqlens_q.dtype,
                "max_q": max_seqlen_q,
                "max_k": max_seqlen_k,
                "scale": softmax_scale,
                "causal": causal,
                "window_size": window_size,
                "deterministic": deterministic,
            })
            out = q * 0.25
            return (out, torch.zeros(q.shape[0])) if return_tuple else out

        def flash_attn_func(
            q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
        ):
            calls.append({
                "fn": "dense",
                "q_shape": tuple(q.shape),
                "v_shape": tuple(v.shape),
                "scale": softmax_scale,
                "causal": causal,
                "window_size": window_size,
                "deterministic": deterministic,
            })
            out = q * 0.5
            return (out, torch.zeros(q.shape[0])) if return_tuple else out
    else:
        def flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale=None, causal=False, window_size=(-1, -1),
        ):
            calls.append({"fn": "varlen", "window_size": window_size})
            return q * 0.25

        def flash_attn_func(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1)):
            calls.append({"fn": "dense", "window_size": window_size})
            return q * 0.5

    mod.flash_attn_varlen_func = flash_attn_varlen_func
    mod.flash_attn_func = flash_attn_func
    return mod


@pytest.mark.parametrize("return_tuple", [False, True], ids=["tensor_out", "tuple_out"])
def test_fa3_varlen_and_dense_dispatch_on_sm90_with_mla_crop_and_window(monkeypatch, return_tuple: bool):
    calls: list[dict] = []
    fake_mod = _fake_fa3_module(calls, return_tuple=return_tuple)
    monkeypatch.setitem(sys.modules, "flash_attn_interface", fake_mod)
    monkeypatch.setattr(vfa, "_is_hopper_cuda_device", lambda _dev: True)
    vfa._resolve_fa3_kernel.cache_clear()
    try:
        assert vfa.supports_hopper_fa3_attention(torch.bfloat16, 128, varlen=True)
        assert vfa.supports_hopper_fa3_attention(torch.bfloat16, 128, varlen=False)
        assert not vfa.supports_hopper_fa3_attention(torch.float32, 128, varlen=True)
        assert not vfa.supports_hopper_fa3_attention(torch.bfloat16, 512, varlen=True)
        assert not vfa.supports_hopper_fa3_attention(torch.bfloat16, 130, varlen=True)

        # Varlen MLA crop (head_dim=128, v_head_dim=64) + active sliding_window (max_k=10 > window=6).
        q = torch.randn((16, 4, 128), dtype=torch.bfloat16)
        k = torch.randn((16, 2, 128), dtype=torch.bfloat16)
        v = torch.randn((16, 2, 64), dtype=torch.bfloat16)
        cu = torch.tensor([0, 6, 16], dtype=torch.int64)
        with env_pinned("FLASH_ATTENTION_DETERMINISTIC", "1"):
            out = vfa.aten_varlen_flash_attention(q, k, v, cu, cu, 10, 10, scale=0.125, is_causal=True, sliding_window=6)
        assert out.shape == (16, 4, 64)
        torch.testing.assert_close(out, q[..., :64] * 0.25)
        assert calls[-1]["fn"] == "varlen"
        assert calls[-1]["v_shape"] == (16, 2, 128)
        assert calls[-1]["cu_dtype"] == torch.int32
        assert calls[-1]["window_size"] == (5, 0)
        assert calls[-1]["deterministic"] is True

        # Varlen with sliding_window >= max_k omits window_size (uses default (-1, -1)).
        out2 = vfa.aten_varlen_flash_attention(q, k, v, cu, cu, 10, 10, scale=0.125, is_causal=True, sliding_window=16)
        assert out2.shape == (16, 4, 64)
        assert calls[-1]["window_size"] == (-1, -1)

        # Dense SM90 FA3 with MLA crop and window.
        qd = torch.randn((1, 12, 4, 128), dtype=torch.bfloat16)
        kd = torch.randn((1, 12, 2, 128), dtype=torch.bfloat16)
        vd = torch.randn((1, 12, 2, 64), dtype=torch.bfloat16)
        out_d = vfa.hopper_fa3_dense_attention(qd, kd, vd, scale=0.125, is_causal=True, sliding_window=8)
        assert out_d.shape == (1, 12, 4, 64)
        torch.testing.assert_close(out_d, qd[..., :64] * 0.5)
        assert calls[-1]["fn"] == "dense"
        assert calls[-1]["v_shape"] == (1, 12, 2, 128)
        assert calls[-1]["window_size"] == (7, 0)
    finally:
        vfa._resolve_fa3_kernel.cache_clear()


def test_fa3_fallback_when_disabled_non_sm90_or_absent(monkeypatch):
    fa3_calls: list[dict] = []
    aten_calls: list[int] = []
    fake_mod = _fake_fa3_module(fa3_calls)
    monkeypatch.setitem(sys.modules, "flash_attn_interface", fake_mod)
    monkeypatch.setattr(vfa._ATenVarlenFlashAttention, "apply", staticmethod(lambda q, *a: (aten_calls.append(1), q)[1]))

    q = torch.randn((8, 4, 64), dtype=torch.bfloat16)
    k = torch.randn((8, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((8, 2, 64), dtype=torch.bfloat16)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)

    # Non-SM90 falls back to ATen FA2.
    monkeypatch.setattr(vfa, "_is_hopper_cuda_device", lambda _dev: False)
    vfa._resolve_fa3_kernel.cache_clear()
    try:
        vfa.aten_varlen_flash_attention(q, k, v, cu, cu, 4, 4)
        assert len(fa3_calls) == 0 and len(aten_calls) == 1

        # SM90 with HALO_MISTRAL_FA3=0 falls back to ATen FA2.
        monkeypatch.setattr(vfa, "_is_hopper_cuda_device", lambda _dev: True)
        with env_pinned("HALO_MISTRAL_FA3", "0"):
            vfa.aten_varlen_flash_attention(q, k, v, cu, cu, 4, 4)
        assert len(fa3_calls) == 0 and len(aten_calls) == 2

        # Fallback to flash_attn_3 when flash_attn_interface is absent.
        monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
        monkeypatch.setitem(sys.modules, "flash_attn_3", fake_mod)
        vfa._resolve_fa3_kernel.cache_clear()
        vfa.aten_varlen_flash_attention(q, k, v, cu, cu, 4, 4)
        assert len(fa3_calls) == 1 and len(aten_calls) == 2
    finally:
        vfa._resolve_fa3_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 4. CPU-prebuilt OFFLINE_ROW_SPANS_KEY & zero-sync build_packed_rows
# ---------------------------------------------------------------------------


def test_collator_offline_row_spans_match_dense_row_spans_all_edge_cases():
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    cases = [
        # Ragged multi-row batch.
        [
            {"prompt_input_ids": [1, 2, 3, 4], "completion_input_ids": [5, 6], "group_id": 0, "group_size": 2, "advantage": 1.0},
            {"prompt_input_ids": [7], "completion_input_ids": [8, 9, 10, 11], "group_id": 0, "group_size": 2, "advantage": -1.0},
            {"prompt_input_ids": [12, 13], "completion_input_ids": [], "group_id": 1, "group_size": 1, "advantage": 0.0},
        ],
        # Single row with 1-token prompt and empty completion (lo == 0 widening right).
        [
            {"prompt_input_ids": [9], "completion_input_ids": [], "group_id": 0, "group_size": 1, "advantage": 0.0},
        ],
        # Multi-row where a 1-token prompt + empty completion has lo > 0 (widening left).
        [
            {"prompt_input_ids": [1, 2, 3], "completion_input_ids": [4, 5], "group_id": 0, "group_size": 2, "advantage": 1.0},
            {"prompt_input_ids": [9], "completion_input_ids": [], "group_id": 0, "group_size": 2, "advantage": -1.0},
        ],
    ]
    for features in cases:
        batch = collator(features)
        raw = batch[OFFLINE_ROW_SPANS_KEY]
        joined_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        expected_spans, expected_comps = dense_row_spans(joined_mask, batch["completion_input_ids"].size(1))
        got_spans = [(lo, hi) for lo, hi, _ in raw]
        got_comps = [c for _, _, c in raw]
        assert got_spans == expected_spans
        assert got_comps == expected_comps


def test_offline_trainer_consumes_host_row_spans_with_zero_device_sync(monkeypatch):
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(
        [
            {"prompt_input_ids": [10, 11, 12, 13], "completion_input_ids": [20, 21, 22], "group_id": 0, "group_size": 2, "advantage": 1.0},
            {"prompt_input_ids": [14, 15], "completion_input_ids": [23, 24, 25, 26, 27], "group_id": 0, "group_size": 2, "advantage": -1.0},
        ]
    )
    model = Ministral3ForCausalLM(_tiny_ministral3_config(num_layers=2)).float().eval()
    trainer = _stub_offline_trainer(model)

    orig_row_spans_on_device = logprob_scoring.row_spans_on_device
    calls = 0

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_row_spans_on_device(*args, **kwargs)

    monkeypatch.setattr(logprob_scoring, "row_spans_on_device", spy)

    with torch.no_grad():
        loss_with_host_spans = trainer._compute_loss_inner(model, batch)
    assert calls == 0, f"expected 0 row_spans_on_device calls when host spans present, got {calls}"

    # Without OFFLINE_ROW_SPANS_KEY, falls back to row_spans_on_device and yields identical loss.
    batch_no_spans = {k: v for k, v in batch.items() if k != OFFLINE_ROW_SPANS_KEY}
    with torch.no_grad():
        loss_fallback = trainer._compute_loss_inner(model, batch_no_spans)
    assert calls == 1
    torch.testing.assert_close(loss_with_host_spans, loss_fallback, atol=0.0, rtol=0.0)

    # Mismatched span count (e.g. sliced batch) safely falls back instead of mis-slicing.
    batch_mismatched = {**batch, OFFLINE_ROW_SPANS_KEY: batch[OFFLINE_ROW_SPANS_KEY][:1]}
    with torch.no_grad():
        loss_mismatched = trainer._compute_loss_inner(model, batch_mismatched)
    assert calls == 2
    torch.testing.assert_close(loss_mismatched, loss_fallback, atol=0.0, rtol=0.0)


def test_build_packed_rows_matches_segment_markers_and_single_row_empty_kwargs():
    ids = torch.tensor([[0, 0, 11, 12, 13], [21, 22, 23, 24, 25], [0, 0, 0, 31, 32]])
    spans = [(2, 5), (0, 5), (3, 5)]
    markers = SegmentMarkers(seq_idx=True, cu_seq_lens=True)
    rows = build_packed_rows(ids, spans, [2, 1, 1], markers)
    expected_kwargs = packed_row_segment_kwargs(rows.position_ids, markers)

    assert rows.input_ids.tolist() == [[11, 12, 13, 21, 22, 23, 24, 25, 31, 32]]
    assert rows.position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3, 4, 0, 1]]
    assert rows.hidden_index.tolist() == [0, 1, 6, 8]
    assert rows.kwargs["cu_seq_lens_q"] is rows.kwargs["cu_seq_lens_k"]
    assert torch.equal(rows.kwargs["cu_seq_lens_q"], expected_kwargs["cu_seq_lens_q"])
    assert rows.kwargs["cu_seq_lens_q"].dtype == torch.int32
    assert rows.kwargs["max_length_q"] == expected_kwargs["max_length_q"] == 5
    assert rows.kwargs["max_length_k"] == expected_kwargs["max_length_k"] == 5
    assert torch.equal(rows.kwargs["seq_idx"], expected_kwargs["seq_idx"])
    assert rows.kwargs["seq_idx"].dtype == torch.int32

    # Single-row keeps empty kwargs.
    single = build_packed_rows(torch.tensor([[0, 5, 6, 7]]), [(1, 4)], [2], markers)
    assert single.kwargs == {}
    assert single.input_ids.tolist() == [[5, 6, 7]]
    assert single.position_ids.tolist() == [[0, 1, 2]]
    assert single.hidden_index.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# 5. Fast LoRA addmm_ epilogue + rank-first backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("scaling", [2.0, 0.5, 1.37, 0.0])
def test_fused_lora_linear_exact_autograd_parity(dtype: torch.dtype, scaling: float):
    torch.manual_seed(_SEED)
    base_wrap = nn.Sequential(nn.Linear(32, 48, bias=False))
    peft_wrap = get_peft_model(
        base_wrap,
        LoraConfig(r=8, lora_alpha=int(scaling * 8) if scaling in (2.0, 0.5, 0.0) else 8, target_modules=["0"]),
    )
    lora_mod = peft_wrap.base_model.model[0]
    lora_mod.scaling["default"] = scaling
    lora_mod.to(dtype)
    with torch.no_grad():
        lora_mod.lora_B["default"].weight.normal_(0.0, 0.1)

    # Non-contiguous 3D input to exercise reshape/view path.
    x_raw = torch.randn((2, 7, 32), dtype=dtype).transpose(0, 1)
    assert not x_raw.is_contiguous()
    grad_out = torch.randn((7, 2, 48), dtype=dtype)

    x_ref = x_raw.clone().detach().requires_grad_(True)
    lora_mod.zero_grad(set_to_none=True)
    y_ref = lora_mod(x_ref)
    (y_ref * grad_out).sum().backward()
    dx_ref = x_ref.grad.detach().clone()
    da_ref = lora_mod.lora_A["default"].weight.grad.detach().clone()
    db_ref = lora_mod.lora_B["default"].weight.grad.detach().clone()

    x_fused = x_raw.clone().detach().requires_grad_(True)
    lora_mod.zero_grad(set_to_none=True)
    assert extract_fused_lora_params(lora_mod, x_fused) is not None
    y_fused = fused_lora_linear(lora_mod, x_fused)
    (y_fused * grad_out).sum().backward()

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_fused, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_fused.grad, dx_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(lora_mod.lora_A["default"].weight.grad, da_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(lora_mod.lora_B["default"].weight.grad, db_ref, atol=atol, rtol=rtol)
    assert lora_mod.base_layer.weight.grad is None

    # no_grad path matches too.
    with torch.no_grad():
        y_ng = fused_lora_linear(lora_mod, x_raw)
    torch.testing.assert_close(y_ng, y_ref.detach(), atol=atol, rtol=rtol)


def test_fused_lora_fallbacks_preserve_peft_semantics():
    torch.manual_seed(_SEED)
    base_wrap = nn.Sequential(nn.Linear(16, 24, bias=False))
    peft_wrap = get_peft_model(base_wrap, LoraConfig(r=4, lora_alpha=8, target_modules=["0"]))
    lora_mod = peft_wrap.base_model.model[0]
    with torch.no_grad():
        lora_mod.lora_B["default"].weight.normal_(0.0, 0.1)
    x = torch.randn(2, 5, 16)

    assert extract_fused_lora_params(lora_mod, x) is not None

    # Env knob off.
    with env_pinned("HALO_MISTRAL_FUSED_LORA", "0"):
        assert extract_fused_lora_params(lora_mod, x) is None

    # disable_adapter() falls back and matches base_layer.
    with peft_wrap.disable_adapter():
        assert extract_fused_lora_params(lora_mod, x) is None
        torch.testing.assert_close(fused_lora_linear(lora_mod, x), lora_mod.base_layer(x))

    # Forward hook triggers fallback so hook still fires.
    hook_hits: list[int] = []
    h = lora_mod.register_forward_hook(lambda *_a: hook_hits.append(1))
    try:
        assert extract_fused_lora_params(lora_mod, x) is None
        fused_lora_linear(lora_mod, x)
        assert hook_hits == [1]
    finally:
        h.remove()

    # Active dropout triggers fallback.
    lora_mod.lora_dropout["default"] = nn.Dropout(p=0.5).train()
    assert extract_fused_lora_params(lora_mod, x) is None
    lora_mod.lora_dropout["default"] = nn.Dropout(p=0.0).train()
    assert extract_fused_lora_params(lora_mod, x) is not None

    # Plain nn.Linear falls back cleanly.
    plain = nn.Linear(16, 24, bias=False)
    assert extract_fused_lora_params(plain, x) is None
    torch.testing.assert_close(fused_lora_linear(plain, x), plain(x))


@pytest.mark.parametrize("composite", [False, True], ids=["causal_lm", "composite_vlm"])
def test_ministral3_end_to_end_fused_lora_parity(composite: bool):
    """Patched Ministral 3 attention + Liger MLP runs fused LoRA end-to-end with exact fp32 loss & grad parity."""
    apply_ministral3_liger_fusions(rms_norm=True, swiglu=True)
    apply_mistral_attention_patches()
    model = _build_peft_ministral(composite=composite, num_layers=2)
    scorer = _ScorerHost()

    torch.manual_seed(_SEED + 5)
    ids = torch.randint(3, 120, (2, 20))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    keep = 8

    model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MISTRAL_FUSED_LORA", "0"):
        ref_logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        (ref_logps * mask[:, -keep:]).sum().backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MISTRAL_FUSED_LORA", "1"):
        fused_logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        (fused_logps * mask[:, -keep:]).sum().backward()
    fused_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    torch.testing.assert_close(fused_logps, ref_logps, atol=1e-5, rtol=1e-5)
    assert fused_grads.keys() == ref_grads.keys() and len(fused_grads) == 2 * 7 * 2
    for name in ref_grads:
        torch.testing.assert_close(fused_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=name)


def test_single_document_sdpa_mask_skip_skips_causal_mask_and_restores():
    apply_mistral_attention_patches()
    model = Ministral3ForCausalLM(_tiny_ministral3_config(num_layers=1)).float().eval()
    # Inside single_document_sdpa_mask_skip, wrapped create_causal_mask returns None without probing position_ids.
    with single_document_sdpa_mask_skip(model):
        assert m3.create_causal_mask(config=model.config, inputs_embeds=torch.zeros(1, 8, 64)) is None
    # Outside the scope, multi-document packed position_ids still build a non-None 4D mask for document isolation.
    packed_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    mask = m3.create_causal_mask(
        config=model.config,
        inputs_embeds=torch.zeros(1, 8, 64),
        attention_mask=None,
        cache=None,
        position_ids=packed_pos,
    )
    assert mask is not None


def test_warm_mistral_kernels_warms_fa3_and_fa2_attention_geometries(monkeypatch):
    """warm_mistral_kernels deduplicates and warms varlen FA3/FA2 and dense FA3 for Ministral 3 GQA and Mistral 4 MLA."""
    varlen_calls: list[tuple] = []
    dense_calls: list[tuple] = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ma_mod, "_is_cuda_tensor", lambda _t: True)
    monkeypatch.setattr(ma_mod, "_warm_one_scaled_rope", lambda *a, **kw: None)
    monkeypatch.setattr(ma_mod, "supports_aten_varlen_flash_attention", lambda dtype, hd: True)
    monkeypatch.setattr(ma_mod, "supports_hopper_fa3_attention", lambda *a, **kw: True)

    def _fake_varlen(q, k, v, cu_q, cu_k, max_q, max_k, *, scale=None, is_causal=True, sliding_window=None):
        varlen_calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape), is_causal, sliding_window))
        return (q.sum() + k.sum() + v.sum()) * torch.ones((q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype)

    def _fake_dense(q, k, v, *, scale=None, is_causal=True, sliding_window=None):
        dense_calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape), is_causal, sliding_window))
        return (q.sum() + k.sum() + v.sum()) * torch.ones((q.shape[0], q.shape[1], q.shape[2], v.shape[3]), dtype=q.dtype)

    monkeypatch.setattr(ma_mod, "aten_varlen_flash_attention", _fake_varlen)
    monkeypatch.setattr(ma_mod, "hopper_fa3_dense_attention", _fake_dense)

    m3_model = Ministral3ForCausalLM(_tiny_ministral3_config(num_layers=3)).to(torch.bfloat16)
    warm_mistral_kernels(m3_model)
    assert len(varlen_calls) == 1 and len(dense_calls) == 1
    assert varlen_calls[0][:3] == ((16, 4, 16), (16, 2, 16), (16, 2, 16))
    assert dense_calls[0][:3] == ((1, 16, 4, 16), (1, 16, 2, 16), (1, 16, 2, 16))

    varlen_calls.clear()
    dense_calls.clear()
    m4_cfg = Mistral4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=2,
        n_shared_experts=1,
        num_experts_per_tok=1,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
    )
    m4_cfg._attn_implementation = "sdpa"
    m4_model = Mistral4ForCausalLM(m4_cfg).to(torch.bfloat16)
    warm_mistral_kernels(m4_model)
    assert len(varlen_calls) == 1 and len(dense_calls) == 1
    assert varlen_calls[0][:3] == ((16, 4, 24), (16, 4, 24), (16, 4, 16))
    assert dense_calls[0][:3] == ((1, 16, 4, 24), (1, 16, 4, 24), (1, 16, 4, 16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
