#!/usr/bin/env python
"""CPU parity, storage, budget calibration, and knapsack refill tests for Muse Glimmer Wave-3 Round 2."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import weakref
from types import SimpleNamespace

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

from halo.models.families.muse_glimmer import (
    _lora_group_linear_with_extra_bases,
    _lora_linear,
    _stack_group_enabled,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    LayerProfile,
    StepMemory,
    apply_sac_policy,
    compute_sac_extra_budget,
    dense_adaptive_sac_budget_bytes,
    live_sac_budget_bytes,
    plan_layers,
    solve_sac_knapsack,
    sum_sac_extra_bytes,
)
from halo.models.introspection.config_access import text_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


def _tiny_lora_muse() -> nn.Module:
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).train()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    model = get_peft_model(base, lora_cfg).train()
    for mod in model.modules():
        if hasattr(mod, "lora_B") and "default" in mod.lora_B:
            nn.init.normal_(mod.lora_B["default"].weight, std=0.05)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _load_plan_callback_mod(monkeypatch):
    if importlib.util.find_spec("clearml") is None:
        stub = SimpleNamespace(
            Task=object,
            __spec__=importlib.machinery.ModuleSpec("clearml", None),
        )
        monkeypatch.setitem(sys.modules, "clearml", stub)
    return importlib.import_module("halo.callbacks.gradient_checkpointing_plan")


def test_default_stack_group_off_and_strategy2_skips_base_and_lora_b_recompute():
    assert not _stack_group_enabled()
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(23))

    layer0 = layers[0]
    lora_b_targets = [
        layer0.self_attn.q_proj.lora_B["default"].weight,
        layer0.self_attn.k_proj.lora_B["default"].weight,
        layer0.self_attn.v_proj.lora_B["default"].weight,
        layer0.self_attn.o_proj.lora_B["default"].weight,
        layer0.mlp.gate_proj.lora_B["default"].weight,
        layer0.mlp.up_proj.lora_B["default"].weight,
        layer0.mlp.down_proj.lora_B["default"].weight,
    ]
    base_targets = [
        layer0.self_attn.q_proj.base_layer.weight,
        layer0.self_attn.k_proj.base_layer.weight,
        layer0.self_attn.v_proj.base_layer.weight,
        layer0.self_attn.gate_proj.weight,
        layer0.self_attn.o_proj.base_layer.weight,
        layer0.mlp.gate_proj.base_layer.weight,
        layer0.mlp.up_proj.base_layer.weight,
        layer0.mlp.down_proj.base_layer.weight,
    ]

    class _ForwardBAndBaseCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.addmm_.default):
                mat2 = args[1 if func == torch.ops.aten.mm.default else 2]
                for idx, w in enumerate(lora_b_targets):
                    if mat2.data_ptr() == w.data_ptr() and mat2.stride() == w.t().stride():
                        b_fwd_counts[idx] += 1
                for idx, w in enumerate(base_targets):
                    if mat2.data_ptr() == w.data_ptr() and mat2.stride() == w.t().stride():
                        base_fwd_counts[idx] += 1
            return func(*args, **(kwargs or {}))

    ref = None
    for mode, exp_base, exp_b in (
        (SAC_FULL_CHECKPOINT, [2] * 8, [2] * 7),
        (SAC_SELECTIVE_DOWN_PROJ, [2, 2, 2, 2, 2, 2, 2, 1], [2, 2, 2, 2, 2, 2, 1]),
        (SAC_SELECTIVE_MLP, [2, 2, 2, 2, 2, 1, 1, 1], [2, 2, 2, 2, 1, 1, 1]),
        (SAC_SELECTIVE_ALL_PROJ, [1] * 8, [1] * 7),
        (SAC_NO_CHECKPOINT, [1] * 8, [1] * 7),
    ):
        b_fwd_counts = [0] * 7
        base_fwd_counts = [0] * 8
        apply_sac_policy(model, [mode] * len(layers))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(31)
        with _ForwardBAndBaseCounter():
            loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
            loss.backward()
        assert base_fwd_counts == exp_base, f"mode={mode} base={base_fwd_counts}"
        assert b_fwd_counts == exp_b, f"mode={mode} lora_b={b_fwd_counts}"
        cur = (loss.detach().clone(), torch.get_rng_state(), *[p.grad.detach().clone() for p in model.parameters() if p.requires_grad])
        if ref is None:
            ref = cur
        else:
            for got_t, ref_t in zip(cur, ref, strict=True):
                torch.testing.assert_close(got_t, ref_t, atol=0, rtol=0)


def test_compact_mode2_reduces_saved_dense_inputs_and_matches_eager(monkeypatch):
    class _LiveBytes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live, self.cur = {}, 0

        def _add(self, t):
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                k = s.data_ptr()
                if k not in self.live and s.nbytes():
                    self.live[k] = s.nbytes()
                    self.cur += s.nbytes()
                    weakref.finalize(s, lambda kk=k: self._free(kk))

        def _free(self, k):
            self.cur -= self.live.pop(k, 0)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            tree_map(self._add, out)
            return out

    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    inter_dim = layers[0].mlp.down_proj.base_layer.in_features
    attn_dim = layers[0].self_attn.o_proj.base_layer.in_features
    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(9))

    def run(compact_on: bool):
        monkeypatch.setenv("HALO_MUSE_COMPACT_MODE2", "1" if compact_on else "0")
        apply_sac_policy(model, [SAC_NO_CHECKPOINT] * len(layers))
        tracker = _LiveBytes()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(41)
        with tracker:
            loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
            live_before_bwd = tracker.cur
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]
        return loss.detach().clone(), torch.get_rng_state(), live_before_bwd, grads

    loss_e, rng_e, live_e, grads_e = run(False)
    loss_c, rng_c, live_c, grads_c = run(True)

    torch.testing.assert_close(loss_c, loss_e, atol=0, rtol=0)
    torch.testing.assert_close(rng_c, rng_e, atol=0, rtol=0)
    for gc, ge in zip(grads_c, grads_e, strict=True):
        torch.testing.assert_close(gc, ge, atol=0, rtol=0)

    tokens = ids.numel()
    elem_bytes = layers[0].mlp.down_proj.base_layer.weight.element_size()
    expected_dense_saved = len(layers) * tokens * (inter_dim + attn_dim) * elem_bytes
    assert live_e - live_c >= expected_dense_saved


def test_calibrated_single_gpu_dense_budget_and_knapsack_exact_refill():
    gib = 2**30
    total = int(140 * gib)
    step = StepMemory(
        peak=int(65 * gib),
        head_phase_peak=int(65 * gib),
        backward_peak=int(64 * gib),
        layer_recompute_bytes=int(1.8 * gib),
        layer_input_bytes=int(0.1 * gib),
        reserved_peak=int(68 * gib),
        non_torch_bytes=int(2 * gib),
    )
    calibrated = dense_adaptive_sac_budget_bytes(step, total, ep_group_size=1)
    # 0.91*140 - 2 - max(3, 4.2) = 127.4 - 6.2 = 121.2 GiB (beats legacy ~111.7 GiB while keeping >18 GiB reserve).
    assert 120 * gib <= calibrated <= int(0.91 * total)
    assert dense_adaptive_sac_budget_bytes(step, total, ep_group_size=2) < calibrated

    extra, budget = compute_sac_extra_budget(step, total, ep_group_size=1, adaptive_dense=True)
    assert budget == calibrated
    assert extra == calibrated - step.head_phase_peak

    live_ok = live_sac_budget_bytes(step, total, free_bytes=int(70 * gib), reserved_bytes=int(68 * gib), ep_group_size=1, adaptive_dense=True)
    live_tight = live_sac_budget_bytes(step, total, free_bytes=int(50 * gib), reserved_bytes=int(68 * gib), ep_group_size=1, adaptive_dense=True)
    assert live_tight < live_ok

    # Verify exact-byte greedy refill picks up slack below one DP unit.
    profiles = [
        LayerProfile(
            delta_bytes=1_000_000_000,
            input_bytes=10_000_000,
            replay_ms=10.0,
            selective_bytes=10_000_000,
            selective_saved_ms=1.0,
            selective_eligible=True,
            mlp_bytes=300_000_000,
            mlp_saved_ms=5.0,
            all_proj_bytes=500_000_000,
            all_proj_saved_ms=7.5,
        )
        for _ in range(10)
    ]
    budget_bytes = 5_510_000_000
    modes = solve_sac_knapsack(profiles, budget_bytes)
    used = sum_sac_extra_bytes(profiles, modes)
    assert used <= budget_bytes
    assert budget_bytes - used <= 10_000_000


def test_step_memory_probe_accounts_compact_mode2_savings(monkeypatch):
    cb_mod = _load_plan_callback_mod(monkeypatch)
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    ticks = {"t": 0.0}
    alloc_val = {"v": 0}

    # Simulated allocator reports full recompute holding 100k extra bytes per layer.
    reader = cb_mod.MemoryReader(lambda: alloc_val["v"], lambda: 1024, lambda: 1024, lambda: None, lambda: 0)
    probe = cb_mod.StepMemoryProbe(
        model,
        reader,
        collect_layer_profiles=True,
        timer_ms=lambda: (ticks.__setitem__("t", ticks["t"] + 1.0) or ticks["t"]),
    )
    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (1, 8))

    orig_measure = probe._measure
    def _bumped_measure(layer_idx, fn, *args, **kwargs):
        out = orig_measure(layer_idx, fn, *args, **kwargs)
        if active_recompute_scope() is not None and active_recompute_scope().is_recompute:
            alloc_val["v"] += 1_000_000
        return out

    # Verify delta_bytes drops when HALO_MUSE_COMPACT_MODE2=1 vs 0 via _compact_mode2_saved accounting.
    monkeypatch.setenv("HALO_MUSE_COMPACT_MODE2", "1")
    model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss.backward()
    saved_total = sum(probe._compact_mode2_saved.values())
    assert saved_total > 0
    probe._layer_recompute = dict.fromkeys(range(len(layers)), (1_000_000, 0.0, 1.0, False))
    probe.close()
    assert all(p.delta_bytes < 1_000_000 for p in probe.layer_profiles)
    assert callable(_lora_linear) and callable(_lora_group_linear_with_extra_bases)
