#!/usr/bin/env python
"""CPU tests for dynamic VRAM-aware SAC, selective down_proj retention, budget math, and pre-hook invalidation."""

import copy
import gc
import importlib
import importlib.util
import sys
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from trl import SFTConfig

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    StepMemoryProbe,
)
from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import SFTScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    LayerProfile,
    PlanContext,
    StepMemory,
    apply_sac_policy,
    compute_sac_extra_budget,
    plan_layers,
    refusal_reasons,
    solve_sac_knapsack,
    sum_sac_extra_bytes,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


class _LiveBytes(TorchDispatchMode):
    """Exact live tensor bytes on CPU via storage weakrefs."""

    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak = {}, 0, 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def _tiny_lora_muse(*, use_reentrant: bool = False):
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).train()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    peft_model = get_peft_model(base, lora_cfg).train()
    enable_scoped_gradient_checkpointing(peft_model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return peft_model


def test_parser_tracks_explicit_vs_omitted_gradient_checkpointing_plan(tmp_path):
    parser = HaloArgumentParser((SFTScriptArguments,))
    omitted_yaml = tmp_path / "omitted.yaml"
    omitted_yaml.write_text("dataset:\n- dummy/data\n")
    (args_omitted,) = parser.parse_yaml_file(str(omitted_yaml))
    assert args_omitted.gradient_checkpointing_plan == "off"
    assert args_omitted._gradient_checkpointing_plan_explicit is False

    explicit_off_yaml = tmp_path / "explicit_off.yaml"
    explicit_off_yaml.write_text("dataset:\n- dummy/data\ngradient_checkpointing_plan: off\n")
    (args_explicit_off,) = parser.parse_yaml_file(str(explicit_off_yaml))
    assert args_explicit_off.gradient_checkpointing_plan == "off"
    assert args_explicit_off._gradient_checkpointing_plan_explicit is True

    explicit_auto_yaml = tmp_path / "explicit_auto.yaml"
    explicit_auto_yaml.write_text("dataset:\n- dummy/data\ngradient_checkpointing_plan: auto\n")
    (args_explicit_auto,) = parser.parse_yaml_file(str(explicit_auto_yaml))
    assert args_explicit_auto.gradient_checkpointing_plan == "auto"
    assert args_explicit_auto._gradient_checkpointing_plan_explicit is True


def test_adaptive_sac_eligibility_and_unpacked_context(monkeypatch):
    if importlib.util.find_spec("clearml") is None:
        monkeypatch.setitem(sys.modules, "clearml", SimpleNamespace(Task=object))
    script_entry = importlib.import_module("halo.entrypoints.script")

    class DistributedSFTTrainer:
        SYNCS_TO_EXTERNAL_GENERATOR = False
        POLICY_GRADIENT_LOSS = False

    class OtherTrainer:
        SYNCS_TO_EXTERNAL_GENERATOR = False
        POLICY_GRADIENT_LOSS = False

    model = _tiny_lora_muse()
    args = SFTScriptArguments()
    object.__setattr__(args, "_gradient_checkpointing_plan_explicit", False)
    sft_cfg = SFTConfig(
        output_dir="/tmp/out",
        bf16=False,
        use_cpu=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    pc = ParallelismConfig()

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(script_entry, "get_global_world_size", return_value=1),
    ):
        assert script_entry.is_adaptive_sac_eligible(
            args, sft_cfg, model, pc, DistributedSFTTrainer, multimodal_rows=False
        )
        # Explicit off disables adaptive SAC.
        object.__setattr__(args, "_gradient_checkpointing_plan_explicit", True)
        assert not script_entry.is_adaptive_sac_eligible(
            args, sft_cfg, model, pc, DistributedSFTTrainer, multimodal_rows=False
        )
        object.__setattr__(args, "_gradient_checkpointing_plan_explicit", False)
        # Multimodal, reentrant, non-SFT, or multi-GPU are ineligible.
        assert not script_entry.is_adaptive_sac_eligible(
            args, sft_cfg, model, pc, DistributedSFTTrainer, multimodal_rows=True
        )
        assert not script_entry.is_adaptive_sac_eligible(
            args, sft_cfg, model, pc, OtherTrainer, multimodal_rows=False
        )
        sft_reentrant = SFTConfig(
            output_dir="/tmp/out",
            bf16=False,
            use_cpu=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": True},
        )
        assert not script_entry.is_adaptive_sac_eligible(
            args, sft_reentrant, model, pc, DistributedSFTTrainer, multimodal_rows=False
        )
        assert not script_entry.is_adaptive_sac_eligible(
            args,
            sft_cfg,
            model,
            ParallelismConfig(tp_size=2, world_size=2, gpus_per_node=2),
            DistributedSFTTrainer,
            multimodal_rows=False,
        )

    # PlanContext(adaptive_sac=True) permits unpacked rows while adaptive_sac=False refuses them.
    base_ctx = PlanContext(
        num_layers=8,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        adaptive_sac=False,
    )
    assert any("does not pack" in r for r in refusal_reasons(base_ctx))
    assert refusal_reasons(PlanContext(**{**base_ctx.__dict__, "adaptive_sac": True})) == []


def test_sac_budget_formula_and_3_choice_knapsack_long_context():
    gib = 2**30
    total = 141 * gib
    # Compute budget from T=141 GiB, F=30 GiB, R=100 GiB (non_torch = 11 GiB).
    step = StepMemory(
        peak=96 * gib,
        head_phase_peak=95 * gib,
        backward_peak=96 * gib,
        layer_recompute_bytes=10 * gib,
        layer_input_bytes=int(0.8125 * gib),
        reserved_peak=100 * gib,
        non_torch_bytes=11 * gib,
    )
    extra, budget = compute_sac_extra_budget(step, total, ep_group_size=1, head_workspace_reserve=0)
    expected_c = (int(0.85 * total) - 11 * gib) * (96 * gib) // (100 * gib)
    assert budget == expected_c
    assert extra == max(0, expected_c - 96 * gib)

    # Optimizer peak exceeding C forces extra_budget == 0 (optimizer fits independently).
    over = StepMemory(**{**step.__dict__, "peak": 115 * gib, "reserved_peak": 120 * gib})
    assert compute_sac_extra_budget(over, total)[0] == 0

    # 52-layer Muse 30B @ 64k regime: down_proj costs 0.8125 GiB (saving ~1.5 ms) vs full 10 GiB (saving ~5 ms).
    # With 12 GiB extra budget: 1 full layer saves 5 ms, whereas 14 selective layers save 21 ms!
    profiles = [
        LayerProfile(
            delta_bytes=10 * gib,
            input_bytes=int(0.8125 * gib),
            replay_ms=5.0,
            selective_bytes=int(0.8125 * gib),
            selective_saved_ms=1.5,
            selective_eligible=True,
        )
        for _ in range(52)
    ]
    modes = solve_sac_knapsack(profiles, 12 * gib)
    assert len(modes) == 52
    assert modes.count(SAC_SELECTIVE_DOWN_PROJ) == 14
    assert modes.count(SAC_FULL_CHECKPOINT) == 38
    assert modes.count(SAC_NO_CHECKPOINT) == 0

    assert solve_sac_knapsack(profiles, 0) == (SAC_FULL_CHECKPOINT,) * 52
    assert solve_sac_knapsack(profiles, 600 * gib) == (SAC_NO_CHECKPOINT,) * 52


def test_selective_down_proj_skips_base_gemm_recompute_and_matches_full_grads():
    apply_muse_glimmer_patches()
    ref_model = _tiny_lora_muse()
    cand_model = copy.deepcopy(ref_model)
    cand_model.load_state_dict(ref_model.state_dict())

    layers = plan_layers(cand_model)
    n_layers = len(layers)
    ptr_to_layer = {
        layer.mlp.down_proj.base_layer.weight.untyped_storage().data_ptr(): (
            idx,
            (
                layer.mlp.down_proj.base_layer.weight.shape[1],
                layer.mlp.down_proj.base_layer.weight.shape[0],
            ),
        )
        for idx, layer in enumerate(layers)
    }
    down_mm_calls = [0] * n_layers

    class _DownGEMMCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
                for arg in args:
                    if isinstance(arg, torch.Tensor):
                        entry = ptr_to_layer.get(arg.untyped_storage().data_ptr())
                        if entry is not None and arg.shape == entry[1]:
                            down_mm_calls[entry[0]] += 1
                            break
            return func(*args, **(kwargs or {}))

    # Layer 0: selective down_proj; Layer 1: retained; remaining: full checkpoint.
    modes = (SAC_SELECTIVE_DOWN_PROJ, SAC_NO_CHECKPOINT, *([SAC_FULL_CHECKPOINT] * (n_layers - 2)))
    full_c, sel_c, ret_c = apply_sac_policy(cand_model, modes)
    assert (full_c, sel_c, ret_c) == (n_layers - 2, 1, 1)
    assert all(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in layers)

    vocab = ref_model.config.get_text_config().vocab_size
    ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(9))

    ref_out = ref_model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
    ref_out.loss.backward()

    with _DownGEMMCounter():
        cand_out = cand_model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True)
        cand_out.loss.backward()

    assert torch.equal(cand_out.loss, ref_out.loss)
    for (n_c, p_c), (_, p_r) in zip(cand_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p_c.requires_grad:
            assert p_c.grad is not None and p_r.grad is not None, n_c
            torch.testing.assert_close(p_c.grad, p_r.grad, atol=1e-6, rtol=1e-6, msg=n_c)

    # Layer 0 (selective) & Layer 1 (no checkpoint) ran down_proj base aten.mm ONCE; Layer 2+ (full) ran TWICE.
    assert down_mm_calls[0] == 1
    assert down_mm_calls[1] == 1
    assert all(c == 2 for c in down_mm_calls[2:])


def test_adaptive_sac_callback_measures_applies_invalidates_on_shape_growth_and_tightens_on_pressure(tmp_path):
    gc.collect()
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    n_layers = len(layers)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    tracker = _LiveBytes()

    # Synthetic HBM state: roomy at step 2, then tightened headroom on step 4.
    gib = 2**30
    total_device = 100 * gib
    live_state = {"free": 70 * gib, "reserved": 20 * gib}
    tick = {"t": 0.0}

    def fake_timer_ms() -> float:
        tick["t"] += 1.0
        return tick["t"]

    reader = MemoryReader(
        lambda: tracker.cur,
        lambda: tracker.peak,
        lambda: tracker.peak,
        tracker.reset_peak,
        lambda: 0,
        reserved=lambda: live_state["reserved"],
        free_total=lambda: (live_state["free"], total_device),
    )
    ctx = PlanContext(
        num_layers=n_layers,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        fingerprint={"vocab_size": 0},
        adaptive_sac=True,
    )
    cb = GradientCheckpointingPlanCallback(ctx, total_device_bytes=total_device, reader=reader, timer_ms=fake_timer_ms)
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=0)
    vocab = model.config.get_text_config().vocab_size

    def run_step(batch: int, seq: int):
        cb.on_step_begin(args, state, None, model=model)
        with tracker:
            ids = torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(state.global_step + 1))
            model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss.backward()
            cb.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        state.global_step += 1
        cb.on_step_end(args, state, None, model=model)

    # Step 1 & 2 run fully checkpointed; step 2 measures and plans relaxation for step 3.
    run_step(1, 8)
    assert cb.plan is None
    assert all(layer.gradient_checkpointing for layer in layers)

    run_step(1, 8)
    assert cb.plan is not None and cb.plan.layer_modes is not None
    assert cb.plan.layer_modes == (SAC_NO_CHECKPOINT,) * n_layers
    assert all(not layer.gradient_checkpointing for layer in layers)

    # Step 3 runs relaxed at (1, 8).
    run_step(1, 8)
    assert cb.plan is not None

    # Step 4 simulates HBM headroom pressure (non_torch jumps so scaled_cap shrinks tightly) -> pre-hook tightens!
    live_state["free"] = 10 * gib
    live_state["reserved"] = 1 * gib
    # Force non_torch = 100 - 10 - 1 = 89 GiB -> scaled_cap < 0 -> tightens to all full checkpoint!
    run_step(1, 8)
    assert cb.plan.layer_modes == (SAC_FULL_CHECKPOINT,) * n_layers
    assert all(layer.gradient_checkpointing for layer in layers)

    # Restore roomy HBM, re-probe? No, let's verify shape growth invalidation:
    # Relax manually to test shape-growth invalidation & re-probe on step 6.
    live_state["free"] = 80 * gib
    live_state["reserved"] = 20 * gib
    cb._probe = StepMemoryProbe(model, reader, collect_layer_profiles=True, timer_ms=fake_timer_ms)
    # Re-run measurement at (1, 8)
    cb._steps_begun = 1
    cb.plan = None
    run_step(1, 8)
    assert cb.plan.layer_modes == (SAC_NO_CHECKPOINT,) * n_layers

    # Now grow sequence length 8 -> 16: pre-hook must fall back to full checkpointing BEFORE layers execute!
    observed_gc_during_step = []
    hook_h = layers[0].register_forward_pre_hook(lambda m, _a: observed_gc_during_step.append(m.gradient_checkpointing))
    try:
        run_step(1, 16)
    finally:
        hook_h.remove()
    assert observed_gc_during_step == [True]
    assert cb.plan is None and cb._reprobe_pending is True

    # Next step re-probes at the larger (1, 16) shape and produces a valid plan!
    run_step(1, 16)
    assert cb.plan is not None and cb._measured_seq_len == 16
    cb.on_train_end(args, state, None)
    assert cb.plan.every_n_layers == CHECKPOINTING_OFF


def test_selective_mlp_fits_and_replans():
    profiles = [LayerProfile(930, 52, 7.3, 52, 1.4, True, 364, 4.3)] * 2
    assert solve_sac_knapsack(profiles, 104) == (SAC_SELECTIVE_DOWN_PROJ,) * 2
    assert solve_sac_knapsack(profiles, 728) == (SAC_SELECTIVE_MLP,) * 2
    assert solve_sac_knapsack(profiles, 1860) == (SAC_NO_CHECKPOINT,) * 2
    for budget in range(0, 1900, 11):
        modes = solve_sac_knapsack(profiles, budget)
        assert sum_sac_extra_bytes(profiles, modes) <= budget


def test_mlp_selective_replay_matches_gradients_and_rng():
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    for mod in model.modules():
        if hasattr(mod, "lora_B") and "default" in mod.lora_B:
            torch.nn.init.normal_(mod.lora_B["default"].weight, std=0.05)
            mod.lora_dropout["default"] = torch.nn.Dropout(0.05)
    ids = torch.randint(0, model.config.get_text_config().vocab_size, (2, 12))
    first = layers[0].mlp
    targets = [p.base_layer.weight for p in (first.gate_proj, first.up_proj, first.down_proj)]

    class Counter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
                w = args[1 if func == torch.ops.aten.mm.default else 2]
                for i, base in enumerate(targets):
                    if w.data_ptr() == base.data_ptr() and w.stride() == base.t().stride():
                        counts[i] += 1
            return func(*args, **(kwargs or {}))

    results = []
    for mode, expected in (
        (SAC_FULL_CHECKPOINT, [2, 2, 2]),
        (SAC_SELECTIVE_MLP, [1, 1, 1]),
        (SAC_SELECTIVE_DOWN_PROJ, [2, 2, 1]),
        (SAC_FULL_CHECKPOINT, [2, 2, 2]),
    ):
        counts = [0, 0, 0]
        apply_sac_policy(model, [mode] * len(layers))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        with Counter():
            loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
            loss.backward()
        assert counts == expected
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        results.append((loss.detach(), torch.get_rng_state(), *grads))
    for result in results[1:]:
        for actual, expected_tensor in zip(result, results[0], strict=True):
            assert actual is not None
            torch.testing.assert_close(actual, expected_tensor, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
