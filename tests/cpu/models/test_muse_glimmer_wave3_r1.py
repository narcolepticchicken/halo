#!/usr/bin/env python
"""CPU parity, cache-scope, storage-accounting, and SAC knapsack tests for Muse Glimmer Wave-3 Round 1."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels.centered_rms_norm import muse_silu_mul
from halo.kernels.muse_attention import muse_sigmoid_mul
from halo.models.families.muse_glimmer import (
    _base_linear_group,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    LayerProfile,
    apply_sac_policy,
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
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_stacked_group_packing_and_strided_elementwise_parity(dtype: torch.dtype):
    torch.manual_seed(3)
    in_dim = 16
    widths = (12, 8, 10)
    ref_linears = [nn.Linear(in_dim, w, bias=False, dtype=dtype) for w in widths]
    for lin in ref_linears:
        lin.weight.requires_grad_(False)
    pack_linears = [copy.deepcopy(lin) for lin in ref_linears]
    for lin in pack_linears:
        lin.weight.requires_grad_(False)

    x_ref = torch.randn(2, 5, in_dim, dtype=dtype, requires_grad=True)
    x_pack = x_ref.detach().clone().requires_grad_(True)
    x_ref_2d = x_ref.reshape(-1, in_dim)
    x_pack_2d = x_pack.reshape(-1, in_dim)

    y_refs = [lin(x_ref_2d) for lin in ref_linears]
    y_packs = _base_linear_group(x_pack_2d, pack_linears, allow_cpu_stack=True)

    # All packed weights now view one contiguous storage buffer.
    ptrs = {lin.weight.untyped_storage().data_ptr() for lin in pack_linears}
    assert len(ptrs) == 1
    for yr, yp in zip(y_refs, y_packs, strict=True):
        torch.testing.assert_close(yp, yr, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-5)

    # Feed strided views directly into muse_silu_mul and muse_sigmoid_mul.
    silu_ref = muse_silu_mul(y_refs[0][:, :8].contiguous(), y_refs[1].contiguous())
    silu_pack = muse_silu_mul(y_packs[0][:, :8], y_packs[1])
    torch.testing.assert_close(silu_pack, silu_ref, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-5)

    sig_ref = muse_sigmoid_mul(y_refs[0][:, :8].contiguous(), y_refs[1].contiguous())
    sig_pack = muse_sigmoid_mul(y_packs[0][:, :8], y_packs[1])
    torch.testing.assert_close(sig_pack, sig_ref, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-5)

    coeff = torch.randn_like(silu_ref)
    c2 = torch.randn_like(y_refs[2])
    ((silu_ref * coeff).sum() + (sig_ref * coeff).sum() + (y_refs[2] * c2).sum()).backward()
    ((silu_pack * coeff).sum() + (sig_pack * coeff).sum() + (y_packs[2] * c2).sum()).backward()
    torch.testing.assert_close(
        x_pack.grad,
        x_ref.grad,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
        atol=2e-2 if dtype == torch.bfloat16 else 1e-5,
    )


def test_selective_all_proj_knapsack_and_replay_parity():
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    for mod in model.modules():
        if hasattr(mod, "lora_B") and "default" in mod.lora_B:
            torch.nn.init.normal_(mod.lora_B["default"].weight, std=0.05)

    # Verify knapsack picks SAC_SELECTIVE_ALL_PROJ when budget sits between mlp_bytes and full_bytes.
    profiles = [LayerProfile(1810, 100, 9.0, 100, 1.5, True, 710, 5.2, 950, 7.6) for _ in range(4)]
    assert solve_sac_knapsack(profiles, 4 * 950) == (SAC_SELECTIVE_ALL_PROJ,) * 4
    assert sum_sac_extra_bytes(profiles, (SAC_SELECTIVE_ALL_PROJ,) * 4) == 4 * 950

    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (2, 12), generator=torch.Generator().manual_seed(11))

    layer0 = layers[0]
    targets = [
        layer0.self_attn.q_proj.base_layer.weight,
        layer0.self_attn.k_proj.base_layer.weight,
        layer0.self_attn.v_proj.base_layer.weight,
        layer0.self_attn.gate_proj.weight,
        layer0.self_attn.o_proj.base_layer.weight,
        layer0.mlp.gate_proj.base_layer.weight,
        layer0.mlp.up_proj.base_layer.weight,
        layer0.mlp.down_proj.base_layer.weight,
    ]

    class _ProjCounter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
                w = args[1 if func == torch.ops.aten.mm.default else 2]
                for idx, base in enumerate(targets):
                    if w.data_ptr() == base.data_ptr() and w.stride() == base.t().stride():
                        counts[idx] += 1
            return func(*args, **(kwargs or {}))

    ref_vals = None
    for mode, expected in (
        (SAC_FULL_CHECKPOINT, [2] * 8),
        (SAC_SELECTIVE_DOWN_PROJ, [2, 2, 2, 2, 2, 2, 2, 1]),
        (SAC_SELECTIVE_MLP, [2, 2, 2, 2, 2, 1, 1, 1]),
        (SAC_SELECTIVE_ALL_PROJ, [1] * 8),
        (SAC_NO_CHECKPOINT, [1] * 8),
    ):
        counts = [0] * 8
        apply_sac_policy(model, [mode] * len(layers))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(17)
        with _ProjCounter():
            loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
            loss.backward()
        assert counts == expected, f"mode={mode}: {counts} != {expected}"
        grads = [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]
        cur = (loss.detach().clone(), torch.get_rng_state(), *grads)
        if ref_vals is None:
            ref_vals = cur
        else:
            for a, b in zip(cur, ref_vals, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_step_memory_probe_unique_storage_bytes_and_all_proj_fields():
    if importlib.util.find_spec("clearml") is None:
        sys.modules.setdefault("clearml", SimpleNamespace(Task=object))
    cb_mod = importlib.import_module("halo.callbacks.gradient_checkpointing_plan")

    t_base = torch.empty((4, 16), dtype=torch.bfloat16)
    v0, v1 = t_base.split((8, 8), dim=-1)
    # Two views of one storage must count once, not twice.
    assert cb_mod.StepMemoryProbe._unique_storage_bytes((v0, v1)) == t_base.untyped_storage().nbytes()

    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    layers = plan_layers(model)
    ticks = {"t": 0.0}
    reader = cb_mod.MemoryReader(lambda: 0, lambda: 1024, lambda: 1024, lambda: None, lambda: 0)
    probe = cb_mod.StepMemoryProbe(
        model,
        reader,
        collect_layer_profiles=True,
        timer_ms=lambda: (ticks.__setitem__("t", ticks["t"] + 1.0) or ticks["t"]),
    )
    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (1, 8))
    model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss.backward()
    probe.close()
    assert len(probe.layer_profiles) == len(layers)
    # Hook cleanup restores eligibility for _lora_group_linear.
    assert all(len(l.mlp.down_proj.base_layer._forward_hooks) == 0 for l in layers)
    assert all(len(l.self_attn.o_proj.base_layer._forward_hooks) == 0 for l in layers)
