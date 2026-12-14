#!/usr/bin/env python
"""CPU regression checks for Muse Glimmer Wave-3 Round-3 SAC compact gating & unmasked LoRA batching."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.kernels.lora_dropout import shared_input_lora_group_a
from halo.kernels.muse_attention import muse_sigmoid_mul
from halo.models.families.muse_glimmer import _lora_linear, _run_compact_fused_proj
from halo.models.gradient_checkpointing_plan import (
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_MLP,
    LayerProfile,
    apply_sac_policy,
    resolve_compact_mode2_layers,
    sum_sac_extra_bytes,
)


def test_resolve_compact_mode2_layers_disables_compact_when_slack_permits() -> None:
    profiles = [
        LayerProfile(delta_bytes=100, input_bytes=10, replay_ms=5.0, compact_saved_bytes=40),
        LayerProfile(delta_bytes=100, input_bytes=10, replay_ms=5.0, compact_saved_bytes=25),
        LayerProfile(delta_bytes=100, input_bytes=10, replay_ms=5.0, compact_saved_bytes=60),
    ]
    modes = (SAC_NO_CHECKPOINT, SAC_NO_CHECKPOINT, SAC_SELECTIVE_MLP)

    # Slack = 25 -> only smallest Mode-2 compact (layer 1, cost 25) flips to uncompact.
    c1 = resolve_compact_mode2_layers(profiles, modes, extra_budget_bytes=225)
    assert c1 == (True, False, False)
    assert sum_sac_extra_bytes(profiles, modes, compact_layers=c1) == 225

    # Slack = 65 -> both Mode-2 layers flip to uncompact.
    c2 = resolve_compact_mode2_layers(profiles, modes, extra_budget_bytes=265)
    assert c2 == (False, False, False)
    assert sum_sac_extra_bytes(profiles, modes, compact_layers=c2) == 265

    # Tight budget -> both Mode-2 layers stay compact.
    c3 = resolve_compact_mode2_layers(profiles, modes, extra_budget_bytes=200)
    assert c3 == (True, True, False)


def test_apply_sac_policy_respects_compact_layers_flags(monkeypatch) -> None:
    class _FakeDown(nn.Module):
        pass

    class _FakeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(4, 4, bias=False)
            self.up_proj = nn.Linear(4, 4, bias=False)
            self.down_proj = _FakeDown()

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _FakeMLP()
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *args, **kwargs: fn(*args)

    layers = [_FakeLayer(), _FakeLayer(), _FakeLayer()]
    monkeypatch.setattr("halo.models.gradient_checkpointing_plan.plan_layers", lambda _m: layers)
    monkeypatch.setattr(
        "halo.models.gradient_checkpointing_plan.local_mlp_projections",
        lambda l: (l.mlp.gate_proj, l.mlp.up_proj, l.mlp.down_proj),
    )
    monkeypatch.setattr("halo.models.gradient_checkpointing_plan.local_attn_projections", lambda _l: ())

    full, sel, ret = apply_sac_policy(
        nn.Module(),
        (SAC_NO_CHECKPOINT, SAC_NO_CHECKPOINT, SAC_SELECTIVE_ALL_PROJ),
        compact_layers=(False, True, False),
    )
    assert (full, sel, ret) == (1, 0, 2)
    assert getattr(layers[0].mlp.down_proj, "_halo_compact_mode2", False) is False
    assert getattr(layers[1].mlp.down_proj, "_halo_compact_mode2", False) is True
    assert getattr(layers[2].mlp.down_proj, "_halo_compact_mode2", False) is False


@pytest.mark.parametrize("rows", [8, 96])
def test_shared_input_lora_group_unmasked_matches_individual_linears(rows: int) -> None:
    torch.manual_seed(11)
    x_f32 = torch.randn(rows, 32, dtype=torch.bfloat16)
    x_ref = x_f32.float().detach().requires_grad_(True)
    x_got = x_f32.detach().clone().requires_grad_(True)
    weights_bf16 = [torch.randn(r, 32, dtype=torch.bfloat16) for r in (8, 12, 8)]
    weights_ref = [w.float().detach().requires_grad_(True) for w in weights_bf16]
    weights_got = [w.detach().clone().requires_grad_(True) for w in weights_bf16]
    ups = [torch.randn(rows, r, dtype=torch.bfloat16) for r in (8, 12, 8)]

    ref_outs = [torch.nn.functional.linear(x_ref, w) for w in weights_ref]
    got_outs = shared_input_lora_group_a(x_got, (0.0, 0.0, 0.0), weights_got, training=True)

    loss_ref = sum((o * u.float()).sum() for o, u in zip(ref_outs, ups, strict=True))
    loss_got = sum((o * u).sum() for o, u in zip(got_outs, ups, strict=True))
    loss_ref.backward()
    loss_got.backward()

    for r_o, g_o in zip(ref_outs, got_outs, strict=True):
        assert torch.allclose(g_o.float(), r_o, rtol=1e-2, atol=2e-2)
    assert torch.allclose(x_got.grad.float(), x_ref.grad, rtol=2e-2, atol=4e-2)
    for w_r, w_g in zip(weights_ref, weights_got, strict=True):
        assert torch.allclose(w_g.grad.float(), w_r.grad, rtol=2e-2, atol=4e-2)


def test_single_frozen_lora_and_compact_zero_drop_match_peft() -> None:
    torch.manual_seed(7)

    class _DummyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 24, bias=False, dtype=torch.bfloat16)

    blk_ref = _DummyBlock()
    blk_ref.proj.weight.requires_grad_(False)
    lora_blk = get_peft_model(blk_ref, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["proj"])).to(
        torch.bfloat16
    )
    proj = lora_blk.base_model.model.proj

    x_ref = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    up = torch.randn(16, 24, dtype=torch.bfloat16)

    y_ref = proj(x_ref)
    (y_ref * up).sum().backward()
    dx_ref = x_ref.grad.detach().clone()
    da_ref = proj.lora_A["default"].weight.grad.detach().clone()
    db_ref = proj.lora_B["default"].weight.grad.detach().clone()
    proj.zero_grad(set_to_none=True)

    y_got = _lora_linear(proj, x_got)
    (y_got * up).sum().backward()
    assert torch.allclose(y_got, y_ref, rtol=1e-2, atol=2e-2)
    assert torch.allclose(x_got.grad, dx_ref, rtol=2e-2, atol=4e-2)
    assert torch.allclose(proj.lora_A["default"].weight.grad, da_ref, rtol=2e-2, atol=4e-2)
    assert torch.allclose(proj.lora_B["default"].weight.grad, db_ref, rtol=2e-2, atol=4e-2)
    proj.zero_grad(set_to_none=True)

    # Compact path around act_fn(a, b) -> proj
    a_ref = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    b_ref = torch.randn(16, 32, dtype=torch.bfloat16, requires_grad=True)
    a_got = a_ref.detach().clone().requires_grad_(True)
    b_got = b_ref.detach().clone().requires_grad_(True)
    yc_ref = proj(muse_sigmoid_mul(a_ref, b_ref))
    (yc_ref * up).sum().backward()
    da_in_ref, db_in_ref = a_ref.grad.detach().clone(), b_ref.grad.detach().clone()
    dla_ref = proj.lora_A["default"].weight.grad.detach().clone()
    dlb_ref = proj.lora_B["default"].weight.grad.detach().clone()
    proj.zero_grad(set_to_none=True)

    yc_got = _run_compact_fused_proj(muse_sigmoid_mul, a_got, b_got, proj)
    (yc_got * up).sum().backward()
    assert torch.allclose(yc_got, yc_ref, rtol=1e-2, atol=2e-2)
    assert torch.allclose(a_got.grad, da_in_ref, rtol=2e-2, atol=4e-2)
    assert torch.allclose(b_got.grad, db_in_ref, rtol=2e-2, atol=4e-2)
    assert torch.allclose(proj.lora_A["default"].weight.grad, dla_ref, rtol=2e-2, atol=4e-2)
    assert torch.allclose(proj.lora_B["default"].weight.grad, dlb_ref, rtol=2e-2, atol=4e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
