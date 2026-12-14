#!/usr/bin/env python
"""CPU checks for the single-copy Muse FP8 projections and checkpoint replay."""

import weakref
from collections import Counter
from itertools import count

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.callbacks.gradient_checkpointing_plan import MemoryReader, StepMemoryProbe
from halo.kernels.muse_fp8 import MuseFP8Linear, MuseFP8Slab, MuseFP8Workspace, quantize_muse_rows
from halo.models.families.muse_glimmer import (
    _lora_group_linear,
    _lora_linear,
    apply_muse_fp8_backbone,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    apply_sac_policy,
    local_attn_projections,
    local_mlp_projections,
    plan_layers,
)
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model


def _tiny_muse(layers: int = 4) -> nn.Module:
    torch.manual_seed(9)
    apply_muse_glimmer_patches()
    base = tiny_family_model(
        TINY_MUSE_GLIMMER_FAMILY,
        overrides={
            "hidden_size": 64,
            "intermediate_size": 192,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
        },
    )
    config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    model = get_peft_model(base, config).to(torch.bfloat16).train()
    for name, param in model.named_parameters():
        if ".lora_B." in name:
            nn.init.normal_(param, std=0.005)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _round_rows(x):
    scale = (x.float().abs().amax(1, keepdim=True) / 448.0).clamp_min(1e-12)
    rounded = (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return rounded.float(), scale


def _assert_parity(actual, expected):
    a, b = actual.detach().float().flatten(), expected.detach().float().flatten()
    assert F.cosine_similarity(a, b, dim=0).item() > 0.999
    assert ((a - b).norm() / b.norm()).item() < 1.5e-2


def test_release_shape_scaled_mm_contract_on_meta():
    """Exercise PyTorch's real scaled_mm shape and layout checks without allocating a decoder."""
    device = torch.device("meta")
    workspace = MuseFP8Workspace(device, 39936 * 6656, 19968)
    rows = 8192
    for sizes, k in (((19968, 19968), 6656), ((6656,), 19968), ((4096, 256, 256), 6656), ((6656,), 4096)):
        weight = torch.empty((sum(sizes), k), dtype=torch.float8_e4m3fn, device=device)
        scale = torch.empty((1, sum(sizes)), dtype=torch.float32, device=device)
        slab = MuseFP8Slab(weight, scale, sizes, workspace)
        x = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
        y = slab.project(x)
        assert y.shape == (rows, sum(sizes)) and y.dtype == torch.bfloat16
        dx = slab.input_grad(y.split(sizes, 1))
        assert dx.shape == x.shape and dx.dtype == x.dtype
        assert workspace.transpose(weight).t().stride() == (1, sum(sizes))


def test_split_quantization_and_scratch_transpose():
    model = _tiny_muse()
    apply_muse_fp8_backbone(model, emulate=True)
    layer = plan_layers(model)[0]
    slabs = [p.base_layer.slab for p in (layer.mlp.gate_proj, layer.mlp.down_proj, layer.self_attn.q_proj)]
    workspace = slabs[0].workspace
    assert workspace.scratch.numel() == max(s.weight.numel() for s in slabs)
    ptr = workspace.scratch.data_ptr()
    for slab in slabs:
        transposed = workspace.transpose(slab.weight)
        assert transposed.is_contiguous() and transposed.data_ptr() == ptr
        assert torch.equal(transposed.view(torch.uint8), slab.weight.view(torch.uint8).t())
        g = torch.randn(7, slab.weight.size(0), dtype=torch.bfloat16)
        g[0].zero_()
        g[1].fill_(1e-14)
        q, sg = quantize_muse_rows(g.split(slab.sizes, 1), slab.scale)
        ref, scale = _round_rows(g.float() * slab.scale)
        assert q.is_contiguous() and q.dtype == torch.float8_e4m3fn
        assert sg.is_contiguous() and sg.shape == (7, 1)
        assert torch.equal(q.float(), ref) and torch.equal(sg, scale)
        assert sg[0, 0] == 1e-12


@pytest.mark.parametrize("group", ["gate_up", "qkv", "down", "o"])
def test_fp8_math_and_exact_native_dropout_lora_grads(group):
    model = _tiny_muse()
    layer = plan_layers(model)[0]
    mlp, attn = layer.mlp, layer.self_attn
    projs = {
        "gate_up": (mlp.gate_proj, mlp.up_proj),
        "qkv": (attn.q_proj, attn.k_proj, attn.v_proj),
        "down": (mlp.down_proj,),
        "o": (attn.o_proj,),
    }[group]
    w = torch.cat([p.base_layer.weight for p in projs])
    w8, sw = _round_rows(w)
    x = torch.randn(17, w.size(1), dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(17, w.size(0), dtype=torch.bfloat16)
    apply_muse_fp8_backbone(model, emulate=True)
    slab = projs[0].base_layer.slab
    assert torch.equal(slab.weight.float(), w8) and torch.equal(slab.scale, sw.t())

    # Dequantize before the reference matmul, independently of the implementation's epilogue.
    x8, sx = _round_rows(x.detach())
    expected = ((x8 * sx) @ (w8 * sw).t()).bfloat16()
    g8, sg = _round_rows(dy.float() * sw.t())
    expected_dx = ((g8 * sg) @ w8).bfloat16()
    expected_grads = []
    torch.manual_seed(1234)
    for proj, y, g in zip(projs, expected.split(slab.sizes, 1), dy.split(slab.sizes, 1), strict=True):
        a, b = proj.lora_A["default"].weight.detach(), proj.lora_B["default"].weight.detach()
        dropped, mask = torch.ops.aten.native_dropout.default(x.detach(), 0.05, True)
        h = dropped @ a.t()
        y.addmm_(h, b.t(), alpha=2.0)
        dh = (g @ b) * 2.0
        expected_dx += torch.ops.aten.native_dropout_backward.default(dh @ a, mask, 1 / 0.95)
        expected_grads.append((dh.t() @ dropped, (g.t() @ h) * 2.0))
    rng = torch.get_rng_state()
    torch.manual_seed(1234)
    outs = _lora_group_linear(projs, x) if len(projs) > 1 else [_lora_linear(projs[0], x)]
    assert len({out.untyped_storage().data_ptr() for out in outs}) == 1
    actual = torch.cat(outs, dim=1)
    actual.backward(dy)
    assert torch.equal(torch.get_rng_state(), rng)
    _assert_parity(actual, expected)
    _assert_parity(x.grad, expected_dx)
    for proj, (da, db) in zip(projs, expected_grads, strict=True):
        torch.testing.assert_close(proj.lora_A["default"].weight.grad, da, rtol=0, atol=0)
        torch.testing.assert_close(proj.lora_B["default"].weight.grad, db, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("disabled", "packed_per_layer"),
    [(None, 7), ("HALO_MUSE_FP8_BACKBONE", 0), ("HALO_MUSE_FP8_MLP", 4), ("HALO_MUSE_FP8_ATTN", 3)],
)
def test_pack_once_and_preserve_peft_parameters(monkeypatch, disabled, packed_per_layer):
    if disabled:
        monkeypatch.setenv(disabled, "0")
    model = _tiny_muse()
    layers = plan_layers(model)
    original = dict(model.named_parameters())
    storages = {
        name: weakref.ref(p.untyped_storage()) for name, p in original.items() if name.endswith(".base_layer.weight")
    }
    rng = torch.get_rng_state()
    assert apply_muse_fp8_backbone(model) == 0
    assert all(p.dtype == torch.bfloat16 for p in original.values())
    assert apply_muse_fp8_backbone(model, emulate=True) == packed_per_layer * len(layers)
    assert apply_muse_fp8_backbone(model, emulate=True) == 0
    assert torch.equal(torch.get_rng_state(), rng)
    assert {name: id(p) for name, p in model.named_parameters()} == {name: id(p) for name, p in original.items()}
    assert sum(ref() is None for ref in storages.values()) == packed_per_layer * len(layers)
    packed = [m for m in model.modules() if isinstance(m, MuseFP8Linear)]
    assert len(packed) == packed_per_layer * len(layers)
    assert len({id(m.slab.workspace) for m in packed}) == int(bool(packed))
    assert model.get_base_model().lm_head.weight.dtype == torch.bfloat16
    for layer in layers:
        mlp, attn = layer.mlp, layer.self_attn
        assert attn.gate_proj.weight.dtype == torch.bfloat16
        groups = (
            ((mlp.gate_proj, mlp.up_proj), packed_per_layer in (3, 7)),
            ((mlp.down_proj,), packed_per_layer in (3, 7)),
            ((attn.q_proj, attn.k_proj, attn.v_proj), packed_per_layer in (4, 7)),
            ((attn.o_proj,), packed_per_layer in (4, 7)),
        )
        for group, enabled in groups:
            bases = [proj.base_layer for proj in group]
            if not enabled:
                assert all(base.weight.dtype == torch.bfloat16 for base in bases)
                continue
            slab = bases[0].slab
            assert slab.sizes == tuple(base.out_features for base in bases)
            assert slab.weight.shape == (sum(slab.sizes), bases[0].in_features)
            assert slab.weight.dtype == torch.float8_e4m3fn and slab.weight.is_contiguous()
            assert slab.scale.shape == (1, sum(slab.sizes))
            assert slab.scale.dtype == torch.float32 and slab.scale.is_contiguous()
            for base, view in zip(bases, slab.weight.split(slab.sizes), strict=True):
                assert base.slab is slab and not base.weight.requires_grad
                assert base.weight.data_ptr() == view.data_ptr()
                assert base.weight.shape == view.shape


@pytest.mark.parametrize("invalid", ["trainable", "bias"])
def test_ineligible_last_projection_leaves_every_bf16_weight_intact(invalid):
    model = _tiny_muse()
    last = plan_layers(model)[-1].self_attn.o_proj.base_layer
    if invalid == "trainable":
        last.weight.requires_grad_(True)
    else:
        last.bias = nn.Parameter(last.weight.new_zeros(last.out_features), requires_grad=False)
    storage = {name: p.data_ptr() for name, p in model.named_parameters()}
    assert apply_muse_fp8_backbone(model, emulate=True) == 0
    assert all(p.data_ptr() == storage[name] and p.dtype == torch.bfloat16 for name, p in model.named_parameters())


def _tiny_losses(packed):
    model = _tiny_muse()
    if packed:
        assert apply_muse_fp8_backbone(model, emulate=True) == 4 * 7
    apply_sac_policy(model, [SAC_NO_CHECKPOINT] * 4)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    losses = []
    torch.manual_seed(42)
    for step in range(6):
        ids = torch.arange(32).view(2, 16) + step
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
        losses.append(loss.detach().float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    return torch.stack(losses)


def test_tiny_bf16_vs_emulated_loss_drift():
    """A rounding smoke test on synthetic tokens. The release model requires its own paired measurements."""
    bf16 = _tiny_losses(False)
    fp8 = _tiny_losses(True)
    torch.testing.assert_close(fp8[0], bf16[0], rtol=0.005, atol=0)
    torch.testing.assert_close(fp8[1:].mean(), bf16[1:].mean(), rtol=0.005, atol=0)


def test_all_sac_modes_replay_the_same_728_gradients_and_step_every_adapter(monkeypatch):
    model = _tiny_muse(52)
    assert apply_muse_fp8_backbone(model, emulate=True) == 52 * 7
    layers = plan_layers(model)
    adapters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert len(adapters) == 728
    assert all(".lora_A." in n or ".lora_B." in n for n in adapters)
    ids = torch.arange(8).unsqueeze(0)
    calls = Counter()
    project = MuseFP8Slab.project

    def counted(slab, *args, **kwargs):
        calls[id(slab)] += 1
        return project(slab, *args, **kwargs)

    monkeypatch.setattr(MuseFP8Slab, "project", counted)
    reference = None
    # Expected forward GEMMs per slab, in QKV, O, GateUp, Down order.
    for mode, compact, runs in (
        (SAC_FULL_CHECKPOINT, False, (2, 2, 2, 2)),
        (SAC_SELECTIVE_DOWN_PROJ, False, (2, 2, 2, 1)),
        (SAC_NO_CHECKPOINT, False, (1, 1, 1, 1)),
        (SAC_NO_CHECKPOINT, True, (1, 1, 1, 1)),
        (SAC_SELECTIVE_MLP, False, (2, 2, 1, 1)),
        (SAC_SELECTIVE_ALL_PROJ, False, (1, 1, 1, 1)),
    ):
        calls.clear()
        apply_sac_policy(model, [mode] * len(layers), compact_layers=[compact] * len(layers))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
        loss.backward()
        for layer in layers:
            attn, mlp = layer.self_attn, layer.mlp
            groups = (attn.q_proj, attn.o_proj, mlp.gate_proj, mlp.down_proj)
            assert tuple(calls[id(proj.base_layer.slab)] for proj in groups) == runs, (mode, compact)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert all(p.grad is not None for p in adapters.values())
        actual = (loss.detach(), torch.get_rng_state(), *(p.grad for p in adapters.values()))
        if reference is None:
            reference = actual
        else:
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    before = {name: p.detach().clone() for name, p in adapters.items()}
    optimizer = torch.optim.AdamW(adapters.values(), lr=0.01, weight_decay=0.0)
    optimizer.step()
    assert len(optimizer.state) == 728
    for name, param in adapters.items():
        assert torch.isfinite(param).all() and not torch.equal(param, before[name]), name


def test_probe_prices_bf16_outputs_once_per_slab_and_microbatch():
    model = _tiny_muse()
    assert apply_muse_fp8_backbone(model, emulate=True) == 4 * 7
    peak = 1024
    reader = MemoryReader(lambda: 0, lambda: peak, lambda: peak, lambda: None, lambda: 0)
    probe = StepMemoryProbe(model, reader, collect_layer_profiles=True, timer_ms=count().__next__)
    ids = torch.arange(8).unsqueeze(0)
    try:
        for batch in (ids, ids, ids[:, :4]):
            model(input_ids=batch, labels=batch, skip_logits=True, use_cache=False).loss.backward()
        # The embedding gradient arrives after every higher layer has released its activations.
        peak = 2048
        probe.mark_backward_end()
    finally:
        reading = probe.close()
    assert reading.backward_peak == 1024 and reading.peak == 2048
    assert probe.observed_tokens == probe.observed_seq_len == ids.numel()
    row_bytes = ids.numel() * torch.bfloat16.itemsize
    for layer, profile in zip(plan_layers(model), probe.layer_profiles, strict=True):
        gate, up, down = local_mlp_projections(layer)
        q, k, v, attn_gate, o = local_attn_projections(layer)
        assert profile.selective_bytes == row_bytes * down.out_features
        assert profile.mlp_bytes == profile.selective_bytes + row_bytes * (gate.out_features + up.out_features)
        assert profile.all_proj_bytes == profile.mlp_bytes + row_bytes * sum(
            p.out_features for p in (q, k, v, attn_gate, o)
        )
        assert profile.compact_saved_bytes == row_bytes * (down.in_features + o.in_features)
        assert 0 < profile.selective_saved_ms < profile.mlp_saved_ms < profile.all_proj_saved_ms <= profile.replay_ms


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
