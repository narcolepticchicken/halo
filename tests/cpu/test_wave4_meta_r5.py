#!/usr/bin/env python
"""CPU parity for shared Muse FP8 storage, adapter gradients and compact dropout replay."""

import weakref
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from halo.callbacks import gradient_checkpointing_plan as planning
from halo.kernels import lora_dropout
from halo.kernels.centered_rms_norm import muse_silu_mul
from halo.kernels.lora_dropout import CompactLoRAAFunction
from halo.kernels.muse_attention import muse_sigmoid_mul
from halo.kernels.muse_fp8 import (
    MuseFP8Linear,
    MuseFP8Workspace,
    pack_muse_fp8_group,
    quantize_muse_rows,
    retain_muse_fp8_transposes,
)
from halo.models.families.muse_glimmer import _lora_group_linear, apply_muse_fp8_backbone
from halo.models.gradient_checkpointing_plan import (
    SAC_NO_CHECKPOINT,
    LayerProfile,
    PlanContext,
    StepMemory,
    plan_layers,
)
from tests.cpu.models.test_wave4_muse_fp8 import _tiny_muse


class _Calls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[func] += 1
        return func(*args, **(kwargs or {}))


def _round_rows(x):
    scale = (x.float().abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-12)
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float(), scale


@torch.no_grad()
def test_row_scratch_is_aligned_disjoint_and_bounded_across_tail_shapes():
    torch.manual_seed(23)
    workspace = MuseFP8Workspace(torch.device("cpu"), 1024, 32)
    storage = workspace.scratch.untyped_storage().data_ptr()
    prefix = 137
    workspace.scratch.view(torch.uint8).fill_(57)
    for rows in (11, 11, 1, 37, 0, 5):
        values = torch.randn(rows, 29, dtype=torch.bfloat16)
        fold = torch.rand(1, 29)
        parts = values.split((13, 9, 7), dim=1)
        q, scales = quantize_muse_rows(parts, fold, workspace=workspace, reserved=prefix)
        expected, expected_scales = _round_rows(values.float() * fold)
        assert torch.equal(q.float(), expected) and torch.equal(scales, expected_scales)
        assert torch.all(workspace.scratch[:prefix].view(torch.uint8) == 57)
        if rows:
            q_start = (prefix + 15) // 16 * 16
            scale_start = (q_start + q.nbytes + 15) // 16 * 16
            fits = scale_start + scales.nbytes <= workspace.scratch.nbytes
            assert (q.untyped_storage().data_ptr() == storage) == fits
            assert (scales.untyped_storage().data_ptr() == storage) == fits
            if fits:
                assert q.data_ptr() % 16 == scales.data_ptr() % 16 == 0
                assert storage + prefix <= q.data_ptr() < q.data_ptr() + q.nbytes <= scales.data_ptr()
                assert scales.data_ptr() + scales.nbytes <= storage + workspace.scratch.nbytes
    owned, owned_scales = quantize_muse_rows(parts, fold)
    workspace.scratch.zero_()
    assert torch.equal(owned.float(), expected) and torch.equal(owned_scales, expected_scales)
    with pytest.raises(ValueError, match="nonnegative"):
        quantize_muse_rows(parts, fold, workspace=workspace, reserved=-1)
    with pytest.raises(ValueError, match="input device"):
        quantize_muse_rows((values.to("meta"),), workspace=workspace)


def test_transposes_refresh_after_alias_writes_and_release_storage():
    torch.manual_seed(11)
    group = nn.ModuleList([nn.Linear(32, n, dtype=torch.bfloat16, bias=False) for n in (32, 16)])
    group.requires_grad_(False)
    workspace = MuseFP8Workspace(torch.device("cpu"), sum(p.numel() for p in group.parameters()), 32)
    slab = pack_muse_fp8_group(tuple(group), workspace)
    budget = slab.weight.nbytes
    assert retain_muse_fp8_transposes(group, budget - 1) is None
    assert workspace.transpose(slab.weight).data_ptr() == workspace.scratch.data_ptr()
    assert retain_muse_fp8_transposes(group, budget) is workspace
    cached = workspace.transpose(slab.weight)
    assert cached.data_ptr() != workspace.scratch.data_ptr()
    assert torch.equal(cached.view(torch.uint8), slab.weight.view(torch.uint8).t())
    with _Calls() as calls:
        assert workspace.transpose(slab.weight).data_ptr() == cached.data_ptr()
    assert not calls.counts[torch.ops.aten.copy_.default]
    group[1].weight.zero_()
    updated = workspace.transpose(slab.weight)
    assert torch.equal(updated.view(torch.uint8), slab.weight.view(torch.uint8).t())
    assert not torch.count_nonzero(updated[:, -16:].float())
    ref = weakref.ref(updated)
    del cached, updated
    workspace.clear_transposes()
    assert ref() is None
    assert workspace.transpose(slab.weight).data_ptr() == workspace.scratch.data_ptr()


def test_partial_cache_allocation_failure_returns_every_slab_to_scratch(monkeypatch):
    group = nn.ModuleList([nn.Linear(32, n, dtype=torch.bfloat16, bias=False) for n in (16, 32)])
    group.requires_grad_(False)
    workspace = MuseFP8Workspace(torch.device("cpu"), max(p.numel() for p in group.parameters()), 32)
    slabs = [pack_muse_fp8_group((m,), workspace) for m in group]
    new_empty = torch.Tensor.new_empty
    copies = []

    def fail_second(weight, *args, **kwargs):
        if weight is slabs[1].weight:
            raise torch.OutOfMemoryError("simulated allocator failure")
        copy = new_empty(weight, *args, **kwargs)
        copies.append(weakref.ref(copy))
        return copy

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "new_empty", fail_second)
        assert retain_muse_fp8_transposes(group, sum(s.weight.nbytes for s in slabs)) is None
    assert len(copies) == 1 and copies[0]() is None
    for slab in slabs:
        wt, reserved = workspace.transpose_for_grad(slab.weight)
        assert wt.data_ptr() == workspace.scratch.data_ptr() and reserved == wt.nbytes
        assert torch.equal(wt.view(torch.uint8), slab.weight.view(torch.uint8).t())


@pytest.mark.parametrize("cached", [False, True])
def test_interleaved_frozen_projections_match_explicit_fp8_forward_and_dx(cached):
    torch.manual_seed(8)
    model = nn.Sequential(
        nn.Linear(64, 48, bias=False, dtype=torch.bfloat16),
        nn.Linear(48, 16, bias=False, dtype=torch.bfloat16),
    ).requires_grad_(False)
    weights = [_round_rows(m.weight) for m in model]
    workspace = MuseFP8Workspace(torch.device("cpu"), max(m.weight.numel() for m in model), 64)
    for m in model:
        pack_muse_fp8_group((m,), workspace)
    if cached:
        assert retain_muse_fp8_transposes(model, sum(m.weight.nbytes for m in model)) is workspace
    for rows in (5, 70, 3):
        x = torch.randn(rows, 64, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(rows, 16, dtype=torch.bfloat16)
        expected = x.detach()
        for w, sw in weights:
            q, sx = _round_rows(expected)
            expected = ((q @ w.t()) * sx * sw.t()).bfloat16()
        dx = dy
        for w, sw in reversed(weights):
            g, sg = _round_rows(dx.float() * sw.t())
            dx = ((g @ w) * sg).bfloat16()
        actual = model(x)
        # A second outstanding forward must not overwrite anything saved for the first backward.
        model(x.detach().flip(0))
        actual.backward(dy)
        assert torch.equal(actual, expected) and torch.equal(x.grad, dx)


@pytest.mark.parametrize("activation", [muse_silu_mul, muse_sigmoid_mul])
@pytest.mark.parametrize("p", [0.0, 0.05, 0.3, 1.0])
def test_compact_lora_keeps_only_packed_mask_and_replays_no_rng(activation, p):
    torch.manual_seed(19)
    left, right = torch.randn(3, 5, 46, dtype=torch.bfloat16).chunk(2, -1)
    weight = torch.randn(7, left.size(-1), dtype=torch.bfloat16, requires_grad=True)
    inputs = (left.requires_grad_(), right.requires_grad_(), weight)
    dbase = torch.randn_like(left)
    dh = torch.randn(left.shape[0] * left.shape[1], weight.size(0), dtype=weight.dtype)
    torch.manual_seed(193)
    clean = F.silu(left) * right if activation is muse_silu_mul else left * torch.sigmoid(right)
    x = clean.flatten(0, 1)
    dropped = torch.ops.aten.native_dropout.default(x, p, True)[0] if p else x
    ref = F.linear(dropped, weight)
    expected = torch.autograd.grad((ref, clean), inputs, (dh, dbase))
    expected_rng = torch.random.get_rng_state()

    torch.manual_seed(193)
    act = activation(left, right)
    saved = []

    def record(t):
        saved.append((t.data_ptr(), t.nbytes, t.dtype))
        return t

    with _Calls() as calls:
        with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
            out = CompactLoRAAFunction.apply(act.flatten(0, 1), weight, p, activation, left, right)
        grads = torch.autograd.grad((out, act), inputs, (dh, dbase))
    assert calls.counts[torch.ops.aten.native_dropout.default] == int(p > 0)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    assert torch.equal(out, ref)
    torch.testing.assert_close(grads, expected, rtol=0, atol=0)
    extra = [(size, dtype) for ptr, size, dtype in saved if ptr not in {t.data_ptr() for t in inputs}]
    assert extra == ([((act.numel() + 7) // 8, torch.uint8)] if p else [])


@pytest.mark.parametrize("probs", [(0.05, 0.3, 0.2), (0.0, 0.1, 1.0), (0.0, 0.0, 0.0)])
def test_retained_group_inputs_save_clean_tensor_only_for_unmasked_adapters(probs):
    torch.manual_seed(44)
    x = torch.randn(9, 17, dtype=torch.bfloat16, requires_grad=True)
    weights = [torch.randn(i, x.size(1), dtype=x.dtype, requires_grad=True) for i in (3, 7, 5)]
    grad = tuple(torch.randn(x.size(0), w.size(0), dtype=w.dtype) for w in weights)
    inputs = (x, *weights)
    torch.manual_seed(53)
    outputs, dw, plain = [], [], []
    dx = None
    # Match the existing BF16 reduction order. Autograd on three separate branches can sum in reverse.
    for p, w, dy in zip(probs, weights, grad, strict=True):
        y = F.linear(torch.ops.aten.native_dropout.default(x, p, True)[0] if p else x, w)
        outputs.append(y)
        dx_i, dw_i = torch.autograd.grad(y, (x, w), dy)
        dw.append(dw_i)
        if p:
            dx = dx_i if dx is None else dx + dx_i
        else:
            plain.append((dy, w))
    if plain:
        dy = torch.cat([g for g, _ in plain], dim=1)
        wa = torch.cat([w for _, w in plain])
        dx = dy @ wa if dx is None else torch.addmm(dx, dy, wa)
    rng = torch.get_rng_state()
    saved = []

    def record(t):
        saved.append(t.data_ptr())
        return t

    torch.manual_seed(53)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        actual = lora_dropout.shared_input_lora_group_a(x, probs, weights, True, retain_dropped=True)
    grads = torch.autograd.grad(actual, inputs, grad)
    assert (x.data_ptr() in saved) == (0.0 in probs)
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close((actual, grads), (tuple(outputs), (dx, *dw)), rtol=0, atol=0)


@pytest.mark.parametrize("scales,batched", [((2.0,) * 3, True), ((0.3,) * 3, False), ((0.5, 2.0, 1.0), False)])
def test_group_scaling_preserves_post_gemm_rounding_and_dropout(scales, batched):
    model = _tiny_muse(2)
    assert apply_muse_fp8_backbone(model, emulate=True)
    attn = plan_layers(model)[0].self_attn
    group = (attn.q_proj, attn.k_proj, attn.v_proj)
    slab = group[0].base_layer.slab
    x = torch.randn(13, slab.weight.shape[1], dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(13, slab.weight.shape[0], dtype=torch.bfloat16)
    q, sx = _round_rows(x.detach())
    y = ((q @ slab.weight.float().t()) * sx * slab.scale).bfloat16()
    g, sg = _round_rows(grad.float() * slab.scale)
    dx = ((g @ slab.weight.float()) * sg).bfloat16()
    expected = []
    dx_adapter = None
    torch.manual_seed(37)
    for mod, s, out, dy in zip(group, scales, y.split(slab.sizes, 1), grad.split(slab.sizes, 1), strict=True):
        mod.scaling["default"] = s
        a, b = mod.lora_A["default"].weight.detach(), mod.lora_B["default"].weight.detach()
        p = mod.lora_dropout["default"].p
        z, mask = torch.ops.aten.native_dropout.default(x.detach(), p, True)
        h = z @ a.t()
        out.addmm_(h, b.t(), alpha=s)
        dh = (dy @ b) * s
        expected.append((dh.t() @ z, (dy.t() @ h) * s))
        da = torch.ops.aten.native_dropout_backward.default(dh @ a, mask, 1 / (1 - p))
        dx_adapter = da if dx_adapter is None else dx_adapter + da
    rng = torch.random.get_rng_state()
    torch.manual_seed(37)
    with _Calls() as calls:
        actual = torch.cat(_lora_group_linear(group, x), dim=1)
        actual.backward(grad)
    assert calls.counts[torch.ops.aten._foreach_mul_.Scalar] == int(batched)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(actual, y) and torch.equal(x.grad, dx + dx_adapter)
    for mod, (da, db) in zip(group, expected, strict=True):
        assert torch.equal(mod.lora_A["default"].weight.grad, da)
        assert torch.equal(mod.lora_B["default"].weight.grad, db)


@pytest.mark.parametrize("event", ["pressure", "growth", "end", "allocator_rounding"])
def test_live_budget_prioritizes_activations_and_releases_transposes(monkeypatch, tmp_path, event):
    model = _tiny_muse(2)
    assert apply_muse_fp8_backbone(model, emulate=True)
    layers = plan_layers(model)
    ids = torch.arange(11).unsqueeze(0)
    params = [p for p in model.parameters() if p.requires_grad]
    slab = layers[0].mlp.gate_proj.base_layer.slab
    bases = [m for m in model.modules() if isinstance(m, MuseFP8Linear)]
    weights = sum(m.weight.nbytes for m in bases)
    grouped = [m for m in bases if len(m.slab.sizes) > 1]
    dropped = ids.numel() * sum(m.in_features for m in grouped) * torch.bfloat16.itemsize
    calls = []
    reconstruct = lora_dropout.reconstruct_dropout_input

    def counted(*args):
        calls.append(1)
        return reconstruct(*args)

    def step():
        calls.clear()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(311)
        loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
        loss.backward()
        return loss.detach(), torch.random.get_rng_state(), *(p.grad for p in params)

    monkeypatch.setattr(lora_dropout, "reconstruct_dropout_input", counted)
    reference = step()
    assert len(calls) == len(grouped)

    # Model a measured step with a known activation bill. Only the cache varies in the allocator reading.
    total = 16 * weights
    retained = weights * len(layers)
    cap = retained + weights + dropped
    charge = weights if event != "allocator_rounding" else weights + dropped + 1
    cached = None

    def retain(module, budget):
        nonlocal cached
        workspace = retain_muse_fp8_transposes(module, budget)
        if workspace is not None:
            cached = weakref.ref(workspace.transpose(slab.weight))
        return workspace

    monkeypatch.setattr(planning, "retain_muse_fp8_transposes", retain)
    monkeypatch.setattr(planning, "live_sac_budget_bytes", lambda *args, **kwargs: cap)
    reader = planning.MemoryReader(
        allocated=lambda: charge if cached is not None and cached() is not None else 0,
        peak=lambda: 0,
        reserved_peak=lambda: 0,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
        reserved=lambda: 0,
        free_total=lambda: (total, total),
    )
    context = PlanContext(
        num_layers=len(layers),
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
        adaptive_sac=True,
    )
    cb = planning.GradientCheckpointingPlanCallback(context, total_device_bytes=total, reader=reader)
    cb._probe = SimpleNamespace(
        close=lambda: StepMemory(0, 0, 0, 0, 0, 0, 0),
        layer_profiles=(LayerProfile(weights, 0, 1.0),) * len(layers),
        observed_tokens=ids.numel(),
        observed_seq_len=ids.size(1),
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    cb.on_step_end(args, state, None, model=model)
    try:
        assert cb.plan.layer_modes == (SAC_NO_CHECKPOINT,) * len(layers)
        torch.testing.assert_close(step(), reference, rtol=0, atol=0)
        assert cached is not None
        if event == "allocator_rounding":
            assert cached() is None and len(calls) == len(grouped)
            assert all(not layer.gradient_checkpointing for layer in layers)
            return
        assert cached() is not None and not calls
        if event == "pressure":
            cap -= 1
            torch.testing.assert_close(step(), reference, rtol=0, atol=0)
            assert cached() is not None and len(calls) == len(grouped)
            cap = retained
            torch.testing.assert_close(step(), reference, rtol=0, atol=0)
            assert cached() is None and all(not layer.gradient_checkpointing for layer in layers)
        elif event == "growth":
            model(input_ids=ids.repeat(1, 2), use_cache=False)
            assert cached() is None and all(layer.gradient_checkpointing for layer in layers)
        else:
            with torch.no_grad():
                model.eval()(input_ids=ids, use_cache=False)
            assert cached() is None
            model.train()
            torch.testing.assert_close(step(), reference, rtol=0, atol=0)
            assert cached() is not None and not calls
    finally:
        cb.on_train_end(args, state, None)
    assert cached() is None and not slab.workspace.retain_group_inputs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
