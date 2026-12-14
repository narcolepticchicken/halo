#!/usr/bin/env python
"""Muse FP8 gated projections, grouped backward, and adaptive transpose storage on CPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from halo.callbacks import gradient_checkpointing_plan as planning
from halo.kernels.centered_rms_norm import muse_silu_mul
from halo.kernels.lora_dropout import shared_input_lora_group_a
from halo.kernels.muse_attention import muse_sigmoid_mul
from halo.kernels.muse_fp8 import (
    MuseFP8Slab,
    MuseFP8Workspace,
    pack_muse_fp8_group,
    quantize_muse_rows,
    retain_muse_fp8_transposes,
)
from halo.kernels.muse_head_ce import muse_frozen_head_ce_sum
from halo.model_loading.tokenizer_setup import grow_vocabulary
from halo.models.families import muse_glimmer
from halo.models.gradient_checkpointing_plan import (
    DENSE_ADAPTIVE_FRAG_MIN_FRACTION,
    SAC_NO_CHECKPOINT,
    LayerProfile,
    PlanContext,
    StepMemory,
    apply_sac_policy,
    plan_layers,
)
from scripts.training.sft import _muse_fp8_options
from tests.cpu.models.test_wave4_muse_fp8 import _tiny_muse


def _round_rows(x):
    limit = torch.finfo(torch.float8_e4m3fn).max
    maximum = x.float().abs().amax(dim=1, keepdim=True)
    scale = (maximum / limit).clamp_min(1e-12).masked_fill(~maximum.isfinite(), torch.nan)
    return (x.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).float(), scale


def test_native_sft_defaults_and_vocabulary_guard(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_FP8_HEAD", raising=False)
    monkeypatch.delenv("HALO_MUSE_FP8_GATE", raising=False)
    with FakeTensorMode():
        native = nn.Module()
        native.weight = nn.Parameter(torch.empty(48, 32, device="cuda", dtype=torch.bfloat16), requires_grad=False)
        assert _muse_fp8_options(native) == {"pack_head": True, "pack_gate": True}
        monkeypatch.setenv("HALO_MUSE_FP8_HEAD", "0")
        assert _muse_fp8_options(native) == {"pack_head": False, "pack_gate": True}
    model = _tiny_muse(2)
    base = model.get_base_model()
    monkeypatch.setenv("HALO_MUSE_FP8_HEAD", "1")
    assert _muse_fp8_options(model)["pack_head"]
    grow_vocabulary(base, base.lm_head.out_features + 16, mean_resizing=False)
    assert not _muse_fp8_options(model)["pack_head"]


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("1", True), ("off", False)])
def test_scaled_mm_policy_is_bound_to_workspace_for_both_directions(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("HALO_MUSE_FP8_FAST_ACCUM", raising=False)
    else:
        monkeypatch.setenv("HALO_MUSE_FP8_FAST_ACCUM", value)
    device = torch.device("meta")
    workspace = MuseFP8Workspace(device, 48 * 32, 32)
    monkeypatch.setenv("HALO_MUSE_FP8_FAST_ACCUM", "0" if expected else "1")
    mm = torch._scaled_mm
    calls = []

    def record(a, b, **kwargs):
        calls.append((a.shape, b.shape, kwargs["use_fast_accum"], kwargs["out_dtype"]))
        return mm(a, b, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", record)
    for tail in (0, 1):
        weight = torch.empty(48, 32, dtype=torch.float8_e4m3fn, device=device)
        slab = MuseFP8Slab(weight, torch.empty(1, 48, device=device), (48,), workspace, tail)
        x = torch.empty(7, 32, dtype=torch.bfloat16, device=device)
        y = slab.project(x)
        assert slab.input_grad((y,)).shape == x.shape
    assert (
        calls
        == [
            ((7, 32), (32, 48), expected, torch.bfloat16),
            ((7, 48), (48, 32), expected, torch.bfloat16),
        ]
        * 2
    )


def test_ce_reuses_owned_storage_only_within_budget_and_refreshes_aliases(monkeypatch):
    torch.manual_seed(82)
    head = nn.Linear(32, 160, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    other = nn.Linear(32, 48, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    model = nn.ModuleList([other, head])
    ws = MuseFP8Workspace(torch.device("cpu"), other.weight.numel(), 32)
    decoder = pack_muse_fp8_group((other,), ws)
    slab = pack_muse_fp8_group((head,), ws, unadapted_tail=1)
    budget = head.weight.nbytes
    owned = ws.owned_transpose
    temporaries = []

    def allocate(weight):
        temporaries.append(weight.nbytes)
        return owned(weight)

    monkeypatch.setattr(ws, "owned_transpose", allocate)
    x = torch.randn(11, 32, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.arange(11)
    labels[1::4] = -100

    def loss_and_grad():
        loss, pred = muse_frozen_head_ce_sum(head, x, labels, output_multiplier=0.5, softcap=3.0, chunk_rows=4)
        ws.scratch.zero_()
        return loss.detach(), pred, torch.autograd.grad(loss, x)[0]

    expected = loss_and_grad()
    assert temporaries == [budget]
    assert retain_muse_fp8_transposes(model, budget) is ws
    cached = ws.retained_transpose(slab.weight)
    assert cached is not None and ws.retained_bytes == budget
    assert ws.retained_transpose(decoder.weight) is None
    for limit in (budget, budget + other.weight.nbytes, budget):
        assert retain_muse_fp8_transposes(model, limit) is ws
        assert ws.retained_bytes == limit and ws.retained_transpose(slab.weight) is cached
        torch.testing.assert_close(loss_and_grad(), expected, rtol=0, atol=0)
    head.weight[:16].zero_()
    updated = loss_and_grad()
    assert torch.equal(cached.float(), slab.weight.t().float())
    assert not torch.equal(updated[-1], expected[-1])
    assert temporaries == [budget]
    assert retain_muse_fp8_transposes(model, 0) is None and ws.retained_bytes == 0
    torch.testing.assert_close(loss_and_grad(), updated, rtol=0, atol=0)
    assert temporaries == [budget, budget]


@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("p", [0.0, 0.05, 1.0])
@pytest.mark.parametrize("compact", [True, False])
def test_gated_projection_matches_native_lora_and_staged_fp8(silu, p, compact):
    model = _tiny_muse(2)
    layer = plan_layers(model)[0]
    proj = layer.mlp.down_proj if silu else layer.self_attn.o_proj
    activation = muse_silu_mul if silu else muse_sigmoid_mul
    weight = proj.base_layer.weight.detach().clone()
    proj.lora_dropout["default"].p = p
    assert muse_glimmer.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    proj._halo_compact_mode2 = compact
    wa, wb = proj.lora_A["default"].weight, proj.lora_B["default"].weight
    scaling = proj.scaling["default"]
    width = weight.size(1)
    left, right = torch.randn(3, 5, 2 * width, dtype=weight.dtype).chunk(2, -1)
    inputs = (left.requires_grad_(), right.requires_grad_(), wa, wb)
    grad = torch.randn(15, weight.size(0) + 3, dtype=weight.dtype)[:, 1:-2]
    act = (F.silu(left) * right if silu else left * right.sigmoid()).flatten(0, 1)
    act8, sx = _round_rows(act.detach())
    w8, sw = _round_rows(weight)
    base = ((act8 @ w8.t()) * sx * sw.t()).bfloat16()
    g8, sg = _round_rows(grad.float() * sw.t())
    dx = ((g8 @ w8) * sg).bfloat16()
    torch.manual_seed(821)
    dropped = torch.ops.aten.native_dropout.default(act, p, True)[0] if p else act
    expected = torch.addmm(base, dropped @ wa.t(), wb.t(), alpha=scaling)
    expected_grads = torch.autograd.grad((expected, act), inputs, (grad, dx))
    rng = torch.get_rng_state()
    saved = []

    def record(t):
        saved.append((t.untyped_storage().data_ptr(), t.shape, t.dtype))
        return t

    torch.manual_seed(821)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = muse_glimmer._gated_projection(activation, left, right, proj)
    proj.base_layer.slab.workspace.scratch.zero_()
    actual_grads = torch.autograd.grad(out, inputs, grad.view_as(out))
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(out.flatten(0, 1), expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
    # Compact dA must reuse the product operands, never a borrowed FP8 row or a wide dropped copy.
    new = [(shape, dtype) for ptr, shape, dtype in saved if ptr != left.untyped_storage().data_ptr()]
    assert all(dtype != torch.float8_e4m3fn for _, dtype in new)
    assert new.count((act.shape, act.dtype)) == int(not compact)
    assert [shape.numel() for shape, dtype in new if dtype == torch.uint8] == ([(act.numel() + 7) // 8] if p else [])


@pytest.mark.parametrize("silu", [False, True])
def test_gated_projection_keeps_round_points_and_nonfinite_rows(silu):
    torch.manual_seed(82)
    base = nn.Linear(80, 48, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    ws = MuseFP8Workspace(torch.device("cpu"), base.weight.numel(), base.in_features)
    slab = pack_muse_fp8_group((base,), ws)
    left, right = torch.randn(9, 160, dtype=torch.bfloat16).chunk(2, 1)
    left[0].zero_()
    left[1, -1] = torch.nan
    right[2, 0] = torch.inf if silu else torch.nan
    with torch.no_grad():
        act, out = slab.project_gated(left, right, silu)
        reference = F.silu(left) * right if silu else left * right.sigmoid()
        torch.testing.assert_close(act, reference, rtol=0, atol=0, equal_nan=True)
        assert out[0].count_nonzero() == 0 and out[1:3].isnan().all()
        torch.testing.assert_close(out, slab.project(reference), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(("scale", "batched"), [(1.0, False), (2.0, True), (0.3, False)])
@pytest.mark.parametrize("silu", [True, False])
def test_partial_gate_backward_scales_after_gemm_and_preserves_inputs(monkeypatch, silu, scale, batched):
    model = _tiny_muse(2)
    assert muse_glimmer.apply_muse_fp8_backbone(model, emulate=True)
    layer = plan_layers(model)[0]
    proj = layer.mlp.down_proj if silu else layer.self_attn.o_proj
    activation = muse_silu_mul if silu else muse_sigmoid_mul
    proj.scaling["default"] = scale
    proj._halo_compact_mode2 = True
    wa, wb = proj.lora_A["default"].weight, proj.lora_B["default"].weight
    left, right = torch.randn(11, 2 * wa.size(1), dtype=wa.dtype).chunk(2, -1)
    left.requires_grad_(True)
    original = left.clone(), right.clone()
    grad = torch.randn(11, wb.size(0), dtype=wa.dtype)
    inputs = (left, wa, wb)
    torch.manual_seed(328)
    ref = muse_glimmer._lora_linear(proj, activation(left, right))
    expected = torch.autograd.grad(ref, inputs, grad)
    calls = []
    foreach = torch._foreach_mul_

    def record(tensors, scalar):
        calls.append((len(tensors), scalar))
        return foreach(tensors, scalar)

    monkeypatch.setattr(torch, "_foreach_mul_", record)
    torch.manual_seed(328)
    out = muse_glimmer._gated_projection(activation, left, right, proj)
    actual = torch.autograd.grad(out, inputs, grad)
    torch.testing.assert_close((out, actual), (ref, expected), rtol=0, atol=0)
    torch.testing.assert_close((left, right), original, rtol=0, atol=0)
    assert calls == ([(2, scale)] if batched else [])


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("retained", [False, True])
def test_batched_masked_backward_preserves_each_gradient_and_rng(monkeypatch, count, retained):
    torch.manual_seed(18)
    x = torch.randn(5, 64, dtype=torch.bfloat16, requires_grad=True)
    weights = tuple(torch.randn(7, 64, dtype=x.dtype, requires_grad=True) for _ in range(count))
    grads = torch.randn(5, 7 * count, dtype=x.dtype).chunk(count, 1)
    residual = torch.randn_like(x)
    p = 0.05
    torch.manual_seed(8)
    expected, dws, dx = [], [], None
    for w, grad in zip(weights, grads, strict=True):
        y = F.linear(torch.ops.aten.native_dropout.default(x, p, True)[0], w)
        term, dw = torch.autograd.grad(y, (x, w), grad)
        expected.append(y)
        dws.append(dw)
        dx = term if dx is None else dx + term
    rng = torch.get_rng_state()
    calls = []
    bmm = torch.bmm

    def record(a, b):
        calls.append((a.shape, b.shape))
        return bmm(a, b)

    monkeypatch.setattr(torch, "bmm", record)
    torch.manual_seed(8)
    outputs = shared_input_lora_group_a(x, (p,) * count, weights, True, retain_dropped=retained, return_input=True)
    actual = torch.autograd.grad(outputs, (x, *weights), (residual, *grads))
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(outputs[1:], tuple(expected), rtol=0, atol=0)
    torch.testing.assert_close(actual, (residual + dx, *dws), rtol=0, atol=0)
    assert calls == (
        []
        if retained
        else [
            ((count, 7, 5), (count, 5, 64)),
            ((count, 5, 7), (count, 7, 64)),
        ]
    )


def test_strided_group_gradients_reach_quantization_without_wide_copies(monkeypatch):
    model = _tiny_muse(2)
    assert muse_glimmer.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    attn = plan_layers(model)[0].self_attn
    adapters = (attn.q_proj, attn.k_proj, attn.v_proj)
    slab = attn.gate_proj.slab
    x = torch.randn(7, slab.weight.size(1), dtype=torch.bfloat16, requires_grad=True)
    raw = torch.randn(7, sum(slab.sizes) + 9, dtype=x.dtype)
    grad = raw[:, 3:-6]
    parts = grad.split(slab.sizes, 1)
    q, scale = quantize_muse_rows(parts, slab.scale)
    ref, sr = _round_rows(grad.float() * slab.scale)
    assert torch.equal(q.float(), ref) and torch.equal(scale, sr)
    seen = []
    input_grad = MuseFP8Slab.input_grad

    def record(self, grads):
        seen.extend((g.data_ptr(), g.stride()) for g in grads)
        return input_grad(self, grads)

    monkeypatch.setattr(MuseFP8Slab, "input_grad", record)
    outputs, (gate,) = muse_glimmer._lora_group_linear_with_extra_bases(adapters, x, (attn.gate_proj,))
    torch.autograd.backward((*outputs, gate), parts)
    assert seen == [(g.data_ptr(), g.stride()) for g in parts]
    assert x.grad.isfinite().all()


@pytest.mark.parametrize("pack_head", [False, True])
def test_equal_shape_peak_recovers_zero_slack_then_shrinks_and_invalidates(monkeypatch, tmp_path, pack_head):
    model = _tiny_muse(2)
    assert muse_glimmer.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=pack_head)
    layers = plan_layers(model)
    head = model.get_base_model().lm_head
    wide = layers[0].mlp.gate_proj.base_layer.slab
    down = layers[0].mlp.down_proj.base_layer.slab
    ws = wide.workspace
    ids = torch.arange(9).unsqueeze(0)
    head_bytes = head.weight.nbytes if pack_head else 0
    allowance = head_bytes + wide.weight.nbytes
    cap = 4 * allowance
    total = 2 * cap
    reserve = int(total * DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
    observed = cap - allowance
    monkeypatch.setattr(planning, "live_sac_budget_bytes", lambda *a, **kw: cap)
    monkeypatch.setattr(planning, "compute_sac_extra_budget", lambda *a, **kw: (cap, cap))
    reader = planning.MemoryReader(
        allocated=lambda: ws.retained_bytes,
        peak=lambda: observed + ws.retained_bytes,
        reserved_peak=lambda: total - reserve,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
        reserved=lambda: total - reserve,
        free_total=lambda: (reserve, total),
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
        layer_profiles=(LayerProfile(cap // len(layers), 0, 1.0, compact_saved_bytes=cap),) * len(layers),
        observed_tokens=ids.numel(),
        observed_seq_len=ids.size(1),
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)

    def step(tokens):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(81)
        loss = model(input_ids=tokens, labels=tokens, skip_logits=True, use_cache=False).loss
        loss.backward()
        state.global_step += 1
        cb.on_step_end(args, state, None, model=model)
        return loss.detach(), *(p.grad for p in model.parameters() if p.requires_grad)

    cb.on_step_end(args, state, None, model=model)
    try:
        assert cb.plan.layer_modes == (SAC_NO_CHECKPOINT,) * len(layers)
        assert all(layer.mlp.down_proj._halo_compact_mode2 for layer in layers)
        step(ids[:, :-2])
        expected = step(ids)
        assert ws.retained_bytes == 0
        torch.testing.assert_close(step(ids), expected, rtol=0, atol=0)
        assert ws.retained_bytes == allowance and not ws.retain_group_inputs
        assert ws.retained_transpose(wide.weight) is not None
        assert ws.retained_transpose(down.weight) is None
        if pack_head:
            assert ws.retained_transpose(head.slab.weight) is not None
        observed = cap - down.weight.nbytes
        step(ids)
        torch.testing.assert_close(step(ids), expected, rtol=0, atol=0)
        assert ws.retained_bytes == down.weight.nbytes and ws.retained_transpose(down.weight) is not None
        assert all(not layer.gradient_checkpointing for layer in layers)
        step(ids.repeat(1, 2))
        assert not ws.retained_bytes and all(layer.gradient_checkpointing for layer in layers)
    finally:
        cb.on_train_end(args, state, None)


def test_optimizer_steps_match_unfused_gates_with_changing_masks(monkeypatch):
    def run():
        model = _tiny_muse(2)
        assert muse_glimmer.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
        apply_sac_policy(model, [SAC_NO_CHECKPOINT] * 2, compact_layers=[True, False])
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=3e-4)
        losses, gradients = [], []
        torch.manual_seed(582)
        for n in (7, 13, 8):
            ids = torch.arange(n * 2).view(2, n)
            labels = ids.clone()
            labels[:, ::3] = -100
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, skip_logits=True, use_cache=False).loss
            loss.backward()
            losses.append(loss.detach())
            assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
            gradients.extend(p.grad for p in params)
            optimizer.step()
        return losses, gradients, [p.detach() for p in params], torch.get_rng_state()

    fused = run()
    monkeypatch.setattr(muse_glimmer, "_gated_projection_eligible", lambda *args: False)
    torch.testing.assert_close(run(), fused, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
