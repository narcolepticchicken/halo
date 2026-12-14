#!/usr/bin/env python
"""Muse pressure-only retention, backward products, aligned CUDA prefixes and replay parity on CPU."""

from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import centered_rms_norm as rms
from halo.kernels import lora_dropout as lora
from halo.kernels import muse_fp8 as fp8
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families import muse_decoder_graph as graphs
from halo.models.families import muse_glimmer as muse
from tests.cpu.models.test_wave4_muse_fp8 import _round_rows, _tiny_muse
from tests.cpu.test_wave4_meta_r9 import _CpuKernel
from tests.cpu.test_wave4_meta_r10 import decoder as decoder
from tests.cpu.test_wave4_meta_r12 import kernels as kernels


@pytest.mark.parametrize("retain", [False, True])
def test_split_products_use_native_mm_and_only_batch_dh_for_compact_da(retain):
    torch.manual_seed(72)
    widths = (96, 48, 48, 96)
    layers = tuple(nn.Linear(64, w, bias=False, dtype=torch.bfloat16).requires_grad_(False) for w in widths)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), sum(widths) * 64, 64)
    ws.retain_group_inputs = retain
    fp8.pack_muse_fp8_group(layers, ws, unadapted_tail=1)
    x = torch.randn(31, 64, dtype=torch.bfloat16)
    scales = (0.5, -1.0, 2.0)
    h = tuple(torch.randn(31, 16, dtype=x.dtype, requires_grad=True) for _ in scales)
    b = tuple(torch.randn(w, 16, dtype=x.dtype, requires_grad=True) for w in widths[:-1])
    g = tuple(torch.randn(31, w + 7, dtype=x.dtype)[:, :w] for w in widths)
    out = muse._CachedAdaptedGroupFunction.apply(x, (layers, scales, None, None), False, None, *h, *b)
    expected = tuple((dy @ w) * s for dy, w, s in zip(g[:-1], b, scales, strict=True))
    expected += tuple((dy.t() @ z) * s for dy, z, s in zip(g[:-1], h, scales, strict=True))
    with patch.object(torch, "mm", wraps=torch.mm) as mm:
        actual = torch.autograd.grad(out, (*h, *b), g)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(mm.call_args_list) == 2 * len(scales)
    views = [c.kwargs["out"] for c in mm.call_args_list if "out" in c.kwargs]
    if retain:
        assert not views
    else:
        assert len(views) == len(h) and lora._batch_hidden_grads(views) is views[0]._base


@pytest.mark.parametrize("case", ["missing", "shift", "dense", "empty", "stale", "short", "all", "mismatch"])
def test_cuda_prefix_rejects_without_device_scalar(case):
    length = 191 if case == "short" else 321
    labels = torch.ones(2, length, dtype=torch.long)
    total = labels.size(0) * (length - 1)
    active = {"dense": total * 9 // 10 + 1, "empty": 0, "all": total}.get(case, 7)
    idx = torch.arange(active)
    targets = idx[1:] if case == "mismatch" else idx
    meta = None if case == "missing" else (idx, targets, case == "all", total + int(case == "stale"))
    shifted = labels if case == "shift" else None
    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(torch.cuda, "is_current_stream_capturing", side_effect=AssertionError("CUDA query")),
        patch.object(torch.Tensor, "amax", side_effect=AssertionError("device reduction")),
        patch.object(torch.Tensor, "__int__", side_effect=AssertionError("device scalar")),
    ):
        assert muse._loss_prefix_length(labels, shifted, meta) == length


@pytest.mark.parametrize(
    "length,last,expected",
    [(320, 62, 64), (320, 63, 128), (320, 190, 192), (320, 191, 320), (319, 190, 319), (319, 317, 319)],
)
def test_cuda_prefix_tiles_include_last_label_and_save_two_tiles(length, last, expected):
    labels = torch.zeros(2, length, dtype=torch.long)
    indices = torch.tensor([length - 1 + last, 0])
    meta = (indices, torch.ones_like(indices), False, 2 * (length - 1))
    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        assert muse._loss_prefix_length(labels, None, meta) == expected


def test_sparse_cuda_prefix_avoids_reduction_during_capture():
    labels = torch.zeros(1, 320, dtype=torch.long)
    active = torch.arange(16)
    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        patch.object(torch.Tensor, "amax", side_effect=AssertionError("reduction inside graph")),
    ):
        assert muse._loss_prefix_length(labels, None, (active, active, False, 319)) == 320


def test_aligned_prefix_remaps_multibatch_indices_and_preserves_loss():
    model = _tiny_muse(2).eval()
    ids = torch.randint(0, 96, (2, 320))
    labels = torch.full_like(ids, -100)
    labels[0, 2:5], labels[1, 65:68] = ids[0, 2:5], ids[1, 65:68]
    flat = labels[:, 1:].reshape(-1)
    indices = torch.where(flat != -100)[0].flip(0)
    meta = (indices, flat[indices], False, flat.numel())
    params = tuple(p for p in model.parameters() if p.requires_grad)
    widths = []
    handle = model.get_base_model().model.register_forward_pre_hook(
        lambda _, args, kw: widths.append(kw["input_ids"].size(1)), with_kwargs=True
    )

    def run(full):
        output = model(
            input_ids=ids,
            labels=labels,
            _halo_active_shift=meta,
            skip_logits=True,
            use_cache=False,
            output_hidden_states=full,
        )
        return output.loss, output.token_accuracy, torch.autograd.grad(output.loss, params)

    try:
        ref = run(True)
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda t: t is labels)),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            got = run(False)
    finally:
        handle.remove()
    assert widths == [320, 128]
    torch.testing.assert_close(got[:2], ref[:2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got[2], ref[2], atol=0.0002, rtol=0.01)


@pytest.mark.parametrize("rank", [16, 23])
@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("rebuild", [False, True])
def test_sigmoid_kernel_uses_the_correct_scale_for_each_operand(request, rank, dropout, rebuild):
    torch.manual_seed(571)
    rows, width = 35, 80
    value, gate = torch.randn(rows, 2 * width, dtype=torch.bfloat16).chunk(2, dim=1)
    value.mul_(16)
    qv, sv = fp8.quantize_muse_rows((value,))
    qg, sg = fp8.quantize_muse_rows((gate,))
    v, g = (qv.float() * sv).bfloat16(), (qg.float() * sg).bfloat16()
    frozen = torch.randn_like(v)
    dh = torch.randn(rows, rank, dtype=v.dtype)
    wa = torch.randn(rank, width, dtype=v.dtype)
    mask = torch.rand(rows, width) >= (0.5 if dropout else 0.0)
    packed = lora.pack_bool_masks_1bit((mask,))[0] if dropout else None
    scale = 2.0 if dropout else 1.0
    dx = frozen + (dh @ wa) * mask * scale
    sigmoid = g.sigmoid()
    expected = dx * sigmoid, ((dx * v).float() * (sigmoid.float() * (1 - sigmoid).float())).bfloat16()
    dropped = torch.empty_like(v) if rebuild else None
    with request.getfixturevalue("kernels"):
        actual = fp8._gate_backward(qv, qg, False, frozen, dh, wa, packed, scale, scales=(sv, sg), dropped=dropped)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if rebuild:
        torch.testing.assert_close(dropped, v * sigmoid * mask * scale, atol=0, rtol=0)


@pytest.mark.parametrize("retain", [True, False])
def test_attention_projection_quantizes_only_saved_operands(retain):
    torch.manual_seed(22)
    linear = nn.Linear(48, 32, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), 32768, 48)
    ws.retain_gated_inputs = retain
    slab = fp8.pack_muse_fp8_group((linear,), ws)
    value, gate = torch.randn(29, 96, dtype=torch.bfloat16).chunk(2, 1)
    wa = torch.randn(16, 48, dtype=value.dtype)
    wb = torch.randn(32, 16, dtype=value.dtype)
    grad = torch.randn(29, 32, dtype=value.dtype)
    act = value * gate.sigmoid()
    torch.manual_seed(95)
    z, mask = torch.ops.aten.native_dropout.default(act, 0.5, True)
    rng = torch.get_rng_state()
    h = z @ wa.t()
    ref = torch.addmm(slab.project(act), h, wb.t(), alpha=2.0)
    v, g = ((q * s).bfloat16() for q, s in map(_round_rows, (value, gate)))
    dh = (grad @ wb) * 2
    dx = slab.input_grad((grad,)) + (dh @ wa) * mask * 2
    dv = dx * g.sigmoid()
    dg = torch.ops.aten.sigmoid_backward.default(dx * v, g.sigmoid())
    da = dh.t() @ (z if retain else v * g.sigmoid() * mask * 2)
    db = (grad.t() @ h) * 2
    inputs = tuple(t.requires_grad_() for t in (value, gate, wa, wb))
    torch.manual_seed(95)
    output = fp8.MuseGatedLoRAFunction.apply(*inputs, slab, False, 0.5, 2.0, True, True)
    saved = [t for t in output.grad_fn.saved_tensors if t is not None]
    assert sum(t.dtype == torch.float8_e4m3fn for t in saved) == 2
    assert all(t.untyped_storage().data_ptr() != value.untyped_storage().data_ptr() for t in saved)
    ws.scratch.zero_()
    actual = torch.autograd.grad(output, inputs, grad)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close((output, actual), (ref, (dv, dg, da, db)), atol=0, rtol=0)


@pytest.mark.parametrize("group_size,width", [(2, 48), (3, 80), (3, 65), (2, 96)])
def test_mask_kernel_unpacks_fp8_rows_before_dropout(request, monkeypatch, group_size, width):
    emulation = request.getfixturevalue("kernels")
    torch.manual_seed(9)
    x = torch.randn(64, width, dtype=torch.bfloat16)
    x[0].zero_()
    q, scales = fp8.quantize_muse_rows((x,))
    masks = tuple(torch.rand_like(x.float()) > 0.05 for _ in range(group_size))
    bits = lora.pack_bool_masks_1bit(masks)
    replay = (q.float() * scales).bfloat16()
    ref = torch.stack([torch.where(mask, replay.float() * (1 / 0.95), 0.0).bfloat16() for mask in masks])
    monkeypatch.setattr(
        lora, "_packed_dropout_mul_u32_kernel", _CpuKernel(lora._packed_dropout_mul_u32_kernel, lora.tl)
    )
    with emulation:
        actual = lora._reconstruct_aligned(q, bits, 1 / 0.95, group_size, scales)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.usefixtures("kernels")
def test_retained_input_warmup_uses_the_slab_width_without_rng(count, monkeypatch):
    layers = tuple(nn.Linear(48, 32, bias=False, dtype=torch.bfloat16).requires_grad_(False) for _ in range(count))
    workspace = fp8.MuseFP8Workspace(torch.device("cpu"), 32768, 48)
    slab = fp8.pack_muse_fp8_group(layers, workspace, gate_up=count == 2)
    monkeypatch.setattr(
        lora, "_packed_dropout_mul_u32_kernel", _CpuKernel(lora._packed_dropout_mul_u32_kernel, lora.tl)
    )
    state = torch.get_rng_state()
    with patch.object(lora, "_reconstruct_aligned", wraps=lora._reconstruct_aligned) as reconstruct:
        fp8.warm_muse_fp8_kernels(slab, 1, rank=23)
    assert torch.equal(state, torch.get_rng_state())
    reconstruct.assert_called_once()
    q, masks, _, group, scales = reconstruct.call_args.args
    assert q.dtype == torch.float8_e4m3fn and q.shape == (2, 48) and scales.shape == (2, 1)
    assert group == count and masks.numel() * 8 == q.numel() * count


@pytest.mark.parametrize(
    "probs,partial", [((0.5, 0.5), False), ((0.5, 0.5, 0.5), True), ((0.0, 0.5), False), ((0.0, 0.0, 0.0), False)]
)
@pytest.mark.parametrize("retain", [False, True])
def test_group_shares_owned_rows_and_preserves_unrounded_dx(probs, partial, retain):
    torch.manual_seed(14)
    x = torch.randn(17, 64, dtype=torch.bfloat16, requires_grad=True)
    q, scales = fp8.quantize_muse_rows((x.detach(),))
    replay = x.detach() if retain else (q.float() * scales).bfloat16()
    weights = tuple(
        torch.randn(16, 64, dtype=x.dtype, requires_grad=(i != 1 or not partial)) for i in range(len(probs))
    )
    grads = tuple(torch.randn(17, 16, dtype=x.dtype) for _ in weights)
    params = (x, *(w for w in weights if w.requires_grad))
    expected, dws, dx = [], [], None
    torch.manual_seed(42)
    for prob, w, gh in zip(probs, weights, grads, strict=True):
        z, mask = (
            torch.ops.aten.native_dropout.default(x, prob, True) if prob else (x, torch.ones_like(x, dtype=torch.bool))
        )
        y = F.linear(z, w)
        expected.append(y)
        if prob:
            term = torch.autograd.grad(y, x, gh)[0]
            dx = term if dx is None else dx + term
        if w.requires_grad:
            dws.append(gh.t() @ (replay * mask / (1 - prob)))
    unmasked = [i for i, p in enumerate(probs) if not p]
    if unmasked:
        # The unmasked contribution is a single GEMM with the masked sum in its epilogue.
        grad = torch.cat([grads[i] for i in unmasked], dim=1)
        weight = torch.cat([weights[i] for i in unmasked])
        dx = grad @ weight if dx is None else torch.addmm(dx, grad, weight)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    outputs = lora.shared_input_lora_group_a(x, probs, weights, True, retain_dropped=retain, retained_rows=(q, scales))
    saved = [t for t in outputs[0].grad_fn.saved_tensors if t is not None]
    pointers = {t.data_ptr() for t in saved}
    assert (q.data_ptr() in pointers) is not retain
    if not retain:
        assert scales.data_ptr() in pointers and x.data_ptr() not in pointers
    actual = torch.autograd.grad(outputs, params, grads)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close((outputs, actual), (tuple(expected), (dx, *dws)), atol=0, rtol=0)


def test_residual_norm_saves_only_matrix_rows_at_lower_precision(request, monkeypatch):
    emulation = request.getfixturevalue("kernels")
    torch.manual_seed(745)
    ops = rms.tl
    for name in ("_load_norm_row", "_store_norm_row", "magnitude", "row_scale", "round_row"):
        monkeypatch.setattr(rms, name, getattr(rms, name).fn)
    for name in (
        "_centered_rms_norm_residual_and_next_fwd_kernel",
        "_centered_rms_norm_residual_fwd_kernel",
        "_centered_rms_norm_bwd_dx_kernel",
    ):
        monkeypatch.setattr(rms, name, _CpuKernel(getattr(rms, name), ops))
    rows, width = 7, 128
    x, skip, y = torch.randn(3, rows, width, dtype=torch.bfloat16).requires_grad_().unbind()
    w1, w2, w3 = torch.randn(3, width, dtype=x.dtype).unbind()
    gn, gout = torch.randn(2, rows, width, dtype=x.dtype).unbind()
    eps = 1e-5

    def norm(t, w):
        return F.rms_norm(t.float(), (width,), 1 + w.float(), eps).bfloat16()

    def backward(t, w, grad):
        q, scale = _round_rows(t)
        restored = (q * scale).bfloat16().float()
        rstd = (t.float().square().mean(1, keepdim=True) + eps).rsqrt()
        gw = grad.float() * (1 + w.float())
        coeff = rstd * rstd * rstd * (gw * restored).sum(1, keepdim=True) / width
        return (gw * rstd - restored * coeff).bfloat16()

    residual = skip + norm(x, w1)
    expected = norm(residual, w2), residual + norm(y, w3)
    gres = backward(residual, w2, gn) + gout
    grads = backward(x, w1, gres), gres, backward(y, w3, gout)
    packed = []

    def record(t):
        result = muse._pack_norm_input(t)
        if isinstance(result, tuple):
            packed.append(result[:2])
        return result

    with emulation:
        with torch.autograd.graph.saved_tensors_hooks(record, muse._unpack_norm_input):
            r, normed, _, _ = rms.centered_rms_norm_residual_and_next(x, w1, skip, eps, w2, eps, return_fp8=True)
            output = rms.centered_rms_norm_residual(y, w3, r, eps)
        actual = torch.autograd.grad((normed, output), (x, skip, y), (gn, gout))
    assert len(packed) == 3
    assert all(q.dtype == torch.float8_e4m3fn and q.nbytes + s.nbytes == rows * (width + 4) for q, s in packed)
    torch.testing.assert_close(((normed, output), actual), (expected, grads), rtol=0, atol=0)


def _measure(model, ids):
    # Simulate only the allocator delta and clock. The real decoder supplies every projection and storage size.
    reader = callback.MemoryReader(count(0, 1 << 20).__next__, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    probe = callback.StepMemoryProbe(model, reader, collect_layer_profiles=True, timer_ms=count().__next__)
    try:
        model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss.backward()
    finally:
        probe.close()
    return probe.layer_profiles


@pytest.mark.parametrize("pack_gate", [False, True])
def test_probe_prices_each_cached_split_and_restores_bf16_at_capacity(monkeypatch, pack_gate):
    monkeypatch.setenv("HALO_MUSE_FP8_RETENTION", "1")
    model = _tiny_muse(2)
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=pack_gate)
    layers = sac.plan_layers(model)
    ids = torch.arange(24).view(2, -1)
    profiles = _measure(model, ids)
    total = sum(p.delta_bytes for p in profiles)
    assert sac.resolve_fp8_retention(profiles, total) == (profiles, None)
    priced, flags = sac.resolve_fp8_retention(profiles, total - 1)
    assert flags == (True, True)
    for layer, orig, new in zip(layers, profiles, priced, strict=True):
        mlp = sac.local_mlp_projections(layer)
        attn = sac.local_attn_projections(layer)
        expected = ids.numel() * sum(p.out_features + 4 for p in (*mlp, *attn))
        assert new.all_proj_bytes == orig.fp8_all_proj_bytes == expected
        hidden = mlp[0].in_features
        # Two shared inputs and three residual norm operands. The backend can still own the attention output.
        assert orig.fp8_extra_saved_bytes == ids.numel() * (5 * (hidden - 4) - 8)
        assert new.delta_bytes == orig.delta_bytes - orig.fp8_gate_saved_bytes - orig.fp8_extra_saved_bytes
        assert new.mlp_bytes == orig.mlp_bytes - orig.fp8_gate_saved_bytes
        assert new.selective_bytes == orig.selective_bytes
    slots = []
    forward = muse._CachedAdaptedGroupFunction.forward

    def record(ctx, x, meta, is_recompute, slot, *args):
        outputs = forward(ctx, x, meta, is_recompute, slot, *args)
        if slot is not None and not is_recompute:
            slots.append(slot["fp8_outs"])
        return outputs

    monkeypatch.setattr(muse._CachedAdaptedGroupFunction, "forward", staticmethod(record))
    sac.apply_sac_policy(model, (sac.SAC_SELECTIVE_ALL_PROJ,) * 2, fp8_layers=flags, fp8_profiles=priced)
    torch.manual_seed(102)
    loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
    saved = [pair for slot in slots for pair in slot]
    assert len(saved) == 8 * len(layers)
    assert sum(q.nbytes + s.nbytes for q, s in saved) == sum(p.all_proj_bytes for p in priced)
    assert all(q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32 for q, s in saved)
    loss.backward()
    modes = (sac.SAC_NO_CHECKPOINT,) * 2
    sac.apply_sac_policy(model, modes, fp8_layers=flags, fp8_profiles=priced)
    for layer in layers:
        assert layer.self_attn.o_proj._halo_fp8_retention
        assert layer.self_attn.q_proj._halo_fp8_retention and layer.mlp.gate_proj._halo_fp8_retention
    sac.apply_sac_policy(model, modes)
    assert not any(getattr(m, "_halo_fp8_retention", False) for m in model.modules())
    torch.manual_seed(102)
    baseline = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
    torch.testing.assert_close(loss, baseline, rtol=0, atol=0)
    monkeypatch.setenv("HALO_MUSE_FP8_RETENTION", "0")
    assert sac.resolve_fp8_retention(profiles, total - 1) == (profiles, None)


def test_retention_never_prices_unavailable_or_shared_storage():
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layer = sac.plan_layers(model)[0]
    profiles = _measure(model, torch.arange(12).view(1, -1))
    invalid = replace(profiles[0], fp8_extra_saved_bytes=profiles[0].delta_bytes)
    assert sac.resolve_fp8_retention((invalid,), 1) == ((invalid,), None)
    with patch.object(type(layer.pre_feedforward_layernorm), "forward", lambda _, x: x):
        assert not sac.supports_fp8_projection_retention(layer)
    hook = layer.self_attn.o_proj.lora_A["default"].register_forward_hook(lambda *_: None)
    try:
        assert not sac.supports_fp8_projection_retention(layer)
        with pytest.raises(ValueError, match="projection retention"):
            sac.apply_sac_policy(model, (2, 2), fp8_layers=(True, True), fp8_profiles=profiles)
    finally:
        hook.remove()
    sac.apply_sac_policy(model, (2, 2), fp8_layers=(True, True), fp8_profiles=profiles)
    attn = layer.self_attn
    x = torch.randn(7, attn.q_proj.in_features, dtype=torch.bfloat16, requires_grad=True)
    qkv, (gate,) = muse._lora_group_linear_with_extra_bases(
        (attn.q_proj, attn.k_proj, attn.v_proj), x, (attn.gate_proj,)
    )
    assert len({t.untyped_storage().data_ptr() for t in qkv}) == 1
    assert gate.untyped_storage().data_ptr() != qkv[0].untyped_storage().data_ptr()
    assert qkv[0].untyped_storage().nbytes() == sum(t.nbytes for t in qkv)


def test_smaller_microbatch_uses_bf16_then_reinstates_priced_storage(monkeypatch, tmp_path):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    ids = torch.arange(48).view(2, -1)
    profiles = _measure(model, ids)
    total = 2 * sum(p.delta_bytes for p in profiles)
    priced, _ = sac.resolve_fp8_retention(profiles, total // 4)
    cap = sum(p.delta_bytes for p in priced)
    monkeypatch.setattr(callback, "live_sac_budget_bytes", lambda *args, **kwargs: cap)
    monkeypatch.setattr(callback, "compute_sac_extra_budget", lambda *args, **kwargs: (cap, cap))
    reader = callback.MemoryReader(
        lambda: 0, lambda: 0, lambda: 0, lambda: None, lambda: 0, reserved=lambda: 0, free_total=lambda: (total, total)
    )
    ctx = SimpleNamespace(adaptive_sac=True, ep_group_size=1, packed_rows=False, multimodal_rows=False, fingerprint={})
    cb = callback.GradientCheckpointingPlanCallback(ctx, total_device_bytes=total, reader=reader)
    cb._probe = SimpleNamespace(
        close=lambda: sac.StepMemory(0, 0, 0, 0, 0, 0, 0),
        layer_profiles=profiles,
        observed_tokens=ids.numel(),
        observed_seq_len=ids.size(1),
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    cb.on_step_end(args, state, None, model=model)
    try:
        for tokens, compressed in ((ids, True), (ids[:1], False), (ids[:, :8], False), (ids, True)):
            model.zero_grad(set_to_none=True)
            loss = model(input_ids=tokens, labels=tokens, skip_logits=True, use_cache=False).loss
            for layer in sac.plan_layers(model):
                assert not layer.gradient_checkpointing
                for proj in (layer.self_attn.o_proj, layer.self_attn.q_proj, layer.mlp.gate_proj, layer.mlp.down_proj):
                    assert proj._halo_fp8_retention is compressed
            loss.backward()
            cb.on_step_end(args, state, None, model=model)
        assert cb._planned_extra_bytes == cap
    finally:
        cb.on_train_end(args, state, None)


def _five_updates(modes, compressed):
    model = _tiny_muse(len(modes))
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
    sac.apply_sac_policy(model, modes, fp8_layers=(compressed,) * len(modes))
    params = tuple(p for p in model.parameters() if p.requires_grad)
    optim = torch.optim.AdamW(params, lr=1e-4)
    torch.manual_seed(412)
    losses, gradients = [], []
    for _ in range(5):
        ids = torch.randint(0, 128, (2, 19))
        optim.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
        gradients.append(torch.cat([p.grad.float().flatten() for p in params]))
        losses.append(loss.detach())
        optim.step()
    return torch.stack(losses), torch.stack(gradients), torch.get_rng_state()


@pytest.mark.parametrize("modes", [(2, 2, 2), (2, 3, 4)])
def test_five_step_retention_parity(modes):
    ref, ref_grads, rng = _five_updates(modes, False)
    got, gradients, state = _five_updates(modes, True)
    assert torch.equal(state, rng) and torch.equal(got[0], ref[0])
    assert torch.isfinite(got).all() and got.diff().abs().sum() > 0
    assert F.cosine_similarity(gradients[0], ref_grads[0], dim=0) > 0.99
    assert (got - ref).abs().mean() <= 0.002
    assert (got.mean() - ref.mean()).abs() / ref.mean().abs() <= 0.002
    torch.testing.assert_close(got, ref, rtol=0.005, atol=0)


def test_compressed_decoder_graph_replays_and_invalidates_on_bf16_restore(request, monkeypatch):
    model, backbone, modes, profiles, ws = request.getfixturevalue("decoder")
    sac.apply_sac_policy(model, modes, fp8_layers=(True,) * len(modes))
    ids = torch.arange(24).reshape(2, 12)
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def step(tokens):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=tokens, use_cache=False, skip_logits=True).loss
        loss.backward()
        return loss.detach(), torch.get_rng_state(), *(p.grad for p in params)

    torch.manual_seed(55)
    ref = step(ids), step(ids.flip(1))
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", lambda run, samples, **kwargs: run)
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, 1 << 30, 0)
    try:
        torch.manual_seed(55)
        actual = step(ids), step(ids.flip(1))
        assert graph.replay is not None
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        sac.apply_sac_policy(model, modes)
        assert not graph.guard.valid()
    finally:
        graph.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
