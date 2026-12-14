#!/usr/bin/env python
"""CPU checks for Muse graph storage, causal loss prefixes, compressed activation replay and LoRA gradients."""

from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import centered_rms_norm as rms
from halo.kernels import lora_dropout as lora
from halo.kernels import muse_fp8 as fp8
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families import muse_decoder_graph as graphs
from halo.models.families import muse_glimmer as muse
from tests.cpu.models.test_wave4_muse_fp8 import _round_rows, _tiny_muse
from tests.cpu.test_wave4_meta_r9 import _CpuKernel, _TensorOps
from tests.cpu.test_wave4_meta_r10 import decoder as decoder


@pytest.fixture
def kernels(monkeypatch):
    ops = _TensorOps()
    ops.dot = lambda a, b, out_dtype, acc=0: acc + a.to(out_dtype) @ b.to(out_dtype)
    load = ops.load

    def read(ptr, mask=None, other=0):
        # Advanced CPU indexing is unavailable on E4M3. Index the bytes before decoding the values.
        if ptr.flat.dtype == torch.float8_e4m3fn:
            data = ptr.flat.view(torch.uint8)
            index = ptr.offset if mask is None else torch.where(mask, ptr.offset, 0)
            value = data[index].view(torch.float8_e4m3fn).float()
            return value if mask is None else torch.where(mask, value, other)
        return load(ptr, mask, other)

    ops.load = read
    for module, names in (
        (rms, ("_muse_gate_values",)),
        (lora, ("lora_dx_tile", "masked_lora_tile", "_paired_lora_grads_kernel")),
        (
            fp8,
            (
                "muse_gate_product",
                "muse_gate_grads",
                "_gate_backward_kernel",
                "_restore_rows_kernel",
                "_read_row",
                "_round_row",
                "_row_scale",
                "_magnitude",
                "_quantize_rows_kernel",
            ),
        ),
    ):
        monkeypatch.setattr(module, "tl", ops)
        for name in names:
            kernel = getattr(module, name)
            monkeypatch.setattr(module, name, _CpuKernel(kernel, ops) if name.endswith("_kernel") else kernel.fn)
    monkeypatch.setattr(rms, "_mul_rn", torch.mul)
    monkeypatch.setattr(rms, "_div_rn", torch.div)
    monkeypatch.setattr(rms, "libdevice", torch)
    return patch.object(torch.Tensor, "is_cuda", property(lambda _: True))


@pytest.mark.parametrize("width", [17, 4093, 19968])
def test_restore_projection_split_handles_strides_zero_and_nonfinite(kernels, width):
    torch.manual_seed(15)
    x = torch.randn(5, width * 2, dtype=torch.bfloat16)[:, width:]
    x[0].zero_()
    x[1, 0] = torch.inf
    x[2, -1] = torch.nan
    ref, ref_scale = _round_rows(x[3:])
    with kernels:
        q, scale = fp8.quantize_muse_rows((x,))
        result = fp8.restore_muse_rows(q, scale)
    assert not result[0].count_nonzero() and result[1:3].isnan().all()
    torch.testing.assert_close(result[3:], (ref * ref_scale).bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("rank", [16, 64, 23])
@pytest.mark.parametrize("compressed,silu", [(True, True), (False, True), (False, False)])
@pytest.mark.parametrize("p", [0.0, 0.5])
def test_gate_backward_emits_reconstructed_da_operand(kernels, rank, compressed, silu, p):
    torch.manual_seed(33)
    rows, width = 35, 80
    left, right = torch.randn(rows, width * 2, dtype=torch.bfloat16).chunk(2, 1)
    scales = (None, None)
    if compressed:
        (left, sl), (right, sr) = (fp8.quantize_muse_rows((t,)) for t in (left, right))
        scales = sl, sr
        g, u = (left.float() * sl).bfloat16(), (right.float() * sr).bfloat16()
    else:
        g, u = (left, right) if silu else (right, left)
    frozen = torch.randn_like(g)
    dh = torch.randn(rows, rank, dtype=g.dtype)
    wa = torch.randn(rank, width, dtype=g.dtype)
    mask = torch.rand(rows, width) >= p
    packed = lora.pack_bool_masks_1bit((mask,))[0] if p else None
    scale = 1 / (1 - p)
    dx = frozen + (dh @ wa) * mask * scale
    act = F.silu(g) if silu else g.sigmoid()
    expected = act * u * mask * scale
    dg = (
        torch.ops.aten.silu_backward.default(dx * u, g)
        if silu
        else ((dx * u).float() * (act.float() * (1 - act).float())).bfloat16()
    )
    du = dx * act
    replay = torch.empty_like(frozen)
    with kernels:
        got = fp8._gate_backward(left, right, silu, frozen, dh, wa, packed, scale, scales=scales, dropped=replay)
    torch.testing.assert_close(got, (dg, du) if silu else (du, dg), rtol=0, atol=0)
    torch.testing.assert_close(replay, expected, atol=0, rtol=0)


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("p", [0.0, 0.5])
def test_compressed_gate_saves_owned_e4m3_and_only_rounds_backward(p, retain):
    torch.manual_seed(732)
    rows, width, rank = 37, 80, 16
    base = nn.Linear(width, 48, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), base.weight.numel(), width)
    slab = fp8.pack_muse_fp8_group((base,), ws)
    ws.retain_gated_inputs = retain
    left, right = torch.randn(rows, 2 * width, dtype=torch.bfloat16).chunk(2, 1)
    wa = torch.randn(rank, width, dtype=left.dtype)
    wb = torch.randn(base.out_features, rank, dtype=left.dtype)
    inputs = tuple(t.requires_grad_() for t in (left, right, wa, wb))
    grad = torch.randn(rows, wb.size(0), dtype=left.dtype)
    with torch.no_grad():
        original = F.silu(left) * right
        torch.manual_seed(76)
        dropped, mask = torch.ops.aten.native_dropout.default(original, p, True)
        ref = torch.addmm(slab.project(original), dropped @ wa.t(), wb.t(), alpha=2.0)
        g, u = ((q * s).bfloat16() for q, s in map(_round_rows, (left, right)))
        dh = (grad @ wb) * 2
        dx = slab.input_grad((grad,)) + (dh @ wa) * mask / (1 - p)
        dg = torch.ops.aten.silu_backward.default(dx * u, g)
        du = dx * F.silu(g)
        da = dh.t() @ (dropped if retain else F.silu(g) * u * mask / (1 - p))
        db = (grad.t() @ (dropped @ wa.t())) * 2
    torch.manual_seed(76)
    out = fp8.MuseGatedLoRAFunction.apply(*inputs, slab, True, p, 2.0, True, True)
    saved = out.grad_fn.saved_tensors
    packed = [t for t in saved if t is not None and t.dtype == torch.float8_e4m3fn]
    assert len(packed) == 2 and sum(t.nbytes for t in packed) == left.nbytes
    assert all(t is None or t.untyped_storage().data_ptr() != left.untyped_storage().data_ptr() for t in saved)
    ws.scratch.zero_()
    grads = torch.autograd.grad(out, inputs, grad)
    torch.testing.assert_close((out, grads), (ref, (dg, du, da, db)), atol=0, rtol=0)


@pytest.mark.parametrize("pack_gate", [False, True])
def test_measured_compression_preserves_forward_rng_and_skips_frozen_replay(monkeypatch, pack_gate):
    model = _tiny_muse(2)
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=pack_gate)
    layers = sac.plan_layers(model)
    ids = torch.arange(8).view(1, -1)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    reader = callback.MemoryReader(lambda: 0, lambda: 1024, lambda: 1024, lambda: None, lambda: 0)
    probe = callback.StepMemoryProbe(model, reader, collect_layer_profiles=True, timer_ms=count().__next__)
    try:
        model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss.backward()
    finally:
        probe.close()
    for layer, profile in zip(layers, probe.layer_profiles, strict=True):
        gate, up, _ = sac.local_mlp_projections(layer)
        assert profile.fp8_gate_saved_bytes == ids.numel() * (gate.out_features + up.out_features - 8)
    calls = []
    project = fp8.MuseFP8Slab.project

    def observe(slab, *args, **kwargs):
        calls.append(slab)
        return project(slab, *args, **kwargs)

    monkeypatch.setattr(fp8.MuseFP8Slab, "project", observe)

    def step(mode, compressed):
        model.zero_grad(set_to_none=True)
        sac.apply_sac_policy(model, [mode] * len(layers), fp8_layers=(compressed,) * len(layers))
        calls.clear()
        torch.manual_seed(922)
        loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
        loss.backward()
        return loss.detach(), torch.get_rng_state(), torch.cat([p.grad.float().flatten() for p in params])

    loss, rng, grad = step(sac.SAC_NO_CHECKPOINT, False)
    for mode in (sac.SAC_NO_CHECKPOINT, sac.SAC_SELECTIVE_MLP, sac.SAC_SELECTIVE_ALL_PROJ):
        got, state, current = step(mode, True)
        for layer in layers:
            assert calls.count(layer.mlp.gate_proj.base_layer.slab) == 1
            assert calls.count(layer.self_attn.q_proj.base_layer.slab) == (2 if mode == sac.SAC_SELECTIVE_MLP else 1)
        assert torch.equal(got, loss) and torch.equal(state, rng)
        assert (current - grad).norm() / grad.norm() < 0.10
        assert F.cosine_similarity(current, grad, dim=0) > 0.995
    torch.testing.assert_close(step(sac.SAC_NO_CHECKPOINT, False), (loss, rng, grad), rtol=0, atol=0)


def test_compressed_retention_loss_after_optimizer_updates():
    def run(compressed):
        model = _tiny_muse(2)
        assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4)
        sac.apply_sac_policy(model, (sac.SAC_NO_CHECKPOINT, sac.SAC_SELECTIVE_ALL_PROJ), fp8_layers=(compressed,) * 2)
        losses = []
        torch.manual_seed(157)
        for _ in range(5):
            ids = torch.randint(0, 32, (1, 19))
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
            loss.backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
            optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses), torch.get_rng_state()

    ref, rng = run(False)
    got, state = run(True)
    assert torch.equal(rng, state) and torch.equal(got[0], ref[0])
    torch.testing.assert_close(got[1:].mean(), ref[1:].mean(), atol=0, rtol=0.002)
    torch.testing.assert_close(got, ref, atol=0, rtol=0.005)


@pytest.mark.parametrize("case", ["labels", "active", "shift", "embeddings", "packed", "boundary", "uniform"])
def test_causal_loss_prefix_matches_full_loss_accuracy_and_gradients(case):
    model = _tiny_muse(2).eval()
    base = model.get_base_model()
    batch = 1 if case in ("packed", "boundary") else 2
    ids = torch.arange(13).repeat(batch, 1)
    labels = ids.clone()
    labels[0, 7:] = -100
    if case == "boundary" or batch > 1:
        labels[-1, 4:] = -100
    prefix = 4 if case == "boundary" else 7
    mask = torch.ones_like(ids)
    mask[:, 9:] = 0
    kwargs = {
        "input_ids": ids,
        "attention_mask": mask,
        "position_ids": ids,
        "labels": labels,
        "use_cache": False,
        "num_items_in_batch": 13,
        "skip_logits": True,
    }
    if case == "active":
        flat = labels[:, 1:].reshape(-1)
        idx = torch.where(flat != -100)[0].flip(0)
        kwargs["_halo_active_shift"] = (idx, flat[idx], False, flat.numel())
    elif case == "shift":
        shifted = torch.full_like(labels, -100)
        shifted[:, 0:6] = ids[:, 1:7]
        kwargs["shift_labels"] = shifted
        prefix = 6
    elif case == "embeddings":
        del kwargs["input_ids"]
        kwargs["inputs_embeds"] = base.get_input_embeddings()(ids).detach().requires_grad_()
    elif case == "uniform":
        offsets = torch.arange(batch + 1, dtype=torch.int32) * ids.size(1)
        kwargs.update(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets.clone(), max_length_q=13, max_length_k=13)
        kwargs["attention_mask"] = None
    elif case in ("packed", "boundary"):
        offsets = torch.tensor([0, 4, 10, 13], dtype=torch.int32)
        kwargs.update(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets.clone(), max_length_q=6, max_length_k=6)
        kwargs["position_ids"] = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2]])
        kwargs["attention_mask"] = None
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if case == "embeddings":
        params = (*params, kwargs["inputs_embeds"])
    calls = []
    handle = base.model.register_forward_pre_hook(lambda m, a, kw: calls.append(kw), with_kwargs=True)

    def step(show_hidden):
        out = model(**kwargs, output_hidden_states=show_hidden)
        return out.loss, out.token_accuracy, torch.autograd.grad(out.loss, params)

    try:
        full, pruned = step(True), step(False)
    finally:
        handle.remove()
    assert calls[0]["position_ids"].size(1) == ids.size(1)
    assert torch.equal(calls[1]["position_ids"], kwargs["position_ids"][:, :prefix])
    key = "inputs_embeds" if case == "embeddings" else "input_ids"
    assert torch.equal(calls[1][key], kwargs[key][:, :prefix])
    if case in ("packed", "boundary"):
        assert offsets.tolist() == [0, 4, 10, 13]
        assert calls[1]["cu_seq_lens_q"].tolist() == ([0, 4] if case == "boundary" else [0, 4, 7])
        assert calls[1]["cu_seq_lens_q"] is calls[1]["cu_seq_lens_k"]
        assert calls[1]["max_length_q"] == calls[1]["max_length_k"] == 4
    elif case == "uniform":
        assert offsets.tolist() == [0, 13, 26]
        assert calls[1]["cu_seq_lens_q"].tolist() == [0, 7, 14]
        assert calls[1]["cu_seq_lens_q"] is calls[1]["cu_seq_lens_k"]
        assert calls[1]["max_length_q"] == calls[1]["max_length_k"] == 7
    else:
        assert torch.equal(calls[1]["attention_mask"], mask[:, :prefix])
    torch.testing.assert_close(pruned[:2], full[:2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pruned[2], full[2], atol=0.0002, rtol=0.01)


def test_pruning_bypasses_unsafe_or_full_width_calls():
    model = _tiny_muse(2)
    base = model.get_base_model()
    ids = torch.arange(9).view(1, -1)
    labels = ids.clone()
    labels[:, 4:] = -100
    offsets = torch.tensor([0, 3, 9], dtype=torch.int32)
    packed = {"cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets, "max_length_q": 6, "max_length_k": 6}

    class ReachedModel(Exception):
        pass

    def intercept(module, args, kwargs):
        assert kwargs["input_ids"] is ids
        raise ReachedModel

    handle = base.model.register_forward_pre_hook(intercept, with_kwargs=True)
    try:
        for override in (
            {"labels": None},
            {"labels": ids},
            {"labels": torch.full_like(ids, -100)},
            {"use_cache": True},
            {"cache": object()},
            {"is_causal": False},
            {"skip_logits": False},
            {"output_attentions": True},
            {"output_hidden_states": True},
            {"logits_to_keep": 3},
            {"attention_mask": torch.ones(1, 1, 9, 9)},
            {"attention_mask": {"full_attention": None}},
            {"position_ids": ids[:, :4]},
            {"pixel_values": torch.empty(1)},
            {"cache_position": ids[0]},
            {"use_token_scaling": True},
            {"cu_seq_lens_q": offsets},
            {**packed, "cu_seq_lens_k": offsets + 1},
            {**packed, "max_length_q": 8},
            {**packed, "cu_seq_lens_k": offsets.long()},
            {"shift_labels": ids},
        ):
            args = {"input_ids": ids, "labels": labels, "skip_logits": True, "use_cache": False}
            with pytest.raises(ReachedModel):
                base(**{**args, **override})
        with patch.object(muse, "is_multi_rank_run", return_value=True), pytest.raises(ReachedModel):
            base(input_ids=ids, labels=labels, skip_logits=True, use_cache=False)
    finally:
        handle.remove()


def test_all_active_shift_skips_prefix_search():
    model = _tiny_muse(2)
    ids = torch.arange(19).unsqueeze(0)
    targets = ids[:, 1:].flatten()
    meta = (ids.new_empty(0), targets, True, targets.numel())
    with patch.object(muse, "_loss_prefix_length", side_effect=AssertionError("unnecessary search")):
        loss = model(input_ids=ids, labels=ids, _halo_active_shift=meta, use_cache=False, skip_logits=True).loss
    assert loss.isfinite()


def _uniform(batch, length):
    offsets = torch.arange(batch + 1, dtype=torch.int32) * length
    return {"cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets.clone(), "max_length_q": length, "max_length_k": length}


@pytest.mark.parametrize(
    "batch,length,eligible",
    [
        (1, 1024, True),
        (1, 2048, True),
        (1, 4096, False),
        (1, 8192, False),
        (16, 1024, True),
        (8, 2048, True),
        (5, 4096, False),
        (2, 8192, False),
    ],
)
def test_capture_cutoff_is_per_row_unless_total_requested(monkeypatch, batch, length, eligible):
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "1")
    monkeypatch.delenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", raising=False)
    x = torch.empty(batch, length, 1)
    kwargs = _uniform(batch, length)
    offsets = graphs._one_document(x, kwargs)
    assert offsets[0] is kwargs["cu_seq_lens_q"] and offsets[1] is kwargs["cu_seq_lens_k"]
    assert graphs.allows_muse_graph(batch * length, length) is eligible
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", "1")
    assert graphs.allows_muse_graph(batch * length, length) is (batch * length <= 2048)
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", str(batch * length))
    assert graphs.allows_muse_graph(batch * length, length)
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", "0")
    assert graphs.allows_muse_graph(batch * length, length)
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "0")
    assert not graphs.allows_muse_graph(batch * length, length)


def test_uniform_offsets_refuse_partial_packed_or_cross_attention():
    x = torch.empty(3, 9, 1)
    kwargs = _uniform(3, 9)
    bad = torch.tensor([0, 8, 18, 27], dtype=torch.int32)
    for changes in (
        {"cu_seq_lens_q": bad},
        {"cu_seq_lens_k": bad},
        {"cu_seq_lens_q": bad, "cu_seq_lens_k": bad},
        {"cu_seq_lens_q": bad.long()},
        {"cu_seq_lens_k": bad[:-1]},
        {"cu_seq_lens_q": bad.unsqueeze(0)},
        {"max_length_q": 8},
        {"max_length_k": 9.0},
        {"max_length_q": None},
        {"position_ids": x[..., 0]},
    ):
        assert graphs._one_document(x, {**kwargs, **changes}) is None
    assert graphs._one_document(x, {}) == ()
    assert graphs._one_document(x, {"cu_seq_lens_q": bad}) is None


@pytest.mark.parametrize("varlen", [True, False])
def test_multirow_graph_replay_keeps_gradients_rng_and_metadata(request, monkeypatch, varlen):
    model, backbone, modes, profiles, ws = request.getfixturevalue("decoder")
    ids = torch.arange(30).view(3, 10)
    kwargs = _uniform(*ids.shape) if varlen else {}
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    captures = []

    def capture(run, samples, **options):
        captures.append(len(samples) - len(parameters))
        return run

    def run(tokens):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=tokens, use_cache=False, skip_logits=True, **kwargs).loss
        loss.backward()
        return loss.detach(), torch.get_rng_state(), *(p.grad for p in parameters)

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_: pytest.fail("CUDA RNG state synchronized"))
    torch.manual_seed(8)
    reference = run(ids), run(ids.flip(0))
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, 1 << 30, 0)
    try:
        torch.manual_seed(8)
        got = run(ids), run(ids.flip(0))
        assert captures == [5 if varlen else 3] and graph.replay is not None
        torch.testing.assert_close(got, reference, rtol=0, atol=0)
        model.zero_grad(set_to_none=True)
        backbone.layers[-1].mlp.down_proj.scaling["default"] *= 0.5
        assert not graph.guard.valid()
    finally:
        graph.close()


@pytest.mark.parametrize("change", ["storage", "frozen", "late_grad", "requires_grad", "adapter_list"])
def test_graph_guard_catches_changes_outside_module_dictionaries_without_tree_walks(request, change):
    _, backbone, modes, profiles, ws = request.getfixturevalue("decoder")
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, 1 << 30, 0)
    try:
        guard = graph.guard
        guard.arm()
        param = graph.parameters[-1]
        with (
            patch.object(nn.Module, "modules", side_effect=AssertionError("walking modules")),
            patch.object(nn.Module, "named_parameters", side_effect=AssertionError("walking parameters")),
        ):
            assert guard.valid()
            if change == "storage":
                param.data = param.detach().clone()
            elif change == "frozen":
                guard.frozen[-1].copy_(guard.frozen[-1])
            elif change == "late_grad":
                param.grad = torch.zeros_like(param)
            elif change == "requires_grad":
                param.requires_grad_(False)
            else:
                backbone.layers[-1].mlp.down_proj.merged_adapters.append("default")
            assert not guard.valid()
    finally:
        graph.close()


def test_graph_without_any_transposes_releases_at_zero_slack(request):
    model, backbone, modes, profiles, ws = request.getfixturevalue("decoder")
    total = 1 << 26
    cb = callback.GradientCheckpointingPlanCallback(
        SimpleNamespace(),
        total_device_bytes=total,
        reader=callback.MemoryReader(lambda: 0, lambda: 0, lambda: 0, lambda: None, lambda: 0),
    )
    margin = int(total * sac.DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, total, margin)
    budget = graph.reserve + 1
    graph.close()
    cb._fp8_workspace = ws
    cb._graph_pending = True
    cb._layer_profiles = profiles
    cb.plan = sac.GradientCheckpointingPlan(0, {}, layer_modes=modes)
    cb._fp8_spare_bytes = budget
    cb._reserve_fp8_storage(model, budget, 0, total, 0)
    assert cb._graph is backbone._halo_muse_graph and ws.retained_bytes == 0
    cb._reserve_fp8_storage(model, 0, 0, 0, 0)
    assert cb._graph is None and not hasattr(backbone, "_halo_muse_graph")


def test_ineligible_projection_hooks_preclude_compression():
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True)
    layer = sac.plan_layers(model)[0]
    assert sac.supports_fp8_gate_retention(layer)
    handle = layer.mlp.down_proj.lora_A["default"].register_forward_hook(lambda *args: None)
    try:
        assert not sac.supports_fp8_gate_retention(layer)
        with pytest.raises(ValueError, match="no longer supports"):
            sac.apply_sac_policy(model, [2, 2], fp8_layers=(True, True))
    finally:
        handle.remove()
    with pytest.raises(ValueError, match="gate retention flags"):
        sac.apply_sac_policy(model, [2, 2], fp8_layers=(True,))


def _layer(replay=12.0):
    return sac.LayerProfile(
        delta_bytes=10000,
        input_bytes=512,
        replay_ms=replay,
        selective_eligible=True,
        selective_bytes=1000,
        selective_saved_ms=0.5,
        mlp_bytes=6000,
        mlp_saved_ms=1.0,
        all_proj_bytes=8000,
        all_proj_saved_ms=4.0,
        compact_saved_bytes=2000,
        fp8_gate_saved_bytes=2400,
    )


def test_budget_prices_gate_pairs_once_and_keeps_bf16_at_capacity(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_FP8_RETENTION", "1")
    profiles = (_layer(), _layer())
    assert sac.resolve_fp8_retention(profiles, 20000) == (profiles, None)
    priced, flags = sac.resolve_fp8_retention(profiles, 19999)
    assert flags == (True, True)
    assert priced[0] == replace(profiles[0], delta_bytes=7600, mlp_bytes=3600, all_proj_bytes=5600)
    assert sac.solve_sac_knapsack(priced, 15200) == (sac.SAC_NO_CHECKPOINT,) * 2
    unknown = (replace(profiles[0], compact_saved_bytes=0), replace(profiles[1], fp8_gate_saved_bytes=0))
    assert sac.resolve_fp8_retention(unknown, 1000) == (unknown, None)
    mixed, flags = sac.resolve_fp8_retention((*profiles, *unknown), 1000)
    assert flags == (True, True, False, False) and mixed[2:] == unknown
    monkeypatch.setenv("HALO_MUSE_FP8_RETENTION", "0")
    assert sac.resolve_fp8_retention(profiles, 1) == (profiles, None)


def test_knapsack_spends_slack_on_most_expensive_replay_before_transposes():
    profiles = (_layer(7.0), _layer(9.0), _layer(8.0))
    # Downgrading the cheapest layer from all projections to MLP funds a second higher-value upgrade.
    # That saves 18 ms, compared to 17 ms for a forced floor at all projections.
    budget = 3 * 5600 + 2000
    priced, _ = sac.resolve_fp8_retention(profiles, budget)
    modes = sac.solve_sac_knapsack(priced, budget)
    assert modes == (sac.SAC_SELECTIVE_MLP, sac.SAC_NO_CHECKPOINT, sac.SAC_NO_CHECKPOINT)
    assert sac.sum_sac_extra_bytes(priced, modes) == budget


@pytest.mark.parametrize("measured_slack", [False, True])
def test_live_pressure_recovers_full_precision_and_releases_transposes(monkeypatch, tmp_path, measured_slack):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layers = sac.plan_layers(model)
    wide = layers[0].mlp.gate_proj.base_layer.slab
    ws = wide.workspace
    ids = torch.arange(12).view(1, -1)
    cap = 20000 + wide.weight.nbytes
    peak = 0
    total = 4 * cap
    monkeypatch.setattr(callback, "live_sac_budget_bytes", lambda *a, **kw: cap)
    monkeypatch.setattr(callback, "compute_sac_extra_budget", lambda *a, **kw: (cap, cap))
    reader = callback.MemoryReader(
        lambda: ws.retained_bytes,
        lambda: ws.retained_bytes + peak,
        lambda: 0,
        lambda: None,
        lambda: 0,
        reserved=lambda: ws.retained_bytes,
        free_total=lambda: (total - ws.retained_bytes, total),
    )
    ctx = SimpleNamespace(adaptive_sac=True, ep_group_size=1, packed_rows=False, multimodal_rows=False, fingerprint={})
    cb = callback.GradientCheckpointingPlanCallback(ctx, total_device_bytes=total, reader=reader)
    cb._probe = SimpleNamespace(
        close=lambda: sac.StepMemory(0, 0, 0, 0, 0, 0, 0),
        layer_profiles=(_layer(), _layer()),
        observed_tokens=ids.numel(),
        observed_seq_len=ids.size(1),
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    cb.on_step_end(args, state, None, model=model)

    def step(compressed, tokens=ids):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        with (
            patch.object(fp8, "quantize_muse_rows", wraps=fp8.quantize_muse_rows) as quantize,
            patch.object(muse, "quantize_muse_rows", quantize),
        ):
            loss = model(input_ids=tokens, labels=tokens, skip_logits=True, use_cache=False).loss
            owned = [c for c in quantize.call_args_list if len(c.args) == 1 and "workspace" not in c.kwargs]
            assert len(owned) == (2 * len(layers) if compressed else 0)
            loss.backward()
        cb.on_step_end(args, state, None, model=model)
        return loss.detach(), *(p.grad for p in model.parameters() if p.requires_grad)

    try:
        reference = step(False)
        assert ws.retained_bytes == wide.weight.nbytes and ws.retained_transpose(wide.weight) is not None
        cap = 20000
        torch.testing.assert_close(step(False), reference, atol=0, rtol=0)
        assert ws.retained_bytes == 0
        cap = 15200
        assert torch.equal(step(True)[0], reference[0])
        assert cb.plan.layer_modes == (2, 2) and cb._planned_extra_bytes == cap
        assert all(layer.mlp.down_proj._halo_fp8_retention for layer in layers)
        assert all(not getattr(layer.self_attn.o_proj, "_halo_fp8_retention", False) for layer in layers)
        cap = 13200
        step(True)
        assert sorted(cb.plan.layer_modes) == [2, 4] and cb._planned_extra_bytes == cap
        if measured_slack:
            # This step peaks below the sum of the probe's charges. Buy another Mode 2 before any transpose.
            peak = 11200
            step(True)
            assert cb._fp8_peak_delta == peak
            peak = 13200
        else:
            cap = 15200
        step(True)
        assert cb.plan.layer_modes == (2, 2) and cb._planned_extra_bytes == 15200
        if measured_slack:
            step(True)
            assert cb.plan.layer_modes == (2, 2) and not ws.retained_bytes
            assert cb._fp8_peak_delta == cap
            peak = 20000
        cap = 20000
        torch.testing.assert_close(step(False), reference, atol=0, rtol=0)
        assert cb.plan.layer_modes == (2, 2) and cb._planned_extra_bytes == cap
        cap = 15200
        step(True)
        step(False, ids.repeat(1, 2))
        assert cb.plan is None and all(layer.gradient_checkpointing for layer in layers)
    finally:
        cb.on_train_end(args, state, None)


@pytest.mark.parametrize("rows,width,rank", [(4096, 256, 64), (73, 80, 32), (7, 16, 16), (33, 97, 128)])
def test_strided_lora_pair_matches_independent_gemms_without_stacking(kernels, rows, width, rank):
    torch.manual_seed(332)

    def sample(*shape):
        return torch.randint(-8, 9, shape, dtype=torch.bfloat16) / 8

    g = tuple(sample(rows, width + pad)[:, :width] for pad in (16, 32))
    h = tuple(sample(rows, rank) for _ in g)
    b = tuple(sample(width, rank) for _ in g)
    out = torch.empty((2, rows, rank), dtype=torch.bfloat16)
    expected = tuple(dy @ w for dy, w in zip(g, b, strict=True)), tuple(dy.t() @ z for dy, z in zip(g, h, strict=True))
    with kernels, patch.object(torch, "stack", side_effect=AssertionError("stacked adapter inputs")):
        db = lora.paired_lora_grads(g, h, b, out.unbind())
    assert db is not None
    torch.testing.assert_close((out.unbind(), db), expected, rtol=0, atol=0)


@pytest.mark.parametrize("retain", [False, True])
def test_adapted_group_backward_includes_unadapted_tail_and_respects_scales(kernels, retain):
    torch.manual_seed(30)
    rows, rank = 71, 64
    widths = (128, 80, 80, 128)
    bases = tuple(nn.Linear(64, w, bias=False, dtype=torch.bfloat16).requires_grad_(False) for w in widths)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), 32768, 64)
    ws.retain_group_inputs = retain
    fp8.pack_muse_fp8_group(bases, ws, unadapted_tail=1)
    scales = (2.0, -1.0, 0.5)
    x = torch.randn(rows, 64, dtype=torch.bfloat16)
    h = tuple(torch.randint(-4, 5, (rows, rank), dtype=x.dtype, requires_grad=True) for _ in scales)
    b = tuple(torch.randint(-4, 5, (width, rank), dtype=x.dtype, requires_grad=True) for width in widths[:-1])
    g = tuple(torch.randint(-4, 5, (rows, width + 16), dtype=x.dtype)[:, :width] for width in widths)
    out = muse._CachedAdaptedGroupFunction.apply(x, (bases, scales, None, None), False, None, *h, *b)
    ref = tuple(dy @ w * s for dy, w, s in zip(g[:-1], b, scales, strict=True))
    ref += tuple(dy.t() @ z * s for dy, z, s in zip(g[:-1], h, scales, strict=True))
    with kernels, patch.object(torch, "mm", wraps=torch.mm) as mm:
        got = torch.autograd.grad(out, (*h, *b), g)
    assert mm.call_count == 2  # Only Q uses separate dH and dB launches.
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_paired_warmup_handles_misaligned_forward_splits(kernels):
    x = torch.zeros((2, 32), dtype=torch.bfloat16)
    with kernels, patch.object(lora, "add_lora_group"), patch.object(lora, "paired_lora_grads") as paired:
        lora.warm_lora_group((17, 33, 33), 64, x)
        args = paired.call_args.args
    with kernels:
        assert lora.paired_lora_grads(*args) is not None


def test_lora_pair_leaves_unsupported_layouts_untouched(kernels):
    g = torch.ones(17, 32, dtype=torch.bfloat16)
    b = torch.ones(32, 32, dtype=g.dtype)
    out = torch.full_like(g, -1)
    with kernels:
        for grad, h, w in (
            (g[:, :-1], g, b),
            (g[:, ::2], g, b),
            (g, g[:, :-1], b),
            (g, g, b.t()),
            (g, g.float(), b),
            (g, g, b[:, 1:]),
        ):
            assert lora.paired_lora_grads((g, grad), (g, h), (b, w), (out, out)) is None
    assert (out == -1).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
