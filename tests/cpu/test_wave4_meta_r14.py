#!/usr/bin/env python
"""Muse graph headroom, pressure-only input norm storage and compact BF16 gate replay."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import centered_rms_norm as rms
from halo.kernels import muse_fp8 as fp8
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families import muse_decoder_graph as graphs
from halo.models.families import muse_glimmer as muse
from halo.models.gradient_checkpointing import RecomputeScope
from tests.cpu import test_wave4_meta_r10 as r10
from tests.cpu import test_wave4_meta_r12 as r12
from tests.cpu.models.test_wave4_muse_fp8 import _round_rows, _tiny_muse
from tests.cpu.test_wave4_meta_r9 import _CpuKernel
from tests.cpu.test_wave4_meta_r13 import _five_updates, _measure

decoder = r10.decoder
norm_kernels = r10.kernels
gate_kernels = r12.kernels


@pytest.mark.parametrize(
    "batch,length,allowed",
    [
        (1, 1024, True),
        (1, 2048, True),
        (2, 1024, True),
        (2, 1025, False),
        (1, 4096, False),
        (1, 8192, False),
        (1, 16384, False),
        (16, 1024, False),
        (8, 2048, False),
    ],
)
def test_capture_limit_counts_the_whole_batch(monkeypatch, batch, length, allowed):
    for flag in ("HALO_MUSE_CUDAGRAPH", "HALO_MUSE_CUDAGRAPH_MAX_TOKENS", "HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS"):
        monkeypatch.delenv(flag, raising=False)
    tokens = batch * length
    assert graphs.allows_muse_graph(tokens, length) is allowed
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", "0")
    assert graphs.allows_muse_graph(tokens, length) is (length <= 2048)
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", "0")
    assert graphs.allows_muse_graph(tokens, length)
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "0")
    assert not graphs.allows_muse_graph(tokens, length)


def test_oversized_graph_never_builds_or_checks_the_layout_guard(decoder, monkeypatch):
    _, backbone, modes, profiles, ws = decoder
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", "16")
    monkeypatch.delenv("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", raising=False)
    args = backbone, modes, profiles, ws, 1 << 30, 0
    with patch.object(graphs, "_LayoutGuard", side_effect=AssertionError("guard created")):
        assert graphs.MuseDecoderGraph.install(*args, tokens=18, seq_len=9) is None
    graph = graphs.MuseDecoderGraph.install(*args)
    x = torch.zeros(2, 9, backbone.config.hidden_size, dtype=torch.bfloat16)
    with patch.object(graph.guard, "valid", side_effect=AssertionError("guard checked")):
        assert graph.forward(backbone, inputs_embeds=x, use_cache=False) is None
    assert not hasattr(backbone, "_halo_muse_graph")


def _graph_budget(decoder, tokens, length):
    model, _, modes, profiles, ws = decoder
    slabs = {m.slab for m in model.modules() if isinstance(m, fp8.MuseFP8Linear)}
    transposes = sum(s.weight.nbytes for s in slabs)
    copies = sum(s.adapter_count * s.weight.size(1) * torch.bfloat16.itemsize for s in slabs) * tokens
    total = 4 * (transposes + copies)
    reader = callback.MemoryReader(lambda: ws.retained_bytes, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    cb = callback.GradientCheckpointingPlanCallback(SimpleNamespace(), total_device_bytes=total, reader=reader)
    cb._measured_tokens, cb._measured_seq_len = tokens, length
    cb._compact_layers = (True,) * len(modes)
    cb._layer_profiles = profiles
    cb.plan = sac.GradientCheckpointingPlan(0, {}, layer_modes=modes)
    cb._fp8_spare_bytes = total
    cb._fp8_workspace = ws
    cb._graph_pending = True
    return cb, transposes, copies


@pytest.mark.parametrize("batch,length", [(1, 4096), (1, 8192), (16, 1024), (8, 2048)])
def test_ineligible_plan_leaves_full_budget_for_frozen_and_dropout_storage(decoder, monkeypatch, batch, length):
    model, backbone, _, _, ws = decoder
    monkeypatch.delenv("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", raising=False)
    cb, transposes, copies = _graph_budget(decoder, batch * length, length)
    cap = 2 * (transposes + copies)
    with patch.object(graphs, "_LayoutGuard", side_effect=AssertionError("guard created")):
        cb._reserve_fp8_storage(model, cap, 0, cb.total_device_bytes, 0)
    assert cb._graph is None and not hasattr(backbone, "_halo_muse_graph")
    assert (ws.retained_bytes, ws.retain_gated_inputs, ws.retain_group_inputs) == (transposes, True, True)
    assert cb._fp8_last_budget == cap


@pytest.mark.parametrize("length", [1024, 2048])
def test_graph_can_only_use_slack_after_both_dropout_groups(decoder, length):
    model, backbone, _, _, ws = decoder
    cb, transposes, copies = _graph_budget(decoder, length, length)
    cost = transposes + copies
    cb._reserve_fp8_storage(model, cost, 0, cb.total_device_bytes, 0)
    assert cb._graph is None and not hasattr(backbone, "_halo_muse_graph")
    assert (ws.retained_bytes, ws.retain_gated_inputs, ws.retain_group_inputs) == (transposes, True, True)


@pytest.mark.parametrize("change", ["limit", "reserve", "resident", "copies", "mode"])
def test_live_graph_yields_to_tighter_limits_without_losing_transposes(decoder, monkeypatch, change):
    model, backbone, modes, profiles, ws = decoder
    cb, transposes, copies = _graph_budget(decoder, 2048, 1024)
    cap = cb.total_device_bytes
    margin = int(cap * sac.DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
    with patch.object(graphs.MuseDecoderGraph, "install", wraps=graphs.MuseDecoderGraph.install) as install:
        cb._reserve_fp8_storage(model, cap, 0, cap, 0)
    install.assert_called_once_with(
        backbone, modes, profiles, ws, cap - margin - transposes - copies, margin, tokens=2048, seq_len=1024
    )
    graph = backbone._halo_muse_graph
    assert cb._graph is graph and ws.retain_gated_inputs and ws.retain_group_inputs
    graph.replay = object()
    if change == "limit":
        monkeypatch.setenv("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", "512")
    elif change == "copies":
        cap = transposes + copies - 1
    elif change == "mode":
        cb._compact_layers = (False,) * len(modes)
    else:
        cap = transposes + copies + graph.reserve
        cb._reserve_fp8_storage(model, cap, transposes, cb.total_device_bytes, 0)
        assert cb._graph is graph
        if change == "resident":
            graph.resident_bytes = graph.reserve + 1
        else:
            cap -= 1
    cb._reserve_fp8_storage(model, cap, transposes, cb.total_device_bytes, 0)
    assert cb._graph is None and graph.replay is None and not hasattr(backbone, "_halo_muse_graph")
    assert ws.retained_bytes == transposes and ws.retain_gated_inputs is (change != "mode")
    assert ws.retain_group_inputs is (change != "copies")


def test_retention_requires_an_unmodified_input_norm():
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layer = sac.plan_layers(model)[0]
    assert sac.supports_fp8_projection_retention(layer)
    with layer.input_layernorm.register_forward_pre_hook(lambda *_: None):
        assert not sac.supports_fp8_projection_retention(layer)
        with pytest.raises(ValueError, match="projection retention"):
            sac.apply_sac_policy(model, (2, 2), fp8_layers=(True, True))
    assert sac.supports_fp8_projection_retention(layer)


@pytest.fixture
def cuda_input_norm(norm_kernels):
    # Dispatch just the input norm to the emulated CUDA kernels. The rest of the decoder runs on CPU.
    def run(*args, **kwargs):
        with norm_kernels:
            return rms.centered_rms_norm(*args, **kwargs)

    return run


@pytest.mark.parametrize("emit_rows", [True, False])
def test_pressure_only_packs_input_norm_backward_and_preserves_forward(cuda_input_norm, monkeypatch, emit_rows):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layer = sac.plan_layers(model)[-1]
    width = layer.input_layernorm.weight.numel()
    x = torch.randn(2, 7, width, dtype=torch.bfloat16, requires_grad=True)
    packed, normed = [], []
    pack = muse._pack_norm_input

    def record(t):
        saved = pack(t)
        if t.data_ptr() == x.data_ptr():
            packed.append(saved)
        return saved

    def input_norm(*args, **kwargs):
        result = cuda_input_norm(*args, **kwargs)
        assert isinstance(result, tuple) is emit_rows
        normed.append(result[0] if emit_rows else result)
        return result

    monkeypatch.setattr(muse, "centered_rms_norm", input_norm)
    monkeypatch.setattr(muse, "_pack_norm_input", record)
    if not emit_rows:
        layer.self_attn.register_forward_pre_hook(lambda *_: None)
    modes = (sac.SAC_NO_CHECKPOINT,) * 2
    sac.apply_sac_policy(model, modes)
    torch.manual_seed(32)
    reference = layer(x)
    sac.apply_sac_policy(model, modes, fp8_layers=(True, True))
    with RecomputeScope():
        layer(x)
    with torch.no_grad():
        layer(x)
    assert not packed
    torch.manual_seed(32)
    actual = layer(x)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    ((q, scales, shape, dtype),) = packed
    assert q.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    assert shape == (14, width) and dtype == x.dtype
    expected_q, expected_scales = _round_rows(x.detach().view(-1, width))
    torch.testing.assert_close((q.float(), scales), (expected_q, expected_scales), rtol=0, atol=0)
    grad = torch.randn_like(x)
    restored = (expected_q * expected_scales).bfloat16().float().view_as(x)
    weight = layer.input_layernorm.weight
    rstd = (x.float().square().mean(-1, keepdim=True) + layer.input_layernorm.eps).rsqrt()
    gw = grad.float() * (1 + weight.float())
    coeff = rstd * rstd * rstd * (gw * restored).sum(-1, keepdim=True) / width
    expected = (gw * rstd - restored * coeff).bfloat16()
    (dx,) = torch.autograd.grad(normed[-1], x, grad)
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)


def test_cuda_probe_credits_both_attention_inputs_only_for_retained_layers(monkeypatch):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    ids = torch.arange(24).view(2, -1)
    original = callback.StepMemoryProbe._measure_pair

    def measure(self, idx, target, run, x, bases):
        # Emulate the device of the profiled input, keeping the GEMM and timer on CPU.
        with patch.object(torch.Tensor, "is_cuda", property(lambda t: t is x)):
            return original(self, idx, target, run, x, bases)

    monkeypatch.setattr(callback.StepMemoryProbe, "_measure_pair", measure)
    profiles = _measure(model, ids)
    budget = sum(p.delta_bytes for p in profiles)
    assert sac.resolve_fp8_retention(profiles, budget) == (profiles, None)
    priced, flags = sac.resolve_fp8_retention(profiles, budget - 1)
    assert flags == (True, True)
    for layer, before, after in zip(sac.plan_layers(model), profiles, priced, strict=True):
        # Four norm inputs and two shared adapter inputs. Attention can still pin the BF16 output.
        extra = ids.numel() * (6 * (layer.self_attn.q_proj.in_features - 4) - 8)
        assert before.fp8_extra_saved_bytes == extra
        assert after.delta_bytes == before.delta_bytes - before.fp8_gate_saved_bytes - extra
        assert after.all_proj_bytes == before.fp8_all_proj_bytes
        assert after.mlp_bytes == before.mlp_bytes - before.fp8_gate_saved_bytes


@pytest.mark.parametrize("last_mode", [sac.SAC_NO_CHECKPOINT, sac.SAC_SELECTIVE_ALL_PROJ])
def test_input_norm_retention_bounds_loss_at_every_optimizer_step(cuda_input_norm, monkeypatch, last_mode):
    monkeypatch.setattr(muse, "centered_rms_norm", cuda_input_norm)
    modes = (sac.SAC_NO_CHECKPOINT, sac.SAC_NO_CHECKPOINT, last_mode)
    reference, grads, rng = _five_updates(modes, False)
    actual, compressed_grads, state = _five_updates(modes, True)
    assert actual.shape == (5,) and torch.equal(state, rng)
    assert torch.equal(actual[0], reference[0]) and torch.isfinite(actual).all()
    assert F.cosine_similarity(grads[0], compressed_grads[0], dim=0) > 0.99
    assert (actual - reference).abs().max() <= 0.002
    assert ((actual - reference).abs() / reference.abs()).max() <= 0.002


def _gated_slab(width):
    base = nn.Linear(width, 48, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), base.weight.numel(), width)
    slab = fp8.pack_muse_fp8_group((base,), ws)
    ws.retain_transposes({slab: [base.weight]}, slab.weight.nbytes)
    return slab


@pytest.mark.parametrize(
    "rank,need_left,need_right", [(16, True, True), (23, True, True), (16, False, True), (23, True, False)]
)
@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("p", [0.0, 0.5])
def test_compact_bf16_backward_rebuilds_in_the_derivative_kernel(gate_kernels, rank, need_left, need_right, silu, p):
    torch.manual_seed(361)
    rows, width = 35, 80
    slab = _gated_slab(width)
    left, right = torch.randn(rows, 2 * width, dtype=torch.bfloat16).chunk(2, dim=1)
    wa = torch.randn(rank, width, dtype=left.dtype)
    wb = torch.randn(slab.weight.size(0), rank, dtype=left.dtype)
    dy = torch.randn(rows, wb.size(0), dtype=left.dtype)
    gate, value = (left, right) if silu else (right, left)
    act = F.silu(gate) if silu else gate.sigmoid()
    product = act * value
    torch.manual_seed(123)
    dropped, mask = (
        torch.ops.aten.native_dropout.default(product, p, True)
        if p
        else (product, torch.ones_like(product, dtype=torch.bool))
    )
    rng = torch.get_rng_state()
    h = dropped @ wa.t()
    reference = torch.addmm(slab.project(product), h, wb.t(), alpha=2.0)
    dh = (dy @ wb) * 2
    dx = slab.input_grad((dy,)) + (dh @ wa) * mask / (1 - p)
    dg = (
        torch.ops.aten.silu_backward.default(dx * value, gate)
        if silu
        else ((dx * value).float() * (act.float() * (1 - act).float())).bfloat16()
    )
    dv = dx * act
    expected = (dg, dv) if silu else (dv, dg)
    expected += (dh.t() @ dropped, (dy.t() @ h) * 2)

    inputs = left.requires_grad_(need_left), right.requires_grad_(need_right), wa.requires_grad_(), wb.requires_grad_()
    torch.manual_seed(123)
    output = fp8.MuseGatedLoRAFunction.apply(*inputs, slab, silu, p, 2.0, True)
    requested = tuple(t for t in inputs if t.requires_grad)
    expected = tuple(g for t, g in zip(inputs, expected, strict=True) if t.requires_grad)
    with gate_kernels, patch.object(fp8, "_gate_activation", side_effect=AssertionError("separate replay")):
        grads = torch.autograd.grad(output, requested, dy)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close((output, grads), (reference, expected), rtol=0, atol=0)


@pytest.mark.parametrize("silu", [True, False])
def test_gate_warmup_covers_both_replay_dtypes_with_and_without_masks(gate_kernels, monkeypatch, silu):
    slab = _gated_slab(80)
    monkeypatch.setattr(fp8, "_gate_tile", fp8._gate_tile.fn)
    for name in ("_gate_dropout_kernel", "_gate_quantize_kernel"):
        monkeypatch.setattr(fp8, name, _CpuKernel(getattr(fp8, name), fp8.tl))
    rng = torch.get_rng_state()
    with gate_kernels, patch.object(fp8, "_gate_backward", wraps=fp8._gate_backward) as backward:
        fp8.warm_muse_fp8_kernels(slab, 2, silu=silu, rank=16)
    variants = {
        (call.args[0].dtype, call.args[6] is not None, call.kwargs.get("dropped") is not None)
        for call in backward.call_args_list
    }
    assert variants == {
        (dtype, mask, replay)
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for mask in (False, True)
        for replay in (False, True)
    }
    assert torch.equal(rng, torch.get_rng_state())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
