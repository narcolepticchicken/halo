"""CPU execution of Nemotron's throughput kernels and their backward passes."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer, NemotronHMLP, NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, _shared_overlap_active
from halo.kernels import (
    fused_add_rms_norm,
    grouped_mm,
    head_logprobs,
    mamba_chunk_scan,
    moe_route_sort,
    sigmoid_routing,
    squared_relu,
)
from halo.models.families import nemotron_h
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm
from tests.cpu.test_wave4_nemotron_r1 import _cpu_kernels, _scan_reference
from tests.cpu.test_wave4_nemotron_r2 import _head_on_cpu, _norm_on_cpu


@pytest.mark.parametrize(
    "rows,top_k,experts,distributed,expected_launches",
    [
        (1, 3, 32, False, 2),
        (1638, 5, 129, False, 2),
        (1024, 8, 256, False, 2),
        (1025, 8, 256, False, 3),
        (53, 7, 257, False, 3),
        (243, 6, 71, True, 3),
    ],
)
def test_route_sort_boundaries_and_gradients(monkeypatch, rows, top_k, experts, distributed, expected_launches):
    launches = _cpu_kernels(monkeypatch, moe_route_sort)
    gen = torch.Generator().manual_seed(318)
    ids = torch.randint(experts, (rows, top_k), generator=gen)
    ids[::3, :2] = experts - 1
    counts = None
    if distributed:
        ids[::4, 1] = -1
        counts = tuple(torch.bincount(ids[ids >= 0], minlength=experts).tolist())
    gates = torch.randn(top_k, rows, generator=gen).T.requires_grad_()
    ref = moe_route_sort._argsort_routing(ids, gates.bfloat16(), experts, counts)
    actual = moe_route_sort._counting_sort(ids, gates, experts, counts, torch.bfloat16)
    assert len(launches) == expected_launches
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    dy = torch.randn(ref[1].numel(), 2, generator=gen).bfloat16()[:, 1]
    torch.testing.assert_close(
        torch.autograd.grad(actual[1], gates, dy), torch.autograd.grad(ref[1], gates, dy), atol=0, rtol=0
    )


@pytest.mark.parametrize("invalid", [-1, 47, 2**35])
def test_local_sort_rejects_nonlocal_ids_before_placement(monkeypatch, invalid):
    launches = _cpu_kernels(monkeypatch, moe_route_sort)
    ids = torch.zeros(207, 5, dtype=torch.long)
    ids[-1, -1] = invalid
    with pytest.raises(RuntimeError, match=moe_route_sort.NONLOCAL_EXPERT_ID_MESSAGE):
        moe_route_sort._counting_sort(ids, torch.ones(ids.shape), 47, None)
    assert len(launches) == 1


def test_sort_warmup_covers_local_and_distributed_launches(monkeypatch):
    launches = _cpu_kernels(monkeypatch, moe_route_sort)
    monkeypatch.setattr(moe_route_sort, "sort_routing_by_expert", moe_route_sort._counting_sort)
    moe_route_sort.warm_route_sort_kernels(6, 89, torch.device("cpu"), torch.bfloat16)
    warm = launches.copy()
    launches.clear()
    for rows in (7, 1234, 1456):
        ids = torch.arange(rows * 6).view(rows, 6) % 89
        moe_route_sort._counting_sort(ids, torch.ones(ids.shape), 89, None, torch.bfloat16)
    assert launches and all(launch in warm for launch in launches)


def _grouped_cpu_kernels(monkeypatch):
    launches = _cpu_kernels(monkeypatch, grouped_mm)
    tl = grouped_mm.tl
    load = tl.load
    tl.load = lambda *args, eviction_policy=None, **kwargs: load(*args, **kwargs)
    tl.bfloat16 = torch.bfloat16
    tl.max = torch.amax
    tl.dot = lambda a, b, acc: acc + a.float() @ b.float()
    monkeypatch.setattr(grouped_mm, "_device_major_and_sms", lambda _: (9, 3))
    monkeypatch.setattr(grouped_mm, "nemotron_scan_kernel_enabled", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    return launches


def test_grouped_tiles_aligned_shared_storage_and_empty_experts(monkeypatch):
    _grouped_cpu_kernels(monkeypatch)
    offs = torch.tensor([0, 3, 12, 12, 13, 13, 22], dtype=torch.int32)
    tiles = grouped_mm.build_grouped_m_tiles(offs, 22, block_m=4)
    assert len({t.untyped_storage().data_ptr() for t in tiles}) == 1
    assert all(t.data_ptr() % 16 == 0 for t in tiles)
    expert, start, count, total = tiles
    n = total.item()
    assert n == 8
    assert expert[:n].tolist() == [1, 2, 2, 2, 4, 6, 6, 6]
    assert start[:n].tolist() == [0, 3, 7, 11, 12, 13, 17, 21]
    assert count[:n].tolist() == [3, 4, 4, 1, 1, 4, 4, 1]


@pytest.mark.parametrize(
    "hidden,intermediate,train",
    [(256, 128, ("x",)), (139, 133, ("x", "up", "down")), (128, 17, ("down",)), (19, 128, ("up",)), (16, 11, ())],
)
def test_grouped_ffn_epilogues_and_gradients(monkeypatch, hidden, intermediate, train):
    launches = _grouped_cpu_kernels(monkeypatch)
    gen = torch.Generator().manual_seed(212)
    offs = torch.tensor([0, 2, 71, 71, 73, 74, 80, 80, 81])

    def sample(name, *shape):
        x = torch.randint(-4, 5, shape, generator=gen).bfloat16() / 8
        return x.requires_grad_(name in train or not train)

    x = sample("x", offs[-1].item(), hidden)
    up = sample("up", len(offs), hidden, intermediate)
    down = sample("down", len(offs), intermediate, hidden)
    empty = torch.empty
    allocations = []

    def record(shape, **kwargs):
        allocations.append(shape)
        return empty(shape, **kwargs)

    with monkeypatch.context() as track, torch.set_grad_enabled(bool(train)):
        track.setattr(torch, "empty", record)
        actual = grouped_mm.grouped_squared_relu_ffn(x, up, down, offs)
    assert allocations.count((len(x), intermediate)) == 1 + int("x" in train or "up" in train)
    pre = _reference_grouped_mm(x, up, offs.int())
    ref = _reference_grouped_mm(pre.relu().square(), down, offs.int())
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    if train:
        inputs = tuple(t for t in (x, up, down) if t.requires_grad)
        dy = torch.randn(hidden, generator=gen).bfloat16().expand_as(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(ref, inputs, dy), atol=0, rtol=0
        )
    else:
        assert not actual.requires_grad
    assert len(launches) == 3 + int("x" in train or "up" in train) + int("x" in train)


@pytest.mark.parametrize("hidden,intermediate", [(16, 24), (11, 13)])
def test_grouped_warmup_covers_weight_strides_without_recompiling(monkeypatch, hidden, intermediate):
    launches = _grouped_cpu_kernels(monkeypatch)
    monkeypatch.setattr(grouped_mm, "_warmed_keys", set())
    zeros, full = torch.zeros, torch.full
    monkeypatch.setattr(torch, "zeros", lambda *args, device, **kw: zeros(*args, **kw))
    monkeypatch.setattr(torch, "full", lambda *args, device, **kw: full(*args, **kw))
    gemm = grouped_mm._launch_sm90_1x1_grouped_mm
    layouts = []

    def record(a, b, tiles, **kwargs):
        layouts.append((b.stride(), b.untyped_storage().nbytes()))
        return gemm(a, b, tiles, **kwargs)

    monkeypatch.setattr(grouped_mm, "_launch_sm90_1x1_grouped_mm", record)
    for _ in range(2):
        grouped_mm.warm_sm90_grouped_mm_kernels(
            torch.device("cuda"), num_experts=9, hidden_size=hidden, intermediate_size=intermediate
        )
    assert len(launches) == 5
    assert [kw["EPILOGUE"] for _, kw in launches[1:]] == [1, 0, 2, 0]
    assert [s[1:] for s, _ in layouts] == [(intermediate, 1), (hidden, 1), (1, hidden), (1, intermediate)]
    size = hidden * intermediate
    assert all(s[0] % 16 == size % 16 for s, _ in layouts)
    assert all(n == 2 * size * (1 if size % 16 == 0 else 9) for _, n in layouts)


@pytest.mark.parametrize("frozen", [False, True])
def test_scan_ragged_wide_heads_and_compact_projection(monkeypatch, frozen):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(373)
    batch, heads, width, chunk, length = 2, 3, 67, 35, 71
    x = torch.randn(batch, length, heads, width, generator=gen).requires_grad_()
    dt = (torch.randn(batch, length, heads, generator=gen) - 2).requires_grad_()
    b, c = ((torch.randn(batch, length, 1, 5, generator=gen) * 0.3).requires_grad_() for _ in range(2))
    a = (-torch.rand(heads, generator=gen)).requires_grad_(not frozen)
    d, bias = (torch.rand(heads, generator=gen).requires_grad_(not frozen) for _ in range(2))
    seq = torch.stack((torch.arange(length) // 47, torch.arange(length) // 29)).int()
    inputs = tuple(t for t in (x, dt, a, b, c, d, bias) if t.requires_grad)
    dy = torch.randn(x.shape, generator=gen)
    reference = _scan_reference(x, dt, a, b, c, d, bias, seq)
    expected = reference, torch.autograd.grad(reference, inputs, dy)

    # Three chunks padded to two 32-wide subtiles apiece, with no projection for chunk zero.
    budget = 4 * batch * (3 * 64**2 + (length - chunk) * heads * width)
    for limit in (budget, budget - 1):
        launches.clear()
        monkeypatch.setattr(mamba_chunk_scan, "MAX_SCAN_AUX_BYTES", limit)
        out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
            x, dt, a, b, c, chunk, d, bias, None, True, (0.0, float("inf")), seq, return_final_states=False
        )
        actual = out, torch.autograd.grad(out, inputs, dy)
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)
        assert dict(launches)["_chunk_bwd_dx_kernel"]["HAS_SAVED_Y_OFF"] == (frozen and limit == budget)


@pytest.mark.parametrize("length", [0, 39])
def test_scan_recurrent_state_gradients(monkeypatch, length):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(902)
    x = torch.randn(1, length, 2, 3, generator=gen).requires_grad_()
    dt = torch.randn(1, length, 2, generator=gen).requires_grad_()
    b, c = (torch.randn(1, length, 1, 4, generator=gen).requires_grad_() for _ in range(2))
    init = torch.randn(1, 2, 3, 4, generator=gen).requires_grad_()
    args = x, dt, -torch.ones(2), b, c, 35, torch.ones(2), torch.zeros(2), init, True, (0.0, float("inf"))
    out, final = mamba_chunk_scan.mamba_grouped_chunk_scan(*args)
    if length:
        ref_out, ref_final = nemotron_h._grouped_chunk_scan_eager(*args)
    else:
        ref_out, ref_final = x, init
    torch.testing.assert_close((out, final), (ref_out, ref_final), atol=5e-6, rtol=1e-5)
    grad = tuple(torch.randn(t.shape, generator=gen) for t in (out, final))
    inputs = (x, init)
    torch.testing.assert_close(
        torch.autograd.grad((out, final), inputs, grad),
        torch.autograd.grad((ref_out, ref_final), inputs, grad),
        atol=5e-6,
        rtol=1e-5,
    )


def test_scan_model_warmup_covers_both_head_split_regimes(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    monkeypatch.setattr(mamba_chunk_scan, "_warmed_keys", set())
    kwargs = {"heads": 2, "head_dim": 3, "state_size": 4, "groups": 1, "chunk_size": 5, "dtypes": (torch.float32,) * 2}
    device = torch.device("cpu")
    mamba_chunk_scan.warm_mamba_chunk_scan_kernels(device, softplus_only=True, **kwargs)
    warm = launches.copy()
    assert [kw["DT_SOFTPLUS"] for name, kw in warm if name == "_chunk_cumsum_fwd_kernel"] == [True] * 6
    launches.clear()
    mamba_chunk_scan.warm_mamba_chunk_scan_kernels(device, softplus_only=True, **kwargs)
    assert not launches
    gen = torch.Generator().manual_seed(485)
    length = mamba_chunk_scan._DG_SPLIT_CHUNK_THRESHOLD * 5
    x = torch.randn(1, length, 2, 3, generator=gen).requires_grad_()
    dt = torch.randn(1, length, 2, generator=gen).requires_grad_()
    b, c = (torch.randn(1, length, 1, 4, generator=gen).requires_grad_() for _ in range(2))
    a, d, bias = -torch.ones(2), torch.ones(2), torch.zeros(2)
    out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        x, dt, a, b, c, 5, d, bias, None, True, (0.0, float("inf")), return_final_states=False
    )
    ref = _scan_reference(x, dt, a, b, c, d, bias, None)
    inputs = (x, dt, b, c)
    actual = out, torch.autograd.grad(out.sum(), inputs)
    expected = ref, torch.autograd.grad(ref.sum(), inputs)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)
    assert launches and all(launch in warm for launch in launches)


def _routing_on_cpu(monkeypatch):
    launches = _cpu_kernels(monkeypatch, sigmoid_routing)
    sigmoid_routing.tl.math = SimpleNamespace(div_rn=torch.div)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    return launches


def _routing_layer(experts, top_k):
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    layer.num_experts, layer.top_k = experts, top_k
    layer.n_group = layer.topk_group = 1
    layer.norm_topk_prob = True
    layer.routed_scaling_factor = 2.5
    layer.gate = nn.Module()
    layer.gate.register_buffer("e_score_correction_bias", torch.linspace(-0.2, 0.2, experts))
    layer._forced_topk_indices = None
    return layer


@pytest.mark.parametrize("experts,top_k", [(4, 1), (19, 3), (127, 6), (128, 6), (256, 16)])
@pytest.mark.parametrize("broadcast", [False, True])
def test_sigmoid_routing_selection_normalization_and_gradient(monkeypatch, experts, top_k, broadcast):
    layer = _routing_layer(experts, top_k)
    gen = torch.Generator().manual_seed(463)
    logits = torch.randn(23, experts, generator=gen)
    # Saturated, all-zero, and tied probabilities. Some of the highest logits lose on the bias alone.
    logits[0].fill_(-120)
    logits[1].fill_(95)
    logits[2].zero_()
    logits[3] = torch.linspace(0.25, -0.25, experts)
    layer.gate.e_score_correction_bias[: experts // 2] = 0.15
    logits.requires_grad_()
    ids, expected = layer.route_tokens_to_experts(logits)
    dy = torch.randn(len(logits), 2 * top_k, generator=gen)[:, 1::2]
    if broadcast:
        dy = dy[0, 0].expand_as(expected)
    reference_grad = torch.autograd.grad(expected, logits, dy)[0]
    launches = _routing_on_cpu(monkeypatch)
    actual_ids, actual = layer.route_tokens_to_experts(logits)
    dx = torch.autograd.grad(actual, logits, dy)[0]
    assert [name for name, _ in launches] == ["_selection_kernel", "_gate_fwd_kernel", "_gate_bwd_kernel"]
    assert torch.equal(actual_ids, ids)
    # The CPU sum may use a different reduction tree for the zero-padded final lanes.
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=5e-7)
    torch.testing.assert_close(dx, reference_grad, atol=2e-7, rtol=5e-7)
    assert not dx.masked_fill(torch.zeros_like(dx, dtype=torch.bool).scatter_(1, ids, True), 0).any()
    with torch.no_grad():
        inference_ids, inference = layer.route_tokens_to_experts(logits)
    assert torch.equal(inference_ids, ids) and torch.equal(inference, actual)


@pytest.mark.parametrize("case", ["replay", "transient", "groups", "unnormalized", "noncontiguous", "large_k", "wide"])
def test_sigmoid_routing_fallbacks_keep_bias_and_replay(monkeypatch, case):
    experts = 258 if case == "wide" else 32
    k = 17 if case == "large_k" else 3
    layer = _routing_layer(experts, k)
    gen = torch.Generator().manual_seed(599)
    logits = torch.randn(9, experts, generator=gen)
    if case == "noncontiguous":
        logits = logits.T.contiguous().T
    elif case == "groups":
        layer.n_group = 2
    elif case == "unnormalized":
        layer.norm_topk_prob = False
    elif case == "transient":
        layer.balancing_biases = torch.randn(experts, generator=gen)
    elif case == "replay":
        layer._forced_topk_indices = torch.arange(k).expand(len(logits), k)
        layer._forced_cursor = layer._forced_consumed_total = 0
        layer._replay_flip_counts = None
    logits.requires_grad_()
    ref_ids, ref = layer.route_tokens_to_experts(logits)
    launches = _routing_on_cpu(monkeypatch)
    ids, y = layer.route_tokens_to_experts(logits)
    assert not launches
    assert torch.equal(ids, ref_ids) and torch.equal(ref, y)
    dy = torch.randn(y.shape, generator=gen)
    assert torch.equal(torch.autograd.grad(ref, logits, dy)[0], torch.autograd.grad(y, logits, dy)[0])
    if case == "replay":
        assert torch.equal(ids, layer._forced_topk_indices)
        assert layer._forced_consumed_total == 2 * len(logits)


def test_local_shared_expert_stream_policy_and_derivatives(monkeypatch):
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    assert not _shared_overlap_active(1, 4096) and _shared_overlap_active(1, 4097)
    assert not _shared_overlap_active(2, 4097)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    assert not _shared_overlap_active(1, 4097)
    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "1")
    assert _shared_overlap_active(1, 1) and _shared_overlap_active(2, 1)
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS")
    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "0")
    assert not _shared_overlap_active(1, 4097)
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("allocated a side stream"))
    x = torch.linspace(-1, 1, 27).view(1, 9, 3).requires_grad_()
    a, b = torch.tensor([1.25, 2.0], requires_grad=True).unbind()
    layer = SimpleNamespace(ep_size=1, _dispatch_compute_combine=lambda flat, *_: flat * a)
    y = EPMoELayerBase._dispatch_compute_combine_shared(
        layer, x.flatten(0, 1), None, None, x.dtype, x.shape, lambda: x.square() * b
    )
    ref = a * x + b * x.square()
    assert torch.equal(y, ref)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, a, b)), torch.autograd.grad(ref.sum(), (x, a, b)), atol=0, rtol=0
    )


@pytest.mark.parametrize("latent", [None, 12])
def test_nemotron_moe_projections_and_shared_mlp(monkeypatch, latent):
    torch.manual_seed(316)
    config = NemotronHConfig(**(TINY_NEMOTRON_H_CONFIG | {"moe_latent_size": latent, "mlp_bias": True}))
    block = NemotronHMoE(config)
    layer = EPNemotronHMoELayer(block, single_process_ep_config(config.n_routed_experts))
    mlp = layer.shared_experts
    x = torch.randn(2, 3, config.hidden_size, requires_grad=True)
    flat = x.flatten(0, 1)
    modules = (mlp, layer.fc1_latent_proj, layer.fc2_latent_proj)
    inputs = (x, *(p for module in modules for p in module.parameters()))
    dy = torch.randn_like(x)
    ref = layer.fc2_latent_proj(layer.fc1_latent_proj(flat) * 0.75).view_as(x)
    ref = ref + nemotron_h.UPSTREAM_MLP_FORWARD(mlp, x)
    dx = torch.autograd.grad(ref, inputs, dy)
    monkeypatch.setattr(NemotronHMLP, "forward", nemotron_h.UPSTREAM_MLP_FORWARD)
    nemotron_h._patch_nemotron_mlp()
    monkeypatch.setattr(EPMoELayerBase, "_dispatch_compute_combine", lambda self, t, *_: t * 0.75)
    launches = _cpu_kernels(monkeypatch, squared_relu)
    squared_relu.tl.static_range = range
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_KERNEL", "1")
    call = nn.Module.__call__
    observed = []

    def record(module, *args, **kw):
        observed.append(module)
        return call(module, *args, **kw)

    monkeypatch.setattr(nn.Module, "__call__", record)
    actual = layer._dispatch_compute_combine(flat, None, None, x.dtype).view_as(x)
    actual = actual + layer._shared_expert_output(x)
    assert not set(observed).intersection((*modules, mlp.up_proj, mlp.down_proj))
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy), dx, atol=0, rtol=0)
    assert [name for name, _ in launches] == ["_squared_relu_fwd_kernel", "_squared_relu_bwd_kernel"]

    # Register hooks after adoption: both the parent and the projection must resume their module calls.
    with (
        mlp.register_forward_hook(lambda _m, _args, out: out + 1),
        mlp.up_proj.register_forward_hook(lambda _m, _args, out: out - 2),
    ):
        hooked = layer._shared_expert_output(x)
        expected = mlp.down_proj(mlp.up_proj(x).relu().square()) + 1
        torch.testing.assert_close(hooked, expected, atol=0, rtol=0)
    with layer.fc1_latent_proj.register_forward_pre_hook(lambda _m, args: (args[0] * 3,)):
        assert torch.equal(nemotron_h.nemotron_projection(layer.fc1_latent_proj, flat), layer.fc1_latent_proj(flat))


def test_projection_preserves_global_backward_and_custom_calls(monkeypatch):
    torch.manual_seed(672)
    proj = nn.Linear(5, 4)
    x = torch.randn(2, 5, requires_grad=True)
    grad = torch.randn(2, 4)
    with nn.modules.module.register_module_forward_hook(lambda _m, _args, out: out + 1):
        assert torch.equal(nemotron_h.nemotron_projection(proj, x), proj(x))
    with proj.register_full_backward_hook(lambda _m, incoming, _out: (incoming[0] * 3,)):
        dx = torch.autograd.grad(nemotron_h.nemotron_projection(proj, x), x, grad)[0]
        assert torch.equal(dx, (grad @ proj.weight) * 3)
    monkeypatch.setattr(proj, "forward", lambda tensor: tensor + 3)
    assert torch.equal(nemotron_h.nemotron_projection(proj, x), x + 3)


def test_model_warmup_uses_live_bank_and_mixer_layouts(monkeypatch):
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    block = NemotronHMoE(cfg).bfloat16()
    other = NemotronHMoE(cfg).bfloat16()
    ep = EPNemotronHMoELayer(other, single_process_ep_config(cfg.n_routed_experts))
    mixer = NemotronHMamba2Mixer(cfg, layer_idx=0).bfloat16()
    mixer2 = NemotronHMamba2Mixer(cfg, layer_idx=0).bfloat16()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device = torch.device("cuda", 0)
    monkeypatch.setattr(nemotron_h, "current_device", lambda: device)
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_KERNEL", "1")
    calls = {}
    for name in (
        "warm_sigmoid_routing",
        "warm_sm90_grouped_mm_kernels",
        "warm_squared_relu_kernels",
        "warm_mamba_chunk_scan_kernels",
        "warm_gated_rms_norm_kernels",
        "warm_frozen_causal_conv1d_kernels",
    ):
        monkeypatch.setattr(nemotron_h, name, lambda *a, name=name, **kw: calls.setdefault(name, []).append((a, kw)))
    nemotron_h._warm_model_experts(nn.ModuleList([block, ep]))
    assert calls["warm_sigmoid_routing"] == [((device, cfg.n_routed_experts, cfg.num_experts_per_tok), {})]
    assert calls["warm_sm90_grouped_mm_kernels"] == [
        (
            (device,),
            {
                "num_experts": cfg.n_routed_experts,
                "hidden_size": cfg.moe_latent_size,
                "intermediate_size": cfg.moe_intermediate_size,
            },
        )
    ]
    assert {kwargs["widths"][0] for _, kwargs in calls["warm_squared_relu_kernels"]} == {
        cfg.moe_intermediate_size,
        cfg.moe_shared_expert_intermediate_size,
    }
    nemotron_h._warm_model_mamba_scan(nn.ModuleList([mixer, mixer2]))
    [(args, kwargs)] = calls["warm_mamba_chunk_scan_kernels"]
    assert args == (device,) and kwargs["dtypes"] == (torch.bfloat16,) and kwargs["softplus_only"]
    assert kwargs["heads"] == mixer.num_heads and kwargs["chunk_size"] == mixer.chunk_size
    nemotron_h._warm_model_mamba_scan(mixer.float())
    assert set(calls["warm_mamba_chunk_scan_kernels"][-1][1]["dtypes"]) == {torch.float32, torch.bfloat16}


def test_repeat_load_skips_same_head_norm_and_gate_binaries(monkeypatch):
    device = torch.device("cpu")
    head = _head_on_cpu(monkeypatch)
    norm = _norm_on_cpu(monkeypatch)
    for warm in (
        head_logprobs.warm_frozen_head_logprobs_kernels,
        fused_add_rms_norm.warm_add_rms_norm_kernels,
        sigmoid_routing.warm_sigmoid_routing,
    ):
        warm.cache_clear()
    for _ in range(2):
        head_logprobs.warm_frozen_head_logprobs_kernels(device, torch.float32)
    gates = _routing_on_cpu(monkeypatch)
    for _ in range(2):
        sigmoid_routing.warm_sigmoid_routing(device, 53, 6)
        for final in (False, True):
            fused_add_rms_norm.warm_add_rms_norm_kernels(device, 47, torch.bfloat16, torch.float32, final=final)
    assert len(head) == 2 and len(gates) == 3
    assert len(norm) == 8
    warmed = gates.copy()
    gates.clear()
    logits = torch.randn(9, 53, generator=torch.Generator().manual_seed(316), requires_grad=True)
    _, weights = _routing_layer(53, 6).route_tokens_to_experts(logits)
    torch.autograd.grad(weights.sum(), logits)
    assert gates == warmed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
