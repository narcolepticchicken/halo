"""CPU execution of the packed scan, local MoE, LoRA and Offline GRPO dispatch paths."""

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import NemotronHConfig

from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, _shared_overlap_active
from halo.kernels import (
    causal_conv1d_frozen,
    gated_rms_norm,
    grouped_mm,
    mamba_chunk_scan,
    moe_permute,
    moe_route_sort,
)
from halo.models.families import nemotron_h
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.optimizers import adamw_bf16
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm
from tests.cpu.test_wave4_nemotron_r1 import _conv_reference, _cpu_kernels, _scan_reference
from tests.cpu.test_wave4_nemotron_r3 import _grouped_cpu_kernels


@pytest.mark.parametrize(
    "length,chunk,packed,train_static", [(167, 128, True, False), (99, 63, False, True), (257, 128, True, True)]
)
def test_combined_scan_matches_token_recurrence(monkeypatch, length, chunk, packed, train_static):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(273)
    batch, heads, dim, groups, size = 2, 4, 3, 2, 5
    width = heads * dim + 2 * groups * size
    conv = torch.randn(batch, length, width + 3, generator=gen)[..., 1:-2].requires_grad_()
    dt = (torch.randn(batch, length, heads, generator=gen) - 2).requires_grad_()
    a = (-torch.rand(heads, generator=gen)).requires_grad_(train_static)
    d, bias = (torch.rand(heads, generator=gen, requires_grad=train_static) for _ in range(2))
    seq = (torch.arange(batch * length).view(batch, length) // 43).int() if packed else None
    inputs = (conv, dt, a, d, bias) if train_static else (conv, dt)
    x, b, c = conv.split((heads * dim, groups * size, groups * size), dim=-1)
    reference = _scan_reference(
        x.unflatten(-1, (heads, dim)),
        dt,
        a,
        b.unflatten(-1, (groups, size)),
        c.unflatten(-1, (groups, size)),
        d,
        bias,
        seq,
    )
    dy = torch.randn(batch, length, heads, dim * 2, generator=gen)[..., ::2]
    expected = torch.autograd.grad(reference, inputs, dy)
    actual, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        conv,
        dt,
        a,
        None,
        None,
        chunk,
        d,
        bias,
        None,
        True,
        (0.0, float("inf")),
        seq,
        return_final_states=False,
        conv_layout=(groups, size),
    )
    launches.clear()
    grads = torch.autograd.grad(actual, inputs, dy)
    assert len(launches) == 6 + int(train_static)
    torch.testing.assert_close((actual, grads), (reference, expected), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("length", [0, 73])
def test_combined_bf16_gradient_is_identical_to_separate_inputs(monkeypatch, length):
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(7)
    conv = torch.randn(1, length, 19, generator=gen).bfloat16().requires_grad_()
    dt = torch.randn(1, length, 3, generator=gen).bfloat16().requires_grad_()
    a, d, bias = -torch.ones(3), torch.ones(3), torch.zeros(3)
    x, b, c = conv.split((9, 5, 5), dim=-1)
    common = (35, d, bias, None, True, (0.0, float("inf")))
    ref, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        x.unflatten(-1, (3, 3)), dt, a, b.unsqueeze(2), c.unsqueeze(2), *common, return_final_states=False
    )
    out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        conv, dt, a, None, None, *common, return_final_states=False, conv_layout=(1, 5)
    )
    dy = torch.randn(out.shape, generator=gen)
    actual = torch.autograd.grad(out, (conv, dt), dy)
    expected = torch.autograd.grad(ref, (conv, dt), dy)
    torch.testing.assert_close((out, actual), (ref, expected), atol=0, rtol=0)


def test_packed_mixer_scan_convolution_and_gated_norm(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    upstream = nemotron_h.nemotron_modeling
    cls = upstream.NemotronHMamba2Mixer
    monkeypatch.setattr(cls, "__init__", nemotron_h.UPSTREAM_MAMBA2_MIXER_INIT)
    monkeypatch.setattr(cls, "forward", nemotron_h.UPSTREAM_MAMBA2_MIXER_FORWARD)
    monkeypatch.setattr(upstream, "mamba2_chunk_scan", nemotron_h._document_chunk_scan)
    monkeypatch.setattr(upstream, "mamba2_split_conv1d_scan_combined", nemotron_h._no_fused_scan)
    monkeypatch.setattr(upstream, "causal_conv1d_fn", _conv_reference)
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_KERNEL", "1")
    nemotron_h._patch_mamba_mixer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(57)
        mixer = cls(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=0).requires_grad_(False)
        mixer.A_log.fill_(-1.0)
        mixer.dt_bias.fill_(-2.0)
        mixer.D.fill_(1.0)
        x = torch.randn(1, 19, mixer.hidden_size, requires_grad=True)
        dy = torch.randn_like(x)
    seq = (torch.arange(19).view(1, -1) // 7).int()
    width = mixer.intermediate_size
    state = mixer.n_groups * mixer.ssm_state_size
    gate, pre, dt = mixer.in_proj(x).split((width, mixer.conv_dim, mixer.num_heads), dim=-1)
    conv = _conv_reference(
        pre.mT, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, activation="silu", seq_idx=seq
    ).mT
    u, b, c = conv.split((width, state, state), dim=-1)
    layout = (mixer.n_groups, mixer.ssm_state_size)
    scan = _scan_reference(
        u.unflatten(-1, (mixer.num_heads, mixer.head_dim)),
        dt,
        -mixer.A_log.exp(),
        b.unflatten(-1, layout),
        c.unflatten(-1, layout),
        mixer.D,
        mixer.dt_bias,
        seq,
    )
    ref = mixer.out_proj(nemotron_h.UPSTREAM_RMS_NORM_GATED_FORWARD(mixer.norm, scan.flatten(2), gate))
    expected = torch.autograd.grad(ref, x, dy)
    scans = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    norms = _cpu_kernels(monkeypatch, gated_rms_norm)
    gated_rms_norm.tl.num_programs = lambda _: torch.tensor(x.shape[1])
    convs = _cpu_kernels(monkeypatch, causal_conv1d_frozen)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    out = mixer(x, seq_idx=seq)
    scans.clear()
    actual = torch.autograd.grad(out, x, dy)
    assert (len(scans), len(norms), len(convs)) == (6, 2, 1)
    torch.testing.assert_close((out, actual), (ref, expected), atol=5e-6, rtol=1e-5)


def test_scan_warms_combined_layout_once(monkeypatch):
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    monkeypatch.setattr(mamba_chunk_scan, "_warmed_keys", set())
    kwargs = {
        "heads": 3,
        "head_dim": 3,
        "groups": 1,
        "state_size": 5,
        "chunk_size": 35,
        "dtypes": (torch.bfloat16,),
        "softplus_only": True,
        "combined_input": True,
    }
    mamba_chunk_scan.warm_mamba_chunk_scan_kernels(torch.device("cpu"), **kwargs)
    assert sum(name == "_chunk_bwd_dG_kernel" for name, _ in launches) == 6
    launches.clear()
    mamba_chunk_scan.warm_mamba_chunk_scan_kernels(torch.device("cpu"), **kwargs)
    assert not launches


def test_grouped_schedule_survives_repeated_backward_and_partial_last_group(monkeypatch):
    launches = _grouped_cpu_kernels(monkeypatch)
    gen = torch.Generator().manual_seed(5)
    offs = torch.tensor([0, 65, 66, 66, 130, 131, 131, 132], dtype=torch.int32)

    def sample(*shape):
        return torch.randint(-4, 5, shape, generator=gen).bfloat16() / 8

    x = sample(132, 141)[:, 1:-1].requires_grad_()
    up, down = sample(8, 139, 133), sample(8, 133, 139)
    out = grouped_mm.grouped_squared_relu_ffn(x, up, down, offs)
    pre = _reference_grouped_mm(x, up, offs)
    ref = _reference_grouped_mm(pre.relu().square(), down, offs)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    for retained in (True, False):
        dy = sample(132, 278)[:, ::2]
        actual = torch.autograd.grad(out, x, dy, retain_graph=retained)
        expected = torch.autograd.grad(ref, x, dy, retain_graph=retained)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(launches) == 7
    assert sum(name == "_build_m_tiles_kernel" for name, _ in launches) == 1
    columns = tuple(col.clone() for col in grouped_mm.build_grouped_m_tiles(offs, len(x)))
    grad = sample(132, 133)
    dx, _ = grouped_mm.grouped_mm_grads(x, up, grad, offs, True, False, tiles=columns)
    torch.testing.assert_close(dx, _reference_grouped_mm(grad, up.mT, offs), atol=0, rtol=0)


@pytest.mark.parametrize(
    "weight_grad,weight_dtype", [(True, torch.bfloat16), (True, torch.float32), (False, torch.bfloat16)]
)
def test_unpermute_weight_gradient_rounds_once(monkeypatch, weight_grad, weight_dtype):
    _cpu_kernels(monkeypatch, moe_permute)
    moe_permute.tl.static_range = range
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    gen = torch.Generator().manual_seed(61)
    x = torch.randn(4, 1031, generator=gen).bfloat16().requires_grad_()
    weights = torch.tensor([0.2, 0.7, 0.3, 0.8], dtype=weight_dtype, requires_grad=weight_grad)
    idx = torch.tensor([0, 1, 1, 0])
    inv = torch.tensor([[0, 3], [1, 2]])
    y = moe_permute.MoEWeightedUnpermute.apply(x, weights, idx, inv)
    dy = torch.randn(2, 2062, generator=gen).bfloat16()[:, ::2]
    y.backward(dy)
    gathered = dy[idx].float()
    torch.testing.assert_close(x.grad, (weights.float()[:, None] * gathered).bfloat16(), atol=0, rtol=0)
    if weight_grad:
        torch.testing.assert_close(weights.grad, (x.float() * gathered).sum(1).to(weight_dtype), atol=1e-5, rtol=1e-6)
    else:
        assert weights.grad is None


@pytest.mark.parametrize("mode", ["local", "distributed", "empty"])
def test_rounded_gate_gradient_in_original_order(monkeypatch, mode):
    launches = _cpu_kernels(monkeypatch, moe_route_sort)
    monkeypatch.setattr(moe_route_sort, "sort_routing_by_expert", moe_route_sort._counting_sort)
    moe_route_sort.warm_route_sort_kernels(3, 32, torch.device("cpu"), torch.bfloat16)
    warmed = launches.copy()
    ids = torch.arange(1101).view(-1, 3) % 32
    counts = None
    if mode != "local":
        ids[::2, 1] = -1
        if mode == "empty":
            ids.fill_(-1)
        counts = tuple(torch.bincount(ids[ids >= 0], minlength=32).tolist())
    gates = torch.linspace(0, 1, ids.numel()).view_as(ids).requires_grad_()
    sorted_gates = moe_route_sort._counting_sort(ids, gates, 32, counts, torch.bfloat16)[1]
    ref = moe_route_sort._argsort_routing(ids, gates.bfloat16(), 32, counts)[1]
    dy = torch.linspace(-1, 1, 2 * ref.numel()).bfloat16()[1::2]
    launches.clear()
    grad = torch.autograd.grad(sorted_gates, gates, dy)
    assert len(launches) == int(mode != "empty") and all(item in warmed for item in launches)
    torch.testing.assert_close(grad, torch.autograd.grad(ref, gates, dy), atol=0, rtol=0)


def test_long_local_training_uses_one_stream_unless_explicitly_enabled(monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("unexpected side stream"))
    x = torch.linspace(-1, 1, 5000).view(1, -1, 1).requires_grad_()
    layer = SimpleNamespace(training=True, ep_size=1, _dispatch_compute_combine=lambda flat, *_: flat * 2)
    y = EPMoELayerBase._dispatch_compute_combine_shared(layer, x.flatten(0, 1), None, None, x.dtype, x.shape, x.square)
    torch.testing.assert_close(y, 2 * x + x.square())
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], 2 + 2 * x)
    assert not _shared_overlap_active(8, 5000, training=True)
    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "1")
    assert all(_shared_overlap_active(ep, 5000, training=True) for ep in (1, 8))


@pytest.mark.parametrize("ep,profiled", [(1, False), (1, True), (8, False)])
def test_local_dispatch_preserves_load_capture_and_profiling(monkeypatch, ep, profiled):
    seen = []
    dispatcher = DeepEPDispatcher.__new__(DeepEPDispatcher)
    dispatcher._noop = ep == 1

    def dispatch(x, indices, weights, *, owner):
        seen.append("dispatch")
        return x, indices, weights, None, None

    def combine(out, *args, owner):
        seen.append("combine")
        return out

    dispatcher.dispatch, dispatcher.combine = dispatch, combine
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: profiled)
    layer = SimpleNamespace(
        ep_size=ep,
        expert_tp_size=1,
        dispatcher=dispatcher,
        _warm_expert_kernels=lambda *_: seen.append("warm"),
        _record_expert_load=lambda _: seen.append("load"),
        _capture_routing=True,
        _captured_routing_chunks=[],
        _perf=torch.profiler.record_function,
        _rank_uniform_dispatch_input=lambda flat, _: flat,
        _compute_experts=lambda x, i, w, dtype, recv_counts: x * w,
    )
    x, w = torch.ones(2, 3, requires_grad=True), torch.tensor([[0.2], [0.8]], requires_grad=True)
    indices = torch.tensor([[0], [1]])
    y = EPMoELayerBase._dispatch_compute_combine(layer, x, indices, w, x.dtype)
    assert seen == ["warm", "load"] + (["dispatch", "combine"] if profiled or ep > 1 else [])
    torch.testing.assert_close(layer._captured_routing_chunks[0], indices.short())
    torch.testing.assert_close(torch.autograd.grad(y.sum(), (x, w)), (w.expand_as(x), x.sum(-1, keepdim=True)))


def _graph_size(tensor):
    seen = set()
    pending = [tensor.grad_fn]
    while pending:
        fn = pending.pop()
        if fn is not None and fn not in seen:
            seen.add(fn)
            pending.extend(parent for parent, _ in fn.next_functions)
    return len(seen)


@pytest.mark.parametrize("grad_x", [True, False])
def test_frozen_base_lora_peft_parity_and_hooks(monkeypatch, grad_x):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        config = LoraConfig(r=3, lora_alpha=5, target_modules=["0"])
        layer = get_peft_model(nn.Sequential(nn.Linear(13, 11, bias=False)), config).bfloat16().get_base_model()[0]
        a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
        with torch.no_grad():
            b.normal_(0, 0.2)
        x = torch.randn(2, 7, 26).bfloat16()[..., ::2].requires_grad_(grad_x)
        dy = torch.randn(2, 7, 22).bfloat16()[..., ::2]
    inputs = (x, a, b) if grad_x else (a, b)
    reference = layer(x)
    expected = torch.autograd.grad(reference, inputs, dy)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    actual = nemotron_h._fast_linear_or_lora(layer, x)
    assert _graph_size(actual) < _graph_size(reference)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy), expected, atol=0, rtol=0)
    with layer.lora_B["default"].register_forward_hook(lambda _m, _x, out: out + 1):
        hooked = nemotron_h._fast_linear_or_lora(layer, x)
        assert not torch.equal(actual, hooked)
        torch.testing.assert_close(hooked, layer(x), atol=0, rtol=0)
    layer.enable_adapters(False)
    torch.testing.assert_close(nemotron_h._fast_linear_or_lora(layer, x), layer(x), atol=0, rtol=0)


@pytest.mark.parametrize("packed", [True, False])
def test_attention_flat_token_layout_keeps_gqa_heads(monkeypatch, packed):
    model = SimpleNamespace(
        config=None,
        training=True,
        attention_dropout=0.0,
        head_dim=4,
        scaling=0.5,
        q_proj=nn.Linear(16, 16),
        k_proj=nn.Linear(16, 8),
        v_proj=nn.Linear(16, 8),
        o_proj=nn.Linear(16, 16),
    )
    x = torch.randn(1, 7, 16, requires_grad=True)
    cu = torch.tensor([0, 3, 7] if packed else [0, 7], dtype=torch.int32)
    length = 4 if packed else 7

    def attention(q, k, v, cu_q, cu_k, mq, mk, *, scale, is_causal):
        assert q.shape == (7, 4, 4) and k.shape == v.shape == (7, 2, 4)
        assert torch.equal(cu_q, cu) and torch.equal(cu_k, cu)
        assert mq == mk == length and scale == 0.5 and is_causal
        return q + (k + v).repeat_interleave(2, 1)

    monkeypatch.setattr(nemotron_h, "_supports_nemotron_varlen_attn", lambda *args, **kwargs: True)
    monkeypatch.setattr(nemotron_h, "supports_hopper_fa3_varlen", lambda *_: True)
    monkeypatch.setattr(nemotron_h, "varlen_flash_attention", attention)
    markers = (
        {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": length, "max_length_k": length} if packed else {}
    )
    token = nemotron_h._nemotron_mask_vetted.set(True)
    try:
        out, _ = nemotron_h._nemotron_attention_forward(model, x, **markers)
    finally:
        nemotron_h._nemotron_mask_vetted.reset(token)
    kv = (model.k_proj(x) + model.v_proj(x)).view(1, 7, 2, 4).repeat_interleave(2, 2)
    ref = model.o_proj(model.q_proj(x) + kv.flatten(2))
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x), torch.autograd.grad(ref.sum(), x))


@pytest.mark.parametrize("seq,cu", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("middle", [0, 3])
def test_packed_indices_and_markers_share_aligned_storage(seq, cu, middle):
    ids = torch.arange(21).reshape(3, 7)
    spans = [(1, 5), (2, 2 + middle), (2, 7)]
    markers = SegmentMarkers(seq_idx=seq, cu_seq_lens=cu)
    packed = build_packed_rows(ids, spans, [2, 0, 1], markers)
    positions = torch.cat([torch.arange(hi - lo) for lo, hi in spans])[None, :]
    ref = packed_row_segment_kwargs(positions, markers)
    torch.testing.assert_close(packed.kwargs, ref)
    torch.testing.assert_close(packed.position_ids, positions)
    assert packed.input_ids.tolist() == [[1, 2, 3, 4, *range(9, 9 + middle), 16, 17, 18, 19, 20]]
    assert packed.hidden_index.tolist() == [1, 2, 7 + middle]
    storage = packed.position_ids.untyped_storage().data_ptr()
    assert packed.hidden_index.untyped_storage().data_ptr() == storage
    for value in packed.kwargs.values():
        if torch.is_tensor(value):
            assert value.untyped_storage().data_ptr() == storage and value.data_ptr() % 16 == 0


def test_optimizer_tables_keep_offsets_seeds_and_step_scalars():
    banks = [torch.zeros(64, dtype=torch.bfloat16) for _ in range(4)]
    updates = []
    for seed, start in enumerate((32, 0), start=1):
        tensors = tuple(t[start : start + 16] for t in banks)
        scalars = (0.9, 0.99, 0.1 / seed, 0.25, 1e-8, 1.0, 0.1, 0.01)
        updates.append(adamw_bf16._FusedUpdate(tensors[0], tensors, scalars, seed, adamw_bf16._divisibility(tensors)))
    indices, scalars, programs = adamw_bf16._launch_tables(updates)
    assert programs == 2
    assert indices.tolist() == [[0, 1], [16, 16], [1, 2]] + [[0, -32]] * 4
    torch.testing.assert_close(scalars, torch.tensor([u.hparams for u in updates]).T, atol=0, rtol=0)


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo", "dapo"])
@pytest.mark.parametrize("microbatches", [1, 2])
def test_step_denominator_counts_tokens_only_for_dapo(loss_type, microbatches):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._pp_runner = None
    trainer.max_completion_length = 10
    trainer.loss_type = loss_type
    trainer._replica_mean_across_ranks = lambda x: x
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    batches = [{"group_size": torch.tensor([2, 4]), "_host_row_spans": (1, 2)} for _ in range(microbatches)]
    if loss_type == "dapo":
        for batch in batches:
            batch["completion_attention_mask"] = torch.tensor([[1, 1, 1], [1, 0, 0]])
    actual = trainer._get_num_items_in_batch(batches, torch.device("cpu"))
    assert actual.item() == {"grpo": 0.75, "dr_grpo": 7.5, "dapo": 1.75}[loss_type]
    assert trainer._stashed_host_row_spans == {id(batch): (1, 2) for batch in batches}


@pytest.mark.parametrize("padded", [True, False])
def test_batched_sign_diagnostics_match_individual_statistics(padded):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = nn.Identity()
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    metrics, ref = WorldMetrics(), WorldMetrics()
    trainer._sign_metrics = {"train": metrics}
    advantages = torch.tensor([1.0, 0.0, -1.0])
    rows = torch.tensor([True, True, False]) if padded else None
    mask = torch.tensor([[1, 1, 0], [0, 0, 0], [0, 1, 1]])
    sample_values = {k: torch.arange(9).view(3, 3).float() / 7 + i for i, k in enumerate(trainer._SIGN_METRIC_KEYS)}
    if padded:
        sample_values["logps"][-1] = float("nan")
    trainer._record_sign_metrics(sample_values, advantages, mask, rows=rows)
    for key, values in sample_values.items():
        averages = (values * mask).sum(1) / mask.sum(1).clamp(min=1)
        for sign in trainer._SIGN_METRIC_KEYS[key]:
            selected = advantages >= 0 if sign == "positive" else advantages < 0
            ref.moments(f"{sign}/{key}", averages, selected if rows is None else rows & selected)
    assert metrics.flush() == ref.flush()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
