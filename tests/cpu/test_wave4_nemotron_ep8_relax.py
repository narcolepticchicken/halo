"""Collective checkpoint selection and Mamba-2 scan gradients on CPU."""

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from halo.callbacks.balancing import BalancingBiasCallback, apply_balancing_mode
from halo.callbacks.gradient_checkpointing_plan import configure_nemotron_checkpointing
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.mesh import MeshDim
from halo.env import env_pinned, nemotron_scan_bwd_precision
from halo.kernels import mamba_chunk_scan
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import (
    estimate_nemotron_layer_activation_bytes,
    maybe_relax_nemotron_checkpointing,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.distributed import fake_process_group
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.test_wave4_nemotron_r1 import _cpu_kernels, _scan_reference
from tests.cpu.test_wave4_nemotron_r2 import _tiny_backbone


def _flags(model):
    return tuple(layer.gradient_checkpointing for layer in model.layers)


def _ep_model():
    model = _tiny_backbone()
    for layer in model.layers:
        layer.gradient_checkpointing = True
        if layer.block_type == "moe":
            layer.mixer.ep_size = 8
            layer.mixer.experts_per_rank = 1
    configure_nemotron_checkpointing(model)
    return model


def _mock_world(monkeypatch, reduce):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(dist, "all_reduce", reduce)


@pytest.mark.parametrize("case", ["mixed", "dropout", "dtensor", "empty", "layout"])
def test_ep8_joint_budget_and_restoration(monkeypatch, case):
    """Run eight independent forwards against one rendezvous, including ranks with no local budget."""
    base = _ep_model()
    models = [copy.deepcopy(base) for _ in range(8)]
    tokens = 73
    prices = [
        estimate_nemotron_layer_activation_bytes(base.config, layer, tokens, dtype_bytes=4) for layer in base.layers
    ]
    budget = prices[0] + prices[4] + prices[1]
    if case == "dropout":
        models[2].layers[-1].drop = nn.Dropout(0.1)
    if case == "dtensor":
        models[3].embeddings.weight._local_tensor = torch.empty(0)
    if case == "empty":
        budget = 0
    if case == "layout":
        models[6].layers[2].gradient_checkpointing = False

    group_marker = object()
    arrivals = []
    rendezvous = Barrier(8, timeout=10)

    def reduce(values, op, group):
        assert op == dist.ReduceOp.MAX and group is group_marker
        arrivals.append(values.clone())
        rendezvous.wait()
        values.copy_(torch.stack(arrivals).amax(0))

    _mock_world(monkeypatch, reduce)

    def forward(rank):
        model = models[rank]
        model.layers[1].mixer.ep_config = SimpleNamespace(dp_scope_group=group_marker)
        before = _flags(model)
        free = budget + 17 if rank == 0 else 2**34
        try:
            with maybe_relax_nemotron_checkpointing(
                model, tokens - 7 + rank, mem_info_fn=lambda _: (free, 2**34), reserve_bytes=17
            ):
                with maybe_relax_nemotron_checkpointing(model, 1, mem_info_fn=lambda _: pytest.fail("nested plan")):
                    return _flags(model)
        finally:
            assert _flags(model) == before

    with ThreadPoolExecutor(max_workers=8) as pool:
        if case == "layout":
            with pytest.raises(RuntimeError, match="checkpoint flags"):
                list(pool.map(forward, range(8)))
        else:
            plans = list(pool.map(forward, range(8)))
            expected = (False, False, True, True, False, True) if case == "mixed" else (True,) * 6
            assert plans == [expected] * 8
    assert len(arrivals) == 8


def test_no_rank_local_relaxation_without_a_group_or_with_a_managed_plan(monkeypatch):
    model = _ep_model()
    with maybe_relax_nemotron_checkpointing(model, 5, mem_info_fn=lambda _: (2**36, 2**36)):
        assert all(_flags(model))
    configure_nemotron_checkpointing(model, managed=True)
    _mock_world(monkeypatch, lambda *a, **k: pytest.fail("managed plan entered the collective"))
    with maybe_relax_nemotron_checkpointing(model, 5, mem_info_fn=lambda _: (2**36, 2**36)):
        assert all(_flags(model))


@pytest.mark.parametrize("case", ["unconfigured", "expert_tp"])
def test_unsupported_parallel_setup_never_uses_local_headroom(monkeypatch, case):
    model = _ep_model()
    if case == "unconfigured":
        del model._halo_checkpoint_rank_max
    else:
        for layer in model.layers:
            if layer.block_type == "moe":
                layer.mixer.ep_size = 1
                layer.mixer.expert_tp_size = 8
    _mock_world(monkeypatch, lambda *a, **kw: pytest.fail("no EP collective"))
    with maybe_relax_nemotron_checkpointing(model, 5, mem_info_fn=lambda _: pytest.fail("local plan")):
        assert all(_flags(model))


def test_routing_cost_covers_skew_and_expert_adapters():
    model = _ep_model()
    layer = model.layers[1]
    cfg = model.config
    layer.mixer.experts_per_rank = 16
    layer.mixer._expert_lora_attrs = ("up_proj",)
    price = estimate_nemotron_layer_activation_bytes(cfg, layer, 123)
    routed = 8 * 123 * cfg.num_experts_per_tok
    assert price >= routed * (cfg.moe_latent_size + cfg.moe_intermediate_size) * 2 * 2
    layer.mixer.ep_size = 1
    assert price > estimate_nemotron_layer_activation_bytes(cfg, layer, 123)


@pytest.mark.parametrize("embeds", [False, True])
def test_backbone_plans_once_with_or_without_outer_grpo_context(monkeypatch, embeds):
    model = _ep_model()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    votes = []
    _mock_world(monkeypatch, lambda values, **kw: votes.append(values.clone()))
    monkeypatch.setattr(
        nemotron_h, "_resolve_static_relax_state", lambda _: (True, torch.device("cuda"), torch.float32)
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2**36, 2**36))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    ids = torch.arange(12).reshape(2, 6)
    inputs = {"inputs_embeds": model.embeddings(ids)} if embeds else {"input_ids": ids}
    observed = []
    with model.layers[0].register_forward_pre_hook(lambda *_: observed.append(_flags(model))):
        model(**inputs, use_cache=False, output_hidden_states=embeds)
        assert len(votes) == 1 and votes[0][1] == ids.numel()
        with (
            pytest.raises(RuntimeError, match="abort"),
            maybe_relax_nemotron_checkpointing(model, ids.numel(), mem_info_fn=lambda _: (0, 2**36)),
        ):
            model(**inputs, use_cache=False)
            raise RuntimeError("abort")
        assert len(votes) == 2
        model(**inputs, use_cache=False)
        assert len(votes) == 3
        with torch.no_grad():
            model(**inputs, use_cache=False)
        with env_pinned("HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX", "0"):
            model(**inputs, use_cache=False)
    assert len(votes) == 3
    assert observed == [(False,) * 6, (True,) * 6, (False,) * 6, (True,) * 6, (True,) * 6]
    assert all(_flags(model))


def test_lora_scoring_context_and_inner_backbone_share_one_plan(monkeypatch):
    base = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])
    model = get_peft_model(base, LoraConfig(r=4, target_modules=["in_proj", "q_proj"])).train()
    backbone = base.base_model
    for layer in backbone.layers:
        if layer.block_type == "moe":
            layer.mixer.ep_size = 8
    model.enable_input_require_grads()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    configure_nemotron_checkpointing(model)
    ids = torch.arange(10).reshape(1, 10)
    votes = []
    _mock_world(monkeypatch, lambda values, **kw: votes.append(values.clone()))
    with maybe_relax_nemotron_checkpointing(model, ids.numel(), mem_info_fn=lambda _: (2**36, 2**36)):
        assert not any(_flags(backbone))
        loss = model(input_ids=ids, use_cache=False).logits.square().mean()
    loss.backward()
    assert all(_flags(backbone))
    assert len(votes) == 1
    assert any(p.grad is not None and p.grad.count_nonzero() for p in model.parameters() if p.requires_grad)


def test_deepep_mixer_blocks_residual_fusion(monkeypatch):
    model = _tiny_backbone()
    x = torch.ones(2, 6, model.config.hidden_size)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    assert nemotron_h._can_fuse_nemotron_backbone(model, x)
    mixer = model.layers[1].mixer
    mixer.ep_size = 8
    assert not nemotron_h._can_fuse_nemotron_backbone(model, x)
    with mixer.register_forward_pre_hook(lambda *_: None):
        assert not nemotron_h._can_fuse_nemotron_backbone(model, x)


@pytest.mark.parametrize("frozen_prefix", [False, True])
def test_mixed_reentrant_replay_counts_and_updates_each_router_once(monkeypatch, frozen_prefix):
    model = _tiny_backbone()
    apply_ep_layers(model, single_process_ep_config(fp32_grad_reduce=True))
    apply_balancing_mode(model, "bias_update", is_moe=True)
    if frozen_prefix:
        model.embeddings.requires_grad_(False)
        model.layers[:2].requires_grad_(False)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.arange(12).reshape(2, 6)
    prices = [
        estimate_nemotron_layer_activation_bytes(model.config, layer, ids.numel(), dtype_bytes=4)
        for layer in model.layers
    ]
    budget = prices[0] + prices[4] + prices[1]
    routers = [layer.mixer for layer in model.layers if layer.block_type == "moe"]
    passes = {router: [] for router in routers}
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    operations = []
    for router in routers:
        # A custom timer keeps the dispatch and combine spans live on a single CPU process.
        router._perf = lambda span: torch.profiler.record_function(f"loopback.{span}")
        router.dispatcher._noop = False
        router.dispatcher.backend = LoopbackBackend(router.dispatcher, operations)
        router.register_forward_pre_hook(lambda layer, _: passes[layer].append(torch.is_grad_enabled()))
    with maybe_relax_nemotron_checkpointing(
        model, ids.numel(), mem_info_fn=lambda _: (budget, budget), reserve_bytes=0
    ):
        assert _flags(model) == (False, False, True, True, False, True)
        loss = model(input_ids=ids, use_cache=False).last_hidden_state.sum()
    loss.backward()
    assert any(p.grad is not None for p in model.layers[2].parameters())
    assert list(passes.values()) == [[True], [False, True], [False, True]]
    handles = [handle for op, _, handle in operations if op == "dispatch_forward"]
    assert len(set(handles)) == len(routers)
    original = list(zip(routers, handles, strict=True))
    assert operations == [
        (op, router.dispatcher, handle)
        for order, ops in (
            (original, ("dispatch_forward", "combine_forward")),
            (reversed(original), ("combine_backward", "dispatch_backward")),
        )
        for router, handle in order
        for op in ops
    ]
    counts = torch.stack([r.expert_load_counter for r in routers])
    assert counts.sum(1).tolist() == [ids.numel() * model.config.num_experts_per_tok] * 3
    before = torch.stack([r.balancing_biases for r in routers])
    callback = BalancingBiasCallback()
    callback.on_step_end(None, SimpleNamespace(global_step=1), None, model=model)
    expected = before + callback.update_rate * (counts.mean(1, keepdim=True) - counts).sign()
    assert not torch.equal(before, expected)
    assert torch.equal(torch.stack([r.balancing_biases for r in routers]), expected)
    assert all(r.expert_load_counter.count_nonzero() == 0 for r in routers)


def _scan_inputs(length):
    gen = torch.Generator().manual_seed(233)
    x = torch.randn(1, length, 4, 5, generator=gen)
    dt = torch.randn(1, length, 4, generator=gen) - 2
    a = -torch.rand(4, generator=gen)
    b, c = (torch.randn(1, length, 2, 7, generator=gen) for _ in range(2))
    d, bias = (torch.rand(4, generator=gen) for _ in range(2))
    return tuple(t.requires_grad_() for t in (x, dt, a, b, c, d, bias)), torch.randn(x.shape, generator=gen)


def _scan(inputs, chunk, seq):
    x, dt, a, b, c, d, bias = inputs
    return mamba_chunk_scan.mamba_grouped_chunk_scan(
        x, dt, a, b, c, chunk, d, bias, None, True, (0.0, float("inf")), seq, return_final_states=False
    )[0]


@pytest.mark.parametrize("length,chunk,packed", [(1, 16, False), (70, 63, False), (273, 128, True), (545, 17, True)])
def test_scan_gradient_frobenius_vs_token_recurrence(monkeypatch, length, chunk, packed):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    inputs, dy = _scan_inputs(length)
    seq = (torch.arange(length)[None, :] // 49).int() if packed else None
    actual = _scan(inputs, chunk, seq)
    reference = _scan_reference(*inputs, seq)
    expected = torch.autograd.grad(reference, inputs, dy)
    for name, grad, ref in zip(
        ("x", "dt", "A", "B", "C", "D", "bias"), torch.autograd.grad(actual, inputs, dy), expected, strict=True
    ):
        assert (grad - ref).norm() <= 1e-5 * ref.norm(), name


def test_decay_gradient_retains_tiny_off_diagonal(monkeypatch):
    """The second token's unit self-term rounds away its carried 2^-25 in float32."""
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    x = torch.ones(1, 2, 1, 1)
    dt = torch.tensor([[[1.0], [25.0 * math.log(2.0)]]])
    a = torch.tensor([-1.0], requires_grad=True)
    out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        x, dt, a, x, x, 16, torch.zeros(1), torch.zeros(1), None, False, (0.0, float("inf"))
    )
    (grad,) = torch.autograd.grad(out[:, 1].sum(), (a,))
    torch.testing.assert_close(grad, dt[0, 1] * 2**-25, atol=0, rtol=1e-6)


@pytest.mark.parametrize("shared_column", [False, True])
def test_decay_retains_a_small_interval_after_a_large_one(monkeypatch, shared_column):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    x = torch.tensor([1.0, 2**27, 0.0]).view(1, 3, 1, 1)
    dt = torch.tensor([1.0, 2**-27, 1.0]).view(1, 3, 1)
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]).view(1, 3, 1, 2)
    c = b.roll(1, 1)
    if shared_column:
        c[:, 2] = c[:, 1]
    a = torch.tensor([-1.0], requires_grad=True)
    out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
        x, dt, a, b, c, 16, torch.zeros(1), torch.zeros(1), None, False, (0.0, float("inf"))
    )
    (grad,) = torch.autograd.grad(out.flatten(), a, torch.tensor([0.0, 1.0, 2**-25]))
    assert grad.item() == pytest.approx(2**-27 + math.exp(-1) * 2**-25, rel=1e-6, abs=0)


def test_packed_decay_does_not_carry_roundoff_to_a_disjoint_document(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    _cpu_kernels(monkeypatch, mamba_chunk_scan)
    inputs, dy = _scan_inputs(121)
    seq = (torch.arange(121)[None, :] // 41).int()
    dy[:, 41:] = 0
    (ddt,) = torch.autograd.grad(_scan(inputs, 128, seq), inputs[1], dy)
    assert ddt[:, :41].count_nonzero() > 0
    assert ddt[:, 41:].count_nonzero() == 0


def test_backward_precision_is_pinned_at_forward_and_warmed_separately(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", raising=False)
    assert nemotron_scan_bwd_precision() == "tf32"
    with env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", "fast"), pytest.raises(ValueError, match="ieee or tf32"):
        nemotron_scan_bwd_precision()
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    monkeypatch.setattr(mamba_chunk_scan, "_warmed_keys", set())
    modes = []

    def record_dot(a, b, acc=None, *, input_precision):
        modes.append((launches[-1][0], input_precision))
        return a @ b if acc is None else acc + a @ b

    mamba_chunk_scan.tl.dot = record_dot
    inputs, dy = _scan_inputs(73)
    baseline = _scan(inputs, 35, None)
    assert {mode for _, mode in modes} == {"ieee"}
    modes.clear()
    torch.autograd.grad(baseline, inputs, dy)
    assert set(modes) == {
        ("_chunk_cb_fwd_kernel", "ieee"),
        ("_chunk_bwd_dstates_kernel", "tf32"),
        ("_chunk_bwd_dx_kernel", "tf32"),
        ("_chunk_bwd_dG_kernel", "tf32"),
        ("_chunk_bwd_dBC_kernel", "tf32"),
    }
    modes.clear()
    with env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee"):
        out = _scan(inputs, 35, None)
    assert torch.equal(out, baseline)
    assert {mode for _, mode in modes} == {"ieee"}
    modes.clear()
    torch.autograd.grad(out, inputs, dy)
    assert {mode for _, mode in modes} == {"ieee"}
    for precision in ("ieee", "tf32"):
        modes.clear()
        with env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", precision):
            mamba_chunk_scan.warm_mamba_chunk_scan_kernels(
                torch.device("cpu"),
                heads=2,
                head_dim=4,
                state_size=4,
                groups=1,
                chunk_size=5,
                dtypes=(torch.float32,),
                softplus_only=True,
            )
        assert {mode for name, mode in modes if "_bwd_" in name} == {precision}


def test_fsdp_dp_dtensor_allows_relax_while_tp_dtensor_blocks():
    model = _ep_model()
    with fake_process_group(0, 1):
        dp_mesh = init_device_mesh("cpu", (1,), mesh_dim_names=(MeshDim.DP,))
        model.embeddings.weight = nn.Parameter(distribute_tensor(model.embeddings.weight.data, dp_mesh, [Replicate()]))
        eligible, _, _ = nemotron_h._resolve_static_relax_state(model)
        assert eligible is True

        tp_mesh = init_device_mesh("cpu", (1,), mesh_dim_names=(MeshDim.TP,))
        local_w = model.embeddings.weight.data.to_local().detach()
        model.embeddings.weight = nn.Parameter(distribute_tensor(local_w, tp_mesh, [Replicate()]))
        eligible_tp, _, _ = nemotron_h._resolve_static_relax_state(model)
        assert eligible_tp is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
