"""Execute the Nemotron routing, adapter, grouped projection and scan kernels on CPU tensor grids."""

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels import mamba_chunk_scan, sigmoid_routing
from halo.models.families import nemotron_h
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm
from tests.cpu.test_wave4_nemotron_r1 import _cpu_kernels
from tests.cpu.test_wave4_nemotron_r3 import _grouped_cpu_kernels, _routing_layer, _routing_on_cpu


@pytest.mark.parametrize("experts,k", [(128, 6), (512, 22), (512, 32)])
def test_route_saves_only_picks_and_keeps_native_ties(monkeypatch, experts, k):
    gen = torch.Generator().manual_seed(99)
    layer = _routing_layer(experts, k)
    logits = torch.randn(9, experts, generator=gen)
    logits[0].zero_()
    logits[1].fill_(-120)
    # Exercise bit 31 of each mask word and adjacent words. A large bias erases
    # the low bits of the probabilities if the gate tries to subtract it again.
    bias = layer.gate.e_score_correction_bias.zero_()
    bias[31::32] = 1e5
    bias[32::32] = 1e4
    logits.requires_grad_()
    p = logits.sigmoid()
    expected_ids = (p + bias).topk(k, sorted=False).indices
    chosen = p.gather(1, expected_ids)
    ref = chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * layer.routed_scaling_factor
    dy = torch.randn(k, 9, generator=gen).t()
    expected_grad = torch.autograd.grad(ref, logits, dy)[0]
    launches = _routing_on_cpu(monkeypatch)
    # Match device mask arithmetic even for picks with bit 31 set.
    sigmoid_routing.tl.arange = lambda start, end: torch.arange(start, end, dtype=torch.int32)
    sigmoid_routing.tl.sum = lambda values, axis: values.sum(dim=axis, dtype=values.dtype)
    sigmoid_routing.warm_sigmoid_routing.cache_clear()
    sigmoid_routing.warm_sigmoid_routing(logits.device, experts, k)
    warm = launches.copy()
    launches.clear()
    ids, gates = layer.route_tokens_to_experts(logits)
    saved, picks = gates.grad_fn.saved_tensors
    assert saved.shape == picks.shape == (len(logits), k)
    assert saved.untyped_storage().nbytes() == len(logits) * k * 4
    torch.testing.assert_close(saved, chosen, atol=1e-7, rtol=1e-7)
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(gates, ref, atol=2e-7, rtol=5e-7)
    dx = torch.autograd.grad(gates, logits, dy)[0]
    torch.testing.assert_close(dx, expected_grad, atol=2e-7, rtol=5e-7)
    assert not dx.scatter(1, ids, 0).any()
    assert len(launches) == 3 and launches == warm


def test_wide_router_rejects_unsupported_modes():
    assert not sigmoid_routing.supports_sigmoid_routing(2, True, 512, 22)
    assert not sigmoid_routing.supports_sigmoid_routing(1, False, 512, 22)
    assert not sigmoid_routing.supports_sigmoid_routing(1, True, 512, 33)


class _Multiplies(TorchDispatchMode):
    def __init__(self):
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar, torch.ops.aten.mul_.Tensor):
            self.shapes.append(tuple(args[0].shape))
        elif func is torch.ops.aten._foreach_mul.Scalar:
            self.shapes.extend(tuple(t.shape) for t in args[0])
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize(
    "rank,scale,seed",
    [(16, 1.0, 140), (16, 1.0, 25), (16, 2.0, 25), (16, 2.0, 131), (32, 4.0, 140), (32, 5 / 3, 140), (16, 0.5, 140)],
)
@pytest.mark.parametrize("strided", [True, False])
def test_lora_expansion_rounding_and_gradients(rank, scale, seed, strided):
    gen = torch.Generator().manual_seed(seed)
    rows, inputs, outputs = 70, 137, 139

    def sample(*shape):
        return torch.randn(shape, generator=gen).bfloat16()

    x = sample(2, rows // 2, 2 * inputs)[..., ::2].requires_grad_()
    w = sample(outputs, inputs)
    a, b = sample(rank, inputs).requires_grad_(), sample(outputs, rank).requires_grad_()
    dy = sample(2, rows // 2, 2 * outputs)[..., 1::2]
    if not strided:
        dy = dy.contiguous()
    ref = F.linear(x, w) + F.linear(F.linear(x, a), b) * scale
    expected = torch.autograd.grad(ref, (x, a, b), dy)
    with _Multiplies() as ops:
        out = nemotron_h._FrozenBaseLoRA.apply(x, w, a, b, scale)
        assert ((rows, outputs) in ops.shapes) == (scale in (5 / 3, 0.5))
        ops.shapes.clear()
        actual = torch.autograd.grad(out, (x, a, b), dy)
    if scale == 1.0:
        assert not ops.shapes
    elif not strided and scale in (2.0, 4.0):
        assert ops.shapes == [(rows, rank), (rows, rank)]
    else:
        assert ops.shapes == [(rows, outputs)]
    torch.testing.assert_close((out, actual), (ref, expected), rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1, 2])
def test_checkpoint_forward_matches_peft_without_scaling_pass(monkeypatch, scale):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        cfg = LoraConfig(r=16, lora_alpha=16 * scale, target_modules=["0"])
        layer = get_peft_model(nn.Sequential(nn.Linear(64, 128, bias=False)), cfg).bfloat16().get_base_model()[0]
        layer.lora_B["default"].weight.normal_(0, 0.15)
        x = torch.randn(2, 9, 64).bfloat16()
        expected = layer(x)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        with _Multiplies() as ops:
            actual = nemotron_h._fast_linear_or_lora(layer, x)
        assert not ops.shapes
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_lora_double_backward():
    gen = torch.Generator().manual_seed(571)
    x, w, a, b = (torch.randn(shape, generator=gen).bfloat16() for shape in [(5, 13), (17, 13), (16, 13), (17, 16)])
    inputs = tuple(t.requires_grad_() for t in (x, a, b))
    ref = x @ w.t() + (x @ a.t() @ b.t()) * 2.0
    out = nemotron_h._FrozenBaseLoRA.apply(x, w, a, b, 2.0)

    def second(t):
        first = torch.autograd.grad(t.sum(), inputs, create_graph=True)
        return torch.autograd.grad(sum(g.sum() for g in first), inputs)

    torch.testing.assert_close(second(out), second(ref), atol=0, rtol=0)


def test_grouped_expert_adapter_matches_two_rounded_products(monkeypatch):
    gen = torch.Generator().manual_seed(168)
    layer = _routing_layer(128, 6)
    layer._lowp, layer._lowp_weight_cacheable = None, False
    layer._expert_lora_attrs = frozenset({"up_proj"})
    layer._expert_adapters_enabled = True
    layer.expert_lora_dropout = nn.Identity()
    layer.expert_lora_scaling = 2.0
    counts = torch.tensor([0, 1, 33, 32, 2, 0, 4, 1] * 2)
    offs = counts.cumsum(0, dtype=torch.int32)

    def sample(*shape):
        return torch.randint(-3, 4, shape, generator=gen).bfloat16() / 8

    x = sample(int(offs[-1]), 128).requires_grad_()
    layer.up_proj = sample(len(offs), 128, 128)
    a = layer.up_proj_lora_A = nn.Parameter(sample(len(offs), 128, 32))
    b = layer.up_proj_lora_B = nn.Parameter(sample(len(offs), 32, 128))
    hidden = _reference_grouped_mm(x, a, offs)
    ref = _reference_grouped_mm(x, layer.up_proj, offs) + 2 * _reference_grouped_mm(hidden, b, offs)
    dy = sample(*ref.shape)
    expected = torch.autograd.grad(ref, (x, a, b), dy)
    _grouped_cpu_kernels(monkeypatch)
    out = layer._expert_proj(x, "up_proj", offs, x.dtype)
    actual = torch.autograd.grad(out, (x, a, b), dy)
    torch.testing.assert_close((out, actual), (ref, expected), atol=0, rtol=0)


@pytest.mark.parametrize("precision", ["ieee", "tf32"])
def test_scan_skips_dead_tiles_and_reuses_scores_within_budget(monkeypatch, precision):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", precision)
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(563)
    length, chunk = 69, 64
    x = torch.randn(1, length, 2, 3, generator=gen).requires_grad_()
    dt = torch.randn(1, length, 2, generator=gen).requires_grad_()
    b, c = (torch.randn(1, length, 1, 4, generator=gen).requires_grad_() for _ in range(2))
    dy = torch.randn(x.shape, generator=gen)
    seq = (torch.arange(length) // 41).int()[None, :]
    budget = 2 * chunk * chunk * torch.float32.itemsize
    dot = mamba_chunk_scan.tl.dot
    products = []

    def record(lhs, rhs, *args, input_precision):
        products.append((lhs.shape[0], rhs.shape[1], input_precision))
        return dot(lhs, rhs, *args, input_precision=input_precision)

    mamba_chunk_scan.tl.dot = record

    def run(limit):
        monkeypatch.setattr(mamba_chunk_scan, "MAX_SCAN_AUX_BYTES", limit)
        launches.clear()
        products.clear()
        out, _ = mamba_chunk_scan.mamba_grouped_chunk_scan(
            x,
            dt,
            -torch.ones(2),
            b,
            c,
            chunk,
            torch.ones(2),
            torch.zeros(2),
            None,
            True,
            (0.0, float("inf")),
            seq,
            return_final_states=False,
        )
        # Three triangular tiles in the first chunk and only the diagonal of the last five rows.
        assert products.count((32, 32, "ieee")) == 4
        assert all(mode == "ieee" for _, _, mode in products)
        gradients = torch.autograd.grad(out, (x, dt, b, c), dy)
        return out, gradients

    torch.testing.assert_close(run(budget), run(budget - 1), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
