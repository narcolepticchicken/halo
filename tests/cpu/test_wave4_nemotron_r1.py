"""CPU forward and gradient parity for frozen heads, MoE routing, Mamba scans, convolution and attention LoRA."""

from itertools import product
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels import causal_conv1d_frozen, head_logprobs, mamba_chunk_scan, moe_route_sort
from halo.models.families import nemotron_h
from tests.common.route_sort_reference import counting_sort_mismatches


class _Operations(TorchDispatchMode):
    def __init__(self):
        self.gemms = 0
        self.promotions = []
        self.pads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.mm.default:
            self.gemms += 1
        if func is torch.ops.aten.constant_pad_nd.default:
            self.pads += 1
        if func is torch.ops.aten._to_copy.default and kwargs.get("dtype") == torch.float32:
            self.promotions.append(tuple(args[0].shape))
        return func(*args, **kwargs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("entropy", [False, True])
def test_short_head_reuses_exact_projections_across_ragged_tiles(monkeypatch, dtype, entropy):
    generator = torch.Generator().manual_seed(71)
    x = torch.randn(2, 5, 9, generator=generator).to(dtype).requires_grad_()
    weight = torch.randn(19, 9, generator=generator).to(dtype)
    targets = torch.tensor([[0, 5, 6, 17, 18], [-100, 19, 12, 5, 11]], dtype=torch.int32)
    dy = torch.randn(2, 5, generator=generator)
    monkeypatch.setattr(head_logprobs, "SEQ_TILE", 4)
    monkeypatch.setattr(head_logprobs, "VOCAB_TILE", 6)

    def run(budget, backward_gemms):
        monkeypatch.setattr(head_logprobs, "LOGIT_CHUNK_ELEMENTS", budget)
        with _Operations() as forward:
            y, ent = head_logprobs.chunked_head_logprobs(x, weight, targets, None, 0.75, compute_entropy=entropy)
        with _Operations() as backward:
            (dx,) = torch.autograd.grad(y, x, dy)
        assert forward.gemms == 12 and backward.gemms == backward_gemms
        assert ent is None or not ent.requires_grad
        return y, dx, ent

    size = targets.numel() * weight.size(0)
    actual = run(size, 12)
    recomputed = run(size - 1, 24)
    torch.testing.assert_close(actual, recomputed, atol=0, rtol=0)
    logits = F.linear(x.float(), weight.float()) * (1 / 0.75)
    valid = (targets >= 0) & (targets < weight.size(0))
    picked = logits.gather(-1, targets.masked_fill(~valid, 0).long().unsqueeze(-1)).squeeze(-1)
    ref = picked.masked_fill(~valid, 0) - torch.logsumexp(logits, dim=-1)
    (dx,) = torch.autograd.grad(ref, x, dy)
    torch.testing.assert_close(actual[0], ref, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(actual[1], dx, atol=3e-6, rtol=2e-6)
    if entropy:
        logp = logits.log_softmax(-1)
        torch.testing.assert_close(actual[2], -(logp.exp() * logp).sum(-1), atol=3e-6, rtol=2e-6)


@pytest.mark.parametrize("autocast", [True, False])
def test_attention_lora_keeps_input_and_both_adapter_gradients(autocast):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        model = get_peft_model(nn.Sequential(nn.Linear(13, 11)).bfloat16(), LoraConfig(r=3, target_modules=["0"]))
        layer = model.get_base_model()[0]
        a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
        assert a.dtype == b.dtype == torch.float32
        with torch.no_grad():
            b.normal_(0, 0.2)
        x = torch.randn(2, 7, 13, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(2, 7, 11, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        reference = layer(x)
        with _Operations() as ops:
            actual = nemotron_h._fast_linear_or_lora(layer, x)
    assert (tuple(x.shape) in ops.promotions) == (not autocast)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, a, b), dy), torch.autograd.grad(reference, (x, a, b), dy), atol=0, rtol=0
    )


class _Pointer:
    """A strided view's address in elements, starting at its own storage offset."""

    def __init__(self, tensor, offset=0):
        self.tensor = tensor
        self.offset = offset
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return _Pointer(self.tensor, self.offset + offset)

    def __sub__(self, offset):
        return self + (-offset)

    @property
    def flat(self):
        size = self.tensor.untyped_storage().nbytes() // self.tensor.element_size() - self.tensor.storage_offset()
        return self.tensor.as_strided((size,), (1,))


def _load(ptr, mask=None, other=0):
    if mask is None:
        return ptr.flat[ptr.offset]
    indices = torch.where(mask, ptr.offset, 0)
    return torch.where(mask, ptr.flat[indices], other)


def _store(ptr, value, mask=None):
    value = torch.as_tensor(value, dtype=ptr.tensor.dtype)
    if mask is None:
        ptr.flat[ptr.offset] = value
    else:
        indices, mask = torch.broadcast_tensors(ptr.offset, mask)
        ptr.flat[indices[mask]] = value.expand_as(mask)[mask]


def _cumsum(x, axis, reverse=False):
    return x.flip((axis,)).cumsum(axis).flip((axis,)) if reverse else x.cumsum(axis)


def _to_tf32(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float32:
        return x
    bits = x.contiguous().view(torch.int32)
    return (bits & ~0x1FFF).view(torch.float32)


def _dot(a, b, acc=None, *, input_precision):
    assert input_precision in ("ieee", "tf32")
    if input_precision == "tf32":
        a, b = _to_tf32(a), _to_tf32(b)
    return a @ b if acc is None else acc + a @ b


class _CPUGrid:
    """Run the actual JIT function bodies with torch operations, including masks, strides and tile boundaries."""

    def __init__(self, fn, tl, launches):
        self.fn, self.tl, self.launches = fn, tl, launches

    def __getitem__(self, grid):
        def run(*args, num_warps=None, num_stages=None, **kwargs):
            self.launches.append((self.fn.__name__, kwargs))
            operands = [_Pointer(x) if torch.is_tensor(x) else torch.tensor(x) for x in args]
            for pid in product(*(range(n) for n in grid)):
                self.tl.program_id = lambda axis, pid=pid: torch.tensor(pid[axis])
                self.fn(*operands, **kwargs)

        return run


def _cpu_kernels(monkeypatch, module):
    launches = []
    tl = SimpleNamespace(
        int32=torch.int32,
        int64=torch.int64,
        float32=torch.float32,
        zeros=torch.zeros,
        full=torch.full,
        arange=torch.arange,
        trans=torch.t,
        sum=torch.sum,
        sort=lambda x: x.sort().values,
        histogram=lambda x, n, mask: torch.bincount(x[mask], minlength=n).int(),
        where=torch.where,
        cumsum=_cumsum,
        dot=_dot,
        cdiv=lambda a, b: (a + b - 1) // b,
        load=_load,
        store=_store,
        minimum=lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)),
        maximum=lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b)),
    )
    monkeypatch.setattr(module, "tl", tl)
    if hasattr(module, "libdevice"):
        monkeypatch.setattr(module, "libdevice", torch)
    for name, kernel in list(vars(module).items()):
        if hasattr(kernel, "fn") and getattr(kernel.fn, "__module__", None) == module.__name__:
            fn = kernel.fn
            monkeypatch.setattr(module, name, _CPUGrid(fn, tl, launches) if name.endswith("_kernel") else fn)
    return launches


def test_route_sort_preserves_all_five_outputs_and_gate_gradients(monkeypatch):
    _cpu_kernels(monkeypatch, moe_route_sort)
    assert counting_sort_mismatches("cpu") == []


@pytest.mark.parametrize("distributed", [False, True])
def test_route_sort_skips_gradient_padding_only_for_local_gates(monkeypatch, distributed):
    _cpu_kernels(monkeypatch, moe_route_sort)
    experts = torch.tensor([[2, 0, 1], [1, 0, -1 if distributed else 2]])
    weights = torch.arange(6, dtype=torch.float32).reshape_as(experts).requires_grad_()
    counts = (2, 2, 1) if distributed else None
    actual = moe_route_sort._counting_sort(experts, weights, 3, counts)
    expected = moe_route_sort._argsort_routing(experts, weights, 3, counts)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.arange(actual[1].numel(), dtype=weights.dtype) + 1
    with _Operations() as ops:
        (grad,) = torch.autograd.grad(actual[1], weights, dy)
    assert ops.pads == int(distributed)
    torch.testing.assert_close(grad, torch.autograd.grad(expected[1], weights, dy)[0], atol=0, rtol=0)


def _conv_reference(x, weight, bias, *, activation, seq_idx=None):
    assert activation == "silu"
    taps = F.pad(x.float(), (3, 0)).unfold(-1, 4, 1)
    if seq_idx is not None:
        ids = F.pad(seq_idx, (3, 0), value=-1).unfold(-1, 4, 1)
        taps = taps.masked_fill(ids[:, None] != seq_idx[:, None, :, None], 0)
    u = (taps * weight.float()[None, :, None]).sum(-1)
    if bias is not None:
        u = u + bias.float()[None, :, None]
    return F.silu(u).to(x.dtype)


@pytest.mark.parametrize("packed,with_bias", list(product((False, True), repeat=2)))
@pytest.mark.parametrize(
    "length,channels,dtype", [(1, 7, torch.float32), (37, 133, torch.float32), (32, 17, torch.bfloat16)]
)
def test_frozen_convolution_rolling_window(monkeypatch, packed, with_bias, length, channels, dtype):
    _cpu_kernels(monkeypatch, causal_conv1d_frozen)
    gen = torch.Generator().manual_seed(12)
    x = torch.randn(2, length, channels + 5, generator=gen).to(dtype)[:, :, 2:-3].requires_grad_()
    weight = (torch.randn(channels, 4, generator=gen) * 0.4).to(dtype)
    bias = torch.randn(channels, generator=gen).to(dtype) if with_bias else None
    seq = None
    if packed:
        pos = torch.arange(length)
        seq = torch.stack([pos // 5, (pos + 1) // 8]).int()
    dy = torch.randn(2, channels, length, generator=gen).to(dtype).transpose(1, 2)
    actual = causal_conv1d_frozen.frozen_causal_conv1d_silu_btd(x, weight, bias, seq, _conv_reference)
    ref = _conv_reference(x.transpose(1, 2), weight, bias, activation="silu", seq_idx=seq).transpose(1, 2)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, dy), torch.autograd.grad(ref, x, dy), atol=1e-6, rtol=2e-6
    )


def _scan_reference(x, dt, a, b, c, d, bias, seq):
    """Independent token recurrence, with no chunking or reuse across documents."""
    x, b, c, d = (v.float() for v in (x, b, c, d))
    h = x.shape[2]
    b, c = (v.repeat_interleave(h // v.shape[2], dim=2) for v in (b, c))
    delta = F.softplus(dt + bias.to(dt.dtype)).float()
    state = x.new_zeros(x.shape[0], h, x.shape[3], b.shape[3])
    outputs = []
    for t in range(x.shape[1]):
        if seq is not None and t:
            state = state * (seq[:, t - 1] == seq[:, t])[:, None, None, None]
        decay = (delta[:, t] * a).exp()
        update = x[:, t] * delta[:, t, :, None]
        state = state * decay[..., None, None] + update.unsqueeze(-1) * b[:, t, :, None, :]
        outputs.append((state * c[:, t, :, None, :]).sum(-1) + d[:, None] * x[:, t])
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(
    "length,chunk,dtype",
    [(7, 16, torch.float32), (45, 17, torch.float32), (74, 35, torch.float32), (39, 16, torch.bfloat16)],
)
def test_scan_reuse_matches_recompute_and_recurrence(monkeypatch, packed, length, chunk, dtype):
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee")
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(1, length, 4, 3, generator=gen).to(dtype).requires_grad_()
    dt = (torch.randn(1, length, 4, generator=gen) - 2).to(dtype).requires_grad_()
    b, c = (torch.randn(1, length, 2, 5, generator=gen).to(dtype).requires_grad_() for _ in range(2))
    a = -torch.rand(4, generator=gen)
    d, bias = torch.rand(4, generator=gen).to(dtype), torch.randn(4, generator=gen).to(dtype)
    dy = torch.randn(x.shape, generator=gen)
    seq = (torch.arange(length).view(1, -1) // (chunk + 3)).int() if packed else None

    def scan():
        return mamba_chunk_scan.mamba_grouped_chunk_scan(
            x, dt, a, b, c, chunk, d, bias, None, True, (0.0, float("inf")), seq, return_final_states=False
        )[0]

    def forward_backward(reuse):
        launches.clear()
        out = scan()
        grads = torch.autograd.grad(out, (x, dt, b, c), dy)
        assert sum(name == "_chunk_cb_fwd_kernel" for name, _ in launches) == (1 if reuse else 2)
        assert dict(launches)["_chunk_bwd_dx_kernel"]["HAS_SAVED_Y_OFF"] == (reuse and length > chunk)
        return out, grads

    with torch.no_grad():
        scan()
    assert not dict(launches)["_chunk_scan_out_fwd_kernel"]["SAVE_Y_OFF"]
    actual = forward_backward(True)
    monkeypatch.setattr(mamba_chunk_scan, "MAX_SCAN_AUX_BYTES", 0)
    torch.testing.assert_close(actual, forward_backward(False), atol=0, rtol=0)
    reference = _scan_reference(x, dt, a, b, c, d, bias, seq)
    expected = reference, torch.autograd.grad(reference, (x, dt, b, c), dy)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)


def test_warm_scan_covers_frozen_backward_with_and_without_saved_projection(monkeypatch):
    launches = _cpu_kernels(monkeypatch, mamba_chunk_scan)
    monkeypatch.setattr(mamba_chunk_scan, "_warmed_keys", set())
    monkeypatch.setattr(mamba_chunk_scan, "_WARM_SHAPES", ((2, True),))

    def warm(d_dtype):
        mamba_chunk_scan.warm_mamba_chunk_scan_kernels(
            torch.device("cpu"),
            heads=2,
            head_dim=3,
            state_size=5,
            groups=1,
            chunk_size=4,
            dtypes=(torch.bfloat16,),
            d_dtype=d_dtype,
            dt_bias_dtype=torch.bfloat16,
        )

    for dtype in (torch.bfloat16, torch.float32):
        warm(dtype)
        frozen = [kw for name, kw in launches if name == "_chunk_bwd_dx_kernel" and not kw["NEED_DD"]]
        assert {(kw["HAS_SEQ_IDX"], kw["HAS_SAVED_Y_OFF"]) for kw in frozen} == set(product((True, False), repeat=2))
        launches.clear()
        warm(dtype)
        assert not launches


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
