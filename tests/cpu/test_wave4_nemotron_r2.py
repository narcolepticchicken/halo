"""Execute the frozen head, residual norm and routing kernels on CPU against independent torch references."""

import functools
from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig, NemotronHModel

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import fused_add_rms_norm, head_logprobs, moe_route_sort
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from halo.models.families import nemotron_h
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.cpu.test_wave4_nemotron_r1 import _cpu_kernels, _Operations


def _head_on_cpu(monkeypatch):
    launches = _cpu_kernels(monkeypatch, head_logprobs)
    head_logprobs.tl.max = torch.amax
    head_logprobs.tl.math = SimpleNamespace(div_rn=torch.div)
    monkeypatch.setattr(head_logprobs, "libdevice", SimpleNamespace(exp=torch.exp, log=torch.log, mul_rn=torch.mul))
    monkeypatch.setattr(head_logprobs, "_FROZEN_DEVICE_TYPES", {"cpu"})
    return launches


def _norm_on_cpu(monkeypatch):
    launches = _cpu_kernels(monkeypatch, fused_add_rms_norm)
    fused_add_rms_norm.tl.math = SimpleNamespace(div_rn=torch.div)
    return launches


@pytest.mark.parametrize("save", [True, False])
def test_wide_head_reduces_many_stripes_before_normalization(monkeypatch, save):
    launches = _head_on_cpu(monkeypatch)
    block = head_logprobs._FROZEN_FWD_BLOCK
    vocab = 33 * block + 1
    gen = torch.Generator().manual_seed(940)
    targets = torch.tensor([0, block, vocab - 1, -1, vocab])
    x = torch.randn(len(targets), 19, generator=gen, requires_grad=True)
    w = torch.randn(vocab, x.shape[-1], generator=gen) / x.shape[-1] ** 0.5
    dy = torch.randn(len(targets), 3, generator=gen)[:, 2]
    if not save:
        monkeypatch.setattr(head_logprobs, "_FROZEN_SAVE_ELEMENTS", 0)
    y, ent = head_logprobs.chunked_head_logprobs(x, w, targets, None, 0.7, compute_entropy=True)
    z = (x @ w.T) * (1.0 / 0.7)
    valid = (targets >= 0) & (targets < vocab)
    selected = z[torch.arange(len(targets)), targets.masked_fill(~valid, 0)].masked_fill(~valid, 0)
    ref = selected - torch.logsumexp(z, -1)
    # A wide CPU log_softmax can lose more than 1e-5 in the entropy reference alone.
    logp = z.double().log_softmax(-1)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(ent.double(), -(logp.exp() * logp).sum(-1), atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(y, x, dy), torch.autograd.grad(ref, x, dy), atol=1e-5, rtol=0)
    assert len(launches) == 2


def test_kernel_warmups_cover_backward_and_both_norm_outputs(monkeypatch):
    head = _head_on_cpu(monkeypatch)
    norm = _norm_on_cpu(monkeypatch)
    device = torch.device("cpu")
    head_logprobs.warm_frozen_head_logprobs_kernels(device, torch.bfloat16)
    assert [name for name, _ in head] == ["_frozen_head_logprobs_fwd_kernel", "_frozen_head_logprobs_bwd_kernel"]
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    for final in (True, False):
        fused_add_rms_norm.warm_add_rms_norm_kernels(device, 31, torch.bfloat16, torch.float32, final=final)
    assert [(kw["HAS_DS"], kw["NEED_DW"]) for name, kw in norm if name.endswith("_bwd_kernel")] == [
        (residual, trainable) for residual in (False, True) for trainable in (False, True)
    ]


@pytest.mark.parametrize("retain", [True, False])
@pytest.mark.parametrize("entropy", [False, True])
@pytest.mark.parametrize(
    "dtype,weight_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_frozen_head_ragged_chunks(monkeypatch, retain, entropy, dtype, weight_dtype):
    launches = _head_on_cpu(monkeypatch)
    monkeypatch.setattr(head_logprobs, "_FROZEN_CHUNK_ROWS", 4)
    monkeypatch.setattr(head_logprobs, "_FROZEN_FWD_BLOCK", 16)
    monkeypatch.setattr(head_logprobs, "_FROZEN_BWD_BLOCK", 16)
    gen = torch.Generator().manual_seed(132)
    hidden = torch.randn(2, 5, 7, generator=gen).to(dtype).requires_grad_()
    weight = torch.randn(37, 7, generator=gen).to(weight_dtype)
    targets = torch.tensor([0, 36, 16, -100, 37, 7, 21, 35, 33, 1]).repeat_interleave(2)[1::2].view(2, 5)
    upstream = torch.randn(2, 5, 3, generator=gen)[:, :, 1]
    size = targets.numel() * weight.size(0)
    monkeypatch.setattr(head_logprobs, "_FROZEN_SAVE_ELEMENTS", size if retain else size - 1)
    with torch.autocast("cpu", dtype=torch.bfloat16), _Operations() as fwd:
        logps, ent = head_logprobs.chunked_head_logprobs(hidden, weight, targets, None, 0.7, compute_entropy=entropy)
    with _Operations() as bwd:
        (dx,) = torch.autograd.grad(logps, hidden, upstream, retain_graph=True)
    assert fwd.gemms == 3 and bwd.gemms == (3 if retain else 6)
    assert len(launches) == 6
    (dx2,) = torch.autograd.grad(logps, hidden, upstream)
    torch.testing.assert_close(dx2, dx, atol=0, rtol=0)

    logits = (hidden.float() @ weight.to(dtype).float().T) * (1.0 / 0.7)
    valid = (targets >= 0) & (targets < weight.size(0))
    picked = logits.gather(-1, targets.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
    ref = picked.masked_fill(~valid, 0) - torch.logsumexp(logits, dim=-1)
    (ref_dx,) = torch.autograd.grad(ref, hidden, upstream)
    torch.testing.assert_close(logps, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(dx, ref_dx, atol=1e-5, rtol=0)
    if entropy:
        logp = logits.log_softmax(-1)
        assert not ent.requires_grad
        torch.testing.assert_close(ent, -(logp.exp() * logp).sum(-1), atol=1e-5, rtol=0)
    else:
        assert ent is None


def test_head_beyond_two_full_chunks_with_broadcast_gradient(monkeypatch):
    launches = _head_on_cpu(monkeypatch)
    rows = head_logprobs._FROZEN_CHUNK_ROWS * 2 + 1
    gen = torch.Generator().manual_seed(8)
    x = torch.randn(rows, 5, generator=gen, requires_grad=True)
    w = torch.randn(13, 5, generator=gen)
    ids = torch.randint(w.shape[0], (rows,), generator=gen, dtype=torch.int32)
    logps, _ = head_logprobs.chunked_head_logprobs(x, w, ids, None, 1.0)
    ref = (x @ w.T).log_softmax(-1).gather(-1, ids.long()[:, None]).view(-1)
    torch.testing.assert_close(logps, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(logps.sum(), x), torch.autograd.grad(ref.sum(), x), atol=1e-5, rtol=0
    )
    assert len(launches) == 6


@pytest.mark.parametrize("save", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_frozen_head_rounds_only_the_gradient_gemm_operands(monkeypatch, save, dtype):
    _head_on_cpu(monkeypatch)
    # CUDA's tensor-core GEMM takes a half-precision gradient. mm_fp32 on CPU widens it for the multiply.
    monkeypatch.setattr(head_logprobs, "gemm_dtype", lambda tensor: tensor.dtype)
    monkeypatch.setattr(head_logprobs, "_FROZEN_SAVE_ELEMENTS", 10000 if save else 0)
    monkeypatch.setattr(head_logprobs, "_FROZEN_CHUNK_ROWS", 3)
    gen = torch.Generator().manual_seed(75)
    x = torch.randn(7, 17, generator=gen).to(dtype).requires_grad_()
    w = torch.randn(97, 17, generator=gen).to(dtype)
    ids = torch.tensor([-1, 0, 1, 96, 97, 2, 38])
    dy = torch.randn(7, 2, generator=gen)[:, 0]
    inv_t = 1.0 / 1.3
    y, _ = head_logprobs.chunked_head_logprobs(x, w, ids, None, 1.3)
    (dx,) = torch.autograd.grad(y, x, dy)
    z = (x.float() @ w.float().T) * inv_t
    p = (z - torch.logsumexp(z, -1, keepdim=True)).exp()
    onehot = ids[:, None] == torch.arange(w.size(0))
    dz = (torch.where(onehot, dy[:, None], 0.0) - dy[:, None] * p) * inv_t
    ref = (dz.to(dtype).float() @ w.float()).to(dtype)
    ref_y = z[torch.arange(len(ids)), ids.clamp(0, len(w) - 1)].masked_fill(~onehot.any(-1), 0) - z.logsumexp(-1)
    torch.testing.assert_close(y, ref_y, atol=1e-5, rtol=0)
    torch.testing.assert_close(dx, ref, atol=0, rtol=0)
    assert not torch.equal(ref, (dz @ w.float()).to(dtype))


def test_empty_and_mismatched_target_rows(monkeypatch):
    launches = _head_on_cpu(monkeypatch)
    x = torch.empty(0, 5, requires_grad=True)
    weight = torch.ones(5, 5)
    logps, ent = head_logprobs.chunked_head_logprobs(
        x, weight, torch.empty(0, dtype=torch.long), None, 1.0, compute_entropy=True
    )
    (dx,) = torch.autograd.grad(logps.sum(), x)
    assert logps.shape == ent.shape == (0,) and dx.shape == x.shape
    assert not launches
    with pytest.raises(ValueError, match="one target per hidden row"):
        head_logprobs.chunked_head_logprobs(weight, weight, torch.arange(3), None, 1.0)


def test_lazy_tiles_serve_nonplain_heads(monkeypatch):
    launches = _head_on_cpu(monkeypatch)
    compiled = []

    def record(fn, **kwargs):
        assert kwargs["fullgraph"] and kwargs["dynamic"]
        compiled.append(fn)
        return fn

    monkeypatch.setattr(torch, "compile", record)
    monkeypatch.setattr(head_logprobs, "_COMPILED_DEVICE_TYPES", {"cpu"})
    monkeypatch.setattr(head_logprobs, "_COMPILED_TILES", None)
    x = torch.eye(5, requires_grad=True)
    w = torch.arange(35).view(7, 5).float() / 20
    ids = torch.arange(5)
    y, _ = head_logprobs.chunked_head_logprobs(x, w, ids, None, 1.0)
    torch.autograd.grad(y.sum(), x)
    assert not compiled and len(launches) == 2
    for bias, opts in (
        (torch.ones(7), {}),
        (None, {"softcap": 2.0}),
        (None, {"logit_scale": 0.2}),
        (None, {"low_rank": [head_logprobs.LowRankDelta(x, w[:2], w[:, :2], 0.1)]}),
    ):
        y, _ = head_logprobs.chunked_head_logprobs(x, w, ids, bias, 1.0, **opts)
        torch.autograd.grad(y.sum(), x)
    candidates = ids[:, None].expand(-1, 2)
    y, _ = head_logprobs.chunked_head_logprobs(x, w, candidates, None, 1.0)
    torch.autograd.grad(y.sum(), x)
    w.requires_grad_()
    y, _ = head_logprobs.chunked_head_logprobs(x, w, ids, None, 1.0)
    ref = (x @ w.T).log_softmax(-1).diagonal()
    torch.testing.assert_close(torch.autograd.grad(y.sum(), (x, w)), torch.autograd.grad(ref.sum(), (x, w)))
    assert compiled == [head_logprobs._forward_tile, head_logprobs._backward_tile]
    assert len(launches) == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("train_weight", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_add_rms_norm_gradients(monkeypatch, dtype, weight_dtype, train_weight, final):
    launches = _norm_on_cpu(monkeypatch)
    monkeypatch.setattr(fused_add_rms_norm, "_MAX_DW_ROWS", 3)
    gen = torch.Generator().manual_seed(421)
    shape = (2, 5, 23)
    residual, mixer = [torch.randn(*shape, 2, generator=gen).to(dtype)[..., 1].requires_grad_() for _ in range(2)]
    weight = torch.randn(shape[-1], generator=gen).to(weight_dtype).requires_grad_(train_weight)
    dy = torch.randn(*shape, 2, generator=gen).to(dtype if final else weight_dtype)[..., 0]
    ds = torch.randn(shape[-1], generator=gen).to(dtype).expand(shape)
    eps = 3e-5
    out_dtype = dtype if final else weight.dtype
    summed, y = fused_add_rms_norm._FusedAddRMSNorm.apply(residual, mixer, weight, eps, out_dtype)
    reference = residual + mixer
    norm = SimpleNamespace(weight=weight, variance_epsilon=eps)
    ref_y = nemotron_h.UPSTREAM_RMS_NORM_FORWARD(norm, reference.to(out_dtype))
    torch.testing.assert_close(summed, reference, atol=0, rtol=0)
    torch.testing.assert_close(y, ref_y, atol=1e-5, rtol=0)
    leaves = (residual, mixer, weight) if train_weight else (residual, mixer)
    grads = (dy,) if final else (dy, ds)
    actual = torch.autograd.grad((y,) if final else (y, summed), leaves, grads)
    expected = torch.autograd.grad((ref_y,) if final else (ref_y, reference), leaves, grads)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    assert len(launches) == 2


def test_residual_only_and_empty_norm_gradients(monkeypatch):
    _norm_on_cpu(monkeypatch)
    for rows in (0, 3):
        x = torch.ones(rows, 7, requires_grad=True)
        w = torch.arange(7, dtype=torch.float32, requires_grad=True)
        s, y = fused_add_rms_norm._FusedAddRMSNorm.apply(x, x, w, 1e-5, x.dtype)
        dx, dw = torch.autograd.grad(s.sum() if rows else y.sum(), (x, w), allow_unused=True)
        torch.testing.assert_close(dx, 2 * torch.ones_like(x))
        if rows:
            assert dw is None
        else:
            torch.testing.assert_close(dw, torch.zeros_like(w))


def _tiny_backbone():
    nemotron_h.apply_nemotron_h_patches()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(55)
        cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
        cfg._attn_implementation = "sdpa"
        return NemotronHModel(cfg).float().train()


@pytest.mark.parametrize("mask_dtype", [None, torch.bool, torch.float32, torch.long])
def test_mixed_backbone_reuses_padding_mask_and_matches_each_gradient(monkeypatch, mask_dtype):
    model = _tiny_backbone()
    gen = torch.Generator().manual_seed(422)
    x = torch.randn(2, 7, model.config.hidden_size, generator=gen, requires_grad=True)
    dy = torch.randn(x.shape, generator=gen)
    positions = torch.arange(x.size(1)).unsqueeze(0)
    mask = None if mask_dtype is None else (positions >= torch.tensor([[2], [0]])).to(mask_dtype)
    masks = {"linear_attention": mask}
    ref = x
    for block in model.layers:
        ref = block(ref, attention_mask=masks.get(block.block_type), position_ids=positions)
    ref = model.norm_f(ref)
    leaves = (x, *model.parameters())
    expected = torch.autograd.grad(ref, leaves, dy, allow_unused=True)

    launches = _norm_on_cpu(monkeypatch)
    seen_masks = []

    def record(hidden, attention_mask):
        seen_masks.append(attention_mask)
        return nemotron_h._apply_mask_to_padding_states(hidden, attention_mask)

    def run_kernel(r, m, w, eps, *, cast_input=True):
        return fused_add_rms_norm._FusedAddRMSNorm.apply(r, m, w, eps, w.dtype if cast_input else r.dtype)

    monkeypatch.setattr(nemotron_h.nemotron_modeling, "apply_mask_to_padding_states", record)
    monkeypatch.setattr(nemotron_h, "fused_add_rms_norm", run_kernel)
    y = nemotron_h._run_fused_nemotron_layers(model, x, 0, masks, positions, {})
    actual = torch.autograd.grad(y, leaves, dy, allow_unused=True)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert len(launches) == 2 * len(model.layers)
    assert len(seen_masks) == 2 * sum(block.block_type == "linear_attention" for block in model.layers)
    if mask is None:
        assert all(m is None for m in seen_masks)
    else:
        torch.testing.assert_close(seen_masks[0], mask.to(x.dtype).unsqueeze(-1))
        assert all(m is seen_masks[0] for m in seen_masks)


def test_checkpoint_and_hook_boundaries_and_native_norm(monkeypatch):
    block = _tiny_backbone().layers[0]
    norm = block.norm
    assert nemotron_h._can_inline_nemotron_block(block)
    with block.register_forward_pre_hook(lambda *_: None):
        assert not nemotron_h._can_inline_nemotron_block(block)
    block.gradient_checkpointing = True
    assert not nemotron_h._can_inline_nemotron_block(block)
    assert nemotron_h._is_plain_nemotron_norm(norm)
    with norm.register_full_backward_hook(lambda *_: None):
        assert not nemotron_h._is_plain_nemotron_norm(norm)

    # A load can bind the native function to an existing instance after replacing the modeling class.
    class NativeNorm(type(norm)):
        forward = native_rms_norm_forward
        native_rms_casting_mode = "gemma"

    monkeypatch.setattr(nemotron_h.nemotron_modeling, "NemotronHRMSNorm", NativeNorm)
    assert nemotron_h._is_plain_nemotron_norm(NativeNorm(7))
    monkeypatch.setattr(norm, "forward", functools.partial(native_rms_norm_forward, norm))
    norm.native_rms_casting_mode = "gemma"
    assert nemotron_h._is_plain_nemotron_norm(norm)
    norm.native_rms_casting_mode = "llama"
    assert not nemotron_h._is_plain_nemotron_norm(norm)
    norm.native_rms_casting_mode = "gemma"

    @functools.wraps(native_rms_norm_forward)
    def custom(module, x):
        return native_rms_norm_forward(module, x) + 1.0

    monkeypatch.setattr(norm, "forward", functools.partial(custom, norm))
    assert not nemotron_h._is_plain_nemotron_norm(norm)


def test_fusion_eligibility_and_mixer_hook_gets_original_mask(monkeypatch):
    model = _tiny_backbone()
    x = torch.ones(2, 6, model.config.hidden_size)
    block = next(block for block in model.layers if block.block_type == "linear_attention")
    with monkeypatch.context() as probe:
        probe.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        assert nemotron_h._can_fuse_nemotron_backbone(model, x)
        with block.norm.register_forward_hook(lambda *_: None):
            assert not nemotron_h._can_fuse_nemotron_backbone(model, x)
        with torch.nn.modules.module.register_module_forward_hook(lambda *_: None):
            assert not nemotron_h._can_fuse_nemotron_backbone(model, x)
        probe.setattr(block, "gradient_checkpointing", True)
        assert not nemotron_h._can_fuse_nemotron_backbone(model, x)

    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    mask[0, :2] = False
    observed = []

    def record(_module, _args, kwargs):
        observed.append(kwargs["attention_mask"])

    with block.mixer.register_forward_pre_hook(record, with_kwargs=True):
        nemotron_h._run_fused_nemotron_layers(
            model, x, 0, {"linear_attention": mask}, torch.arange(x.size(1))[None], {}
        )
    assert len(observed) == 1 and observed[0] is mask


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_route_keys_preserve_repeated_experts_and_gate_gradients(monkeypatch, distributed, weight_dtype):
    _cpu_kernels(monkeypatch, moe_route_sort)
    gen = torch.Generator().manual_seed(44)
    experts = torch.randint(0, 13, (271, 5), generator=gen)
    experts[::3, :3] = 12
    if distributed:
        experts[::5, 2] = -1
        experts[::9, 3] = 2**35
    counts = tuple((experts == i).sum().item() for i in range(13)) if distributed else None
    weights = torch.randn(5, len(experts), generator=gen).T.requires_grad_()
    actual = moe_route_sort._counting_sort(experts, weights, 13, counts, weight_dtype)
    ref = moe_route_sort._argsort_routing(experts, weights, 13, counts)
    ref = (ref[0], ref[1].to(weight_dtype), *ref[2:])
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    dy = torch.randn(len(ref[1]), 2, generator=gen).to(weight_dtype)[:, 1]
    torch.testing.assert_close(
        torch.autograd.grad(actual[1], weights, dy), torch.autograd.grad(ref[1], weights, dy), atol=0, rtol=0
    )


def test_grouped_route_writes_rounded_gates_before_weighted_sum(monkeypatch):
    class Routed(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    class Layer(EPExpertComputeMixin):
        ep_size = 1
        experts_per_rank = 3

        def _grouped_expert_ffn(self, sorted_tokens, offs, sorted_expert_ids, output_dtype):
            return sorted_tokens * (sorted_expert_ids[:, None] + 1).to(output_dtype)

    launches = _cpu_kernels(monkeypatch, moe_route_sort)
    x = torch.tensor([[1, 2], [-3, 4], [2, -5]], dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[2, 1], [1, 0], [0, 2]])
    w = torch.tensor([[0.91, 0.09], [0.73, 0.27], [0.344, 0.656]], requires_grad=True)
    layer = Layer()
    y = layer._compute_experts_grouped(x, ids.as_subclass(Routed), w.as_subclass(Routed), x.dtype, recv_counts=None)
    ref = layer._compute_experts_grouped(x, ids, w, x.dtype, recv_counts=None)
    assert len(launches) == 3
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, w)), torch.autograd.grad(ref.sum(), (x, w)), atol=0, rtol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
