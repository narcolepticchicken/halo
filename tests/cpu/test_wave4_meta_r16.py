#!/usr/bin/env python
"""Folded head gradients, per-head attention saves and streaming Muse FP8 rows on CPU and offline SM90."""

import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import triton
from torch import nn
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import muse_attention as attention
from halo.kernels import muse_fp8 as fp8
from halo.kernels import muse_head_ce as ce
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families import muse_glimmer as muse
from halo.models.gradient_checkpointing import RecomputeScope
from tests.cpu import test_wave4_meta_r12 as r12
from tests.cpu.models.test_wave4_muse_fp8 import _round_rows, _tiny_muse
from tests.cpu.test_wave4_meta_r9 import _CpuKernel
from tests.cpu.test_wave4_meta_r13 import _measure

kernels = r12.kernels


@pytest.fixture(scope="module")
def release():
    path = Path(__file__).parents[1] / "common" / "muse_glimmer_release_config.json"
    return json.loads(path.read_text())["text_config"]


def _projections(cfg):
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    mid = cfg["intermediate_size"]
    return (cfg["hidden_size"],), (q, kv, kv, q), (mid,), (mid, mid)


@pytest.fixture
def cuda_bodies(kernels, monkeypatch):
    """Use the same CPU tile interpreter for the CE producer, its FP8 consumer, and both Q/K kernels."""
    ops = fp8.tl
    for module, names in (
        (ce, ("magnitude", "row_scale", "_muse_frozen_head_ce_kernel")),
        (fp8, ("_quantize_with_scales_kernel",)),
        (
            attention,
            (
                "magnitude",
                "row_scale",
                "round_row",
                "_qk_tile",
                "_muse_qk_norm_rope_fwd_kernel",
                "_muse_qk_norm_rope_bwd_kernel",
            ),
        ),
    ):
        monkeypatch.setattr(module, "tl", ops)
        for name in names:
            kernel = getattr(module, name)
            monkeypatch.setattr(module, name, _CpuKernel(kernel, ops) if name.endswith("_kernel") else kernel.fn)
    monkeypatch.setattr(ce, "_mul_rn", torch.mul)
    monkeypatch.setattr(ce, "_div_rn", torch.div)
    monkeypatch.setattr(ce, "libdevice", torch)
    monkeypatch.setattr(ce, "_TANH_SMALL_Z", 0.005)
    return kernels


def _count_bf16_reads(monkeypatch):
    reads = []
    load = fp8.tl.load

    def read(ptr, mask=None, other=0):
        value = load(ptr, mask, other)
        if ptr.flat.dtype == torch.bfloat16:
            reads.append(value.numel() if mask is None else int(mask.expand_as(value).sum()))
        return value

    monkeypatch.setattr(fp8.tl, "load", read)
    return reads


@pytest.mark.parametrize("predictions", [False, True])
def test_ce_reuses_rounded_gradient_for_scales_and_consumes_each_column_once(cuda_bodies, monkeypatch, predictions):
    torch.manual_seed(16)
    width = 2 * ce._VOCAB_TILE + 17
    raw = torch.randn(5, width, dtype=torch.bfloat16)
    raw[:, ce._VOCAB_TILE - 1 : ce._VOCAB_TILE + 1] = 100
    targets = torch.tensor([-100, 0, 23, ce._VOCAB_TILE, width - 1])
    fold = torch.randn(1, width)
    fold[0, -1] = 1e5
    expected_loss, expected_pred, dr = ce._cpu_chunk_ce_and_grad(
        raw, targets, 0.375, 3.25, return_preds=predictions, compute_grad=True
    )
    expected_q, expected_scale = fp8.quantize_muse_rows((dr,), fold)
    scales = torch.empty_like(expected_scale)
    preds = torch.empty_like(targets) if predictions else None
    losses = torch.empty_like(expected_loss)
    reads = _count_bf16_reads(monkeypatch)
    with cuda_bodies:
        ce._cuda_chunk_ce_and_grad(raw, targets, losses, preds, 0.375, 3.25, True, fold, scales)
        assert sum(reads) == 2 * raw.numel()
        reads.clear()
        q, used = fp8.quantize_muse_rows((raw,), fold, scales=scales)
    assert sum(reads) == raw.numel() and used is scales
    torch.testing.assert_close(
        (losses, preds, raw, q.float(), scales),
        (expected_loss, expected_pred, dr, expected_q.float(), expected_scale),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("folded", [False, True])
def test_supplied_scales_control_rounding_on_strided_rows(cuda_bodies, folded):
    torch.manual_seed(731)
    x = torch.randn(4, 200, dtype=torch.bfloat16)[:, 1::2]
    fold = torch.randn(1, x.size(1)) if folded else None
    scales = torch.tensor([[1.0], [0.125], [1e-12], [float("nan")]])
    expected = x.float() if fold is None else x.float() * fold
    expected = (expected / scales).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    cpu, _ = fp8.quantize_muse_rows((x,), fold, scales=scales)
    with cuda_bodies:
        gpu, _ = fp8.quantize_muse_rows((x,), fold, scales=scales)
    torch.testing.assert_close((cpu.float(), gpu.float()), (expected, expected), rtol=0, atol=0, equal_nan=True)
    for invalid in (scales.view(-1), scales.double(), scales[:3], scales.repeat(1, 2)[:, :1]):
        with pytest.raises(ValueError, match="Precomputed Muse scales"):
            fp8.quantize_muse_rows((x,), fold, scales=invalid)
    with pytest.raises(ValueError, match="Precomputed Muse scales"):
        fp8.quantize_muse_rows(x.chunk(2, dim=1), fold, scales=scales)


def test_ce_nonfinite_fold_propagates_and_ignored_rows_get_the_floor(cuda_bodies):
    raw = torch.zeros(2, 19, dtype=torch.bfloat16)
    scales = torch.empty(2, 1)
    fold = torch.ones(1, raw.size(1))
    targets = torch.tensor([0, -100])
    with cuda_bodies:
        ce._cuda_chunk_ce_and_grad(raw, targets, torch.empty(2), None, 0.2, 20.0, True, fold, scales)
        assert scales[1] == 1e-12 and not raw[1].count_nonzero()
        fold[0, -1] = torch.inf
        ce._cuda_chunk_ce_and_grad(raw, targets, torch.empty(2), None, 0.2, 20.0, True, fold, scales)
        assert scales.isnan().all()


@pytest.mark.parametrize("predictions", [False, True])
def test_packed_head_chunks_pass_owned_scales_only_in_training(cuda_bodies, monkeypatch, predictions):
    torch.manual_seed(811)
    head = nn.Linear(32, 4112, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), head.weight.numel(), 32)
    slab = fp8.pack_muse_fp8_group((head,), ws, unadapted_tail=1)
    ws.retain_transposes({slab: [head.weight]}, slab.weight.nbytes)
    x = torch.randn(7, 32, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.tensor([0, -100, 13, 2047, 2048, 101, 4111])
    options = {"output_multiplier": 0.375, "softcap": 3.25, "return_preds": predictions, "chunk_rows": 3}
    expected, pred = ce.muse_frozen_head_ce_sum(head, x, targets, **options)
    (dx,) = torch.autograd.grad(expected, x)
    seen = []
    original = fp8.MuseFP8Slab.input_grad

    def record(self, parts, **kwargs):
        scales = kwargs["scales"]
        assert scales.untyped_storage().data_ptr() != ws.scratch.data_ptr()
        seen.append((scales.data_ptr(), scales.shape))
        return original(self, parts, **kwargs)

    monkeypatch.setattr(fp8.MuseFP8Slab, "input_grad", record)
    with cuda_bodies:
        ce.warm_muse_fp8_head_ce_kernels(slab)
        loss, got_pred = ce.muse_frozen_head_ce_sum(head, x, targets, **options)
        with torch.no_grad():
            inference = ce.muse_frozen_head_ce_sum(head, x, targets, **options)
    assert [shape for _, shape in seen] == [(3, 1), (3, 1), (1, 1)]
    assert len({addr for addr, _ in seen}) == 1
    (actual_dx,) = torch.autograd.grad(loss, x)
    torch.testing.assert_close(
        (loss, got_pred, actual_dx, inference), (expected, pred, dx, (expected, pred)), rtol=0, atol=0
    )


@pytest.mark.parametrize("folded", [False, True])
def test_release_row_read_counts_and_fp8_parity(kernels, release, monkeypatch, folded):
    torch.manual_seed(34)
    reads = _count_bf16_reads(monkeypatch)
    for widths, passes in zip(_projections(release), (1, 1, 2, 2), strict=True):
        parts = tuple(torch.randn(2, w + 3, dtype=torch.bfloat16)[:, 1 : w + 1] for w in widths)
        fold = torch.randn(1, sum(widths)) if folded else None
        dense = torch.cat(parts, dim=1).float()
        expected = _round_rows(dense if fold is None else dense * fold)
        reads.clear()
        with kernels:
            q, scale = fp8.quantize_muse_rows(parts, fold)
        assert sum(reads) == passes * dense.numel()
        torch.testing.assert_close((q.float(), scale), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rope,needs,dim", [(0, (True, True), 128), (1, (True, False), 38), (2, (False, True), 38), (2, (True, True), 128)]
)
def test_qk_forward_is_exact_and_only_backward_uses_per_head_fp8(cuda_bodies, monkeypatch, rope, needs, dim):
    torch.manual_seed(174)
    packed = torch.randn(2, 3, 17, dim, dtype=torch.bfloat16)
    packed[:, :, 0].zero_()
    packed[:, :, 4].mul_(16)
    q, k = packed[:, :, :11].requires_grad_(needs[0]), packed[:, :, 11:13].requires_grad_(needs[1])
    angles = torch.randn(rope, 3, dim, dtype=q.dtype)
    cos, sin = (angles.cos(), angles.sin()) if rope else (None, None)
    args = q, k, cos, sin
    options = {"eps": 1e-5, "q_scale": 1.25}
    selected = tuple(x for x in (q, k) if x.requires_grad)
    ref = attention.muse_qk_norm_rope(*args, **options)
    grad = tuple(torch.randn_like(x) for x in ref)
    cpu = attention.muse_qk_norm_rope(*args, **options, retain_fp8=True)
    torch.testing.assert_close(cpu, ref, atol=0, rtol=0)
    reads = _count_bf16_reads(monkeypatch)
    with cuda_bodies:
        plain = attention.muse_qk_norm_rope(*args, **options)
        original_reads = sum(reads)
        reads.clear()
        fused = attention.muse_qk_norm_rope(*args, **options, retain_fp8=True)
        assert sum(reads) == original_reads
        torch.testing.assert_close(fused, plain, rtol=0, atol=0)
    for result in (cpu, fused):
        saved = result[0].grad_fn.saved_tensors
        for i, x in enumerate((q, k)):
            data, scale = saved[i], saved[6 + i]
            assert data.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
            assert data.is_contiguous() and data.nbytes + scale.nbytes == x.numel() + 4 * x.numel() // dim
            expected, s = _round_rows(x.detach().reshape(-1, dim))
            torch.testing.assert_close(
                (data.float().view_as(expected), scale.view_as(s)), (expected, s), rtol=0, atol=0
            )
        assert all(t is None or t.untyped_storage().data_ptr() != packed.data_ptr() for t in saved)
    cpu_grad = torch.autograd.grad(cpu, selected, grad)
    with cuda_bodies:
        fused_grad = torch.autograd.grad(fused, selected, grad)
    torch.testing.assert_close(fused_grad, cpu_grad, rtol=0.008, atol=1e-5)


def test_qk_empty_nonfinite_and_unsupported_precision(cuda_bodies):
    empty = torch.empty(1, 0, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    opts = {"eps": 1e-5, "q_scale": 1.0, "retain_fp8": True}
    q, k = attention.muse_qk_norm_rope(empty, empty, None, None, **opts)
    assert torch.autograd.grad(q.sum() + k.sum(), empty)[0].shape == empty.shape
    bad = torch.ones(1, 1, 2, 32, dtype=torch.bfloat16)
    bad[0, 0, 0, 0], bad[0, 0, 1, -1] = torch.inf, torch.nan
    with cuda_bodies:
        out, _ = attention.muse_qk_norm_rope(bad.requires_grad_(), bad, None, None, **opts)
        assert out.grad_fn.saved_tensors[6].isnan().all()
    with pytest.raises(ValueError, match="BF16"):
        attention.muse_qk_norm_rope(bad.float(), bad.float(), None, None, **opts)


@pytest.mark.parametrize("pack_gate", [True, False])
def test_attention_isolates_v_only_for_retained_qk_outside_replay(monkeypatch, pack_gate):
    model = _tiny_muse(2)
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=pack_gate)
    layer = sac.plan_layers(model)[0]
    x = torch.randn(2, 7, layer.self_attn.q_proj.in_features, dtype=torch.bfloat16, requires_grad=True)
    modes = (sac.SAC_NO_CHECKPOINT,) * 2
    calls = []
    group = muse._lora_group_linear_with_extra_bases

    def capture(*args, **kwargs):
        outputs, extra = group(*args, **kwargs)
        if kwargs.get("retain_qk_fp8"):
            q, k, v = outputs
            assert v.untyped_storage().nbytes() == v.nbytes
            assert all(t.untyped_storage().data_ptr() != v.untyped_storage().data_ptr() for t in (q, k))
            calls.append(v.data_ptr())
        return outputs, extra

    monkeypatch.setattr(muse, "_lora_group_linear_with_extra_bases", capture)
    with patch.object(muse, "muse_qk_norm_rope", wraps=attention.muse_qk_norm_rope) as norm:
        sac.apply_sac_policy(model, modes)
        torch.manual_seed(582)
        reference = layer(x)
        sac.apply_sac_policy(model, modes, fp8_layers=(True, True))
        with RecomputeScope():
            layer(x)
        with torch.no_grad():
            layer(x)
        torch.manual_seed(582)
        result = layer(x)
        assert [c.kwargs["retain_fp8"] for c in norm.call_args_list] == [False, False, False, True]
    assert len(calls) == 1
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert torch.autograd.grad(result.sum(), x)[0].isfinite().all()


def test_probe_prices_per_head_scales_only_for_retained_layers(monkeypatch):
    model = _tiny_muse(2)
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    ids = torch.arange(24).reshape(2, -1)
    baseline = _measure(model, ids)
    measure = callback.StepMemoryProbe._measure_pair

    def cuda_measure(self, idx, target, run, x, bases):
        cuda_ids = set()

        def on_device(*args):
            outputs = run(*args)
            cuda_ids.update(id(t) for t in outputs)
            return outputs

        with patch.object(torch.Tensor, "is_cuda", property(lambda t: id(t) in cuda_ids)):
            return measure(self, idx, target, on_device, x, bases)

    monkeypatch.setattr(callback.StepMemoryProbe, "_measure_pair", cuda_measure)
    profiles = _measure(model, ids)
    total = sum(p.delta_bytes for p in profiles)
    assert sac.resolve_fp8_retention(profiles, total) == (profiles, None)
    priced, flags = sac.resolve_fp8_retention(profiles, total - 1)
    assert flags == (True, True)
    for layer, old, profile, after in zip(sac.plan_layers(model), baseline, profiles, priced, strict=True):
        attn = layer.self_attn
        width = attn.q_proj.out_features + attn.k_proj.out_features
        saving = ids.numel() * (width - 4 * (width // attn.head_dim))
        assert profile.fp8_extra_saved_bytes == old.fp8_extra_saved_bytes + saving
        assert after.delta_bytes == old.delta_bytes - old.fp8_gate_saved_bytes - old.fp8_extra_saved_bytes - saving
        assert after.all_proj_bytes == old.fp8_all_proj_bytes
        assert after.mlp_bytes == old.mlp_bytes - old.fp8_gate_saved_bytes
    capacity = sum(p.delta_bytes for p in priced)
    assert sac.solve_sac_knapsack(priced, capacity) == (sac.SAC_NO_CHECKPOINT,) * len(priced)
    monkeypatch.setenv("HALO_MUSE_FP8_RETENTION", "0")
    assert sac.resolve_fp8_retention(profiles, capacity) == (profiles, None)


def _five_steps(compressed):
    model = _tiny_muse(3)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    assert muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
    sac.apply_sac_policy(model, (sac.SAC_NO_CHECKPOINT,) * 3, fp8_layers=(compressed,) * 3)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    losses = []
    torch.manual_seed(412)
    for _ in range(5):
        ids = torch.randint(0, 128, (2, 19))
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses)


def test_five_step_lora_loss_with_zero_dropout():
    reference = _five_steps(False)
    retained = _five_steps(True)
    assert torch.equal(reference[0], retained[0]) and retained.diff().abs().sum() > 0
    assert (retained - reference).abs().max() <= 0.002


def test_offline_sm90_kernels(release, tmp_path, monkeypatch):
    """Compile the real launch arguments through PTXAS, without a GPU or a persistent compiler cache."""
    pytest.importorskip("triton._C.libtriton", reason="requires the native Linux Triton compiler")
    jit = pytest.importorskip("triton.runtime.jit")
    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_DUMP_PTXAS_LOG", "1")
    compiled = []

    def compile_launch(kernel, *args, grid, warmup, **kwargs):
        binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)
        bound, specialization, options = binder(*args, **kwargs)
        _, signature, constants, attrs = kernel._pack_args(backend, kwargs, bound, specialization, options)
        source = ASTSource(kernel, signature=signature, constexprs=constants, attrs=attrs)
        log = io.StringIO()
        with redirect_stdout(log):
            asm = triton.compile(source, target=target, options=options).asm
        assert ".target sm_90" in asm["ptx"]
        text = log.getvalue()
        usage = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", text)
        assert usage and usage.groups() == ("0", "0", "0"), text
        registers = int(re.search(r"Used (\d+) registers", text)[1])
        warps = options.get("num_warps", 4)
        if kernel is fp8._quantize_rows_kernel and not bound["KEEP"]:
            assert registers <= 64 and warps <= 8
        if kernel is fp8._quantize_with_scales_kernel:
            assert "tt.reduce" not in asm["ttir"]
        if kernel is fp8._gate_quantize_kernel:
            assert registers <= 64 and warps == 8
        compiled.append(kernel.__name__)
        flags = {name: bound[name] for name in ("OFFSETS", "KEEP", "RETURN_PREDS", "HAS_ROPE") if name in bound}
        if "W" in bound:
            flags["folded"] = bound["W"] is not None
        print(f"{kernel.__name__} {flags} {warps} warps, {registers} registers, no spills")

    monkeypatch.setattr(jit.JITFunction, "run", compile_launch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    for widths in _projections(release):
        parts = tuple(torch.empty(2, width, dtype=torch.bfloat16) for width in widths)
        fp8.quantize_muse_rows(parts, torch.empty(1, sum(widths)))
        if len(widths) == 1:
            fp8.quantize_muse_rows(parts)
    mid = release["intermediate_size"]
    g = torch.empty(2, mid, dtype=torch.bfloat16)
    scales = torch.empty(2, 1)
    fp8._quantize_gate(g, g, g, torch.empty_like(g, dtype=torch.float8_e4m3fn), scales, True)
    width = release["vocab_size"]
    raw = torch.empty(2, width, dtype=torch.bfloat16)
    fold = torch.empty(1, width)
    targets = torch.zeros(2, dtype=torch.long)
    for preds in (None, targets):
        ce._cuda_chunk_ce_and_grad(raw, targets, torch.empty(2), preds, 0.2, 20.0, True, fold, scales)
    fp8.quantize_muse_rows((raw,), fold, scales=scales)
    dim = release["head_dim"]
    q, k = (
        torch.empty(1, 2, release[name], dim, dtype=torch.bfloat16, requires_grad=True)
        for name in ("num_attention_heads", "num_key_value_heads")
    )
    for rot in (None, torch.empty(1, 2, dim, dtype=q.dtype)):
        qo, ko = attention.muse_qk_norm_rope(q, k, rot, rot, eps=1e-5, q_scale=1.25, retain_fp8=True)
        torch.autograd.grad((qo, ko), (q, k), (torch.empty_like(qo), torch.empty_like(ko)))
    assert compiled.count("_quantize_rows_kernel") == 6
    assert compiled.count("_muse_frozen_head_ce_kernel") == 2
    assert compiled.count("_quantize_with_scales_kernel") == 1
    assert compiled.count("_muse_qk_norm_rope_fwd_kernel") == compiled.count("_muse_qk_norm_rope_bwd_kernel") == 2
    assert compiled.count("_gate_quantize_kernel") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
