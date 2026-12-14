#!/usr/bin/env python
"""Muse FP8 precision, tiled kernels, head storage and adaptive memory planning on CPU."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import centered_rms_norm as rms
from halo.kernels import lora_dropout as lora
from halo.kernels import muse_attention as attention
from halo.kernels import muse_fp8 as fp8
from halo.kernels import muse_head_ce as ce
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families.muse_glimmer import apply_muse_fp8_backbone
from tests.cpu.models.test_wave4_muse_fp8 import _tiny_muse
from tests.cpu.test_wave4_meta_r7 import _head_reference


@pytest.mark.parametrize(("flag", "expected"), [(None, True), ("0", False), ("1", True)])
def test_cuda_fast_accum_is_bound_at_workspace_creation(monkeypatch, flag, expected):
    monkeypatch.delenv("HALO_MUSE_FP8_BWD_FP16", raising=False)
    monkeypatch.delenv("HALO_MUSE_FP8_FAST_ACCUM", raising=False)
    if flag is not None:
        monkeypatch.setenv("HALO_MUSE_FP8_FAST_ACCUM", flag)
    with FakeTensorMode(), patch.object(torch.cuda, "current_stream", lambda _device: object()):
        workspace = fp8.MuseFP8Workspace(torch.device("cuda"), 128, 16)
    monkeypatch.setenv("HALO_MUSE_FP8_FAST_ACCUM", str(int(not expected)))
    assert workspace.fast_accum is expected and not workspace.bwd_fp16


@pytest.mark.parametrize("enabled", [False, True])
def test_half_epilogue_scoped_to_input_gradient_of_paired_mlp(monkeypatch, enabled):
    monkeypatch.setenv("HALO_MUSE_FP8_BWD_FP16", str(int(enabled)))
    model = _tiny_muse(2)
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
    layer = sac.plan_layers(model)[0]
    projections = (layer.mlp.gate_proj, layer.mlp.down_proj, layer.self_attn.q_proj, layer.self_attn.o_proj)
    slabs = [p.base_layer.slab for p in projections] + [model.get_base_model().lm_head.slab]
    monkeypatch.setenv("HALO_MUSE_FP8_BWD_FP16", str(int(not enabled)))
    calls = []
    scaled_mm = fp8._scaled_mm

    def record(*args, **kwargs):
        result = scaled_mm(*args, **kwargs)
        calls.append(result.dtype)
        return result

    monkeypatch.setattr(fp8, "_scaled_mm", record)
    for slab in slabs:
        x = torch.randn(7, slab.weight.size(1), dtype=torch.bfloat16)
        output = slab.project(x)
        dy = torch.randn_like(output)
        dx = slab.input_grad(dy.split(slab.sizes, 1))
        q, scale = fp8.quantize_muse_rows((dy,), slab.scale)
        expected = q.float() @ slab.weight.float() * scale
        if enabled and slab is slabs[0]:
            expected = expected.half()
        torch.testing.assert_close(dx, expected.bfloat16(), rtol=0, atol=0)
    assert calls == [torch.bfloat16, torch.float16 if enabled else torch.bfloat16] + [torch.bfloat16] * 8


def test_half_overflow_remains_visible_and_bf16_default_stays_finite(monkeypatch):
    pair = tuple(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16).requires_grad_(False) for _ in range(2))
    for layer in pair:
        layer.weight.fill_(1)
    monkeypatch.delenv("HALO_MUSE_FP8_BWD_FP16", raising=False)
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), 512, 16)
    slab = fp8.pack_muse_fp8_group(pair, ws, gate_up=True)
    grads = (torch.full((2, 16), 4096, dtype=torch.bfloat16),) * 2
    assert slab.input_grad(grads).isfinite().all()
    ws.bwd_fp16 = True
    out = torch.empty_like(grads[0])
    assert slab.input_grad(grads, out=out) is out and out.isposinf().all()


def test_meta_head_accepts_output_slices_without_a_meta_out_kernel():
    device = torch.device("meta")
    ws = fp8.MuseFP8Workspace(device, 64 * 32, 32)
    weight = torch.empty(64, 32, dtype=torch.float8_e4m3fn, device=device)
    slab = fp8.MuseFP8Slab(weight, torch.ones(1, 64, device=device), (64,), ws, unadapted_tail=1)
    hidden = torch.empty(7, 32, dtype=torch.bfloat16, device=device)
    logits = hidden.new_empty((14, 64))[7:]
    dx = hidden.new_empty((14, 32))[7:]
    assert slab.project(hidden, out=logits) is logits
    assert slab.input_grad((logits,), out=dx) is dx
    assert (logits.storage_offset(), dx.storage_offset()) == (7 * 64, 7 * 32)


@pytest.mark.parametrize("half", [True, False])
def test_fp8_rejects_bad_destinations_before_writing(half):
    pair = tuple(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16).requires_grad_(False) for _ in range(2))
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), 512, 16)
    ws.bwd_fp16 = half
    slab = fp8.pack_muse_fp8_group(pair, ws, gate_up=True)
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    for bad in (x.float(), x[:1], torch.ones(16, 2, dtype=x.dtype).t(), x.to("meta")):
        with pytest.raises(ValueError, match="destination"):
            slab.input_grad((x, x), out=bad)
        if not bad.is_meta:
            assert torch.all(bad == 1)


class _Pointer:
    """A tensor's storage from its first element, including any padding between rows."""

    def __init__(self, tensor, offset=0):
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)
        count = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
        self.flat = tensor.as_strided((count,), (1,))
        self.offset = offset

    def __add__(self, delta):
        return _Pointer(self.flat, self.offset + delta)


class _TensorOps:
    """Run the JIT bodies on CPU, including the CUDA index arithmetic and masked loads and stores."""

    int64 = uint64 = torch.int64
    int32, uint32, uint8 = torch.int32, torch.int64, torch.uint8
    bfloat16, float32 = torch.bfloat16, torch.float32
    math = SimpleNamespace(div_rn=torch.div)
    PropagateNan = SimpleNamespace(ALL=True)
    arange, where, rsqrt, abs = torch.arange, torch.where, torch.rsqrt, torch.abs
    min, max, exp, log = torch.amin, torch.amax, torch.exp, torch.log
    zeros, static_range = torch.zeros, range

    @staticmethod
    def full(shape, fill, dtype):
        return torch.full(shape, fill, dtype=dtype)

    def program_id(self, axis):
        return torch.tensor(self.pid[axis], dtype=torch.int32)

    @staticmethod
    def cdiv(x, y):
        return (x + y - 1) // y

    @staticmethod
    def range(start, end, step, **_kwargs):
        return range(start, end, step)

    @staticmethod
    def debug_barrier():
        pass

    @staticmethod
    def maximum(a, b):
        return torch.maximum(a, torch.as_tensor(b))

    @staticmethod
    def clamp(v, low, high, **_kwargs):
        return v.clamp(low, high)

    @staticmethod
    def sum(x, axis, keep_dims=False):
        return x.sum(axis, keepdim=keep_dims)

    @staticmethod
    def dot(a, b, out_dtype):
        return a.to(out_dtype) @ b.to(out_dtype)

    @staticmethod
    def load(ptr, mask=None, other=0):
        data = ptr.flat.view(torch.int64) if ptr.flat.dtype == torch.uint64 else ptr.flat
        if data.dtype == torch.uint32:
            data = data.long()  # CPU PyTorch has no uint32 shift.
        if mask is None:
            return data[ptr.offset]
        return torch.where(mask, data[torch.where(mask, ptr.offset, 0)], other)

    @staticmethod
    def store(ptr, value, mask=None):
        if mask is None:
            ptr.flat[ptr.offset] = value
            return
        mask = mask.expand_as(ptr.offset)
        value = value.to(ptr.flat.dtype)
        if value.dtype == torch.float8_e4m3fn:
            ptr.flat.view(torch.uint8)[ptr.offset[mask]] = value.view(torch.uint8)[mask]
        else:
            ptr.flat[ptr.offset[mask]] = value[mask]


class _CpuKernel:
    def __init__(self, jit, ops):
        self.body = jit.fn
        self.ops = ops

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            def pointer(v):
                if isinstance(v, tuple):
                    return tuple(pointer(t) for t in v)
                return _Pointer(v) if isinstance(v, torch.Tensor) else v

            params = [pointer(v) for v in args]
            kwargs.pop("num_warps", None)
            for self.ops.pid in product(*(range(n) for n in grid)):
                self.body(*params, **kwargs)

        return launch


@pytest.fixture
def cpu_kernels(monkeypatch):
    ops = _TensorOps()
    for module, names in (
        (rms, ("_muse_gate_values",)),
        (
            lora,
            (
                "lora_dx_tile",
                "masked_lora_tile",
                "pack_mask_byte",
                "_store_dropout_grad",
                "_group_dx_kernel",
                "_unpack_and_dropout_mul_fwd_kernel",
                "_packed_dropout_mul_u32_kernel",
            ),
        ),
        (attention, ("_qk_tile", "_muse_qk_norm_rope_fwd_kernel", "_muse_qk_norm_rope_bwd_kernel")),
        (
            fp8,
            (
                "_gate_tile",
                "_magnitude",
                "_round_row",
                "_row_scale",
                "muse_gate_product",
                "muse_gate_grads",
                "_gate_quantize_kernel",
                "_gate_quantize_pack_kernel",
                "_gate_backward_kernel",
                "_gate_dropout_kernel",
            ),
        ),
        (ce, ("_muse_frozen_head_ce_kernel",)),
    ):
        monkeypatch.setattr(module, "tl", ops)
        for name in names:
            jit = getattr(module, name)
            monkeypatch.setattr(module, name, _CpuKernel(jit, ops) if name.endswith("_kernel") else jit.fn)
    for module in (rms, ce):
        monkeypatch.setattr(module, "_mul_rn", torch.mul)
        monkeypatch.setattr(module, "_div_rn", torch.div)
        monkeypatch.setattr(module, "libdevice", torch)
    monkeypatch.setattr(ce, "_TANH_SMALL_Z", 0.005)


@pytest.mark.parametrize("silu,width", [(True, 80), (False, 4096), (True, 19968), (False, 4112)])
@pytest.mark.parametrize("p", [0.0, 0.05, 1.0])
def test_streaming_gate_and_mask_match_staged_bf16(cpu_kernels, silu, width, p):
    torch.manual_seed(94)
    left, right = torch.randn(5, width * 2, dtype=torch.bfloat16).chunk(2, 1)
    left[0].zero_()
    left[1, -1], right[1, -1] = 16, 20
    left[2, -1] = torch.nan
    reference = F.silu(left) * right if silu else left * right.sigmoid()
    q, sx = fp8.quantize_muse_rows((reference,))
    ws = fp8.MuseFP8Workspace(left.device, reference.numel() + 128, width)
    torch.manual_seed(9)
    dropped, mask = torch.ops.aten.native_dropout.default(reference, p, True) if p else (reference, None)
    state = torch.get_rng_state()
    torch.manual_seed(9)
    with torch.no_grad(), patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
        act, quant, scales, packed = fp8._gate_activation(left, right, silu, workspace=ws, p=p)
    assert torch.equal(state, torch.get_rng_state())
    if p:
        assert torch.equal(lora.unpack_bool_mask_1bit(packed, mask.shape, mask.numel()), mask)
    else:
        assert packed is None
    torch.testing.assert_close((act, quant.float(), scales), (dropped, q.float(), sx), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("rank", [16, 64, 23])
@pytest.mark.parametrize("p", [0.0, 0.5])
def test_gate_dx_consumes_rank_tile_and_preserves_padded_inputs(cpu_kernels, silu, rank, p):
    torch.manual_seed(19)
    rows, width = 35, 80
    left, right = torch.randn(rows, width * 2, dtype=torch.bfloat16).chunk(2, 1)
    original = left.clone(), right.clone()
    dh = torch.randn(rows, rank, dtype=left.dtype)
    wa = torch.randn(rank, width, dtype=left.dtype)
    frozen = torch.randn_like(left)
    mask = torch.rand_like(left) >= p
    packed = lora.pack_bool_masks_1bit((mask,))[0] if p else None
    scale = 1 / (1 - p)
    expected = fp8._gate_backward(left, right, silu, frozen.clone(), dh, wa, packed, scale)
    with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
        got = fp8._gate_backward(left, right, silu, frozen.clone(), dh, wa, packed, scale)
    torch.testing.assert_close((left, right), original, rtol=0, atol=0)
    if not silu:
        # The CUDA gate rounds 1-sigmoid to BF16 before multiplying. CPU ATen can differ by one ulp.
        grad = frozen + torch.ops.aten.native_dropout_backward.default(dh @ wa, mask, scale)
        sig = right.sigmoid()
        staged = grad * sig, ((grad * left).float() * (sig.float() * (1 - sig).float())).bfloat16()
        torch.testing.assert_close(got, staged, rtol=0, atol=0)
    torch.testing.assert_close(got, expected, rtol=0 if silu else torch.finfo(torch.bfloat16).eps, atol=0)


@pytest.mark.parametrize("count,rank", [(2, 16), (2, 128), (3, 64)])
@pytest.mark.parametrize("retain,partial", [(False, True), (False, False), (True, True), (True, False)])
def test_grouped_dx_respects_native_mask_order_and_partial_gradients(cpu_kernels, count, rank, retain, partial):
    torch.manual_seed(28)
    rows = 33 if partial else 34
    x = torch.randn(rows, 80, dtype=torch.bfloat16, requires_grad=True)
    residual = torch.randn_like(x)
    weights = tuple(torch.randn(rank, 80, dtype=x.dtype, requires_grad=not partial or i != 1) for i in range(count))
    grads = tuple(torch.randn(rows, rank, dtype=x.dtype) for _ in weights)
    inputs = (x, *(w for w in weights if w.requires_grad))
    expected_dx = None
    expected_dw = []
    torch.manual_seed(42)
    for gh, weight in zip(grads, weights, strict=True):
        z, mask = torch.ops.aten.native_dropout.default(x, 0.05, True)
        if weight.requires_grad:
            # CUDA reconstructs with an FP32 multiplier. Native CPU dropout rounds that multiplier first.
            replay = (x.float() * (1 / 0.95) * mask).bfloat16()
            expected_dw.append(gh.t() @ (z if retain else replay))
        dx = torch.ops.aten.native_dropout_backward.default(gh @ weight, mask, 1 / 0.95)
        expected_dx = dx if expected_dx is None else expected_dx + dx
    state = torch.get_rng_state()
    torch.manual_seed(42)
    outs = lora.shared_input_lora_group_a(x, (0.05,) * count, weights, True, retain_dropped=retain, return_input=True)
    with (
        patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
        patch.object(lora, "group_lora_dx", wraps=lora.group_lora_dx) as fused,
        patch.object(torch, "bmm", wraps=torch.bmm) as bmm,
    ):
        got = torch.autograd.grad(outs, inputs, (residual, *grads))
    assert fused.call_count == 1
    assert bmm.call_count == int(not partial and not retain)  # dA only
    assert torch.equal(torch.get_rng_state(), state)
    torch.testing.assert_close(got, (residual + expected_dx, *expected_dw), rtol=0, atol=0)


@pytest.mark.parametrize("rope,needs", [(0, (True, True)), (1, (True, False)), (2, (False, True)), (2, (True, True))])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tiled_qk_on_strided_head_groups_and_rope_tails(cpu_kernels, dtype, rope, needs):
    torch.manual_seed(9)
    packed = torch.randn(2, 3, 18, 38, dtype=dtype)
    q = packed[:, :, :11].requires_grad_(needs[0])
    k = packed[:, :, 11:14].requires_grad_(needs[1])
    angles = torch.randn(rope, 3, 38, dtype=dtype)
    cos, sin = (angles.cos(), angles.sin()) if rope else (None, None)
    inputs = [t for t in (q, k) if t.requires_grad]
    ref = attention.muse_qk_norm_rope(q, k, cos, sin, eps=1e-5, q_scale=1.25)
    grad = tuple(torch.randn_like(x) for x in ref)
    ref_grad = torch.autograd.grad(ref, inputs, grad)
    with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
        out = attention.muse_qk_norm_rope(q, k, cos, sin, eps=1e-5, q_scale=1.25)
        actual = torch.autograd.grad(out, inputs, grad)
    tol = 1e-5 if dtype == torch.float32 else 0.02
    torch.testing.assert_close((out, actual), (ref, ref_grad), rtol=tol, atol=tol)


@pytest.mark.parametrize("predictions", [True, False])
@pytest.mark.parametrize("training", [True, False])
def test_lane_wise_ce_matches_staged_softcap_with_ties_and_tail(cpu_kernels, predictions, training):
    torch.manual_seed(93)
    logits = torch.randn(4, 2 * ce._VOCAB_TILE + 16, dtype=torch.bfloat16)
    logits[:, ce._VOCAB_TILE - 1 : ce._VOCAB_TILE + 1] = 100
    targets = torch.tensor([-100, 0, ce._VOCAB_TILE, logits.size(1) - 1])
    expected, pred, grad = ce._cpu_chunk_ce_and_grad(
        logits, targets, 0.375, 3.25, return_preds=predictions, compute_grad=training
    )
    buf, losses, indices = logits.clone(), torch.empty(4), torch.full_like(targets, -1)
    ce._muse_frozen_head_ce_kernel[(4,)](
        buf,
        targets,
        losses,
        indices,
        4,
        logits.size(1),
        buf.stride(0),
        0.375,
        3.25,
        ROUND_LOWP=True,
        RETURN_PREDS=predictions,
        COMPUTE_GRAD=training,
        BLOCK_V=ce._VOCAB_TILE,
    )
    torch.testing.assert_close(losses, expected, rtol=0, atol=0)
    if predictions:
        assert torch.equal(indices, pred) and torch.all(indices == ce._VOCAB_TILE - 1)
    else:
        assert torch.all(indices == -1)
    torch.testing.assert_close(buf, grad if training else logits, rtol=0, atol=0)


@pytest.mark.parametrize("predictions", [True, False])
def test_chunked_head_reuses_logits_and_writes_contiguous_gradient_slices(monkeypatch, predictions):
    torch.manual_seed(386)
    head = nn.Linear(32, 4112, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    head.weight[2047:2049, 0] = 100
    weight = head.weight.clone()
    ws = fp8.MuseFP8Workspace(weight.device, weight.numel() // 2, 32)
    fp8.pack_muse_fp8_group((head,), ws, unadapted_tail=1)
    x = torch.randn(7, 64, dtype=weight.dtype)[:, ::2]
    x[:, 0] = 5
    labels = torch.tensor([2047, -100, 2048, 4111, 1, 2049, 50]).repeat_interleave(2)[::2]
    reference, pred, dx = _head_reference(x, weight, labels, 0.375, 3.25)
    x.requires_grad_()
    destinations = []
    mm = fp8._scaled_mm

    def record(*args, **kwargs):
        dest = kwargs["out"]
        result = mm(*args, **kwargs)
        assert result is dest
        destinations.append((dest.untyped_storage().data_ptr(), dest.storage_offset(), dest.size(0)))
        return result

    monkeypatch.setattr(fp8, "_scaled_mm", record)
    loss, actual_pred = ce.muse_frozen_head_ce_sum(
        head, x, labels, output_multiplier=0.375, softcap=3.25, return_preds=predictions, chunk_rows=3
    )
    assert len({k for k, _, _ in destinations[::2]}) == len({k for k, _, _ in destinations[1::2]}) == 1
    assert [(offset, rows) for _, offset, rows in destinations[1::2]] == [(0, 3), (96, 3), (192, 1)]
    torch.testing.assert_close(loss, reference, rtol=1e-6, atol=1e-6)
    assert torch.equal(actual_pred, pred) if predictions else actual_pred is None
    ws.scratch.zero_()
    (actual_dx,) = torch.autograd.grad(loss * 0.12345, x)
    torch.testing.assert_close(actual_dx, (dx.float() * 0.12345).bfloat16(), rtol=0, atol=0)


def test_head_floor_covers_only_missing_space_and_keeps_live_pressure_guard(monkeypatch):
    monkeypatch.delenv("HALO_SAC_DENSE_FRACTION", raising=False)
    reading = sac.StepMemory(80, 78, 80, 4, 1, 83, 2, head_entry_bytes=70)
    assert reading.sac_baseline_peak(7) == 80
    assert reading.sac_baseline_peak(14) == 84
    assert replace(reading, head_entry_bytes=None).sac_baseline_peak(7) == 85
    assert sac.compute_sac_extra_budget(
        reading, 100, adaptive_dense=True, packed_fp8=True, head_workspace_reserve=7
    ) == (14, 94)
    assert sac.dense_adaptive_sac_budget_bytes(reading, 100, 1) == 89
    pressure = replace(reading, reserved_peak=87)
    assert sac.dense_adaptive_sac_budget_bytes(pressure, 100, 1, packed_fp8=True) == 90
    assert sac.live_sac_budget_bytes(reading, 100, 15, 83, adaptive_dense=True, packed_fp8=True) == 94
    assert sac.live_sac_budget_bytes(
        reading, 100, 4, 83, adaptive_dense=True, packed_fp8=True
    ) == sac.plan_budget_bytes(replace(reading, non_torch_bytes=13), 100, 1)
    assert sac.dense_adaptive_sac_budget_bytes(reading, 100, 2, packed_fp8=True) == sac.plan_budget_bytes(
        reading, 100, 2
    )
    monkeypatch.setenv("HALO_SAC_DENSE_FRACTION", "0.83")
    assert sac.dense_adaptive_sac_budget_bytes(reading, 100, 1, packed_fp8=True) == 78


def test_transposes_precede_optional_drop_copies_but_yield_to_activation_pressure(monkeypatch, tmp_path):
    model = _tiny_muse(2)
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layers = sac.plan_layers(model)
    wide = layers[0].mlp.gate_proj.base_layer.slab
    ws = wide.workspace
    allowance = wide.weight.nbytes
    cap = 200 + allowance
    total = cap * 4
    monkeypatch.setattr(callback, "live_sac_budget_bytes", lambda *a, **kw: cap)
    monkeypatch.setattr(callback, "compute_sac_extra_budget", lambda *a, **kw: (cap, cap))
    reader = callback.MemoryReader(
        allocated=lambda: ws.retained_bytes,
        peak=lambda: ws.retained_bytes + 200,
        reserved_peak=lambda: 0,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
        reserved=lambda: 0,
        free_total=lambda: (total - ws.retained_bytes, total),
    )
    context = sac.PlanContext(
        num_layers=2,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        adaptive_sac=True,
        fingerprint={"vocab_size": 1},
    )
    cb = callback.GradientCheckpointingPlanCallback(context, total_device_bytes=total, reader=reader)
    cb._probe = SimpleNamespace(
        close=lambda: sac.StepMemory(0, 0, 0, 0, 0, 0, 0, head_entry_bytes=0),
        layer_profiles=(sac.LayerProfile(100, 0, 1.0, compact_saved_bytes=allowance),) * 2,
        observed_tokens=9,
        observed_seq_len=9,
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    cap += ce.DEFAULT_HEAD_CHUNK_ROWS * 2
    ids = torch.arange(9).unsqueeze(0)

    def step():
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss.backward()
        cb.on_step_end(args, state, None, model=model)

    cb.on_step_end(args, state, None, model=model)
    try:
        assert cb._fp8_transpose_capacity == sum(
            s.weight.nbytes for s in {m.slab for m in model.modules() if isinstance(m, fp8.MuseFP8Linear)}
        )
        assert cb.plan.layer_modes == (sac.SAC_NO_CHECKPOINT,) * len(layers)
        assert all(layer.mlp.down_proj._halo_compact_mode2 for layer in layers)
        step()
        assert ws.retained_bytes == allowance and ws.retained_transpose(wide.weight) is not None
        assert not ws.retain_group_inputs
        assert cb._fp8_peak_delta == cb._head_reserve
        cap -= allowance
        step()
        assert ws.retained_bytes == 0 and all(not layer.gradient_checkpointing for layer in layers)
    finally:
        cb.on_train_end(args, state, None)
    assert cb._head_hook_handle is None and cb._backbone_hook_handle is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
