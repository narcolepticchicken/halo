"""Dense graph admission and padding, rowwise FP8 products, and live AdamW launch tables."""

import weakref
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned, qwen3_fp8_linear_enabled
from halo.kernels import fp8_linear as fp8
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from halo.models.segment_markers import SegmentMarkers
from halo.optimizers import adamw_bf16 as adam
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.repo import probe_findings
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r11 import _reference_layer
from tests.cpu.test_wave4_hf_r12 import _CudaParameter
from tests.cpu.test_wave4_hf_r13 import _cpu_graphs, _inputs, _packed, _varlen_backend


def test_dense_setup_records_once_and_long_rows_use_the_real_length():
    torch.manual_seed(33)
    model = _model(1).bfloat16()
    backbone = model.model
    with (
        _cpu_graphs(),
        patch.object(qa, "_tensor_is_cuda", return_value=True),
        patch.object(qa, "_uses_cuda_graph_kernels", return_value=True),
    ):
        qa.configure_qwen3_offline(model, single_row=True)
        graph = backbone._halo_cuda_graph_decoder
        assert sorted(graph.buckets) == [128, 384, 640, 1024, 1536]
        assert all(p.grad is None for p in model.parameters()) and graph.pending is None
        assert all(cg._bucket_key(n, None) is None for n in (1537, 2048, 2304, 3584, 6144))
        with patch.object(cg._DecoderBucket, "capture", side_effect=AssertionError("mid-step capture")):
            for n in (29, 160, 123, 3, 1537):
                ids = torch.randint(0, model.config.vocab_size, (1, n))
                x = backbone.embed_tokens(ids)
                cos, sin = backbone.rotary_emb(x, torch.arange(n)[None])
                # Compare the same reduction shapes. Even zero-valued extra rows can change a bf16 reduction.
                tail = (0, 0, 0, (cg._bucket_key(n, None) or n) - n)
                reference = _reference_layer(
                    backbone.layers[0], F.pad(x, tail), F.pad(cos[:, None], tail, value=1), F.pad(sin[:, None], tail)
                )
                expected = backbone.norm(reference[:, :n])
                dy = torch.randn_like(expected)
                parameters = tuple(backbone.parameters())
                grads = torch.autograd.grad(expected, parameters, dy)
                with patch.object(qa, "qwen3_eager_decoder", wraps=cg.qwen3_eager_decoder) as eager:
                    got = qa._single_row_decoder(backbone, ids).last_hidden_state
                    assert eager.call_count == int(n > 1536)
                    if eager.called:
                        assert eager.call_args.args[0].shape == x.shape
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(got, parameters, dy), grads, rtol=0, atol=0)
        bucket = graph.buckets[128]
        assert bucket.bwd_graph.replay.call_count == 3
        assert not bucket.static_x[:, 3:].count_nonzero() and not bucket.static_dout[:, 3:].count_nonzero()
        assert not bucket.static_sin[:, 3:].count_nonzero() and (bucket.static_cos[:, 3:] == 1).all()
        layers = qa._cuda_graph_layers(backbone.layers)
        with patch.object(
            torch.backends.cuda, "flash_sdp_enabled", return_value=not torch.backends.cuda.flash_sdp_enabled()
        ):
            assert graph(*_inputs(backbone, 19), layers) is None


def test_dense_warmup_respects_memory_reserve_without_recapturing():
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    graph = cg.CUDAGraphQwen3Decoder(reserve_bytes=2048)
    with (
        patch.object(cg, "_replay_stream", return_value=object()),
        patch.object(torch.cuda, "device"),
        patch.object(torch.cuda, "mem_get_info", return_value=(1024, 4096)),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(cg._DecoderBucket, "capture", side_effect=AssertionError("over budget")),
    ):
        graph.warm_dense(layers)
        assert not graph.buckets
        assert graph(*_inputs(backbone, 3), layers) is None


def test_dense_setup_releases_the_pool_and_stays_eager_after_oom():
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    graph = cg.CUDAGraphQwen3Decoder()
    with _cpu_graphs():
        capture = cg._DecoderBucket.capture

        def fail_second(bucket, layers, stream):
            if graph.buckets:
                raise torch.cuda.OutOfMemoryError
            capture(bucket, layers, stream)

        with patch.object(cg._DecoderBucket, "capture", fail_second):
            graph.warm_dense(layers)
        assert not graph.buckets and graph._workspace.pool is None
        assert graph(*_inputs(backbone, 123), layers) is None


def _quantize_reference(x, *, transpose=False, valid_rows=None):
    if valid_rows is not None:
        x = x.clone()
        x[int(valid_rows) :] = 0
    rows = F.pad(x.float(), (0, 0, 0, -len(x) % 16))
    if transpose:
        rows = rows.t().contiguous()
    peak = rows.abs().amax(1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / 448)
    return (rows / scale).to(torch.float8_e4m3fn), scale


def _scaled_mm_reference(a, b, scale_a, scale_b, *, out_dtype, use_fast_accum, out):
    assert a.dtype == b.dtype == torch.float8_e4m3fn and out_dtype == torch.bfloat16 and use_fast_accum
    assert a.is_contiguous() and b.t().is_contiguous() and all(i % 16 == 0 for i in (*a.shape, b.size(1)))
    assert scale_a.shape == (a.size(0), 1) and scale_b.shape == (1, b.size(1))
    assert scale_a.is_contiguous() and scale_b.is_contiguous() and scale_a.dtype == scale_b.dtype == torch.float32
    result = ((a.float() @ b.float()) * scale_a * scale_b).to(out_dtype)
    return result if out is None else out.copy_(result)


@contextmanager
def _cpu_fp8():
    with (
        patch.object(fp8, "quantize_fp8_rows", _quantize_reference),
        patch.object(torch, "_scaled_mm", wraps=_scaled_mm_reference) as mm,
    ):
        yield mm


def _product(a, b):
    # Independently quantize the contracted axis of each operand without any alignment padding.
    def encode(t, axis):
        scale = t.float().abs().amax(axis, keepdim=True) / 448
        scale[scale == 0] = 1
        return (t.float() / scale).to(torch.float8_e4m3fn).float(), scale

    lhs, left = encode(a, 1)
    rhs, right = encode(b, 0)
    return ((lhs @ rhs) * left * right).bfloat16()


@pytest.mark.parametrize("n", [1, 17, 48])
def test_fp8_three_products_requantize_each_axis_and_write_the_destination(n):
    torch.manual_seed(192)
    x = torch.randn(1, n, 64, dtype=torch.bfloat16)[..., ::2].requires_grad_()
    w = torch.randn(48, 32, dtype=x.dtype, requires_grad=True)
    dy = torch.randn(1, 48, n, dtype=x.dtype).transpose(1, 2)
    dest = torch.full_like(w, float("nan"))
    with _cpu_fp8() as mm:
        y = fp8.fp8_linear(x, w, dest)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        assert mm.call_count == 3 and dw.data_ptr() == dest.data_ptr()
    expected = _product(x[0], w.t()), _product(dy[0], w), _product(dy[0].t(), x[0])
    torch.testing.assert_close((y[0], dx[0], dw), expected, rtol=0, atol=0)


def test_fp8_padding_cannot_change_the_weight_gradient_scale():
    torch.manual_seed(24)
    x = torch.randn(128, 32, dtype=torch.bfloat16)
    w = torch.randn(48, 32, dtype=x.dtype, requires_grad=True)
    active = torch.tensor(0, dtype=torch.int32)
    with _cpu_fp8():
        for n in (81, 13):
            active.fill_(n)
            x[n:] = 1024
            dy = torch.randn(len(x), len(w), dtype=x.dtype)
            dy[n:] = 0
            y = fp8.fp8_linear(x, w, valid_rows=active)
            dw = torch.autograd.grad(y, w, dy)[0]
            torch.testing.assert_close(dw, _product(dy[:n].t(), x[:n]), rtol=0, atol=0)


def test_native_scaled_mm_meta_accepts_all_three_rowwise_products():
    # PyTorch registers a meta kernel for the functional overload. Hopper replay below exercises the out overload.
    def operand(m, k):
        return torch.empty(m, k, dtype=torch.float8_e4m3fn, device="meta"), torch.empty(m, 1, device="meta")

    x, w = operand(128, 256), operand(512, 256)
    dy = operand(128, 512)
    y = fp8._scaled_product(x, w)
    dx = fp8._scaled_product(dy, operand(256, 512))
    dw = fp8._scaled_product(operand(512, 128), operand(256, 128))
    assert y.shape == (128, 512) and dx.shape == (128, 256) and dw.shape == (512, 256)
    assert all(t.dtype == torch.bfloat16 for t in (y, dx, dw))


def test_fp8_requires_explicit_hopper_opt_in(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_FP8_LINEAR", raising=False)
    assert not qwen3_fp8_linear_enabled()
    with env_pinned("HALO_QWEN3_FP8_LINEAR", "1"):
        assert qwen3_fp8_linear_enabled()
        with pytest.raises(RuntimeError, match="single-device bf16"):
            qa.configure_qwen3_offline(_model().bfloat16(), single_row=True)
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        fp8.require_fp8_linear(torch.empty(32, 16, dtype=torch.bfloat16))
    with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
        with pytest.raises(ValueError, match="divisible by 16"):
            fp8.require_fp8_linear(_CudaParameter(torch.empty(17, 32, dtype=torch.bfloat16)))


@pytest.mark.parametrize("packed", [False, True])
def test_fp8_eager_decoder_projects_four_times_and_preserves_leaf_edges(packed):
    torch.manual_seed(17)
    model = _model(2).bfloat16()
    backbone = model.model
    original = {id(p) for p in model.parameters()}
    with (
        _varlen_backend(True),
        env_pinned("HALO_QWEN3_FP8_LINEAR", "1"),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "0"),
        patch.object(qa, "require_fp8_linear") as check,
        _cpu_fp8() as mm,
    ):
        qa.configure_qwen3_offline(model, single_row=not packed)
        assert check.call_count == 8 and mm.call_count == 12
        assert all(p.grad is None for p in model.parameters()) and original == {id(p) for p in model.parameters()}
        if packed:
            assert backbone._halo_cuda_graph_decoder is None
        mm.reset_mock()
        rows = _packed(backbone, (7, 5, 6, 3, 4, 2, 3, 1) if packed else (19,))
        args = dict(position_ids=rows.position_ids, **rows.kwargs) if packed else {}
        out = qa._qwen3_model_forward(backbone, input_ids=rows.input_ids, use_cache=False, **args).last_hidden_state
        assert mm.call_count == 8 and out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        out.backward(torch.randn_like(out))
        assert mm.call_count == 24
        assert all(
            p.grad is not None and p.grad.dtype == p.dtype and torch.isfinite(p.grad).all() for p in model.parameters()
        )
        with pytest.raises(RuntimeError, match="explicit packed segments"):
            qa._qwen3_model_forward(backbone, input_ids=rows.input_ids, attention_mask=torch.ones_like(rows.input_ids))


def test_fp8_packed_checkpoint_recomputation_preserves_products():
    torch.manual_seed(518)
    model = _model(2).bfloat16()
    backbone = model.model
    rows = _packed(backbone, (7, 5, 6, 3, 4, 2, 3, 1))
    dy = torch.randn(1, rows.input_ids.size(1), backbone.config.hidden_size, dtype=torch.bfloat16)

    def run():
        out = qa._qwen3_model_forward(
            backbone, input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs
        ).last_hidden_state
        return out.detach(), torch.autograd.grad(out, tuple(model.parameters()), dy)

    with (
        _varlen_backend(True),
        env_pinned("HALO_QWEN3_FP8_LINEAR", "1"),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "0"),
        patch.object(qa, "require_fp8_linear"),
        _cpu_fp8() as mm,
    ):
        qa.configure_qwen3_offline(model, single_row=False)
        expected = run()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for full in (False, True):
            backbone.layers[0].gradient_checkpointing = full
            mm.reset_mock()
            torch.testing.assert_close(run(), expected, rtol=0, atol=0)
            assert mm.call_count > 24


def test_dense_adam_refreshes_table_values_without_pinning_old_gradients():
    params = {f"p{i}": _CudaParameter(torch.zeros(4, 8, dtype=torch.bfloat16)) for i in range(40)}
    opt = adam.AdamWBF16(list(params.items()), tensors_per_launch=16)
    group = opt.param_groups[0]
    names = {id(p): name for name, p in params.items()}
    seen = []

    def check(updates, index, scalars, count, scale, skip, width):
        reference = [adam._fused_update(u.param, names[id(u.param)], opt.state[u.param], group) for u in updates]
        torch.testing.assert_close((index, scalars, count), adam._launch_tables(reference), rtol=0, atol=0)
        assert width == 16
        for update in updates:
            assert update.tensors[1] is update.param.grad
        seen.append((len(updates), scale is not None, skip is not None))

    for p in params.values():
        p.grad = torch.ones_like(p)
    with patch.object(adam, "_launch_fused", check):
        opt.step()
        previous_grad = weakref.ref(params["p3"].grad)
        params["p3"].grad = params["p3"].grad.clone()
        assert previous_grad() is None
        group.update(lr=0.002, betas=(0.8, 0.97), eps=1e-6, weight_decay=0.1)
        opt.defer_grad_scale(torch.tensor(0.4))
        opt.skip_next_step_if(torch.tensor(True))
        with patch.object(adam, "_launch_layout", side_effect=AssertionError("rebuilt a stable layout")):
            opt.step()
            opt.settle_step(True)
            assert all(s["step"] == 1 for s in opt.state.values())
            opt.step()
        assert seen == [(n, flag, flag) for flag in (False, True, False) for n in (16, 16, 8)]
        params["p9"].grad = None
        opt.step()
        assert sum(n for n, _, _ in seen[-3:]) == 39
        assert all(s["step"] == 3 for s in opt.state.values())
        params["p9"].grad = torch.ones_like(params["p9"])
        opt.step()
        params["p5"].grad.as_strided_((4, 8), (1, 4))
        with pytest.raises(ValueError, match="contiguous"):
            opt.step()


@pytest.mark.parametrize(("size", "span"), [(127, 16), (128, 32), (256, 32)])
def test_hopper_adam_block_ranges_cover_ragged_tensors(size, span):
    p = torch.empty(32 * adam.SR_BLOCK_SIZE + 1, dtype=torch.bfloat16)
    update = adam._FusedUpdate(p, (p,) * 4, (0.0,) * 8, 42, (True,) * 5)
    with patch.object(adam, "_program_block_limit", return_value=32):
        table, _, count = adam._launch_tables([update] * size)
    programs = 32 // span + 1
    assert count == size * programs
    assert table[adam._ROW_FIRST_PROGRAM.value].tolist() == list(range(0, count, programs))


def test_pinned_adam_launch_moves_both_tables_in_one_aligned_copy():
    pool = adam._PinnedTablePool(max_slots=1)
    device = torch.device("cuda:0")
    transfers = []

    def transfer(payload, target, *, non_blocking):
        assert target == device and non_blocking
        transfers.append(payload.nbytes)
        return payload.clone()

    with (
        patch.object(torch.Tensor, "pin_memory", lambda t: t),
        patch.object(torch.Tensor, "to", transfer),
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.cuda, "Event") as event,
    ):
        event.return_value.query.return_value = True
        for i, n in enumerate((1, 145, 256, 3), 1):
            index = torch.arange(adam._INDEX_ROWS * n).reshape(-1, n) - 100
            scalars = torch.randn(adam._HPARAM_ROWS, n)
            tables = pool.stage_to_device(index, scalars, device)
            assert len(transfers) == 2 * i and sum(transfers[-2:]) == index.nbytes + scalars.nbytes
            assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tables)
            torch.testing.assert_close(tables, (index, scalars), rtol=0, atol=0)


def test_triton_quantizers_logprob_tiles_and_adam_rounding_on_cpu():
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    if not hasattr(interpreter.InterpretedFunction, "run"):
        pytest.skip("The local Triton build has no CPU interpreter.")
    # Triton reads TRITON_INTERPRET at decoration time. Exact dyadic values also exercise sub-tile padding.
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fp8_linear import quantize_fp8_rows
from halo.kernels.active_logprobs import _ActiveTokenLogprobs, active_token_logprobs_eager
from halo.optimizers import adamw_bf16 as adam
from unittest.mock import patch

for n in (19, 2179):
    x = torch.arange(n * 80).reshape(n, 80).remainder(15).sub(7).bfloat16()
    x[1, :] = 7
    x[:, 1] = 7
    x[0] = 0
    x[:, 0] = 0
    for t, valid in ((False, None), (True, None), (True, torch.tensor(n-5, dtype=torch.int32))):
        data, scale = quantize_fp8_rows(x, transpose=t, valid_rows=valid)
        expected = torch.nn.functional.pad(x.float(), (0, 0, 0, -n % 16))
        if valid is not None:
            expected[valid:] = 0
        if t:
            expected = expected.t()
        torch.testing.assert_close(data.float() * scale, expected, rtol=0, atol=1e-6)
        assert (scale[expected.abs().amax(1) == 0] == 1).all()

torch.manual_seed(207)
for v in (37, 4096, 4097, 151936):
    logits = torch.randn(3, v, requires_grad=True)
    targets = torch.tensor([0, v // 2, v - 1])
    grad = torch.tensor([0.5, -1., 3.])
    got = _ActiveTokenLogprobs.apply(logits, targets)
    ref = active_token_logprobs_eager(logits, targets)
    torch.testing.assert_close(got, ref, rtol=0, atol=3e-6)
    torch.testing.assert_close(torch.autograd.grad(got, logits, grad), torch.autograd.grad(ref, logits, grad),
                               rtol=1e-5, atol=2e-7)

# A launch spanning the Hopper threshold must give each tensor the same Philox counters as the old schedule.
sizes = [16] * 127 + [33 * adam.SR_BLOCK_SIZE + 16]
data = torch.randn(4, sum(sizes), dtype=torch.bfloat16)
data[3].abs_()
hp = adam._fused_hparams(dict(betas=(0.9, 0.99), lr=0.01, eps=1e-8, weight_decay=0.01), 4)
def launch(span):
    values = data.clone()
    updates = []
    for i, part in enumerate(values.split(sizes, dim=1)):
        ts = tuple(part.unbind())
        updates.append(adam._FusedUpdate(ts[0], ts, hp, i + 18, adam._divisibility(ts)))
    with patch.object(adam, "_program_block_limit", return_value=span):
        adam._launch_fused(updates, *adam._launch_tables(updates), torch.tensor(0.75), torch.tensor(False), 256)
    return values
old, new = launch(16), launch(32)
assert not torch.equal(old[0], data[0])
torch.testing.assert_close(old, new, atol=0, rtol=0)
print("TILES:")
"""
    assert probe_findings(probe, "TILES:") == []


@pytest.fixture
def hopper():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Native rowwise FP8 requires Hopper.")
    return torch.device("cuda")


def test_native_hopper_fp8_packed_batch(hopper):
    cfg = _model(1).config
    cfg.hidden_size, cfg.head_dim, cfg.intermediate_size = 256, 128, 512
    cfg.num_attention_heads, cfg.num_key_value_heads = 2, 1
    model = qa.qwen3_modeling.Qwen3ForCausalLM(cfg).to(device=hopper, dtype=torch.bfloat16).train()
    lengths = (35, 20, 12, 11, 7, 4, 29, 31)
    rows = build_packed_rows(
        torch.randint(cfg.vocab_size, (8, max(lengths)), device=hopper),
        [(0, n) for n in lengths],
        [n - 1 for n in lengths],
        SegmentMarkers(cu_seq_lens=True),
    )
    with env_pinned("HALO_QWEN3_FP8_LINEAR", "1"), env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "0"):
        qa.configure_qwen3_offline(model, single_row=False)
        assert model.model._halo_fp8_linear and model.model._halo_cuda_graph_decoder is None
        out = qa._qwen3_model_forward(
            model.model, input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs
        ).last_hidden_state
        out.backward(torch.randn_like(out))
        assert out.shape == (1, sum(lengths), 256) and torch.isfinite(out).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_native_hopper_scaled_mm_graph_replays_new_operands(hopper):
    torch.manual_seed(728)
    x = torch.randn(111, 256, device=hopper, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 256, device=x.device, dtype=x.dtype, requires_grad=True)
    dy, dest = x.new_empty(len(x), len(w)).normal_(), torch.empty_like(w)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.autograd.grad(fp8.fp8_linear(x, w, dest), (x, w), dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fp8.fp8_linear(x, w, dest)
            dx, dw = torch.autograd.grad(output, (x, w), dy)
        for _ in range(2):
            with torch.no_grad():
                x.normal_()
                w.normal_()
                dy.normal_()
            graph.replay()
            eager = fp8.fp8_linear(x, w)
            vjp = torch.autograd.grad(eager, (x, w), dy)
            assert dw.data_ptr() == dest.data_ptr()
            torch.testing.assert_close((output, dx, dw), (eager, *vjp), rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
