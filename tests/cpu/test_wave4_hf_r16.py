"""Qwen3 Hopper defaults, FP8 cache lifetime, packed decoder reuse and Triton encoding parity."""

from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch

from halo.env import env_pinned, qwen3_fp8_linear_enabled, qwen3_packed_cuda_graph_enabled
from halo.kernels import fp8_linear as fp8
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.repo import probe_findings
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r12 import _CudaParameter
from tests.cpu.test_wave4_hf_r13 import _cpu_graphs, _packed, _varlen_backend
from tests.cpu.test_wave4_hf_r15 import _cpu_fp8, _product, _quantize_reference


def test_fp8_and_packed_defaults_follow_the_decoder(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_FP8_LINEAR", raising=False)
    monkeypatch.delenv("HALO_QWEN3_PACKED_CUDA_GRAPH", raising=False)
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError("CPU queried CUDA")),
    ):
        assert not qwen3_fp8_linear_enabled()
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)) as capability,
    ):
        assert not qwen3_fp8_linear_enabled()
        with env_pinned("HALO_QWEN3_FP8_LINEAR", "1"):
            assert qwen3_fp8_linear_enabled()
        assert qwen3_packed_cuda_graph_enabled(fp8=True)
        assert not qwen3_packed_cuda_graph_enabled(fp8=False)
        with env_pinned("HALO_QWEN3_FP8_LINEAR", "0"):
            assert not qwen3_fp8_linear_enabled()
        with env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "0"):
            assert not qwen3_packed_cuda_graph_enabled(fp8=True)
        capability.assert_not_called()
        for other in ((8, 9), (9, 1), (10, 0)):
            capability.return_value = other
            assert not qwen3_fp8_linear_enabled()


def test_cached_products_follow_manual_writes_and_unversioned_steps():
    torch.manual_seed(184)
    w = torch.nn.Parameter(torch.randn(48, 32, dtype=torch.bfloat16))
    x = torch.randn(21, 32, dtype=w.dtype, requires_grad=True)
    dy = torch.randn(21, 48, dtype=w.dtype)
    cache = fp8.FP8WeightCache(capture=False)
    adam = AdamWBF16([("weight", w)], use_triton=False)
    sgd = torch.optim.SGD([w], lr=0.01)

    with _cpu_fp8(), patch.object(fp8, "_write_weight", wraps=fp8._write_weight) as encode:
        (initial,) = cache.refresh((w,))
        ptrs = [v.data_ptr() for v in initial]

        def check(count):
            (encoded,) = cache.refresh((w,))
            assert [v.data_ptr() for v in encoded] == ptrs
            y = fp8.fp8_linear(x, w, encoded=encoded)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            assert encode.call_count == count
            expected = _product(x, w.t()), _product(dy, w), _product(dy.t(), x)
            torch.testing.assert_close((y, dx, dw), expected, atol=0, rtol=0)

        check(1)
        with torch.no_grad():
            w.mul_(2)
        check(2)
        # Simulate an optimizer kernel that writes the storage without advancing the leaf version.
        for count, optimizer in enumerate((adam, sgd), start=3):
            version = w._version
            w.data.neg_()
            optimizer.step()
            assert w._version == version
            check(count)
        w.data = w.detach().clone().neg_()
        (replaced,) = cache.refresh((w,))
        assert encode.call_count == 5
        torch.testing.assert_close(replaced.rows.float(), _quantize_reference(w)[0].float(), rtol=0, atol=0)
        (reshaped,) = cache.refresh((w.detach().view(32, 48),))
        assert reshaped.rows.shape == (32, 48) and reshaped.columns.shape == (48, 32)


def test_packed_buckets_ignore_maximum_and_admit_a_positive_dummy_segment():
    cu = torch.tensor([0, 2500, 5000], dtype=torch.int32)
    key = cg._bucket_key(5000, cg.Qwen3Segments(cu, 2500))
    assert key == cg._bucket_key(5050, cg.Qwen3Segments(cu, 5000))
    assert key.tokens == key.maximum == 5120
    assert cg._bucket_key(5120, cg.Qwen3Segments(cu, 5000)).tokens == 5376
    assert cg._bucket_key(64, cg.Qwen3Segments(cu, 40)).tokens == 128
    assert cg._bucket_key(1537, None) is None
    assert cg._bucket_key(1537, None, fp8=True) == cg._bucket_key(2304, None, fp8=True) == 2304
    assert cg._bucket_key(2305, None, fp8=True) is None


def test_refresh_graph_replays_once_and_foreign_captures_keep_their_own_storage():
    w = _CudaParameter(torch.ones(32, 16, dtype=torch.bfloat16))
    cache = fp8.FP8WeightCache(capture=True)
    graph = Mock()
    stream = object()
    with (
        patch.object(torch.cuda, "device", return_value=nullcontext()),
        patch.object(torch.cuda, "current_stream", return_value=stream) as current,
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capturing,
        patch.object(torch.cuda, "CUDAGraph", return_value=graph),
        patch.object(torch.cuda, "graph", return_value=nullcontext()) as capture,
        patch.object(fp8, "_write_weight") as write,
    ):
        (first,) = cache.refresh((w,))
        assert write.call_count == 2  # Warm once and record once.
        assert cache.refresh((w,))[0] is first
        graph.replay.assert_not_called()
        for step in range(1, 3):
            with torch.no_grad():
                w.neg_()
            for _ in range(2):
                assert cache.refresh((w,))[0] is first
            assert graph.replay.call_count == step and write.call_count == 2
        capturing.return_value = True
        assert cache.refresh((w,))[0] is not first
        capturing.return_value = False
        current.return_value = object()
        assert cache.refresh((w,))[0] is not first
        current.return_value = stream
        assert cache.refresh((w,))[0] is first
        assert write.call_count == 4 and graph.replay.call_count == 2 and capture.call_count == 1


def test_oversize_packed_miss_keeps_captures_for_shorter_rows():
    decoder = cg.CUDAGraphQwen3Decoder(packed=True, activation_bytes_per_token=4)
    decoder.buckets[128] = object()
    with patch.object(torch.cuda, "mem_get_info", return_value=(2048, 4096)):
        assert not decoder._reserve_bucket(1024, (torch.ones(8),))
        assert list(decoder.buckets) == [128]
        assert decoder._reserve_bucket(256, (torch.ones(8),))


def test_packed_replay_reuses_encoded_slabs_and_detects_independent_leaf_writes(monkeypatch):
    torch.manual_seed(78)
    monkeypatch.delenv("HALO_QWEN3_FP8_LINEAR", raising=False)
    monkeypatch.delenv("HALO_QWEN3_PACKED_CUDA_GRAPH", raising=False)
    model = _model(1).bfloat16()
    backbone = model.model
    layer = backbone.layers[0]
    with (
        env_pinned("HALO_QWEN3_FP8_LINEAR", "1"),
        _varlen_backend(True),
        _cpu_graphs(),
        _cpu_fp8(),
        patch.object(qa, "require_fp8_linear"),
        patch.object(fp8, "_write_weight", wraps=fp8._write_weight) as encode,
    ):
        qa.configure_qwen3_offline(model, single_row=False)
        decoder = backbone._halo_cuda_graph_decoder
        assert decoder.packed and encode.call_count == 4
        for i, lengths in enumerate(((7, 5, 6, 3, 4, 2, 3, 1), (3, 1, 1, 2, 2, 2, 5, 2), (8, 2, 7, 2, 4, 5, 6, 1))):
            if i == 2:
                with torch.no_grad():
                    layer.self_attn.k_proj.weight.mul_(-2)
                    layer.mlp.up_proj.weight.mul_(3)
            rows = _packed(backbone, lengths)
            out = qa._qwen3_model_forward(
                backbone, input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs
            ).last_hidden_state
            out.sum().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in backbone.parameters())
            backbone.zero_grad(set_to_none=True)
            assert encode.call_count == (8 if i == 2 else 4)
            specs = qa._cuda_graph_layers(backbone.layers, packed=True)
            (encoded,) = cg.qwen3_fp8_layers(specs, backbone._halo_fp8_weights)
            for matrix, value in zip(encoded.projections, encoded.encoded, strict=True):
                a, sa = _quantize_reference(matrix)
                b, sb = _quantize_reference(matrix, transpose=True)
                torch.testing.assert_close(
                    (value.rows.float(), value.scales, value.columns.float(), value.column_scales),
                    (a.float(), sa, b.float(), sb),
                    rtol=0,
                    atol=0,
                )
        (bucket,) = decoder.buckets.values()
        assert bucket.fwd_graph.replay.call_count == bucket.bwd_graph.replay.call_count == 3
        # A final singleton can use the dense eager path with the same cached projections.
        single = qa._single_row_decoder(backbone, rows.input_ids).last_hidden_state
        assert single.shape == out.shape and encode.call_count == 8


def test_interpreted_fp8_transpose_and_dual_weight_layouts():
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    if not hasattr(interpreter.InterpretedFunction, "run"):
        pytest.skip("The local Triton build has no CPU interpreter.")
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from unittest.mock import patch
import torch
from halo.kernels import fp8_linear as f

torch.manual_seed(821)
def same(a, b):
    assert torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8))
    torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)

for n, width, keep in ((1, 33, 0), (127, 48, 99), (129, 67, None), (6144, 32, 6123),
                       (8192, 33, None), (8193, 35, 8143)):
    x = torch.randn(n, width, dtype=torch.bfloat16)
    x[:, 0] = 0
    valid = None if keep is None else torch.tensor(keep, dtype=torch.int32)
    if keep is not None:
        x[keep:] = 1000
    with patch.object(f, "_SINGLE_CTA_ROWS", 0):
        expected = f.quantize_fp8_rows(x, transpose=True, valid_rows=valid)
    if n <= 8192:
        with patch.object(f, "_column_amax_kernel", None):
            got = f.quantize_fp8_rows(x, transpose=True, valid_rows=valid)
    else:
        got = f.quantize_fp8_rows(x, transpose=True, valid_rows=valid)
    same(got, expected)

# More than 32 tiles exercises the second iteration of the scale reduction.
for n, k in ((16, 16), (144, 272), (48, 4160)):
    w = torch.randn(n, k, dtype=torch.bfloat16)
    w[:, 0] = 0
    w[0] = 0
    buffers = None
    for sign in (1, -1):
        w.mul_(sign)
        with patch.object(torch.Tensor, "is_cuda", True):
            if buffers is None:
                buffers = f.quantize_weight_fp8_both(w)
            else:
                f._write_weight(w, buffers)
        got = buffers
        same(got[:2], f.quantize_fp8_rows(w))
        with patch.object(f, "_SINGLE_CTA_ROWS", 0):
            same(got[2:], f.quantize_fp8_rows(w, transpose=True))
print("FP8:")
"""
    assert probe_findings(probe, "FP8:") == []


def test_native_hopper_refresh_updates_captured_forward_and_backward():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("A native FP8 refresh graph requires Hopper.")
    torch.manual_seed(904)
    w = torch.nn.Parameter(torch.randn(256, 128, dtype=torch.bfloat16, device="cuda"))
    x = w.new_empty(113, 128).normal_().requires_grad_()
    dy = w.new_empty(113, 256).normal_()
    cache = fp8.FP8WeightCache(capture=True)
    (encoded,) = cache.refresh((w,))
    sgd = torch.optim.SGD([w], lr=0.01)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.autograd.grad(fp8.fp8_linear(x, w, encoded=encoded), (x, w), dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = fp8.fp8_linear(x, w, encoded=encoded)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
    torch.cuda.current_stream().wait_stream(stream)
    for manual in (True, False):
        if manual:
            with torch.no_grad():
                w.normal_()
        else:
            w.data.neg_()
            sgd.step()  # Exercise the post-step hook with no version increment.
        assert cache.refresh((w,))[0] is encoded
        graph.replay()
        eager = fp8.fp8_linear(x, w)
        grads = torch.autograd.grad(eager, (x, w), dy)
        torch.testing.assert_close((y, dx, dw), (eager, *grads), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
