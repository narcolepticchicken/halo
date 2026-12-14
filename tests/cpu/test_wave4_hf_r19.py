"""Dual-axis FP8 gradient encoding and the Qwen3 training graph warmup plan."""

from unittest.mock import patch

import pytest
import torch
import triton

from halo.env import env_pinned
from halo.kernels import fp8_linear as fp8
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from tests.common.repo import probe_findings
from tests.cpu.test_wave4_hf_r13 import _cpu_graphs, _inputs, _varlen_backend
from tests.cpu.test_wave4_hf_r15 import _scaled_mm_reference
from tests.cpu.test_wave4_hf_r18 import _large_model, _packed_fp8_cpu_stack


def _assert_encoding(got, expected):
    data, scales = got
    assert data.dtype == torch.float8_e4m3fn and data.is_contiguous()
    assert scales.dtype == torch.float32 and scales.is_contiguous() and scales.isfinite().all()
    assert torch.equal(data.view(torch.uint8), expected[0].view(torch.uint8))
    torch.testing.assert_close(scales, expected[1], rtol=0, atol=0)


def _check_dual_encoding(rows, width, keep):
    x = torch.randn(rows, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(81))
    valid = None if keep is None else torch.tensor(keep, dtype=torch.int32)
    x[0] = 0
    if keep is not None:
        x[keep:] = 2**15
    x[:, 0] = 0
    expected = fp8.quantize_fp8_rows(x), fp8.quantize_fp8_rows(x, transpose=True, valid_rows=valid)
    with patch.object(fp8, "quantize_fp8_rows", side_effect=AssertionError("separate gradient quantization")):
        row, column = fp8.quantize_fp8_both_rows(x, valid_rows=valid)
    _assert_encoding(row, expected[0])
    _assert_encoding(column, expected[1])
    assert not row[0][rows:].view(torch.uint8).count_nonzero()
    assert (row[1][rows:] == 1).all()
    active = rows if keep is None else keep
    assert not column[0][:, active:].view(torch.uint8).count_nonzero()


def _check_linear_backward(rows, keep):
    rng = torch.Generator().manual_seed(18)
    x = torch.randn(1, rows, 64, dtype=torch.bfloat16, generator=rng)[..., ::2]
    w = torch.randn(48, 32, dtype=x.dtype, generator=rng)
    dy = torch.randn(1, 48, rows, dtype=x.dtype, generator=rng).transpose(1, 2)
    valid = None if keep is None else torch.tensor(keep, dtype=torch.int32)
    if keep is not None:
        # Nonzero graph padding must still contribute to dX, but cannot set either dW scale.
        x[:, keep:] = 2048
        dy[:, keep:] = -1024
    dest = torch.full_like(w, float("nan"))
    g = dy[0].contiguous()
    with patch.object(torch, "_scaled_mm", _scaled_mm_reference):
        dx = fp8._scaled_product(fp8.quantize_fp8_rows(g), fp8.quantize_fp8_rows(w, transpose=True))
        dw = fp8._scaled_product(
            fp8.quantize_fp8_rows(g, transpose=True, valid_rows=valid),
            fp8.quantize_fp8_rows(x[0].contiguous(), transpose=True, valid_rows=valid),
        )
        y = fp8.fp8_linear(x.requires_grad_(), w.requires_grad_(), dest, valid)
        with patch.object(fp8, "quantize_fp8_both_rows", wraps=fp8.quantize_fp8_both_rows) as dual:
            got_dx, got_dw = torch.autograd.grad(y, (x, w), dy)
        dual.assert_called_once()
        assert dual.call_args.kwargs["valid_rows"] is valid
    assert got_dw.data_ptr() == dest.data_ptr()
    torch.testing.assert_close((got_dx[0], got_dw), (dx[:rows], dw), rtol=0, atol=0)


def _check_weight_refresh():
    w = torch.randn(48, 4160, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(17))
    with patch.object(torch.Tensor, "is_cuda", True):
        encoded = fp8.quantize_weight_fp8_both(w)
        for refresh in (False, True):
            if refresh:
                w.neg_()
                fp8._write_weight(w, encoded)
            _assert_encoding(encoded[:2], fp8.quantize_fp8_rows(w))
            _assert_encoding(encoded[2:], fp8.quantize_fp8_rows(w, transpose=True))


def _check_interpreted_fp8():
    for shape in (
        (1, 1, 0),
        (16, 48, None),
        (31, 67, 19),
        (128, 128, 128),
        (129, 257, None),
        (144, 272, 123),
        (1024, 32, 0),
        (1025, 48, 999),
        (4103, 33, 4099),  # More than 32 column partials.
        (17, 2113, 13),  # Multiple tiles in one row reduction split.
    ):
        _check_dual_encoding(*shape)
    for rows, keep in ((32, None), (49, 37), (129, 0), (1027, 1025)):
        _check_linear_backward(rows, keep)
    _check_weight_refresh()
    with patch.object(fp8, "quantize_fp8_both_rows", wraps=fp8.quantize_fp8_both_rows) as dual:
        fp8.warm_fp8_transpose(torch.device("cpu"))
    lengths = [call.kwargs["valid_rows"] for call in dual.call_args_list]
    assert any(n is None for n in lengths)
    assert any(n is not None and n.ndim == 0 and n.dtype == torch.int32 for n in lengths)


def test_interpreted_fp8_dual_layouts_and_backward_match_separate_quantizers():
    if not hasattr(triton.knobs.runtime, "interpret"):
        pytest.skip("The local Triton build has no CPU interpreter.")
    # Triton's own reductions must also be imported with the interpreter enabled.
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.test_wave4_hf_r19 import _check_interpreted_fp8
_check_interpreted_fp8()
print("FP8:")
"""
    assert probe_findings(probe, "FP8:") == []


def test_dual_encoding_rejects_invalid_inputs():
    x = torch.ones((17, 32), dtype=torch.bfloat16)
    for invalid in (x.float(), x.t(), x[0], x[:0]):
        with pytest.raises(ValueError, match="nonempty contiguous bf16 matrix"):
            fp8.quantize_fp8_both_rows(invalid)
    for length in (
        torch.tensor(1),
        torch.tensor([1], dtype=torch.int32),
        torch.empty((), device="meta", dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="int32 scalar"):
            fp8.quantize_fp8_both_rows(x, valid_rows=length)


def test_dense_setup_covers_both_ends_of_the_training_grid():
    model = _large_model()
    with _varlen_backend(True), _cpu_graphs(), env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"):
        qa.configure_qwen3_offline(model, batch_size=1)
        graph = model.model._halo_cuda_graph_decoder
        expected_grid = tuple(range(128, 1793, 128))
        assert expected_grid == cg._DENSE_CAPACITIES
        assert sorted(graph.buckets) == list(cg._DENSE_CAPACITIES)
        layers = qa._cuda_graph_layers(model.model.layers)
        for n in (120, 1777, 2, 1792):
            x, cos, sin = _inputs(model.model, n)
            out = graph(x, cos, sin, layers)
            out.sum().backward()
            assert x.grad.isfinite().all()
            model.zero_grad(set_to_none=True)
        assert graph.stats["hits"] == 4 and graph.stats["captures"] == 14
        assert not graph.stats["lazy_seconds"]
        assert graph(*_inputs(model.model, 1800), layers) is None


def test_auto_packed_fp8_keeps_graph_capture_opt_in(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_PACKED_FP8_LINEAR", raising=False)
    monkeypatch.delenv("HALO_QWEN3_PACKED_CUDA_GRAPH", raising=False)
    model = _large_model()
    with (
        _packed_fp8_cpu_stack(),
        env_pinned("HALO_QWEN3_FP8_LINEAR", " "),
        patch.object(qa, "warm_qwen3_eager_layer"),
        patch.object(cg.CUDAGraphQwen3Decoder, "warm_packed") as warm,
    ):
        qa.configure_qwen3_offline(model, batch_size=8)
        assert model.model._halo_fp8_linear and model.model._halo_cuda_graph_decoder is None
        warm.assert_not_called()
        with env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"):
            qa.configure_qwen3_offline(model, batch_size=8)
        assert model.model._halo_fp8_linear and model.model._halo_cuda_graph_decoder.packed
        warm.assert_called_once()


def test_packed_setup_covers_six_capacities_without_sampling():
    model = _large_model()
    with (
        _packed_fp8_cpu_stack(graphs=True),
        env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"),
        patch.object(qa, "warm_fp8_transpose"),
        patch.object(qa, "FP8WeightCache"),
        patch.object(
            qa,
            "qwen3_fp8_layers",
            side_effect=lambda layers, _cache: tuple(layer._replace(encoded=(None,) * 4) for layer in layers),
        ),
    ):
        state = torch.random.get_rng_state()
        qa.configure_qwen3_offline(model, batch_size=8)
        graph = model.model._halo_cuda_graph_decoder
        assert torch.equal(state, torch.random.get_rng_state())
        expected = [2560, 3072, 3584, 4096, 4608, 5120]
        assert sorted(key.tokens for key in graph.buckets) == expected
        assert all(key.sequences == 8 for key in graph.buckets)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
