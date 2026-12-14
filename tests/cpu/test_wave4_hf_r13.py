"""Qwen3 graph isolation, packed replay, shared gradient lifetime and bf16 rounding."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Barrier
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned
from halo.kernels import qwen3_qk_norm_rope as qk
from halo.kernels import qwen3_rms_norm as rms
from halo.kernels import varlen_flash_attention as vfa
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r11 import _reference_layer


def test_dense_attention_is_opt_in_independently_of_varlen(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_FA3_DENSE", raising=False)
    backbone = _model().model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    with (
        patch.object(vfa, "_is_hopper_cuda_device", return_value=True),
        patch.object(vfa, "_resolve_fa3_ops", return_value=object()),
        patch.object(vfa, "_resolve_fa3_varlen_func", return_value=object()),
        patch.object(qa, "flash_attention_deterministic", return_value=True),
        env_pinned("HALO_QWEN3_FA3", "1"),
    ):
        assert not any(layer.fa3 for layer in qa._cuda_graph_layers(backbone.layers))
        assert all(layer.fa3 and layer.deterministic for layer in qa._cuda_graph_layers(backbone.layers, packed=True))
        with env_pinned("HALO_QWEN3_FA3_DENSE", "1"):
            assert all(layer.fa3 and layer.deterministic for layer in qa._cuda_graph_layers(backbone.layers))
            with env_pinned("HALO_QWEN3_FA3", "0"):
                assert not any(layer.fa3 for layer in qa._cuda_graph_layers(backbone.layers))


def test_bf16_rounding_through_rms_rotary_and_their_adjoints():
    torch.manual_seed(15)
    rows, width = 129, 128
    x = torch.randn(rows, width, dtype=torch.bfloat16)
    x[0].zero_()
    x[1].mul_(1e-5)
    x.requires_grad_()
    weight = torch.randn(width, dtype=x.dtype, requires_grad=True)
    theta = torch.randn_like(x)
    cos, sin, dy = theta.cos(), theta.sin(), torch.randn_like(x)
    eps = 1e-6
    unit = F.rms_norm(x, (width,), None, eps)
    scaled = unit * weight
    rotated = scaled * cos + qk._rotate_half_eager(scaled) * sin
    expected = torch.autograd.grad(rotated, (x, weight), dy, retain_graph=True)
    pure = rms.rms_norm_llama_pure(x, weight, eps)
    torch.testing.assert_close(pure, scaled, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(pure, (x, weight), dy), torch.autograd.grad(scaled, (x, weight), dy), rtol=0, atol=0
    )
    # Use the kernel expressions with torch tensors. Independent angles put each half's adjoint under test.
    with patch.object(qk, "tl", torch), patch.object(rms, "tl", torch):
        y, rstd = torch.vmap(lambda row: rms._forward_values.fn(row, weight, eps, width))(x)
        torch.testing.assert_close(y, scaled, rtol=0, atol=0)
        u = qk._scaled_unit.fn(x.float(), rstd[:, None], weight.float(), x.dtype)
        out = qk._rotary_sum.fn(u, cos.float(), qk._rotate_half_eager(u), sin.float(), x.dtype)
        du = qk._rotary_sum.fn(
            dy.float(), cos.float(), -qk._rotate_half_eager(dy.float()), sin.float().roll(width // 2, 1), x.dtype
        )
        dx = qk._rms_dx_pair.fn(*x.float().chunk(2, 1), *du.chunk(2, 1), *weight.float().chunk(2), rstd, width // 2)
        dw = qk._scaled_unit.fn(x.float(), rstd[:, None], du, x.dtype).sum(0)
        rms_dx = torch.vmap(lambda row, g, r: rms._dx_values.fn(row, weight, g, r, width))(x, du.to(x.dtype), rstd)
        rms_dw = rms._dw_values.fn(x, du.to(x.dtype), rstd[:, None]).sum(0)
    torch.testing.assert_close(out.to(x.dtype), rotated, rtol=0, atol=0)
    torch.testing.assert_close((torch.cat(dx, 1).to(x.dtype), dw.to(x.dtype)), expected, rtol=0, atol=0)
    torch.testing.assert_close((rms_dx, rms_dw.to(x.dtype)), expected, rtol=0, atol=0)


def _inputs(backbone, n):
    x = torch.randn(1, n, backbone.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(1, n, backbone.config.head_dim, dtype=x.dtype)
    return x, angles.cos(), angles.sin()


def test_dense_causal_tail_can_be_nonzero_without_changing_any_gradient():
    torch.manual_seed(302)
    backbone = _model(36).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    x, cos, sin = _inputs(backbone, 23)
    n = 13
    dy = torch.randn_like(x)
    dy[:, n:] = 0
    weights = tuple(backbone.layers.parameters())

    def evaluate(t):
        out = cg.qwen3_eager_decoder(t, cos, sin, layers)
        grads = torch.autograd.grad(out, (t, *weights), dy)
        assert out[:, n:].count_nonzero() and not grads[0][:, n:].count_nonzero()
        return out[:, :n], grads

    zero = x.detach().clone()
    zero[:, n:] = 0
    torch.testing.assert_close(evaluate(x), evaluate(zero.requires_grad_()), rtol=0, atol=0)


@contextmanager
def _cpu_graphs():
    """Keep the real capture, VJP and buffer allocations. Repeat the recorded math on CPU for replay."""
    capture = cg._DecoderBucket.capture
    pool, stream = object(), object()

    def record(bucket, layers, side):
        capture(bucket, layers, side)
        leaves = cg._capture_layers(layers)
        inputs = (bucket.static_x, *(w for layer in leaves for w in layer.weights))

        def forward():
            with torch.enable_grad():
                bucket.live = cg.qwen3_eager_decoder(
                    bucket.static_x,
                    bucket.static_cos,
                    bucket.static_sin,
                    leaves,
                    bucket.segments,
                    bucket.workspace.destinations,
                )
            bucket.static_output.copy_(bucket.live)

        def backward():
            dx, *dw = torch.autograd.grad(bucket.live, inputs, bucket.static_dout)
            del bucket.live
            bucket.static_dx.copy_(dx)
            for dest, grad in zip(bucket.static_dweights, dw, strict=True):
                if grad.ndim == 2:
                    assert dest.data_ptr() == grad.data_ptr()
                else:
                    dest.copy_(grad)

        bucket.fwd_graph.replay.side_effect = forward
        bucket.bwd_graph.replay.side_effect = backward

    with (
        patch.object(cg, "_replay_stream", return_value=stream) as current,
        patch.object(torch.cuda, "device", return_value=nullcontext()),
        patch.object(torch.cuda, "Stream"),
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.cuda, "stream", return_value=nullcontext()),
        patch.object(torch.cuda, "CUDAGraph", side_effect=Mock),
        patch.object(torch.cuda, "mem_get_info", return_value=(96 << 30, 120 << 30)),
        patch.object(torch.cuda, "graph_pool_handle", return_value=pool) as handles,
        patch.object(torch.cuda, "graph", return_value=nullcontext()) as graphs,
        patch.object(cg._DecoderBucket, "capture", record),
    ):
        yield current
        assert handles.call_count == 1
        assert graphs.call_count >= 2
        assert all(c.kwargs["pool"] is pool for c in graphs.call_args_list)
        assert len({c.kwargs["stream"] for c in graphs.call_args_list}) == 1


def test_cross_bucket_storage_and_overlapping_replay_guards():
    torch.manual_seed(21)
    backbone = _model().model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    decoder = cg.CUDAGraphQwen3Decoder()
    first, second = _inputs(backbone, 9), _inputs(backbone, 145)
    with _cpu_graphs() as current:
        y = decoder(*first, layers)
        assert decoder(*second, layers) is None and len(decoder.buckets) == 1
        initial_output = y.detach().clone()
        y.backward(torch.randn_like(y))
        kept = layers[0].weights[2].grad.view(-1)[::2]
        snapshot = kept.clone()
        assert decoder(*second, layers) is None
        backbone.zero_grad(set_to_none=True)
        assert decoder(*second, layers) is None and len(decoder.buckets) == 1
        torch.testing.assert_close(kept, snapshot, rtol=0, atol=0)
        del kept
        y2 = decoder(*second, layers)
        g = torch.autograd.grad(y2, layers[0].weights[-1], torch.randn_like(y2))[0]
        a, b = decoder.buckets.values()
        for ga, gb in zip(a.static_dweights, b.static_dweights, strict=True):
            if ga.ndim == 2:
                assert ga.data_ptr() == gb.data_ptr()
        assert decoder(*first, layers) is None
        del g
        stream = current.return_value
        current.return_value = object()
        assert decoder(*first, layers) is None
        current.return_value = stream
        with torch.no_grad():
            layers[0].weights[-1].mul_(0.7)
        again = decoder(*first, layers)
        ref = first[0]
        for layer in backbone.layers:
            ref = _reference_layer(layer, ref, first[1][:, None], first[2][:, None])
        torch.testing.assert_close(again, ref, rtol=0, atol=0)
        torch.testing.assert_close(y, initial_output, rtol=0, atol=0)
        again.sum().backward(retain_graph=True)
        with pytest.raises(RuntimeError, match="one backward"):
            again.sum().backward()


def test_cache_saturation_does_not_recapture(monkeypatch):
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    decoder = cg.CUDAGraphQwen3Decoder()
    monkeypatch.setattr(cg, "_MAX_DENSE_GRAPHS", 2)
    with _cpu_graphs():
        for n in (21, 132, 309, 450, 18, 450, 150):
            result = decoder(*_inputs(backbone, n), layers)
            if n == 450:
                assert result is None
            else:
                result.sum().backward()
                backbone.zero_grad(set_to_none=True)
        assert len(decoder.buckets) == 2
        assert sum(b.fwd_graph.replay.call_count for b in decoder.buckets.values()) == 5


def test_concurrent_backwards_consume_each_forward_once():
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    decoder = cg.CUDAGraphQwen3Decoder()
    x, cos, sin = _inputs(backbone, 11)
    ready = Barrier(2, timeout=10)
    with _cpu_graphs(), ThreadPoolExecutor(max_workers=2) as threads:
        out = decoder(x, cos, sin, layers)

        def backward(scale):
            dy = torch.full_like(out, scale)
            ready.wait()
            try:
                return torch.autograd.grad(out, x, dy, retain_graph=True)[0]
            except RuntimeError as exc:
                if "one backward" not in str(exc):
                    raise
                return None

        results = list(threads.map(backward, (1, 2)))
        assert sum(r is None for r in results) == 1
        assert next(iter(decoder.buckets.values())).bwd_graph.replay.call_count == 1
        idx = next(i for i, r in enumerate(results) if r is not None)
        ref = cg.qwen3_eager_decoder(x, cos, sin, layers)
        expected = torch.autograd.grad(ref, x, torch.full_like(ref, idx + 1))[0]
        torch.testing.assert_close(results[idx], expected, rtol=0, atol=0)


def test_failed_capture_releases_workspace_and_disables_retries():
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    layers = qa._cuda_graph_layers(backbone.layers)
    decoder = cg.CUDAGraphQwen3Decoder()
    with _cpu_graphs():
        decoder(*_inputs(backbone, 11), layers).sum().backward()
        backbone.zero_grad(set_to_none=True)
        with patch.object(cg._DecoderBucket, "capture", side_effect=torch.cuda.OutOfMemoryError("capture")):
            with pytest.raises(torch.cuda.OutOfMemoryError, match="capture"):
                decoder(*_inputs(backbone, 160), layers)
        assert not decoder.buckets and decoder._workspace.destinations is None
        assert decoder(*_inputs(backbone, 11), layers) is None


@contextmanager
def _varlen_backend(fa3):
    """Replace only the external kernels. Model dispatch, offset buffers and ATen VJP plumbing stay live."""
    calls = []

    def segmented(q, k, v, cu_q, cu_k, max_q, max_k, scale):
        assert cu_q is cu_k and cu_q.dtype == torch.int32 and cu_q.is_contiguous()
        assert type(max_q) is int and max_q == max_k
        offsets = cu_q.tolist()
        assert offsets[0] == 0 and offsets[-1] == q.size(0)
        calls.append((offsets, max_q, cu_q.data_ptr()))
        outputs = []
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            assert 0 < end - start <= max_q
            inputs = [t[start:end].transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
            out = F.scaled_dot_product_attention(*inputs, scale=scale, is_causal=True, enable_gqa=True)
            outputs.append(out[0].transpose(0, 1))
        return torch.cat(outputs)

    def flash(q, k, v, cu_q, cu_k, max_q, max_k, *, softmax_scale, causal, deterministic):
        assert causal and deterministic
        return segmented(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale)

    def aten_forward(q, k, v, cu_q, cu_k, max_q, max_k, dropout, causal, debug, *, scale, **kwargs):
        assert causal and not dropout and not debug and all(i is None for i in kwargs.values())
        return segmented(q, k, v, cu_q, cu_k, max_q, max_k, scale), *(torch.empty(0) for _ in range(4))

    def aten_backward(
        dout, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, dropout, causal, rng, unused, *, scale, **kwargs
    ):
        assert causal and not dropout and all(i is None for i in kwargs.values())
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_() for t in (q, k, v)]
            output = segmented(*inputs, cu_q, cu_k, max_q, max_k, scale)
            return torch.autograd.grad(output, inputs, dout)

    entry = vfa._FA3VarlenEntry(flash, frozenset({"deterministic"}))
    with (
        env_pinned("HALO_QWEN3_FA3", "1" if fa3 else "0"),
        patch.object(qa, "_tensor_is_cuda", return_value=True),
        patch.object(qa, "_uses_cuda_graph_kernels", return_value=True),
        patch.object(qa, "flash_attention_deterministic", return_value=True),
        patch.object(vfa, "_is_hopper_cuda_device", return_value=fa3),
        patch.object(vfa, "_resolve_fa3_varlen_func", return_value=entry),
        patch.object(qa, "supports_aten_varlen_flash_attention", return_value=True),
        patch.object(torch.ops.aten, "_flash_attention_forward", aten_forward),
        patch.object(torch.ops.aten, "_flash_attention_backward", aten_backward),
    ):
        yield calls


def _packed(backbone, lengths):
    ids = torch.randint(0, backbone.config.vocab_size, (len(lengths), max(lengths)))
    return build_packed_rows(
        ids, [(0, n) for n in lengths], [n - 1 for n in lengths], SegmentMarkers(cu_seq_lens=True)
    )


@pytest.mark.parametrize(("fa3", "depth"), [(True, 36), (False, 2)])
def test_packed_replay_refreshes_offsets_and_matches_unpadded_vjp(fa3, depth):
    torch.manual_seed(411)
    model = _model(depth).bfloat16()
    backbone = model.model
    with _varlen_backend(fa3) as calls, _cpu_graphs(), env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"):
        qa.configure_qwen3_offline(model, single_row=False)
        assert calls and all(p.grad is None for p in model.parameters())
        decoder = backbone._halo_cuda_graph_decoder
        layers = qa._cuda_graph_layers(backbone.layers, packed=True)
        for lengths in ((5, 1, 4, 3, 2, 1, 2, 5), (1, 2, 2, 1, 5, 1, 1, 2), (4, 3, 2)):
            rows = _packed(backbone, lengths)
            cu = rows.kwargs["cu_seq_lens_q"]
            n = sum(lengths)
            x = backbone.embed_tokens(rows.input_ids)
            cos, sin = backbone.rotary_emb(x, rows.position_ids)
            segments = cg.Qwen3Segments(cu, max(lengths))
            ref = backbone.norm(cg.qwen3_eager_decoder(x, cos, sin, layers, segments))
            dy = torch.zeros_like(ref)
            dy[:, : lengths[0]] = torch.randn_like(dy[:, : lengths[0]])
            expected = torch.autograd.grad(ref, tuple(backbone.parameters()), dy)
            calls.clear()
            with patch.object(torch.Tensor, "item", side_effect=AssertionError("host scalar read")):
                got = qa._qwen3_model_forward(
                    backbone, input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs
                ).last_hidden_state
                grads = torch.autograd.grad(got, tuple(backbone.parameters()), dy)
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
            torch.testing.assert_close(grads, expected, rtol=0, atol=0)
            del grads
            bucket = decoder.buckets[cg._bucket_key(n, segments)]
            assert not bucket.static_dx[:, lengths[0] :].count_nonzero()
            assert not bucket.static_dout[:, n:].count_nonzero()
            assert not bucket.static_output[:, n:].count_nonzero()
            assert len(calls) >= depth
            assert all(offsets == [*cu.tolist(), bucket.static_x.size(1)] for offsets, _, _ in calls)
            assert all(ptr == bucket.segments.cu.data_ptr() for _, _, ptr in calls)
            # A reset position and no visibility into adjoining documents at every layer.
            with torch.no_grad():
                independent = []
                for ids in rows.input_ids.split(lengths, dim=1):
                    hidden = backbone.embed_tokens(ids)
                    c, s = backbone.rotary_emb(hidden, torch.arange(ids.size(1))[None])
                    for layer in backbone.layers:
                        hidden = _reference_layer(layer, hidden, c[:, None], s[:, None])
                    independent.append(backbone.norm(hidden))
                torch.testing.assert_close(got, torch.cat(independent, 1), rtol=0, atol=0)
        assert len(decoder.buckets) == 2
        assert [b.fwd_graph.replay.call_count for b in decoder.buckets.values()] == [2, 1]


def test_packed_key_bounds_real_segments_and_positive_dummy_tail():
    for lengths in ((64, 64), (125, 1), (4001, 3), (3700, 900, 800, 1024, 14), (17, 1, 5000, 2)):
        n = sum(lengths)
        cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
        key = cg._bucket_key(n, cg.Qwen3Segments(cu, max(lengths)))
        assert key.sequences == len(lengths)
        assert 0 < key.tokens - n <= key.maximum
        assert max(lengths) <= key.maximum <= key.tokens


def test_packed_replay_refuses_changed_backend_and_malformed_offset_metadata():
    backbone = _model(1).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    decoder = cg.CUDAGraphQwen3Decoder(packed=True)
    x, cos, sin = _inputs(backbone, 7)
    cu = torch.tensor([0, 4, 7], dtype=torch.int32)
    segments = cg.Qwen3Segments(cu, 4)
    with _varlen_backend(True), _cpu_graphs():
        layers = qa._cuda_graph_layers(backbone.layers, packed=True)
        decoder(x, cos, sin, layers, segments).sum().backward()
        backbone.zero_grad(set_to_none=True)
        for bad in (cu.long(), cu[None], cu[:2], cu.repeat(4)):
            assert decoder(x, cos, sin, layers, cg.Qwen3Segments(bad, 4)) is None
        for maximum in (3, 8, torch.tensor(4)):
            assert decoder(x, cos, sin, layers, cg.Qwen3Segments(cu, maximum)) is None
        with env_pinned("HALO_QWEN3_FA3", "0"):
            changed = qa._cuda_graph_layers(backbone.layers, packed=True)
            assert all(a.fa3 and not b.fa3 for a, b in zip(layers, changed, strict=True))
            assert decoder(x, cos, sin, changed, segments) is None
        assert decoder(x, cos, sin, layers, segments) is not None
        assert len(decoder.buckets) == 1


def test_packed_dispatch_refuses_unwarmed_or_unsupported_layouts():
    model = _model().bfloat16()
    backbone = model.model
    rows = _packed(backbone, (4, 1, 2))
    params = dict(input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs)
    cu = rows.kwargs["cu_seq_lens_q"]
    with (
        _varlen_backend(True),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"),
        patch.object(qa, "UPSTREAM_QWEN3_MODEL_FORWARD", return_value=object()) as model_loop,
        patch.object(cg.CUDAGraphQwen3Decoder, "__call__", side_effect=AssertionError("unsafe graph")),
    ):
        qa.configure_qwen3_offline(model, single_row=False)
        for changes in (
            {"position_ids": None},
            {"cu_seq_lens_k": cu.clone()},
            {"max_length_k": 2},
            {"max_length_q": torch.tensor(4)},
            {"attention_mask": torch.ones_like(rows.input_ids)},
            {"use_cache": True},
            {"output_attentions": True},
            {"cu_seq_lens_q": cu.long(), "cu_seq_lens_k": cu.long()},
        ):
            assert qa._qwen3_model_forward(backbone, **(params | changes)) is model_loop.return_value
        assert qa._single_row_decoder(backbone, rows.input_ids) is None
        with backbone.layers[0].mlp.register_forward_hook(lambda *args: None):
            assert qa._qwen3_model_forward(backbone, **params) is model_loop.return_value
        backbone.layers[0].gradient_checkpointing = True
        assert qa._qwen3_model_forward(backbone, **params) is model_loop.return_value
        backbone.layers[0].gradient_checkpointing = False
        with env_pinned("HALO_QWEN3_CUDA_GRAPH", "0"):
            assert qa._qwen3_model_forward(backbone, **params) is model_loop.return_value


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
