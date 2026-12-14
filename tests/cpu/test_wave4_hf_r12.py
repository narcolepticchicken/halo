"""CPU parity of Qwen3 graph inputs and VJPs, cached optimizer tables, gradient tiles and packed rows."""

from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.env import env_pinned, qwen3_cuda_graph_enabled
from halo.kernels import qwen3_rms_norm as rms
from halo.kernels import varlen_flash_attention as vfa
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.optimizers import adamw_bf16 as adam
from halo.optimizers.muon import build_muon_optimizer
from halo.optimizers.stochastic_rounding import sr_param_index
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.parallelism import grad_clipping as clip
from tests.cpu.grpo.test_wave3_hf_r1 import _make_mock_fa3_module
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.optimizers.test_muon_routing import _TinyMoE
from tests.cpu.test_wave4_hf_r11 import _reference_layer


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rms_kernel_expressions_and_eager_vjp(dtype):
    torch.manual_seed(91)
    width = 37
    x = torch.randn(23, width, dtype=dtype)
    x[0].zero_()
    x[1].mul_(1e-5)
    x.requires_grad_()
    weight = torch.randn(width, dtype=dtype, requires_grad=True)
    dy = torch.randn(width, x.size(0), dtype=dtype).t()
    eps = 1e-5
    reference = weight * F.rms_norm(x, (width,), None, eps)
    expected = torch.autograd.grad(reference, (x, weight), dy)
    eager = rms.qwen3_rms_norm(x, weight, eps)
    torch.testing.assert_close(eager, reference, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(eager, (x, weight), dy), expected, atol=0, rtol=0)

    # Execute the Triton arithmetic bodies on CPU, including both low-precision cast boundaries.
    with patch.object(rms, "tl", torch):
        y, rstd = torch.vmap(lambda row: rms._forward_values.fn(row, weight, eps, width))(x)
        dx = torch.vmap(lambda row, g, r: rms._dx_values.fn(row, weight, g, r, width))(x, dy, rstd)
        dw = rms._dw_values.fn(x, dy, rstd[:, None]).sum(0).to(dtype)
    torch.testing.assert_close(y, reference, atol=0, rtol=0)
    torch.testing.assert_close((dx, dw), expected, atol=0, rtol=0)


def test_graph_buckets_and_switch(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_CUDA_GRAPH", raising=False)
    assert qwen3_cuda_graph_enabled()
    with env_pinned("HALO_QWEN3_CUDA_GRAPH", "0"):
        assert not qwen3_cuda_graph_enabled()
    for n in range(2, 6145):
        alignment = 128 if n <= 1536 else 256 if n <= 3072 else 512
        bucket = cg._bucket_length(n)
        assert n <= bucket < n + alignment and bucket % alignment == 0
    for n in (0, 1, 6145):
        assert cg._bucket_length(n) is None


@pytest.mark.parametrize("fa3", [False, True])
def test_capture_uses_one_pool_and_preserves_every_leaf(fa3):
    torch.manual_seed(78)
    backbone = _model(2 if fa3 else 36).model.bfloat16()
    assert qa._bind_qwen3_slabs(backbone)
    x = torch.randn(1, 19, backbone.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(1, x.size(1), backbone.config.head_dim, dtype=x.dtype)
    cos, sin, dy = angles.cos(), angles.sin(), torch.randn_like(x)
    bucket = cg._DecoderBucket(x, cos, cg._bucket_length(x.size(1)))
    with torch.no_grad():
        for dst, src in zip(
            (bucket.static_x, bucket.static_cos, bucket.static_sin, bucket.static_dout), (x, cos, sin, dy), strict=True
        ):
            dst[:, : x.size(1)].copy_(src)
    # Only the GPU recording contexts and external FA3 entry points are substituted.
    stream, pool, calls = Mock(), object(), []
    module = _make_mock_fa3_module(calls)
    ops = vfa._FA3CustomOpEntry(module._flash_attn_forward, module._flash_attn_backward, "causal", "is_causal", True)
    with (
        patch.object(qa, "supports_fa3_custom_op", return_value=fa3),
        patch.object(vfa, "_resolve_fa3_ops", return_value=ops),
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.cuda, "stream", return_value=nullcontext()),
        patch.object(torch.cuda, "CUDAGraph", side_effect=[Mock(), Mock()]),
        patch.object(torch.cuda, "graph_pool_handle", return_value=pool),
        patch.object(torch.cuda, "graph", return_value=nullcontext()) as capture,
        patch.object(cg, "qwen3_eager_decoder", wraps=cg.qwen3_eager_decoder) as run,
    ):
        layers = qa._cuda_graph_layers(backbone.layers)
        bucket.capture(layers, stream)
        assert run.call_count == 3
        assert [c.args[0] for c in capture.call_args_list] == [bucket.fwd_graph, bucket.bwd_graph]
        assert all(c.kwargs == {"pool": pool, "stream": stream} for c in capture.call_args_list)
        assert all(p.grad is None for p in backbone.parameters())
        if fa3:
            assert {c["op"] for c in calls} == {"_flash_attn_forward", "_flash_attn_backward"}
            assert not any(c["varlen"] for c in calls)
            # Compare with the unpadded custom-op pass, keeping its distinct attention rounding.
            expected = cg.qwen3_eager_decoder(x, cos, sin, layers)
        else:
            expected = x
            for layer in backbone.layers:
                expected = _reference_layer(layer, expected, cos[:, None], sin[:, None])
        grads = torch.autograd.grad(expected, (x, *(w for layer in layers for w in layer.weights)), dy)
    torch.testing.assert_close(bucket.static_output[:, : x.size(1)], expected, atol=0, rtol=0)
    torch.testing.assert_close((bucket.static_dx[:, : x.size(1)], *bucket.static_dweights), grads, atol=0, rtol=0)
    assert torch.count_nonzero(bucket.static_dx[:, x.size(1) :]) == 0


def _cpu_replays(bucket, layers, _stream):
    """Reuse the same output and parameter-gradient storage across CPU autograd calls."""
    layers = cg._capture_layers(layers)
    weights = tuple(w for layer in layers for w in layer.weights)
    bucket.static_dweights = [torch.empty_like(w) for w in weights]

    def forward():
        with torch.enable_grad():
            bucket.static_output = cg.qwen3_eager_decoder(
                bucket.static_x, bucket.static_cos, bucket.static_sin, layers
            )

    def backward():
        bucket.static_dx, *grads = torch.autograd.grad(
            bucket.static_output, (bucket.static_x, *weights), bucket.static_dout
        )
        for target, grad in zip(bucket.static_dweights, grads, strict=True):
            target.copy_(grad)

    bucket.fwd_graph = Mock(replay=Mock(side_effect=forward))
    bucket.bwd_graph = Mock(replay=Mock(side_effect=backward))


def test_replay_clears_tails_reuses_live_weights_and_preserves_accumulation():
    torch.manual_seed(315)
    model = _model().bfloat16()
    backbone = model.model
    with (
        patch.object(qa, "_tensor_is_cuda", return_value=True),
        patch.object(qa, "_uses_cuda_graph_kernels", return_value=True),
        patch.object(torch, "compile", side_effect=AssertionError("Unexpected compilation")),
    ):
        qa.configure_qwen3_offline(model, single_row=True)
    assert all(w.grad is None for w in model.parameters())
    decoder = backbone._halo_cuda_graph_decoder
    layers = qa._cuda_graph_layers(backbone.layers)
    weights = tuple(w for layer in layers for w in layer.weights)
    with (
        patch.object(cg, "_replay_stream", return_value=object()),
        patch.object(torch.cuda, "device", return_value=nullcontext()),
        patch.object(torch.cuda, "Stream"),
        patch.object(torch.cuda, "mem_get_info", return_value=(64 << 30, 80 << 30)),
        patch.object(cg._DecoderBucket, "capture", _cpu_replays),
    ):
        for step, length in enumerate((21, 13, 7, 11)):
            if step in (1, 3):
                model.zero_grad(set_to_none=True)
                with torch.no_grad():
                    backbone.layers[-1].mlp.up_proj.weight.add_(0.01)
            ids = torch.randint(0, model.config.vocab_size, (1, length))
            x = backbone.embed_tokens(ids)
            cos, sin = backbone.rotary_emb(x, torch.arange(length)[None])
            dy = torch.randn_like(x)
            y = x
            for layer in backbone.layers:
                y = _reference_layer(layer, y, cos[:, None], sin[:, None])
            expected = backbone.norm(y)
            params = tuple(backbone.parameters())
            vjp = torch.autograd.grad(expected, params, dy)
            sums = tuple(g if w.grad is None else w.grad + g for w, g in zip(params, vjp, strict=True))
            got = qa._single_row_decoder(backbone, ids).last_hidden_state
            bucket = decoder.buckets[cg._bucket_length(length)]
            assert decoder(x, cos, sin, layers) is None
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
            got.backward(dy)
            torch.testing.assert_close(tuple(p.grad for p in params), sums, atol=0, rtol=0)
            replays = (1, 2, 2, 3)[step]
            assert bucket.fwd_graph.replay.call_count == bucket.bwd_graph.replay.call_count == replays
            if step != 2:
                assert not bucket.static_x[:, length:].count_nonzero()
                assert not bucket.static_dout[:, length:].count_nonzero()

        model.zero_grad(set_to_none=False)
        assert decoder(x, cos, sin, layers) is None
        retained = weights[2].grad
        model.zero_grad(set_to_none=True)
        assert decoder(x, cos, sin, layers) is None
        del retained
        out = decoder(x, cos, sin, layers)
        held = torch.autograd.grad(out, weights[3], dy)[0]
        assert decoder(x, cos, sin, layers) is None
        del held
        projection = backbone.layers[0].self_attn.o_proj
        projection.weight = nn.Parameter(weights[4].detach().clone())
        assert decoder(x, cos, sin, qa._cuda_graph_layers(backbone.layers)) is None
        projection.weight = weights[4]
        assert decoder(x, cos, sin[:, :-1], layers) is None
        out = decoder(x, cos, sin, layers)
        weights[4].data = weights[4].detach().clone()
        with pytest.raises(RuntimeError, match="weights moved"):
            out.backward(dy)
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        assert cg._replay_stream(Mock(is_cuda=True)) is None


def test_graph_memory_pressure_releases_oldest_pool_and_refuses_oversize():
    decoder = cg.CUDAGraphQwen3Decoder(activation_bytes_per_token=2, reserve_bytes=64)
    decoder.buckets.update({128: object(), 256: object()})
    weights = (torch.ones(8),)
    with (
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "mem_get_info", side_effect=lambda: (2048 - 768 * len(decoder.buckets), 2048)),
    ):
        assert decoder._reserve_bucket(384, weights)
        assert list(decoder.buckets) == [256]
        assert not decoder._reserve_bucket(1024, weights)
        assert not decoder.buckets


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self):
        return True


def test_adam_layout_reuse_movement_skip_and_restore():
    params = {name: _CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for name, n in (("q", 32), ("v", 48))}
    opt = adam.AdamWBF16(list(params.items()), tensors_per_launch=4)
    group = opt.param_groups[0]
    assert group["_halo_param_indices"] == [sr_param_index(name) for name in params]
    q, v = params.values()
    q.grad, v.grad = torch.ones_like(q), torch.ones_like(v)
    tables = []
    layout = adam._launch_tables
    names = {id(p): name for name, p in params.items()}

    def check_launch(updates, index, hparams, count, scale, skip, width):
        expected = [
            adam._fused_update(u.param, names[id(u.param)], opt.state[u.param], opt.param_groups[0]) for u in updates
        ]
        for got, want in zip(updates, expected, strict=True):
            assert got.divisible == want.divisible
            assert [t.data_ptr() for t in got.tensors] == [t.data_ptr() for t in want.tensors]
        torch.testing.assert_close((index, hparams, count), layout(expected), rtol=0, atol=0)
        assert width == 4
        assert (
            (scale is not None and scale.item() == 0.5 and skip.item()) if skipping else scale is None and skip is None
        )
        tables.append(index)

    skipping = False
    with (
        patch.object(adam, "_launch_fused", check_launch),
        patch.object(adam, "_launch_tables", wraps=layout) as build,
    ):
        opt.step()
        opt.state[v]["step"] = 8
        group.update(lr=0.003, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.2)
        opt.step()
        v.grad = v.grad.clone()
        opt.defer_grad_scale(torch.tensor(0.5))
        opt.skip_next_step_if(torch.tensor(True))
        skipping = True
        opt.step()
        opt.settle_step(True)
        skipping = False
        assert opt.state[v]["step"] == 9
        assert build.call_count == 1 and tables[0] is tables[1] is tables[2]
        v.grad = torch.ones(v.numel() + 1, dtype=v.dtype)[1:]
        opt.step()
        assert build.call_count == 3 and len(tables) == 5
        q.grad = None
        opt.step()
        assert build.call_count == 4
        opt.state[v]["exp_avg_sq"] = opt.state[v]["exp_avg_sq"].clone()
        opt.step()
        assert build.call_count == 5
        saved = opt.state_dict()
        assert "_halo_param_indices" not in saved["param_groups"][0]
        opt.load_state_dict(saved)
        opt.step()
        assert build.call_count == 6


def test_adam_pinned_slots_wait_for_transfers_and_refresh_moved_gradients():
    pool = adam._PinnedTablePool(max_slots=2)
    index = torch.arange(3 * adam._INDEX_ROWS).view(-1, 3)
    hparams = torch.randn(adam._HPARAM_ROWS, 3)
    device = torch.device("cuda:0")
    first, second = Mock(), Mock()
    first.query.return_value = second.query.return_value = False

    def stage(ptrs):
        index[adam._ROW_SEED.value].add_(1)
        index[adam._ROW_GRAD.value].copy_(torch.tensor(ptrs) - ptrs[0])
        hparams.add_(1)
        got = pool.stage_to_device(index, hparams, device, grad_ptrs=ptrs)
        torch.testing.assert_close(got, (index, hparams), rtol=0, atol=0)
        return got

    def transfer(tensor, target, *, non_blocking):
        assert non_blocking and target == device
        return tensor

    with (
        patch.object(torch.Tensor, "pin_memory", lambda t: t.clone()),
        patch.object(torch.Tensor, "to", transfer),
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.cuda, "Event", side_effect=[first, second]),
    ):
        ptrs = (80, 48, 160)
        a = stage(ptrs)
        original = tuple(t.clone() for t in a)
        b = stage(ptrs)
        assert a[0].data_ptr() != b[0].data_ptr()
        c = stage((80, 32, 160))
        assert c[0].data_ptr() not in {a[0].data_ptr(), b[0].data_ptr()}
        torch.testing.assert_close(a, original, rtol=0, atol=0)
        first.query.return_value = True
        assert stage(ptrs)[0].data_ptr() == a[0].data_ptr()
        assert stage((80, 32, 160))[0].data_ptr() == a[0].data_ptr()
        assert first.record.call_count == 3 and second.record.call_count == 1


def test_combined_optimizer_restores_indices_from_names():
    opt = build_muon_optimizer(_TinyMoE(), ns_use_kernels=False)
    saved = opt.state_dict()
    assert all("_halo_param_indices" not in group for group in saved["param_groups"])
    for group in opt.scalar_optimizer.param_groups:
        group["_halo_param_indices"] = []
    opt.load_state_dict(saved)
    for group in opt.scalar_optimizer.param_groups:
        assert group["_halo_param_indices"] == [sr_param_index(n) for n in group["param_names"]]


def test_grad_norm_metadata_offsets_live_values_and_lru():
    tile = clip._NORM_TILE
    slab = torch.arange(3 * tile, dtype=torch.float32).remainder(7).bfloat16()
    a, b = slab[tile : 2 * tile + 5], slab[16:41]
    seen = []

    class CpuGrid:
        def __getitem__(self, grid):
            def launch(base, metadata, slots, partials, *, TILE):
                seen.append((metadata, partials))
                assert grid == (len(slots),)
                for pid, slot in enumerate(slots.tolist()):
                    offset, n, first = metadata[slot].tolist()
                    begin = base.storage_offset() + offset
                    local = (pid - first) * TILE
                    partials[pid] = slab[begin + local : begin + min(n, local + TILE)].float().square().sum()

            return launch

    cache = clip._grad_norm_buffers
    cache.cache_clear()
    try:
        with patch.object(clip, "_grad_sum_squares_kernel", CpuGrid()):
            for shards in ([a, b], [a, b], [b, a], [b, a[:tile]]):
                slab.add_(1)
                actual = clip._tiled_grad_norm_sq(shards)
                expected = sum(g.float().square().sum() for g in shards)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert seen[0][0] is seen[1][0] and seen[0][1] is seen[1][1]
            assert seen[2][0] is not seen[1][0] and seen[3][0] is not seen[2][0]
            for start in range(0, 80, 8):
                clip._tiled_grad_norm_sq([slab[start : start + 20]])
            assert cache.cache_info().currsize == 8
            clip._tiled_grad_norm_sq([a, b])
            assert seen[-1][0] is not seen[0][0]
    finally:
        cache.cache_clear()


@pytest.mark.parametrize("markers", [SegmentMarkers(a, b) for a in (False, True) for b in (False, True)])
@pytest.mark.parametrize("lengths", [(0, 5, 3, 0, 7), (0, 4, 0), (0, 0)])
def test_vectorized_rows_and_gradient_match_slices(markers, lengths):
    width = max(lengths) + 4
    ids = torch.arange(len(lengths) * width, dtype=torch.float32).view(width, -1).t().requires_grad_()
    spans = [(i % 3, i % 3 + n) for i, n in enumerate(lengths)]
    widths = [n // 2 for n in lengths]
    packed = build_packed_rows(ids, spans, widths, markers)
    pieces = [ids[i, lo:hi] for i, (lo, hi) in enumerate(spans)]
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    hidden, end = [], 0
    for n, scored in zip(lengths, widths, strict=True):
        end += n
        hidden.extend(range(end - 1 - scored, end - 1))
    expected = torch.cat(pieces)[None]
    torch.testing.assert_close(packed.input_ids, expected, atol=0, rtol=0)
    torch.testing.assert_close(packed.position_ids, positions, atol=0, rtol=0)
    torch.testing.assert_close(packed.hidden_index, torch.tensor(hidden, dtype=torch.long), atol=0, rtol=0)
    torch.testing.assert_close(packed.kwargs, packed_row_segment_kwargs(positions, markers), atol=0, rtol=0)
    if "cu_seq_lens_q" in packed.kwargs:
        assert packed.kwargs["cu_seq_lens_q"] is packed.kwargs["cu_seq_lens_k"]
    dy = torch.arange(end, dtype=ids.dtype)[None]
    torch.testing.assert_close(
        torch.autograd.grad(packed.input_ids, ids, dy), torch.autograd.grad(expected, ids, dy), atol=0, rtol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
