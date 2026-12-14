"""Forward and gradient parity for the packed Qwen3 decoder and explicit host pinning."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from functorch.compile import make_boxed_func, min_cut_rematerialization_partition
from torch._dynamo.backends.common import aot_autograd
from torch.utils.data._utils.pin_memory import pin_memory
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding, validate_offline_row_spans
from halo.kernels import varlen_flash_attention as vfa
from halo.models.families import qwen3_attention as qa
from halo.models.families.qwen3_cuda_graph import build_qwen3_decoder_graph, warm_qwen3_decoder_graph
from tests.common.models import TINY_QWEN3_CONFIG


def _reference_layer(layer, x, cos, sin):
    """Use native RMSNorm and the original rotation, retaining the packed GEMM rounding boundaries."""
    attn, mlp = layer.self_attn, layer.mlp

    def norm(t, module):
        return module.weight * F.rms_norm(t, (t.size(-1),), None, module.variance_epsilon)

    def rotate(t):
        left, right = t.chunk(2, dim=-1)
        return t * cos + torch.cat((-right, left), dim=-1) * sin

    projections = (attn.q_proj, attn.k_proj, attn.v_proj)
    qkv = F.linear(norm(x, layer.input_layernorm), torch.cat([p.weight for p in projections]))
    q, k, v = (t.unflatten(-1, (-1, attn.head_dim)) for t in qkv.split([p.out_features for p in projections], dim=-1))
    y = F.scaled_dot_product_attention(
        rotate(norm(q, attn.q_norm).transpose(1, 2)),
        rotate(norm(k, attn.k_norm).transpose(1, 2)),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=q.size(-2) != k.size(-2),
        scale=attn.scaling,
    )
    h = x + attn.o_proj(y.transpose(1, 2).flatten(-2))
    weights = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
    gate, up = F.linear(norm(h, layer.post_attention_layernorm), weights).chunk(2, dim=-1)
    return h + mlp.down_proj(F.silu(gate) * up)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dynamic_packed_decoder_matches_every_leaf_and_uses_one_graph(dtype):
    torch.manual_seed(731)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "num_hidden_layers": 2})
    config._attn_implementation = "sdpa"
    backbone = Qwen3ForCausalLM(config).model.to(dtype=dtype).train()
    assert qa._bind_qwen3_slabs(backbone)
    graphs = []

    def record(graph, _inputs):
        graphs.append([n.target for n in graph.graph.nodes if n.op == "call_function"])
        return make_boxed_func(graph.forward)

    def layer_forward(*args, **kwargs):
        return qa._qwen3_layer_pure_forward(*args, **kwargs)

    backend = aot_autograd(fw_compiler=record, bw_compiler=record, partition_fn=min_cut_rematerialization_partition)
    with patch.object(torch, "compile", partial(torch.compile, backend=backend)):
        decoder = build_qwen3_decoder_graph(layer_forward, cpp_wrapper=False)
    # Equal warm-up length and head width must not tie the symbolic token count to a model dimension.
    warm_qwen3_decoder_graph(decoder, qa._decoder_inputs(backbone, first_only=True), config.head_dim)
    for length in (7, 23, 2, config.head_dim):
        x = torch.randn(1, length, config.hidden_size, dtype=dtype, requires_grad=True)
        # Independent angles in the two halves expose a sign or coefficient applied to the wrong lane.
        angles = torch.randn(1, 1, length, config.head_dim, dtype=dtype)
        cos, sin = angles.cos(), angles.sin()
        want = x
        for layer in backbone.layers:
            want = _reference_layer(layer, want, cos, sin)
        got = decoder(x, cos, sin, qa._decoder_inputs(backbone))
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        cotangent = torch.randn_like(x)
        leaves = (x, *backbone.layers.parameters())
        expected = torch.autograd.grad(want, leaves, cotangent)
        actual = torch.autograd.grad(got, leaves, cotangent)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with torch.no_grad():
            backbone.layers[-1].self_attn.k_proj.weight.add_(0.01)
    assert len(graphs) == 2
    assert torch.ops.aten.slice_backward.default not in graphs[1]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rms_backward_strided_input_and_zero_rows(dtype):
    torch.manual_seed(29)
    x = torch.randn(2, 5, 3, 30, dtype=dtype)[..., ::2]
    x[0, 0].zero_()
    x[1, 1].mul_(1e-5)
    x.requires_grad_()
    weight = torch.randn(x.size(-1), dtype=dtype, requires_grad=True)
    reference = weight * F.rms_norm(x, (x.size(-1),), None, 1e-5)
    actual = qa._rms_norm_llama_pure(x, weight, 1e-5)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weight), grad),
        torch.autograd.grad(reference, (x, weight), grad),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_mixed_second_derivatives_keep_fp32_accumulation(dtype):
    torch.manual_seed(41)
    x = torch.randn(11, 32, dtype=dtype, requires_grad=True)
    w = torch.randn(x.size(-1), dtype=dtype, requires_grad=True)
    g, dx, dw = torch.randn_like(x), torch.randn_like(x), torch.randn_like(w)

    def derivatives(out):
        first = torch.autograd.grad(out, (x, w), g, create_graph=True)
        return first, torch.autograd.grad(first, (x, w), (dx, dw))

    got = qa._rms_norm_llama_pure(x, w, 1e-6)
    reference = w * F.rms_norm(x, (x.size(-1),), None, 1e-6)
    torch.testing.assert_close(derivatives(got), derivatives(reference), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["packed", "offset", "odd_stride", "interleaved", "padded"])
def test_fa3_value_layout_and_packed_gradient(dtype, layout):
    torch.manual_seed(41)
    config = Qwen3Config(**TINY_QWEN3_CONFIG)
    dim, heads, kv = config.head_dim, config.num_attention_heads, config.num_key_value_heads
    lengths = (3, 1, 5)
    cu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    width = (heads + 2 * kv) * dim
    extra = {"offset": dim, "odd_stride": 1, "interleaved": kv * dim}.get(layout, 0)
    slab = torch.randn(sum(lengths), width + extra, dtype=dtype, requires_grad=True)
    q, k, tail = slab.split((heads * dim, kv * dim, kv * dim + extra), dim=-1)
    q, k = q.view(-1, heads, dim), k.view(-1, kv, dim)
    first, step = int(layout == "offset"), 2 if layout == "interleaved" else 1
    value = tail[:, first : first + step * kv * dim : step].view(-1, kv, dim)
    if layout == "padded":
        value = value[..., : dim // 2]

    def segmented(q, k, v, boundaries, causal, scale):
        rows = []
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            inputs = [t[start:stop].transpose(0, 1) for t in (q, k, v)]
            out = F.scaled_dot_product_attention(*inputs, scale=scale, is_causal=causal, enable_gqa=True)
            rows.append(out.transpose(0, 1))
        return torch.cat(rows)

    def cpu_attention(q, k, v, cu_q, cu_k, max_q, max_k, *, softmax_scale, causal):
        assert torch.equal(cu_q, cu_k) and max_q == max_k == max(lengths)
        assert v.size(-1) == dim
        if layout == "packed":
            assert not v.is_contiguous() and v.data_ptr() == value.data_ptr() and v.stride() == value.stride()
        else:
            assert v.is_contiguous() and v.data_ptr() != value.data_ptr()
        return segmented(q, k, v, cu_q.tolist(), causal, softmax_scale)

    # Exercise the actual FA3 dispatch and layout handling. Only the external attention call runs on CPU SDPA.
    entry = vfa._FA3VarlenEntry(cpu_attention, frozenset({"softmax_scale", "causal"}))
    with patch.object(vfa, "_resolve_fa3_varlen_func", return_value=entry):
        got = vfa._fa3_varlen_flash_attention(q, k, value, cu, cu, max(lengths), max(lengths), deterministic=True)
    ref_v = F.pad(value, (0, dim - value.size(-1))).contiguous()
    want = segmented(q.contiguous(), k.contiguous(), ref_v, cu.tolist(), True, dim**-0.5)[..., : value.size(-1)]
    grad = torch.randn_like(want)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(got, slab, grad), torch.autograd.grad(want, slab, grad), rtol=0, atol=0
    )


def test_explicit_mps_pin_makes_independent_host_tensors_and_detects_mask_changes():
    rows = [
        {"prompt_input_ids": p, "completion_input_ids": c, "group_id": 0, "group_size": 2, "advantage": a}
        for p, c, a in [([4], [3, 6], 0.5), ([3, 7], [8], -0.5)]
    ]
    with patch.object(torch.backends.mps, "is_available", return_value=True):
        original = OfflineGRPODataCollatorWithPadding()(rows)
        pinned = pin_memory(original)
    for name, value in original.items():
        if isinstance(value, torch.Tensor):
            assert pinned[name].device.type == "cpu"
            assert pinned[name].data_ptr() != value.data_ptr()
            torch.testing.assert_close(pinned[name], value, atol=0, rtol=0)
    spans = ([(1, 4), (0, 3)], [2, 1])
    assert validate_offline_row_spans(pinned, 2) == spans
    pinned["completion_attention_mask"][0, 0] = 0
    assert validate_offline_row_spans(pinned, 2) is None
    assert validate_offline_row_spans(original, 2) == spans


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
