"""Qwen3 packed projections, decoder VJPs and the layout seen by AdamW."""

import copy
import functools
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.packed_linear import bind_packed_weights, is_packed_weight_layout, packed_linear
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_backward_tiles
from halo.models.families import qwen3_attention as qa
from halo.models.families.qwen3_cuda_graph import build_qwen3_decoder_graph, warm_qwen3_decoder_graph
from halo.optimizers.adamw_bf16 import AdamWBF16, tensor_program_slots


def _model(depth=2):
    cfg = Qwen3Config(
        vocab_size=113,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=depth,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).train()


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize("widths", [(32, 8, 8), (48, 48)])
def test_packed_linear_random_forward_vjp_and_step(dtype, widths):
    torch.manual_seed(728)
    ref = [nn.Parameter(torch.randn(n, 24, dtype=dtype) / 8) for n in widths]
    leaves = copy.deepcopy(ref)
    slab = bind_packed_weights(*leaves)
    optimizers = [torch.optim.AdamW(ws, lr=0.01, weight_decay=0.1) for ws in (ref, leaves)]
    for length in (1, 19, 7):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        x = torch.randn(2, length, 48, dtype=dtype)[..., ::2].requires_grad_()
        other = x.detach().requires_grad_()
        expected = torch.cat([F.linear(x, w) for w in ref], dim=-1)
        with patch.object(torch, "cat", side_effect=AssertionError("projection rebuilt its weights")):
            actual = packed_linear(other, slab, *leaves)
        torch.testing.assert_close(actual, expected)
        cotangent = torch.randn_like(actual)
        expected.backward(cotangent)
        actual.backward(cotangent)
        # A single contraction rounds dX once, while independent projections round before summing.
        tol = 0.02 if dtype == torch.bfloat16 else 1e-12
        torch.testing.assert_close(other.grad, x.grad, atol=tol, rtol=tol)
        for w, v in zip(ref, leaves, strict=True):
            torch.testing.assert_close(v.grad, w.grad)
        for opt in optimizers:
            opt.step()
        for w, v in zip(ref, leaves, strict=True):
            # BLAS can use a different summation order for the wider FP64 weight derivative.
            step_tol = 0 if dtype == torch.bfloat16 else 1e-14
            torch.testing.assert_close(v, w, atol=step_tol, rtol=step_tol)
        assert is_packed_weight_layout(slab, *leaves)


def test_binding_preserves_398_parameters_and_named_adamw_state():
    torch.manual_seed(123)
    model = _model(36).bfloat16()
    ref = copy.deepcopy(model)
    before = {n: (id(p), p.shape) for n, p in model.named_parameters()}
    assert len(before) == 398
    with patch.object(qa, "_tensor_is_cuda", return_value=True):
        qa.configure_qwen3_offline(model, single_row=False)
        qa.configure_qwen3_offline(model, single_row=False)
    assert {n: (id(p), p.shape) for n, p in model.named_parameters()} == before
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.state_dict().keys() == ref.state_dict().keys()
    for layer in model.model.layers:
        for module, projections in qa._projection_groups(layer):
            slab = qa._live_slab(module, projections)
            assert is_packed_weight_layout(slab, *(p.weight for p in projections))
    optimizers = [AdamWBF16(list(m.named_parameters()), use_triton=False) for m in (ref, model)]
    for skip in (False, True, False):
        for w, v in zip(ref.parameters(), model.parameters(), strict=True):
            w.grad = torch.randn_like(w)
            v.grad = w.grad.clone()
        for opt in optimizers:
            opt.defer_grad_scale(torch.tensor(0.41))
            opt.skip_next_step_if(torch.tensor(skip))
            opt.step()
            opt.settle_step(skip)
        for w, v in zip(ref.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(v, w, atol=0, rtol=0)
            torch.testing.assert_close(optimizers[0].state[w], optimizers[1].state[v], atol=0, rtol=0)
    ref.load_state_dict(model.state_dict(), strict=True)
    assert all(p.is_leaf for p in model.parameters())
    model.float()
    assert not qa._decoder_inputs(model.model)


def test_compiled_stack_dynamic_tokens_live_weights_and_cotangents():
    torch.manual_seed(973)
    backbone = _model().model
    ref = copy.deepcopy(backbone)
    assert qa._bind_qwen3_slabs(backbone)
    with patch.object(torch, "compile", functools.partial(torch.compile, backend="aot_eager")):
        decoder = build_qwen3_decoder_graph(qa._qwen3_layer_pure_forward, cpp_wrapper=False)
    warm_qwen3_decoder_graph(decoder, qa._decoder_inputs(backbone), 17)
    assert all(p.grad is None for p in backbone.parameters())
    backbone._halo_decoder_graph = decoder
    for length in (11, 2, 23, 11):
        ids = torch.randint(0, backbone.config.vocab_size, (1, length))
        target = ref(input_ids=ids, use_cache=False).last_hidden_state
        with patch.object(qa, "_tensor_is_cuda", return_value=True):
            actual = qa._qwen3_model_forward(backbone, input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(actual, target, atol=2e-5, rtol=2e-5)
        grad = torch.randn_like(target)
        grad[:, : length // 2] = 0
        expected = torch.autograd.grad(target, tuple(ref.parameters()), grad)
        got = torch.autograd.grad(actual, tuple(backbone.parameters()), grad)
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
        with torch.no_grad():
            ref.layers[0].mlp.up_proj.weight.add_(0.01)
            backbone.load_state_dict(ref.state_dict())
    assert qa._single_row_decoder(backbone, ids[:, :1]) is None
    assert qa._single_row_decoder(backbone, ids.expand(2, -1)) is None
    with torch.no_grad():
        assert qa._single_row_decoder(backbone, ids) is None
    backbone.layers[0].gradient_checkpointing = True
    assert qa._single_row_decoder(backbone, ids) is None
    backbone.layers[0].gradient_checkpointing = False
    with backbone.layers[0].self_attn.q_proj.register_full_backward_hook(lambda *args: None):
        assert qa._single_row_decoder(backbone, ids) is None
    with patch.object(qa, "_tensor_is_cuda", return_value=True), patch.object(qa, "_single_row_decoder") as stack:
        qa._qwen3_model_forward(backbone, input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        qa._qwen3_model_forward(backbone, input_ids=ids, position_ids=torch.zeros_like(ids), use_cache=False)
        stack.assert_not_called()
    backbone.layers[0].self_attn.k_proj.weight = nn.Parameter(
        torch.randn_like(backbone.layers[0].self_attn.k_proj.weight)
    )
    assert qa._single_row_decoder(backbone, ids) is None


@pytest.mark.parametrize("explicit_activation", [True, False])
def test_varlen_packed_projections_match_independent_causal_rows(explicit_activation):
    torch.manual_seed(125)
    backbone = _model(1).model
    ref = copy.deepcopy(backbone)
    layer = backbone.layers[0]
    if not explicit_activation:
        # Liger's SwiGLU defines the activation in forward and has no act_fn submodule.
        del layer.mlp.act_fn
        assert qa._resolve_qwen3_mlp_combine(layer.mlp) is None
    assert qa._bind_qwen3_slabs(backbone)
    lengths = (3, 1, 7, 2, 5)
    ids = torch.randint(0, backbone.config.vocab_size, (1, sum(lengths)))
    rows = [ref(row, use_cache=False).last_hidden_state for row in ids.split(lengths, dim=1)]
    expected = torch.cat(rows, dim=1)
    x = backbone.embed_tokens(ids)
    positions = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0)
    cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)

    def segmented_sdpa(q, k, v, cu_q, cu_k, max_q, max_k, *, scale, is_causal, sliding_window, deterministic):
        assert cu_q is cu_k is cu and max_q == max_k == max(lengths)
        assert is_causal and sliding_window is None
        assert deterministic == qa.flash_attention_deterministic()
        outputs = []
        for start, end in zip(cu[:-1], cu[1:], strict=True):
            qs, ks, vs = (t[start:end].transpose(0, 1) for t in (q, k, v))
            y = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True, scale=scale)
            outputs.append(y.transpose(0, 1))
        return torch.cat(outputs)

    with (
        patch.object(qa, "_tensor_is_cuda", return_value=True),
        patch.object(qa, "supports_fa3_varlen_attention", return_value=True),
        patch.object(qa, "varlen_flash_attention", side_effect=segmented_sdpa) as attention,
        patch.object(qa, "packed_linear", wraps=packed_linear) as linear,
    ):
        attn, _ = qa._qwen3_attention_forward(
            layer.self_attn,
            layer.input_layernorm(x),
            backbone.rotary_emb(x, positions),
            None,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max(lengths),
            max_length_k=max(lengths),
        )
        hidden = x + attn
        actual = backbone.norm(hidden + qa._qwen3_mlp_forward(layer.mlp, layer.post_attention_layernorm(hidden)))
        attention.assert_called_once()
        assert linear.call_count == 2
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, tuple(backbone.parameters()), grad)
    want = torch.autograd.grad(expected, tuple(ref.parameters()), grad)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)


def test_packing_rejects_aliases_and_detects_a_modified_leaf():
    a, b = (nn.Parameter(torch.ones(3, 5)) for _ in range(2))
    with pytest.raises(ValueError, match="independent"):
        bind_packed_weights(a, a)
    slab = bind_packed_weights(a, b)
    y = packed_linear(torch.randn(2, 5), slab, a, b)
    first_version = a._version
    with torch.no_grad():
        b.add_(1)
    assert a._version == first_version
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()
    with pytest.raises(RuntimeError, match="storage changed"):
        packed_linear(torch.randn(2, 5), slab, a, b.clone())


def test_tile_coverage_and_cached_owners_when_gradients_change():
    for dim in (64, 128, 192, 256, 512):
        for tokens in (1, 257, 4000, 4001, 131073):
            count, width = qwen3_qk_backward_tiles(tokens, dim)
            assert 0 < width <= 16
            assert (count - 1) * width < tokens <= count * width
    device = torch.device("cpu")
    owners = tensor_program_slots((7, 0, 9, 1), 4, device)
    assert owners.tolist() == [0, 0, 2, 2, 2, 3]
    assert tensor_program_slots((7, 0, 9, 1), 4, device).data_ptr() == owners.data_ptr()
    assert tensor_program_slots((1, 9, 0, 7), 4, device).tolist() == [0, 1, 1, 1, 3, 3]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
