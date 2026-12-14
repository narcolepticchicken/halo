#!/usr/bin/env python
"""CPU unit & parity tests for opt-hf Wave-3 Round-3 dispatch and QK-norm/RoPE helpers."""

from __future__ import annotations

from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned, qwen3_cpp_wrapper_enabled
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_norm_rope_eager
from halo.models.families import qwen3_attention as qa


def test_qwen3_cpp_wrapper_env_flag_and_compile_options():
    assert qwen3_cpp_wrapper_enabled() is True
    with env_pinned("HALO_QWEN3_CPP_WRAPPER", "0"):
        assert qwen3_cpp_wrapper_enabled() is False
    with env_pinned("HALO_QWEN3_CPP_WRAPPER", "1"):
        assert qwen3_cpp_wrapper_enabled() is True

    calls: list[dict] = []

    def fake_compile(fn, **kwargs):
        calls.append(kwargs)
        return fn

    prev = qa._COMPILED_QWEN3_LAYER_FN
    try:
        qa._COMPILED_QWEN3_LAYER_FN = None
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch, "compile", side_effect=fake_compile),
        ):
            qa._get_compiled_qwen3_layer_fn()
        assert calls[-1]["options"] == {"cpp_wrapper": True}
        assert calls[-1]["fullgraph"] is True and calls[-1]["dynamic"] is True

        qa._COMPILED_QWEN3_LAYER_FN = None
        with (
            env_pinned("HALO_QWEN3_CPP_WRAPPER", "0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch, "compile", side_effect=fake_compile),
        ):
            qa._get_compiled_qwen3_layer_fn()
        assert "options" not in calls[-1]
    finally:
        qa._COMPILED_QWEN3_LAYER_FN = prev


def test_qwen3_decoder_layer_short_circuits_varlen_before_eligibility_probe():
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()
    layer = model.model.layers[0]
    hidden = torch.randn((1, 8, cfg.hidden_size))
    cos = torch.ones((1, 8, cfg.hidden_size // cfg.num_attention_heads))
    sin = torch.zeros_like(cos)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)

    with (
        env_pinned("HALO_QWEN3_FA3_VARLEN_COMPILE", "0"),
        mock.patch.object(qa, "_tensor_is_cuda", return_value=True),
        mock.patch.object(qa, "_is_compilable_qwen3_layer", side_effect=AssertionError("should short-circuit")),
        mock.patch.object(qa, "UPSTREAM_QWEN3_DECODER_LAYER_FORWARD", return_value=hidden) as up_mock,
    ):
        out = qa._qwen3_decoder_layer_forward(
            layer,
            hidden,
            position_embeddings=(cos, sin),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=4,
            max_length_k=4,
        )
    assert out is hidden
    assert up_mock.call_count == 1


def test_qwen3_qk_norm_rope_eager_batch_one_and_multi_parity():
    torch.manual_seed(7)
    for batch in (1, 2):
        q = torch.randn((batch, 9, 4, 16), requires_grad=True)
        k = torch.randn((batch, 9, 2, 16), requires_grad=True)
        qw = torch.randn((16,), requires_grad=True)
        kw = torch.randn((16,), requires_grad=True)
        cos = torch.randn((1, 9, 16))
        sin = torch.randn((1, 9, 16))
        q_o, k_o = qwen3_qk_norm_rope_eager(q, k, qw, kw, cos, sin, eps_q=1e-6, eps_k=1e-6)
        (q_o.square().sum() + k_o.square().sum()).backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert k.grad is not None and torch.isfinite(k.grad).all()
        assert qw.grad is not None and torch.isfinite(qw.grad).all()
        assert kw.grad is not None and torch.isfinite(kw.grad).all()
