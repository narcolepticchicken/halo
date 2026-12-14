"""Qwen3 R18 packed Hopper auto-FP8, pre-warmed dense capacities, and FP8 weight cache capture tests."""

from contextlib import ExitStack
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned, qwen3_packed_fp8_linear_enabled
from halo.kernels import fp8_linear as fp8
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r13 import _cpu_graphs, _varlen_backend
from tests.cpu.test_wave4_hf_r15 import _cpu_fp8


def _large_model() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=1024,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=2048,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(config).bfloat16()


def _packed_fp8_cpu_stack(*, capability=(9, 0), graphs: bool = False):
    stack = ExitStack()
    stack.enter_context(_varlen_backend(True))
    if graphs:
        stack.enter_context(_cpu_graphs())
    stack.enter_context(_cpu_fp8())
    stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
    stack.enter_context(patch.object(torch.cuda, "get_device_capability", return_value=capability))
    stack.enter_context(patch.object(qa, "_tensor_is_cuda", return_value=True))
    stack.enter_context(patch.object(qa, "_uses_cuda_graph_kernels", return_value=True))
    stack.enter_context(patch.object(qa, "require_fp8_linear"))
    return stack


def test_packed_fp8_linear_default_and_dense_warm_range(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_PACKED_FP8_LINEAR", raising=False)
    assert qwen3_packed_fp8_linear_enabled()
    with env_pinned("HALO_QWEN3_PACKED_FP8_LINEAR", "0"):
        assert not qwen3_packed_fp8_linear_enabled()
    expected_warm = tuple(range(256, 1665, 128))
    assert expected_warm == cg._DENSE_WARM
    assert cg._DENSE_WARM[-1] < cg._DENSE_CAPACITIES[-1]
    assert cg._DENSE_WARM[-1] >= 1595
    assert fp8._SINGLE_CTA_ROWS == 1024


def test_configure_enables_fp8_only_for_large_packed_sm90_batches(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_FP8_LINEAR", raising=False)
    monkeypatch.delenv("HALO_QWEN3_PACKED_FP8_LINEAR", raising=False)
    monkeypatch.delenv("HALO_QWEN3_PACKED_CUDA_GRAPH", raising=False)

    small = _model(8).bfloat16()
    with _packed_fp8_cpu_stack():
        qa.configure_qwen3_offline(small, batch_size=8)
    assert not small.model._halo_fp8_linear

    single = _large_model()
    with _packed_fp8_cpu_stack(), env_pinned("HALO_QWEN3_CUDA_GRAPH", "0"):
        qa.configure_qwen3_offline(single, batch_size=1)
    assert not single.model._halo_fp8_linear

    packed = _large_model()
    with _packed_fp8_cpu_stack(), patch.object(qa, "FP8WeightCache", wraps=fp8.FP8WeightCache) as cache_cls:
        qa.configure_qwen3_offline(packed, batch_size=8)
    assert packed.model._halo_fp8_linear
    assert packed.model._halo_cuda_graph_decoder is None
    cache_cls.assert_called_once()
    assert not cache_cls.call_args.kwargs["capture"]

    off_explicit = _large_model()
    with _packed_fp8_cpu_stack(), env_pinned("HALO_QWEN3_FP8_LINEAR", "0"):
        qa.configure_qwen3_offline(off_explicit, batch_size=8)
    assert not off_explicit.model._halo_fp8_linear

    off_packed = _large_model()
    with _packed_fp8_cpu_stack(), env_pinned("HALO_QWEN3_PACKED_FP8_LINEAR", "0"):
        qa.configure_qwen3_offline(off_packed, batch_size=8)
    assert not off_packed.model._halo_fp8_linear

    non_hopper = _large_model()
    with _packed_fp8_cpu_stack(capability=(8, 0)):
        qa.configure_qwen3_offline(non_hopper, batch_size=8)
    assert not non_hopper.model._halo_fp8_linear
