"""Regression checks for R14 dense capacity cap and packed graph opt-in default."""

from unittest.mock import patch

from halo.env import env_pinned, qwen3_packed_cuda_graph_enabled
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r13 import _varlen_backend


def test_dense_graph_cache_covers_all_capacities():
    assert len(cg._DENSE_CAPACITIES) <= cg._MAX_DENSE_GRAPHS


def test_packed_cuda_graph_defaults_off_and_restores_eager_packed_loop(monkeypatch):
    monkeypatch.delenv("HALO_QWEN3_PACKED_CUDA_GRAPH", raising=False)
    assert not qwen3_packed_cuda_graph_enabled()

    model = _model().bfloat16()
    with (
        _varlen_backend(True),
        patch.object(qa, "warm_qwen3_eager_layer") as warm_eager,
    ):
        qa.configure_qwen3_offline(model, single_row=False)
        assert model.model._halo_cuda_graph_decoder is None
        warm_eager.assert_not_called()

    model_on = _model().bfloat16()
    with (
        _varlen_backend(True),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"),
        patch.object(qa, "warm_qwen3_eager_layer") as warm_eager,
    ):
        qa.configure_qwen3_offline(model_on, single_row=False)
        assert model_on.model._halo_cuda_graph_decoder is not None
        assert model_on.model._halo_cuda_graph_decoder.packed
        warm_eager.assert_called_once()
