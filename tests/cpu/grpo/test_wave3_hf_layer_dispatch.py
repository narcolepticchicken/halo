"""Packed Qwen3 reuses one dynamic layer graph at every decoder depth."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned
from halo.models.families import qwen3_attention as qa
from tests.cpu.grpo.test_wave3_hf_r4 import _model


@pytest.mark.parametrize("direct", ["1", "0"], ids=["direct", "model_loop"])
def test_packed_decoder_warms_one_layer_and_reuses_it_at_every_depth(direct):
    torch.manual_seed(37)
    qa.apply_qwen3_patches()
    model = _model(36).bfloat16()
    backbone = model.model
    graph_widths = []
    calls = 0
    compile_fn = torch.compile

    def backend(graph, _inputs):
        graph_widths.append(sum(node.target is F.linear for node in graph.graph.nodes))

        def run(*args):
            nonlocal calls
            calls += 1
            return graph(*args)

        return run

    def compile_layer(fn, **kwargs):
        assert fn is qa._qwen3_layer_pure_forward
        assert kwargs["dynamic"] and kwargs["fullgraph"]
        return compile_fn(fn, backend=backend, **kwargs)

    with (
        env_pinned("HALO_QWEN3_COMPILED_DECODER", direct),
        env_pinned("HALO_QWEN3_CPP_WRAPPER", "0"),
        patch.object(qa, "_COMPILED_QWEN3_LAYER_FN", None),
        patch.object(qa, "_tensor_is_cuda", return_value=True),
        patch.object(qa, "_cuda_available_bytes", return_value=(64 << 30, 80 << 30)),
        patch.object(torch.cuda, "mem_get_info", return_value=(64 << 30, 80 << 30)),
        patch.object(torch, "compile", side_effect=compile_layer),
    ):
        qa.configure_qwen3_offline(model, single_row=True)
        assert calls == 1
        assert all(p.grad is None for p in model.parameters())
        for length in (11, 23):
            calls = 0
            ids = torch.randint(0, model.config.vocab_size, (1, length))
            output = backbone(input_ids=ids, use_cache=False).last_hidden_state
            assert calls == len(backbone.layers)
            assert graph_widths == [4]
            grads = torch.autograd.grad(output, tuple(backbone.parameters()), torch.randn_like(output))
            assert all(torch.isfinite(g).all() for g in grads)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
