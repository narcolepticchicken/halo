"""GPT-OSS EP expert gradients, projection selection and shifted SFT targets."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.moe_segmented_bias import fused_gptoss_biased_glu, moe_segmented_bias_add
from halo.models.families.gpt_oss import _gpt_oss_causal_lm_forward
from tests.common.grouped_gemm_layers import gemm_layer
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.repo import probe_findings


def test_ep2_replay_preserves_the_six_banks_and_input_gradient():
    _check_ep2_replay(triton=False)


def test_grouped_expert_ffn_in_triton_interpreter():
    pytest.importorskip("triton._C.libtriton", reason="The Triton interpreter needs the native runtime")
    marker = "EXPERT_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_gpt_oss_sft_replay import _check_ep2_replay
_check_ep2_replay(triton=True)
print({marker!r})
"""
    assert probe_findings(probe, marker) == []


def _check_ep2_replay(triton):
    layer = gemm_layer("gpt_oss", "ep2", "defaults")
    offs = torch.tensor([0, 13, 13, 79], dtype=torch.int32)
    eids = torch.arange(4).repeat_interleave(torch.tensor([0, 13, 0, 66]))
    x = torch.randn(79, layer.hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    params = dict(layer.expert_named_params())
    assert len(params) == 6
    inputs = (x, *params.values())
    grad = torch.randn_like(x)

    def project(replay):
        if replay and triton:
            return layer._grouped_expert_ffn(x, offs, eids, x.dtype)
        gate = grouped_mm(x, layer.gate_proj_gmm, offs=offs)
        up = grouped_mm(x, layer.up_proj_gmm, offs=offs)
        args = (gate, up, layer.gate_proj_gmm_bias, layer.up_proj_gmm_bias, offs)
        if replay:
            return layer._glu_down(*args, x.dtype)
        glu = fused_gptoss_biased_glu(*args, layer._gptoss_glu.alpha, layer._gptoss_glu.limit)
        down = grouped_mm(glu, layer.down_proj, offs=offs)
        return moe_segmented_bias_add(down, layer.down_proj_bias, offs)

    def run(replay):
        saved = {}

        def pack(t):
            storage = t.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return t.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = project(replay)
        return (out, *torch.autograd.grad(out, inputs, grad)), sum(saved.values())

    with patch.object(torch.Tensor, "is_cuda", property(lambda self: triton)):
        expected, old_bytes = run(False)
        actual, new_bytes = run(True)
    assert old_bytes - new_bytes == x.shape[0] * layer.down_proj.shape[1] * x.element_size()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("layout", "variant"),
    [("ep1", "defaults"), ("ep4_etp2", "defaults"), ("ep2", "expert_lora"), ("ep2", "mxfp8"), ("ep2", "fp32_experts")],
)
def test_other_expert_layouts_keep_their_down_projection(layout, variant):
    layer = gemm_layer("gpt_oss", layout, variant)
    gate_attr, up_attr = layer._deinterleaved_gate_up_attrs()
    gb = getattr(layer, f"{gate_attr}_bias")
    ub = getattr(layer, f"{up_attr}_bias")
    gate, up = (torch.randn(gb.shape, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    offs = torch.arange(1, layer.experts_per_rank + 1, dtype=torch.int32)
    with patch.object(layer, "_expert_proj", wraps=layer._expert_proj) as projection:
        out = layer._glu_down(gate, up, gb, ub, offs, torch.bfloat16)
    projection.assert_called_once()
    assert projection.call_args.args[1] == "down_proj"
    assert out.shape == (layer.experts_per_rank, layer.hidden_dim)
    assert all(g.isfinite().all() for g in torch.autograd.grad(out.sum(), (gate, up)))


@pytest.mark.parametrize("mode", ["precomputed", "implicit", "shifted", "singleton"])
def test_compaction_skips_the_last_hidden_row_per_sequence(mode):
    torch.manual_seed(51)
    model = GptOssForCausalLM(GptOssConfig(**TINY_GPTOSS_CONFIG))
    length = 1 if mode == "singleton" else 6
    hidden = torch.randn(3, length, model.config.hidden_size, requires_grad=True)
    labels = torch.randint(model.config.vocab_size, (3, length))
    labels[1, :] = LABEL_IGNORE_INDEX
    labels[2, 2:-1] = LABEL_IGNORE_INDEX
    shifted = mode == "shifted"
    targets = labels if shifted else labels[:, 1:]
    active = targets.flatten().ne(LABEL_IGNORE_INDEX).nonzero(as_tuple=True)[0]
    states = hidden if shifted else hidden[:, :-1]
    rows = states.reshape(-1, hidden.size(-1)).index_select(0, active)
    logits = model.lm_head(rows)
    ref = F.cross_entropy(logits, targets.flatten()[active], reduction="sum") / max(active.numel(), 1)
    backbone = SimpleNamespace(
        last_hidden_state=hidden, cache=None, hidden_states=None, attentions=None, router_logits=None
    )
    with patch.object(model.model, "forward", return_value=backbone):
        result = _gpt_oss_causal_lm_forward(
            model,
            labels=labels,
            skip_logits=True,
            output_router_logits=False,
            shift_labels=targets if shifted else None,
            _active_token_indices=active if mode == "precomputed" else None,
        )
    params = (hidden, model.lm_head.weight)
    torch.testing.assert_close(result.loss, ref, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(result.loss, params), torch.autograd.grad(ref, params), atol=0, rtol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
