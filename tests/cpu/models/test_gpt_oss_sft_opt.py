"""GPT-OSS SFT against Transformers across a sliding window and an EP2 shard boundary."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM, GptOssMLP, load_balancing_loss_func

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels import linear_cross_entropy
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.moe_segmented_bias import fused_gptoss_biased_glu, moe_segmented_bias_add
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.families import gpt_oss
from halo.models.families.gpt_oss import UPSTREAM_CAUSAL_LM_FORWARD, _gpt_oss_causal_lm_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.models.moe.expert_layout import to_hub_expert_tensors
from halo.trainers.grpo.rollout.weight_push import _direct_wire_layer
from tests.common.ep_stubs import stubbed_rank_ep_layer


@pytest.fixture
def config():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        yield GptOssConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_local_experts=8,
            num_experts_per_tok=4,
            num_hidden_layers=2,
            sliding_window=128,
            router_aux_loss_coef=0.001,
            attn_implementation="eager",
            experts_implementation="eager",
        )


@pytest.mark.parametrize("policy", [SinksPolicy.NEUTRALIZED, SinksPolicy.LIVE, SinksPolicy.TRAINABLE])
def test_compacted_loss_across_sliding_and_full_attention(config, policy):
    stock = GptOssForCausalLM(config)
    model = copy.deepcopy(stock)
    apply_sinks_policy(model, model.config, policy=policy, attn_implementation="eager")
    for layer in stock.model.layers:
        sinks = layer.self_attn.sinks
        sinks.requires_grad_(policy is SinksPolicy.TRAINABLE)
        if policy is SinksPolicy.NEUTRALIZED:
            sinks.fill_(torch.finfo(sinks.dtype).min)

    ids = torch.randint(config.vocab_size, (2, config.sliding_window + 3))
    mask = torch.ones_like(ids)
    mask[1, -4:] = 0
    labels = ids.clone()
    labels[:, :5] = LABEL_IGNORE_INDEX
    labels[:, 8:17] = LABEL_IGNORE_INDEX
    labels[mask == 0] = LABEL_IGNORE_INDEX
    active = (labels[:, 1:].flatten() != LABEL_IGNORE_INDEX).nonzero(as_tuple=True)[0]
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": labels,
        "output_router_logits": True,
        "output_attentions": True,
        "use_cache": False,
    }
    expected = UPSTREAM_CAUSAL_LM_FORWARD(stock, **batch)
    actual = _gpt_oss_causal_lm_forward(
        model, **batch, skip_logits=True, return_token_accuracy=True, _active_token_indices=active
    )
    sliding, full = actual.attentions
    assert (sliding[0, :, -1, 0] == 0).all() and (full[0, :, -1, 0] > 0).all()
    assert bool((sliding[0, :, 0, 0] == 1).all()) == (policy is SinksPolicy.NEUTRALIZED)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    assert actual.logits is None
    predictions = expected.logits[:, :-1].argmax(-1).flatten()[active]
    torch.testing.assert_close(actual.token_accuracy, (predictions == labels[:, 1:].flatten()[active]).float().mean())
    torch.testing.assert_close(actual.aux_loss, expected.aux_loss)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    torch.testing.assert_close(
        {name: p.grad for name, p in model.named_parameters()},
        {name: p.grad for name, p in stock.named_parameters()},
        atol=2e-7,
        rtol=1e-5,
    )


def test_masked_router_loss_crosses_layer_groups(config, monkeypatch):
    rows, experts = 12, config.num_local_experts
    monkeypatch.setattr(gpt_oss, "_ROUTER_AUX_ELEMENTS", rows * experts * 2)
    mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    logits = tuple(torch.randn(rows, experts, requires_grad=True) for _ in range(5))
    ref = load_balancing_loss_func(logits, experts, config.num_experts_per_tok, mask)
    actual = gpt_oss._vectorized_load_balancing_loss(logits, experts, config.num_experts_per_tok, mask)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(ref, logits))


def test_frozen_liger_head_only_differentiates_hidden(config, monkeypatch):
    def kernel(x, weight, targets, bias, **kwargs):
        logits = F.linear(x, weight, bias)
        loss = F.cross_entropy(logits, targets, reduction=kwargs["reduction"], ignore_index=kwargs["ignore_index"])
        return SimpleNamespace(loss=loss, predicted_tokens=logits.argmax(-1))

    monkeypatch.setattr(linear_cross_entropy, "liger_fused_linear_cross_entropy", kernel)
    head = torch.nn.Linear(config.hidden_size, config.vocab_size)
    hidden = torch.randn(7, config.hidden_size, requires_grad=True)
    targets = torch.randint(config.vocab_size, (7,))
    loss, preds = gpt_oss.fused_head_ce_sum(head, IDENTITY_HEAD_TRANSFORM, hidden, targets, frozen_head=True)
    logits = head(hidden)
    ref = F.cross_entropy(logits, targets, reduction="sum")
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(preds, logits.argmax(-1))
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.autograd.grad(ref, hidden)[0])
    assert head.weight.grad is None and head.bias.grad is None


def test_grouped_ep2_matches_interleaved_experts_and_wire_banks(config):
    config.swiglu_limit = 1.0
    block = GptOssMLP(config)
    for parameter in block.experts.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    layer = stubbed_rank_ep_layer(EPGptOssMoELayer, block, world_size=2, ep_size=2, rank=1, grouped=True)
    assert _direct_wire_layer(layer)
    params = dict(layer.expert_named_params())
    assert set(params) == {
        "gate_proj_gmm",
        "up_proj_gmm",
        "down_proj",
        "gate_proj_gmm_bias",
        "up_proj_gmm_bias",
        "down_proj_bias",
    }
    state = layer.state_dict()
    assert set(state) == set(params) | {"router.weight", "router.bias"}
    layout = layer.FAMILY.expert_layout
    wire = to_hub_expert_tensors(layout, {name: state[name] for name in params}, device="cpu")
    reference = {f"experts.{name}": p for name, p in block.experts.named_parameters()}
    first = config.num_local_experts // 2
    torch.testing.assert_close(wire, {key: p[first:] for key, p in reference.items()}, atol=0, rtol=0)

    counts = torch.tensor([65, 0, 1, 33])
    offs = counts.cumsum(0, dtype=torch.int32)
    experts = torch.arange(first, config.num_local_experts).repeat_interleave(counts)[:, None]
    x = torch.randn(len(experts), config.hidden_size, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    expected = block.experts(ref_x, experts, torch.ones_like(experts, dtype=x.dtype))
    gated = fused_gptoss_biased_glu(
        grouped_mm(x, layer.gate_proj_gmm, offs=offs),
        grouped_mm(x, layer.up_proj_gmm, offs=offs),
        layer.gate_proj_gmm_bias,
        layer.up_proj_gmm_bias,
        offs,
        config.swiglu_alpha,
        config.swiglu_limit,
    )
    actual = moe_segmented_bias_add(grouped_mm(gated, layer.down_proj, offs=offs), layer.down_proj_bias, offs)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, ref_x.grad)
    grads = to_hub_expert_tensors(layout, {name: p.grad for name, p in params.items()}, device="cpu")
    torch.testing.assert_close(grads, {key: p.grad[first:] for key, p in reference.items()})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
