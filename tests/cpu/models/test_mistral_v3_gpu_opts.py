#!/usr/bin/env python
"""CPU parity and fallback tests for Ministral 3 / Mistral 4 GPU v3 optimizations."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Ministral3Config, Ministral3ForCausalLM, Mistral3Config, Mistral3ForConditionalGeneration

from halo.env import env_pinned
from halo.kernels.fused_lora import extract_fused_lora_params, fused_lora_linear, fused_lora_linear_multi
from halo.kernels.head_logprobs import VOCAB_TILE, _vocab_tile_size
from halo.models.families.mistral_attention import (
    _SingleDocBackboneModule,
    _SingleDocGraphRunner,
    apply_ministral3_liger_fusions,
    apply_mistral_attention_patches,
)
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.packed_forward import build_packed_rows

_SEED = 42
_STEPPED_ROPE = {
    "rope_type": "yarn",
    "type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}


class _ScorerHost(LogprobScoringMixin):
    temperature = 1.0


def _tiny_ministral3_config(num_layers: int = 2) -> Ministral3Config:
    cfg = Ministral3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        rope_parameters=dict(_STEPPED_ROPE),
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


@pytest.mark.parametrize("shape", [(1, 7, 32), (2, 7, 32)], ids=["single_doc_3d", "multi_row_3d"])
def test_fused_lora_linear_multi_exact_autograd_and_step_refresh(shape: tuple[int, int, int]):
    torch.manual_seed(_SEED)
    base = nn.ModuleList([nn.Linear(32, 48, bias=False), nn.Linear(32, 16, bias=False), nn.Linear(32, 24, bias=False)])
    wrapped = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=16, target_modules=["0", "1", "2"]),
    )
    mods = [wrapped.base_model.model[0], wrapped.base_model.model[1], wrapped.base_model.model[2]]
    with torch.no_grad():
        for i, m in enumerate(mods):
            m.lora_B["default"].weight.normal_(0.0, 0.1 * (i + 1))

    x_raw = torch.randn(shape, dtype=torch.float32)
    grad_outs = [torch.randn(*shape[:-1], m.base_layer.weight.shape[0], dtype=torch.float32) for m in mods]

    # Reference via separate fused_lora_linear calls.
    x_ref = x_raw.clone().detach().requires_grad_(True)
    wrapped.zero_grad(set_to_none=True)
    y_ref = [fused_lora_linear(m, x_ref) for m in mods]
    sum((y * g).sum() for y, g in zip(y_ref, grad_outs, strict=True)).backward()
    dx_ref = x_ref.grad.detach().clone()
    da_ref = [m.lora_A["default"].weight.grad.detach().clone() for m in mods]
    db_ref = [m.lora_B["default"].weight.grad.detach().clone() for m in mods]

    # Fused multi projection.
    x_multi = x_raw.clone().detach().requires_grad_(True)
    wrapped.zero_grad(set_to_none=True)
    y_multi = fused_lora_linear_multi(mods, x_multi)
    sum((y * g).sum() for y, g in zip(y_multi, grad_outs, strict=True)).backward()

    for y_m, y_r in zip(y_multi, y_ref, strict=True):
        torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_multi.grad, dx_ref, atol=1e-5, rtol=1e-5)
    for m, ga_r, gb_r in zip(mods, da_ref, db_ref, strict=True):
        torch.testing.assert_close(m.lora_A["default"].weight.grad, ga_r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(m.lora_B["default"].weight.grad, gb_r, atol=1e-5, rtol=1e-5)

    # Simulate in-place optimizer step on lora_A and verify cache refreshes trainable A rows cleanly.
    with torch.no_grad():
        for m in mods:
            m.lora_A["default"].weight.add_(0.25)
    with torch.no_grad():
        y_after_ref = [fused_lora_linear(m, x_raw) for m in mods]
        y_after_multi = fused_lora_linear_multi(mods, x_raw)
    for y_m, y_r in zip(y_after_multi, y_after_ref, strict=True):
        torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

    # Fallback when one module has an active hook or adapter disabled.
    with wrapped.disable_adapter():
        assert extract_fused_lora_params(mods[0], x_raw) is None
        y_dis = fused_lora_linear_multi(mods, x_raw)
        for m, y_d in zip(mods, y_dis, strict=True):
            torch.testing.assert_close(y_d, m(x_raw))


@pytest.mark.parametrize("composite", [False, True], ids=["causal_lm", "composite_vlm"])
def test_single_doc_backbone_wrapper_excludes_outer_head_params(composite: bool):
    torch.manual_seed(_SEED)
    cfg = _tiny_ministral3_config(num_layers=2)
    if composite:
        vlm_cfg = Mistral3Config(text_config=cfg)
        vlm_cfg._attn_implementation = "sdpa"
        base = Mistral3ForConditionalGeneration(vlm_cfg)
        target = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    else:
        base = Ministral3ForCausalLM(cfg)
        target = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    peft_model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=target))
    backbone = backbone_with_layers(base_transformers_model(peft_model))
    wrapper = _SingleDocBackboneModule(peft_model, backbone)
    assert set(wrapper.parameters()) == set(backbone.parameters())

    hs_backbone = hidden_state_backbone(peft_model)
    runner = _SingleDocGraphRunner(peft_model, hs_backbone)
    assert len(runner.adapter_mods) > 0
    assert all(isinstance(m.disable_adapters, bool) for m in runner.adapter_mods)
    assert not any(m.disable_adapters or bool(getattr(m, "merged", False)) for m in runner.adapter_mods)
    assert decoder_layers(backbone_with_layers(hs_backbone)) is not None

    apply_ministral3_liger_fusions(rms_norm=True, swiglu=True)
    apply_mistral_attention_patches()
    ids = torch.randint(3, 120, (1, 16))
    pos = torch.arange(16).unsqueeze(0)
    out = wrapper(ids, pos)
    assert out.shape == (1, 16, cfg.hidden_size)


def test_vocab_tile_size_scales_for_small_batches():
    assert _vocab_tile_size(256, 131072) == 131072
    assert _vocab_tile_size(8192, 131072) == VOCAB_TILE
    assert _vocab_tile_size(4096, 131072) == VOCAB_TILE


def test_build_packed_rows_single_row_and_end_to_end_b1_parity():
    apply_ministral3_liger_fusions(rms_norm=True, swiglu=True)
    apply_mistral_attention_patches()
    torch.manual_seed(_SEED)
    base = Ministral3ForCausalLM(_tiny_ministral3_config(num_layers=2))
    model = get_peft_model(
        base,
        LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
    model.float().train()

    ids = torch.randint(3, 120, (1, 18))
    mask = torch.ones_like(ids)
    mask[0, :4] = 0
    keep = 8
    rows = build_packed_rows(ids, [(4, 18)], [keep], SegmentMarkers(seq_idx=False, cu_seq_lens=True))
    assert rows.kwargs == {}

    scorer = _ScorerHost()
    model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MISTRAL_FUSED_LORA", "0"):
        ref_logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, 1, False)
        ref_logps.sum().backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    with env_pinned("HALO_MISTRAL_FUSED_LORA", "1"):
        got_logps, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, 1, False)
        got_logps.sum().backward()
    got_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    torch.testing.assert_close(got_logps, ref_logps, atol=1e-5, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
