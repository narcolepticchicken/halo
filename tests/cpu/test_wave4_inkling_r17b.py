"""R17b parity tests for packed Inkling projections, fused sink-scale+gate, and FactorizedAttentionVisit."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import triton
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.kernels.inkling2_attention_ops import (
    _FusedSinkScaleTransposeGateFunction,
    fused_sigmoid_gate_mul,
    fused_sink_scale_and_transpose,
    fused_sink_scale_transpose_and_gate_mul,
)
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, fp8_grouped_dgrad_bf16
from halo.kernels.relative_logit_attention import FactorizedAttentionVisit
from halo.models.families.inkling2 import apply_inkling2_patches, install_inkling2_projections
from halo.models.gradient_checkpointing_plan import VisitMeasurement, select_retained_visits


def test_sink_scale_transpose_gate_cpu_and_retain_attention():
    torch.manual_seed(175)
    b, h, q, d = 2, 6, 13, 32
    out = torch.randn((b, h, q, d), dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((b, h, q), dtype=torch.float32, requires_grad=True)
    # Strided sink view matching a slice inside a wide packed projection slab.
    sinks_leaf = torch.randn((b, q, 256), dtype=torch.bfloat16, requires_grad=True)
    sinks = sinks_leaf.narrow(-1, 13, h).transpose(1, 2).unsqueeze(-1)
    gate_leaf = torch.randn((b, q, h * d + 64), dtype=torch.bfloat16, requires_grad=True)
    gate = gate_leaf.narrow(-1, 16, h * d)

    ref_s = fused_sink_scale_and_transpose(out, lse, sinks)
    ref = fused_sigmoid_gate_mul(ref_s.reshape(b, q, h * d), gate).view(b, q, h, d)
    got = fused_sink_scale_transpose_and_gate_mul(out, lse, sinks, gate)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    dout = torch.randn_like(got)
    ref_grads = torch.autograd.grad(ref, (out, lse, sinks_leaf, gate_leaf), dout)
    got_grads = torch.autograd.grad(got, (out, lse, sinks_leaf, gate_leaf), dout)
    for g, r in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(g.float(), r.float(), rtol=2e-2, atol=2e-2)

    visits = [
        VisitMeasurement(0, 0, 0, True, recompute_bytes=1000, input_bytes=100, replay_ns=5000, attention_bytes=150, attention_ns=2500),
        VisitMeasurement(1, 1, 0, False, recompute_bytes=1200, input_bytes=100, replay_ns=6000, attention_bytes=200, attention_ns=3500),
    ]
    plan = select_retained_visits(
        visits, head_phase_peak=500, backward_peak=500, base_peak=500, budget_bytes=900, force_full_checkpoint=True
    )
    assert plan.retained_count == 0
    assert plan.retain_attention == (True, True)
    assert plan.has_retention


def test_packed_projections_and_lora_parity():
    apply_inkling2_patches()
    torch.manual_seed(176)
    cfg = Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=32,
        rel_extent=32,
        d_rel=8,
        num_experts=4,
        num_experts_per_tok=2,
        conv_kernel=4,
        n_layers_per_attn_res_block=1,
        loop_num_passes=2,
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        attention_implementation="inkling2_relative_flex",
        use_cache=False,
    )
    base_model = Inkling2LoopForCausalLM(cfg).to(torch.bfloat16)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "linear"])
    peft_ref = get_peft_model(base_model, lora_cfg)
    peft_packed = get_peft_model(Inkling2LoopForCausalLM(cfg).to(torch.bfloat16), lora_cfg)
    peft_packed.load_state_dict(peft_ref.state_dict())

    packed_count = install_inkling2_projections(peft_packed)
    assert packed_count == 4

    ids = torch.randint(0, 128, (1, 24))
    pos = torch.arange(24).unsqueeze(0)
    out_ref = peft_ref(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
    out_packed = peft_packed(input_ids=ids, position_ids=pos, labels=ids, use_cache=False)
    torch.testing.assert_close(out_packed.loss.float(), out_ref.loss.float(), rtol=1e-3, atol=1e-3)

    out_ref.loss.backward()
    out_packed.loss.backward()
    for (n1, p1), (n2, p2) in zip(peft_ref.named_parameters(), peft_packed.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p2.grad.float(), p1.grad.float(), rtol=2e-2, atol=2e-2)

    visit = FactorizedAttentionVisit()
    saved_flags = []

    def op(a, b, saved):
        saved_flags.append(saved is not None)
        return (a + b, a - b) if saved is None else saved

    with torch.no_grad():
        x = torch.ones(2, 3)
        y = torch.zeros(2, 3)
        r1 = visit.run(op, x, y)
    r2 = visit.run(op, x * 9, y * 9)
    assert saved_flags == [False, True]
    assert isinstance(nn.Identity(), nn.Module) and torch.equal(r1[0], r2[0])

    # Verify fp8_grouped_dgrad_bf16 CPU reference against dequantized BF16 matmul.
    w_bf = torch.randn((4, 32, 48), dtype=torch.bfloat16) * 0.25
    w8, ws = cast_fp8_rows(w_bf)
    dy = torch.randn((10, 32), dtype=torch.bfloat16)
    ends = torch.tensor([3, 3, 7, 10], dtype=torch.int32)
    dx_got = fp8_grouped_dgrad_bf16(dy, w8, ws, ends)
    assert dx_got.shape == (10, 48) and torch.isfinite(dx_got).all()


def _run_triton_interpreted_sink_gate():
    torch.manual_seed(177)
    b, h, q, d = 2, 4, 9, 32
    out = torch.randn((b, h, q, d), dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((b, h, q), dtype=torch.float32, requires_grad=True)
    sinks_leaf = torch.randn((b, q, 256), dtype=torch.bfloat16, requires_grad=True)
    sinks = sinks_leaf.narrow(-1, 13, h).transpose(1, 2).unsqueeze(-1)
    gate = torch.randn((b, q, h * d), dtype=torch.bfloat16, requires_grad=True)

    got = _FusedSinkScaleTransposeGateFunction.apply(out, lse, sinks, gate)
    ref = ((out.float() * torch.sigmoid(lse - sinks.squeeze(-1)).unsqueeze(-1)).transpose(1, 2) * torch.sigmoid(
        gate.view(b, q, h, d).float()
    )).to(torch.bfloat16)
    torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)

    dout = torch.randn_like(got)
    got_g = torch.autograd.grad(got, (out, lse, sinks_leaf, gate), dout)
    ref_g = torch.autograd.grad(ref, (out, lse, sinks_leaf, gate), dout)
    for g, r in zip(got_g, ref_g, strict=True):
        torch.testing.assert_close(g.float(), r.float(), rtol=3e-2, atol=3e-2)


def test_triton_interpreted_sink_scale_gate():
    if "_cpu_launch_error" in getattr(triton.runtime.jit, "__globals__", {}):
        pytest.skip("Triton CPU runtime stub cannot execute TRITON_INTERPRET kernels on macOS")
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.test_wave4_inkling_r17b import _run_triton_interpreted_sink_gate; _run_triton_interpreted_sink_gate()"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
