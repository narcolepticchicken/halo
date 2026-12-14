#!/usr/bin/env python
"""CPU parity and unit tests for Inkling 2 Wave-3 R2: row-strided message-gate views, Looped SAC 0.94 adaptive
calibration, factorized relative bias fallback parity, and static conv frozen-weight saved-input guard."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.env import env_pinned
from halo.kernels.block_attention_residual import _as_row_strided
from halo.kernels.short_convolution import static_short_conv
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing_plan import (
    DENSE_ADAPTIVE_FRAG_MIN_FRACTION,
    DENSE_ADAPTIVE_SAC_FRACTION,
    DENSE_BUDGET_FRACTION,
    LoopedSacPlan,
    looped_sac_budget_bytes,
)
from halo.trainers.sft import LoopedSacController
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages


def test_as_row_strided_avoids_copy_on_message_slice_and_copies_when_non_stridable():
    # Contiguous 3D
    c = torch.randn(2, 5, 16)
    v_c, s_c = _as_row_strided(c, 16)
    assert v_c.data_ptr() == c.data_ptr() and s_c == 16

    # B=1 slice from [1, S, 4, H][:, :, 2, :] -> zero copy
    msgs_b1 = torch.randn(1, 7, 4, 16)
    slice_b1 = msgs_b1[:, :, 2, :]
    v_b1, s_b1 = _as_row_strided(slice_b1, 16)
    assert v_b1.data_ptr() == slice_b1.data_ptr() and s_b1 == 64

    # B=2 slice from [2, S, 4, H][:, :, 1, :] -> stride(0) == shape[1] * stride(1), zero copy
    msgs_b2 = torch.randn(2, 7, 4, 16)
    slice_b2 = msgs_b2[:, :, 1, :]
    v_b2, s_b2 = _as_row_strided(slice_b2, 16)
    assert v_b2.data_ptr() == slice_b2.data_ptr() and s_b2 == 64

    # Padded outer batch stride (stride(0) != shape[1] * stride(1)) -> copies cleanly
    sub_b2 = msgs_b2[:, :4, 1, :]
    v_sub, s_sub = _as_row_strided(sub_b2, 16)
    assert v_sub.shape == (8, 16) and s_sub == 16 and v_sub.is_contiguous()


def test_looped_sac_budget_bytes_adaptive_guard_and_controller():
    gib = 1024**3
    cap = 141 * gib

    # Under normal non-torch load (<= 10%), uses 0.94 adaptive budget minus additive frag reserve
    low_non_torch = 2 * gib
    peak = 70 * gib
    reserved = 73 * gib
    expected_frag = max(reserved - peak, int(cap * DENSE_ADAPTIVE_FRAG_MIN_FRACTION))
    expected_adaptive = int(cap * DENSE_ADAPTIVE_SAC_FRACTION) - low_non_torch - expected_frag
    assert looped_sac_budget_bytes(cap, low_non_torch, peak, reserved) == expected_adaptive

    # Override env var honored when within [0.50, 0.96], ignored outside
    with env_pinned("HALO_SAC_DENSE_FRACTION", "0.91"):
        assert looped_sac_budget_bytes(cap, low_non_torch, peak, reserved) == (
            int(cap * 0.91) - low_non_torch - expected_frag
        )
    with env_pinned("HALO_SAC_DENSE_FRACTION", "0.99"):
        assert looped_sac_budget_bytes(cap, low_non_torch, peak, reserved) == expected_adaptive

    # High non-torch load (> 10%) falls back to conservative 0.85 ratio scaling
    high_non_torch = 30 * gib
    expected_conservative = (int(cap * DENSE_BUDGET_FRACTION) - high_non_torch) * peak // reserved
    assert looped_sac_budget_bytes(cap, high_non_torch, peak, reserved) == expected_conservative

    # End-to-end controller verifies adaptive finish_measurement budget and live high-non-torch invalidation
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    layers = [mock.MagicMock(_gradient_checkpointing_func=lambda fn, *a, **kw: fn(*a, **kw)) for _ in range(len(cfg.layer_types))]
    non_torch_val = 2 * gib
    alloc_val = 10 * gib

    class _MockReader:
        def reset_peak(self):
            pass

        def peak(self):
            return alloc_val

        def reserved_peak(self):
            return alloc_val + 2 * gib

        def non_torch(self):
            return non_torch_val

    with (
        mock.patch("halo.models.gradient_checkpointing_plan.plan_layers", return_value=layers),
        mock.patch("halo.trainers.sft.plan_layers", return_value=layers),
        mock.patch("halo.trainers.sft.base_transformers_model", return_value=SimpleNamespace(config=cfg)),
    ):
        ctrl = LoopedSacController(
            mock.MagicMock(), reader=_MockReader(), total_device_bytes=cap, memory_fraction=1.0, cuda_sync=False
        )
    ctrl.before_forward({"input_ids": torch.zeros((1, 8192), dtype=torch.long)})
    ctrl.before_forward({"input_ids": torch.zeros((1, 8192), dtype=torch.long)})
    assert ctrl._measuring is True
    for spec in ctrl.schedule:
        ctrl._recompute_bytes[spec.visit_index] = 1024
        ctrl._forward_inputs[spec.visit_index] = 256
        ctrl._replay_ns[spec.visit_index] = 10_000
    ctrl.after_backward()
    assert ctrl.plan is not None and ctrl.plan.retained_count == len(ctrl.schedule)
    assert ctrl.plan.budget_bytes == looped_sac_budget_bytes(cap, non_torch_val, alloc_val, alloc_val + 2 * gib)

    # Raising non_torch > 10% and setting tight predicted peak invalidates plan
    non_torch_val = 30 * gib
    ctrl.plan = LoopedSacPlan(
        retain_visits=(True,) * len(ctrl.schedule),
        predicted_peak_bytes=120 * gib,
        budget_bytes=ctrl.plan.budget_bytes,
        retained_count=len(ctrl.schedule),
        offload_checkpoint_inputs=False,
    )
    ctrl.before_forward({"input_ids": torch.zeros((1, 8192), dtype=torch.long)})
    assert ctrl.plan is None


def test_factorized_compact_rel_pair_cpu_fallback_and_model_parity():
    apply_inkling2_patches()
    register_inkling2_relative_flex()

    torch.manual_seed(17)
    cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    cfg._attn_implementation = INKLING2_RELATIVE_FLEX
    model = Inkling2LoopForCausalLM(cfg).train()
    excite_messages(model)

    ids = torch.randint(3, cfg.unpadded_vocab_size, (1, 16))
    pos = torch.cat([torch.arange(7), torch.arange(9)]).unsqueeze(0)

    # Eager reference (dense distance logits)
    ref_cfg = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    ref_cfg._attn_implementation = "eager"
    ref_model = Inkling2LoopForCausalLM(ref_cfg).train()
    ref_model.load_state_dict(model.state_dict())

    compiled = torch.compile(torch.nn.attention.flex_attention.flex_attention, dynamic=True, backend="aot_eager")
    with (
        mock.patch.object(torch.nn.attention.flex_attention, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", compiled),
    ):
        # Verify factorized _compact_rel_pair fallback matches explicit compact position_bias on CPU
        q = torch.randn(1, 4, 16, 8, requires_grad=True)
        k = torch.randn(1, 2, 16, 8, requires_grad=True)
        v = torch.randn(1, 2, 16, 8, requires_grad=True)
        rel_states = torch.randn(1, 16, 4, 4, requires_grad=True)
        rel_proj = torch.randn(4, 16, requires_grad=True)
        sinks = torch.randn(1, 4, 16, 1, requires_grad=True)

        q2, k2, v2, rs2, rp2, s2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, rel_states, rel_proj, sinks))
        stub_mod = SimpleNamespace(_compact_rel_pair=(rs2, rp2))
        out_fact, _ = inkling2_relative_flex_attention(
            stub_mod, q2, k2, v2, None, 8**-0.5, sliding_window=None, position_bias=rs2.transpose(1, 2), sinks=s2, position_ids=pos
        )
        assert stub_mod._compact_rel_pair is None

        bias_ref = (rel_states @ rel_proj).transpose(1, 2)
        out_bias, _ = inkling2_relative_flex_attention(
            None, q, k, v, None, 8**-0.5, sliding_window=None, position_bias=bias_ref, sinks=sinks, position_ids=pos
        )
        torch.testing.assert_close(out_fact, out_bias, rtol=1e-6, atol=1e-6)
        g_out = torch.randn_like(out_bias)
        g1 = torch.autograd.grad(out_fact, (q2, k2, v2, rs2, rp2, s2), g_out)
        g2 = torch.autograd.grad(out_bias, (q, k, v, rel_states, rel_proj, sinks), g_out)
        for a, b in zip(g1, g2, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)

        # Full model forward+backward parity (eager vs relative_flex)
        out_ref = ref_model(input_ids=ids, labels=ids, position_ids=pos, use_cache=False)
        out_ref.loss.backward()
        out_flex = model(input_ids=ids, labels=ids, position_ids=pos, use_cache=False, skip_logits=True)
        out_flex.loss.backward()
        torch.testing.assert_close(out_flex.loss, out_ref.loss, rtol=1e-4, atol=1e-5)

    for layer in model.model.layers:
        assert layer.self_attn._compact_rel_pair is None
        assert layer.self_attn.relative_position_bias._compact_rel_target is None


@pytest.mark.parametrize("w_grad", [False, True])
def test_static_short_conv_cpu_parity_frozen_and_trainable(w_grad: bool):
    torch.manual_seed(9)
    x = torch.randn(2, 13, 8, requires_grad=True)
    w = torch.randn(8, 4, requires_grad=w_grad)
    b = torch.randn(8, requires_grad=w_grad)
    pos = torch.cat([torch.arange(6), torch.arange(7)]).unsqueeze(0)
    out = static_short_conv(x, w, b, pos, apply_restart_mask=True)
    loss = out.square().sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert (w.grad is not None) == w_grad
    assert (b.grad is not None) == w_grad
