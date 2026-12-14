#!/usr/bin/env python
"""CPU parity and regression tests for Inkling 2 Wave-3 R1 kernels and retention fixes."""

from __future__ import annotations

import math

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.block_attention_residual import (
    block_attention_residual,
    message_gate_mix,
    message_gate_pre_norm,
)
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.relative_logit_attention import compute_first_keys
from halo.kernels.short_convolution import dynamic_short_conv, static_short_conv
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing_plan import looped_sac_allows_retention, preflight_looped_sac
from tests.cpu.models.test_inkling_batched_flex import _fake_48_visit_config


@pytest.mark.parametrize(("need_a", "need_b"), [(True, False), (False, True), (True, True)])
def test_grouped_mm_keep_only_needed_operands(need_a: bool, need_b: bool):
    torch.manual_seed(0)
    a = torch.randn(6, 16, dtype=torch.bfloat16, requires_grad=need_a)
    b = torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=need_b)
    offs = torch.tensor([2, 6], dtype=torch.int64)
    out = grouped_mm(a, b, offs=offs)
    saved_a, saved_b, ends = out.grad_fn.saved_tensors
    assert (saved_a is not None) == need_b
    assert (saved_b is not None) == need_a
    assert ends.dtype == torch.int32
    needed = [x for x in (a, b) if x.requires_grad]
    got = torch.autograd.grad(out.sum(), needed)
    slices = []
    start = 0
    for idx, end in enumerate(offs.tolist()):
        slices.append(a[start:end] @ b[idx])
        start = end
    ref_out = torch.cat(slices, dim=0)
    expected = torch.autograd.grad(ref_out.sum(), needed)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize("m_prev", [0, 1, 5])
@pytest.mark.parametrize("n_queries", [1, 4])
def test_block_attention_residual_and_message_gate_cpu_parity(m_prev: int, n_queries: int):
    apply_inkling2_patches()
    torch.manual_seed(10 + m_prev * 7 + n_queries)
    b, s, h = 2, 11, 32
    blocks = torch.randn(b, s, m_prev, h, dtype=torch.float32, requires_grad=True)
    partial = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    q = torch.randn(n_queries, h, dtype=torch.float32, requires_grad=True)
    got = block_attention_residual(blocks, partial, q, eps=1e-6)

    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normed = torch.nn.functional.rms_norm(stacked, (h,), eps=1e-6)
    w = (normed @ q.T * (h**-0.5)).softmax(dim=-2)
    ref = w.transpose(-1, -2) @ normed
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)

    cotangent = torch.randn_like(got)
    got_grads = torch.autograd.grad(got, (blocks, partial, q), cotangent, allow_unused=True)
    ref_grads = torch.autograd.grad(ref, (blocks, partial, q), cotangent, allow_unused=True)
    for g, r in zip(got_grads, ref_grads, strict=True):
        if g is None or r is None:
            assert g is r
        else:
            torch.testing.assert_close(g, r, rtol=1e-5, atol=1e-6)

    msg = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    pre = message_gate_pre_norm(partial, msg, 1e-6, torch.bfloat16)
    ref_pre = torch.cat(
        [
            torch.nn.functional.rms_norm(partial, (h,), eps=1e-6),
            torch.nn.functional.rms_norm(msg, (h,), eps=1e-6),
        ],
        dim=-1,
    ).to(torch.bfloat16)
    torch.testing.assert_close(pre, ref_pre, rtol=0, atol=0)

    fg = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    mg = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    mixed = message_gate_mix(partial, msg, fg, mg)
    ref_mix = (1.0 - torch.tanh(fg)) * partial + torch.tanh(mg) * msg
    torch.testing.assert_close(mixed, ref_mix, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("use_restart", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_short_convolutions_cpu_match_upstream_exact(use_restart: bool, use_mask: bool):
    torch.manual_seed(99)
    b, s, h, k_sz, n_heads = 1, 17, 24, 4, 3
    x = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    w_s = torch.randn(h, k_sz, dtype=torch.float32, requires_grad=True)
    bias_s = torch.randn(h, dtype=torch.float32, requires_grad=True)
    pos = torch.cat([torch.arange(7), torch.arange(10)]).unsqueeze(0) if use_restart else torch.arange(s).unsqueeze(0)
    mask = torch.ones((b, s), dtype=torch.bool) if use_mask else None
    if use_mask:
        mask[0, 3] = False
        mask[0, -1] = False

    got_s = static_short_conv(x, w_s, bias_s, pos, mask, apply_restart_mask=use_restart)
    # Upstream eager equivalence
    conv = inkling2_modeling.Inkling2ShortConvolution(h, k_sz, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        conv.conv1d.weight.copy_(w_s.unsqueeze(1))
    x_u = x.detach().clone().requires_grad_(True)
    apply_inkling2_patches()
    conv.document_positions = pos
    ref_s = conv(x_u, conv_mask=mask) - bias_s[None, None, :] * 0.0  # upstream has bias=False; check without bias
    got_nob = static_short_conv(x, w_s, None, pos, mask, apply_restart_mask=use_restart)
    torch.testing.assert_close(got_nob, ref_s, rtol=1e-5, atol=1e-6)
    g_got = torch.autograd.grad(got_nob.square().sum(), (x, w_s))
    g_ref = torch.autograd.grad(ref_s.square().sum(), (x_u, conv.conv1d.weight))
    torch.testing.assert_close(g_got[0], g_ref[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g_got[1], g_ref[1].squeeze(1), rtol=1e-4, atol=1e-5)
    assert got_s.shape == x.shape

    dyn_in = torch.randn(b, s, 8, dtype=torch.float32, requires_grad=True)
    dconv = inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution(h, 8, n_heads, k_sz, layer_idx=0, conv_idx=1)
    dconv.document_positions = pos
    x_d = x.detach().clone().requires_grad_(True)
    dyn_w = dconv.weight_proj(dyn_in)
    got_d = dynamic_short_conv(
        x_d, dyn_w, dconv.static_weight, num_heads=n_heads, position_ids=pos, conv_mask=mask, apply_restart_mask=use_restart
    )
    ref_d = dconv(x_u, dyn_in, conv_mask=mask) if use_restart else (
        ((x_u.float() if mask is None else x_u.float() * mask[..., None]) * 0.0) + dconv(x_u, dyn_in, conv_mask=mask)
    )
    torch.testing.assert_close(got_d, ref_d, rtol=1e-5, atol=1e-6)
    assert math.isclose((got_d - ref_d).abs().max().item(), 0.0, abs_tol=1e-5)


def test_first_keys_monotonic_and_looped_sac_budget_gate():
    pos = torch.cat([torch.arange(7), torch.arange(11), torch.arange(5)]).unsqueeze(0)
    for win in (None, 4, 10):
        fk = compute_first_keys(pos, win, 2, pos.shape[1])
        assert fk.shape == (2, pos.shape[1])
        assert torch.all(fk[:, 1:] >= fk[:, :-1])

    cfg = _fake_48_visit_config()
    weights = int(52.8 * 1024**3)
    opt = int(0.6 * 1024**3)
    p_16k = preflight_looped_sac(cfg, batch_size=1, seq_len=16384, total_device_bytes=141 * 1024**3, weights_bytes=weights, optimizer_bytes=opt)
    assert p_16k.offload_checkpoint_inputs is False
    assert looped_sac_allows_retention(p_16k) is True
    p_64k_tight = preflight_looped_sac(cfg, batch_size=1, seq_len=65536, total_device_bytes=100 * 1024**3, weights_bytes=weights, optimizer_bytes=opt)
    assert looped_sac_allows_retention(p_64k_tight) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
