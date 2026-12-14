from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import triton.language as tl

from halo.kernels.inkling2_head_ce import inkling2_frozen_head_ce_sum
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, maybe_get_cached_w_t
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)
from halo.kernels.short_convolution import (
    _eager_dynamic_short_conv,
    _eager_static_short_conv,
    dynamic_short_conv,
    static_short_conv,
)
from halo.models.head_transform import HeadTransform


def _dense_factorized(q, k, v, rel_states, proj, positions, valid, scale, window):
    seq = q.shape[2]
    idx = torch.arange(seq, device=q.device)
    distance = idx[:, None] - idx[None, :]
    doc = positions.eq(0).cumsum(-1)
    allowed = (doc[:, :, None] == doc[:, None, :]) & (distance >= 0)
    if window is not None:
        allowed &= distance < window
    if valid is not None:
        allowed &= valid[:, None, :]

    group = q.size(1) // k.size(1)
    keys = k.float().repeat_interleave(group, dim=1)
    values = v.float().repeat_interleave(group, dim=1)
    scores = torch.matmul(q.float(), keys.transpose(-1, -2)) * scale

    ext = proj.shape[1]
    rel_dense = torch.matmul(rel_states.transpose(1, 2).float(), proj.float())
    in_rel = allowed & (distance < ext)
    clamped = distance.clamp(min=0, max=ext - 1)
    rel_vals = rel_dense.gather(-1, clamped[None, None].expand(q.size(0), q.size(1), seq, seq))
    scores = torch.where(in_rel[:, None, :, :], scores + rel_vals, scores)
    scores = scores.masked_fill(~allowed[:, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, values).to(q.dtype)


@contextmanager
def _bf16_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        yield
        return
    interp = importlib.import_module("triton.runtime.interpreter")
    dot = interp.interpreter_builder.create_dot
    cast = interp.interpreter_builder.cast_impl

    def bf16_dot(a, b, acc, *options):
        if a.dtype == b.dtype == tl.float32:
            return dot(a, b, acc, *options)
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        return dot(cast(a, tl.float32), cast(b, tl.float32), acc, *options)

    def bf16_cast(src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return interp.TensorHandle(bits, tl.bfloat16)
        return cast(src, dst)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interp.interpreter_builder, "create_dot", bf16_dot)
        patch.setattr(interp.interpreter_builder, "cast_impl", bf16_cast)
        yield


@pytest.mark.parametrize("sliding_window", [32, None])
@pytest.mark.parametrize("n_kv_heads", [2, 6])
def test_relative_logit_attention_split_loops_and_parallel_gqa(sliding_window: int | None, n_kv_heads: int):
    torch.manual_seed(181)
    b, h_q, seq, d, rank, rel_extent = 1, 6, 96, 32, 16, 32
    q = torch.randn(b, h_q, seq, d, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, n_kv_heads, seq, d, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(b, n_kv_heads, seq, d, dtype=torch.bfloat16, requires_grad=True)
    rel_state = (torch.randn(b, seq, h_q, rank) / 4).bfloat16().requires_grad_(True)
    proj = (torch.randn(rank, rel_extent) / 4).bfloat16()
    pos = torch.cat([torch.arange(48), torch.arange(48)]).unsqueeze(0)
    first_keys = compute_first_keys(pos, sliding_window, b, seq)
    last_queries = compute_last_queries(pos, b, seq)

    q_e = q.detach().clone().requires_grad_(True)
    k_e = k.detach().clone().requires_grad_(True)
    v_e = v.detach().clone().requires_grad_(True)
    rel_e = rel_state.detach().clone().requires_grad_(True)

    out_e = _dense_factorized(q_e, k_e, v_e, rel_e, proj, pos, None, d**-0.5, sliding_window)
    grad = torch.randn_like(out_e)
    out_e.backward(grad)

    if os.environ.get("TRITON_INTERPRET") == "1":
        with _bf16_interpreter():
            out_t, _ = relative_logit_attention_factorized(
                q,
                k,
                v,
                rel_state,
                proj,
                pos,
                None,
                d**-0.5,
                sliding_window=sliding_window,
                first_keys=first_keys,
                last_queries=last_queries,
            )
            out_t.backward(grad)
        for name, a, ref in [
            ("out", out_t, out_e),
            ("dq", q.grad, q_e.grad),
            ("dk", k.grad, k_e.grad),
            ("dv", v.grad, v_e.grad),
            ("drel", rel_state.grad, rel_e.grad),
        ]:
            diff = (a.float() - ref.float()).abs().max().item()
            assert torch.allclose(a.float(), ref.float(), atol=5e-2, rtol=5e-2), f"{name} max_diff={diff}"


def test_short_convolution_block64_and_lag0_reuse_parity():
    torch.manual_seed(182)
    b, seq, h, k_sz, n_heads = 1, 96, 128, 4, 4
    pos = torch.cat([torch.arange(40), torch.arange(56)]).unsqueeze(0)
    conv_mask = torch.ones(b, seq, dtype=torch.bool)
    conv_mask[0, 17] = False

    x = torch.randn(b, seq, h, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(h, k_sz, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(h, dtype=torch.bfloat16, requires_grad=True)
    x_e = x.detach().clone().requires_grad_(True)
    w_e = w.detach().clone().requires_grad_(True)
    b_e = bias.detach().clone().requires_grad_(True)

    y_e = _eager_static_short_conv(x_e, w_e, b_e, pos, conv_mask, True)
    g = torch.randn_like(y_e)
    y_e.backward(g)
    if os.environ.get("TRITON_INTERPRET") == "1":
        y_t = static_short_conv(x, w, bias, position_ids=pos, conv_mask=conv_mask, apply_restart_mask=True)
        y_t.backward(g)
        assert torch.allclose(y_t.float(), y_e.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(x.grad.float(), x_e.grad.float(), atol=2e-2, rtol=2e-2)

    dyn = torch.randn(b, seq, n_heads, k_sz, dtype=torch.bfloat16, requires_grad=True)
    sw = torch.randn(k_sz, h, dtype=torch.bfloat16, requires_grad=True)
    xd = torch.randn(b, seq, h, dtype=torch.bfloat16, requires_grad=True)
    xd_e = xd.detach().clone().requires_grad_(True)
    dyn_e = dyn.detach().clone().requires_grad_(True)
    sw_e = sw.detach().clone().requires_grad_(True)
    yd_e = _eager_dynamic_short_conv(xd_e, dyn_e, sw_e, pos, conv_mask, n_heads, True)
    gd = torch.randn_like(yd_e)
    yd_e.backward(gd)
    if os.environ.get("TRITON_INTERPRET") == "1":
        yd_t = dynamic_short_conv(
            xd, dyn, sw, position_ids=pos, conv_mask=conv_mask, num_heads=n_heads, apply_restart_mask=True
        )
        yd_t.backward(gd)
        assert torch.allclose(yd_t.float(), yd_e.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(xd.grad.float(), xd_e.grad.float(), atol=2e-2, rtol=2e-2)


def test_head_ce_and_cast_fp8_wide_cpu():
    torch.manual_seed(183)
    head = nn.Linear(32, 128, bias=False, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    x = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 120, (8,), dtype=torch.long)
    transform = HeadTransform(softcap=30.0, vocab_size=120)
    loss, _ = inkling2_frozen_head_ce_sum(head, transform, x, targets, return_preds=False)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    wide = torch.randn(8, 2304, dtype=torch.bfloat16)
    q, s = cast_fp8_rows(wide)
    assert q.shape == (8, 2304) and s.shape == (8,)
    assert maybe_get_cached_w_t(q.view(1, 8, 2304)) is None
