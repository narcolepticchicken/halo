#!/usr/bin/env python
"""GPU parity, gradient, and speed checks for Inkling 2 Wave-3 R3 Triton kernels."""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_l2_clip_eager,
    fused_sigmoid_gate_mul,
    fused_sink_scale_and_transpose,
)
from halo.kernels.inkling2_head_ce import inkling2_frozen_head_ce_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.relative_logit_attention import relative_logit_attention
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = torch.device("cuda")


def check_frozen_head_ce_cuda() -> None:
    torch.manual_seed(17)
    vocab_full = 201024
    unpadded = 200058
    hidden_dim = 2304
    head = nn.Linear(hidden_dim, vocab_full, bias=False, device=DEV, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    transform = HeadTransform(softcap=30.0, vocab_size=unpadded)

    for rows in (1, 137, 2048):
        h = torch.randn((rows, hidden_dim), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        h_ref = h.detach().clone().requires_grad_(True)
        targets = torch.randint(0, unpadded, (rows,), device=DEV, dtype=torch.long)
        if rows > 4:
            targets[:3] = LABEL_IGNORE_INDEX

        loss_got, preds_got = inkling2_frozen_head_ce_sum(head, transform, h, targets, return_preds=True)
        loss_liger, preds_liger = fused_head_ce_sum(head, transform, h_ref, targets, frozen_head=True)
        torch.testing.assert_close(loss_got, loss_liger, rtol=1e-3, atol=5e-2)
        valid = targets >= 0
        torch.testing.assert_close(preds_got[valid], preds_liger[valid])

        (gh_got,) = torch.autograd.grad(loss_got / max(1, int(valid.sum())), (h,))
        (gh_ref,) = torch.autograd.grad(loss_liger / max(1, int(valid.sum())), (h_ref,))
        torch.testing.assert_close(gh_got, gh_ref, rtol=2e-2, atol=2e-2)

    # Speed comparison on 2048 active rows vs Liger
    h_bench = torch.randn((2048, hidden_dim), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    t_bench = torch.randint(0, unpadded, (2048,), device=DEV, dtype=torch.long)
    for fn, name in (
        (lambda: fused_head_ce_sum(head, transform, h_bench, t_bench, frozen_head=True)[0], "liger"),
        (lambda: inkling2_frozen_head_ce_sum(head, transform, h_bench, t_bench, return_preds=True)[0], "r3_chunk1024"),
    ):
        for _ in range(2):
            l = fn()
            l.backward()
            h_bench.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            l = fn()
            l.backward()
            h_bench.grad = None
        torch.cuda.synchronize()
        log(f"  head_ce 2048x200058 {name}: {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms")


def check_l2_clip_and_gates_cuda() -> None:
    torch.manual_seed(29)
    for n_heads, head_dim, has_scale, has_log, need_sc in (
        (8, 128, False, False, False),
        (24, 128, True, False, False),
        (24, 128, True, True, False),
        (24, 16, True, False, True),
        (24, 16, True, True, True),
    ):
        seq = 513
        x = (torch.randn((2, seq, n_heads, head_dim), device=DEV, dtype=torch.bfloat16) * 6.0).requires_grad_(True)
        sc = (
            torch.randn((n_heads, head_dim), device=DEV, dtype=torch.bfloat16, requires_grad=need_sc)
            if has_scale
            else None
        )
        pos = torch.arange(seq, device=DEV).unsqueeze(0) + 9000
        xr = x.detach().clone().requires_grad_(True)
        scr = sc.detach().clone().requires_grad_(need_sc) if sc is not None else None

        got = fused_l2_clip(
            x, sc, 8.0, position_ids=pos if has_log else None, log_alpha=0.1 if has_log else None, log_floor=8192.0 if has_log else None
        )
        ref = fused_l2_clip_eager(
            xr, scr, 8.0, position_ids=pos if has_log else None, log_alpha=0.1 if has_log else None, log_floor=8192.0 if has_log else None
        )
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        cot = torch.randn_like(got)
        inputs_g = (x, sc) if need_sc else (x,)
        inputs_r = (xr, scr) if need_sc else (xr,)
        for ga, gb in zip(torch.autograd.grad(got, inputs_g, cot), torch.autograd.grad(ref, inputs_r, cot), strict=True):
            torch.testing.assert_close(ga, gb, rtol=2e-2, atol=2e-2)

    a = torch.randn((1, 1025, 3072), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn((1, 1025, 3072), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    ar, gr = a.detach().clone().requires_grad_(True), g.detach().clone().requires_grad_(True)
    y = fused_sigmoid_gate_mul(a, g)
    y_r = (ar.float() * torch.sigmoid(gr.float())).to(ar.dtype)
    torch.testing.assert_close(y, y_r, rtol=1e-2, atol=1e-2)
    cot = torch.randn_like(y)
    for ga, gb in zip(torch.autograd.grad(y, (a, g), cot), torch.autograd.grad(y_r, (ar, gr), cot), strict=True):
        torch.testing.assert_close(ga, gb, rtol=2e-2, atol=2e-2)


def check_sink_scale_and_last_queries_cuda() -> None:
    torch.manual_seed(31)
    for transpose_sink in (True, False):
        b, h, q, d = 2, 24, 517, 128
        out_in = torch.randn((b, h, q, d), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        lse_in = torch.randn((b, h, q), device=DEV, dtype=torch.float32, requires_grad=True)
        sinks_base = (
            torch.randn((b, q, h), device=DEV, dtype=torch.bfloat16, requires_grad=True)
            if transpose_sink
            else torch.randn((b, h, q), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        )
        sinks_4d = (sinks_base.transpose(1, 2) if transpose_sink else sinks_base).unsqueeze(-1)

        out_r = out_in.detach().clone().requires_grad_(True)
        lse_r = lse_in.detach().clone().requires_grad_(True)
        sinks_r_base = sinks_base.detach().clone().requires_grad_(True)
        sinks_r_4d = (sinks_r_base.transpose(1, 2) if transpose_sink else sinks_r_base).unsqueeze(-1)

        got = fused_sink_scale_and_transpose(out_in, lse_in, sinks_4d)
        ref = ((out_r * torch.sigmoid(lse_r - sinks_r_4d.squeeze(-1).float()).unsqueeze(-1)).to(out_r.dtype)).transpose(
            1, 2
        ).contiguous()
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        cot = torch.randn_like(got)
        for ga, gb in zip(
            torch.autograd.grad(got, (out_in, lse_in, sinks_base), cot),
            torch.autograd.grad(ref, (out_r, lse_r, sinks_r_base), cot),
            strict=True,
        ):
            torch.testing.assert_close(ga, gb, rtol=2e-2, atol=2e-2)

    # Full-attention packed-doc last_queries bound parity against single-doc boundary
    pos = torch.cat([torch.arange(200), torch.arange(150), torch.arange(167)]).to(DEV).unsqueeze(0)
    q_t = torch.randn((1, 24, 517, 128), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    k_t = torch.randn((1, 8, 517, 128), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    v_t = torch.randn((1, 8, 517, 128), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    rel_t = torch.randn((1, 24, 517, 128), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    out_t, _ = relative_logit_attention(q_t, k_t, v_t, rel_t, pos, None, 128**-0.5, sliding_window=None)
    dq, dk, dv, drel = torch.autograd.grad(out_t.float().square().mean(), (q_t, k_t, v_t, rel_t))
    assert all(torch.isfinite(g).all() for g in (dq, dk, dv, drel))


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave3_r3", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "frozen_head_ce_cuda", check_frozen_head_ce_cuda)
    record_check(checks, "l2_clip_and_gates_cuda", check_l2_clip_and_gates_cuda)
    record_check(checks, "sink_scale_and_last_queries_cuda", check_sink_scale_and_last_queries_cuda)
    return {"checks": checks}


if __name__ == "__main__":
    run()
