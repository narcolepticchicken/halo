from __future__ import annotations

import os
import time

import torch
import torch.nn as nn

from halo.kernels.inkling2_head_ce import inkling2_frozen_head_ce_sum
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)
from halo.models.head_transform import HeadTransform


def _bench(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    dev = torch.device("cuda")
    print(f"[R21 GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)

    # 1. End-to-end FP8 vs BF16 frozen head CE parity at realistic shape (4095x2304 -> 200058)
    torch.manual_seed(212)
    head = nn.Linear(2304, 200058, bias=False, device=dev, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    h_fp8 = torch.randn((4095, 2304), device=dev, dtype=torch.bfloat16, requires_grad=True)
    h_bf16 = h_fp8.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 200058, (4095,), device=dev, dtype=torch.long)
    tf = HeadTransform(softcap=30.0, vocab_size=200058)

    os.environ["HALO_INKLING_FP8_HEAD"] = "0"
    loss_ref, preds_ref = inkling2_frozen_head_ce_sum(head, tf, h_bf16, targets, return_preds=True)
    loss_ref.backward()

    os.environ["HALO_INKLING_FP8_HEAD"] = "1"
    loss_fp8, preds_fp8 = inkling2_frozen_head_ce_sum(head, tf, h_fp8, targets, return_preds=True)
    loss_fp8.backward()

    loss_rel = abs(loss_fp8.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-6)
    grad_rel = (h_fp8.grad.float() - h_bf16.grad.float()).norm().item() / max(h_bf16.grad.float().norm().item(), 1e-6)
    pred_match = (preds_fp8 == preds_ref).float().mean().item()
    print(f"[R21 HEAD] loss_rel={loss_rel:.6f} grad_rel={grad_rel:.6f} pred_match={pred_match:.4f}", flush=True)
    assert loss_rel < 0.005, f"FP8 head loss_rel too high: {loss_rel}"
    assert grad_rel < 0.03, f"FP8 head grad_rel too high: {grad_rel}"

    def run_head_fp8():
        h_fp8.grad = None
        ls, _ = inkling2_frozen_head_ce_sum(head, tf, h_fp8, targets, return_preds=False)
        ls.backward()

    def run_head_bf16():
        h_bf16.grad = None
        ls, _ = inkling2_frozen_head_ce_sum(head, tf, h_bf16, targets, return_preds=False)
        ls.backward()

    os.environ["HALO_INKLING_FP8_HEAD"] = "1"
    t_h_fp8 = _bench(run_head_fp8)
    os.environ["HALO_INKLING_FP8_HEAD"] = "0"
    t_h_bf16 = _bench(run_head_bf16)
    os.environ["HALO_INKLING_FP8_HEAD"] = "1"

    S, H_Q, H_KV, D, R, EXT = 4096, 24, 8, 128, 16, 1024
    q = torch.randn(1, H_Q, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, H_KV, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, H_KV, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rel = (torch.randn(1, S, H_Q, R, device=dev) / 4).bfloat16().requires_grad_(True)
    proj = (torch.randn(R, EXT, device=dev) / 4).bfloat16()
    pos = torch.arange(S, device=dev).unsqueeze(0)
    fk = compute_first_keys(pos, 1024, 1, S)
    lq = compute_last_queries(pos, 1, S)
    gq = torch.randn_like(q)
    t_rf = _bench(
        lambda: relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )[0],
        warmup=6,
        iters=15,
    )
    t_rfb = _bench(
        lambda: (
            relative_logit_attention_factorized(
                q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
            )[0].backward(gq),
            setattr(q, "grad", None),
            setattr(k, "grad", None),
            setattr(v, "grad", None),
            setattr(rel, "grad", None),
        ),
        warmup=6,
        iters=15,
    )
    print(f"[R21 BENCH] head_ce(4095) fp8={t_h_fp8:.3f}ms bf16={t_h_bf16:.3f}ms | rla_fac fwd={t_rf:.3f}ms fb={t_rfb:.3f}ms", flush=True)
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
