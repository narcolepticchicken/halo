from __future__ import annotations

import time

import torch
import torch.nn as nn

from halo.kernels.inkling2_head_ce import inkling2_frozen_head_ce_sum
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)
from halo.kernels.short_convolution import dynamic_short_conv, static_short_conv
from halo.models.head_transform import HeadTransform


def _bench(fn, warmup: int = 8, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _dense_factorized(q, k, v, rel_states, proj, positions, scale, window):
    seq = q.shape[2]
    idx = torch.arange(seq, device=q.device)
    distance = idx[:, None] - idx[None, :]
    doc = positions.eq(0).cumsum(-1)
    allowed = (doc[:, :, None] == doc[:, None, :]) & (distance >= 0)
    if window is not None:
        allowed &= distance < window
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


def main() -> int:
    dev = torch.device("cuda")
    print(f"[R18b GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)

    for win in (128, None):
        b, h_q, h_kv, seq, d, r, ext = 1, 24, 8, 256, 128, 16, 128
        q = torch.randn(b, h_q, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, h_kv, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, h_kv, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rel = (torch.randn(b, seq, h_q, r, device=dev) / 4).bfloat16().requires_grad_(True)
        proj = (torch.randn(r, ext, device=dev) / 4).bfloat16()
        pos = torch.cat([torch.arange(128, device=dev), torch.arange(128, device=dev)]).unsqueeze(0)
        fk = compute_first_keys(pos, win, b, seq)
        lq = compute_last_queries(pos, b, seq)

        q_e, k_e, v_e, rel_e = [t.detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
        out_e = _dense_factorized(q_e, k_e, v_e, rel_e, proj, pos, d**-0.5, win)
        g = torch.randn_like(out_e)
        out_e.backward(g)

        out_t, _ = relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, d**-0.5, sliding_window=win, first_keys=fk, last_queries=lq
        )
        out_t.backward(g)
        for name, a, ref in [
            ("out", out_t, out_e),
            ("dq", q.grad, q_e.grad),
            ("dk", k.grad, k_e.grad),
            ("dv", v.grad, v_e.grad),
            ("drel", rel.grad, rel_e.grad),
        ]:
            diff = (a.float() - ref.float()).abs().max().item()
            assert diff < 0.08, f"win={win} {name} max diff {diff}"

    b, h_q, h_kv, seq, d, r, ext = 1, 24, 8, 4096, 128, 16, 1024
    q = torch.randn(b, h_q, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, h_kv, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(b, h_kv, seq, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rel = torch.randn(b, seq, h_q, r, device=dev, dtype=torch.bfloat16, requires_grad=True)
    proj = torch.randn(r, ext, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(seq, device=dev).unsqueeze(0)
    fk = compute_first_keys(pos, 1024, b, seq)
    lq = compute_last_queries(pos, b, seq)
    g = torch.randn_like(q)

    def rla_fwd():
        return relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, d**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )[0]

    def rla_fwd_bwd():
        out = rla_fwd()
        out.backward(g)
        q.grad = k.grad = v.grad = rel.grad = None

    t_fwd = _bench(rla_fwd)
    t_fb = _bench(rla_fwd_bwd)
    print(f"[R18b BENCH] rla_sliding(4096) fwd={t_fwd:.3f}ms fwd+bwd={t_fb:.3f}ms", flush=True)

    x_sc = torch.randn(1, 4096, 3072, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_sc = torch.randn(3072, 4, device=dev, dtype=torch.bfloat16)
    dyn_sc = torch.randn(1, 4096, 24, 4, device=dev, dtype=torch.bfloat16, requires_grad=True)
    sw_sc = torch.randn(4, 3072, device=dev, dtype=torch.bfloat16)
    t_sc = _bench(lambda: static_short_conv(x_sc, w_sc, None, pos, None, apply_restart_mask=True))
    t_dsc = _bench(
        lambda: dynamic_short_conv(
            x_sc, dyn_sc, sw_sc, num_heads=24, position_ids=pos, conv_mask=None, apply_restart_mask=True
        )
    )
    t_cast = _bench(lambda: cast_fp8_rows(x_sc.view(4096, 3072)))
    print(f"[R18b BENCH] short_conv static={t_sc:.3f}ms dyn={t_dsc:.3f}ms cast_fp8(4096x3072)={t_cast:.3f}ms", flush=True)

    head = nn.Linear(2304, 200058, bias=False, device=dev, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    h_in = torch.randn(4096, 2304, device=dev, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 200058, (4096,), device=dev, dtype=torch.long)
    tf = HeadTransform(softcap=30.0, vocab_size=200058)
    t_ce = _bench(lambda: inkling2_frozen_head_ce_sum(head, tf, h_in, targets, return_preds=False)[0], warmup=3, iters=10)
    print(f"[R18b BENCH] head_ce(4096x200058)={t_ce:.3f}ms", flush=True)

    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
