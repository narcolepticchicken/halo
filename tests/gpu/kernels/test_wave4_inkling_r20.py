from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_sink_scale_transpose_and_gate_mul,
    fused_unweighted_rms_norm,
)
from halo.kernels.inkling2_head_ce import DEFAULT_HEAD_CHUNK_ROWS, _inkling2_frozen_head_ce_kernel
from halo.kernels.lowp.frozen_fp8 import frozen_fp8_linear, quantize_linear_weight_fp8
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention,
    relative_logit_attention_factorized,
)


def _bench(fn, warmup: int = 8, iters: int = 20) -> float:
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
    print(f"[R20 GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)

    # 1. Verify fused_unweighted_rms_norm fwd+bwd parity
    x_rn = torch.randn((1, 4096, 2304), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_rn_ref = x_rn.detach().clone().requires_grad_(True)
    y_rn = fused_unweighted_rms_norm(x_rn, 1e-6)
    y_rn_ref = F.rms_norm(x_rn_ref.float(), (2304,), eps=1e-6).to(torch.bfloat16)
    g_rn = torch.randn_like(y_rn)
    y_rn.backward(g_rn)
    y_rn_ref.backward(g_rn)
    assert (y_rn.float() - y_rn_ref.float()).abs().max().item() < 2e-2
    assert (x_rn.grad.float() - x_rn_ref.grad.float()).abs().max().item() < 2e-2

    t_rn_fused = _bench(lambda: (fused_unweighted_rms_norm(x_rn, 1e-6).backward(g_rn), setattr(x_rn, "grad", None)))
    t_rn_eager = _bench(
        lambda: (
            F.rms_norm(x_rn_ref.float(), (2304,), eps=1e-6).to(torch.bfloat16).backward(g_rn),
            setattr(x_rn_ref, "grad", None),
        )
    )

    # 2. Verify RLA 32x32 dq + factorized vs materialized rel_dense benchmark at seq=4096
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

    # Small numerical parity check between factorized (dq=32x32) and materialized rel_dense
    q_s, k_s, v_s, rel_s = [t[:, :, :256].detach().clone().requires_grad_(True) if t.ndim == 4 and t.shape[2] == S else t[:, :256].detach().clone().requires_grad_(True) for t in (q, k, v, rel)]
    q_m, k_m, v_m, rel_m = [t.detach().clone().requires_grad_(True) for t in (q_s, k_s, v_s, rel_s)]
    pos_s = torch.arange(256, device=dev).unsqueeze(0)
    fk_s = compute_first_keys(pos_s, 128, 1, 256)
    lq_s = compute_last_queries(pos_s, 1, 256)
    proj_s = proj[:, :128].contiguous()
    gs = torch.randn_like(q_s)
    o_f, _ = relative_logit_attention_factorized(q_s, k_s, v_s, rel_s, proj_s, pos_s, None, D**-0.5, sliding_window=128, first_keys=fk_s, last_queries=lq_s)
    o_f.backward(gs)
    o_d, _ = relative_logit_attention(q_m, k_m, v_m, (rel_m @ proj_s).transpose(1, 2), pos_s, None, D**-0.5, sliding_window=128, first_keys=fk_s, last_queries=lq_s)
    o_d.backward(gs)
    for nm, a, b_t in [("out", o_f, o_d), ("dq", q_s.grad, q_m.grad), ("dk", k_s.grad, k_m.grad), ("dv", v_s.grad, v_m.grad), ("drel", rel_s.grad, rel_m.grad)]:
        assert (a.float() - b_t.float()).abs().max().item() < 5e-2, f"{nm} diff"

    def rla_fac_fwd():
        return relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )[0]

    def rla_fac_fb():
        rla_fac_fwd().backward(gq)
        q.grad = k.grad = v.grad = rel.grad = None

    def rla_dense_fwd():
        pb = (rel @ proj).transpose(1, 2)
        return relative_logit_attention(
            q, k, v, pb, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )[0]

    def rla_dense_fb():
        rla_dense_fwd().backward(gq)
        q.grad = k.grad = v.grad = rel.grad = None

    t_ff = _bench(rla_fac_fwd)
    t_ffb = _bench(rla_fac_fb)
    t_df = _bench(rla_dense_fwd)
    t_dfb = _bench(rla_dense_fb)

    xq = torch.randn((1, S, 24, 128), device=dev, dtype=torch.bfloat16)
    scq = torch.randn((24, 128), device=dev, dtype=torch.bfloat16)
    ob_t = torch.randn((1, 24, S, 128), device=dev, dtype=torch.bfloat16)
    lse_t = torch.randn((1, 24, S), device=dev, dtype=torch.float32)
    sk_t = torch.randn((1, S, 24), device=dev, dtype=torch.bfloat16).transpose(1, 2).unsqueeze(-1)
    gt_t = torch.randn((1, S, 3072), device=dev, dtype=torch.bfloat16)
    t_l2 = _bench(lambda: fused_l2_clip(xq, scq, 8.0))
    t_sg = _bench(lambda: fused_sink_scale_transpose_and_gate_mul(ob_t, lse_t, sk_t, gt_t))

    # 3. Head CE breakdown (2048-row chunk: matmul_fwd + ce_kernel + matmul_bwd vs fp8 matmul)
    head = nn.Linear(2304, 200058, bias=False, device=dev, dtype=torch.bfloat16)
    ch = torch.randn((DEFAULT_HEAD_CHUNK_ROWS, 2304), device=dev, dtype=torch.bfloat16)
    ct = torch.randint(0, 200058, (DEFAULT_HEAD_CHUNK_ROWS,), device=dev, dtype=torch.long)
    logits_c = F.linear(ch, head.weight)
    loss_p = torch.empty((DEFAULT_HEAD_CHUNK_ROWS,), device=dev, dtype=torch.float32)
    preds_c = torch.empty((DEFAULT_HEAD_CHUNK_ROWS,), device=dev, dtype=torch.long)
    t_h_mm_f = _bench(lambda: F.linear(ch, head.weight), warmup=3, iters=10)
    t_h_ce_k = _bench(
        lambda: _inkling2_frozen_head_ce_kernel[(DEFAULT_HEAD_CHUNK_ROWS,)](
            logits_c, ct, loss_p, preds_c,
            DEFAULT_HEAD_CHUNK_ROWS, 200058, logits_c.stride(0), 1.0, 30.0,
            HAS_LOGIT_SCALE=False, RETURN_PREDS=False, COMPUTE_GRAD=True, BLOCK_V=4096, num_warps=8,
        ),
        warmup=3,
        iters=10,
    )
    t_h_mm_b = _bench(lambda: torch.matmul(logits_c, head.weight), warmup=3, iters=10)
    w_pad = F.pad(head.weight, (0, 0, 0, 6))
    wq, ws, wtq, wts = quantize_linear_weight_fp8(w_pad)
    t_h_fp8_f = _bench(lambda: frozen_fp8_linear(ch, wq, ws, wtq, wts), warmup=3, iters=10)

    print(
        f"[R20 BENCH] rmsnorm(fb fused/eager)={t_rn_fused:.3f}/{t_rn_eager:.3f}ms | "
        f"rla_fac fwd={t_ff:.3f}ms fb={t_ffb:.3f}ms | rla_dense fwd={t_df:.3f}ms fb={t_dfb:.3f}ms | "
        f"l2={t_l2:.3f}ms sg={t_sg:.3f}ms",
        flush=True,
    )
    print(
        f"[R20 BENCH] head_chunk({DEFAULT_HEAD_CHUNK_ROWS}): mm_fwd={t_h_mm_f:.3f}ms (fp8={t_h_fp8_f:.3f}ms) "
        f"ce_kernel={t_h_ce_k:.3f}ms mm_bwd={t_h_mm_b:.3f}ms",
        flush=True,
    )
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
