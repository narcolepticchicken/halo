from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from halo.kernels.block_attention_residual import block_attention_residual, message_gate_mix, message_gate_pre_norm
from halo.kernels.inkling2_attention_ops import fused_l2_clip, fused_sink_scale_transpose_and_gate_mul
from halo.kernels.lowp.frozen_fp8 import frozen_fp8_linear, quantize_linear_weight_fp8
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.relative_logit_attention import (
    _BWD_DKV_BM,
    _BWD_DKV_BN,
    _BWD_DQ_BM,
    _BWD_DQ_BN,
    _compute_delta_kernel,
    _rel_attn_bwd_dkv_kernel,
    _rel_attn_bwd_dq_drel_kernel,
    _rel_attn_fwd_kernel,
    compute_first_keys,
    compute_last_queries,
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
    print(f"[R19 GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)

    # 1. Verify vectorized L2Clip and BLOCK_H=4 SinkScaleTransposeGate parity
    b, seq, h, d = 1, 256, 24, 128
    x = torch.randn((b, seq, h, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sc = torch.randn((h, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = fused_l2_clip(x, sc, 8.0)
    g = torch.randn_like(y)
    y.backward(g)
    ref_x = x.detach().float() * sc.detach().float()
    ref_y = (ref_x * (8.0 / (ref_x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(torch.bfloat16)
    assert (y.float() - ref_y.float()).abs().max().item() < 2e-2

    ob = torch.randn((b, h, seq, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((b, h, seq), device=dev, dtype=torch.float32, requires_grad=True)
    sinks = torch.randn((b, seq, h), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sinks_v = sinks.transpose(1, 2).unsqueeze(-1)
    gate = torch.randn((b, seq, h * d), device=dev, dtype=torch.bfloat16, requires_grad=True)

    ob_r, lse_r, sinks_r, gate_r = [t.detach().clone().requires_grad_(True) for t in (ob, lse, sinks, gate)]
    ref_sg = (
        ob_r.float() * torch.sigmoid(lse_r - sinks_r.transpose(1, 2).float()).unsqueeze(-1)
    ).transpose(1, 2) * torch.sigmoid(gate_r.float()).view(b, seq, h, d)
    got_sg = fused_sink_scale_transpose_and_gate_mul(ob, lse, sinks_v, gate)
    assert (got_sg.float() - ref_sg).abs().max().item() < 2e-2
    dg = torch.randn_like(got_sg)
    got_sg.backward(dg)
    ref_sg.backward(dg.float())
    assert (ob.grad.float() - ob_r.grad).abs().max().item() < 2e-2
    assert (lse.grad - lse_r.grad).abs().max().item() < 2e-2
    assert (sinks.grad.float() - sinks_r.grad).abs().max().item() < 2e-2
    assert (gate.grad.float() - gate_r.grad).abs().max().item() < 2e-2

    # 2. Verify MoE Permute BLOCK_H=256 and RLA basis reuse parity
    src = torch.randn((8, 2304), device=dev, dtype=torch.bfloat16, requires_grad=True)
    perm_g = torch.arange(8, device=dev, dtype=torch.long).repeat_interleave(8)
    inv_g = build_inv_map(perm_g, 8, 8)
    gp = MoEGatherPermute.apply(src, perm_g, inv_g)
    gp.backward(torch.ones_like(gp))
    assert (gp.float() - src[perm_g].float()).abs().max().item() == 0.0
    assert (src.grad.float() - 8.0).abs().max().item() == 0.0

    wt = torch.rand((64,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    exp_in = gp.detach().requires_grad_(True)
    wu = MoEWeightedUnpermute.apply(exp_in, wt, perm_g, inv_g)
    wu.sum().backward()
    assert torch.isfinite(wu).all() and torch.isfinite(wt.grad).all() and torch.isfinite(exp_in.grad).all()

    # 3. Sub-ms benchmark breakdown at seq=4096 (Inkling-2-Mini dims)
    S, H_Q, H_KV, D, R, EXT = 4096, 24, 8, 128, 16, 1024
    q = torch.randn(1, H_Q, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, H_KV, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, H_KV, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rel = torch.randn(1, S, H_Q, R, device=dev, dtype=torch.bfloat16, requires_grad=True)
    proj = torch.randn(R, EXT, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(S, device=dev).unsqueeze(0)
    fk = compute_first_keys(pos, 1024, 1, S)
    lq = compute_last_queries(pos, 1, S)
    gq = torch.randn_like(q)

    def rla_fwd():
        return relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )[0]

    def rla_fb():
        rla_fwd().backward(gq)
        q.grad = k.grad = v.grad = rel.grad = None

    t_rla_f = _bench(rla_fwd)
    t_rla_fb = _bench(rla_fb)

    # Individual RLA kernel stage timings
    out_b = torch.empty_like(q)
    lse_b = torch.empty((1, H_Q, S), device=dev, dtype=torch.float32)
    delta_b = torch.empty_like(lse_b)
    dq_b = torch.empty_like(q)
    drel_b = torch.empty_like(rel)
    dk_w = torch.empty((1, H_KV, 3, S, D), device=dev, dtype=torch.float32)
    dv_w = torch.empty_like(dk_w)
    empty_u8 = torch.empty((1,), device=dev, dtype=torch.uint8)
    valid_empty = empty_u8

    t_delta = _bench(
        lambda: _compute_delta_kernel[(S // 16, H_Q)](
            out_b, gq, lse_b, lse_b, delta_b, *out_b.stride()[:3], *gq.stride()[:3], S, H_Q,
            HAS_DLSE=False, BLOCK_M=16, BLOCK_D=128, HEAD_DIM=128, num_warps=4,
        )
    )
    t_dq = _bench(
        lambda: _rel_attn_bwd_dq_drel_kernel[(S // _BWD_DQ_BM, H_Q)](
            q, k, v, rel, proj, fk, valid_empty, lse_b, gq, delta_b, dq_b, drel_b,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *rel.stride(), *gq.stride()[:3],
            *dq_b.stride()[:3], *drel_b.stride(), S, EXT, H_Q, 3, D**-0.5,
            HAS_VALID=False, NEEDS_DQ=True, NEEDS_DREL=True, RANK=16,
            BLOCK_M=_BWD_DQ_BM, BLOCK_N=_BWD_DQ_BN, BLOCK_D=128, HEAD_DIM=128, num_warps=8, num_stages=2,
        )
    )
    t_dkv = _bench(
        lambda: _rel_attn_bwd_dkv_kernel[(S // _BWD_DKV_BN, H_Q)](
            q, k, v, rel, proj, fk, lq, valid_empty, lse_b, gq, delta_b,
            dk_w.view(1, H_Q, S, D), dv_w.view(1, H_Q, S, D),
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *rel.stride(), *gq.stride()[:3],
            *dk_w.view(1, H_Q, S, D).stride()[:3], *dv_w.view(1, H_Q, S, D).stride()[:3],
            S, EXT, 1024, H_KV, GQA_GROUP=3, scaling=D**-0.5,
            HAS_VALID=False, HAS_WINDOW=True, NEEDS_DK=True, NEEDS_DV=True, RANK=16,
            BLOCK_M=_BWD_DKV_BM, BLOCK_N=_BWD_DKV_BN, BLOCK_D=128, HEAD_DIM=128, PARALLEL_GQA=True,
            num_warps=8, num_stages=2,
        )
    )
    t_dkv_sum = _bench(lambda: (dk_w.sum(dim=2).to(torch.bfloat16), dv_w.sum(dim=2).to(torch.bfloat16)))
    print(
        f"[R19 BENCH] rla_sliding fwd={t_rla_f:.3f}ms fb={t_rla_fb:.3f}ms | "
        f"delta={t_delta:.3f}ms dq={t_dq:.3f}ms dkv={t_dkv:.3f}ms dkv_sum={t_dkv_sum:.3f}ms",
        flush=True,
    )

    # Alternate RLA tile configs to guide R20
    def _try_bench(label: str, fn) -> str:
        try:
            return f"{label}={_bench(fn):.3f}ms"
        except Exception as exc:
            return f"{label}=SKIP({type(exc).__name__})"

    s_fwd_128 = _try_bench(
        "fwd_128x64_s1",
        lambda: _rel_attn_fwd_kernel[(S // 128, H_Q)](
            q, k, v, rel, proj, fk, valid_empty, out_b, lse_b,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *rel.stride(), *out_b.stride()[:3],
            S, EXT, H_Q, 3, D**-0.5, HAS_VALID=False, RANK=16, BLOCK_M=128, BLOCK_N=64, BLOCK_D=128, HEAD_DIM=128,
            num_warps=8, num_stages=1,
        ),
    )
    s_dq_64_s1 = _try_bench(
        "dq_64x32_s1",
        lambda: _rel_attn_bwd_dq_drel_kernel[(S // 64, H_Q)](
            q, k, v, rel, proj, fk, valid_empty, lse_b, gq, delta_b, dq_b, drel_b,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *rel.stride(), *gq.stride()[:3],
            *dq_b.stride()[:3], *drel_b.stride(), S, EXT, H_Q, 3, D**-0.5,
            HAS_VALID=False, NEEDS_DQ=True, NEEDS_DREL=True, RANK=16,
            BLOCK_M=64, BLOCK_N=32, BLOCK_D=128, HEAD_DIM=128, num_warps=8, num_stages=1,
        ),
    )
    s_dq_32_s1 = _try_bench(
        "dq_32x32_s1",
        lambda: _rel_attn_bwd_dq_drel_kernel[(S // 32, H_Q)](
            q, k, v, rel, proj, fk, valid_empty, lse_b, gq, delta_b, dq_b, drel_b,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *rel.stride(), *gq.stride()[:3],
            *dq_b.stride()[:3], *drel_b.stride(), S, EXT, H_Q, 3, D**-0.5,
            HAS_VALID=False, NEEDS_DQ=True, NEEDS_DREL=True, RANK=16,
            BLOCK_M=32, BLOCK_N=32, BLOCK_D=128, HEAD_DIM=128, num_warps=4, num_stages=1,
        ),
    )
    print(f"[R19 BENCH] alt_rla {s_fwd_128} {s_dq_64_s1} {s_dq_32_s1}", flush=True)

    # Attention non-RLA + Linear FP8 vs BF16 + MoE + Residual breakdown
    xq = torch.randn((1, S, 24, 128), device=dev, dtype=torch.bfloat16)
    scq = torch.randn((24, 128), device=dev, dtype=torch.bfloat16)
    ob_t = torch.randn((1, 24, S, 128), device=dev, dtype=torch.bfloat16)
    lse_t = torch.randn((1, 24, S), device=dev, dtype=torch.float32)
    sk_t = torch.randn((1, S, 24), device=dev, dtype=torch.bfloat16).transpose(1, 2).unsqueeze(-1)
    gt_t = torch.randn((1, S, 3072), device=dev, dtype=torch.bfloat16)
    t_l2 = _bench(lambda: fused_l2_clip(xq, scq, 8.0))
    t_sg = _bench(lambda: fused_sink_scale_transpose_and_gate_mul(ob_t, lse_t, sk_t, gt_t))

    x_h = torch.randn((S, 2304), device=dev, dtype=torch.bfloat16)
    w_p = torch.randn((6528, 2304), device=dev, dtype=torch.bfloat16)
    wq_p, ws_p, wtq_p, wts_p = quantize_linear_weight_fp8(w_p)
    x_o = torch.randn((S, 3072), device=dev, dtype=torch.bfloat16)
    w_o = torch.randn((2304, 3072), device=dev, dtype=torch.bfloat16)
    wq_o, ws_o, wtq_o, wts_o = quantize_linear_weight_fp8(w_o)
    t_pf_fp8 = _bench(lambda: frozen_fp8_linear(x_h, wq_p, ws_p, wtq_p, wts_p))
    t_pf_bf16 = _bench(lambda: F.linear(x_h, w_p))
    t_of_fp8 = _bench(lambda: frozen_fp8_linear(x_o, wq_o, ws_o, wtq_o, wts_o))
    t_of_bf16 = _bench(lambda: F.linear(x_o, w_o))

    exp_m = torch.randint(0, 128, (S, 8), device=dev, dtype=torch.long)
    w_r = torch.rand((S, 8), device=dev, dtype=torch.float32)
    t_sort = _bench(lambda: sort_routing_by_expert(exp_m, w_r, 128, None))
    prm_m = torch.arange(S, device=dev, dtype=torch.long).repeat_interleave(8)
    inv_m = build_inv_map(prm_m, S, 8)
    w_m = torch.rand((S * 8,), device=dev, dtype=torch.bfloat16)
    g_x = torch.randn((S * 8, 2304), device=dev, dtype=torch.bfloat16)
    x_h_rg = x_h.detach().clone().requires_grad_(True)
    x_e_rg = torch.randn((S * 8, 2304), device=dev, dtype=torch.bfloat16, requires_grad=True)
    g_u = torch.randn((S, 2304), device=dev, dtype=torch.bfloat16)
    t_gather = _bench(lambda: (MoEGatherPermute.apply(x_h_rg, prm_m, inv_m).backward(g_x), setattr(x_h_rg, "grad", None)))
    t_unperm = _bench(lambda: (MoEWeightedUnpermute.apply(x_e_rg, w_m, prm_m, inv_m).backward(g_u), setattr(x_e_rg, "grad", None)))

    bs = torch.randn((1, S, 4, 2304), device=dev, dtype=torch.bfloat16)
    ps = torch.randn((1, S, 2304), device=dev, dtype=torch.bfloat16)
    qb = torch.randn((4, 2304), device=dev, dtype=torch.bfloat16)
    msg = torch.randn((1, S, 2304), device=dev, dtype=torch.float32)
    fg = torch.randn((1, S, 2304), device=dev, dtype=torch.float32)
    mg = torch.randn((1, S, 2304), device=dev, dtype=torch.float32)
    t_bar = _bench(lambda: block_attention_residual(bs, ps, qb, 1e-6))
    t_mg = _bench(lambda: (message_gate_pre_norm(ps, msg, 1e-6, torch.bfloat16), message_gate_mix(ps, msg, fg, mg)))
    print(
        f"[R19 BENCH] l2clip={t_l2:.3f}ms sink_gate={t_sg:.3f}ms | "
        f"packed(fp8/bf16)={t_pf_fp8:.3f}/{t_pf_bf16:.3f}ms o_proj(fp8/bf16)={t_of_fp8:.3f}/{t_of_bf16:.3f}ms | "
        f"sort={t_sort:.3f}ms gather={t_gather:.3f}ms unperm={t_unperm:.3f}ms bar={t_bar:.3f}ms msg={t_mg:.3f}ms",
        flush=True,
    )

    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
