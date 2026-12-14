from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

from halo.kernels.block_attention_residual import block_attention_residual
from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_sink_scale_transpose_and_gate_mul,
    fused_unweighted_rms_norm,
)
from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad,
    fp8_grouped_dgrad_via_transpose,
    fp8_grouped_fwd,
    softcapped_swiglu_fp8,
)
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)
from halo.kernels.short_convolution import dynamic_short_conv, static_short_conv


def _bench(fn, warmup: int = 3, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)


def main() -> int:
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability(dev)
    print(f"[R22 GPU] {torch.cuda.get_device_name(dev)} SM={cap}", flush=True)
    torch.manual_seed(222)

    # 1. RLA dkv tile sweep + sliding vs global 8k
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

    def run_rla_fb():
        out, _ = relative_logit_attention_factorized(
            q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=1024, first_keys=fk, last_queries=lq
        )
        out.backward(gq)
        grads = (q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone(), rel.grad.detach().clone())
        q.grad = k.grad = v.grad = rel.grad = None
        return grads

    os.environ["HALO_INKLING_RLA_DKV_CFG"] = "32x64_w8_s2"
    ref_grads = run_rla_fb()
    dkv_res = []
    for cfg in ("32x64_w8_s2", "32x32_w4_s2", "32x32_w4_s1", "16x64_w4_s2"):
        os.environ["HALO_INKLING_RLA_DKV_CFG"] = cfg
        g_cfg = run_rla_fb()
        for a, b_t in zip(g_cfg, ref_grads, strict=True):
            assert (a.float() - b_t.float()).abs().max().item() < 5e-2, f"dkv {cfg} parity fail"
        ms = _bench(run_rla_fb, warmup=3, iters=6)
        dkv_res.append(f"{cfg}={ms:.3f}ms")
    os.environ.pop("HALO_INKLING_RLA_DKV_CFG", None)
    print(f"[R22 RLA_DKV] {' | '.join(dkv_res)}", flush=True)

    # Global 4k and 8k RLA fwd & fb
    fk_g4 = compute_first_keys(pos, None, 1, S)
    t_g4_f = _bench(lambda: relative_logit_attention_factorized(q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=None, first_keys=fk_g4, last_queries=lq)[0])
    t_g4_fb = _bench(lambda: (relative_logit_attention_factorized(q, k, v, rel, proj, pos, None, D**-0.5, sliding_window=None, first_keys=fk_g4, last_queries=lq)[0].backward(gq), setattr(q, "grad", None), setattr(k, "grad", None), setattr(v, "grad", None), setattr(rel, "grad", None)))

    def _bench_global_8k() -> tuple[float, float]:
        S8 = 8192
        q8 = torch.randn(1, H_Q, S8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k8 = torch.randn(1, H_KV, S8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v8 = torch.randn(1, H_KV, S8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rel8 = (torch.randn(1, S8, H_Q, R, device=dev) / 4).bfloat16().requires_grad_(True)
        pos8 = torch.arange(S8, device=dev).unsqueeze(0)
        fk_g8 = compute_first_keys(pos8, None, 1, S8)
        lq_g8 = compute_last_queries(pos8, 1, S8)
        gq8 = torch.randn_like(q8)
        tf = _bench(
            lambda: relative_logit_attention_factorized(
                q8, k8, v8, rel8, proj, pos8, None, D**-0.5, sliding_window=None, first_keys=fk_g8, last_queries=lq_g8
            )[0],
            warmup=2,
            iters=5,
        )
        tfb = _bench(
            lambda: (
                relative_logit_attention_factorized(
                    q8, k8, v8, rel8, proj, pos8, None, D**-0.5, sliding_window=None, first_keys=fk_g8, last_queries=lq_g8
                )[0].backward(gq8),
                setattr(q8, "grad", None),
                setattr(k8, "grad", None),
                setattr(v8, "grad", None),
                setattr(rel8, "grad", None),
            ),
            warmup=2,
            iters=5,
        )
        return tf, tfb

    t_g8_f, t_g8_fb = _bench_global_8k()
    torch.cuda.empty_cache()
    print(f"[R22 RLA_GLOBAL] 4k fwd={t_g4_f:.3f}ms fb={t_g4_fb:.3f}ms | 8k fwd={t_g8_f:.3f}ms fb={t_g8_fb:.3f}ms", flush=True)

    # 2. Grouped FP8 GEMM Showdown: E=128, M_total=32768 (approx 256/expert)
    E, M_TOT, H, I = 128, 32768, 2304, 1152
    counts = torch.full((E,), M_TOT // E, device=dev, dtype=torch.int32)
    counts[:8] += 8
    counts[8:16] -= 8
    ends = counts.cumsum(0, dtype=torch.int32)
    x_bf = torch.randn((M_TOT, H), device=dev, dtype=torch.bfloat16)
    w_gu = torch.randn((E, 2 * I, H), device=dev, dtype=torch.bfloat16) * 0.02
    w_dn = torch.randn((E, H, I), device=dev, dtype=torch.bfloat16) * 0.02
    q_gu = [cast_fp8_rows(w_gu[e]) for e in range(E)]
    w_gu8 = torch.stack([p[0] for p in q_gu]).contiguous()
    ws_gu = torch.stack([p[1] for p in q_gu]).contiguous()
    q_dn = [cast_fp8_rows(w_dn[e]) for e in range(E)]
    w_dn8 = torch.stack([p[0] for p in q_dn]).contiguous()
    ws_dn = torch.stack([p[1] for p in q_dn]).contiguous()

    x8, sx = cast_fp8_rows(x_bf)
    # Reference exact BF16 grouped output on first 512 rows
    ref_gu = torch.cat([x_bf[int(ends[e-1]) if e > 0 else 0 : int(ends[e])] @ w_gu[e].t() for e in range(2)], dim=0)

    gg_res = []
    for tile in ("64x128x128_4_3", "64x128x64_4_3", "64x128x64_4_4", "64x64x64_4_4", "128x128x64_8_3"):
        os.environ["HALO_INKLING_FP8_GROUPED_BACKEND"] = "triton"
        os.environ["HALO_INKLING_FP8_GROUPED_TILE"] = tile
        out_t = fp8_grouped_fwd(x8, sx, w_gu8, ws_gu, ends)
        re = _rel_err(out_t[: ends[1]], ref_gu)
        ms_gu = _bench(lambda: fp8_grouped_fwd(x8, sx, w_gu8, ws_gu, ends))
        act8, s_act = softcapped_swiglu_fp8(out_t, 30.0, 30.0)
        ms_dn = _bench(lambda: fp8_grouped_fwd(act8, s_act, w_dn8, ws_dn, ends))
        gg_res.append(f"{tile}=({ms_gu:.3f}+{ms_dn:.3f}={ms_gu+ms_dn:.3f}ms,err={re:.4f})")

    for smm_mode in ("scaled_mm", "scaled_mm_fast"):
        try:
            os.environ["HALO_INKLING_FP8_GROUPED_BACKEND"] = smm_mode
            out_s = fp8_grouped_fwd(x8, sx, w_gu8, ws_gu, ends)
            re = _rel_err(out_s[: ends[1]], ref_gu)
            ms_gu = _bench(lambda: fp8_grouped_fwd(x8, sx, w_gu8, ws_gu, ends))
            act8, s_act = softcapped_swiglu_fp8(out_s, 30.0, 30.0)
            ms_dn = _bench(lambda: fp8_grouped_fwd(act8, s_act, w_dn8, ws_dn, ends))
            gg_res.append(f"{smm_mode}=({ms_gu:.3f}+{ms_dn:.3f}={ms_gu+ms_dn:.3f}ms,err={re:.4f})")
        except Exception as exc:
            gg_res.append(f"{smm_mode}=ERR({type(exc).__name__})")

    os.environ["HALO_INKLING_FP8_GROUPED_BACKEND"] = "triton"
    os.environ["HALO_INKLING_FP8_GROUPED_TILE"] = "64x128x128_4_3"
    # dgrad benchmark: direct vs transpose
    dy_bf = torch.randn((M_TOT, 2 * I), device=dev, dtype=torch.bfloat16)
    dy8, sy = cast_fp8_rows(dy_bf)
    w_gu_t_ready = w_gu8.transpose(1, 2).contiguous()
    ids = torch.repeat_interleave(torch.arange(E, device=dev, dtype=torch.int32), counts)
    ms_dg_direct = _bench(lambda: fp8_grouped_dgrad(dy8, sy, w_gu_t_ready, ends))
    ms_dg_trans = _bench(lambda: fp8_grouped_dgrad_via_transpose(dy_bf, w_gu8, ws_gu, ends, ids, w_t=w_gu_t_ready))
    print(f"[R22 GROUPED_FWD] {' | '.join(gg_res)}", flush=True)
    print(f"[R22 GROUPED_DGRAD] direct={ms_dg_direct:.3f}ms via_transpose={ms_dg_trans:.3f}ms", flush=True)

    # 3. 1-Visit Op Breakdown (seq=4096)
    H_L, S_L = 2304, 4096
    hs = torch.randn((1, S_L, H_L), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_q = torch.randn((H_L, H_L), device=dev, dtype=torch.bfloat16) * 0.02
    w_kv = torch.randn((1024, H_L), device=dev, dtype=torch.bfloat16) * 0.02
    w_rel = torch.randn((H_Q * R, H_L), device=dev, dtype=torch.bfloat16) * 0.02
    w_sink = torch.randn((H_Q, H_L), device=dev, dtype=torch.bfloat16) * 0.02
    sw_k = torch.randn((4, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dw_k = torch.randn((1, S_L, H_KV, 4), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sw_v = torch.randn((1024, 4), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sw_post = torch.randn((H_L, 4), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_kv = torch.randn((1, S_L, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_qh = torch.randn((1, S_L, H_Q, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    g_post = torch.randn_like(hs)
    g_kv = torch.randn_like(x_kv)
    g_qh = torch.randn_like(x_qh)

    t_rn = _bench(lambda: fused_unweighted_rms_norm(hs, 1e-6))
    t_rn_fb = _bench(lambda: (fused_unweighted_rms_norm(hs, 1e-6).backward(g_post), setattr(hs, "grad", None)))
    t_qmm = _bench(lambda: F.linear(hs, w_q))
    t_kvmm = _bench(lambda: F.linear(hs, w_kv))
    t_relmm = _bench(lambda: F.linear(hs, w_rel))
    t_sinkmm = _bench(lambda: F.linear(hs, w_sink))
    t_dyn = _bench(lambda: dynamic_short_conv(x_kv, dw_k, sw_k, num_heads=H_KV, position_ids=pos, apply_restart_mask=True))
    t_dyn_fb = _bench(lambda: (dynamic_short_conv(x_kv, dw_k, sw_k, num_heads=H_KV, position_ids=pos, apply_restart_mask=True).backward(g_kv), setattr(x_kv, "grad", None), setattr(dw_k, "grad", None), setattr(sw_k, "grad", None)))
    t_st_kv = _bench(lambda: static_short_conv(x_kv, sw_v, None, position_ids=pos, apply_restart_mask=True))
    t_st_post = _bench(lambda: static_short_conv(hs, sw_post, None, position_ids=pos, apply_restart_mask=True))
    t_st_post_fb = _bench(lambda: (static_short_conv(hs, sw_post, None, position_ids=pos, apply_restart_mask=True).backward(g_post), setattr(hs, "grad", None), setattr(sw_post, "grad", None)))
    t_l2 = _bench(lambda: fused_l2_clip(x_qh, None, 1.0))
    t_l2_fb = _bench(lambda: (fused_l2_clip(x_qh, None, 1.0).backward(g_qh), setattr(x_qh, "grad", None)))

    lse_t = torch.randn((1, H_Q, S_L), device=dev, dtype=torch.float32)
    out_t = torch.randn((1, H_Q, S_L, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sinks_t = torch.randn((1, H_Q, 1, 1), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gate_t = torch.randn((1, S_L, H_Q * D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    t_ssg = _bench(lambda: fused_sink_scale_transpose_and_gate_mul(out_t, lse_t, sinks_t, gate_t))

    blocks_t = torch.randn((1, S_L, 6, H_L), device=dev, dtype=torch.bfloat16, requires_grad=True)
    partial_t = torch.randn((1, S_L, H_L), device=dev, dtype=torch.bfloat16, requires_grad=True)
    q_res = torch.randn((3, H_L), device=dev, dtype=torch.float32, requires_grad=True)
    t_bar = _bench(lambda: block_attention_residual(blocks_t, partial_t, q_res, 1e-6))
    t_bar_fb = _bench(lambda: (block_attention_residual(blocks_t, partial_t, q_res, 1e-6).sum().backward(), setattr(blocks_t, "grad", None), setattr(partial_t, "grad", None), setattr(q_res, "grad", None)))

    # MoE non-GEMM ops
    toks = torch.randn((S_L, H_L), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sel_e = torch.randint(0, E, (S_L, 8), device=dev, dtype=torch.int32)
    rw = torch.rand((S_L, 8), device=dev, dtype=torch.bfloat16, requires_grad=True)
    t_sort = _bench(lambda: sort_routing_by_expert(sel_e, rw, E, None))
    sorted_idx, rw_sorted, _, _, inv_map = sort_routing_by_expert(sel_e, rw, E, None)
    t_gath = _bench(lambda: MoEGatherPermute.apply(toks, sorted_idx, inv_map))
    t_cast = _bench(lambda: cast_fp8_rows(x_bf))
    t_swiglu = _bench(lambda: softcapped_swiglu_fp8(dy_bf, 30.0, 30.0))
    t_unperm = _bench(lambda: MoEWeightedUnpermute.apply(x_bf, rw_sorted, sorted_idx, inv_map))

    print(
        f"[R22 OP_1V] rms={t_rn:.3f}/{t_rn_fb:.3f}ms qmm={t_qmm:.3f} kvmm={t_kvmm:.3f} relmm={t_relmm:.3f} sinkmm={t_sinkmm:.3f} "
        f"dyn_conv={t_dyn:.3f}/{t_dyn_fb:.3f} st_kv={t_st_kv:.3f} st_post={t_st_post:.3f}/{t_st_post_fb:.3f} "
        f"l2={t_l2:.3f}/{t_l2_fb:.3f} ssg={t_ssg:.3f} bar={t_bar:.3f}/{t_bar_fb:.3f}",
        flush=True,
    )
    print(
        f"[R22 MOE_1V] sort={t_sort:.3f} gather={t_gath:.3f} cast={t_cast:.3f} swiglu={t_swiglu:.3f} unperm={t_unperm:.3f}",
        flush=True,
    )
    os.environ.pop("HALO_INKLING_FP8_GROUPED_BACKEND", None)
    os.environ.pop("HALO_INKLING_FP8_GROUPED_TILE", None)
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
