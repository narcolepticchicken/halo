"""CUDA parity and microbenchmark checks for R17b sink-scale+gate, packed projections, and FP8 tile shapes."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from halo.kernels.inkling2_attention_ops import (
    fused_sigmoid_gate_mul,
    fused_sink_scale_and_transpose,
    fused_sink_scale_transpose_and_gate_mul,
)
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, fp8_grouped_dgrad, fp8_grouped_dgrad_bf16, fp8_grouped_fwd
from halo.kernels.lowp.frozen_fp8_triton import fp8_grouped_dgrad_kernel, fp8_grouped_fwd_kernel


def _bench(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    print(f"[R17b GPU] {torch.cuda.get_device_name(device)} SM={cap}", flush=True)

    torch.manual_seed(178)
    b, h, q, d = 1, 24, 4096, 128
    out = torch.randn((b, h, q, d), device=device, dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((b, h, q), device=device, dtype=torch.float32, requires_grad=True)
    sinks_leaf = torch.randn((b, q, 8544), device=device, dtype=torch.bfloat16, requires_grad=True)
    sinks = sinks_leaf.narrow(-1, 6528, h).transpose(1, 2).unsqueeze(-1)
    gate_leaf = torch.randn((b, q, 8544), device=device, dtype=torch.bfloat16, requires_grad=True)
    gate = gate_leaf.narrow(-1, 3456, h * d)

    ref = fused_sigmoid_gate_mul(
        fused_sink_scale_and_transpose(out, lse, sinks).reshape(b, q, h * d), gate
    ).view(b, q, h, d)
    got = fused_sink_scale_transpose_and_gate_mul(out, lse, sinks, gate)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    dout = torch.randn_like(got)
    ref_g = torch.autograd.grad(ref, (out, lse, sinks_leaf, gate_leaf), dout)
    got_g = torch.autograd.grad(got, (out, lse, sinks_leaf, gate_leaf), dout)
    for g, r in zip(got_g, ref_g, strict=True):
        torch.testing.assert_close(g.float(), r.float(), rtol=3e-2, atol=3e-2)

    sep_ms = _bench(
        lambda: fused_sigmoid_gate_mul(fused_sink_scale_and_transpose(out, lse, sinks).reshape(b, q, h * d), gate)
    )
    fus_ms = _bench(lambda: fused_sink_scale_transpose_and_gate_mul(out, lse, sinks, gate))
    print(f"[R17b BENCH] sink+gate separate={sep_ms:.3f}ms fused={fus_ms:.3f}ms", flush=True)

    # Benchmark packed attention slab [4096, 2048] @ [8544, 2048].T: BF16 F.linear vs FP8 _scaled_mm
    x_proj = torch.randn((4096, 2048), device=device, dtype=torch.bfloat16)
    w_proj = torch.randn((8544, 2048), device=device, dtype=torch.bfloat16)
    w_proj8, s_wproj = cast_fp8_rows(w_proj)
    s_wproj_row = s_wproj.view(1, -1)
    bf16_proj_ms = _bench(lambda: F.linear(x_proj, w_proj))

    def _run_scaled():
        x8, sx = cast_fp8_rows(x_proj)
        return torch._scaled_mm(
            x8, w_proj8.t(), scale_a=sx.view(-1, 1), scale_b=s_wproj_row, out_dtype=torch.bfloat16, use_fast_accum=False
        )

    def _run_scaled_fast():
        x8, sx = cast_fp8_rows(x_proj)
        return torch._scaled_mm(
            x8, w_proj8.t(), scale_a=sx.view(-1, 1), scale_b=s_wproj_row, out_dtype=torch.bfloat16, use_fast_accum=True
        )

    smm_slow_ms = _bench(_run_scaled)
    smm_fast_ms = _bench(_run_scaled_fast)
    print(
        f"[R17b BENCH] packed_proj(4096x2048->6552) bf16={bf16_proj_ms:.3f}ms "
        f"fp8_slow={smm_slow_ms:.3f}ms fp8_fast={smm_fast_ms:.3f}ms",
        flush=True,
    )

    # Compare FP8 grouped GEMM tile shapes on this GPU
    e_full, m_full, k_full, n_full = 128, 32768, 2048, 2048
    ends = torch.arange(1, e_full + 1, device=device, dtype=torch.int32) * (m_full // e_full)
    x8_g = torch.zeros((m_full, k_full), device=device, dtype=torch.float8_e4m3fn)
    sx_g = torch.ones((m_full,), device=device, dtype=torch.float32)
    w8_g = torch.zeros((e_full, n_full, k_full), device=device, dtype=torch.float8_e4m3fn)
    ws_g = torch.ones((e_full, n_full), device=device, dtype=torch.float32)
    out_g = torch.empty((m_full, n_full), device=device, dtype=torch.bfloat16)

    def _bench_tile(bm, bn, bk, nw, st):
        grid = ((m_full // bm + e_full) * (n_full // bn),)
        return _bench(
            lambda: fp8_grouped_fwd_kernel[grid](
                x8_g, sx_g, w8_g, ws_g, ends, out_g, E=e_full, E_PAD=128, N=n_full, K=k_full, BM=bm, BN=bn, BK=bk, num_warps=nw, num_stages=st
            )
        )

    t_64_128_w4 = _bench_tile(64, 128, 128, 4, 3)
    t_64_128_w8 = _bench_tile(64, 128, 128, 8, 3)
    t_128_128_w8 = _bench_tile(128, 128, 64, 8, 3)
    dy_bf = torch.randn((m_full, n_full), device=device, dtype=torch.bfloat16)
    dgrad_bf16_ms = _bench(lambda: fp8_grouped_dgrad_bf16(dy_bf, w8_g, ws_g, ends))
    dgrad_fp8_ms = _bench(lambda: fp8_grouped_dgrad(x8_g, sx_g, w8_g, ends))
    _ = fp8_grouped_fwd, fp8_grouped_dgrad_kernel
    print(
        f"[R17b BENCH] grouped_tile 64x128x128_w4={t_64_128_w4:.3f}ms "
        f"64x128x128_w8={t_64_128_w8:.3f}ms 128x128x64_w8={t_128_128_w8:.3f}ms "
        f"dgrad_bf16={dgrad_bf16_ms:.3f}ms dgrad_fp8={dgrad_fp8_ms:.3f}ms",
        flush=True,
    )
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
