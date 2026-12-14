"""CUDA parity and microbenchmark checks for R17 frozen E4M3 MoE experts and grouped FP8 GEMMs."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import frozen_fp8_grouped_mm, frozen_fp8_swiglu_down, grouped_mm
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, fp8_grouped_dgrad, fp8_grouped_fwd, softcapped_swiglu_fp8
from halo.kernels.softcapped_swiglu import packed_softcapped_swiglu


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
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    print(f"[R17 GPU] {torch.cuda.get_device_name(device)} SM={cap}", flush=True)

    torch.manual_seed(170)
    experts, k_dim, mid, out_dim = 16, 512, 512, 512
    counts = torch.randint(4, 96, (experts,), device=device, dtype=torch.int32)
    counts[3] = 0
    ends = counts.cumsum(0, dtype=torch.int32)
    rows = int(ends[-1].item())
    ids = torch.repeat_interleave(torch.arange(experts, device=device, dtype=torch.int64), counts)

    x_ref = (torch.randn(rows, k_dim, device=device, dtype=torch.bfloat16) * 0.35).requires_grad_()
    x_fp8 = x_ref.detach().clone().requires_grad_()
    w1_bf16 = torch.randn(experts, 2 * mid, k_dim, device=device, dtype=torch.bfloat16) * 0.25
    w2_bf16 = torch.randn(experts, out_dim, mid, device=device, dtype=torch.bfloat16) * 0.25
    w1_fp8, s1 = cast_fp8_rows(w1_bf16)
    w2_fp8, s2 = cast_fp8_rows(w2_bf16)

    c_g, c_u = 16.0, 16.0
    gu_ref = grouped_mm(x_ref, w1_bf16.transpose(1, 2), offs=ends)
    h_ref = packed_softcapped_swiglu(gu_ref, c_g, c_u)
    y_ref = grouped_mm(h_ref, w2_bf16.transpose(1, 2), offs=ends)

    gu_fp8 = frozen_fp8_grouped_mm(x_fp8, w1_fp8, s1, ends, ids)
    y_fp8 = frozen_fp8_swiglu_down(gu_fp8, w2_fp8, s2, ends, ids, c_g, c_u)

    rel_fwd = (y_fp8 - y_ref).float().norm() / y_ref.float().norm().clamp_min(1e-6)
    dout = torch.randn_like(y_ref)
    dx_ref = torch.autograd.grad(y_ref, x_ref, dout)[0]
    dx_fp8 = torch.autograd.grad(y_fp8, x_fp8, dout)[0]
    rel_bwd = (dx_fp8 - dx_ref).float().norm() / dx_ref.float().norm().clamp_min(1e-6)
    print(f"[R17 GPU] parity rel_fwd={rel_fwd.item():.4f} rel_bwd={rel_bwd.item():.4f}", flush=True)
    assert rel_fwd.item() < 0.09 and rel_bwd.item() < 0.11

    # Realistic 4k MoE visit microbenchmark: E=128, M=32768 (256 rows/expert), K=2048, N=2048 / 1024
    e_full, m_full, k_full, h_full = 128, 32768, 2048, 1024
    ends_full = torch.arange(1, e_full + 1, device=device, dtype=torch.int32) * (m_full // e_full)
    ids_full = torch.arange(m_full, device=device, dtype=torch.int64) // (m_full // e_full)
    x_f = torch.randn(m_full, k_full, device=device, dtype=torch.bfloat16)
    gu_f = torch.randn(m_full, 2 * h_full, device=device, dtype=torch.bfloat16)
    w_f = torch.randn(e_full, 2 * h_full, k_full, device=device, dtype=torch.bfloat16)
    w8_f, ws_f = cast_fp8_rows(w_f)
    x8_f, xs_f = cast_fp8_rows(x_f)

    if cap == (9, 0):
        bf16_ms = _bench(lambda: F.grouped_mm(x_f, w_f.transpose(1, 2), offs=ends_full))
        smm_ms = _bench(
            lambda: F.scaled_grouped_mm(
                x8_f, w8_f.mT, xs_f, F.ScalingType.RowWise, ws_f, F.ScalingType.RowWise, offs=ends_full, output_dtype=torch.bfloat16, use_fast_accum=False
            )
        )
        smm_fast_ms = _bench(
            lambda: F.scaled_grouped_mm(
                x8_f, w8_f.mT, xs_f, F.ScalingType.RowWise, ws_f, F.ScalingType.RowWise, offs=ends_full, output_dtype=torch.bfloat16, use_fast_accum=True
            )
        )
        print(f"[R17 BENCH SM90] bf16_gmm={bf16_ms:.3f}ms scaled_gmm_slow={smm_ms:.3f}ms scaled_gmm_fast={smm_fast_ms:.3f}ms", flush=True)
    tri_fwd_ms = _bench(lambda: fp8_grouped_fwd(x8_f, xs_f, w8_f, ws_f, ends_full))
    tri_dgrad_ms = _bench(lambda: fp8_grouped_dgrad(x8_f, xs_f, w8_f, ends_full))
    cast_ms = _bench(lambda: cast_fp8_rows(x_f))
    cast_fold_ms = _bench(lambda: cast_fp8_rows(x_f, ids_full, ws_f))
    swfp8_ms = _bench(lambda: softcapped_swiglu_fp8(gu_f, 16.0, 16.0))
    print(
        f"[R17 BENCH] triton_fp8_fwd={tri_fwd_ms:.3f}ms triton_fp8_dgrad={tri_dgrad_ms:.3f}ms "
        f"cast_fp8={cast_ms:.3f}ms cast_fold={cast_fold_ms:.3f}ms swiglu_fp8={swfp8_ms:.3f}ms",
        flush=True,
    )
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
