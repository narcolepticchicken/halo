"""GPU parity, CUDAGraph dynamic-routing replay, and microbench for active-expert/persistent FP8 MoE kernels."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

import torch

from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad,
    fp8_grouped_dgrad_via_transpose,
    fp8_grouped_fwd,
    transpose_fp8_3d,
)


@contextmanager
def _fp8_env(backend: str, tile: str = ""):
    prev_b = os.environ.get("HALO_INKLING_FP8_GROUPED_BACKEND")
    prev_t = os.environ.get("HALO_INKLING_FP8_GROUPED_TILE")
    os.environ["HALO_INKLING_FP8_GROUPED_BACKEND"] = backend
    if tile:
        os.environ["HALO_INKLING_FP8_GROUPED_TILE"] = tile
    else:
        os.environ.pop("HALO_INKLING_FP8_GROUPED_TILE", None)
    try:
        yield
    finally:
        if prev_b is None:
            os.environ.pop("HALO_INKLING_FP8_GROUPED_BACKEND", None)
        else:
            os.environ["HALO_INKLING_FP8_GROUPED_BACKEND"] = prev_b
        if prev_t is None:
            os.environ.pop("HALO_INKLING_FP8_GROUPED_TILE", None)
        else:
            os.environ["HALO_INKLING_FP8_GROUPED_TILE"] = prev_t


def _make_skewed_routing(seed: int, rows: int, num_experts: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed)
    probs = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    # 40% empty experts, Zipf-like skew on active experts
    active = max(1, int(num_experts * 0.6))
    perm = torch.randperm(num_experts, generator=gen, device=device)[:active]
    weights = 1.0 / (torch.arange(active, device=device, dtype=torch.float32) + 1.0) ** 0.8
    probs[perm] = weights / weights.sum()
    counts = torch.multinomial(probs, rows, replacement=True, generator=gen).bincount(minlength=num_experts).to(torch.int32)
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    ids = torch.repeat_interleave(torch.arange(num_experts, device=device, dtype=torch.int32), counts)
    return ends, ids, int((counts == 0).sum().item())


def _bench(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def _verify_modes(dev: torch.device) -> None:
    torch.manual_seed(251)
    e_num, rows, n_out, k_in = 128, 8192, 2304, 1536
    ends, ids, empty = _make_skewed_routing(11, rows, e_num, dev)
    w_bf = torch.randn((e_num, n_out, k_in), device=dev, dtype=torch.bfloat16) * 0.02
    w_q, w_s = cast_fp8_rows(w_bf.view(-1, k_in))
    w_q = w_q.view(e_num, n_out, k_in)
    w_s = w_s.view(e_num, n_out)
    w_t = transpose_fp8_3d(w_q)

    x = torch.randn((rows, k_in), device=dev, dtype=torch.bfloat16)
    x8, sx = cast_fp8_rows(x)
    dy = torch.randn((rows, n_out), device=dev, dtype=torch.bfloat16)
    dy8, sy = cast_fp8_rows(dy, ids, w_s)

    with _fp8_env("legacy", "64x128x128_4_3"):
        ref_fwd = fp8_grouped_fwd(x8, sx, w_q, w_s, ends)
        ref_dgrad = fp8_grouped_dgrad(dy8, sy, w_q, ends)

    modes = [
        ("exact", "64x128x128_4_3"),
        ("persistent", "64x128x128_4_3"),
        ("exact", "32x128x128_4_3"),
        ("persistent", "32x128x128_4_3"),
    ]
    if torch.cuda.get_device_capability(dev) == (9, 0):
        modes.append(("scaled_mm", ""))
        modes.append(("scaled_mm_fast", ""))

    for backend, tile in modes:
        with _fp8_env(backend, tile):
            got_fwd = fp8_grouped_fwd(x8, sx, w_q, w_s, ends)
            rel_fwd = (got_fwd.float() - ref_fwd.float()).norm().item() / max(ref_fwd.float().norm().item(), 1e-6)
            assert rel_fwd < 2e-2, f"fwd mismatch {backend}/{tile}: {rel_fwd}"
            if not backend.startswith("scaled_mm"):
                got_dgrad = fp8_grouped_dgrad(dy8, sy, w_q, ends)
                rel_dg = (got_dgrad.float() - ref_dgrad.float()).norm().item() / max(ref_dgrad.float().norm().item(), 1e-6)
                tol_dg = 1e-4 if tile.startswith("64x") else 5e-3
                assert rel_dg < tol_dg, f"dgrad mismatch {backend}/{tile}: {rel_dg}"
        print(f"[R25_MOE PARITY empty={empty}/{e_num}] {backend} {tile or 'cublas'} fwd_rel={rel_fwd:.2e}", flush=True)

    # CUDAGraph replay with changing routing (`ends`) across steps!
    for backend in ("exact", "persistent"):
        ends1, _, _ = _make_skewed_routing(101, rows, e_num, dev)
        ends2, _, _ = _make_skewed_routing(202, rows, e_num, dev)
        static_ends = ends1.clone()
        static_x8 = x8.clone()
        static_sx = sx.clone()
        with _fp8_env(backend, "64x128x128_4_3"):
            # Warmup pre-allocates scratch
            _ = fp8_grouped_fwd(static_x8, static_sx, w_q, w_s, static_ends)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = fp8_grouped_fwd(static_x8, static_sx, w_q, w_s, static_ends)
            # Replay with new routing ends2
            static_ends.copy_(ends2)
            g.replay()
            torch.cuda.synchronize()
            eager_out2 = fp8_grouped_fwd(static_x8, static_sx, w_q, w_s, ends2)
            rel_cg = (static_out.float() - eager_out2.float()).norm().item() / max(eager_out2.float().norm().item(), 1e-6)
            assert rel_cg == 0.0, f"CUDAGraph dynamic routing mismatch ({backend}): {rel_cg}"
            print(f"[R25_MOE CUDAGRAPH {backend}] dynamic_routing_rel={rel_cg:.2e}", flush=True)

    # Benchmark realistic MoE regimes
    for rows_b in (8192, 32768):
        ends_b, ids_b, empty_b = _make_skewed_routing(33, rows_b, e_num, dev)
        x_b = torch.randn((rows_b, k_in), device=dev, dtype=torch.bfloat16)
        x8_b, sx_b = cast_fp8_rows(x_b)
        dy_b = torch.randn((rows_b, n_out), device=dev, dtype=torch.bfloat16)
        dy8_b, sy_b = cast_fp8_rows(dy_b, ids_b, w_s)
        results = []
        for backend, tile in [("legacy", "64x128x128_4_3")] + modes:
            with _fp8_env(backend, tile):
                ms = _bench(lambda: fp8_grouped_fwd(x8_b, sx_b, w_q, w_s, ends_b))
                results.append(f"{backend}:{tile or 'cublas'}={ms:.3f}ms")
        dg_results = []
        for backend, tile in [("legacy", "64x128x128_4_3"), ("exact", "64x128x128_4_3"), ("persistent", "64x128x128_4_3")]:
            with _fp8_env(backend, tile):
                ms_d = _bench(lambda: fp8_grouped_dgrad(dy8_b, sy_b, w_q, ends_b))
                ms_t = _bench(lambda: fp8_grouped_dgrad_via_transpose(dy_b, w_q, w_s, ends_b, ids_b, w_t=w_t))
                dg_results.append(f"{backend}(direct={ms_d:.3f}/wt={ms_t:.3f})")
        print(f"[R25_MOE BENCH rows={rows_b} empty={empty_b}/{e_num}] FWD: " + ", ".join(results), flush=True)
        print(f"[R25_MOE BENCH rows={rows_b}] DGRAD: " + ", ".join(dg_results), flush=True)


def main() -> int:
    dev = torch.device("cuda")
    print(f"[R25_MOE GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)
    _verify_modes(dev)
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
