from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import frozen_fp8_grouped_mm, frozen_fp8_permute_grouped_mm
from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad,
    fp8_grouped_dgrad_bf16,
    fp8_grouped_dgrad_via_transpose,
    frozen_fp8_linear,
    quantize_linear_weight_fp8,
    transpose_fp8_3d,
)
from halo.kernels.moe_permute import MoEGatherPermute, build_inv_map


def _bench(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _make_grouped(m_total: int, num_experts: int, n_out: int, k_in: int, device: torch.device):
    counts = torch.full((num_experts,), m_total // num_experts, dtype=torch.int32, device=device)
    counts[: m_total % num_experts] += 1
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    ids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int32, device=device), counts)
    w = (torch.randn(num_experts, n_out, k_in, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w_q, w_s = cast_fp8_rows(w.view(-1, k_in))
    return w, w_q.view(num_experts, n_out, k_in), w_s.view(num_experts, n_out), offs, ids


def main() -> int:
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)
    print(f"[R18 GPU] {torch.cuda.get_device_name(device)} SM={cap}", flush=True)

    num_experts, m_total, n_out, k_in = 128, 32768, 2304, 2304
    w, w_q, w_s, offs, ids = _make_grouped(m_total, num_experts, n_out, k_in, device)
    dy = torch.randn(m_total, n_out, device=device, dtype=torch.bfloat16)

    w_t = transpose_fp8_3d(w_q)
    assert torch.equal(w_t.view(torch.uint8), w_q.transpose(1, 2).contiguous().view(torch.uint8))

    dx_t = fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids)
    dx_cached = fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids, w_t=w_t)
    dx_bf16 = fp8_grouped_dgrad_bf16(dy, w_q, w_s, offs)
    rel = (dx_t.float() - dx_bf16.float()).norm() / dx_bf16.float().norm().clamp_min(1e-6)
    assert rel.item() < 0.03, f"dgrad rel diff too high: {rel.item()}"
    assert torch.allclose(dx_t.float(), dx_cached.float(), atol=1e-3, rtol=1e-3)

    t_tpose = _bench(lambda: transpose_fp8_3d(w_q))
    t_via_tpose = _bench(lambda: fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids))
    t_cached = _bench(lambda: fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids, w_t=w_t))
    t_bf16 = _bench(lambda: fp8_grouped_dgrad_bf16(dy, w_q, w_s, offs))
    t_fp8_old = _bench(lambda: fp8_grouped_dgrad(*cast_fp8_rows(dy, ids, w_s), w_q, offs))
    print(
        f"[R18 BENCH] dgrad(32768x2304->2304) tpose={t_tpose:.3f}ms via_tpose={t_via_tpose:.3f}ms "
        f"cached_wt={t_cached:.3f}ms bf16={t_bf16:.3f}ms old_fp8={t_fp8_old:.3f}ms",
        flush=True,
    )

    t_rows, top_k = 4096, 8
    sorted_token_idx = torch.randperm(m_total, device=device) // top_k
    inv_map = build_inv_map(sorted_token_idx, t_rows, top_k)
    tokens_a = torch.randn(t_rows, k_in, device=device, dtype=torch.bfloat16, requires_grad=True)
    tokens_b = tokens_a.detach().clone().requires_grad_(True)
    y_a = frozen_fp8_permute_grouped_mm(tokens_a, sorted_token_idx, inv_map, w_q, w_s, offs, ids)
    y_a.backward(dy)
    y_b = frozen_fp8_grouped_mm(MoEGatherPermute.apply(tokens_b, sorted_token_idx, inv_map), w_q, w_s, offs, ids)
    y_b.backward(dy)
    assert torch.allclose(y_a.float(), y_b.float(), atol=2e-2, rtol=2e-2)
    grad_rel = (tokens_a.grad.float() - tokens_b.grad.float()).norm() / tokens_b.grad.float().norm().clamp_min(1e-6)
    assert grad_rel.item() < 0.03, f"permute_grouped_mm grad rel diff too high: {grad_rel.item()}"

    t_perm_fused = _bench(
        lambda: frozen_fp8_permute_grouped_mm(tokens_a, sorted_token_idx, inv_map, w_q, w_s, offs, ids)
    )
    t_perm_sep = _bench(
        lambda: frozen_fp8_grouped_mm(MoEGatherPermute.apply(tokens_b, sorted_token_idx, inv_map), w_q, w_s, offs, ids)
    )
    print(f"[R18 BENCH] moe_gate_up fwd sep={t_perm_sep:.3f}ms fused_q_perm={t_perm_fused:.3f}ms", flush=True)

    w_proj = torch.randn(8576, 2304, device=device, dtype=torch.bfloat16)
    x_proj = torch.randn(4096, 2304, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x_proj.detach().clone().requires_grad_(True)
    grad_proj = torch.randn(4096, 8576, device=device, dtype=torch.bfloat16)
    w_pq, w_ps, wt_pq, wt_ps = quantize_linear_weight_fp8(w_proj)
    yp = frozen_fp8_linear(x_proj, w_pq, w_ps, wt_pq, wt_ps, fallback_weight=w_proj)
    yp.backward(grad_proj)
    yr = F.linear(x_ref, w_proj)
    yr.backward(grad_proj)
    fwd_rel = (yp.float() - yr.float()).norm() / yr.float().norm().clamp_min(1e-6)
    bwd_rel = (x_proj.grad.float() - x_ref.grad.float()).norm() / x_ref.grad.float().norm().clamp_min(1e-6)
    xq_ref, xs_ref = cast_fp8_rows(x_ref.detach())
    y_qref = (xq_ref.float() * xs_ref.unsqueeze(1)) @ (w_pq.float() * w_ps.t()).t()
    qref_rel = (yp.float() - y_qref).norm() / y_qref.norm().clamp_min(1e-6)
    print(
        f"[R18 PARITY] packed_proj fwd_rel={fwd_rel.item():.4f} bwd_rel={bwd_rel.item():.4f} "
        f"qref_rel={qref_rel.item():.4f}",
        flush=True,
    )
    assert qref_rel.item() < 0.005, f"qref_rel={qref_rel.item()}"
    assert fwd_rel.item() < 0.06 and bwd_rel.item() < 0.06, f"fwd_rel={fwd_rel.item()} bwd_rel={bwd_rel.item()}"

    t_lin_bf16 = _bench(lambda: F.linear(x_ref, w_proj))
    t_lin_fp8 = _bench(lambda: frozen_fp8_linear(x_proj, w_pq, w_ps, wt_pq, wt_ps))
    print(f"[R18 BENCH] packed_proj_fwd(4096x2304->8576) bf16={t_lin_bf16:.3f}ms fp8={t_lin_fp8:.3f}ms", flush=True)

    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
