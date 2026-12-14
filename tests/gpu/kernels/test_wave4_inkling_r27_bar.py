"""GPU parity and latency verification for R27 BlockAttentionResidual, MessageGate, and RLA backward."""

from __future__ import annotations

import time

import torch
import triton

from halo.kernels.block_attention_residual import (
    _eager_block_attention_residual,
    block_attention_residual,
    message_gate_mix,
    message_gate_pre_norm,
)
from halo.kernels.inkling2_attention_ops import fused_weighted_rms_norm
from halo.kernels.lowp.frozen_fp8 import _build_tile_table, cast_fp8_rows
from halo.kernels.lowp.frozen_fp8_triton import fp8_grouped_fwd_exact_kernel


def _bench(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def main() -> int:
    dev = torch.device("cuda")
    torch.manual_seed(27)
    t_tok, m_prev, n_q, hidden = 4096, 7, 1, 2304

    blocks = torch.randn((t_tok, m_prev, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    partial = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn((n_q, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn((t_tok, n_q, hidden), device=dev, dtype=torch.bfloat16)

    out_f = block_attention_residual(blocks, partial, query, eps=1e-6)
    gf = torch.autograd.grad(out_f, (blocks, partial, query), grad_outputs=dy, only_inputs=True)

    br = blocks.detach().clone().requires_grad_(True)
    pr = partial.detach().clone().requires_grad_(True)
    qr = query.detach().clone().requires_grad_(True)
    out_r = _eager_block_attention_residual(br, pr, qr, eps=1e-6)
    gr = torch.autograd.grad(out_r, (br, pr, qr), grad_outputs=dy, only_inputs=True)

    rels = [(a.float() - c.float()).norm().item() / max(c.float().norm().item(), 1e-6) for a, c in zip(gf, gr, strict=True)]
    out_rel = (out_f.float() - out_r.float()).norm().item() / max(out_r.float().norm().item(), 1e-6)
    assert out_rel < 5e-3 and max(rels) < 5e-3, f"BlockAttnRes parity fail: out={out_rel}, grads={rels}"

    def _bar_step():
        o = block_attention_residual(blocks, partial, query, eps=1e-6)
        torch.autograd.grad(o, (blocks, partial, query), grad_outputs=dy, only_inputs=True)

    bar_ms = _bench(_bar_step)

    # MessageGate PreNorm & Mix parity
    h = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    fg = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    mg = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)

    pn = message_gate_pre_norm(h, m, eps=1e-6, out_dtype=torch.bfloat16)
    dpn = torch.randn_like(pn)
    g_pn = torch.autograd.grad(pn, (h, m), grad_outputs=dpn, only_inputs=True)

    hr, mr = h.detach().clone().requires_grad_(True), m.detach().clone().requires_grad_(True)
    pn_ref = torch.cat(
        [
            torch.nn.functional.rms_norm(hr.float(), (hidden,), eps=1e-6),
            torch.nn.functional.rms_norm(mr.float(), (hidden,), eps=1e-6),
        ],
        dim=-1,
    ).to(torch.bfloat16)
    g_pn_ref = torch.autograd.grad(pn_ref, (hr, mr), grad_outputs=dpn, only_inputs=True)
    pn_rels = [(a.float() - c.float()).norm().item() / max(c.float().norm().item(), 1e-6) for a, c in zip(g_pn, g_pn_ref, strict=True)]
    assert max(pn_rels) < 5e-3, f"MsgPreNorm grad fail: {pn_rels}"

    mx = message_gate_mix(h, m, fg, mg)
    dmx = torch.randn_like(mx)
    g_mx = torch.autograd.grad(mx, (h, m, fg, mg), grad_outputs=dmx, only_inputs=True)
    fgr, mgr = fg.detach().clone().requires_grad_(True), mg.detach().clone().requires_grad_(True)
    mx_ref = (1.0 - torch.tanh(fgr.float())) * hr.float() + torch.tanh(mgr.float()) * mr.float()
    g_mx_ref = torch.autograd.grad(mx_ref, (hr, mr, fgr, mgr), grad_outputs=dmx, only_inputs=True)
    mx_rels = [(a.float() - c.float()).norm().item() / max(c.float().norm().item(), 1e-6) for a, c in zip(g_mx, g_mx_ref, strict=True)]
    assert max(mx_rels) < 5e-3, f"MsgMix grad fail: {mx_rels}"

    def _msg_step():
        p = message_gate_pre_norm(h, m, eps=1e-6, out_dtype=torch.bfloat16)
        torch.autograd.grad(p, (h, m), grad_outputs=dpn, only_inputs=True)
        x = message_gate_mix(h, m, fg, mg)
        torch.autograd.grad(x, (h, m, fg, mg), grad_outputs=dmx, only_inputs=True)

    msg_ms = _bench(_msg_step)

    # Weighted RMSNorm (frozen weight) parity & speedup vs PyTorch 8-op eager
    rx = torch.randn((t_tok, hidden), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.randn((hidden,), device=dev, dtype=torch.bfloat16, requires_grad=False)
    rdy = torch.randn_like(rx)
    ro_f = fused_weighted_rms_norm(rx, rw, 1e-6)
    rg_f = torch.autograd.grad(ro_f, rx, grad_outputs=rdy, only_inputs=True)[0]

    rxr = rx.detach().clone().requires_grad_(True)
    rx32 = rxr.float()
    ro_r = (rw * (rx32 * torch.rsqrt(rx32.pow(2).mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
    rg_r = torch.autograd.grad(ro_r, rxr, grad_outputs=rdy, only_inputs=True)[0]
    rn_out_rel = (ro_f.float() - ro_r.float()).norm().item() / max(ro_r.float().norm().item(), 1e-6)
    rn_grad_rel = (rg_f.float() - rg_r.float()).norm().item() / max(rg_r.float().norm().item(), 1e-6)
    assert rn_out_rel < 5e-3 and rn_grad_rel < 5e-3, f"WeightedRMSNorm fail: out={rn_out_rel}, grad={rn_grad_rel}"

    def _rn_eager():
        x32 = rxr.float()
        y = (rw * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
        torch.autograd.grad(y, rxr, grad_outputs=rdy, only_inputs=True)

    def _rn_fused():
        y = fused_weighted_rms_norm(rx, rw, 1e-6)
        torch.autograd.grad(y, rx, grad_outputs=rdy, only_inputs=True)

    rn_e_ms, rn_f_ms = _bench(_rn_eager), _bench(_rn_fused)

    # MoE FP8 grouped tile comparison (Inkling-2-Mini: rows=32768, E=128, K=2304, N=2304)
    rows_m, e_m = 32768, 128
    g_m = torch.Generator(device=dev).manual_seed(28)
    cnts = torch.multinomial(torch.ones((e_m,), device=dev), rows_m, replacement=True, generator=g_m).bincount(minlength=e_m).to(torch.int32)
    ends_m = torch.cumsum(cnts, dim=0, dtype=torch.int32)
    xm = torch.randn((rows_m, hidden), device=dev, dtype=torch.bfloat16)
    xm8, sxm = cast_fp8_rows(xm)
    wm = torch.randn((e_m, hidden, hidden), device=dev, dtype=torch.bfloat16) * 0.02
    wmq, wms = cast_fp8_rows(wm.view(-1, hidden))
    wmq = wmq.view(e_m, hidden, hidden)
    wms = wms.view(e_m, hidden)
    outm = torch.empty((rows_m, hidden), device=dev, dtype=torch.bfloat16)
    e_pad = triton.next_power_of_2(e_m)
    moe_parts = []
    for bm, bn, bk, nw, ns in [(64, 128, 128, 4, 3), (128, 128, 128, 8, 3), (128, 128, 64, 8, 3), (64, 256, 128, 8, 3)]:
        try:
            te, tmb = _build_tile_table(ends_m, e_m, bm)
            grid_m = (max(1, min(rows_m, (rows_m // bm) + e_m) * triton.cdiv(hidden, bn)),)

            def _mrun(bm=bm, bn=bn, bk=bk, nw=nw, ns=ns, grid_m=grid_m, te=te, tmb=tmb):
                fp8_grouped_fwd_exact_kernel[grid_m](
                    xm8, sxm, wmq, wms, ends_m, te, tmb, outm,
                    E=e_m, E_PAD=e_pad, N=hidden, K=hidden,
                    BM=bm, BN=bn, BK=bk, GROUP_M=4, num_warps=nw, num_stages=ns,
                )

            _mrun()
            moe_parts.append(f"{bm}x{bn}x{bk}_w{nw}s{ns}={_bench(_mrun):.3f}ms")
        except Exception as exc:
            moe_parts.append(f"{bm}x{bn}x{bk}=ERR({type(exc).__name__})")

    print(
        f"[R28_KERNELS] bar={bar_ms:.3f}ms msg={msg_ms:.3f}ms "
        f"rmsnorm(eager={rn_e_ms:.3f}ms -> fused={rn_f_ms:.3f}ms, rel={rn_grad_rel:.2e}) "
        f"MOE_TILES({', '.join(moe_parts)})",
        flush=True,
    )
    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
