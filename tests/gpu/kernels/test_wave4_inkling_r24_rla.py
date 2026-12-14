from __future__ import annotations

import time

import torch

from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)


def _eager_factorized_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_state: torch.Tensor,
    proj: torch.Tensor,
    pos: torch.Tensor,
    valid_kv: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    b, h_q, s, _ = q.shape
    _, h_kv, _, _ = k.shape
    gqa = h_q // h_kv
    k_rep = k.repeat_interleave(gqa, dim=1)
    v_rep = v.repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-1, -2)).float() * scaling
    # Relative logits [B, H, S, extent] projected via basis
    ext = proj.shape[1]
    idx = torch.arange(s, device=q.device)
    dist = idx[:, None] - idx[None, :]
    in_ext = (dist >= 0) & (dist < ext)
    safe_dist = dist.clamp(0, ext - 1)
    rel_full = torch.matmul(rel_state.transpose(1, 2), proj).to(rel_state.dtype).float()  # [B, H, S, ext]
    rel_mat = torch.where(
        in_ext[None, None, :, :],
        rel_full.gather(-1, safe_dist[None, None, :, :].expand(b, h_q, s, s)),
        0.0,
    )
    scores = scores + rel_mat

    # Causal + doc restarts (monotonically increasing pos inside each doc)
    fk = compute_first_keys(pos, sliding_window, b, s)  # [B, S]
    j_idx = idx[None, None, :]
    allow = (j_idx <= idx[None, :, None]) & (j_idx >= fk[:, :, None])
    if valid_kv is not None:
        allow = allow & valid_kv[:, None, :].bool()
    scores = scores.masked_fill(~allow[:, None, :, :], float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    attn = torch.where(allow[:, None, :, :], attn, 0.0)
    out = torch.matmul(attn.to(v_rep.dtype), v_rep)
    return out


def _bench(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _check_parity(
    dev: torch.device,
    *,
    seq_len: int,
    sliding_window: int | None,
    has_valid: bool,
) -> None:
    torch.manual_seed(240 + seq_len)
    b, h_q, h_kv, d, rank, ext = 1, 16, 2, 128, 16, 512
    q = torch.randn((b, h_q, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((b, h_kv, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((b, h_kv, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rel = (torch.randn((b, seq_len, h_q, rank), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    proj = torch.randn((rank, ext), device=dev, dtype=torch.bfloat16) * 0.1
    split = seq_len // 3
    pos = torch.cat([torch.arange(split, device=dev), torch.arange(seq_len - split, device=dev)]).unsqueeze(0)
    valid = None
    if has_valid:
        valid = torch.ones((b, seq_len), device=dev, dtype=torch.bool)
        valid[:, -17:] = False
    fk = compute_first_keys(pos, sliding_window, b, seq_len)
    lq = compute_last_queries(pos, b, seq_len)
    dy = torch.randn_like(q)
    scaling = d**-0.5

    out_t, _ = relative_logit_attention_factorized(
        q, k, v, rel, proj, pos, valid, scaling, sliding_window, fk, lq
    )
    gt = torch.autograd.grad(out_t, (q, k, v, rel), grad_outputs=dy, only_inputs=True)

    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)
    rr = rel.detach().clone().requires_grad_(True)
    out_r = _eager_factorized_ref(qr, kr, vr, rr, proj, pos, valid, scaling, sliding_window)
    gr = torch.autograd.grad(out_r, (qr, kr, vr, rr), grad_outputs=dy, only_inputs=True)

    out_rel = (out_t.float() - out_r.float()).norm().item() / max(out_r.float().norm().item(), 1e-6)
    g_rels = [
        (a.float() - c.float()).norm().item() / max(c.float().norm().item(), 1e-6)
        for a, c in zip(gt, gr, strict=True)
    ]
    print(
        f"[R24_RLA S={seq_len} win={sliding_window} valid={has_valid}] "
        f"out={out_rel:.3e} dq={g_rels[0]:.3e} dk={g_rels[1]:.3e} dv={g_rels[2]:.3e} drel={g_rels[3]:.3e}",
        flush=True,
    )
    assert out_rel < 1e-2, f"out_rel={out_rel}"
    assert max(g_rels) < 2e-2, f"g_rels={g_rels}"


def main() -> int:
    dev = torch.device("cuda")
    print(f"[R24_RLA GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)
    _check_parity(dev, seq_len=1024, sliding_window=None, has_valid=False)
    _check_parity(dev, seq_len=1024, sliding_window=512, has_valid=False)
    _check_parity(dev, seq_len=777, sliding_window=256, has_valid=True)

    for seq_len, win in ((4096, 1024), (4096, None), (8192, 1024)):
        b, h_q, h_kv, d, rank, ext = 1, 16, 2, 128, 16, 1024
        q = torch.randn((b, h_q, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn((b, h_kv, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn((b, h_kv, seq_len, d), device=dev, dtype=torch.bfloat16, requires_grad=True)
        rel = (torch.randn((b, seq_len, h_q, rank), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
        proj = torch.randn((rank, ext), device=dev, dtype=torch.bfloat16) * 0.1
        pos = torch.arange(seq_len, device=dev).unsqueeze(0)
        fk = compute_first_keys(pos, win, b, seq_len)
        lq = compute_last_queries(pos, b, seq_len)
        dy = torch.randn_like(q)

        fwd_ms = _bench(
            lambda: relative_logit_attention_factorized(q, k, v, rel, proj, pos, None, d**-0.5, win, fk, lq)
        )

        def _fwd_bwd():
            out, _ = relative_logit_attention_factorized(q, k, v, rel, proj, pos, None, d**-0.5, win, fk, lq)
            torch.autograd.grad(out, (q, k, v, rel), grad_outputs=dy, only_inputs=True)

        tot_ms = _bench(_fwd_bwd)
        print(f"[R24_RLA BENCH S={seq_len} win={win}] fwd={fwd_ms:.3f}ms fwd+bwd={tot_ms:.3f}ms", flush=True)

    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
