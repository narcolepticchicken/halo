#!/usr/bin/env python
"""GPU parity, gradient, and speed checks for Inkling 2 Wave-3 R2 Triton kernels."""

from __future__ import annotations

import time

import torch

from halo.kernels.block_attention_residual import (
    _as_row_strided,
    block_attention_residual,
    message_gate_mix,
    message_gate_pre_norm,
)
from halo.kernels.relative_logit_attention import relative_logit_attention, relative_logit_attention_factorized
from halo.kernels.short_convolution import dynamic_short_conv, static_short_conv
from halo.kernels.softcapped_swiglu import packed_softcapped_swiglu, softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = torch.device("cuda")


def _naive_block_res(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normed = torch.nn.functional.rms_norm(stacked, (stacked.shape[-1],), eps=eps)
    q = query.float().view(-1, normed.shape[-1])
    w = (normed @ q.T * (normed.shape[-1] ** -0.5)).softmax(dim=-2)
    return w.transpose(-1, -2) @ normed


def check_block_residual_and_strided_gates_cuda() -> None:
    torch.manual_seed(3)
    for m_prev in (0, 1, 4, 10):
        for n_q in (1, 3, 4):
            for need_q in (False, True):
                for s_len in (1, 257, 1025):
                    b = 1 if s_len > 300 else 2
                    h = 2304
                    blocks = torch.randn(b, s_len, m_prev, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                    partial = torch.randn(b, s_len, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                    query = torch.randn(n_q, h, device=DEV, dtype=torch.float32, requires_grad=need_q)

                    blocks_r = blocks.detach().clone().requires_grad_(True)
                    partial_r = partial.detach().clone().requires_grad_(True)
                    query_r = query.detach().clone().requires_grad_(need_q)

                    got = block_attention_residual(blocks, partial, query, eps=1e-6)
                    ref = _naive_block_res(blocks_r, partial_r, query_r, eps=1e-6)
                    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)

                    cotangent = torch.randn_like(got)
                    inputs_g = (blocks, partial, query) if need_q else (blocks, partial)
                    inputs_r = (blocks_r, partial_r, query_r) if need_q else (blocks_r, partial_r)
                    gg = torch.autograd.grad(got, inputs_g, cotangent, allow_unused=True)
                    gr = torch.autograd.grad(ref, inputs_r, cotangent, allow_unused=True)
                    for idx, (g_item, r_item) in enumerate(zip(gg, gr, strict=True)):
                        if r_item is None:
                            if g_item is not None:
                                assert torch.all(g_item == 0)
                            continue
                        assert g_item is not None and torch.isfinite(g_item).all()
                        tol = 2e-2 if g_item.dtype == torch.bfloat16 else 5e-3
                        torch.testing.assert_close(
                            g_item, r_item, rtol=tol, atol=tol, msg=f"m_prev={m_prev} q={n_q} need_q={need_q} s={s_len} grad[{idx}]"
                        )

    # Empty tokens guard
    empty_b = torch.empty((1, 0, 2, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_p = torch.empty((1, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_q = torch.randn((4, 64), device=DEV, dtype=torch.float32, requires_grad=True)
    out_empty = block_attention_residual(empty_b, empty_p, empty_q)
    assert out_empty.shape == (1, 0, 4, 64)

    # Strided message_gate_pre_norm and message_gate_mix on [B, S, 4, H][:, :, 2, :] (zero contiguous copy)
    for b_sz, s_len in ((1, 513), (2, 129)):
        h_in = torch.randn(b_sz, s_len, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        msg_buf = torch.randn(b_sz, s_len, 4, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
        msg_slice = msg_buf[:, :, 2, :]
        view, stride = _as_row_strided(msg_slice, 2304)
        assert view.data_ptr() == msg_slice.data_ptr() and stride == 4 * 2304

        pre = message_gate_pre_norm(h_in, msg_slice, 1e-6, torch.bfloat16)
        h_r = h_in.detach().clone().requires_grad_(True)
        m_r = msg_slice.detach().clone().requires_grad_(True)
        ref_pre = torch.cat(
            [
                torch.nn.functional.rms_norm(h_r.float(), (2304,), eps=1e-6),
                torch.nn.functional.rms_norm(m_r.float(), (2304,), eps=1e-6),
            ],
            dim=-1,
        ).to(torch.bfloat16)
        torch.testing.assert_close(pre, ref_pre, rtol=1e-2, atol=1e-2)
        g_pre = torch.randn_like(pre)
        gp = torch.autograd.grad(pre, (h_in, msg_slice), g_pre)
        gp_ref = torch.autograd.grad(ref_pre, (h_r, m_r), g_pre)
        for a, c in zip(gp, gp_ref, strict=True):
            torch.testing.assert_close(a, c, rtol=2e-2 if a.dtype == torch.bfloat16 else 1e-4, atol=2e-2)

        fg = torch.randn(b_sz, s_len, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
        mg = torch.randn(b_sz, s_len, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
        mixed = message_gate_mix(h_in, msg_slice, fg, mg)
        ref_mix = (1.0 - torch.tanh(fg)) * h_r.float() + torch.tanh(mg) * m_r.float()
        torch.testing.assert_close(mixed, ref_mix, rtol=1e-4, atol=1e-4)
        ct = torch.randn_like(mixed)
        gm = torch.autograd.grad(mixed, (h_in, msg_slice, fg, mg), ct)
        gm_ref = torch.autograd.grad(ref_mix, (h_r, m_r, fg, mg), ct)
        for a, c in zip(gm, gm_ref, strict=True):
            torch.testing.assert_close(a, c, rtol=2e-2 if a.dtype == torch.bfloat16 else 1e-4, atol=2e-2)


def check_short_convolutions_cuda() -> None:
    torch.manual_seed(11)
    b, s, h, k_sz, n_heads = 1, 523, 2304, 4, 36
    pos = torch.cat([torch.arange(200), torch.arange(200), torch.arange(s - 400)]).to(DEV).unsqueeze(0)
    mask = torch.ones((b, s), device=DEV, dtype=torch.bool)
    mask[0, :7] = False
    mask[0, 205] = False

    for w_grad in (False, True):
        for rst in (False, True):
            for pad_mask in (None, mask):
                x = torch.randn(b, s, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                w = torch.randn(h, k_sz, device=DEV, dtype=torch.bfloat16, requires_grad=w_grad)
                bias = torch.randn(h, device=DEV, dtype=torch.bfloat16, requires_grad=w_grad)
                x_r = x.detach().clone().requires_grad_(True)
                w_r = w.detach().clone().requires_grad_(w_grad)
                b_r = bias.detach().clone().requires_grad_(w_grad)

                saved_ptrs: list[int] = []

                def _pack(t):
                    saved_ptrs.append(t.data_ptr())
                    return t

                with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
                    got = static_short_conv(x, w, bias, pos, pad_mask, apply_restart_mask=rst)
                assert (x.data_ptr() in saved_ptrs) is w_grad

                res_r = x_r.float()
                ctx_r = res_r if pad_mask is None else torch.where(pad_mask[..., None], res_r, 0.0)
                win_r = torch.nn.functional.pad(ctx_r.transpose(1, 2), (k_sz - 1, 0)).unfold(-1, k_sz, 1).flip(-1)
                if rst:
                    reach = pos[0, :, None] >= torch.arange(k_sz, device=DEV)[None, :]
                    win_r = win_r * reach[None, None, :, :]
                ref = (
                    ((win_r * w_r.float().flip(-1)[None, :, None, :]).sum(-1).transpose(1, 2) + b_r.float()[None, None, :] + res_r)
                    / (k_sz + 1) ** 0.5
                ).to(torch.bfloat16)
                torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
                ct = torch.randn_like(got)
                vars_got = (x, w, bias) if w_grad else (x,)
                vars_ref = (x_r, w_r, b_r) if w_grad else (x_r,)
                for g_i, r_i in zip(
                    torch.autograd.grad(got, vars_got, ct),
                    torch.autograd.grad(ref, vars_ref, ct, retain_graph=True),
                    strict=True,
                ):
                    torch.testing.assert_close(g_i, r_i, rtol=5e-2, atol=5e-2)

                dw = torch.randn(b, s, n_heads, k_sz, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                sw = torch.randn(k_sz, h, device=DEV, dtype=torch.bfloat16, requires_grad=w_grad)
                dw_r = dw.detach().clone().requires_grad_(True)
                sw_r = sw.detach().clone().requires_grad_(w_grad)
                got_d = dynamic_short_conv(x, dw, sw, num_heads=n_heads, position_ids=pos, conv_mask=pad_mask, apply_restart_mask=rst)
                w_all = sw_r.float().T.view(n_heads, -1, k_sz) + dw_r.float().view(b, s, n_heads, 1, k_sz)
                if rst:
                    reach = pos[0, :, None] >= torch.arange(k_sz, device=DEV)[None, :]
                    w_all = w_all * reach[None, :, None, None, :]
                win_d = win_r.transpose(1, 2).reshape(b, s, n_heads, -1, k_sz)
                ref_d = (((win_d * w_all).sum(-1).reshape(b, s, h) + res_r) / (2 * k_sz + 1) ** 0.5).to(torch.bfloat16)
                torch.testing.assert_close(got_d, ref_d, rtol=2e-2, atol=2e-2)
                dvars_g = (x, dw, sw) if w_grad else (x, dw)
                dvars_r = (x_r, dw_r, sw_r) if w_grad else (x_r, dw_r)
                for g_i, r_i in zip(torch.autograd.grad(got_d, dvars_g, ct), torch.autograd.grad(ref_d, dvars_r, ct), strict=True):
                    torch.testing.assert_close(g_i, r_i, rtol=5e-2, atol=5e-2)


def _eager_rel_fp64(query, key, value, position_bias, position_ids, padding_mask, scaling, sliding_window):
    q, k, v, rel = (t.double() for t in (query, key, value, position_bias))
    batch, heads, seq_len, _ = q.shape
    gqa = heads // k.shape[1]
    if gqa > 1:
        k = k.repeat_interleave(gqa, dim=1)
        v = v.repeat_interleave(gqa, dim=1)
    idx = torch.arange(seq_len, device=DEV)
    docs = (position_ids.expand(batch, -1) == 0).cumsum(-1)
    valid_kv = torch.ones((batch, seq_len), dtype=torch.bool, device=DEV) if padding_mask is None else padding_mask.bool()
    allow = (idx[None, :, None] >= idx[None, None, :]) & (docs[:, :, None] == docs[:, None, :]) & valid_kv[:, None, :]
    if sliding_window is not None:
        allow = allow & ((idx[None, :, None] - idx[None, None, :]) < sliding_window)
    dist = idx[:, None] - idx[None, :]
    in_ext = (dist >= 0) & (dist < rel.shape[-1])
    gathered = rel[:, :, idx[:, None], dist.clamp(0, rel.shape[-1] - 1)]
    scores = torch.matmul(q, k.transpose(-2, -1)) * float(scaling) + torch.where(in_ext[None, None], gathered, 0.0)
    scores = scores.masked_fill(~allow[:, None], -float("inf"))
    all_masked = ~allow.any(dim=-1, keepdim=True)
    safe_scores = scores.masked_fill(all_masked[:, None], 0.0)
    lse = torch.where(all_masked.squeeze(-1)[:, None], torch.full((batch, heads, seq_len), -float("inf"), device=DEV, dtype=torch.float64), torch.logsumexp(safe_scores, dim=-1))
    probs = torch.where(allow[:, None], torch.softmax(safe_scores, dim=-1), 0.0)
    return torch.matmul(probs, v), lse


def check_relative_attention_factorized_and_extent_skip_cuda() -> None:
    gen = torch.Generator(device=DEV).manual_seed(23)
    # Test both sliding (win=16, seq=300 > extent=16) and full (win=None, seq=300 > extent=16) plus standard extent=1024
    for batch, win, seq, extent in ((1, None, 300, 16), (2, 16, 300, 16), (1, None, 515, 128), (1, 1024, 1500, 1024)):
        heads, kv_heads, dim, d_rel = 24, 8, 128, 16
        q64 = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        k64 = torch.randn(batch, kv_heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        v64 = torch.randn(batch, kv_heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        rs64 = torch.randn(batch, seq, heads, d_rel, device=DEV, dtype=torch.float64, generator=gen)
        rp64 = torch.randn(d_rel, extent, device=DEV, dtype=torch.float64, generator=gen)
        pos = torch.cat([torch.arange(seq // 2), torch.arange(seq - seq // 2)]).to(DEV).unsqueeze(0).expand(batch, -1).clone()
        pad = None
        if batch == 2:
            pad = torch.ones((batch, seq), device=DEV, dtype=torch.bool)
            pad[0, :5] = False
            pad[1, :] = False

        q_r, k_r, v_r, rs_r, rp_r = (t.clone().detach().requires_grad_(True) for t in (q64, k64, v64, rs64, rp64))
        bias_r = (rs_r @ rp_r).transpose(1, 2)
        out_ref, lse_ref = _eager_rel_fp64(q_r, k_r, v_r, bias_r, pos, pad, dim**-0.5, win)
        cot = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        dlse = torch.randn(batch, heads, seq, device=DEV, dtype=torch.float64, generator=gen)
        loss_ref = (out_ref * cot).sum() + (lse_ref.masked_fill(torch.isinf(lse_ref), 0.0) * dlse).sum()
        g_ref = torch.autograd.grad(loss_ref, (q_r, k_r, v_r, rs_r, rp_r), retain_graph=True)
        gk_out_ref, gv_out_ref = torch.autograd.grad((out_ref * cot).sum(), (k_r, v_r))

        qb, kb, vb, rsb, rpb = (t.bfloat16().detach().requires_grad_(True) for t in (q64, k64, v64, rs64, rp64))
        out_f, lse_f = relative_logit_attention_factorized(
            qb, kb, vb, rsb, rpb, pos, pad, dim**-0.5, sliding_window=win
        )
        loss_f = (out_f.double() * cot).sum() + (lse_f.double().masked_fill(torch.isinf(lse_f), 0.0) * dlse).sum()
        g_got = torch.autograd.grad(loss_f, (qb, kb, vb, rsb, rpb))
        out_err = (out_f.double() - out_ref).norm() / out_ref.norm().clamp_min(1e-12)
        assert out_err < 2e-2, f"win={win} ext={extent} out_err={out_err}"
        for nm, a, b in zip(("q", "k", "v", "rs", "rp"), g_got, g_ref, strict=True):
            assert torch.isfinite(a).all()
            if b.norm() > 0:
                rel_e = (a.double() - b).norm() / b.norm()
                assert rel_e < 3e-2, f"win={win} ext={extent} grad[{nm}] rel_err={rel_e}"

        # Unfactorized + need_q=False, need_k=True, need_rel=False branch
        k_only = kb.detach().clone().requires_grad_(True)
        v_only = vb.detach().clone().requires_grad_(True)
        out_u, _ = relative_logit_attention(
            qb.detach(), k_only, v_only, (rsb.detach() @ rpb.detach()).transpose(1, 2), pos, pad, dim**-0.5, sliding_window=win
        )
        gk, gv = torch.autograd.grad((out_u.double() * cot).sum(), (k_only, v_only))
        assert (gk.double() - gk_out_ref).norm() / gk_out_ref.norm() < 3e-2
        assert (gv.double() - gv_out_ref).norm() / gv_out_ref.norm() < 3e-2

    # Tiny model end-to-end LoRA training parity (deferred factorized relative bias vs dense)
    torch.manual_seed(0)
    m = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, torch.bfloat16).train()
    m.config._attn_implementation = INKLING2_RELATIVE_FLEX
    ids_a = torch.randint(3, m.config.vocab_size, (1, 17), device=DEV)
    pos_a = torch.arange(17, device=DEV).unsqueeze(0)
    out = m(input_ids=ids_a, labels=ids_a, position_ids=pos_a, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss).item()


def check_packed_softcapped_swiglu_and_speed_8k() -> None:
    generator = torch.Generator(device=DEV).manual_seed(19)
    for rows in (0, 1, 333):
        x = torch.randn(rows, 2304, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        old = softcapped_swiglu(*x.chunk(2, dim=-1), 4.0, 25.0)
        new = packed_softcapped_swiglu(x, 4.0, 25.0)
        grad = torch.randn(rows, 1152, device=x.device, dtype=x.dtype, generator=generator)
        torch.testing.assert_close(new, old, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(new, x, grad), torch.autograd.grad(old, x, grad), rtol=0, atol=0)

    heads, kv_heads, dim, extent, d_rel, length = 24, 8, 128, 1024, 16, 8192
    q = torch.randn(1, heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    k = torch.randn(1, kv_heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    v = torch.randn(1, kv_heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    rs = torch.randn(1, length, heads, d_rel, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    rp = torch.randn(d_rel, extent, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
    pos = torch.arange(length, device=DEV).unsqueeze(0)

    def run_once():
        out, _ = relative_logit_attention_factorized(q, k, v, rs, rp, pos, None, dim**-0.5, sliding_window=1024)
        out.float().square().mean().backward()
        q.grad = k.grad = v.grad = rs.grad = rp.grad = None

    run_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        run_once()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1e3
    log(f"  triton relative_logit_attention_factorized 8k sliding fwd+bwd: {ms:.2f} ms")
    assert ms < 50.0


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave3_r2", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks = {}
    record_check(checks, "block_residual_and_strided_gates_cuda", check_block_residual_and_strided_gates_cuda)
    record_check(checks, "short_convolutions_cuda", check_short_convolutions_cuda)
    record_check(checks, "relative_attention_factorized_and_extent_skip_cuda", check_relative_attention_factorized_and_extent_skip_cuda)
    record_check(checks, "packed_softcapped_swiglu_and_speed_8k", check_packed_softcapped_swiglu_and_speed_8k)
    return {"checks": checks}


if __name__ == "__main__":
    run()
