#!/usr/bin/env python
"""GPU parity, gradient, and speed checks for Inkling 2 Wave-3 R1 Triton kernels."""

from __future__ import annotations

import time

import torch

from halo.kernels.block_attention_residual import (
    block_attention_residual,
    message_gate_mix,
    message_gate_pre_norm,
)
from halo.kernels.short_convolution import dynamic_short_conv, static_short_conv
from halo.kernels.softcapped_swiglu import packed_softcapped_swiglu, softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = torch.device("cuda")


def _req(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone().detach().requires_grad_(True)


def _naive_block_res(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normed = torch.nn.functional.rms_norm(stacked, (stacked.shape[-1],), eps=eps)
    q = query.float().view(-1, normed.shape[-1])
    w = (normed @ q.T * (normed.shape[-1] ** -0.5)).softmax(dim=-2)
    return w.transpose(-1, -2) @ normed


def check_block_residual_and_message_gate_cuda() -> None:
    torch.manual_seed(3)
    for m_prev in (0, 1, 4, 10):
        for n_q in (1, 4):
            b, s, h = 2, 257, 2304
            blocks = torch.randn(b, s, m_prev, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            partial = torch.randn(b, s, h, device=DEV, dtype=torch.bfloat16, requires_grad=True)
            query = torch.randn(n_q, h, device=DEV, dtype=torch.float32, requires_grad=True)

            blocks_r = blocks.detach().clone().requires_grad_(True)
            partial_r = partial.detach().clone().requires_grad_(True)
            query_r = query.detach().clone().requires_grad_(True)

            got = block_attention_residual(blocks, partial, query, eps=1e-6)
            ref = _naive_block_res(blocks_r, partial_r, query_r, eps=1e-6)
            torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)

            cotangent = torch.randn_like(got)
            gg = torch.autograd.grad(got, (blocks, partial, query), cotangent, allow_unused=True)
            gr = torch.autograd.grad(ref, (blocks_r, partial_r, query_r), cotangent, allow_unused=True)
            for idx, (g_item, r_item) in enumerate(zip(gg, gr, strict=True)):
                if r_item is None:
                    if g_item is not None:
                        assert torch.all(g_item == 0)
                    continue
                assert g_item is not None and torch.isfinite(g_item).all()
                tol = 2e-2 if g_item.dtype == torch.bfloat16 else 5e-3
                torch.testing.assert_close(g_item, r_item, rtol=tol, atol=tol, msg=f"m_prev={m_prev} q={n_q} grad[{idx}]")

    # Empty tokens guard
    empty_b = torch.empty((1, 0, 2, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_p = torch.empty((1, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_q = torch.randn((4, 64), device=DEV, dtype=torch.float32, requires_grad=True)
    out_empty = block_attention_residual(empty_b, empty_p, empty_q)
    assert out_empty.shape == (1, 0, 4, 64)

    # Message gate pre-norm & mix
    h_in = torch.randn(1, 513, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    msg_in = torch.randn(1, 513, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
    pre = message_gate_pre_norm(h_in, msg_in, 1e-6, torch.bfloat16)
    h_r = h_in.detach().clone().requires_grad_(True)
    m_r = msg_in.detach().clone().requires_grad_(True)
    ref_pre = torch.cat(
        [
            torch.nn.functional.rms_norm(h_r.float(), (2304,), eps=1e-6),
            torch.nn.functional.rms_norm(m_r.float(), (2304,), eps=1e-6),
        ],
        dim=-1,
    ).to(torch.bfloat16)
    torch.testing.assert_close(pre, ref_pre, rtol=1e-2, atol=1e-2)
    fg = torch.randn(1, 513, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
    mg = torch.randn(1, 513, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
    mixed = message_gate_mix(h_in, msg_in, fg, mg)
    ref_mix = (1.0 - torch.tanh(fg)) * h_in.float() + torch.tanh(mg) * msg_in.float()
    torch.testing.assert_close(mixed, ref_mix, rtol=1e-4, atol=1e-4)
    ct = torch.randn_like(mixed)
    gm = torch.autograd.grad(mixed, (h_in, msg_in, fg, mg), ct)
    gm_ref = torch.autograd.grad(ref_mix, (h_r, m_r, fg, mg), ct)
    for g_item, r_item in zip(gm, gm_ref, strict=True):
        torch.testing.assert_close(g_item, r_item, rtol=2e-2 if g_item.dtype == torch.bfloat16 else 1e-4, atol=2e-2)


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

                got = static_short_conv(x, w, bias, pos, pad_mask, apply_restart_mask=rst)
                # Force eager fallback on CPU-shaped math inside CUDA
                res_r = x_r.float()
                ctx_r = res_r if pad_mask is None else torch.where(pad_mask[..., None], res_r, 0.0)
                win_r = torch.nn.functional.pad(ctx_r.transpose(1, 2), (k_sz - 1, 0)).unfold(-1, k_sz, 1).flip(-1)
                if rst:
                    reach = pos[0, :, None] >= torch.arange(k_sz, device=DEV)[None, :]
                    win_r = win_r * reach[None, None, :, :]
                ref = (((win_r * w_r.float().flip(-1)[None, :, None, :]).sum(-1).transpose(1, 2) + b_r.float()[None, None, :] + res_r) / (k_sz + 1) ** 0.5).to(torch.bfloat16)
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


def _eager_fp64(query, key, value, position_bias, sinks, position_ids, padding_mask, scaling, sliding_window):
    q, k, v, rel, s = (t.double() for t in (query, key, value, position_bias, sinks))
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
    scores_ws = torch.cat([scores, s], dim=-1)
    probs = torch.softmax(scores_ws, dim=-1)[..., :-1]
    return torch.matmul(probs, v).transpose(1, 2).contiguous()


def check_relative_attention_fp64_and_batched() -> None:
    # 1. Exact BF16 vs FP64 accuracy check across both full and sliding window at GQA=24:8 D=128 E=1024.
    gen = torch.Generator(device=DEV).manual_seed(17)
    for batch, win, seq in ((1, None, 259), (2, 1024, 300), (1, 1024, 2048)):
        heads, kv_heads, dim, extent = 24, 8, 128, 1024
        q64 = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        k64 = torch.randn(batch, kv_heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        v64 = torch.randn(batch, kv_heads, seq, dim, device=DEV, dtype=torch.float64, generator=gen)
        rel64 = torch.randn(batch, seq, heads, extent, device=DEV, dtype=torch.float64, generator=gen)
        sinks64 = torch.randn(batch, heads, seq, 1, device=DEV, dtype=torch.float64, generator=gen)
        pos = torch.cat([torch.arange(seq // 2), torch.arange(seq - seq // 2)]).to(DEV).unsqueeze(0).expand(batch, -1).clone()
        pad = None
        if batch == 2:
            pad = torch.ones((batch, seq), device=DEV, dtype=torch.bool)
            pad[0, :5] = False
            pad[1, :] = False  # all-masked row test

        q_r, k_r, v_r, rel_r, s_r = map(_req, (q64, k64, v64, rel64, sinks64))
        out_ref = _eager_fp64(q_r, k_r, v_r, rel_r.transpose(1, 2), s_r, pos, pad, dim**-0.5, win)
        out_ref.square().mean().backward()

        qb, kb, vb, relb, sb = (t.bfloat16().detach().requires_grad_(True) for t in (q64, k64, v64, rel64, sinks64))
        out_got, _ = inkling2_relative_flex_attention(
            None, qb, kb, vb, pad, dim**-0.5, sliding_window=win, position_bias=relb.transpose(1, 2), sinks=sb, position_ids=pos
        )
        out_got.float().square().mean().backward()

        out_err = (out_got.double() - out_ref).norm() / out_ref.norm().clamp_min(1e-12)
        assert out_err < 2e-2, f"b={batch} win={win} out_err={out_err}"
        for nm, got_t, ref_t in (("q", qb, q_r), ("k", kb, k_r), ("v", vb, v_r), ("rel", relb, rel_r), ("sinks", sb, s_r)):
            assert torch.isfinite(got_t.grad).all()
            if ref_t.grad.norm() > 0:
                rel_e = (got_t.grad.double() - ref_t.grad).norm() / ref_t.grad.norm()
                assert rel_e < 3e-2, f"b={batch} win={win} grad[{nm}] rel_err={rel_e}"

    # 2. Mini end-to-end tiny model packed isolation on CUDA
    torch.manual_seed(0)
    m = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, torch.bfloat16).eval()
    m.config._attn_implementation = INKLING2_RELATIVE_FLEX
    ids_a = torch.randint(3, m.config.vocab_size, (1, 13), device=DEV)
    ids_b = torch.randint(3, m.config.vocab_size, (1, 17), device=DEV)
    pos_a = torch.arange(13, device=DEV).unsqueeze(0)
    pos_b = torch.arange(17, device=DEV).unsqueeze(0)
    with torch.no_grad():
        la = m(input_ids=ids_a, position_ids=pos_a, use_cache=False).logits
        lb = m(input_ids=ids_b, position_ids=pos_b, use_cache=False).logits
        lp = m(
            input_ids=torch.cat([ids_a, ids_b], dim=1),
            position_ids=torch.cat([pos_a, pos_b], dim=1),
            use_cache=False,
        ).logits
    assert (lp[:, :13] - la).abs().max() < 2e-2
    assert (lp[:, 13:] - lb).abs().max() < 2e-2


def check_packed_softcapped_swiglu_gradient() -> None:
    generator = torch.Generator(device=DEV).manual_seed(19)
    for rows in (0, 1, 333):
        x = torch.randn(rows, 2304, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        old = softcapped_swiglu(*x.chunk(2, dim=-1), 4.0, 25.0)
        new = packed_softcapped_swiglu(x, 4.0, 25.0)
        grad = torch.randn(rows, 1152, device=x.device, dtype=x.dtype, generator=generator)
        torch.testing.assert_close(new, old, rtol=0, atol=0)
        expected = torch.autograd.grad(old, x, grad)
        got = torch.autograd.grad(new, x, grad)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def check_relative_logit_speed_8k() -> None:
    heads, kv_heads, dim, extent, length = 24, 8, 128, 1024, 8192
    gen = torch.Generator(device=DEV).manual_seed(5)
    q = torch.randn(1, heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    k = torch.randn(1, kv_heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    v = torch.randn(1, kv_heads, length, dim, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    rel = torch.randn(1, length, heads, extent, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    sinks = torch.randn(1, heads, length, 1, device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=True)
    pos = torch.arange(length, device=DEV).unsqueeze(0)

    def run_once():
        out, _ = inkling2_relative_flex_attention(
            None, q, k, v, None, dim**-0.5, sliding_window=1024, position_bias=rel.transpose(1, 2), sinks=sinks, position_ids=pos
        )
        out.float().square().mean().backward()
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None

    run_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        run_once()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1e3
    log(f"  triton relative_logit_attention 8k sliding fwd+bwd: {ms:.2f} ms")
    assert ms < 50.0


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave3_r1", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks = {}
    record_check(checks, "block_residual_and_message_gate_cuda", check_block_residual_and_message_gate_cuda)
    record_check(checks, "short_convolutions_cuda", check_short_convolutions_cuda)
    record_check(checks, "relative_attention_fp64_and_batched", check_relative_attention_fp64_and_batched)
    record_check(checks, "packed_softcapped_swiglu_gradient", check_packed_softcapped_swiglu_gradient)
    record_check(checks, "relative_logit_speed_8k", check_relative_logit_speed_8k)
    return {"checks": checks}


if __name__ == "__main__":
    run()
