"""R16 parity tests for split-loop relative_logit_attention kernels and LogScaledL2Clip backward."""

import os
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import TensorHandle, interpreter_builder

from halo.kernels.inkling2_attention_ops import _FusedL2ClipFunction, fused_l2_clip_eager
from halo.kernels.relative_logit_attention import relative_logit_attention, relative_logit_attention_factorized


def _dense(q, k, v, bias, positions, valid, scale, window):
    idx = torch.arange(q.shape[2])
    distance = idx[:, None] - idx[None, :]
    doc = positions.eq(0).cumsum(-1)
    allowed = (doc[:, :, None] == doc[:, None, :]) & (distance >= 0)
    if window is not None:
        allowed &= distance < window
    if valid is not None:
        allowed &= valid[:, None, :]

    group = q.size(1) // k.size(1)
    keys = k.float().repeat_interleave(group, dim=1)
    values = v.float().repeat_interleave(group, dim=1)
    scores = (q.float() @ keys.transpose(-1, -2)) * scale
    extent = bias.size(-1)
    relative = bias.float()[:, :, idx[:, None], distance.clamp(0, extent - 1)]
    scores = scores + torch.where(distance < extent, relative, 0.0)
    empty = ~allowed.any(-1)[:, None]
    safe = scores.masked_fill(~allowed[:, None], -torch.inf).masked_fill(empty.unsqueeze(-1), 0.0)
    lse = safe.logsumexp(-1).masked_fill(empty, -torch.inf)
    prob = safe.softmax(-1).masked_fill(~allowed[:, None], 0.0)
    return (prob @ values).to(q.dtype), lse


@contextmanager
def _bf16_interpreter():
    dot = interpreter_builder.create_dot
    cast = interpreter_builder.cast_impl

    def bf16_dot(a, b, acc, *options):
        if a.dtype == b.dtype == tl.float32:
            return dot(a, b, acc, *options)
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        return dot(cast(a, tl.float32), cast(b, tl.float32), acc, *options)

    def bf16_cast(src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return TensorHandle(bits, tl.bfloat16)
        return cast(src, dst)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interpreter_builder, "create_dot", bf16_dot)
        patch.setattr(interpreter_builder, "cast_impl", bf16_cast)
        yield


def _compare_case(length, heads, group, width, rank, extent, window, *, masked, train_basis=False, needs=(True,) * 4):
    batch = 2
    positions = torch.arange(length).repeat(batch, 1)
    positions[1] %= max(17, length // 3)
    valid = None
    if masked:
        valid = positions % 11 > 0
        split = max(17, length // 3)
        if length > split + 10:
            valid[1, split : split + 10] = False

    q, k, v = [
        (torch.randn(batch, length, h, width) / 3).transpose(1, 2).requires_grad_(need)
        for h, need in zip((heads, heads // group, heads // group), needs[:3], strict=True)
    ]
    states = (torch.randn(batch, length, heads, rank) / 2).requires_grad_(needs[3])
    basis = (torch.randn(rank, extent) / rank).requires_grad_(train_basis)

    args = positions, valid, width**-0.5, window
    actual = relative_logit_attention_factorized(q, k, v, states, basis, *args)
    ref = _dense(q, k, v, (states @ basis).transpose(1, 2), *args)

    tol = {"rtol": 3e-5, "atol": 5e-6}
    torch.testing.assert_close(actual[0], ref[0], **tol)
    torch.testing.assert_close(actual[1], ref[1], **tol)

    dout = torch.randn_like(q)
    dlse = torch.randn(batch, length, heads).transpose(1, 2)
    leaves = [x for x in (q, k, v, states, basis) if x.requires_grad]
    got_grads = torch.autograd.grad(actual, leaves, (dout, dlse))
    ref_grads = torch.autograd.grad(ref, leaves, (dout, dlse))
    for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
        assert torch.isfinite(got_g).all()
        torch.testing.assert_close(got_g, ref_g, **tol)


def _check_materialized_and_bf16():
    length, heads, group, width, extent, window = 149, 6, 3, 32, 48, 128
    positions = (torch.arange(length) % 97)[None, :].repeat(2, 1)
    valid = positions % 7 != 0
    q = (torch.randn(2, heads, length, width) / 3).bfloat16().requires_grad_()
    k = (torch.randn(2, heads // group, length, width) / 3).bfloat16().requires_grad_()
    v = (torch.randn(2, heads // group, length, width) / 3).bfloat16().requires_grad_()
    bias = (torch.randn(2, heads, length, extent) / 4).bfloat16().requires_grad_()
    args = positions, valid, width**-0.5, window

    with _bf16_interpreter():
        out, lse = relative_logit_attention(q, k, v, bias, *args)
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        dout = torch.randn_like(out)
        dlse = torch.randn_like(lse)
        gq, gk, gv, gbias = torch.autograd.grad((out, lse), (q, k, v, bias), (dout, dlse))
        for g in (gq, gk, gv, gbias):
            assert torch.isfinite(g).all()

        # Check BF16 factorized matches materialized BF16 within reduction tolerance.
        states = (torch.randn(2, length, heads, 16) / 2).bfloat16().requires_grad_()
        proj = (torch.randn(16, extent) / 16).bfloat16()
        mat = relative_logit_attention(q, k, v, (states @ proj).transpose(1, 2), *args)
        fac = relative_logit_attention_factorized(q, k, v, states, proj, *args)
        torch.testing.assert_close(fac, mat, rtol=0, atol=0)
        g_mat = torch.autograd.grad(mat, (q, k, v, states), (dout, dlse))
        g_fac = torch.autograd.grad(fac, (q, k, v, states), (dout, dlse))
        torch.testing.assert_close(g_fac[:3], g_mat[:3], rtol=0, atol=0)
        torch.testing.assert_close(g_fac[3].float(), g_mat[3].float(), rtol=torch.finfo(q.dtype).eps, atol=2e-7)


def _check_l2_clip_log_scale_bwd():
    torch.manual_seed(162)
    b, s, h, d = 2, 17, 12, 64
    x = (torch.randn(b, s, h, d, dtype=torch.bfloat16) * 2.5).requires_grad_()
    scale = (torch.randn(h, d, dtype=torch.bfloat16) * 0.5 + 1.0).requires_grad_()
    pos = torch.arange(s)[None, :].repeat(b, 1)
    threshold, log_alpha, log_floor = 1.0, 0.25, 4.0

    with _bf16_interpreter():
        y_triton = _FusedL2ClipFunction.apply(x, scale, pos, threshold, log_alpha, log_floor)
        y_eager = fused_l2_clip_eager(x, scale, threshold, position_ids=pos, log_alpha=log_alpha, log_floor=log_floor)
        torch.testing.assert_close(y_triton, y_eager, rtol=0, atol=0)

        dout = torch.randn_like(y_triton)
        dx_t, ds_t = torch.autograd.grad(y_triton, (x, scale), dout)
        dx_e, ds_e = torch.autograd.grad(y_eager, (x, scale), dout)
        torch.testing.assert_close(dx_t.float(), dx_e.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(ds_t.float(), ds_e.float(), rtol=2e-2, atol=2e-2)


def _run_interpreted():
    torch.manual_seed(161)
    # Boundary + interior non-rel + interior rel + right boundary splits (length > 2 * BN)
    for window, extent, masked in (
        (192, 48, False),
        (192, 48, True),
        (None, 37, True),
        (128, 128, True),
        (64, 64, False),
    ):
        _compare_case(211, 6, 3, 32, 8, extent, window, masked=masked)
    # GQA group=1 and group=4, plus trainable rel_proj
    _compare_case(173, 4, 1, 32, 6, 40, 128, masked=True, train_basis=True)
    _compare_case(157, 8, 4, 32, 6, 32, None, masked=True)
    # Partial gradient needs
    for needs in ((True, False, False, True), (False, True, True, False)):
        _compare_case(163, 6, 3, 32, 6, 48, 128, masked=True, needs=needs)
    _check_materialized_and_bf16()
    _check_l2_clip_log_scale_bwd()


def test_r16_split_loop_and_l2_clip_interpreted():
    if "_cpu_launch_error" in getattr(triton.runtime.jit, "__globals__", {}):
        pytest.skip("Triton CPU runtime stub cannot execute TRITON_INTERPRET kernels on macOS")
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.test_wave4_inkling_r16 import _run_interpreted; _run_interpreted()"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=240,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
