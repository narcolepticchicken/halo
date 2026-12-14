"""Run relative attention and its VJP in the Triton CPU interpreter against dense PyTorch."""

import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext

import pytest
import torch
import triton
import triton.language as tl
from torch.utils._python_dispatch import TorchDispatchMode
from triton.runtime.interpreter import TensorHandle, interpreter_builder

from halo.kernels.relative_logit_attention import relative_logit_attention, relative_logit_attention_factorized


def _dense(q, k, v, bias, positions, valid, scale, window):
    # Independent document labels and a dense causal mask, including rows with no valid key.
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


def _compare(actual, expected, inputs, cotangents, *, exact=False):
    tol = {"rtol": 0, "atol": 0} if exact else {"rtol": 3e-5, "atol": 5e-6}
    torch.testing.assert_close(actual, expected, **tol)
    leaves = [x for x in inputs if x.requires_grad]
    got = torch.autograd.grad(actual, leaves, cotangents)
    if expected[1].requires_grad:
        ref = torch.autograd.grad(expected, leaves, cotangents)
    else:
        ref = torch.autograd.grad(expected[0], leaves, cotangents[0])
    for grad, target in zip(got, ref, strict=True):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, target, **tol)


@contextmanager
def _bf16_interpreter():
    # Triton 3.6 passes BF16 storage bits to NumPy dot and truncates on downcast.
    # Decode just those operands and use the device's round-to-nearest-even conversion.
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


def _check_attention(length, width, rank, extent, window, *, masked, train_basis=False, needs=(True,) * 4):
    batch, heads, group = 2, 6, 3
    positions = torch.arange(length).repeat(batch, 1)
    positions[1] %= 79
    valid = None
    if masked:
        valid = positions % 13 > 0
        valid[1, 79:158] = False
    q, k, v = [(torch.randn(batch, length, h, width) / 3).transpose(1, 2) for h in (heads, heads // group, heads // group)]
    states = torch.randn(batch, length, heads, rank * 2)[..., ::2]
    basis = (torch.randn(extent, rank) / rank).t().requires_grad_(train_basis)
    for t, need in zip((q, k, v, states), needs, strict=True):
        t.requires_grad_(need)
    inputs = q, k, v, states, basis
    args = positions, valid, width**-0.5, window
    actual = relative_logit_attention_factorized(*inputs, *args)
    ref = _dense(q, k, v, (states @ basis).transpose(1, 2), *args)
    dout = torch.randn_like(q)
    dlse = torch.randn(batch, length, heads).transpose(1, 2)
    _compare(actual, ref, inputs, (dout, dlse))


def _check_dyadic(dtype):
    # With one or two keys of equal score, probabilities and their derivatives are dyadic.
    length, width, rank, window = 205, 128, 16, 128
    pos = torch.arange(length)[None, :]
    valid = pos % (window // 2) == 0
    q = torch.zeros(1, 3, length, width, dtype=dtype)
    k = torch.zeros(1, 1, length, width, dtype=dtype)
    v = torch.zeros_like(k)
    q[..., 0] = torch.randint(-2, 3, q.shape[:-1])
    k[..., 1] = torch.randint(-2, 3, k.shape[:-1])
    v[..., 0] = torch.randint(-1, 2, v.shape[:-1])
    states = torch.zeros(1, length, q.size(1), rank, dtype=q.dtype)
    states[..., 0] = 1
    proj = torch.randint(-1, 2, (rank, window)).to(dtype)
    proj[0] = (torch.arange(window // 2) % 7 - 3).repeat(2) / 8
    inputs = q, k, v, states
    for tensor in inputs:
        tensor.requires_grad_()
    args = pos, valid, 0.25, window
    ref = _dense(q, k, v, (states @ proj).transpose(1, 2), *args)
    dout = torch.randint(-1, 2, q.shape).to(dtype)
    dlse = torch.randint(-1, 2, q.shape[:-1]).float()
    with _bf16_interpreter() if dtype == torch.bfloat16 else nullcontext():
        got = relative_logit_attention_factorized(*inputs, proj, *args)
        _compare(got, ref, inputs, (dout, dlse), exact=True)


def _check_random_bf16():
    # Compare random non-dyadic probabilities to the original materialized BF16 attention.
    # Its intermediate BF16 rounding differs from a dense FP32 softmax.
    length, rank, extent = 181, 16, 99
    q, k, v = [(torch.randn(2, h, length, 32) / 3).bfloat16().requires_grad_() for h in (3, 1, 1)]
    states = torch.randn(2, length, q.size(1), rank).bfloat16().requires_grad_()
    basis = (torch.randn(rank, extent) / rank).bfloat16()
    positions = (torch.arange(length) % 127)[None, :]
    args = positions, positions % 11 > 0, 0.125, extent
    inputs = q, k, v, states
    grads = torch.randn_like(q), torch.randn(q.shape[:-1])
    with _bf16_interpreter():
        ref = relative_logit_attention(q, k, v, (states @ basis).transpose(1, 2), *args)
        got = relative_logit_attention_factorized(*inputs, basis, *args)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        expected = torch.autograd.grad(ref, inputs, grads)
        actual = torch.autograd.grad(got, inputs, grads)
    torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)
    # dstate reduces in key-tile order instead of distance order, both with FP32 sums.
    torch.testing.assert_close(actual[3].float(), expected[3].float(), rtol=torch.finfo(q.dtype).eps, atol=2e-7)


def _check_workspace():
    length, heads, width, rank, extent = 193, 3, 32, 7, 227
    q, k, v = [torch.randn(1, h, length, width, requires_grad=True) for h in (heads, 1, 1)]
    states = torch.randn(1, length, heads, rank, requires_grad=True)
    basis = torch.randn(rank, extent)
    pos = (torch.arange(length) % 147)[None]
    args = pos, pos % 3 != 0, width**-0.5, extent
    inputs = q, k, v, states
    cotangents = torch.randn_like(q), torch.randn(*q.shape[:-1])
    ref = relative_logit_attention(q, k, v, (states @ basis).transpose(1, 2), *args)
    ref_grads = torch.autograd.grad(ref, inputs, cotangents)

    class BoundWorkspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                assert result.numel() < heads * length * extent, str(func)
            return result

    with BoundWorkspace():
        actual = relative_logit_attention_factorized(*inputs, basis, *args)
        grads = torch.autograd.grad(actual, inputs, cotangents)
    torch.testing.assert_close(actual, ref, rtol=3e-5, atol=5e-6)
    torch.testing.assert_close(grads, ref_grads, rtol=3e-5, atol=5e-6)


def _run_interpreted():
    torch.manual_seed(151)
    for extent, window, masked in ((129, 129, False), (63, 108, True), (1, 1, True), (97, None, True)):
        _check_attention(207, 32, 7, extent, window, masked=masked)
    _check_attention(147, 128, 16, 65, None, masked=False)
    _check_attention(101, 24, 23, 89, None, masked=True)
    _check_attention(117, 32, 5, 33, 65, masked=True, train_basis=True)
    for needs in ((True, False, True, True), (False, True, False, False), (False, False, False, True)):
        _check_attention(69, 16, 3, 91, 72, masked=True, needs=needs)
    _check_dyadic(torch.bfloat16)
    _check_dyadic(torch.float16)
    _check_random_bf16()
    _check_workspace()


def test_reject_mismatched_relative_shapes_before_launch():
    q = torch.zeros(2, 3, 7, 16)
    states = torch.zeros(2, 7, 3, 4)
    pos = torch.arange(q.size(2))[None]
    for basis in (torch.empty(3, 8), torch.empty(5, 8), torch.empty(4, 2, 8)):
        with pytest.raises(ValueError, match="relative states"):
            relative_logit_attention_factorized(q, q, q, states, basis, pos, None, 1.0)
    with pytest.raises(ValueError, match="padding mask"):
        relative_logit_attention_factorized(q, q, q, states, torch.zeros(4, 8), pos, pos[:, :-1], 1.0)


def test_tiled_relative_attention_and_gradients():
    """Run the production Triton programs on CPU without changing other tests' dispatch."""
    if "_cpu_launch_error" in getattr(triton.runtime.jit, "__globals__", {}):
        pytest.skip("Triton CPU runtime stub cannot execute TRITON_INTERPRET kernels on macOS")
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.test_wave4_inkling_r15 import _run_interpreted; _run_interpreted()"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=180,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
