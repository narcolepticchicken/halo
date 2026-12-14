from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F
import triton.language as tl

from halo.kernels.inkling2_attention_ops import (
    _unweighted_rms_norm_bwd_kernel,
    _unweighted_rms_norm_fwd_kernel,
    fused_unweighted_rms_norm,
)
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)


@contextmanager
def _bf16_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        yield
        return
    interp = importlib.import_module("triton.runtime.interpreter")
    dot = interp.interpreter_builder.create_dot
    cast = interp.interpreter_builder.cast_impl

    def bf16_dot(a, b, acc, *options):
        if a.dtype == b.dtype == tl.float32:
            return dot(a, b, acc, *options)
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        return dot(cast(a, tl.float32), cast(b, tl.float32), acc, *options)

    def bf16_cast(src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return interp.TensorHandle(bits, tl.bfloat16)
        return cast(src, dst)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interp.interpreter_builder, "create_dot", bf16_dot)
        patch.setattr(interp.interpreter_builder, "cast_impl", bf16_cast)
        yield


def test_unweighted_rms_norm_cpu_and_triton_interpret():
    torch.manual_seed(201)
    x = torch.randn((2, 8, 2304), dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y = fused_unweighted_rms_norm(x, 1e-6)
    y_ref = F.rms_norm(x_ref.float(), (2304,), eps=1e-6).to(torch.bfloat16)
    g = torch.randn_like(y)
    y.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(y, y_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-2, atol=1e-2)

    if os.environ.get("TRITON_INTERPRET") == "1":
        with _bf16_interpreter():
            x2 = x.detach().view(-1, 2304).contiguous()
            out = torch.empty_like(x2)
            rstd = torch.empty((x2.shape[0],), dtype=torch.float32)
            _unweighted_rms_norm_fwd_kernel[(x2.shape[0],)](x2, out, rstd, 1e-6, H=2304, BLOCK_H=4096)
            dx = torch.empty_like(x2)
            _unweighted_rms_norm_bwd_kernel[(x2.shape[0],)](x2, g.view(-1, 2304), rstd, dx, H=2304, BLOCK_H=4096)
            torch.testing.assert_close(out, y_ref.view(-1, 2304), rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(dx, x_ref.grad.view(-1, 2304), rtol=2e-2, atol=2e-2)

            q = torch.randn(1, 6, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 2, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 2, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            rel = (torch.randn(1, 96, 6, 16) / 4).bfloat16().requires_grad_(True)
            proj = (torch.randn(16, 32) / 4).bfloat16()
            pos = torch.arange(96).unsqueeze(0)
            fk = compute_first_keys(pos, 32, 1, 96)
            lq = compute_last_queries(pos, 1, 96)
            out_r, _ = relative_logit_attention_factorized(
                q, k, v, rel, proj, pos, None, 32**-0.5, sliding_window=32, first_keys=fk, last_queries=lq
            )
            out_r.sum().backward()
            assert torch.isfinite(q.grad).all() and torch.isfinite(rel.grad).all()
