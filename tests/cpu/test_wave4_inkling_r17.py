"""R17 parity tests for frozen E4M3 MoE experts, fused softcapped SwiGLU-to-FP8, and grouped FP8 GEMMs."""

import os
import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import TensorHandle, interpreter_builder

from halo.kernels.grouped_mm import frozen_fp8_grouped_mm, frozen_fp8_swiglu_down
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, fp8_grouped_dgrad, fp8_grouped_fwd, softcapped_swiglu_fp8
from halo.kernels.lowp.frozen_fp8_triton import cast_fp8_rows_kernel, softcapped_swiglu_fp8_fwd_kernel
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.softcapped_swiglu import softcapped_swiglu_eager


def _ref_grouped_bf16(x: torch.Tensor, w_bf16: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.shape[0], w_bf16.shape[1]), dtype=torch.bfloat16, device=x.device)
    start = 0
    for e in range(w_bf16.shape[0]):
        end = int(ends[e].item())
        if end > start:
            out[start:end] = (x[start:end].float() @ w_bf16[e].float().t()).to(torch.bfloat16)
        start = end
    return out


def test_frozen_fp8_grouped_mm_and_swiglu_down_cpu_parity():
    torch.manual_seed(171)
    experts, k_dim, mid, out_dim = 6, 64, 48, 64
    counts = torch.tensor([7, 0, 15, 0, 9, 13], dtype=torch.int32)
    ends = counts.cumsum(0, dtype=torch.int32)
    rows = int(ends[-1].item())
    ids = torch.repeat_interleave(torch.arange(experts, dtype=torch.int64), counts)

    x_ref = (torch.randn(rows, k_dim, dtype=torch.bfloat16) * 0.4).requires_grad_()
    x_fp8 = x_ref.detach().clone().requires_grad_()
    w1_bf16 = torch.randn(experts, 2 * mid, k_dim, dtype=torch.bfloat16) * 0.25
    w2_bf16 = torch.randn(experts, out_dim, mid, dtype=torch.bfloat16) * 0.25
    w1_fp8, s1 = cast_fp8_rows(w1_bf16)
    w2_fp8, s2 = cast_fp8_rows(w2_bf16)

    c_g, c_u = 16.0, 16.0
    gu_ref = _ref_grouped_bf16(x_ref, w1_bf16, ends)
    g_ref, u_ref = gu_ref.chunk(2, dim=-1)
    h_ref = softcapped_swiglu_eager(g_ref, u_ref, c_g, c_u)
    y_ref = _ref_grouped_bf16(h_ref, w2_bf16, ends)

    gu_fp8 = frozen_fp8_grouped_mm(x_fp8, w1_fp8, s1, ends, ids)
    y_fp8 = frozen_fp8_swiglu_down(gu_fp8, w2_fp8, s2, ends, ids, c_g, c_u)

    # Exact E4M3 fake-quantized reference matches frozen_fp8_* tightly.
    def _dq(x):
        q, s = cast_fp8_rows(x)
        return q.float() * s.unsqueeze(-1)

    w1_dq = (w1_fp8.float() * s1.unsqueeze(-1)).to(torch.bfloat16)
    w2_dq = (w2_fp8.float() * s2.unsqueeze(-1)).to(torch.bfloat16)
    gu_fq = _ref_grouped_bf16(_dq(x_ref).to(torch.bfloat16), w1_dq, ends)
    h_fq = _dq(softcapped_swiglu_eager(*gu_fq.chunk(2, dim=-1), c_g, c_u)).to(torch.bfloat16)
    y_fq = _ref_grouped_bf16(h_fq, w2_dq, ends)
    rel_fq = (y_fp8.float() - y_fq.float()).norm() / y_fq.float().norm().clamp_min(1e-6)
    assert rel_fq.item() < 0.03, f"rel_fq={rel_fq.item()}"

    rel_fwd = (y_fp8.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel_fwd.item() < 0.09, f"rel_fwd={rel_fwd.item()}"
    dout = torch.randn_like(y_ref)
    dx_ref = torch.autograd.grad(y_ref, x_ref, dout)[0]
    dx_fp8 = torch.autograd.grad(y_fp8, x_fp8, dout)[0]
    rel_bwd = (dx_fp8.float() - dx_ref.float()).norm() / dx_ref.float().norm().clamp_min(1e-6)
    assert rel_bwd.item() < 0.11, f"rel_bwd={rel_bwd.item()}"


def test_frozen_fp8_validation_and_empty_rows():
    w = torch.zeros((4, 16, 16), dtype=torch.float8_e4m3fn)
    s = torch.ones((4, 16), dtype=torch.float32)
    ends = torch.zeros((4,), dtype=torch.int32)
    ids = torch.zeros((0,), dtype=torch.int64)
    x = torch.zeros((0, 16), dtype=torch.bfloat16, requires_grad=True)
    y = frozen_fp8_grouped_mm(x, w, s, ends, ids)
    assert y.shape == (0, 16)
    z = frozen_fp8_swiglu_down(
        torch.zeros((0, 32), dtype=torch.bfloat16, requires_grad=True), w, s, ends, ids, 16.0, 16.0
    )
    assert z.shape == (0, 16)

    with pytest.raises(ValueError, match="Freeze both"):
        frozen_fp8_grouped_mm(x, w, s.requires_grad_(True), ends, ids)


@contextmanager
def _fp8_interpreter():
    fp_to_fp = interpreter_builder.create_fp_to_fp

    def fp8_fp_to_fp(src, dst, rounding_mode):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.float8e4nv:
            bits = torch.from_numpy(src.data).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
            return TensorHandle(bits, tl.float8e4nv)
        return fp_to_fp(src, dst, rounding_mode)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interpreter_builder, "create_fp_to_fp", fp8_fp_to_fp)
        yield


def _run_triton_interpreted_fp8():
    torch.manual_seed(172)
    rows, width = 11, 96
    x = torch.randn((rows, width), dtype=torch.bfloat16) * 1.5
    ids = torch.tensor([0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1], dtype=torch.int64)
    ws = torch.rand((4, width), dtype=torch.float32) + 0.25

    ref_q, ref_s = cast_fp8_rows(x, ids, ws)
    out_q = torch.empty_like(ref_q)
    out_s = torch.empty_like(ref_s)
    with _fp8_interpreter():
        cast_fp8_rows_kernel[(triton.cdiv(rows, 4),)](
            x, ids, ws, out_q, out_s, rows, K=width, BLOCK_R=4, BLOCK_K=128, MAX=E4M3_MAX, HAS_WEIGHT_SCALES=True
        )
    torch.testing.assert_close(out_s, ref_s, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_q.float(), ref_q.float(), rtol=0, atol=0)

    gu = torch.randn((rows, 2 * width), dtype=torch.bfloat16) * 1.2
    ref_h8, ref_hs = softcapped_swiglu_fp8(gu, 16.0, 16.0)
    out_h8 = torch.empty_like(ref_h8)
    out_hs = torch.empty_like(ref_hs)
    with _fp8_interpreter():
        softcapped_swiglu_fp8_fwd_kernel[(triton.cdiv(rows, 4),)](
            gu, out_h8, out_hs, rows, 16.0, 16.0, H=width, BLOCK_R=4, BLOCK_H=128, MAX=E4M3_MAX
        )
    torch.testing.assert_close(out_hs, ref_hs, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_h8.float(), ref_h8.float(), rtol=0, atol=0)

    w = torch.randn((4, width, width), dtype=torch.bfloat16)
    w8, w_scales = cast_fp8_rows(w)
    ends = torch.tensor([3, 3, 7, rows], dtype=torch.int32)
    y = fp8_grouped_fwd(out_h8, out_hs, w8, w_scales, ends)
    dx = fp8_grouped_dgrad(out_q, out_s, w8, ends)
    assert y.shape == (rows, width) and dx.shape == (rows, width)
    assert torch.isfinite(y).all() and torch.isfinite(dx).all()


def test_triton_interpreted_cast_and_swiglu_fp8():
    if "_cpu_launch_error" in getattr(triton.runtime.jit, "__globals__", {}):
        pytest.skip("Triton CPU runtime stub cannot execute TRITON_INTERPRET kernels on macOS")
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.test_wave4_inkling_r17 import _run_triton_interpreted_fp8; _run_triton_interpreted_fp8()"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
