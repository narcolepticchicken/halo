#!/usr/bin/env python
"""Wave-4 Nemotron GPU kernel parity tests moved out of immutable pre-existing test files."""

from __future__ import annotations

import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.gated_rms_norm import gated_group_rms_norm
from halo.kernels.squared_relu import squared_relu
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

_SEED = 1234
_FP32_SCAN = 1e-5


def test_the_scan_kernel_matches_the_eager_body(device: torch.device) -> None:
    """Padded lengths, initial and final states, softplus off and finite clamps: kernel against the eager body."""
    gen = torch.Generator(device=device).manual_seed(_SEED)
    heads, head_dim, groups, state_size, chunk_size = 64, 64, 8, 128, 128
    cases = (
        (2, 200, True, (0.0, float("inf")), True),
        (1, 64, True, (0.0, float("inf")), False),
        (1, 145, False, (0.05, 1.5), True),
    )
    for batch, length, softplus, limit, with_init in cases:
        raw = {
            "hidden_states": torch.randn(batch, length, heads, head_dim, generator=gen, device=device),
            "dt": torch.randn(batch, length, heads, generator=gen, device=device),
            "A": -0.1 * torch.arange(1, heads + 1, device=device, dtype=torch.float32),
            "B": torch.randn(batch, length, groups, state_size, generator=gen, device=device),
            "C": torch.randn(batch, length, groups, state_size, generator=gen, device=device),
            "D": torch.linspace(0.5, 1.5, heads, device=device, dtype=torch.float32),
            "dt_bias": torch.linspace(-1.0, 1.0, heads, device=device, dtype=torch.float32),
        }
        if with_init:
            raw["initial_states"] = torch.randn(batch, heads, head_dim, state_size, generator=gen, device=device)
        runs = []
        for fn in (nemotron_h._grouped_chunk_scan_eager, nemotron_h.mamba_grouped_chunk_scan):
            tensors = {k: v.clone().requires_grad_(True) for k, v in raw.items()}
            init = tensors.pop("initial_states", None)
            out, final = fn(
                tensors["hidden_states"],
                tensors["dt"],
                tensors["A"],
                tensors["B"],
                tensors["C"],
                chunk_size,
                tensors["D"],
                tensors["dt_bias"],
                init,
                softplus,
                limit,
            )
            if init is not None:
                tensors["initial_states"] = init
            loss = out.pow(2).sum() + 0.3 * final.pow(2).sum()
            loss.backward()
            runs.append((out.detach(), final.detach(), {k: t.grad for k, t in tensors.items()}))
        (ref_out, ref_final, ref_grads), (ker_out, ker_final, ker_grads) = runs
        assert max_abs_rel_err(ker_out, ref_out) <= _FP32_SCAN
        assert max_abs_rel_err(ker_final, ref_final) <= _FP32_SCAN
        for key, ref_grad in ref_grads.items():
            assert fro_rel_err(ker_grads[key], ref_grad) <= _FP32_SCAN, f"{key} at length={length}"

    packed = torch.randn(2, 160, heads * head_dim + 2 * groups * state_size + heads, generator=gen, device=device)
    A = -0.1 * torch.arange(1, heads + 1, device=device, dtype=torch.float32)
    D = torch.linspace(0.5, 1.5, heads, device=device, dtype=torch.float32)
    dt_bias = torch.linspace(-1.0, 1.0, heads, device=device, dtype=torch.float32)
    split_runs = []
    for fn in (nemotron_h._grouped_chunk_scan_eager, nemotron_h.mamba_grouped_chunk_scan):
        p = packed.clone().requires_grad_(True)
        hs_v, b_v, c_v, dt_v = p.split([heads * head_dim, groups * state_size, groups * state_size, heads], dim=-1)
        out, final = fn(
            hs_v.view(2, 160, heads, head_dim),
            dt_v,
            A,
            b_v.view(2, 160, groups, state_size),
            c_v.view(2, 160, groups, state_size),
            chunk_size,
            D,
            dt_bias,
            None,
            True,
            (0.0, float("inf")),
        )
        (out.pow(2).sum() + 0.2 * final.pow(2).sum()).backward()
        split_runs.append((out.detach(), final.detach(), p.grad.detach()))
    assert max_abs_rel_err(split_runs[1][0], split_runs[0][0]) <= _FP32_SCAN
    assert max_abs_rel_err(split_runs[1][1], split_runs[0][1]) <= _FP32_SCAN
    assert fro_rel_err(split_runs[1][2], split_runs[0][2]) <= _FP32_SCAN


def test_gated_rms_norm_and_squared_relu_match_eager(device: torch.device) -> None:
    """Fused per-group gated RMSNorm (strided and ungated) and squared-ReLU kernels against upstream eager PyTorch."""
    gen = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size, group_size = 4096, 512
    for x_dtype, w_dtype, with_gate, tol in (
        (torch.float32, torch.float32, True, _FP32_SCAN),
        (torch.float32, torch.bfloat16, True, 1e-4),
        (torch.float32, torch.float32, False, _FP32_SCAN),
        (torch.bfloat16, torch.bfloat16, True, 5e-3),
    ):
        x_base = torch.randn(2, 96, hidden_size, generator=gen, device=device, dtype=x_dtype)
        proj_base = torch.randn(2, 96, hidden_size + 512, generator=gen, device=device, dtype=w_dtype)
        w_base = torch.randn(hidden_size, generator=gen, device=device, dtype=w_dtype)
        dy = torch.randn(2, 96, hidden_size, generator=gen, device=device, dtype=torch.promote_types(x_dtype, w_dtype))

        norm = nemotron_modeling.NemotronHRMSNormGated(hidden_size, group_size=group_size, eps=1e-5).to(
            device=device, dtype=w_dtype
        )
        with torch.no_grad():
            norm.weight.copy_(w_base)

        x_ref = x_base.clone().requires_grad_(True)
        p_ref = proj_base.clone().requires_grad_(True)
        g_ref = p_ref[:, :, :hidden_size] if with_gate else None
        out_ref = nemotron_h.UPSTREAM_RMS_NORM_GATED_FORWARD(norm, x_ref, gate=g_ref)
        (out_ref.float() * dy.float()).sum().backward()
        ref_dw = norm.weight.grad.clone()
        norm.zero_grad(set_to_none=True)

        x_ker = x_base.clone().requires_grad_(True)
        p_ker = proj_base.clone().requires_grad_(True)
        g_ker = p_ker[:, :, :hidden_size] if with_gate else None
        out_ker = gated_group_rms_norm(x_ker, g_ker, norm.weight, group_size, 1e-5)
        (out_ker.float() * dy.float()).sum().backward()

        assert out_ker.dtype == out_ref.dtype
        assert max_abs_rel_err(out_ker.float(), out_ref.float()) <= tol
        assert fro_rel_err(x_ker.grad.float(), x_ref.grad.float()) <= tol
        assert fro_rel_err(norm.weight.grad.float(), ref_dw.float()) <= tol
        if with_gate:
            assert fro_rel_err(p_ker.grad.float(), p_ref.grad.float()) <= tol

    for dtype, tol in ((torch.float32, _FP32_SCAN), (torch.bfloat16, 1e-3)):
        x0 = torch.randn(37, 1856, generator=gen, device=device, dtype=dtype)
        dy0 = torch.randn(37, 1856, generator=gen, device=device, dtype=dtype)
        xr = x0.clone().requires_grad_(True)
        yr = torch.pow(torch.nn.functional.relu(xr), 2)
        (yr * dy0).sum().backward()
        xk = x0.clone().requires_grad_(True)
        yk = squared_relu(xk)
        (yk * dy0).sum().backward()
        assert torch.equal(yk, yr) if dtype == torch.bfloat16 else max_abs_rel_err(yk, yr) <= tol
        assert fro_rel_err(xk.grad.float(), xr.grad.float()) <= tol


@gpu_test_main(exact_world_size=1, prefix="wave4_nemotron_base")
def run(ctx):
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(
        checks, "the_scan_kernel_matches_the_eager_body", lambda: test_the_scan_kernel_matches_the_eager_body(device)
    )
    record_check(
        checks,
        "gated_rms_norm_and_squared_relu_match_eager",
        lambda: test_gated_rms_norm_and_squared_relu_match_eager(device),
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
