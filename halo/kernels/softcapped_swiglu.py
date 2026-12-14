"""Fused Triton kernel for Inkling 2's softcapped SwiGLU activation: ``(c_g * tanh(g / c_g)) * sigmoid(g) * (c_u *
tanh(u / c_u))`` computed in fp32 and stored in ``gate``'s dtype, saving only ``(gate, up)`` for backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn
from triton.language.extra import libdevice

from halo.kernels.fused_glu import fused_glu_enabled

_BLOCK_SIZE = 1024


@triton.jit(do_not_specialize=["n_elements"])
def _softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    gate_softcap,
    up_softcap,
    HALF_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    src = offs
    if HALF_WIDTH > 0:
        # Each pointer already starts at its half of a packed [rows, 2 * HALF_WIDTH] tensor.
        src = offs + (offs // HALF_WIDTH) * HALF_WIDTH
    g0 = tl.load(gate_ptr + src, mask=mask, other=0.0).to(tl.float32)
    u0 = tl.load(up_ptr + src, mask=mask, other=0.0).to(tl.float32)
    g = gate_softcap * libdevice.tanh(g0 / gate_softcap)
    s = tl.sigmoid(g0)
    u = up_softcap * libdevice.tanh(u0 / up_softcap)
    out = g * s * u
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _softcapped_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_elements,
    gate_softcap,
    up_softcap,
    HALF_WIDTH: tl.constexpr,
    PACKED_GRAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    src = offs
    if HALF_WIDTH > 0:
        # Each pointer already starts at its half of a packed [rows, 2 * HALF_WIDTH] tensor.
        src = offs + (offs // HALF_WIDTH) * HALF_WIDTH
    g0 = tl.load(gate_ptr + src, mask=mask, other=0.0).to(tl.float32)
    u0 = tl.load(up_ptr + src, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tg = libdevice.tanh(g0 / gate_softcap)
    g = gate_softcap * tg
    s = tl.sigmoid(g0)
    tu = libdevice.tanh(u0 / up_softcap)
    u = up_softcap * tu
    dg0 = dy * u * s * ((1.0 - tg * tg) + g * (1.0 - s))
    du0 = dy * (g * s) * (1.0 - tu * tu)
    dst = src if PACKED_GRAD else offs
    tl.store(dgate_ptr + dst, dg0.to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dup_ptr + dst, du0.to(dup_ptr.dtype.element_ty), mask=mask)


class SoftcappedSwiGLUFunction(torch.autograd.Function):
    """Autograd wrapper over the softcapped SwiGLU Triton kernels, saving only ``(gate, up)``."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor | None,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        # A single projection operand lets backward return one contiguous [dG | dU].
        # Independent input views still take the two-gradient API.
        ctx.packed = up is None
        if up is None:
            if gate.ndim != 2 or gate.shape[1] == 0 or gate.shape[1] % 2:
                raise ValueError(f"Expected a [rows, 2 * width] packed GLU, got {tuple(gate.shape)}.")
            gate, up = gate.contiguous().chunk(2, dim=-1)
        if gate.shape != up.shape:
            raise ValueError(f"gate {tuple(gate.shape)} and up {tuple(up.shape)} must have the same shape.")
        c_g = float(gate_softcap)
        c_u = float(up_softcap)
        use_views = (
            gate.is_cuda
            and gate.ndim == 2
            and gate.shape[1] > 0
            and gate.stride() == up.stride() == (2 * gate.shape[1], 1)
            and gate.device == up.device
            and gate.dtype == up.dtype
        )
        ctx.half_width = gate.shape[1] if use_views else 0
        gate_c = gate if use_views else gate.contiguous()
        up_c = up if use_views else up.contiguous()
        ctx.save_for_backward(gate_c, up_c)
        ctx.gate_softcap = c_g
        ctx.up_softcap = c_u
        n_elements = gate_c.numel()
        if n_elements == 0:
            return torch.empty_like(gate_c, memory_format=torch.contiguous_format)
        if gate_c.is_cuda:
            out = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
            grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
            _softcapped_swiglu_fwd_kernel[grid](
                gate_c, up_c, out, n_elements, c_g, c_u, HALF_WIDTH=ctx.half_width, BLOCK_SIZE=_BLOCK_SIZE
            )
            return out
        compute_dtype = torch.promote_types(gate_c.dtype, torch.float32)
        g0 = gate_c.to(compute_dtype)
        u0 = up_c.to(compute_dtype)
        g = c_g * torch.tanh(g0 / c_g)
        s = torch.sigmoid(g0)
        u = c_u * torch.tanh(u0 / c_u)
        return (g * s * u).to(gate_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_c, up_c = ctx.saved_tensors
        need_gate, need_up = ctx.needs_input_grad[0], ctx.packed or ctx.needs_input_grad[1]
        if not (need_gate or need_up):
            return None, None, None, None
        n_elements = gate_c.numel()
        if n_elements == 0:
            if ctx.packed:
                return gate_c.new_zeros((0, 2 * gate_c.shape[1])), None, None, None
            return (
                torch.zeros_like(gate_c, memory_format=torch.contiguous_format) if need_gate else None,
                torch.zeros_like(up_c, memory_format=torch.contiguous_format) if need_up else None,
                None,
                None,
            )
        grad_out_c = grad_out.contiguous()
        c_g, c_u = ctx.gate_softcap, ctx.up_softcap
        if gate_c.is_cuda:
            if ctx.packed:
                dpacked = gate_c.new_empty((gate_c.shape[0], 2 * gate_c.shape[1]))
                dgate, dup = dpacked.chunk(2, dim=-1)
            else:
                dgate = torch.empty_like(gate_c, memory_format=torch.contiguous_format)
                dup = torch.empty_like(up_c, memory_format=torch.contiguous_format)
            grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
            _softcapped_swiglu_bwd_kernel[grid](
                gate_c,
                up_c,
                grad_out_c,
                dgate,
                dup,
                n_elements,
                c_g,
                c_u,
                HALF_WIDTH=ctx.half_width,
                PACKED_GRAD=ctx.packed,
                BLOCK_SIZE=_BLOCK_SIZE,
            )
            if ctx.packed:
                return dpacked, None, None, None
            return (dgate if need_gate else None), (dup if need_up else None), None, None
        compute_dtype = torch.promote_types(gate_c.dtype, torch.float32)
        g0 = gate_c.to(compute_dtype)
        u0 = up_c.to(compute_dtype)
        dy = grad_out_c.to(compute_dtype)
        tg = torch.tanh(g0 / c_g)
        g = c_g * tg
        s = torch.sigmoid(g0)
        tu = torch.tanh(u0 / c_u)
        u = c_u * tu
        dgate = (dy * u * s * ((1.0 - tg * tg) + g * (1.0 - s))).to(gate_c.dtype) if need_gate else None
        dup = (dy * (g * s) * (1.0 - tu * tu)).to(up_c.dtype) if need_up else None
        if ctx.packed:
            return torch.cat((dgate, dup), dim=-1), None, None, None
        return dgate, dup, None, None


def _softcap_scalar(softcap: float | nn.Module) -> float:
    return float(softcap.softcap if hasattr(softcap, "softcap") else softcap)


def softcapped_swiglu_eager(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float | nn.Module,
    up_softcap: float | nn.Module,
) -> torch.Tensor:
    """Eager fp32-promoted reference for ``HALO_FUSED_GLU=0`` fallback."""
    c_g = _softcap_scalar(gate_softcap)
    c_u = _softcap_scalar(up_softcap)
    compute_dtype = torch.promote_types(gate.dtype, torch.float32)
    g0 = gate.to(compute_dtype)
    u0 = up.to(compute_dtype)
    g = c_g * torch.tanh(g0 / c_g)
    s = torch.sigmoid(g0)
    u = c_u * torch.tanh(u0 / c_u)
    return (g * s * u).to(gate.dtype)


def softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float | nn.Module,
    up_softcap: float | nn.Module,
) -> torch.Tensor:
    """``(c_g * tanh(gate / c_g)) * sigmoid(gate) * (c_u * tanh(up / c_u))`` via fused Triton kernels on CUDA."""
    c_g = _softcap_scalar(gate_softcap)
    c_u = _softcap_scalar(up_softcap)
    if gate.is_cuda and not fused_glu_enabled():
        return softcapped_swiglu_eager(gate, up, c_g, c_u)
    return SoftcappedSwiGLUFunction.apply(gate, up, c_g, c_u)


def packed_softcapped_swiglu(
    gate_up: torch.Tensor, gate_softcap: float | nn.Module, up_softcap: float | nn.Module
) -> torch.Tensor:
    """Consume a single fused expert projection so backward can skip the split-gradient concatenation."""
    if gate_up.is_cuda and not fused_glu_enabled():
        return softcapped_swiglu_eager(*gate_up.chunk(2, dim=-1), gate_softcap, up_softcap)
    return SoftcappedSwiGLUFunction.apply(gate_up, None, _softcap_scalar(gate_softcap), _softcap_scalar(up_softcap))


def packed_softcapped_swiglu_backward(
    gate_up: torch.Tensor,
    grad_out: torch.Tensor,
    gate_softcap: float | nn.Module,
    up_softcap: float | nn.Module,
) -> torch.Tensor:
    """Compute packed ``[M, 2H]`` gradient through softcapped SwiGLU given upstream ``grad_out`` ``[M, H]``."""
    c_g = _softcap_scalar(gate_softcap)
    c_u = _softcap_scalar(up_softcap)
    half = gate_up.shape[1] // 2
    if gate_up.shape[0] == 0 or half == 0:
        return gate_up.new_zeros((gate_up.shape[0], 2 * half))
    gate_c, up_c = gate_up.contiguous().chunk(2, dim=-1)
    grad_out_c = grad_out.contiguous()
    if gate_c.is_cuda:
        dpacked = gate_c.new_empty((gate_c.shape[0], 2 * half))
        dgate, dup = dpacked.chunk(2, dim=-1)
        n_elements = gate_c.numel()
        grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
        _softcapped_swiglu_bwd_kernel[grid](
            gate_c,
            up_c,
            grad_out_c,
            dgate,
            dup,
            n_elements,
            c_g,
            c_u,
            HALF_WIDTH=half,
            PACKED_GRAD=True,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
        return dpacked
    compute_dtype = torch.promote_types(gate_c.dtype, torch.float32)
    g0 = gate_c.to(compute_dtype)
    u0 = up_c.to(compute_dtype)
    dy = grad_out_c.to(compute_dtype)
    tg = torch.tanh(g0 / c_g)
    g = c_g * tg
    s = torch.sigmoid(g0)
    tu = torch.tanh(u0 / c_u)
    u = c_u * tu
    dgate = (dy * u * s * ((1.0 - tg * tg) + g * (1.0 - s))).to(gate_c.dtype)
    dup = (dy * (g * s) * (1.0 - tu * tu)).to(up_c.dtype)
    return torch.cat((dgate, dup), dim=-1)


def warm_softcapped_swiglu_kernels(
    device: torch.device,
    dtype: torch.dtype,
    gate_softcap: float,
    up_softcap: float,
    packed_half_widths: tuple[int, ...] = (1152,),
) -> None:
    """Compile forward and backward Triton binaries for one CUDA device/dtype pair, including packed ``(2M, 1)`` views."""
    gate = torch.zeros((1, 8), device=device, dtype=dtype, requires_grad=True)
    up = torch.zeros((1, 8), device=device, dtype=dtype, requires_grad=True)
    out = softcapped_swiglu(gate, up, gate_softcap, up_softcap)
    torch.autograd.grad(out, (gate, up), torch.ones_like(out))
    for half_width in packed_half_widths:
        if half_width <= 0:
            continue
        gate_up = torch.zeros((1, 2 * half_width), device=device, dtype=dtype, requires_grad=True)
        g_view, u_view = gate_up.chunk(2, dim=-1)
        packed_out = softcapped_swiglu(g_view, u_view, gate_softcap, up_softcap)
        torch.autograd.grad(packed_out, gate_up, torch.ones_like(packed_out))
        fused_out = packed_softcapped_swiglu(gate_up, gate_softcap, up_softcap)
        torch.autograd.grad(fused_out, gate_up, torch.ones_like(fused_out))
