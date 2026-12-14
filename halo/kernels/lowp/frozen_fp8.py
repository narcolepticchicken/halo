"""Rowwise E4M3 casts, fused softcapped SwiGLU-to-E4M3, and grouped GEMMs for frozen experts on SM90+ and SM120."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton

from halo.env import env_str
from halo.kernels.lowp.frozen_fp8_triton import (
    build_grouped_tile_table_kernel,
    cast_fp8_rows_kernel,
    fp8_grouped_dgrad_bf16_kernel,
    fp8_grouped_dgrad_exact_kernel,
    fp8_grouped_dgrad_kernel,
    fp8_grouped_dgrad_persistent_kernel,
    fp8_grouped_fwd_exact_kernel,
    fp8_grouped_fwd_kernel,
    fp8_grouped_fwd_persistent_kernel,
    softcapped_swiglu_fp8_fwd_kernel,
    transpose_fp8_3d_kernel,
)
from halo.kernels.lowp.quantization import E4M3_MAX

_GEMM_BM = 64
_GEMM_BN = 128
_GEMM_BK = 128
_CAP_CACHE: dict[int | None, tuple[int, int]] = {}
_SM_COUNT_CACHE: dict[int | None, int] = {}
_TILE_SCRATCH: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_GROUPED_TILES: dict[str, tuple[int, int, int, int, int]] = {
    "64x128x128_4_3": (64, 128, 128, 4, 3),
    "32x128x128_4_3": (32, 128, 128, 4, 3),
    "32x128x64_4_3": (32, 128, 64, 4, 3),
    "64x128x64_4_3": (64, 128, 64, 4, 3),
    "64x128x64_4_4": (64, 128, 64, 4, 4),
    "64x64x64_4_4": (64, 64, 64, 4, 4),
    "128x128x64_8_3": (128, 128, 64, 8, 3),
}


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = device.index
    cached = _CAP_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(device)
        _CAP_CACHE[idx] = cached
    return cached


def _device_sm_count(device: torch.device) -> int:
    idx = device.index
    cached = _SM_COUNT_CACHE.get(idx)
    if cached is None:
        cached = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SM_COUNT_CACHE[idx] = cached
    return cached


def _build_tile_table(ends: torch.Tensor, experts: int, bm: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev = ends.device
    entry = _TILE_SCRATCH.get(dev)
    cap = max(512, experts)
    if entry is None or entry[0].shape[0] < experts:
        tile_ends_buf = torch.empty((cap,), dtype=torch.int32, device=dev)
        total_m_buf = torch.empty((1,), dtype=torch.int32, device=dev)
        _TILE_SCRATCH[dev] = (tile_ends_buf, total_m_buf)
    else:
        tile_ends_buf, total_m_buf = entry
    e_pad = max(16, triton.next_power_of_2(experts))
    build_grouped_tile_table_kernel[(1,)](
        ends.contiguous(),
        tile_ends_buf,
        total_m_buf,
        E=experts,
        E_PAD=e_pad,
        BM=bm,
        num_warps=4,
    )
    return tile_ends_buf, total_m_buf


def _grouped_tile_cfg() -> tuple[int, int, int, int, int]:
    key = env_str("HALO_INKLING_FP8_GROUPED_TILE", "")
    return _GROUPED_TILES.get(key, (_GEMM_BM, _GEMM_BN, _GEMM_BK, 4, 3))


def fp8_grouped_backend() -> str:
    """Select grouped FP8 backend: ``auto`` (``exact`` active-expert tile map), ``persistent``, ``legacy``, ``scaled_mm``, or ``scaled_mm_fast``."""
    return env_str("HALO_INKLING_FP8_GROUPED_BACKEND", "auto").lower()


def _use_scaled_grouped_mm(device: torch.device) -> bool:
    mode = fp8_grouped_backend()
    if mode in ("triton", "exact", "persistent", "legacy"):
        return False
    cap = _device_cap(device)
    if mode in ("scaled_mm", "scaled_mm_fast"):
        return cap >= (9, 0)
    return False


def cast_fp8_rows(
    x: torch.Tensor, ids: torch.Tensor | None = None, weight_scales: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode contiguous rows into rowwise E4M3, optionally folding selected weight row scales."""
    if (weight_scales is None) != (ids is None):
        raise ValueError("Pass both the sorted expert IDs and weight scales for the gradient cast.")
    if not x.is_cuda:
        values = x.float()
        if weight_scales is not None:
            values = values * weight_scales.index_select(0, ids)
        peak = values.abs().amax(-1)
        scales = torch.where(peak == 0, 1.0, peak / E4M3_MAX)
        encoded = (values / scales.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
        return encoded.to(torch.float8_e4m3fn).contiguous(), scales.contiguous()

    width = x.shape[-1]
    out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
    total_rows = scales.numel()
    if total_rows:
        block_k = min(1024, max(16, triton.next_power_of_2(width)))
        block_r = 4
        grid = (triton.cdiv(total_rows, block_r),)
        cast_fp8_rows_kernel[grid](
            x.contiguous(),
            ids,
            weight_scales,
            out,
            scales,
            total_rows,
            K=width,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            MAX=E4M3_MAX,
            HAS_WEIGHT_SCALES=weight_scales is not None,
            num_warps=4,
        )
    return out, scales


def softcapped_swiglu_fp8(
    gate_up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softcapped SwiGLU on ``[M, 2*H]`` directly into ``(out_fp8[M, H], scales[M])``."""
    rows, total_cols = gate_up.shape
    half = total_cols // 2
    if not gate_up.is_cuda:
        g0, u0 = gate_up.float().split(half, dim=-1)
        act = (gate_softcap * torch.tanh(g0 / gate_softcap)) * torch.sigmoid(g0) * (
            up_softcap * torch.tanh(u0 / up_softcap)
        )
        peak = act.abs().amax(-1)
        scales = torch.where(peak == 0, 1.0, peak / E4M3_MAX)
        encoded = (act / scales.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
        return encoded.to(torch.float8_e4m3fn).contiguous(), scales.contiguous()

    out = torch.empty((rows, half), device=gate_up.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows,), device=gate_up.device, dtype=torch.float32)
    if rows and half:
        block_h = min(4096, max(16, triton.next_power_of_2(half)))
        block_r = 4 if block_h <= 1024 else (2 if block_h <= 2048 else 1)
        grid = (triton.cdiv(rows, block_r),)
        softcapped_swiglu_fp8_fwd_kernel[grid](
            gate_up.contiguous(),
            out,
            scales,
            rows,
            float(gate_softcap),
            float(up_softcap),
            H=half,
            BLOCK_R=block_r,
            BLOCK_H=block_h,
            MAX=E4M3_MAX,
            num_warps=4,
        )
    return out, scales


def fp8_grouped_fwd(
    x8: torch.Tensor,
    sx: torch.Tensor,
    weight: torch.Tensor,
    w_scales: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Grouped ``(X8 @ W8.T) * sx[:, None] * w_scales[e, None, :]`` for contiguous ``W8[E, N, K]``."""
    experts, n, k = weight.shape
    rows = x8.shape[0]
    if rows == 0:
        return x8.new_empty((0, n), dtype=torch.bfloat16)
    if not x8.is_cuda:
        out = torch.empty((rows, n), device=x8.device, dtype=torch.bfloat16)
        start = 0
        for e in range(experts):
            end = int(ends[e].item())
            if end > start:
                prod = x8[start:end].float() @ weight[e].float().t()
                out[start:end] = (prod * sx[start:end, None] * w_scales[e, None, :]).to(torch.bfloat16)
            start = end
        return out

    if _use_scaled_grouped_mm(x8.device):
        row = F.ScalingType.RowWise
        fast = fp8_grouped_backend() == "scaled_mm_fast"
        return F.scaled_grouped_mm(
            x8, weight.mT, sx, row, w_scales, row, offs=ends, output_dtype=torch.bfloat16, use_fast_accum=fast
        )

    bm, bn, bk, nw, ns = _grouped_tile_cfg()
    out = torch.empty((rows, n), device=x8.device, dtype=torch.bfloat16)
    mode = fp8_grouped_backend()
    if mode in ("legacy", "triton"):
        grid = ((triton.cdiv(rows, bm) + experts) * triton.cdiv(n, bn),)
        fp8_grouped_fwd_kernel[grid](
            x8,
            sx,
            weight,
            w_scales,
            ends,
            out,
            E=experts,
            E_PAD=triton.next_power_of_2(experts),
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        return out

    tile_ends, total_m_buf = _build_tile_table(ends, experts, bm)
    max_m_tiles = min(rows, (rows // bm) + experts)
    max_tiles = max(1, max_m_tiles * triton.cdiv(n, bn))
    e_pad = max(16, triton.next_power_of_2(experts))
    if mode == "persistent":
        num_ctas = min(max_tiles, _device_sm_count(x8.device) * 4)
        fp8_grouped_fwd_persistent_kernel[(num_ctas,)](
            x8,
            sx,
            weight,
            w_scales,
            ends,
            tile_ends,
            total_m_buf,
            out,
            E=experts,
            E_PAD=e_pad,
            N=n,
            K=k,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_M=4,
            NUM_CTAS=num_ctas,
            num_warps=nw,
            num_stages=ns,
        )
        return out

    fp8_grouped_fwd_exact_kernel[(max_tiles,)](
        x8,
        sx,
        weight,
        w_scales,
        ends,
        tile_ends,
        total_m_buf,
        out,
        E=experts,
        E_PAD=e_pad,
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=4,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def fp8_grouped_dgrad(dy: torch.Tensor, scales: torch.Tensor, weight: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Grouped ``(dY8 @ W8) * scales[:, None]`` for contiguous ``W8[E, K, N]``."""
    experts, k, n = weight.shape
    rows = dy.shape[0]
    if rows == 0:
        return dy.new_empty((0, n), dtype=torch.bfloat16)
    if not dy.is_cuda:
        dx = torch.empty((rows, n), device=dy.device, dtype=torch.bfloat16)
        start = 0
        for e in range(experts):
            end = int(ends[e].item())
            if end > start:
                dx[start:end] = ((dy[start:end].float() @ weight[e].float()) * scales[start:end, None]).to(
                    torch.bfloat16
                )
            start = end
        return dx

    bm, bn, bk, nw, ns = _grouped_tile_cfg()
    dx = torch.empty((rows, n), device=dy.device, dtype=torch.bfloat16)
    mode = fp8_grouped_backend()
    if mode in ("legacy", "triton"):
        grid = ((triton.cdiv(rows, bm) + experts) * triton.cdiv(n, bn),)
        fp8_grouped_dgrad_kernel[grid](
            dy,
            scales,
            weight,
            ends,
            dx,
            E=experts,
            E_PAD=triton.next_power_of_2(experts),
            K=k,
            N=n,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=nw,
            num_stages=ns,
        )
        return dx

    tile_ends, total_m_buf = _build_tile_table(ends, experts, bm)
    max_m_tiles = min(rows, (rows // bm) + experts)
    max_tiles = max(1, max_m_tiles * triton.cdiv(n, bn))
    e_pad = max(16, triton.next_power_of_2(experts))
    if mode == "persistent":
        num_ctas = min(max_tiles, _device_sm_count(dy.device) * 4)
        fp8_grouped_dgrad_persistent_kernel[(num_ctas,)](
            dy,
            scales,
            weight,
            ends,
            tile_ends,
            total_m_buf,
            dx,
            E=experts,
            E_PAD=e_pad,
            K=k,
            N=n,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_M=4,
            NUM_CTAS=num_ctas,
            num_warps=nw,
            num_stages=ns,
        )
        return dx

    fp8_grouped_dgrad_exact_kernel[(max_tiles,)](
        dy,
        scales,
        weight,
        ends,
        tile_ends,
        total_m_buf,
        dx,
        E=experts,
        E_PAD=e_pad,
        K=k,
        N=n,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=4,
        num_warps=nw,
        num_stages=ns,
    )
    return dx


def fp8_grouped_dgrad_bf16(
    dy: torch.Tensor, weight: torch.Tensor, w_scales: torch.Tensor, ends: torch.Tensor
) -> torch.Tensor:
    """Grouped ``(dY * w_scales[e]) @ W8`` on BF16 ``dY`` without casting ``dY`` to FP8."""
    experts, k, n = weight.shape
    rows = dy.shape[0]
    if rows == 0:
        return dy.new_empty((0, n), dtype=torch.bfloat16)
    if not dy.is_cuda:
        dx = torch.empty((rows, n), device=dy.device, dtype=torch.bfloat16)
        start = 0
        for e in range(experts):
            end = int(ends[e].item())
            if end > start:
                scaled_dy = dy[start:end].float() * w_scales[e, None, :]
                dx[start:end] = (scaled_dy.to(torch.bfloat16).float() @ weight[e].float()).to(torch.bfloat16)
            start = end
        return dx

    dx = torch.empty((rows, n), device=dy.device, dtype=torch.bfloat16)
    bm, bn, bk = _GEMM_BM, _GEMM_BN, 64
    grid = ((triton.cdiv(rows, bm) + experts) * triton.cdiv(n, bn),)
    fp8_grouped_dgrad_bf16_kernel[grid](
        dy.contiguous(),
        weight,
        w_scales,
        ends,
        dx,
        E=experts,
        E_PAD=triton.next_power_of_2(experts),
        K=k,
        N=n,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=8,
        num_stages=3,
    )
    return dx


_DGRAD_SCRATCH: dict[torch.device, torch.Tensor] = {}
_DGRAD_ONES: dict[tuple[torch.device, int, int], torch.Tensor] = {}
_WT_CACHE: dict[tuple[int, int, tuple[int, ...], tuple[int, ...], torch.device], torch.Tensor] = {}
_WT_CACHE_BYTES: int = 0
_WT_CACHE_BUDGET_BYTES: int = 0
_WT_MIN_HEADROOM_BYTES = 8 * (1024**3)
_WT_MAX_ENTRIES = 64


def set_fp8_w_t_cache_budget_bytes(budget_bytes: int) -> None:
    """Bound cached ``[E, K, N]`` transposed expert weights to spare SAC slack."""
    global _WT_CACHE_BUDGET_BYTES
    _WT_CACHE_BUDGET_BYTES = max(0, int(budget_bytes))


def clear_fp8_w_t_cache() -> None:
    """Release cached transposed FP8 expert weights before re-measuring SAC peaks."""
    global _WT_CACHE_BYTES
    _WT_CACHE.clear()
    _WT_CACHE_BYTES = 0


def maybe_get_cached_w_t(w_q: torch.Tensor) -> torch.Tensor | None:
    """Return cached ``[E, K, N]`` transpose on CUDA within the spare SAC budget."""
    global _WT_CACHE_BYTES
    if not w_q.is_cuda or w_q.numel() == 0:
        return None
    key = (w_q.data_ptr(), w_q.numel(), tuple(w_q.shape), tuple(w_q.stride()), w_q.device)
    cached = _WT_CACHE.get(key)
    if cached is not None:
        return cached
    if _WT_CACHE_BUDGET_BYTES <= 0 or len(_WT_CACHE) >= _WT_MAX_ENTRIES:
        return None
    needed = w_q.numel() * w_q.element_size()
    if _WT_CACHE_BYTES + needed > _WT_CACHE_BUDGET_BYTES:
        return None
    free_driver, _ = torch.cuda.mem_get_info(w_q.device)
    unallocated = free_driver + (torch.cuda.memory_reserved(w_q.device) - torch.cuda.memory_allocated(w_q.device))
    if unallocated - needed <= _WT_MIN_HEADROOM_BYTES:
        return None
    w_t = transpose_fp8_3d(w_q)
    _WT_CACHE[key] = w_t
    _WT_CACHE_BYTES += needed
    return w_t


def transpose_fp8_3d(w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Transpose contiguous ``w [E, N, K]`` to ``[E, K, N]``."""
    num_experts, n_dim, k_dim = w.shape
    w = w.contiguous()
    if out is None:
        out = torch.empty((num_experts, k_dim, n_dim), dtype=w.dtype, device=w.device)
    if num_experts == 0 or n_dim == 0 or k_dim == 0:
        return out
    if w.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
        if n_dim % 128 == 0 and k_dim % 128 == 0 and w.is_cuda:
            bn = bk = 128
            warps = 8
        else:
            bn = bk = 64
            warps = 4
        grid = (num_experts, triton.cdiv(n_dim, bn) * triton.cdiv(k_dim, bk))
        transpose_fp8_3d_kernel[grid](
            w.view(torch.uint8),
            out.view(torch.uint8),
            N=n_dim,
            K=k_dim,
            BN=bn,
            BK=bk,
            num_warps=warps,
            num_stages=2,
        )
        return out
    out.copy_(w.transpose(1, 2))
    return out


def _get_dgrad_scratch_view(w: torch.Tensor) -> torch.Tensor:
    num_experts, n_dim, k_dim = w.shape
    needed = num_experts * k_dim * n_dim
    buf = _DGRAD_SCRATCH.get(w.device)
    if buf is None or buf.numel() < needed:
        buf = torch.empty((needed,), dtype=w.dtype, device=w.device)
        _DGRAD_SCRATCH[w.device] = buf
    return buf[:needed].view(num_experts, k_dim, n_dim)


def _get_dgrad_ones(device: torch.device, num_experts: int, k_dim: int) -> torch.Tensor:
    key = (device, num_experts, k_dim)
    ones = _DGRAD_ONES.get(key)
    if ones is None:
        ones = torch.ones((num_experts, k_dim), dtype=torch.float32, device=device)
        _DGRAD_ONES[key] = ones
    return ones


def fp8_grouped_dgrad_via_transpose(
    dy: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
    ids: torch.Tensor,
    w_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM90-fast grouped FP8 dgrad via ``cast_fp8_rows(dy, ids, w_scales)`` + ``fp8_grouped_fwd(w_t)``."""
    m_total = dy.shape[0]
    num_experts, _, k_out = w_q.shape
    if m_total == 0:
        return torch.empty((0, k_out), dtype=dy.dtype, device=dy.device)
    dy_q, sy = cast_fp8_rows(dy, ids, w_scales)
    if w_t is None:
        w_t = maybe_get_cached_w_t(w_q)
    if w_t is None:
        w_t = transpose_fp8_3d(w_q, _get_dgrad_scratch_view(w_q))
    ones = _get_dgrad_ones(dy.device, num_experts, k_out)
    return fp8_grouped_fwd(dy_q, sy, w_t, ones, offs)


def quantize_linear_weight_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode frozen ``weight [N, K]`` rowwise + colwise for forward/backward ``torch._scaled_mm``."""
    w_q, w_s = cast_fp8_rows(weight.contiguous())
    wt_q, wt_s = cast_fp8_rows(weight.t().contiguous())
    return w_q, w_s.unsqueeze(0).contiguous(), wt_q, wt_s.unsqueeze(0).contiguous()


def supports_frozen_fp8_linear(x: torch.Tensor, n_out: int, k_in: int) -> bool:
    if not x.is_cuda or x.numel() == 0 or k_in % 16 != 0 or n_out % 16 != 0:
        return False
    return _device_cap(x.device)[0] >= 9


class _FrozenFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        wt_q: torch.Tensor,
        wt_s: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k_in = orig_shape[-1]
        n_out = w_q.shape[0]
        x_2d = x.reshape(-1, k_in)
        m = x_2d.shape[0]
        pad = (-m) % 16
        if pad:
            x_2d = torch.cat([x_2d, x_2d.new_zeros(pad, k_in)], dim=0)
        x_q, x_s = cast_fp8_rows(x_2d)
        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        y_2d = torch._scaled_mm(
            x_q,
            w_q.t(),
            scale_a=x_s.unsqueeze(1),
            scale_b=w_s,
            out_dtype=out_dtype,
            use_fast_accum=False,
        )
        if pad:
            y_2d = y_2d[:m]
        ctx.save_for_backward(wt_q, wt_s)
        ctx.out_dtype = x.dtype
        return y_2d.reshape(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        wt_q, wt_s = ctx.saved_tensors
        orig_shape = grad_out.shape
        n_out = orig_shape[-1]
        k_in = wt_q.shape[0]
        dy_2d = grad_out.reshape(-1, n_out)
        m = dy_2d.shape[0]
        pad = (-m) % 16
        if pad:
            dy_2d = torch.cat([dy_2d, dy_2d.new_zeros(pad, n_out)], dim=0)
        dy_q, dy_s = cast_fp8_rows(dy_2d)
        out_dtype = ctx.out_dtype if ctx.out_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        dx_2d = torch._scaled_mm(
            dy_q,
            wt_q.t(),
            scale_a=dy_s.unsqueeze(1),
            scale_b=wt_s,
            out_dtype=out_dtype,
            use_fast_accum=False,
        )
        if pad:
            dx_2d = dx_2d[:m]
        return dx_2d.reshape(*orig_shape[:-1], k_in), None, None, None, None


def frozen_fp8_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    wt_q: torch.Tensor,
    wt_s: torch.Tensor,
    fallback_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Frozen dense linear using rowwise E4M3 ``torch._scaled_mm`` when supported, else BF16 ``F.linear``."""
    n_out, k_in = w_q.shape
    if supports_frozen_fp8_linear(x, n_out, k_in):
        return _FrozenFP8LinearFunction.apply(x, w_q, w_s, wt_q, wt_s)
    if fallback_weight is not None:
        return torch.nn.functional.linear(x, fallback_weight)
    deq = w_q.float() * w_s.t()
    return torch.nn.functional.linear(x, deq.to(x.dtype))
