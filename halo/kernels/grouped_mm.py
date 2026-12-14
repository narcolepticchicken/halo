"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad,
    fp8_grouped_dgrad_via_transpose,
    fp8_grouped_fwd,
    maybe_get_cached_w_t,
    softcapped_swiglu_fp8,
)
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.softcapped_swiglu import packed_softcapped_swiglu_backward

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        # dA reads B, dB reads A. Frozen experts still propagate dA through both
        # projections, but neither projection needs its routed activations for dB.
        need_a, need_b = ctx.needs_input_grad[:2]
        ctx.save_for_backward(mat_a if need_b else None, mat_b if need_a else None, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def _validate_frozen_fp8_args(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, offs: torch.Tensor, ids: torch.Tensor, expected_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.requires_grad or scales.requires_grad:
        raise ValueError("Frozen FP8 grouped GEMM computes input gradients only. Freeze both weight and scales.")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32:
        raise ValueError("Frozen FP8 grouped GEMM requires bf16 input, E4M3 weights and fp32 row scales.")
    if any(t.device != x.device for t in (weight, scales, offs, ids)):
        raise ValueError("Frozen FP8 grouped GEMM requires operands and routing metadata on one device.")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (offs, ids)):
        raise ValueError("Expert IDs and cumulative ends must be int32 or int64.")
    if (
        weight.ndim != 3
        or weight.shape[:2] != scales.shape
        or not weight.is_contiguous()
        or not scales.is_contiguous()
        or x.ndim != 2
        or expected_k != weight.shape[-1]
        or offs.shape != (weight.shape[0],)
        or ids.shape != (x.shape[0],)
    ):
        raise ValueError(
            "Expected contiguous [E,N,K] weights, [E,N] scales, [E] ends and one expert ID per input row."
        )
    return offs.to(torch.int32).contiguous(), ids.contiguous()


class _FrozenFP8GroupedMM(Function):
    """Forward computes (X8 @ W8.T), backward computes (dY8 @ W8). Zero activation tensor saved for wgrad."""

    @staticmethod
    def forward(ctx, x, weight, scales, offs, ids):
        ctx.save_for_backward(weight, scales, offs, ids)
        if x.shape[0] == 0:
            return x.new_empty((0, weight.shape[1]))
        encoded, sx = cast_fp8_rows(x)
        return fp8_grouped_fwd(encoded, sx, weight, scales, offs)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        weight, scales, offs, ids = ctx.saved_tensors
        if grad_output.is_cuda and torch.cuda.get_device_capability(grad_output.device) == (9, 0):
            return fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids), None, None, None, None
        w_t = maybe_get_cached_w_t(weight)
        if w_t is not None:
            return (
                fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids, w_t=w_t),
                None,
                None,
                None,
                None,
            )
        dy, sy = cast_fp8_rows(grad_output, ids, scales)
        return fp8_grouped_dgrad(dy, sy, weight, offs), None, None, None, None


class _FrozenFP8SwiGLUDownFunction(Function):
    """Fused softcapped SwiGLU-to-E4M3 followed by down_proj grouped FP8 GEMM without a bf16 hidden tensor."""

    @staticmethod
    def forward(ctx, gate_up, weight, scales, offs, ids, gate_softcap: float, up_softcap: float):
        ctx.save_for_backward(gate_up, weight, scales, offs, ids)
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        if gate_up.shape[0] == 0:
            return gate_up.new_empty((0, weight.shape[1]))
        h8, sh = softcapped_swiglu_fp8(gate_up, gate_softcap, up_softcap)
        return fp8_grouped_fwd(h8, sh, weight, scales, offs)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        gate_up, weight, scales, offs, ids = ctx.saved_tensors
        if grad_output.is_cuda and torch.cuda.get_device_capability(grad_output.device) == (9, 0):
            dh = fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids)
        elif (w_t := maybe_get_cached_w_t(weight)) is not None:
            dh = fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids, w_t=w_t)
        else:
            dy, sy = cast_fp8_rows(grad_output, ids, scales)
            dh = fp8_grouped_dgrad(dy, sy, weight, offs)
        dgate_up = packed_softcapped_swiglu_backward(gate_up, dh, ctx.gate_softcap, ctx.up_softcap)
        return dgate_up, None, None, None, None, None, None


def frozen_fp8_grouped_mm(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, offs: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    """Routed bf16 rows times a frozen E4M3 bank ``[E, N, K]``, grouped by cumulative ends."""
    offs_i32, ids_c = _validate_frozen_fp8_args(x, weight, scales, offs, ids, x.shape[1])
    return _FrozenFP8GroupedMM.apply(x, weight, scales, offs_i32, ids_c)


def frozen_fp8_swiglu_down(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    offs: torch.Tensor,
    ids: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    """Fused softcapped SwiGLU on ``[M, 2H]`` directly quantized to E4M3 and contracted by ``down_proj`` ``[E, N, H]``."""
    if gate_up.shape[1] % 2 != 0:
        raise ValueError(f"Expected even packed gate_up width, got {gate_up.shape[1]}.")
    offs_i32, ids_c = _validate_frozen_fp8_args(gate_up, weight, scales, offs, ids, gate_up.shape[1] // 2)
    return _FrozenFP8SwiGLUDownFunction.apply(
        gate_up, weight, scales, offs_i32, ids_c, float(gate_softcap), float(up_softcap)
    )


class _FrozenFP8PermuteGroupedMM(Function):
    """Quantize unique ``tokens [T, K]`` once to E4M3, gather in 1-byte FP8, and run grouped GEMM."""

    @staticmethod
    def forward(ctx, tokens, sorted_token_idx, inv_map, weight, scales, offs, ids):
        ctx.save_for_backward(inv_map, weight, scales, offs, ids)
        if sorted_token_idx.shape[0] == 0:
            return tokens.new_empty((0, weight.shape[1]))
        tok_q, tok_s = cast_fp8_rows(tokens)
        perm_q = tok_q.index_select(0, sorted_token_idx)
        perm_s = tok_s.index_select(0, sorted_token_idx)
        return fp8_grouped_fwd(perm_q, perm_s, weight, scales, offs)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        inv_map, weight, scales, offs, ids = ctx.saved_tensors
        if grad_output.shape[0] == 0:
            grad_tokens = grad_output.new_zeros((inv_map.shape[0], weight.shape[2]))
            return grad_tokens, None, None, None, None, None, None
        if grad_output.is_cuda and torch.cuda.get_device_capability(grad_output.device) == (9, 0):
            grad_perm = fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids)
        elif (w_t := maybe_get_cached_w_t(weight)) is not None:
            grad_perm = fp8_grouped_dgrad_via_transpose(grad_output, weight, scales, offs, ids, w_t=w_t)
        else:
            dy, sy = cast_fp8_rows(grad_output, ids, scales)
            grad_perm = fp8_grouped_dgrad(dy, sy, weight, offs)
        return gather_reduce_rows(grad_perm, inv_map), None, None, None, None, None, None


def frozen_fp8_permute_grouped_mm(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    offs: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Fused token-quantize + FP8 permute + grouped ``gate_up`` GEMM."""
    if (
        tokens.ndim != 2
        or weight.ndim != 3
        or weight.shape[2] != tokens.shape[1]
        or scales.shape != weight.shape[:2]
        or offs.shape != (weight.shape[0],)
        or ids.shape != (sorted_token_idx.shape[0],)
    ):
        raise ValueError(
            "Expected 2D tokens, contiguous [E,N,K] weights, [E,N] scales, [E] ends and expert IDs per sorted row."
        )
    return _FrozenFP8PermuteGroupedMM.apply(
        tokens,
        sorted_token_idx.contiguous(),
        inv_map,
        weight,
        scales,
        offs.to(torch.int32).contiguous(),
        ids.contiguous(),
    )
