"""Stable expert grouping by counting sort on CUDA, sized by the receive counts or every slot at EP1."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
_LOCAL_SCAN_SLOTS = 8192
_LOCAL_SCAN_EXPERTS = 256
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


@triton.jit
def _block_histogram(
    experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr, E_PAD: tl.constexpr
):
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    return tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    counts = _block_histogram(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS, E_PAD)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit
def _finish_scan(totals, offs_ptr, ok_ptr, n_local, n_valid, E_PAD: tl.constexpr):
    end = tl.cumsum(totals, axis=0)
    e = tl.arange(0, E_PAD)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))
    return end - totals


@triton.jit
def _block_shifts(running, h):
    # Both prefixes include the current bin, so their difference needs no exclusive scan.
    return running[None, :] + tl.cumsum(h, axis=0) - tl.cumsum(h, axis=1)


@triton.jit(do_not_specialize=["n_rows", "n_blocks", "n_valid"])
def _local_scan_kernel(
    experts_ptr,
    offs_ptr,
    shift_ptr,
    ok_ptr,
    n_rows,
    n_blocks,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Keep all block histograms in one program. A non-power-of-two top-k can nearly double the block count.
    b = tl.arange(0, CHUNK)
    h = tl.zeros((CHUNK, E_PAD), dtype=tl.int32)
    for i in range(n_blocks):
        counts = _block_histogram(
            experts_ptr + i * ROWS * TOP_K, n_rows - i * ROWS, n_local, TOP_K, K_PAD, ROWS, E_PAD
        )
        h = tl.where(b[:, None] == i, counts[None, :], h)
    running = _finish_scan(tl.sum(h, axis=0), offs_ptr, ok_ptr, n_local, n_valid, E_PAD)
    tile = b[:, None] * E_PAD + tl.arange(0, E_PAD)[None, :]
    tl.store(shift_ptr + tile, _block_shifts(running, h), mask=(b < n_blocks)[:, None])


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid, the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    running = _finish_scan(totals, offs_ptr, ok_ptr, n_local, n_valid, E_PAD)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        tl.store(shift_ptr + tile, _block_shifts(running, h), mask=in_range)
        running += tl.sum(h, axis=0)


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    # Keep the stable (expert, lane) key narrow when the non-local sentinel fits too.
    key_ty: tl.constexpr = tl.int32 if E_PAD < (1 << (31 - LANE_BITS)) else tl.int64
    key = tl.where(local, expert, n_local).to(key_ty)
    packed = tl.sort((key << LANE_BITS) | lane.to(key_ty))
    s_key = packed >> LANE_BITS
    s_lane = (packed - (s_key << LANE_BITS)).to(tl.int64)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    # The lane permutation gives each gate a unique slot. Write its gradient index directly.
    tl.store(dest_ptr + s_slot, s_dest.to(tl.int32), mask=(s_row < n_rows) & (s_lane % K_PAD < TOP_K))
    # Sort by (row, destination) once. Padding and non-local slots have the largest destination, n_valid.
    row_key = (s_lane // K_PAD) << 32
    row_dest = tl.sort(row_key | s_dest) - ((lane // K_PAD).to(tl.int64) << 32)
    tl.store(inv_map_ptr + slot, row_dest, mask=exists)


def _supports_local_scan(num_local_experts: int) -> bool:
    # Reserve the single-program scan for histograms with at least one warp of bins.
    return 32 <= num_local_experts <= _LOCAL_SCAN_EXPERTS


@triton.jit(do_not_specialize=["slots", "valid", "stride"], do_not_specialize_on_alignment=["dy"])
def _restore_gate_grad_kernel(dy, dest, grad, slots, valid, stride, BLOCK: tl.constexpr):
    """Restore slot order and widen the sorted gradient to fp32. A remote slot reads zero."""
    slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(dest + slot, mask=slot < slots, other=valid).to(tl.int64)
    value = tl.load(dy + row * stride, mask=row < valid, other=0.0)
    tl.store(grad + slot, value, mask=slot < slots)


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
        weight_dtype: torch.dtype | None,
    ):
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = triton.cdiv(n_rows, rows)
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts, weights = experts.contiguous(), weights.contiguous()
        # Keep the status pointer 16-byte aligned, and keep the temporary histogram out of the offsets' storage.
        ok_start = (num_local_experts + 3) & ~3
        status = torch.empty(ok_start + 1, dtype=torch.int32, device=device)
        offs, ok = status[:num_local_experts], status[ok_start:]
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
        # Round only the selected gates, at the store that feeds the weighted unpermute.
        sorted_weights = torch.empty(n_valid, dtype=weight_dtype or weights.dtype, device=device)
        sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        if counts is None and n_valid <= _LOCAL_SCAN_SLOTS and _supports_local_scan(num_local_experts):
            shift = torch.empty(n_blocks * e_pad, dtype=torch.int32, device=device)
            chunk = triton.next_power_of_2(triton.cdiv(_LOCAL_SCAN_SLOTS, rows * top_k))
            _local_scan_kernel[(1,)](
                experts, offs, shift, ok, n_rows, n_blocks, num_local_experts, n_valid, CHUNK=chunk, **block
            )
        else:
            stride = (n_blocks * e_pad + 3) & ~3
            hist, shift = torch.empty((2, stride), dtype=torch.int32, device=device).unbind()
            _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
            _scan_kernel[(1,)](
                hist,
                offs,
                shift,
                ok,
                n_blocks,
                num_local_experts,
                n_valid,
                E_PAD=e_pad,
                CHUNK=max(1, _SCAN_TILE // e_pad),
            )
        # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
        _place_kernel[(n_blocks,)](
            experts,
            weights,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            n_rows,
            num_local_experts,
            n_valid,
            LANE_BITS=_LANE_BITS,
            **block,
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.all_local = counts is None
        ctx.restore_fp32 = weights.dtype == torch.float32 and sorted_weights.dtype in (torch.bfloat16, torch.float16)
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None, None
        (dest,) = ctx.saved_tensors
        if ctx.restore_fp32 and not torch.is_grad_enabled():
            # Keep the differentiable gather for higher derivatives. The common backward needs one launch.
            grad = torch.empty(ctx.weights_shape, dtype=torch.float32, device=dest.device)
            if sorted_weights_grad.numel():
                _restore_gate_grad_kernel[(triton.cdiv(dest.numel(), _BLOCK_SLOTS),)](
                    sorted_weights_grad,
                    dest,
                    grad,
                    dest.numel(),
                    sorted_weights_grad.numel(),
                    sorted_weights_grad.stride(0),
                    BLOCK=_BLOCK_SLOTS,
                )
            else:
                grad.zero_()
            return grad, None, None, None, None
        # Only a distributed receive can index the zero gradient at n_valid.
        source = sorted_weights_grad if ctx.all_local else F.pad(sorted_weights_grad, (0, 1))
        grad = source.gather(0, dest)
        return grad.view(ctx.weights_shape), None, None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    weight_dtype: torch.dtype | None = None,
):
    return _CountingSort.apply(weights, experts, num_local_experts, counts, weight_dtype)


def _argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    *,
    weight_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels
    take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels
    by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both
    paths return the same integers in the same order. Only the sorted weights take ``weight_dtype``."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort(experts, weights, num_local_experts, counts, weight_dtype)
    if weight_dtype is not None:
        weights = weights.to(weight_dtype)
    return _argsort_routing(experts, weights, num_local_experts, counts)


def warm_route_sort_kernels(
    top_k: int, num_local_experts: int, device: torch.device, weight_dtype: torch.dtype | None = None
) -> None:
    """Warm the general sort and backward, plus the fused local scan where a short receive can select it."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts, weight_dtype=weight_dtype)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
    if _supports_local_scan(num_local_experts):
        sort_routing_by_expert(experts, weights, num_local_experts, None, weight_dtype=weight_dtype)
