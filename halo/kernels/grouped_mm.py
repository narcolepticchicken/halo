"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), offsets cast to the int32 the kernel requires, and an SM90
small-M 1x1-cluster persistent Triton grouped GEMM + fused ``squared_relu`` FFN avoiding CUTLASS 2x1 M-cluster padding."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import nemotron_scan_kernel_enabled
from halo.kernels.squared_relu import squared_relu

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

_SM90_SMALL_M_AVG_CAP = 96
_SM90_MIN_EXPERTS = 8
_SM90_MAX_EXPERTS = 1024
_SM90_BLOCK_M = 64
_SM90_BLOCK_N = 128
_SM90_BLOCK_K = 128
_SM90_GROUP_M = 4

_sm_count_cache: dict[int, tuple[int, int]] = {}
_warmed_keys: set[tuple[torch.device, int, int, int]] = set()


def _device_major_and_sms(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _sm_count_cache.get(idx)
    if cached is None:
        props = torch.cuda.get_device_properties(idx)
        cached = (int(props.major), int(props.multi_processor_count))
        _sm_count_cache[idx] = cached
    return cached


def _materialize_broadcast_grad(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output


@triton.jit(do_not_specialize=["capacity"])
def _build_m_tiles_kernel(
    offs_ptr,
    table,
    capacity,
    num_experts,
    E_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e = tl.arange(0, E_PAD)
    valid_e = e < num_experts
    end = tl.load(offs_ptr + e, mask=valid_e, other=0)
    prev = tl.load(offs_ptr + e - 1, mask=valid_e & (e > 0), other=0)
    count = tl.where(valid_e, end - prev, 0)
    n_tiles = (count + BLOCK_M - 1) // BLOCK_M
    cum_tiles = tl.cumsum(n_tiles, axis=0)
    total = tl.sum(n_tiles, axis=0)
    tl.store(table + 3 * capacity, total)
    base_tile = cum_tiles - n_tiles
    max_t = tl.max(n_tiles, axis=0)
    for t in range(0, max_t):
        active = valid_e & (t < n_tiles)
        out_idx = base_tile + t
        m0 = prev + t * BLOCK_M
        rem = count - t * BLOCK_M
        mc = tl.minimum(rem, BLOCK_M)
        tl.store(table + out_idx, e, mask=active)
        tl.store(table + capacity + out_idx, m0, mask=active)
        tl.store(table + 2 * capacity + out_idx, mc, mask=active)


@triton.jit(do_not_specialize=["save_z", "capacity"])
def _grouped_mm_1x1_persistent_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    z_aux_ptr,
    table,
    capacity,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_be,
    stride_bk,
    stride_bn,
    save_z,
    EPILOGUE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m_tiles = tl.load(table + 3 * capacity)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    total_work = num_m_tiles * num_n_tiles

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    for tile_id in range(pid, total_work, NUM_SMS):
        group_size = GROUP_M * num_n_tiles
        group_id = tile_id // group_size
        first_m = group_id * GROUP_M
        in_group = tile_id % group_size
        # Only a short final group needs a runtime divisor.
        if first_m + GROUP_M <= num_m_tiles:
            m_tile = first_m + in_group % GROUP_M
            n_tile = in_group // GROUP_M
        else:
            group_m = num_m_tiles - first_m
            m_tile = first_m + in_group % group_m
            n_tile = in_group // group_m

        expert_id = tl.load(table + m_tile).to(tl.int64)
        m_start = tl.load(table + capacity + m_tile).to(tl.int64)
        m_count = tl.load(table + 2 * capacity + m_tile)

        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < m_count
        mask_n = offs_n < N

        a_base = a_ptr + (m_start + offs_m[:, None]) * stride_am
        b_base = b_ptr + expert_id * stride_be + offs_n[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            # N tiles reuse the same token rows, while a small expert often streams its weights only once.
            a = tl.load(
                a_base + k_idx[None, :],
                mask=mask_m[:, None] if K % BLOCK_K == 0 else mask_m[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            b_offsets = b_base + k_idx[:, None] * stride_bk
            if K % BLOCK_K == 0 and N % BLOCK_N == 0:
                b = tl.load(b_offsets, eviction_policy="evict_first")
            else:
                if K % BLOCK_K == 0:
                    b_mask = mask_n[None, :]
                elif N % BLOCK_N == 0:
                    b_mask = mask_k[:, None]
                else:
                    b_mask = mask_k[:, None] & mask_n[None, :]
                b = tl.load(b_offsets, mask=b_mask, other=0.0, eviction_policy="evict_first")
            acc = tl.dot(a, b, acc)

        out_off = (m_start + offs_m[:, None]) * N + offs_n[None, :]
        mask_out = mask_m[:, None] & mask_n[None, :]

        if EPILOGUE == 0:
            tl.store(c_ptr + out_off, acc.to(tl.bfloat16), mask=mask_out)
        elif EPILOGUE == 1:
            z_bf16 = acc.to(tl.bfloat16)
            if save_z:
                tl.store(z_aux_ptr + out_off, z_bf16, mask=mask_out)
            zf = tl.maximum(z_bf16.to(tl.float32), 0.0)
            tl.store(c_ptr + out_off, (zf * zf).to(tl.bfloat16), mask=mask_out)
        elif EPILOGUE == 2:
            z_bf16 = tl.load(z_aux_ptr + out_off, mask=mask_out, other=0.0).to(tl.bfloat16)
            zf = z_bf16.to(tl.float32)
            dy_bf16 = acc.to(tl.bfloat16).to(tl.float32)
            two_z = (2.0 * zf).to(tl.bfloat16).to(tl.float32)
            dz = tl.where(zf > 0.0, two_z * dy_bf16, 0.0).to(tl.bfloat16)
            tl.store(c_ptr + out_off, dz, mask=mask_out)


def supports_sm90_small_m_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """True on Hopper SM90 when small-M per expert causes PyTorch's 2x1 M-cluster CUTLASS kernel to over-pad."""
    if (
        offs is None
        or not (mat_a.is_cuda and mat_b.is_cuda and offs.is_cuda)
        or mat_a.dtype != torch.bfloat16
        or mat_b.dtype != torch.bfloat16
        or mat_a.ndim != 2
        or mat_b.ndim != 3
        or offs.ndim != 1
        or not nemotron_scan_kernel_enabled()
    ):
        return False
    num_experts = offs.shape[0]
    m_tot = mat_a.shape[0]
    if (
        not _SM90_MIN_EXPERTS <= num_experts <= _SM90_MAX_EXPERTS
        or not 0 < m_tot <= _SM90_SMALL_M_AVG_CAP * num_experts
    ):
        return False
    if mat_a.shape[1] != mat_b.shape[1] or mat_b.shape[0] != num_experts:
        return False
    major, _ = _device_major_and_sms(mat_a.device)
    return major == 9


def _build_m_tile_table(offs: torch.Tensor, m_tot: int, block_m: int = _SM90_BLOCK_M) -> tuple[torch.Tensor, int]:
    """One pointer and a column stride for the expert, row start, row count and trailing tile total."""
    num_experts = int(offs.shape[0])
    # At most one partial tile per expert. Align each column even at ragged row counts.
    alignment = GROUPED_MM_STRIDE_ALIGNMENT_BYTES // torch.int32.itemsize
    max_tiles = ((m_tot // block_m + num_experts + alignment - 1) // alignment) * alignment
    table = torch.empty(3 * max_tiles + 1, device=offs.device, dtype=torch.int32)
    e_pad = max(16, triton.next_power_of_2(num_experts))
    _build_m_tiles_kernel[(1,)](
        offs,
        table,
        max_tiles,
        num_experts,
        E_PAD=e_pad,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return table, max_tiles


def build_grouped_m_tiles(
    offs: torch.Tensor, m_tot: int, block_m: int = _SM90_BLOCK_M
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose the four schedule columns as views for callers that need them separately."""
    table, capacity = _build_m_tile_table(offs, m_tot, block_m)
    return table.split((capacity, capacity, capacity, 1))


def _launch_sm90_1x1_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    tiles: tuple[torch.Tensor, int],
    *,
    epilogue: int = 0,
    z_aux: torch.Tensor | None = None,
) -> torch.Tensor:
    if mat_a.stride(-1) != 1:
        mat_a = mat_a.contiguous()
    m_tot, k_dim = mat_a.shape
    n_dim = mat_b.shape[2]
    out = torch.empty((m_tot, n_dim), device=mat_a.device, dtype=torch.bfloat16)
    aux = z_aux if z_aux is not None else out
    _, num_sms = _device_major_and_sms(mat_a.device)
    _grouped_mm_1x1_persistent_kernel[(num_sms,)](
        mat_a,
        mat_b,
        out,
        aux,
        *tiles,
        n_dim,
        k_dim,
        mat_a.stride(0),
        *mat_b.stride(),
        int(z_aux is not None),
        EPILOGUE=epilogue,
        BLOCK_M=_SM90_BLOCK_M,
        BLOCK_N=_SM90_BLOCK_N,
        BLOCK_K=_SM90_BLOCK_K,
        GROUP_M=_SM90_GROUP_M,
        NUM_SMS=num_sms,
        num_warps=8,
        num_stages=3,
    )
    return out


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool, tiles=None):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    grad_output = _materialize_broadcast_grad(grad_output)
    if needs_a:
        mat_bt = mat_b.transpose(-2, -1)
        if supports_sm90_small_m_grouped_mm(grad_output, mat_bt, offs):
            if tiles is None:
                tiles = _build_m_tile_table(offs, grad_output.shape[0])
            elif len(tiles) == 4:
                # Callers may pass independent columns in build_grouped_m_tiles order.
                tiles = torch.cat(tiles), tiles[0].numel()
            grad_a = _launch_sm90_1x1_grouped_mm(grad_output, mat_bt, tiles, epilogue=0)
        else:
            grad_a = F.grouped_mm(grad_output, mat_bt, offs=offs)
    else:
        grad_a = None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if supports_sm90_small_m_grouped_mm(mat_a, mat_b, offs):
            tiles = _build_m_tile_table(offs, mat_a.shape[0])
            out = _launch_sm90_1x1_grouped_mm(mat_a, mat_b, tiles, epilogue=0)
            ctx.tiles = tiles if needs_a else None
        else:
            out = F.grouped_mm(mat_a, mat_b, offs=offs)
            ctx.tiles = None
        ctx.save_for_backward(
            mat_a if needs_b else None,
            mat_b if needs_a else None,
            offs if (needs_a or needs_b) else None,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1], tiles=ctx.tiles
        )
        return grad_mat_a, grad_mat_b, None


class _GroupedSquaredReluFFN(Function):
    """Fused SM90 small-M ``grouped_mm(squared_relu(grouped_mm(x, up_proj)), down_proj)`` sharing one M-tile table
    across all four projections and fusing ``squared_relu`` forward and backward epilogues."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, up_proj: torch.Tensor, down_proj: torch.Tensor, offs: torch.Tensor, grad_enabled
    ):
        if offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        needs_x, needs_up, needs_down, _, _ = ctx.needs_input_grad
        needs_z = grad_enabled and (needs_x or needs_up)
        tiles = _build_m_tile_table(offs, x.shape[0])
        z_saved = (
            torch.empty((x.shape[0], up_proj.shape[2]), device=x.device, dtype=torch.bfloat16) if needs_z else None
        )
        act = _launch_sm90_1x1_grouped_mm(x, up_proj, tiles, epilogue=1, z_aux=z_saved)
        out = _launch_sm90_1x1_grouped_mm(act, down_proj, tiles, epilogue=0)
        if not grad_enabled or not (needs_z or needs_down):
            return out
        ctx.tiles = tiles if needs_z else None
        ctx.save_for_backward(
            x if needs_up else None,
            up_proj if needs_x else None,
            down_proj if (needs_x or needs_up) else None,
            z_saved,
            act if needs_down else None,
            offs if (needs_up or needs_down) else None,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, up_proj, down_proj, z_saved, act_saved, offs = ctx.saved_tensors
        needs_x, needs_up, needs_down = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        grad_output = _materialize_broadcast_grad(grad_output)
        tiles = ctx.tiles

        grad_down = F.grouped_mm(act_saved.transpose(-2, -1), grad_output, offs=offs) if needs_down else None

        if needs_x or needs_up:
            dz = _launch_sm90_1x1_grouped_mm(
                grad_output, down_proj.transpose(-2, -1), tiles, epilogue=2, z_aux=z_saved
            )
            grad_up = F.grouped_mm(x.transpose(-2, -1), dz, offs=offs) if needs_up else None
            grad_x = _launch_sm90_1x1_grouped_mm(dz, up_proj.transpose(-2, -1), tiles, epilogue=0) if needs_x else None
        else:
            grad_x, grad_up = None, None

        return grad_x, grad_up, grad_down, None, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def grouped_squared_relu_ffn(
    sorted_tokens: torch.Tensor, up_proj: torch.Tensor, down_proj: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    if supports_sm90_small_m_grouped_mm(sorted_tokens, up_proj, offs) and down_proj.dtype == torch.bfloat16:
        return _GroupedSquaredReluFFN.apply(sorted_tokens, up_proj, down_proj, offs, torch.is_grad_enabled())
    up = grouped_mm(sorted_tokens, up_proj, offs=offs)
    with torch.amp.autocast("cuda", enabled=False):
        act = squared_relu(up) if (up.is_cuda and nemotron_scan_kernel_enabled()) else F.relu(up).square()
    return grouped_mm(act, down_proj, offs=offs)


def warm_sm90_grouped_mm_kernels(
    device: torch.device,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Warm both GEMM layouts and the squared-ReLU forward and backward epilogues."""
    key = (device, num_experts, hidden_size, intermediate_size)
    if device.type != "cuda" or key in _warmed_keys or not _SM90_MIN_EXPERTS <= num_experts <= _SM90_MAX_EXPERTS:
        return
    major, _ = _device_major_and_sms(device)
    if major != 9:
        _warmed_keys.add(key)
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
        x = torch.zeros((16, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
        # Only expert zero gets rows. A broadcast bank has the same stride specialization as a 16-aligned bank.
        banks = 1 if hidden_size * intermediate_size % 16 == 0 else num_experts
        up_w = torch.zeros((banks, hidden_size, intermediate_size), device=device, dtype=torch.bfloat16)
        dn_w = torch.zeros((banks, intermediate_size, hidden_size), device=device, dtype=torch.bfloat16)
        offs = torch.full((num_experts,), 16, device=device, dtype=torch.int32)
        out = _GroupedSquaredReluFFN.apply(
            x, up_w.expand(num_experts, -1, -1), dn_w.expand(num_experts, -1, -1), offs, True
        )
        torch.autograd.grad(out.sum(), (x,))
    _warmed_keys.add(key)
