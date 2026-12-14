"""Active-token linear cross-entropy with tiled fp32 reductions and disjoint vocabulary gradients."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_VOCAB_STRIPE_SIZE = 16384
_TRITON_TILE_COLS = 2048
# Recompute a stripe at a time in backward if the full projection would exceed either memory limit.
_RETAIN_LOGITS_MAX_BYTES = 4 * 1024 * 1024 * 1024
# Completion masks vary between steps. Round large buffers to reusable capacities without projecting extra rows.
_LOGIT_BUCKET_ROWS = 256


def _buffer_rows(n_rows: int) -> int:
    if n_rows < _LOGIT_BUCKET_ROWS:
        return n_rows
    return triton.cdiv(n_rows, _LOGIT_BUCKET_ROWS) * _LOGIT_BUCKET_ROWS


@triton.jit(do_not_specialize=["v_offset", "width", "stride_z"])
def _lce_fwd_stripe_kernel(
    z_ptr,
    targets_ptr,
    maxima_ptr,
    sums_ptr,
    target_logit_ptr,
    indices_ptr,
    v_offset,
    width,
    stride_z,
    n_tiles,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * BLOCK_V
    cols = start + tl.arange(0, BLOCK_V)
    z = tl.load(z_ptr + row * stride_z + cols, mask=cols < width, other=-float("inf")).to(tl.float32)
    tile = row * n_tiles + (v_offset + start) // BLOCK_V
    if indices_ptr is not None:
        maximum, index = tl.max(z, axis=0, return_indices=True)
        tl.store(indices_ptr + tile, v_offset + start + index)
    else:
        maximum = tl.max(z, axis=0)
    tl.store(maxima_ptr + tile, maximum)
    tl.store(sums_ptr + tile, tl.sum(tl.exp(z - maximum), axis=0))

    target = tl.load(targets_ptr + row) - v_offset
    if (target >= start) & (target < tl.minimum(width, start + BLOCK_V)):
        tl.store(target_logit_ptr + row, tl.load(z_ptr + row * stride_z + target).to(tl.float32))


@triton.jit
def _lce_merge_kernel(
    maxima_ptr,
    sums_ptr,
    indices_ptr,
    target_logit_ptr,
    targets_ptr,
    lse_ptr,
    losses_ptr,
    predictions_ptr,
    n_tiles,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BLOCK_T)
    where = row * n_tiles + tiles
    maxima = tl.load(maxima_ptr + where, mask=tiles < n_tiles, other=-float("inf"))
    sums = tl.load(sums_ptr + where, mask=tiles < n_tiles, other=0.0)
    if indices_ptr is not None:
        maximum, first = tl.max(maxima, axis=0, return_indices=True)
        tl.store(predictions_ptr + row, tl.load(indices_ptr + row * n_tiles + first))
    else:
        maximum = tl.max(maxima, axis=0)
    lse = maximum + tl.log(tl.sum(sums * tl.exp(maxima - maximum), axis=0))
    valid = tl.load(targets_ptr + row) != IGNORE_INDEX
    target = tl.load(target_logit_ptr + row, mask=valid, other=0.0)
    tl.store(lse_ptr + row, lse)
    tl.store(losses_ptr + row, tl.where(valid, lse - target, 0.0))


@triton.jit(do_not_specialize=["v_offset", "width", "stride_z", "stride_d"])
def _lce_bwd_stripe_kernel(
    z_ptr,
    d_ptr,
    targets_ptr,
    lse_ptr,
    grad_loss_ptr,
    v_offset,
    width,
    stride_z,
    stride_d,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    target = tl.load(targets_ptr + row)
    g = tl.load(grad_loss_ptr).to(tl.float32)
    z = tl.load(z_ptr + row * stride_z + cols, mask=cols < width, other=-float("inf")).to(tl.float32)
    prob = tl.exp(z - tl.load(lse_ptr + row))
    grad = g * (prob - tl.where((v_offset + cols) == target, 1.0, 0.0))
    tl.store(d_ptr + row * stride_d + cols, tl.where(target == IGNORE_INDEX, 0.0, grad), mask=cols < width)


def _should_retain_logits(n_rows: int, vocab_size: int, elem_size: int, device: torch.device) -> bool:
    needed = n_rows * vocab_size * elem_size
    if needed > _RETAIN_LOGITS_MAX_BYTES:
        return False
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return needed * 4 <= free_bytes
    return True


def _project_stripe(
    hidden: torch.Tensor,
    w_stripe: torch.Tensor,
    b_stripe: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    w_in = w_stripe if w_stripe.dtype == hidden.dtype else w_stripe.to(hidden.dtype)
    if b_stripe is None:
        torch.mm(hidden, w_in.t(), out=out)
    else:
        b_in = b_stripe if b_stripe.dtype == hidden.dtype else b_stripe.to(hidden.dtype)
        torch.addmm(b_in, hidden, w_in.t(), out=out)


def _cpu_stripe_online_softmax_update(
    z_stripe: torch.Tensor,
    targets: torch.Tensor,
    v0: int,
    v1: int,
    m_row: torch.Tensor,
    s_row: torch.Tensor,
    target_logit: torch.Tensor,
    argmax_row: torch.Tensor | None,
    tile_cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU mirror of the tiled online-softmax recurrence ``m' = max(m_a, m_b)`` and first-index argmax."""
    z_f32 = z_stripe.float()
    width = v1 - v0
    in_stripe = (targets >= v0) & (targets < v1)
    if in_stripe.any():
        rows = torch.nonzero(in_stripe, as_tuple=False).squeeze(-1)
        target_logit[rows] = z_f32[rows, targets[rows] - v0]

    for c0 in range(0, width, tile_cols):
        c1 = min(width, c0 + tile_cols)
        z_tile = z_f32[:, c0:c1]
        m_tile, tile_idx = z_tile.max(dim=-1)
        s_tile = torch.exp(z_tile - m_tile.unsqueeze(-1)).sum(dim=-1)

        m_new = torch.maximum(m_row, m_tile)
        scale_acc = torch.where(s_row > 0.0, torch.exp(m_row - m_new), 0.0)
        scale_tile = torch.where(s_tile > 0.0, torch.exp(m_tile - m_new), 0.0)
        s_row = s_row * scale_acc + s_tile * scale_tile

        if argmax_row is not None:
            better = m_tile > m_row
            argmax_row[:] = torch.where(better, v0 + c0 + tile_idx, argmax_row)
        m_row = m_new
    return m_row, s_row


def _emit_dw_stripe(
    dw_stripe: torch.Tensor,
    d_stripe: torch.Tensor,
    hidden: torch.Tensor,
    weight_dtype: torch.dtype,
) -> None:
    if weight_dtype == hidden.dtype:
        # CPU BF16 matmul can select a different accumulation path for a narrow, strided final stripe.
        d_t = d_stripe.t()
        if d_stripe.device.type == "cpu" and not d_stripe.is_contiguous():
            d_t = d_t.contiguous()
        torch.mm(d_t, hidden, out=dw_stripe)
    elif weight_dtype == torch.float32:
        dw_stripe.copy_(mm_fp32(d_stripe.t(), hidden))
    else:
        dw_stripe.copy_(mm_fp32(d_stripe.t(), hidden).to(weight_dtype))


class LinearCrossEntropySum(torch.autograd.Function):
    """Striped linear projection + FP32 cross-entropy sum (and optional first-index argmax predictions)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        ignore_index: int,
        return_preds: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_c = hidden.contiguous()
        weight_c = weight.contiguous()
        targets_c = targets.contiguous().to(torch.long)
        bias_c = None if bias is None else bias.contiguous()

        n_rows, _ = hidden_c.shape
        vocab_size = weight_c.shape[0]
        ctx.ignore_index = int(ignore_index)
        ctx.has_bias = bias_c is not None
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.stripe_size = _VOCAB_STRIPE_SIZE
        # A missing weight tangent would otherwise allocate a zero tensor as large as the head.
        ctx.set_materialize_grads(False)

        if n_rows == 0:
            zero = hidden_c.new_zeros((), dtype=torch.float32)
            preds = targets_c.new_empty((0,), dtype=torch.long) if return_preds else None
            state = (hidden_c, weight_c, bias_c, targets_c, zero.new_empty((0,)), None)
            ctx.save_for_backward(*state)
            ctx.save_for_forward(*state)
            ctx.mark_non_differentiable(preds) if preds is not None else None
            return zero, preds

        # Function.forward always runs with grad disabled; ctx.needs_input_grad tracks backward demand cleanly.
        needs_any_grad = any(ctx.needs_input_grad[:4])
        capacity = _buffer_rows(n_rows)
        retain_logits = needs_any_grad and _should_retain_logits(
            capacity, vocab_size, hidden_c.element_size(), hidden_c.device
        )
        # Project a retained plane in one GEMM unless that would cast a second copy of the whole head.
        full_projection = retain_logits and weight_c.dtype == hidden_c.dtype
        stripe_cols = vocab_size if full_projection else min(vocab_size, ctx.stripe_size)
        logits = hidden_c.new_empty((capacity, vocab_size if retain_logits else stripe_cols))[:n_rows]
        target_logit = hidden_c.new_zeros(n_rows, dtype=torch.float32)
        argmax_row = targets_c.new_empty(n_rows) if return_preds else None
        is_cuda = hidden_c.is_cuda
        if is_cuda:
            # Every stripe starts at a tile boundary. The tile count and kernel variants depend only on the head.
            if stripe_cols < vocab_size and stripe_cols % _TRITON_TILE_COLS:
                raise ValueError("A vocabulary stripe must contain a whole number of Triton tiles.")
            n_tiles = triton.cdiv(vocab_size, _TRITON_TILE_COLS)
            maxima = hidden_c.new_empty((n_rows, n_tiles), dtype=torch.float32)
            sums = torch.empty_like(maxima)
            indices = torch.empty_like(maxima, dtype=torch.int32) if return_preds else None
        else:
            m_row = torch.full_like(target_logit, -float("inf"))
            s_row = torch.zeros_like(target_logit)
            if return_preds:
                argmax_row.zero_()

        for v0 in range(0, vocab_size, stripe_cols):
            v1 = min(vocab_size, v0 + stripe_cols)
            width = v1 - v0
            z_j = logits[:, v0:v1] if retain_logits else logits[:, :width]
            _project_stripe(hidden_c, weight_c[v0:v1], None if bias_c is None else bias_c[v0:v1], z_j)
            if is_cuda:
                _lce_fwd_stripe_kernel[(n_rows, triton.cdiv(width, _TRITON_TILE_COLS))](
                    z_j,
                    targets_c,
                    maxima,
                    sums,
                    target_logit,
                    indices,
                    v0,
                    width,
                    z_j.stride(0),
                    n_tiles,
                    BLOCK_V=_TRITON_TILE_COLS,
                )
            else:
                m_row, s_row = _cpu_stripe_online_softmax_update(
                    z_j, targets_c, v0, v1, m_row, s_row, target_logit, argmax_row, _TRITON_TILE_COLS
                )

        if is_cuda:
            lse = torch.empty_like(target_logit)
            losses = torch.empty_like(target_logit)
            _lce_merge_kernel[(n_rows,)](
                maxima,
                sums,
                indices,
                target_logit,
                targets_c,
                lse,
                losses,
                argmax_row,
                n_tiles,
                IGNORE_INDEX=ctx.ignore_index,
                BLOCK_T=triton.next_power_of_2(n_tiles),
                num_warps=1,
            )
            ce_sum = losses.sum()
        else:
            lse = m_row + torch.log(s_row)
            ce_sum = torch.where(targets_c != ctx.ignore_index, lse - target_logit, 0.0).sum()

        state = (hidden_c, weight_c, bias_c, targets_c, lse, logits if retain_logits else None)
        ctx.save_for_backward(*state)
        ctx.save_for_forward(*state)
        if argmax_row is not None:
            ctx.mark_non_differentiable(argmax_row)
        return ce_sum, argmax_row

    @staticmethod
    def jvp(ctx, dx, dw, _targets, db, _ignore_index, _return_preds):
        """Differentiate the summed loss along a direction without materializing a full head gradient."""
        x, weight, bias, targets, lse, logits = ctx.saved_tensors
        tangent = lse.new_zeros(())
        if not x.shape[0]:
            return tangent, None
        valid = targets != ctx.ignore_index
        # The out= projections in forward bypass autocast. Replay in the same dtype before applying fp32 tangents.
        with torch.autocast(x.device.type, enabled=False):
            for v0 in range(0, weight.shape[0], ctx.stripe_size):
                v1 = min(v0 + ctx.stripe_size, weight.shape[0])
                w = weight[v0:v1].to(x.dtype)
                if logits is None:
                    z = F.linear(x, w, None if bias is None else bias[v0:v1].to(x.dtype))
                else:
                    z = logits[:, v0:v1]
                prob = torch.exp(z.float() - lse[:, None])
                cols = torch.arange(v0, v1, device=x.device)
                grad = torch.where(valid[:, None], prob - (targets[:, None] == cols).float(), 0.0)
                if dx is not None:
                    tangent = tangent + (grad * F.linear(dx.float(), w.float())).sum()
                if dw is not None:
                    tangent = tangent + (grad * F.linear(x.float(), dw[v0:v1].float())).sum()
                if db is not None:
                    tangent = tangent + (grad.sum(0) * db[v0:v1].float()).sum()
        return tangent, None

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_preds: torch.Tensor | None):
        hidden_c, weight_c, bias_c, targets_c, lse, logits_full = ctx.saved_tensors
        needs_x, needs_w, _, needs_b = ctx.needs_input_grad[:4]
        n_rows, hidden_dim = hidden_c.shape
        vocab_size = weight_c.shape[0]

        if n_rows == 0 or not (needs_x or needs_w or needs_b):
            return (
                torch.zeros_like(hidden_c, dtype=ctx.hidden_dtype) if needs_x else None,
                torch.zeros_like(weight_c, dtype=ctx.weight_dtype) if needs_w else None,
                None,
                torch.zeros_like(bias_c, dtype=ctx.bias_dtype) if (ctx.has_bias and needs_b) else None,
                None,
                None,
            )

        grad_loss_f32 = grad_loss.float()
        dx_fp32 = torch.zeros((n_rows, hidden_dim), device=hidden_c.device, dtype=torch.float32) if needs_x else None
        dw = torch.empty_like(weight_c, dtype=ctx.weight_dtype) if needs_w else None
        db = torch.empty_like(bias_c, dtype=ctx.bias_dtype) if (ctx.has_bias and needs_b) else None

        stripe_cols = min(vocab_size, ctx.stripe_size)
        d_scratch = hidden_c.new_empty((_buffer_rows(n_rows), stripe_cols))[:n_rows]
        is_cuda = hidden_c.is_cuda
        valid_mask = None if is_cuda else (targets_c != ctx.ignore_index)

        for v0 in range(0, vocab_size, stripe_cols):
            v1 = min(vocab_size, v0 + stripe_cols)
            width = v1 - v0
            d_j = d_scratch[:, :width]
            if logits_full is not None:
                z_j = logits_full[:, v0:v1]
            else:
                z_j = d_j
                _project_stripe(
                    hidden_c,
                    weight_c[v0:v1],
                    None if bias_c is None else bias_c[v0:v1],
                    z_j,
                )

            if is_cuda:
                _lce_bwd_stripe_kernel[(n_rows, triton.cdiv(width, _TRITON_TILE_COLS))](
                    z_j,
                    d_j,
                    targets_c,
                    lse,
                    grad_loss_f32,
                    v0,
                    width,
                    z_j.stride(0),
                    d_j.stride(0),
                    IGNORE_INDEX=ctx.ignore_index,
                    BLOCK_V=_TRITON_TILE_COLS,
                )
            else:
                prob = torch.exp(z_j.float() - lse.unsqueeze(-1))
                in_stripe = valid_mask & (targets_c >= v0) & (targets_c < v1)
                if in_stripe.any():
                    rows = torch.nonzero(in_stripe, as_tuple=False).squeeze(-1)
                    prob[rows, targets_c[rows] - v0] -= 1.0
                grad_f32 = prob * grad_loss_f32
                grad_f32[~valid_mask] = 0.0
                d_j.copy_(grad_f32.to(hidden_c.dtype))

            if needs_w:
                _emit_dw_stripe(dw[v0:v1], d_j, hidden_c, ctx.weight_dtype)
            if needs_b and db is not None:
                db[v0:v1] = d_j.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
            if needs_x:
                w_j = weight_c[v0:v1]
                w_in = w_j if w_j.dtype == d_j.dtype else w_j.to(d_j.dtype)
                mm_fp32(d_j, w_in, out=dx_fp32)

        dx = dx_fp32.to(ctx.hidden_dtype) if needs_x else None
        return dx, dw, None, db, None, None


def linear_cross_entropy_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_preds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute summed FP32 cross-entropy (and optional argmax predictions) over ``hidden @ weight.T + bias``."""
    return LinearCrossEntropySum.apply(hidden, weight, targets, bias, ignore_index, return_preds)


def fused_liger_head_ce_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    softcap: float | None = None,
    return_predicted_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Liger fused linear cross-entropy sum helper kept in ``halo.kernels`` so models need not import ``model_loading``."""
    result = liger_fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        bias,
        ignore_index=ignore_index,
        reduction="sum",
        softcap=softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=return_predicted_tokens,
    )
    return result.loss, result.predicted_tokens
