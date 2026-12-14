"""Frozen-head scaled and softcapped cross-entropy for Muse Glimmer.

Each active-token chunk reuses its BF16 logits buffer for the logit gradient.
Only the hidden-state gradient is saved for backward."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.centered_rms_norm import _TANH_SMALL_Z, SCALE_FLOOR, _div_rn, _mul_rn, magnitude, row_scale
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.muse_fp8 import MuseFP8Linear, MuseFP8Slab, quantize_muse_rows

DEFAULT_HEAD_CHUNK_ROWS = 1024
_VOCAB_TILE = 2048


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_r_row"])
def _muse_frozen_head_ce_kernel(
    r_ptr,
    targets_ptr,
    losses_ptr,
    preds_ptr,
    n_rows,
    vocab_size,
    stride_r_row,
    mult,
    softcap,
    ROUND_LOWP: tl.constexpr,
    RETURN_PREDS: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
    fold_ptr=None,
    scales_ptr=None,
    LIMIT: tl.constexpr = E4M3_MAX,
    FLOOR: tl.constexpr = SCALE_FLOOR,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    row_base = row * stride_r_row
    r_dtype = r_ptr.dtype.element_ty
    target = tl.load(targets_ptr + row).to(tl.int64)
    valid_target = target >= 0
    mult_v = (tl.zeros((BLOCK_V,), dtype=tl.float32) + mult).to(tl.float32)
    cap_v = (tl.zeros((BLOCK_V,), dtype=tl.float32) + softcap).to(tl.float32)

    # One online softmax per lane. Synchronize the block only after the last vocabulary tile.
    m_acc = tl.full((BLOCK_V,), float("-inf"), dtype=tl.float32)
    l_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
    target_values = tl.zeros((BLOCK_V,), dtype=tl.float32)
    best_idx = tl.zeros((BLOCK_V,), dtype=tl.int32)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        in_vocab = cols < vocab_size
        x = tl.load(r_ptr + row_base + cols, mask=in_vocab, other=0.0).to(tl.float32)
        if ROUND_LOWP:
            s = _mul_rn(x, mult_v).to(r_dtype).to(tl.float32)
            z = _div_rn(s, cap_v).to(r_dtype).to(tl.float32)
            t_raw = tl.where(tl.abs(z) < _TANH_SMALL_Z, z, libdevice.tanh(z))
            t = t_raw.to(r_dtype).to(tl.float32)
            c = _mul_rn(t, cap_v).to(r_dtype).to(tl.float32)
        else:
            t = libdevice.tanh((x * mult_v) / cap_v)
            c = t * cap_v
        if COMPUTE_GRAD:
            tl.store(r_ptr + row_base + cols, t.to(r_dtype), mask=in_vocab)

        higher = c > m_acc
        factor = tl.exp(-tl.abs(c - m_acc))
        l_acc = tl.where(in_vocab, tl.where(higher, l_acc * factor + 1.0, l_acc + factor), l_acc)
        m_acc = tl.where(in_vocab & higher, c, m_acc)
        target_values = tl.where(in_vocab & (cols == target), c, target_values)
        if RETURN_PREDS:
            best_idx = tl.where(in_vocab & higher, cols, best_idx)

    row_max = tl.max(m_acc, axis=0)
    log_z = row_max + tl.log(tl.sum(l_acc * tl.exp(m_acc - row_max), axis=0))
    target_logit = tl.sum(target_values, axis=0)
    row_loss = tl.where(valid_target, log_z - target_logit, 0.0)
    tl.store(losses_ptr + row, row_loss)
    if RETURN_PREDS:
        # A later tile can win a lower lane while tying an earlier vocabulary index.
        tl.store(preds_ptr + row, tl.min(tl.where(m_acc == row_max, best_idx, vocab_size), axis=0))

    if COMPUTE_GRAD:
        # Shorter gradient tiles leave room for the fold and maxima without changing the softmax reduction.
        GRAD_TILE: tl.constexpr = BLOCK_V // 2 if fold_ptr is not None else BLOCK_V
        cap_v = tl.full((GRAD_TILE,), softcap, tl.float32)
        mult_v = tl.full((GRAD_TILE,), mult, tl.float32)
        maxima = tl.zeros((GRAD_TILE,), dtype=tl.float32)
        for v_start in range(0, vocab_size, GRAD_TILE):
            cols = v_start + tl.arange(0, GRAD_TILE)
            in_vocab = cols < vocab_size
            t = tl.load(r_ptr + row_base + cols, mask=in_vocab, other=0.0).to(tl.float32)
            if ROUND_LOWP:
                c = _mul_rn(t, cap_v).to(r_dtype).to(tl.float32)
                p = tl.exp(c - log_z)
                is_tgt = valid_target & (cols.to(tl.int64) == target)
                dy = tl.where(valid_target, p - tl.where(is_tgt, 1.0, 0.0), 0.0)
                dy_lowp = dy.to(r_dtype).to(tl.float32)
                dt = _mul_rn(dy_lowp, cap_v).to(r_dtype).to(tl.float32)
                t_sq = _mul_rn(t, t).to(r_dtype).to(tl.float32)
                one_minus_t2 = (1.0 - t_sq).to(r_dtype).to(tl.float32)
                dz = _mul_rn(dt, one_minus_t2).to(r_dtype).to(tl.float32)
                ds = _div_rn(dz, cap_v).to(r_dtype).to(tl.float32)
                d_raw = _mul_rn(ds, mult_v).to(r_dtype)
            else:
                c = t * cap_v
                p = tl.exp(c - log_z)
                is_tgt = valid_target & (cols.to(tl.int64) == target)
                dy = tl.where(valid_target, p - tl.where(is_tgt, 1.0, 0.0), 0.0)
                d_raw = (dy * (1.0 - t * t) * mult_v).to(r_dtype)
            tl.store(r_ptr + row_base + cols, d_raw, mask=in_vocab)
            if fold_ptr is not None:
                # Match the quantizer's load of the rounded gradient, including nonfinite rows.
                fold = tl.load(fold_ptr + cols, mask=in_vocab, other=0.0)
                maxima = tl.maximum(maxima, magnitude(d_raw.to(tl.float32) * fold))
        if fold_ptr is not None:
            tl.store(scales_ptr + row, row_scale(tl.max(maxima, 0), LIMIT, FLOOR))


def _cuda_chunk_ce_and_grad(raw, targets, losses, preds, mult, cap, needs_grad, fold, scales):
    rows, vocab_size = raw.shape
    _muse_frozen_head_ce_kernel[(rows,)](
        raw,
        targets,
        losses,
        preds if preds is not None else losses,
        rows,
        vocab_size,
        raw.stride(0),
        mult,
        cap,
        raw.dtype in (torch.bfloat16, torch.float16),
        preds is not None,
        needs_grad,
        _VOCAB_TILE,
        fold,
        scales,
        num_warps=8,
    )


def _cpu_chunk_ce_and_grad(
    r_chunk: torch.Tensor,
    targets_c: torch.Tensor,
    mult: float,
    softcap: float,
    *,
    return_preds: bool,
    compute_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """PyTorch CPU reference matching Muse's staged low-precision softcap + online-style FP32 CE + staged dR."""
    raw_dtype = r_chunk.dtype
    round_lowp = raw_dtype in (torch.bfloat16, torch.float16)
    if round_lowp:
        s = (r_chunk.float() * mult).to(raw_dtype)
        z = (s.float() / softcap).to(raw_dtype)
        t = torch.tanh(z.float()).to(raw_dtype)
        capped = (t.float() * softcap).to(raw_dtype).float()
    else:
        t = torch.tanh((r_chunk.float() * mult) / softcap)
        capped = t * softcap

    vocab_size = capped.shape[-1]
    lanes = min(vocab_size, _VOCAB_TILE)
    m_acc = capped.new_full((capped.shape[0], lanes), float("-inf"))
    l_acc = torch.zeros_like(m_acc)
    if return_preds:
        best_idx = torch.zeros_like(m_acc, dtype=torch.long)
        cols = torch.arange(lanes, device=capped.device)
    for v_start in range(0, vocab_size, _VOCAB_TILE):
        tile = capped[:, v_start : v_start + _VOCAB_TILE]
        n = tile.size(1)
        m, l_sum = m_acc[:, :n], l_acc[:, :n]
        higher = tile > m
        factor = torch.exp(-(tile - m).abs())
        l_sum.copy_(torch.where(higher, l_sum * factor + 1.0, l_sum + factor))
        m.copy_(torch.where(higher, tile, m))
        if return_preds:
            best_idx[:, :n] = torch.where(higher, cols[:n] + v_start, best_idx[:, :n])
    row_max = m_acc.amax(dim=-1, keepdim=True)
    log_z = row_max.squeeze(-1) + torch.log((l_acc * torch.exp(m_acc - row_max)).sum(dim=-1))

    valid = targets_c >= 0
    safe_targets = targets_c.clamp(min=0)
    target_logits = capped.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_losses = torch.where(valid, log_z - target_logits, torch.zeros_like(log_z))
    preds_c = torch.where(m_acc == row_max, best_idx, vocab_size).amin(dim=-1) if return_preds else None

    d_raw = None
    if compute_grad:
        probs = torch.exp(capped - log_z.unsqueeze(-1))
        onehot = F.one_hot(safe_targets, num_classes=vocab_size).to(torch.float32)
        onehot = onehot * valid.unsqueeze(-1).to(torch.float32)
        dy = torch.where(valid.unsqueeze(-1), probs - onehot, torch.zeros_like(probs))
        if round_lowp:
            dy_lowp = dy.to(raw_dtype).float()
            dt = (dy_lowp * softcap).to(raw_dtype).float()
            t_sq = (t.float() * t.float()).to(raw_dtype).float()
            one_minus_t2 = (1.0 - t_sq).to(raw_dtype).float()
            dz = (dt * one_minus_t2).to(raw_dtype).float()
            ds = (dz / softcap).to(raw_dtype).float()
            d_raw = (ds * mult).to(raw_dtype)
        else:
            d_raw = (dy * (1.0 - t * t) * mult).to(raw_dtype)

    return row_losses, preds_c, d_raw


class MuseFrozenHeadCEFunction(torch.autograd.Function):
    """Frozen-head scaled/softcapped CE that saves only ``dH`` for backward (zero checkpoint replay)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor | MuseFP8Slab,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        output_multiplier: float,
        softcap: float,
        return_preds: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mult = float(output_multiplier)
        cap = float(softcap)
        if cap <= 0.0:
            raise ValueError(f"Expected positive softcap, got {softcap}.")
        slab = weight if isinstance(weight, MuseFP8Slab) else None
        if slab is not None:
            weight = slab.weight
            if hidden.dtype != torch.bfloat16:
                raise ValueError("The packed Muse head requires bf16 hidden states.")
        if hidden.dim() != 2 or weight.dim() != 2 or hidden.shape[1] != weight.shape[1]:
            raise ValueError(
                f"Expected hidden [N, H] and weight [V, H], got {tuple(hidden.shape)} and {tuple(weight.shape)}."
            )

        n_total = hidden.shape[0]
        vocab_size = weight.shape[0]
        needs_grad = ctx.needs_input_grad[0]

        if n_total == 0:
            d_hidden = torch.empty_like(hidden) if needs_grad else None
            if needs_grad:
                ctx.save_for_backward(d_hidden)
            else:
                ctx.save_for_backward()
            ctx.has_bias = bias is not None
            preds = torch.empty((0,), device=hidden.device, dtype=torch.long) if return_preds else None
            if preds is not None:
                ctx.mark_non_differentiable(preds)
            return (hidden.sum() * 0.0).float(), preds

        chunk_size = max(1, min(int(chunk_rows), n_total))
        r_buf = hidden.new_empty((chunk_size, vocab_size))
        if slab is None:
            w_mat = weight if weight.dtype == hidden.dtype else weight.to(hidden.dtype)
            w_t = w_mat.t()
        elif needs_grad:
            # Row quantization overwrites scratch between chunks, so the operand must outlive it.
            transposed = slab.workspace.retained_transpose(weight)
            if transposed is None:
                transposed = slab.workspace.owned_transpose(weight)
        b_vec = None if bias is None else (bias if bias.dtype == hidden.dtype else bias.to(hidden.dtype))

        targets = targets.contiguous()
        losses_buf = torch.empty((n_total,), device=hidden.device, dtype=torch.float32)
        preds_out = torch.empty((n_total,), device=hidden.device, dtype=torch.long) if return_preds else None
        d_hidden = torch.empty_like(hidden, memory_format=torch.contiguous_format) if needs_grad else None
        fold = slab.scale if slab is not None and needs_grad and hidden.is_cuda else None
        scales_buf = losses_buf.new_empty((chunk_size, 1)) if fold is not None else None

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            n_c = end - start
            h_c = hidden[start:end]
            t_c = targets[start:end]
            r_chunk = r_buf[:n_c]
            losses = losses_buf[start:end]
            scales = scales_buf[:n_c] if scales_buf is not None else None
            if slab is None:
                torch.mm(h_c, w_t, out=r_chunk)
            else:
                slab.project(h_c, out=r_chunk)
            if b_vec is not None:
                r_chunk.add_(b_vec)

            if hidden.is_cuda:
                preds_c = preds_out[start:end] if return_preds else None
                _cuda_chunk_ce_and_grad(r_chunk, t_c, losses, preds_c, mult, cap, needs_grad, fold, scales)
                d_raw = r_chunk if needs_grad else None
            else:
                row_losses, preds_c, d_raw = _cpu_chunk_ce_and_grad(
                    r_chunk,
                    t_c,
                    mult,
                    cap,
                    return_preds=return_preds,
                    compute_grad=needs_grad,
                )
                losses.copy_(row_losses)
                if return_preds and preds_out is not None and preds_c is not None:
                    preds_out[start:end].copy_(preds_c)
            if d_raw is not None:
                if slab is None:
                    torch.mm(d_raw, w_mat, out=d_hidden[start:end])
                else:
                    slab.input_grad((d_raw,), transposed=transposed, out=d_hidden[start:end], scales=scales)
            del d_raw, r_chunk

        if needs_grad and d_hidden is not None:
            ctx.save_for_backward(d_hidden)
        else:
            ctx.save_for_backward()
        ctx.has_bias = bias is not None
        if preds_out is not None:
            ctx.mark_non_differentiable(preds_out)
        return losses_buf.sum(), preds_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_preds=None):
        if not ctx.needs_input_grad[0] or not ctx.saved_tensors:
            return None, None, None, None, None, None, None, None
        (d_hidden,) = ctx.saved_tensors
        if d_hidden.shape[0] == 0:
            return d_hidden, None, None, None, None, None, None, None
        # Keep the multiplier dimensioned so promotion uses FP32 even for a BF16 destination.
        scale = grad_loss.float().reshape(1)
        source = d_hidden.float() if d_hidden.dtype == torch.float64 else d_hidden
        grad_h = torch.mul(source, scale, out=torch.empty_like(d_hidden))
        return grad_h, None, None, None, None, None, None, None


def muse_frozen_head_ce_sum(
    head: nn.Linear,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    output_multiplier: float,
    softcap: float,
    return_preds: bool = True,
    chunk_rows: int = DEFAULT_HEAD_CHUNK_ROWS,
    all_active: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Summed fp32 scaled/softcapped CE for a frozen ``lm_head`` with single-pass GEMMs and no checkpoint replay."""
    weight = head.slab if isinstance(head, MuseFP8Linear) else head.weight.detach()
    bias = None if head.bias is None else head.bias.detach()
    if not all_active and not return_preds and hidden.shape[0] > 0 and torch.all(targets == LABEL_IGNORE_INDEX):
        ce_sum = (hidden.sum() * 0.0).float()
        return ce_sum, None
    return MuseFrozenHeadCEFunction.apply(
        hidden if torch.is_grad_enabled() else hidden.detach(),
        weight,
        bias,
        targets,
        float(output_multiplier),
        float(softcap),
        bool(return_preds),
        int(chunk_rows),
    )


@torch.no_grad()
def warm_muse_fp8_head_ce_kernels(slab: MuseFP8Slab) -> None:
    """Warm the folded gradient path without allocating another head or transposing the weights."""
    raw = slab.weight.new_zeros((2, slab.weight.size(0)), dtype=torch.bfloat16)
    targets = raw.new_zeros(2, dtype=torch.long)
    losses = raw.new_empty(2, dtype=torch.float32)
    scales = losses.new_empty((2, 1))
    for preds in (None, torch.empty_like(targets)):
        _cuda_chunk_ce_and_grad(raw, targets, losses, preds, 0.2, 20.0, True, slab.scale, scales)
    quantize_muse_rows((raw,), slab.scale, workspace=slab.workspace, scales=scales)


def warm_muse_frozen_head_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    vocab_size: int,
    *,
    output_multiplier: float = 0.2,
    softcap: float = 20.0,
) -> None:
    """Compile forward/backward and no-grad variants of the frozen-head CE Triton kernel."""
    head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
    head.weight.requires_grad_(False)
    h = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros((2,), device=device, dtype=torch.long)
    for return_preds in (True, False):
        loss_sum, _ = muse_frozen_head_ce_sum(
            head,
            h,
            targets,
            output_multiplier=output_multiplier,
            softcap=softcap,
            return_preds=return_preds,
        )
        torch.autograd.grad(loss_sum, [h])
        with torch.no_grad():
            muse_frozen_head_ce_sum(
                head,
                h.detach(),
                targets,
                output_multiplier=output_multiplier,
                softcap=softcap,
                return_preds=return_preds,
            )
