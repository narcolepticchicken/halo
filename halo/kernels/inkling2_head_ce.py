"""Frozen-head softcapped cross-entropy for Inkling 2 softcapped LM heads with chunked single-pass GEMMs.

Computes ``R = H @ W.T`` (+ optional bias) in ``chunk_rows`` row chunks (1024 by default, avoiding Liger's tiny
row chunks on ~200k vocabularies), evaluates exact fp32 softcapping ``softcap * tanh(x / softcap)`` + online-softmax
cross-entropy + first-index argmax, overwrites ``R`` in-place with ``dR``, and contracts ``dH = dR @ W`` so only
``dH`` is saved for backward and no ``[N, V]`` logits plane or checkpoint replay exists.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    quantize_linear_weight_fp8,
    supports_frozen_fp8_linear,
)
from halo.models.head_transform import HeadTransform

DEFAULT_HEAD_CHUNK_ROWS = 2048
_VOCAB_TILE = 4096
_FP8_HEAD_CACHE: dict[tuple[int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
_FP8_HEAD_MIN_TOKENS = 128
_FP8_HEAD_MIN_VOCAB = 1024


def fused_inkling2_head_ce_enabled() -> bool:
    """Whether to use the chunked Triton softcap cross-entropy on frozen Inkling 2 LM heads."""
    return os.environ.get("HALO_INKLING_FUSED_HEAD_CE", "1") != "0"


def fused_inkling2_fp8_head_enabled() -> bool:
    """Whether to run frozen Inkling 2 LM head GEMMs via rowwise E4M3 ``torch._scaled_mm``."""
    return os.environ.get("HALO_INKLING_FP8_HEAD", "1") != "0"


def _get_fp8_head_weights(
    w_mat: torch.Tensor, vocab_size: int, n_total: int, bias: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    if (
        not fused_inkling2_fp8_head_enabled()
        or not w_mat.is_cuda
        or bias is not None
        or n_total < _FP8_HEAD_MIN_TOKENS
        or vocab_size < _FP8_HEAD_MIN_VOCAB
    ):
        return None
    hidden_size = w_mat.shape[1]
    padded_vocab = ((vocab_size + 15) // 16) * 16
    if not supports_frozen_fp8_linear(w_mat, padded_vocab, hidden_size):
        return None
    key = (w_mat.data_ptr(), vocab_size, hidden_size, w_mat.device)
    cached = _FP8_HEAD_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_FP8_HEAD_CACHE) >= 8:
        return None
    needed = padded_vocab * hidden_size * 2
    free_driver, _ = torch.cuda.mem_get_info(w_mat.device)
    unallocated = free_driver + (torch.cuda.memory_reserved(w_mat.device) - torch.cuda.memory_allocated(w_mat.device))
    if unallocated - needed <= 3 * (1024**3):
        return None
    w_kept = w_mat[:vocab_size].contiguous()
    if padded_vocab != vocab_size:
        w_kept = F.pad(w_kept, (0, 0, 0, padded_vocab - vocab_size))
    wq, ws, wtq, wts = quantize_linear_weight_fp8(w_kept)
    pack = (wq, ws, wtq, wts, padded_vocab)
    _FP8_HEAD_CACHE[key] = pack
    return pack


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_r_row"])
def _inkling2_frozen_head_ce_kernel(
    r_ptr,
    targets_ptr,
    losses_ptr,
    preds_ptr,
    n_rows,
    vocab_size,
    stride_r_row,
    logit_scale,
    softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    RETURN_PREDS: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    row_base = row * stride_r_row
    r_dtype = r_ptr.dtype.element_ty
    target = tl.load(targets_ptr + row).to(tl.int64)
    valid_target = target >= 0

    m_acc = tl.full((), float("-inf"), dtype=tl.float32)
    l_acc = tl.zeros((), dtype=tl.float32)
    target_logit = tl.zeros((), dtype=tl.float32)
    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.zeros((), dtype=tl.int64)
    has_best = tl.zeros((), dtype=tl.int32)

    for v_start in range(0, vocab_size, BLOCK_V):
        cols = v_start + tl.arange(0, BLOCK_V)
        in_vocab = cols < vocab_size
        x = tl.load(r_ptr + row_base + cols, mask=in_vocab, other=0.0).to(tl.float32)
        if HAS_LOGIT_SCALE:
            x = x * logit_scale
        c = libdevice.tanh(x / softcap) * softcap
        c_masked = tl.where(in_vocab, c, float("-inf"))

        tile_max = tl.max(c_masked, axis=0)
        m_new = tl.maximum(m_acc, tile_max)
        exp_vals = tl.where(in_vocab, tl.exp(c_masked - m_new), 0.0)
        l_acc = l_acc * tl.exp(m_acc - m_new) + tl.sum(exp_vals, axis=0)
        m_acc = m_new

        is_tgt_tile = valid_target & in_vocab & (cols.to(tl.int64) == target)
        target_logit += tl.sum(tl.where(is_tgt_tile, c, 0.0), axis=0)

        if RETURN_PREDS:
            better = (has_best == 0) | (tile_max > best_val)
            is_max = in_vocab & (c_masked == tile_max)
            tile_first = tl.min(tl.where(is_max, cols.to(tl.int64), vocab_size), axis=0)
            valid_pick = better & (tile_first < vocab_size)
            best_idx = tl.where(valid_pick, tile_first, best_idx)
            best_val = tl.where(better, tile_max, best_val)
            has_best = 1

    log_z = m_acc + tl.log(l_acc)
    row_loss = tl.where(valid_target, log_z - target_logit, 0.0)
    tl.store(losses_ptr + row, row_loss)
    if RETURN_PREDS:
        tl.store(preds_ptr + row, tl.where(valid_target, best_idx, -1))

    if COMPUTE_GRAD:
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            in_vocab = cols < vocab_size
            x = tl.load(r_ptr + row_base + cols, mask=in_vocab, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                x = x * logit_scale
            t = libdevice.tanh(x / softcap)
            c = t * softcap
            p = tl.exp(c - log_z)
            is_tgt = valid_target & (cols.to(tl.int64) == target)
            dy = tl.where(valid_target, p - tl.where(is_tgt, 1.0, 0.0), 0.0)
            d_raw = dy * (1.0 - t * t)
            if HAS_LOGIT_SCALE:
                d_raw = d_raw * logit_scale
            tl.store(r_ptr + row_base + cols, d_raw.to(r_dtype), mask=in_vocab)


def _cpu_chunk_ce_and_grad(
    r_chunk: torch.Tensor,
    targets_c: torch.Tensor,
    logit_scale: float | None,
    softcap: float,
    *,
    return_preds: bool,
    compute_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """PyTorch CPU reference matching exact fp32 softcap + online-style FP32 CE + dR."""
    logits = r_chunk.float()
    if logit_scale is not None:
        logits = logits * float(logit_scale)
    t = torch.tanh(logits / softcap)
    capped = t * softcap

    vocab_size = capped.shape[-1]
    m_acc = torch.full((capped.shape[0],), float("-inf"), device=capped.device, dtype=torch.float32)
    l_acc = torch.zeros((capped.shape[0],), device=capped.device, dtype=torch.float32)
    for v_start in range(0, vocab_size, _VOCAB_TILE):
        tile = capped[:, v_start : min(v_start + _VOCAB_TILE, vocab_size)]
        tile_max = tile.amax(dim=-1)
        m_new = torch.maximum(m_acc, tile_max)
        l_acc = l_acc * torch.exp(m_acc - m_new) + torch.exp(tile - m_new.unsqueeze(-1)).sum(dim=-1)
        m_acc = m_new
    log_z = m_acc + torch.log(l_acc)

    valid = targets_c >= 0
    safe_targets = targets_c.clamp(min=0)
    target_logits = capped.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_losses = torch.where(valid, log_z - target_logits, torch.zeros_like(log_z))
    chunk_loss = row_losses.sum()

    preds_c = torch.where(valid, capped.argmax(dim=-1), torch.full_like(safe_targets, -1)) if return_preds else None

    d_raw = None
    if compute_grad:
        probs = torch.exp(capped - log_z.unsqueeze(-1))
        onehot = F.one_hot(safe_targets, num_classes=vocab_size).to(torch.float32)
        onehot = onehot * valid.unsqueeze(-1).to(torch.float32)
        dy = torch.where(valid.unsqueeze(-1), probs - onehot, torch.zeros_like(probs))
        d_raw = dy * (1.0 - t * t)
        if logit_scale is not None:
            d_raw = d_raw * float(logit_scale)
        d_raw = d_raw.to(r_chunk.dtype)

    return chunk_loss, preds_c, d_raw


class Inkling2FrozenHeadCEFunction(torch.autograd.Function):
    """Frozen-head softcapped cross-entropy saving only ``dH`` for backward (zero checkpoint replay)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        logit_scale: float | None,
        softcap: float,
        return_preds: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cap = float(softcap)
        if cap <= 0.0:
            raise ValueError(f"Expected positive softcap, got {softcap}.")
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
            preds = torch.empty((0,), device=hidden.device, dtype=torch.long) if return_preds else None
            if preds is not None:
                ctx.mark_non_differentiable(preds)
            return (hidden.sum() * 0.0).float(), preds

        chunk_size = max(1, min(int(chunk_rows), n_total))
        w_mat = weight if weight.dtype == hidden.dtype else weight.to(hidden.dtype)
        w_t = w_mat.t()
        b_vec = None if bias is None else (bias if bias.dtype == hidden.dtype else bias.to(hidden.dtype))
        fp8_pack = _get_fp8_head_weights(w_mat, vocab_size, n_total, b_vec)

        r_cols = fp8_pack[4] if fp8_pack is not None else vocab_size
        r_rows = ((chunk_size + 15) // 16) * 16 if fp8_pack is not None else chunk_size
        r_buf = torch.empty((r_rows, r_cols), device=hidden.device, dtype=hidden.dtype)
        losses_buf = torch.empty((chunk_size,), device=hidden.device, dtype=torch.float32)
        preds_out = torch.empty((n_total,), device=hidden.device, dtype=torch.long) if return_preds else None
        d_hidden = torch.empty_like(hidden) if needs_grad else None
        total_loss = hidden.new_zeros((), dtype=torch.float32)
        has_scale = logit_scale is not None
        scale_f = float(logit_scale) if has_scale else 1.0

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            n_c = end - start
            h_c = hidden[start:end]
            if not h_c.is_contiguous():
                h_c = h_c.contiguous()
            t_c = targets[start:end]
            if not t_c.is_contiguous():
                t_c = t_c.contiguous()

            r_chunk = r_buf[:n_c]
            if fp8_pack is not None:
                wq, ws, wtq, wts, padded_vocab = fp8_pack
                m_pad = ((n_c + 15) // 16) * 16
                h_pad = h_c if m_pad == n_c else F.pad(h_c, (0, 0, 0, m_pad - n_c))
                h_q, h_s = cast_fp8_rows(h_pad)
                torch._scaled_mm(
                    h_q,
                    wq.t(),
                    scale_a=h_s.unsqueeze(1),
                    scale_b=ws,
                    out_dtype=hidden.dtype,
                    use_fast_accum=False,
                    out=r_buf[:m_pad],
                )
            else:
                torch.mm(h_c, w_t, out=r_chunk)
                if b_vec is not None:
                    r_chunk.add_(b_vec)

            if hidden.is_cuda:
                preds_ptr = preds_out[start:end] if return_preds else losses_buf
                _inkling2_frozen_head_ce_kernel[(n_c,)](
                    r_chunk,
                    t_c,
                    losses_buf,
                    preds_ptr,
                    n_c,
                    vocab_size,
                    r_cols,
                    scale_f,
                    cap,
                    HAS_LOGIT_SCALE=has_scale,
                    RETURN_PREDS=return_preds,
                    COMPUTE_GRAD=needs_grad,
                    BLOCK_V=_VOCAB_TILE,
                    num_warps=8,
                )
                total_loss = total_loss + losses_buf[:n_c].sum()
                if needs_grad and d_hidden is not None:
                    if fp8_pack is not None:
                        if padded_vocab > vocab_size:
                            r_buf[:n_c, vocab_size:].zero_()
                        if m_pad > n_c:
                            r_buf[n_c:m_pad].zero_()
                        dr_q, dr_s = cast_fp8_rows(r_buf[:m_pad])
                        if m_pad == n_c and d_hidden[start:end].is_contiguous():
                            torch._scaled_mm(
                                dr_q,
                                wtq.t(),
                                scale_a=dr_s.unsqueeze(1),
                                scale_b=wts,
                                out_dtype=hidden.dtype,
                                use_fast_accum=False,
                                out=d_hidden[start:end],
                            )
                        else:
                            dx_pad = torch._scaled_mm(
                                dr_q,
                                wtq.t(),
                                scale_a=dr_s.unsqueeze(1),
                                scale_b=wts,
                                out_dtype=hidden.dtype,
                                use_fast_accum=False,
                            )
                            d_hidden[start:end].copy_(dx_pad[:n_c])
                    else:
                        torch.mm(r_chunk, w_mat, out=d_hidden[start:end])
            else:
                chunk_loss, preds_c, d_raw = _cpu_chunk_ce_and_grad(
                    r_chunk,
                    t_c,
                    logit_scale,
                    cap,
                    return_preds=return_preds,
                    compute_grad=needs_grad,
                )
                total_loss = total_loss + chunk_loss
                if return_preds and preds_out is not None and preds_c is not None:
                    preds_out[start:end].copy_(preds_c)
                if needs_grad and d_raw is not None and d_hidden is not None:
                    torch.mm(d_raw, w_mat, out=d_hidden[start:end])

        del r_buf, losses_buf
        if needs_grad and d_hidden is not None:
            ctx.save_for_backward(d_hidden)
        else:
            ctx.save_for_backward()
        if preds_out is not None:
            ctx.mark_non_differentiable(preds_out)
        return total_loss, preds_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_preds=None):
        if not ctx.needs_input_grad[0] or not ctx.saved_tensors:
            return None, None, None, None, None, None, None, None
        (d_hidden,) = ctx.saved_tensors
        if d_hidden.shape[0] == 0:
            return d_hidden, None, None, None, None, None, None, None
        grad_h = (d_hidden.float() * grad_loss.float()).to(d_hidden.dtype)
        return grad_h, None, None, None, None, None, None, None


def inkling2_frozen_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    return_preds: bool = True,
    chunk_rows: int = DEFAULT_HEAD_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Summed fp32 softcapped CE for a frozen Inkling ``lm_head`` using 1024-row chunked GEMMs."""
    if transform.softcap is None or float(transform.softcap) <= 0.0:
        raise ValueError(f"Expected positive softcap on HeadTransform, got {transform.softcap}.")
    weight, bias = transform.kept_rows(head.weight.detach(), None if head.bias is None else head.bias.detach())
    scaled_hidden = transform.scale_hidden(hidden)
    return Inkling2FrozenHeadCEFunction.apply(
        scaled_hidden,
        weight,
        bias,
        targets,
        transform.logit_scale,
        float(transform.softcap),
        bool(return_preds),
        int(chunk_rows),
    )


def warm_inkling2_frozen_head_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    vocab_size: int,
    *,
    softcap: float = 30.0,
) -> None:
    """Compile forward/backward and no-grad variants of the Inkling frozen-head CE Triton kernel."""
    head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
    head.weight.requires_grad_(False)
    transform = HeadTransform(softcap=softcap, vocab_size=vocab_size)
    h = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros((2,), device=device, dtype=torch.long)
    for return_preds in (True, False):
        loss_sum, _ = inkling2_frozen_head_ce_sum(head, transform, h, targets, return_preds=return_preds)
        torch.autograd.grad(loss_sum, [h])
    with torch.no_grad():
        inkling2_frozen_head_ce_sum(head, transform, h.detach(), targets, return_preds=True)
