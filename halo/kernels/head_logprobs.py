"""Log-probs and entropy from hidden states with a sequence × vocabulary tiled online softmax.
Plain frozen CUDA heads reduce full vocabulary rows and retain bounded fp32 probabilities for backward.
Multiple targets share one log normalizer and LoRA deltas join each tile as low-rank pairs."""

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.fp32_matmul import gemm_dtype, mm_fp32
from halo.kernels.logprobs import LOGIT_CHUNK_ELEMENTS

# The working set is a few [seq, vocab] fp32 tiles (4096 × 16384 × 4 B = 256 MiB each); tiles sized well below this
# leave the sweep launch-bound on large-vocabulary models.
SEQ_TILE = 4096
VOCAB_TILE = 16384
_FROZEN_CHUNK_ROWS = 512
_FROZEN_SAVE_ELEMENTS = 2 * LOGIT_CHUNK_ELEMENTS
_FROZEN_FWD_BLOCK = 2048
_FROZEN_BWD_BLOCK = 1024
_FROZEN_DEVICE_TYPES = frozenset({"cuda"})

# A CPU compile costs seconds per graph on a path only tests take, so there the same functions run eagerly.
_COMPILED_DEVICE_TYPES = frozenset({"cuda"})

# ``deterministic`` skips on-device benchmarking, so ranks seeing the same tiles (TP, ETP replicas) and reruns compile
# the same kernels. One thread builds a graph's few small kernels in-process, sparing a pool of up to 32 workers per
# rank.
_TILE_COMPILE_OPTIONS = {"deterministic": True, "compile_threads": 1}


@dataclass(frozen=True, eq=False)
class LowRankDelta:
    """``scaling · inputs @ down.T @ up.T`` added to the head's logits: a LoRA adapter's ``lora_A`` (``down``,
    ``[r, H]``) and ``lora_B`` (``up``, ``[V, r]``) weights, ``inputs`` its own ``(..., H)`` input (the head's input
    after the adapter's dropout)."""

    inputs: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    scaling: float


def _low_rank_deltas(scalings: tuple[float, ...], tensors: Sequence[torch.Tensor]) -> list[LowRankDelta]:
    return [
        LowRankDelta(inputs, down, up, scaling)
        for scaling, (inputs, down, up) in zip(
            scalings, (tensors[i : i + 3] for i in range(0, len(tensors), 3)), strict=True
        )
    ]


def _low_rank_factors(low_rank: Sequence[LowRankDelta], start: int, end: int) -> list[torch.Tensor]:
    """Each delta's ``scaling · inputs @ down.T`` over rows ``[start, end)``: ``[rows, r]`` fp32, once per sequence
    tile, so a vocab tile pays one ``[rows, r] @ [r, width]`` GEMM per adapter."""
    return [mm_fp32(delta.inputs[start:end], delta.down.t()) * delta.scaling for delta in low_rank]


def _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end) -> torch.Tensor:
    """The tile's fp32 logits before the bias: the base GEMM plus each low-rank delta, never ``W + B·A``. The delta's
    product runs in fp32: its inner dimension is the rank, so it costs what a bf16 one does (the tile's read and write
    bound both), while rounding the factor and ``B`` to bf16 moved log-probs by up to 4e-2 nats."""
    raw = mm_fp32(hidden_chunk, weight_chunk.t())
    for delta, factor in zip(low_rank, factors, strict=True):
        raw.addmm_(factor, delta.up[vocab_start:vocab_end].t().float())
    return raw


def _head_logits(raw, bias, vocab_start, logit_scale, softcap) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Before the temperature: the fp32 bias, the logit scale, then the softcap, as the model's forward orders them.
    Also returns the cap's ``tanh``, which its derivative reuses."""
    logits = raw
    if bias is not None:
        logits = logits + bias.narrow(0, vocab_start, raw.shape[1])
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is None:
        return logits, None
    tanh = torch.tanh(logits / softcap)
    return tanh * softcap, tanh


def _is_target(targets, vocab_start, width) -> torch.Tensor:
    """An iota compare rather than an index write, so a compiled tile keeps the one-hot inside its one kernel."""
    return torch.arange(width, device=targets.device) == (targets - vocab_start).unsqueeze(-1)


def _target_slots(targets, vocab_start, width) -> tuple[torch.Tensor, torch.Tensor]:
    """``(column, in_tile)`` of each ``[rows, m]`` target in this vocab tile; an id below 0 is in no tile."""
    column = targets - vocab_start
    in_tile = (targets >= 0) & (column >= 0) & (column < width)
    return column.clamp(0, width - 1), in_tile


def _forward_tile(
    raw, bias, targets, vocab_start, max_old, sum_exp, sum_exp_z, target_logit, inv_t, logit_scale, softcap
):
    """One vocab tile folded into ``(max, Σ exp(z − max), Σ exp(z − max)·z or None, target logit)`` over
    temperature-scaled logits ``z``. The entropy rides the same sweep (``log Z − Σ exp(z − max)·z / Σ exp(z − max)``),
    sparing a second full-vocab matmul."""
    logits = _head_logits(raw, bias, vocab_start, logit_scale, softcap)[0] * inv_t
    max_new = torch.maximum(max_old, logits.amax(dim=-1))
    rescale = torch.exp(max_old - max_new)
    exps = torch.exp(logits - max_new.unsqueeze(-1))
    sum_exp = sum_exp * rescale + exps.sum(dim=-1)
    if sum_exp_z is not None:
        sum_exp_z = sum_exp_z * rescale + (exps * logits).sum(dim=-1)
    column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
    picked = logits.gather(1, column.long().view(raw.shape[0], -1)).view_as(targets)
    return max_new, sum_exp, sum_exp_z, target_logit + torch.where(in_tile, picked, 0.0)


def _backward_tile(raw, bias, targets, vocab_start, log_z, grad, inv_t, logit_scale, softcap, grad_dtype):
    """``grad · (onehot − softmax)`` carried through the temperature, the cap's ``1 − tanh²`` and the logit scale, in
    the dtype the gradient GEMMs take. The column sum, the bias's gradient, is taken before that cast. With ``m``
    targets per row it is ``Σ_j grad_j · onehot_j − (Σ_j grad_j) · softmax`` over the unmasked ones, the one-hots
    scatter-added so no ``[rows, m, width]`` plane exists."""
    logits, tanh = _head_logits(raw, bias, vocab_start, logit_scale, softcap)
    probs = torch.exp(logits * inv_t - log_z.unsqueeze(-1))
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        grad = torch.where(targets >= 0, grad, 0.0)
        picked = torch.zeros_like(probs).scatter_add(1, column, torch.where(in_tile, grad, 0.0))
        grad_logits = (picked - grad.sum(dim=-1, keepdim=True) * probs) * inv_t
    else:
        grad = grad.unsqueeze(-1)
        is_target = _is_target(targets, vocab_start, raw.shape[1])
        grad_logits = (torch.where(is_target, grad, 0.0) - grad * probs) * inv_t
    if tanh is not None:
        grad_logits = grad_logits * (1.0 - tanh.square())
    if logit_scale is not None:
        grad_logits = grad_logits * logit_scale
    return grad_logits.to(grad_dtype), grad_logits.sum(dim=0) if bias is not None else None


def _compile_tile(fn):
    """Compiled whole (a graph break raises): rows, tile width and vocab offset are symbolic, head scalars inputs."""
    return torch.compile(fn, dynamic=True, fullgraph=True, options=_TILE_COMPILE_OPTIONS)


_COMPILED_TILES = None


def _tile_functions(raw: torch.Tensor):
    """Eager on a tile one row or column wide. Dynamo specializes a size of 1, so such a tile, which a ragged batch can
    end on at any step, would compile a graph of its own mid-run, on that rank alone."""
    global _COMPILED_TILES
    if raw.device.type in _COMPILED_DEVICE_TYPES and min(raw.shape) > 1:
        if _COMPILED_TILES is None:
            _COMPILED_TILES = (_compile_tile(_forward_tile), _compile_tile(_backward_tile))
        return _COMPILED_TILES
    return _forward_tile, _backward_tile


def _rows(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """A contiguous copy, as a compiled tile's guards would key on a view's base sizes, which change from step to step,
    or the stride 0 of an expanded upstream gradient (``logps.sum()``)."""
    return t[start:end].clone(memory_format=torch.contiguous_format)


def _tile_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """fp32 and detached, so neither its dtype nor whether it trains gives a compiled tile a graph of its own."""
    return None if bias is None else bias.detach().float()


def _autocast_off(device: torch.device):
    """A caller's bf16 autocast would round an fp32 GEMM's logits to bf16 and give compiled tiles a graph per state."""
    return torch.autocast(device.type, enabled=False)


def _online_softmax_tile(
    hidden_chunk,
    weight,
    targets_chunk,
    bias,
    inv_t,
    logit_scale,
    softcap,
    compute_entropy,
    low_rank,
    factors,
    saved_tiles,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One sequence tile swept over every vocab tile: ``(target logit, log Z, entropy or None)``."""
    device = hidden_chunk.device
    n_chunk = hidden_chunk.shape[0]
    max_old = torch.full((n_chunk,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((n_chunk,), device=device, dtype=torch.float32)
    sum_exp_z = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_entropy else None
    target_logit = torch.zeros(targets_chunk.shape, device=device, dtype=torch.float32)

    for vocab_start in range(0, weight.shape[0], VOCAB_TILE):
        vocab_end = min(vocab_start + VOCAB_TILE, weight.shape[0])
        weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
        raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
        if saved_tiles is not None:
            saved_tiles.append(raw)
        forward_tile, _ = _tile_functions(raw)
        max_old, sum_exp, sum_exp_z, target_logit = forward_tile(
            raw,
            bias,
            targets_chunk,
            vocab_start,
            max_old,
            sum_exp,
            sum_exp_z,
            target_logit,
            inv_t,
            logit_scale,
            softcap,
        )

    log_z = max_old + torch.log(sum_exp)
    return target_logit, log_z, log_z - sum_exp_z / sum_exp if compute_entropy else None


@torch.no_grad()
def _logprobs_forward(
    hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank, saved_tiles=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = hidden.shape[0]
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    logprobs = torch.empty(targets.shape, device=hidden.device, dtype=torch.float32)
    log_z = torch.empty((n_rows,), device=hidden.device, dtype=torch.float32)
    entropy = torch.zeros((n_rows,), device=hidden.device, dtype=torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        target_logit, log_z_chunk, entropy_chunk = _online_softmax_tile(
            hidden[seq_start:seq_end],
            weight,
            _rows(targets, seq_start, seq_end),
            bias,
            inv_t,
            logit_scale,
            softcap,
            compute_entropy,
            low_rank,
            _low_rank_factors(low_rank, seq_start, seq_end),
            saved_tiles,
        )
        log_z[seq_start:seq_end] = log_z_chunk
        logprobs[seq_start:seq_end] = target_logit - (log_z_chunk if targets.dim() == 1 else log_z_chunk.unsqueeze(-1))
        if compute_entropy:
            entropy[seq_start:seq_end] = entropy_chunk
    if targets.dim() == 2:
        logprobs = logprobs.masked_fill(targets < 0, float("-inf"))
    return logprobs, log_z, entropy


def _logprobs_backward(
    hidden,
    weight,
    targets,
    bias,
    log_z,
    grad_logprobs,
    temperature,
    logit_scale,
    softcap,
    needs_grad,
    low_rank,
    saved_tiles=None,
):
    """``(grad_hidden, grad_weight, grad_bias, per delta (grad_inputs, grad_down, grad_up))``, ``None`` where
    ``needs_grad`` is false. Consume saved projections in forward order, preserving the fp32 gradient sum's order."""
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    n_rows, _ = hidden.shape
    vocab_size = weight.shape[0]
    grad_dtype = gemm_dtype(hidden)
    needs_hidden, needs_weight, needs_bias, needs_low_rank = needs_grad

    grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32) if needs_hidden else None
    grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if needs_weight else None
    grad_bias = (
        torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
        if bias is not None and needs_bias
        else None
    )
    grad_low_rank = [
        tuple(
            torch.zeros(t.shape, device=t.device, dtype=torch.float32) if needs else None
            for t, needs in zip((delta.inputs, delta.down, delta.up), flags, strict=True)
        )
        for delta, flags in zip(low_rank, needs_low_rank, strict=True)
    ]
    grad_logprobs = grad_logprobs.to(torch.float32)

    for seq_start in range(0, n_rows, SEQ_TILE):
        seq_end = min(seq_start + SEQ_TILE, n_rows)
        hidden_chunk = hidden[seq_start:seq_end]
        targets_chunk, log_z_chunk, grad_chunk = (
            _rows(t, seq_start, seq_end) for t in (targets, log_z, grad_logprobs)
        )
        factors = _low_rank_factors(low_rank, seq_start, seq_end)
        # A delta whose input and A are both frozen needs no gradient through its factor.
        grad_factors = [
            torch.zeros_like(factor) if grad_inputs is not None or grad_down is not None else None
            for factor, (grad_inputs, grad_down, _) in zip(factors, grad_low_rank, strict=True)
        ]
        for vocab_start in range(0, vocab_size, VOCAB_TILE):
            vocab_end = min(vocab_start + VOCAB_TILE, vocab_size)
            weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
            raw = (
                next(saved_tiles)
                if saved_tiles is not None
                else _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
            )
            _, backward_tile = _tile_functions(raw)
            grad_logits, grad_bias_tile = backward_tile(
                raw,
                bias,
                targets_chunk,
                vocab_start,
                log_z_chunk,
                grad_chunk,
                inv_t,
                logit_scale,
                softcap,
                grad_dtype,
            )
            if grad_hidden is not None:
                mm_fp32(grad_logits, weight_chunk, out=grad_hidden[seq_start:seq_end])
            if grad_weight is not None:
                mm_fp32(grad_logits.t(), hidden_chunk, out=grad_weight[vocab_start:vocab_end])
            if grad_bias is not None:
                grad_bias[vocab_start:vocab_end].add_(grad_bias_tile)
            for delta, factor, grad_factor, (_, _, grad_up) in zip(
                low_rank, factors, grad_factors, grad_low_rank, strict=True
            ):
                if grad_factor is not None:
                    mm_fp32(grad_logits, delta.up[vocab_start:vocab_end].to(grad_logits.dtype), out=grad_factor)
                if grad_up is not None:
                    mm_fp32(grad_logits.t(), factor.to(grad_logits.dtype), out=grad_up[vocab_start:vocab_end])
        for delta, grad_factor, (grad_inputs, grad_down, _) in zip(low_rank, grad_factors, grad_low_rank, strict=True):
            if grad_factor is None:
                continue
            # The factor is ``scaling · x @ A.T``, so the gradient reaching ``x`` and ``A`` takes the scaling.
            grad_factor = grad_factor * delta.scaling
            inputs_chunk = delta.inputs[seq_start:seq_end]
            if grad_inputs is not None:
                mm_fp32(grad_factor, delta.down, out=grad_inputs[seq_start:seq_end])
            if grad_down is not None:
                mm_fp32(grad_factor.t(), inputs_chunk, out=grad_down)

    return grad_hidden, grad_weight, grad_bias, grad_low_rank


@triton.jit
def _frozen_head_reduce(z, valid, peak, total, moment, want_entropy):
    scaled = z if valid is None else tl.where(valid, z, -float("inf"))
    new_peak = tl.maximum(peak, tl.max(scaled, axis=0))
    rescale = libdevice.exp(peak - new_peak)
    exps = libdevice.exp(scaled - new_peak)
    total = total * rescale + tl.sum(exps, axis=0)
    if want_entropy:
        moment = moment * rescale + tl.sum(exps * z, axis=0)
    return new_peak, total, moment


@triton.jit(
    do_not_specialize=["vocab", "target_stride", "retain", "want_entropy"],
    do_not_specialize_on_alignment=["targets", "logps", "log_z", "entropy"],
)
def _frozen_head_logprobs_fwd_kernel(
    logits, targets, logps, log_z, entropy, vocab, target_stride, inv_t, retain, want_entropy, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * vocab
    target = tl.load(targets + row * target_stride)
    picked = libdevice.mul_rn(tl.load(base + target, mask=(target >= 0) & (target < vocab), other=0.0), inv_t)
    cols = tl.arange(0, BLOCK)
    peak = tl.full((), -float("inf"), dtype=tl.float32)
    total = tl.full((), 0.0, dtype=tl.float32)
    moment = tl.full((), 0.0, dtype=tl.float32)
    # Keep only one tile live. A full vocabulary row can exceed an SM's entire register file.
    last = ((vocab - 1) // BLOCK) * BLOCK
    for start in range(0, last, BLOCK):
        z = libdevice.mul_rn(tl.load(base + start + cols), inv_t)
        peak, total, moment = _frozen_head_reduce(z, None, peak, total, moment, want_entropy)

    valid = last + cols < vocab
    z = libdevice.mul_rn(tl.load(base + last + cols, mask=valid, other=0.0), inv_t)
    peak, total, moment = _frozen_head_reduce(z, valid, peak, total, moment, want_entropy)
    normalizer = peak + libdevice.log(total)
    tl.store(logps + row, picked - normalizer)
    tl.store(log_z + row, normalizer)
    if want_entropy:
        tl.store(entropy + row, normalizer - tl.math.div_rn(moment, total))
    if retain:
        tl.store(base + last + cols, libdevice.exp(z - normalizer), mask=valid)
        for start in range(0, last, BLOCK):
            offsets = base + start + cols
            values = libdevice.mul_rn(tl.load(offsets), inv_t)
            tl.store(offsets, libdevice.exp(values - normalizer))


@triton.jit(
    do_not_specialize=["vocab", "target_stride", "grad_stride", "recompute"],
    do_not_specialize_on_alignment=["targets", "log_z", "grad_logps"],
)
def _frozen_head_logprobs_bwd_kernel(
    scores,
    targets,
    log_z,
    grad_logps,
    grad_logits,
    vocab,
    target_stride,
    grad_stride,
    inv_t,
    recompute,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = row * vocab + cols
    valid = cols < vocab
    target = tl.load(targets + row * target_stride)
    grad = tl.load(grad_logps + row * grad_stride)
    p = tl.load(scores + offset, mask=valid, other=0.0)
    if recompute:
        p = libdevice.exp(libdevice.mul_rn(p, inv_t) - tl.load(log_z + row))
    # Preserve the order of the fp32 subtraction in the general head before the GEMM cast.
    dx = (tl.where(cols == target, grad, 0.0) - libdevice.mul_rn(grad, p)) * inv_t
    tl.store(grad_logits + offset, dx, mask=valid)


class _FrozenHeadLogprobs(torch.autograd.Function):
    """One full-width projection per row chunk. Save fp32 probabilities up to the per-sweep budget."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, temperature, compute_entropy, retain):
        rows, vocab = hidden.shape[0], weight.shape[0]
        chunk_rows = min(_FROZEN_CHUNK_ROWS, max(1, SEQ_TILE * VOCAB_TILE // vocab))
        inv_t = 1.0 / temperature
        logps = hidden.new_empty(rows, dtype=torch.float32)
        log_z = torch.empty_like(logps)
        entropy = torch.empty_like(logps) if compute_entropy else None
        saved = []
        with _autocast_off(hidden.device):
            if weight.dtype != hidden.dtype:
                weight = weight.to(hidden.dtype)
            for start in range(0, rows, chunk_rows):
                chunk = slice(start, start + chunk_rows)
                logits = mm_fp32(hidden[chunk], weight.t())
                _frozen_head_logprobs_fwd_kernel[(logits.shape[0],)](
                    logits,
                    targets[chunk],
                    logps[chunk],
                    log_z[chunk],
                    entropy[chunk] if compute_entropy else logps[chunk],
                    vocab,
                    targets.stride(0),
                    inv_t,
                    int(retain),
                    int(compute_entropy),
                    BLOCK=_FROZEN_FWD_BLOCK,
                    num_warps=8,
                )
                if retain:
                    saved.append(logits)
                del logits
        ctx.save_for_backward(hidden, weight, targets, log_z, *saved)
        ctx.inv_t = inv_t
        ctx.chunk_rows = chunk_rows
        ctx.set_materialize_grads(False)
        if compute_entropy:
            ctx.mark_non_differentiable(entropy)
        return logps, entropy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logps, _grad_entropy):
        hidden, weight, targets, log_z, *saved = ctx.saved_tensors
        rows, vocab = hidden.shape[0], weight.shape[0]
        grad_hidden = torch.empty_like(hidden)
        # A separate scratch tile keeps the saved probabilities valid for a second backward.
        grad_tile = hidden.new_empty((min(rows, ctx.chunk_rows), vocab), dtype=gemm_dtype(hidden))
        with _autocast_off(hidden.device):
            for i, start in enumerate(range(0, rows, ctx.chunk_rows)):
                chunk = slice(start, start + ctx.chunk_rows)
                scores = saved[i] if saved else mm_fp32(hidden[chunk], weight.t())
                grad = grad_tile[: scores.shape[0]]
                _frozen_head_logprobs_bwd_kernel[(triton.cdiv(vocab, _FROZEN_BWD_BLOCK), scores.shape[0])](
                    scores,
                    targets[chunk],
                    log_z[chunk],
                    grad_logps[chunk],
                    grad,
                    vocab,
                    targets.stride(0),
                    grad_logps.stride(0),
                    ctx.inv_t,
                    int(not saved),
                    BLOCK=_FROZEN_BWD_BLOCK,
                )
                del scores
                grad_hidden[chunk].copy_(mm_fp32(grad, weight))
        return grad_hidden, None, None, None, None, None


@functools.cache
def warm_frozen_head_logprobs_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both directions with dynamic row strides, entropy and retention flags."""
    hidden = torch.zeros((8, 8), device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros(hidden.shape[0], device=device, dtype=torch.long)
    logps, _ = _FrozenHeadLogprobs.apply(hidden, hidden.detach(), targets, 1.0, False, True)
    torch.autograd.grad(logps.sum(), hidden)


class _HeadLogprobFunction(torch.autograd.Function):
    """Only the log-probs carry gradient; the entropy is a detached diagnostic. Each low-rank delta rides as its
    ``scaling`` in ``scalings`` and its three tensors, in order, in ``low_rank_tensors``."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        scalings,
        *low_rank_tensors,
    ):
        low_rank = _low_rank_deltas(scalings, low_rank_tensors)
        # Bound the extra live storage per sweep. A trainable head, adapters and transformed
        # logits keep their original memory budget and recompute path.
        retain = (
            ctx.needs_input_grad[0]
            and not ctx.needs_input_grad[1]
            and not low_rank
            and bias is None
            and logit_scale is None
            and softcap is None
            and targets.ndim == 1
            and hidden.shape[0] * weight.shape[0] <= LOGIT_CHUNK_ELEMENTS
        )
        saved_tiles = [] if retain else None
        with _autocast_off(hidden.device):
            logprobs, log_z, entropy = _logprobs_forward(
                hidden,
                weight,
                targets,
                bias,
                temperature,
                logit_scale,
                softcap,
                compute_entropy,
                low_rank,
                saved_tiles,
            )
        if bias is None:
            bias = hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, bias, log_z, *low_rank_tensors, *(saved_tiles or ()))
        ctx.has_bias = bias.numel() > 0
        ctx.temperature = temperature
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.scalings = scalings
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, _grad_entropy):
        hidden, weight, targets, bias, log_z, *extras = ctx.saved_tensors
        n_factors = 3 * len(ctx.scalings)
        low_rank_tensors, tiles = extras[:n_factors], extras[n_factors:]
        bias = bias if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank = ctx.needs_input_grad[9:]
        with _autocast_off(hidden.device):
            grad_hidden, grad_weight, grad_bias, grad_low_rank = _logprobs_backward(
                hidden,
                weight,
                targets,
                bias,
                log_z,
                grad_logprobs,
                ctx.temperature,
                ctx.logit_scale,
                ctx.softcap,
                (
                    needs_hidden,
                    needs_weight,
                    needs_bias,
                    [needs_low_rank[i : i + 3] for i in range(0, len(needs_low_rank), 3)],
                ),
                _low_rank_deltas(ctx.scalings, low_rank_tensors),
                iter(tiles) if tiles else None,
            )
        grad_low_rank_tensors = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((grad for grads in grad_low_rank for grad in grads), low_rank_tensors, strict=True)
        ]
        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
            *grad_low_rank_tensors,
        )


def _validate_low_rank(hidden: torch.Tensor, weight: torch.Tensor, low_rank: Sequence[LowRankDelta]) -> None:
    """Raises on a delta whose shapes do not match the head: the sweep slices ``inputs`` by row and ``up`` by vocab
    tile, so extra rows would otherwise be dropped without a word."""
    for index, delta in enumerate(low_rank):
        rank = delta.down.shape[0]
        expected = {
            "inputs": (tuple(delta.inputs.shape), tuple(hidden.shape)),
            "down": (tuple(delta.down.shape), (rank, hidden.shape[-1])),
            "up": (tuple(delta.up.shape), (weight.shape[0], rank)),
        }
        wrong = {name: shapes for name, shapes in expected.items() if shapes[0] != shapes[1]}
        if wrong:
            detail = ", ".join(f"{name} {got}, expected {want}" for name, (got, want) in wrong.items())
            raise ValueError(
                f"low_rank[{index}] does not match the head (hidden {tuple(hidden.shape)}, weight "
                f"{tuple(weight.shape)}): {detail}. Pass each adapter's input shaped like hidden, lora_A as [r, H] and "
                f"lora_B as [V, r], cut to the same vocabulary as weight."
            )


def chunked_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    low_rank: Sequence[LowRankDelta] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(logps, entropy)`` of ``targets`` under ``softcap(logit_scale · (hidden @ weight.T + Σ delta + bias)) /
    temperature``, each ``low_rank`` delta's ``inputs`` shaped like ``hidden``. ``hidden`` ``(..., H)`` and ``weight``
    ``(V, H)``. ``targets`` is ``(...)``, one per position, or ``(..., m)`` (``hidden``'s leading shape plus ``m``),
    ``m`` per position sharing its one ``log Z``: column 0 the sampled token, the rest candidate ids; an id below 0 is
    masked, its log-prob ``-inf`` and its gradient zero. ``logps`` is shaped like ``targets``, ``entropy`` like one
    target per position. The ``(..., m)`` form compiles a pair of tile graphs of its own, so a run's first call in each
    form is its warm-up. Raises ``ValueError`` on a ``low_rank`` delta whose shapes do not match the head."""
    _validate_low_rank(hidden, weight, low_rank)
    multi = targets.dim() > 1 and targets.shape[:-1] == hidden.shape[:-1]
    flat_targets = targets.reshape(-1, targets.shape[-1]) if multi else targets.reshape(-1)
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    if (
        hidden.device.type in _FROZEN_DEVICE_TYPES
        and hidden.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not weight.requires_grad
        and not multi
        and not low_rank
        and bias is None
        and logit_scale is None
        and softcap is None
        and weight.shape[0] > 0
        and targets.dtype in (torch.int32, torch.int64)
    ):
        if flat_targets.numel() != flat_hidden.shape[0] or targets.device != hidden.device:
            raise ValueError("Pass one target per hidden row on the same device as the hidden states.")
        retain = (
            torch.is_grad_enabled()
            and hidden.requires_grad
            and flat_hidden.shape[0] * weight.shape[0] <= _FROZEN_SAVE_ELEMENTS
        )
        logps, entropy = _FrozenHeadLogprobs.apply(
            flat_hidden, weight, flat_targets.long(), temperature, compute_entropy, retain
        )
        return logps.reshape(targets.shape), entropy.reshape(targets.shape) if compute_entropy else None
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    logps, entropy = _HeadLogprobFunction.apply(
        flat_hidden,
        weight,
        flat_targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )
    entropy_shape = targets.shape[:-1] if multi else targets.shape
    return logps.reshape(targets.shape), entropy.reshape(entropy_shape) if compute_entropy else None
