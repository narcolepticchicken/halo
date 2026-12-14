"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.kernels.fp8_linear import advance_fp8_epoch
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_MAX_TENSORS_PER_LAUNCH = 256
# Default when the trainer supplies no explicit launch width.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# Amortize the binary search over twice as many blocks in wide Hopper launches.
_BLOCKS_PER_PROGRAM = 16
_HOPPER_BULK_BLOCKS = tl.constexpr(2 * _BLOCKS_PER_PROGRAM)
_BULK_MIN_TENSORS = tl.constexpr(128)
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@functools.lru_cache(maxsize=8)
def _program_slots(counts: tuple[int, ...], device: torch.device, stream: torch.cuda.Stream | None) -> Tensor:
    """Read-only tensor indices in grid order. Key by stream so the fill precedes every use without a host wait."""
    repeats = torch.tensor(counts, dtype=torch.int64, device="cpu", pin_memory=device.type == "cuda")
    return torch.repeat_interleave(repeats.to(device, non_blocking=True), output_size=sum(counts))


def tensor_program_slots(numels: tuple[int, ...], elements_per_program: int, device: torch.device) -> Tensor:
    """Map a program to its tensor, independent of addresses, gradient values and optimizer state."""
    counts = tuple((n + elements_per_program - 1) // elements_per_program for n in numels)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    return _program_slots(counts, device, stream)


@functools.cache
def _program_block_limit(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0):
        return _HOPPER_BULK_BLOCKS.value
    return _BLOCKS_PER_PROGRAM


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    # A change in gradient presence must not compile another variant.
    if BLOCKS_PER_PROGRAM == _HOPPER_BULK_BLOCKS:
        span = tl.where(num_tensors >= _BULK_MIN_TENSORS, BLOCKS_PER_PROGRAM, BLOCKS_PER_PROGRAM // 2)
    else:
        span = BLOCKS_PER_PROGRAM
    first = (pid - tl.load(index_table + tensor)) * span
    return tensor, n_elements, first, tl.minimum(first + span, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    # On Hopper, evict the streaming tensors before the tables reused by every block.
    EVICTION: tl.constexpr = "evict_first" if BLOCKS_PER_PROGRAM == _HOPPER_BULK_BLOCKS else ""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask, eviction_policy=EVICTION).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, eviction_policy=EVICTION)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask, eviction_policy=EVICTION).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask, eviction_policy=EVICTION).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask, eviction_policy=EVICTION)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(
            easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask, eviction_policy=EVICTION
        )

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask, eviction_policy=EVICTION)


def _tensor_roles(tensors: Sequence[Tensor]) -> tuple:
    return tuple((t.device, t.dtype) for t in tensors)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*_tensor_roles(self.tensors), self.divisible)


class _LocalParam(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]
    step: int
    sr_index: int

    def update(self, hparams: tuple, divisible: tuple) -> _FusedUpdate:
        # The kernel derives both noise streams from the first seed.
        seed = sr_seed_pair(_SR_KEY, self.step, self.sr_index)[0]
        return _FusedUpdate(self.param, self.tensors, hparams, seed, divisible)


class _UniformUpdates(Sequence[_FusedUpdate]):
    """A launch with one step and specialization needs only its first set of live tensor bases."""

    def __init__(
        self, tensors: list[Tensor], positions: list[int], divisible: tuple, hparams: tuple, seeds: np.ndarray
    ):
        self.tensors = tensors
        self.positions = positions
        self.divisible = divisible
        self.hparams = hparams
        self.seeds = seeds[positions]

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        start = 4 * self.positions[i]
        tensors = tuple(self.tensors[start : start + 4])
        return _FusedUpdate(tensors[0], tensors, self.hparams, int(self.seeds[i]), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_hparams(group: dict, step: int) -> tuple:
    beta1, beta2 = group["betas"]
    return (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)


def _local_param(p: Tensor, state: dict, sr_index: int) -> _LocalParam:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    return _LocalParam(p, tensors, state["step"], sr_index)


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    local = _local_param(p, state, sr_param_index(name))
    return local.update(_fused_hparams(group, local.step), _divisibility(local.tensors))


def _hparam_table(updates: Sequence[_FusedUpdate]) -> Tensor:
    # One group usually has just one step count. Restored states can have a different count per tensor.
    values = updates[0].hparams
    if all(update.hparams is values for update in updates):
        column = torch.tensor(values, dtype=torch.float32, device="cpu").view(-1, 1)
        return column.expand(-1, len(updates)).contiguous()
    rows = list(zip(*(update.hparams for update in updates), strict=True))
    return torch.tensor(rows, dtype=torch.float32, device="cpu")


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    limit = _program_block_limit(updates[0].tensors[0].device)
    per_program = SR_BLOCK_SIZE * (limit if len(updates) >= _BULK_MIN_TENSORS.value else _BLOCKS_PER_PROGRAM)
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM.value], rows[_ROW_NUMEL.value], rows[_ROW_SEED.value]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64, device="cpu")
    return index, _hparam_table(updates), num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    flags = (updates.divisible,) if isinstance(updates, _UniformUpdates) else (update.divisible for update in updates)
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_program_block_limit(p.device),
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(flags),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
_MAX_PINNED_TABLE_SLOTS = 16


class _PinnedTableSlot:
    """Reusable flat pinned host buffers for one launch's ``(index, hparams)`` H2D DMA, fenced by ``h2d_done``."""

    def __init__(self, max_tensors: int = _MAX_TENSORS_PER_LAUNCH) -> None:
        self.index_flat = torch.empty(_INDEX_ROWS * max_tensors, dtype=torch.int64).pin_memory()
        self.hparams_flat = torch.empty(_HPARAM_ROWS * max_tensors, dtype=torch.float32).pin_memory()
        self.h2d_done: Any = None
        self.device: torch.device | None = None
        self.source: Tensor | None = None
        self.last_grad_ptrs: tuple[int, ...] | None = None

    def is_free(self) -> bool:
        return self.h2d_done is None or bool(self.h2d_done.query())


class _PinnedTablePool:
    """Keep a launch's static rows pinned, without overwriting an asynchronous H2D copy still in flight."""

    def __init__(self, max_slots: int = _MAX_PINNED_TABLE_SLOTS) -> None:
        self._slots: list[_PinnedTableSlot] = []
        self._max_slots = max_slots
        self._cursor = 0

    def stage_to_device(
        self,
        index_cpu: Tensor,
        hparams_cpu: Tensor,
        device: torch.device,
        *,
        grad_ptrs: tuple[int, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        cols = index_cpu.shape[1]
        if device.type != "cuda":
            return index_cpu, hparams_cpu
        chosen: _PinnedTableSlot | None = None
        n_slots = len(self._slots)
        for offset in range(n_slots):
            candidate = self._slots[(self._cursor + offset) % n_slots]
            if grad_ptrs is not None and candidate.source is not index_cpu:
                continue
            if candidate.is_free():
                self._cursor = (self._cursor + offset + 1) % n_slots
                chosen = candidate
                break
        if chosen is None and n_slots >= self._max_slots:
            chosen = next((slot for slot in self._slots if slot.is_free()), None)
        if cols > _MAX_TENSORS_PER_LAUNCH or (chosen is None and n_slots >= self._max_slots):
            return (
                index_cpu.pin_memory().to(device, non_blocking=True),
                hparams_cpu.pin_memory().to(device, non_blocking=True),
            )
        if chosen is None:
            chosen = _PinnedTableSlot(_MAX_TENSORS_PER_LAUNCH)
            self._slots.append(chosen)
            self._cursor = 0

        index_pinned = chosen.index_flat[: _INDEX_ROWS * cols].view(_INDEX_ROWS, cols)
        hparams_pinned = chosen.hparams_flat[: _HPARAM_ROWS * cols].view(_HPARAM_ROWS, cols)
        if grad_ptrs is not None and chosen.source is index_cpu:
            index_pinned[_ROW_SEED.value].copy_(index_cpu[_ROW_SEED.value])
            if chosen.last_grad_ptrs != grad_ptrs:
                index_pinned[_ROW_GRAD.value].copy_(index_cpu[_ROW_GRAD.value])
        else:
            index_pinned.copy_(index_cpu)
            chosen.source = index_cpu if grad_ptrs is not None else None
        chosen.last_grad_ptrs = grad_ptrs
        hparams_pinned.copy_(hparams_cpu)
        index_dev = index_pinned.to(device, non_blocking=True)
        hparams_dev = hparams_pinned.to(device, non_blocking=True)
        if chosen.device != device:
            chosen.h2d_done = torch.cuda.Event()
            chosen.device = device
        chosen.h2d_done.record(torch.cuda.current_stream(device))
        return index_dev, hparams_dev


_PINNED_TABLE_POOL = _PinnedTablePool()


def _validate_tensors_per_launch(tensors_per_launch: int | None) -> int | None:
    if tensors_per_launch is None:
        return None
    if (
        isinstance(tensors_per_launch, bool)
        or not isinstance(tensors_per_launch, int)
        or not (1 <= tensors_per_launch <= _MAX_TENSORS_PER_LAUNCH)
        or (tensors_per_launch & (tensors_per_launch - 1)) != 0
    ):
        raise ValueError(
            f"tensors_per_launch must be a power of two in [1, {_MAX_TENSORS_PER_LAUNCH}], got {tensors_per_launch!r}"
        )
    return tensors_per_launch


class _LaunchBucket:
    """Only CPU tables survive a step. Even the four base tensors come from the live shards on every launch."""

    def __init__(self, positions: list[int], divisible: tuple) -> None:
        self.positions = positions
        self.divisible = divisible
        self.index: Tensor | None = None
        self.last_grad_ptrs: tuple[int, ...] = ()

    def launch(
        self,
        updates: Sequence[_FusedUpdate],
        grad_ptrs: Sequence[int],
        grad_scale: Tensor | None,
        skip: Tensor | None,
        width: int,
    ) -> None:
        ptrs = tuple(grad_ptrs[i] for i in self.positions)
        p, grad, _, _ = updates[0].tensors
        if self.index is None:
            self.index, self.scalars, self.num_programs = _launch_tables(updates)
        else:
            if self.last_grad_ptrs != ptrs:
                size = grad.element_size()
                if any((ptr - ptrs[0]) % size for ptr in ptrs):
                    raise ValueError("AdamWBF16 steps contiguous, element-aligned local shards")
                offsets = [(ptr - ptrs[0]) // size for ptr in ptrs]
                self.index[_ROW_GRAD.value].copy_(torch.tensor(offsets, dtype=torch.int64, device="cpu"))
            if isinstance(updates, _UniformUpdates):
                self.index[_ROW_SEED.value].numpy()[:] = updates.seeds
                self.scalars.copy_(torch.tensor(updates.hparams, dtype=torch.float32, device="cpu").view(-1, 1))
            else:
                self.index[_ROW_SEED.value].copy_(
                    torch.tensor([u.seed for u in updates], dtype=torch.int64, device="cpu")
                )
                self.scalars = _hparam_table(updates)
        self.last_grad_ptrs = ptrs
        index, scalars = _PINNED_TABLE_POOL.stage_to_device(self.index, self.scalars, p.device, grad_ptrs=ptrs)
        _launch_fused(updates, index, scalars, self.num_programs, grad_scale, skip, width)


def _launch_buckets(params: list[_LocalParam], width: int) -> list[_LaunchBucket]:
    pending: dict[tuple, list[int]] = defaultdict(list)
    buckets = []
    for i, param in enumerate(params):
        flags = _divisibility(param.tensors)
        positions = pending[flags]
        positions.append(i)
        if len(positions) == width:
            buckets.append(_LaunchBucket(positions, flags))
            pending[flags] = []
    buckets.extend(_LaunchBucket(positions, flags) for flags, positions in pending.items() if positions)
    return buckets


def _launch_layout(params: list[_LocalParam], width: int) -> tuple[tuple, tuple[int, ...]]:
    """A view can change strides or size without moving storage. Recheck flat indexing even on an address hit."""
    p_ptrs, grad_ptrs, ea_ptrs, easq_ptrs = zip(
        *((p.data_ptr(), g.data_ptr(), ea.data_ptr(), easq.data_ptr()) for _, (p, g, ea, easq), _, _ in params),
        strict=True,
    )
    numels = tuple(param.tensors[0].numel() for param in params)
    for param, n in zip(params, numels, strict=True):
        if any(tensor.numel() != n or not tensor.is_contiguous() for tensor in param.tensors):
            raise ValueError("AdamWBF16 steps contiguous, element-aligned local shards of equal element count")
    grad_div = tuple(ptr % _DIVISIBILITY.value == 0 for ptr in grad_ptrs)
    return (len(params), p_ptrs, ea_ptrs, easq_ptrs, width, numels, grad_div), grad_ptrs


class _DenseGroup:
    """Reuse a full group's launch geometry without retaining a gradient, a shard or a state dict."""

    def __init__(self, key: tuple, guard, indices: list[int]):
        self.key = key
        self.guard = guard
        self.indices = indices.copy()
        self.sr_indices = np.asarray(indices, dtype=np.uint64)

    @classmethod
    def build(cls, key: tuple, params: list[_LocalParam], indices: list[int]):
        # The batched shape, stride, device and dtype check is optional. Sharded tensors always re-resolve locals.
        guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
        guard_type = getattr(guards, "TensorGuards", None)
        if guard_type is None or any(p.param is not p.tensors[0] or p.param.grad is not p.tensors[1] for p in params):
            return None
        tensors = [t for p in params for t in p.tensors]
        try:
            guard = guard_type(*tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None)
        except TypeError:
            return None
        return cls(key, guard, indices)

    def try_step(self, group: dict, state: dict, buckets: list[_LaunchBucket], grad_scale, skip) -> bool:
        n, weights, moments, squares, width, _, aligned = self.key[2]
        params = group["params"]
        if len(params) != n or group["_halo_param_indices"] != self.indices:
            return False
        states = [state.get(p) for p in params]
        step = states[0]["step"] if states[0] else None
        if not isinstance(step, int):
            return False
        tensors = []
        for p, s in zip(params, states, strict=True):
            if not s or s["step"] != step:
                return False
            tensors.extend((p, p.grad, s["exp_avg"], s["exp_avg_sq"]))
        if not self.guard.check(*tensors):
            return False
        ptrs = tuple(map(Tensor.data_ptr, tensors))
        if ptrs[::4] != weights or ptrs[2::4] != moments or ptrs[3::4] != squares:
            return False
        grad_ptrs = ptrs[1::4]
        if tuple(ptr % _DIVISIBILITY.value == 0 for ptr in grad_ptrs) != aligned:
            return False

        # Validation must finish before changing a step count. A skipped step can replace every state dict.
        step += 1
        for s in states:
            s["step"] = step
        scalars = _fused_hparams(group, step)
        seeds = sr_seed_pair(_SR_KEY, step, self.sr_indices)[0]
        for bucket in buckets:
            updates = _UniformUpdates(tensors, bucket.positions, bucket.divisible, scalars, seeds)
            bucket.launch(updates, grad_ptrs, grad_scale, skip, width)
        return True


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """Fused Triton bf16 updates at the configured launch width, eager with ``use_triton=False`` or off CUDA.
    The fp32 parameters take plain AdamW."""

    advances_fp8_epoch = True

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
        tensors_per_launch: int | None = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        self._tensors_per_launch_override = _validate_tensors_per_launch(tensors_per_launch)

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        self._launch_buckets: dict[tuple, list[_LaunchBucket]] = {}
        self._dense_groups: dict[int, _DenseGroup] = {}
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        self._index_group(self.param_groups[-1])

    def state_dict(self) -> dict:
        state = super().state_dict()
        for group in state["param_groups"]:
            group.pop("_halo_param_indices", None)
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        self.refresh_param_indices()

    def refresh_param_indices(self) -> None:
        """Rebuild derived state after a direct restore or a restore through Muon's combined groups."""
        self._launch_buckets.clear()
        self._dense_groups.clear()
        for group in self.param_groups:
            self._index_group(group)

    def _index_group(self, group: dict) -> None:
        require_param_names([group], type(self).__name__)
        group["_halo_param_indices"] = [sr_param_index(name) for name in group["param_names"]]

    def _launch_width(self, device: torch.device) -> int:
        if self._tensors_per_launch_override is None:
            return _tensors_per_launch(device)
        return self._tensors_per_launch_override

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        # Keep one step's layouts even when the set of active shards varies at every step.
        previous, self._launch_buckets = self._launch_buckets, {}
        dense, self._dense_groups = self._dense_groups, {}
        fused_params = []
        for group_id, group in enumerate(self.param_groups):
            cached = dense.get(group_id)
            if cached is not None and self._use_triton:
                buckets = previous[cached.key]
                if cached.try_step(group, self.state, buckets, grad_scale, skip):
                    self._dense_groups[group_id] = cached
                    self._launch_buckets[cached.key] = buckets
                    fused_params.extend(group["params"])
                    continue
            pending: dict[tuple, list[_LocalParam]] = defaultdict(list)
            hparams: dict[int, tuple] = {}
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, sr_index in zip(group["params"], group["_halo_param_indices"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    continue

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    local = _local_param(p, state, sr_index)
                    if not local.tensors[0].numel():
                        continue
                    if local.step not in hparams:
                        hparams[local.step] = _fused_hparams(group, local.step)
                    pending[_tensor_roles(local.tensors)].append(local)
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_index),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

            for roles, params in pending.items():
                width = self._launch_width(params[0].tensors[0].device)
                layout, grad_ptrs = _launch_layout(params, width)
                key = (group_id, roles, layout)
                buckets = previous.get(key)
                if buckets is None:
                    buckets = _launch_buckets(params, width)
                self._launch_buckets[key] = buckets
                for bucket in buckets:
                    updates = [params[i].update(hparams[params[i].step], bucket.divisible) for i in bucket.positions]
                    bucket.launch(updates, grad_ptrs, grad_scale, skip, width)
                if width > 1 and len(params) == len(group["params"]) and len(hparams) == 1:
                    cached = _DenseGroup.build(key, params, group["_halo_param_indices"])
                    if cached is not None:
                        self._dense_groups[group_id] = cached
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        advance_fp8_epoch()
        return loss


def adamw_bf16_optimizer_from_args(
    model: torch.nn.Module,
    args: Any,
    decay_parameters: Sequence[str],
    *,
    tensors_per_launch: int | None = None,
):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
        tensors_per_launch=tensors_per_launch,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        width = optimizer._launch_width(launch_device) if launch_device is not None else None
        bf16_step = "eager step" if launch_device is None else f"fused Triton step, up to {width} per launch"
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
