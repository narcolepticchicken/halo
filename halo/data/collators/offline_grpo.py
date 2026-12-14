"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from __future__ import annotations

import ctypes
import mmap
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from trl.trainer.utils import pad

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"
# Non-tensor CPU metadata carrying precomputed row spans and varlen cumulative lengths alongside collated batches.
OFFLINE_ROW_SPANS_KEY = "offline_row_spans"


@dataclass(frozen=True)
class OfflineRowSpanMetadata:
    """CPU-side precomputed ``[lo, hi)`` row spans, completion counts, and varlen ``cu_seq_lens`` derived during
    collation. Intentionally defines no ``.to()`` method so ``accelerate.utils.send_to_device`` and
    ``Trainer._prepare_input`` keep it on the host and ``recording.py`` skips it."""

    spans: tuple[tuple[int, int], ...]
    completions: tuple[int, ...]
    prompt_width: int
    completion_width: int
    cu_seq_lens: tuple[int, ...]
    max_seqlen: int
    prompt_mask_version: int = 0
    completion_mask_version: int = 0
    source_pid: int = 0
    prompt_mask_id: int = 0
    completion_mask_id: int = 0

    def clone(self) -> OfflineRowSpanMetadata:
        return self

    def __len__(self) -> int:
        return len(self.spans)

    def __getitem__(self, index) -> OfflineRowSpanMetadata:
        sub_spans = self.spans[index]
        sub_comps = self.completions[index]
        if not isinstance(sub_spans, tuple) or (sub_spans and isinstance(sub_spans[0], int)):
            sub_spans = (sub_spans,)
            sub_comps = (sub_comps,)
        cu = [0]
        max_len = 0
        for lo, hi in sub_spans:
            length = hi - lo
            cu.append(cu[-1] + length)
            if length > max_len:
                max_len = length
        return OfflineRowSpanMetadata(
            spans=sub_spans,
            completions=sub_comps,
            prompt_width=self.prompt_width,
            completion_width=self.completion_width,
            cu_seq_lens=tuple(cu),
            max_seqlen=max_len,
            prompt_mask_version=-1,
            completion_mask_version=-1,
        )


def build_offline_row_span_metadata(
    prompt_lengths: Sequence[int],
    completion_lengths: Sequence[int],
    prompt_attention_mask: torch.Tensor,
    completion_attention_mask: torch.Tensor,
) -> OfflineRowSpanMetadata:
    """Compute host-side row spans (matching ``row_spans_on_device`` thin-row widening) and varlen ``cu_seq_lens``."""
    max_prompt = int(prompt_attention_mask.shape[1])
    max_comp = int(completion_attention_mask.shape[1])
    spans: list[tuple[int, int]] = []
    cu = [0]
    max_len = 0
    for p_len, c_len in zip(prompt_lengths, completion_lengths, strict=True):
        lo = max_prompt - p_len
        hi = max_prompt + c_len
        if hi - lo < 2:
            if lo > 0:
                lo -= 1
            else:
                hi += 1
        spans.append((lo, hi))
        length = hi - lo
        cu.append(cu[-1] + length)
        if length > max_len:
            max_len = length
    return OfflineRowSpanMetadata(
        spans=tuple(spans),
        completions=tuple(completion_lengths),
        prompt_width=max_prompt,
        completion_width=max_comp,
        cu_seq_lens=tuple(cu),
        max_seqlen=max_len,
        prompt_mask_version=int(prompt_attention_mask._version),
        completion_mask_version=int(completion_attention_mask._version),
        source_pid=os.getpid(),
        prompt_mask_id=id(prompt_attention_mask),
        completion_mask_id=id(completion_attention_mask),
    )


def _cpu_masks_match_metadata(
    prompt_mask: torch.Tensor, comp_mask: torch.Tensor, meta: OfflineRowSpanMetadata
) -> bool:
    """Exact CPU-only fallback verification when masks arrive from another process (e.g., CPU DataLoader workers)."""
    max_prompt = meta.prompt_width
    for row, ((lo, hi), n_comp) in enumerate(zip(meta.spans, meta.completions, strict=True)):
        p_real = prompt_mask[row].bool()
        c_real = comp_mask[row].bool()
        c_count = int(c_real.sum().item())
        if c_count != n_comp:
            return False
        if (c_count > 0 and not bool(c_real[:c_count].all())) or bool(c_real[c_count:].any()):
            return False
        p_count = int(p_real.sum().item())
        if (
            p_count == 0
            or not bool(p_real[max_prompt - p_count :].all())
            or bool(p_real[: max_prompt - p_count].any())
        ):
            return False
        raw_lo = max_prompt - p_count
        raw_hi = max_prompt + c_count
        if raw_hi - raw_lo < 2:
            if raw_lo > 0:
                raw_lo -= 1
            else:
                raw_hi += 1
        if (raw_lo, raw_hi) != (lo, hi):
            return False
    return True


def validate_offline_row_spans(
    batch: Mapping[str, Any], logits_to_keep: int
) -> tuple[list[tuple[int, int]], list[int]] | None:
    """Return validated ``(spans, completions)`` from ``batch[OFFLINE_ROW_SPANS_KEY]``, or ``None`` if absent,
    reshaped, sliced, mutated in-place, or replaced with different masks (never triggers a CUDA-to-host sync)."""
    meta = batch.get(OFFLINE_ROW_SPANS_KEY)
    if not isinstance(meta, OfflineRowSpanMetadata):
        return None
    prompt_mask = batch.get("prompt_attention_mask")
    comp_mask = batch.get("completion_attention_mask")
    if not isinstance(prompt_mask, torch.Tensor) or not isinstance(comp_mask, torch.Tensor):
        return None
    if prompt_mask.dim() != 2 or comp_mask.dim() != 2:
        return None
    rows = len(meta.spans)
    if (
        rows == 0
        or len(meta.completions) != rows
        or prompt_mask.shape != (rows, meta.prompt_width)
        or comp_mask.shape != (rows, meta.completion_width)
        or logits_to_keep != meta.completion_width
    ):
        return None
    if meta.prompt_mask_version < 0 or meta.completion_mask_version < 0:
        return None
    if prompt_mask._version != meta.prompt_mask_version or comp_mask._version != meta.completion_mask_version:
        return None
    total_width = meta.prompt_width + meta.completion_width
    if any(lo < 0 or hi <= lo or hi > total_width for lo, hi in meta.spans):
        return None
    if any(c < 0 or c > meta.completion_width for c in meta.completions):
        return None
    if not prompt_mask.is_cuda and not comp_mask.is_cuda:
        same_object = (
            os.getpid() == meta.source_pid
            and id(prompt_mask) == meta.prompt_mask_id
            and id(comp_mask) == meta.completion_mask_id
        )
        if not same_object and not _cpu_masks_match_metadata(prompt_mask, comp_mask, meta):
            return None
    return list(meta.spans), list(meta.completions)


def _group_tensors(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        column: torch.tensor([row[column] for row in features]) for column in ("group_id", "group_size", "advantage")
    }


def _page_locked_copy(tensor: torch.Tensor) -> torch.Tensor:
    """Keep a private host mapping locked until the last tensor view releases it."""
    if not tensor.numel():
        return tensor.clone()
    buffer = mmap.mmap(-1, tensor.nbytes)
    address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    if ctypes.CDLL(None, use_errno=True).mlock(ctypes.c_void_p(address), ctypes.c_size_t(tensor.nbytes)):
        raise OSError(ctypes.get_errno(), "Could not lock the offline GRPO batch in host memory")
    # Fill before constructing the tensor so a new mask starts at version zero.
    buffer.write(tensor.contiguous().view(torch.uint8).numpy())
    return torch.frombuffer(buffer, dtype=tensor.dtype).view_as(tensor)


class _PageLockedHostBatch(dict):
    """Keep explicitly pinned batches on the host when PyTorch lacks a host pinning allocator."""

    def pin_memory(self) -> dict:
        return {
            key: _page_locked_copy(value) if isinstance(value, torch.Tensor) else value for key, value in self.items()
        }


def _has_reference_rows(features: list[dict[str, Any]]) -> bool:
    """Both layouts require references to match the same raw completion tokens."""
    if not features:
        raise ValueError("Offline GRPO needs at least one row per batch")
    has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
    for row in features:
        if (REF_PER_TOKEN_LOGPS_COLUMN in row) != has_reference:
            raise ValueError("Offline GRPO cannot mix rows with and without reference log-probs")
        if has_reference:
            values, tokens = row[REF_PER_TOKEN_LOGPS_COLUMN], row["completion_input_ids"]
            if len(values) != len(tokens):
                raise ValueError(
                    f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                    f"{len(tokens)} tokens; the raw reference must match tokenization: scores must be "
                    "one per completion token under the run's own length caps."
                )
    return has_reference


@dataclass
class OfflineGRPODataCollatorWithPadding:
    """Pads to the batch's max length, prompts left-padded."""

    pad_token_id: int = 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_input_ids = []
        completion_input_ids = []
        prompt_lengths: list[int] = []
        completion_lengths: list[int] = []
        substituted_completion: list[bool] = []
        ref_logps: list[torch.Tensor] = []
        has_ref_logps = _has_reference_rows(features)

        for example in features:
            # Never empty: the trainer's tokenize map refuses a prompt with no tokens.
            prompt_ids = example["prompt_input_ids"]
            prompt_lengths.append(len(prompt_ids))
            prompt_input_ids.append(torch.tensor(prompt_ids, dtype=torch.long))

            comp_ids = example["completion_input_ids"]
            substituted_completion.append(not comp_ids)
            completion_lengths.append(len(comp_ids))
            if has_ref_logps:
                values = example[REF_PER_TOKEN_LOGPS_COLUMN]
                ref_logps.append(torch.tensor(values or [0.0], dtype=torch.float32))
            if not comp_ids:
                if is_global_main_process():
                    logger.warning("Empty completion_input_ids found, using pad token")
                comp_ids = [self.pad_token_id]
            completion_input_ids.append(torch.tensor(comp_ids, dtype=torch.long))

        prompt_attention_mask = [torch.ones_like(input_ids) for input_ids in prompt_input_ids]
        # A substituted row is masked out: the pad token stands in for a completion the policy never
        # produced, so training it would reinforce that token at this row's advantage.
        completion_attention_mask = [
            torch.zeros_like(input_ids) if substituted else torch.ones_like(input_ids)
            for input_ids, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        max_prompt = max(prompt_lengths)
        max_completion = max(t.size(0) for t in completion_input_ids)
        # Out-of-place stack keeps mask _version == 0 so unpickled IPC and CUDA-moved masks share version 0 while any
        # in-place mask mutation immediately bumps _version > 0 and triggers safe fallback.
        padded_prompt_mask = torch.stack(
            [F.pad(mask, (max_prompt - mask.size(0), 0), value=0) for mask in prompt_attention_mask]
        )
        padded_completion_mask = torch.stack(
            [F.pad(mask, (0, max_completion - mask.size(0)), value=0) for mask in completion_attention_mask]
        )
        output = {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": padded_prompt_mask,
            "completion_input_ids": pad(completion_input_ids, padding_value=self.pad_token_id),
            "completion_attention_mask": padded_completion_mask,
            OFFLINE_ROW_SPANS_KEY: build_offline_row_span_metadata(
                prompt_lengths, completion_lengths, padded_prompt_mask, padded_completion_mask
            ),
            **_group_tensors(features),
        }
        if has_ref_logps:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = pad(ref_logps, padding_value=0)

        if torch.backends.mps.is_available() or torch.accelerator.current_accelerator() is None:
            return _PageLockedHostBatch(output)
        return output


@dataclass
class OfflineGRPOCPDataCollatorWithPadding:
    """Right-pad whole rows so CP attention never sees a pad before a real token; the labels and the optional
    reference grid are indexed by the target token's position in ``input_ids``."""

    pad_token_id: int = 0
    cp_size: int = 1

    def __post_init__(self):
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be positive, got {self.cp_size}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_reference = _has_reference_rows(features)

        rows: list[list[int]] = []
        labels: list[list[int]] = []
        references: list[list[float]] = []
        for row in features:
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            rows.append([*prompt, *(completion or [self.pad_token_id])])
            labels.append(
                [LABEL_IGNORE_INDEX] * len(prompt) + (list(completion) if completion else [LABEL_IGNORE_INDEX])
            )
            if has_reference:
                values = row[REF_PER_TOKEN_LOGPS_COLUMN]
                references.append([0.0] * len(prompt) + list(values or [0.0]))

        width = max(len(row) for row in rows)
        width = max(self.cp_size, ((width + self.cp_size - 1) // self.cp_size) * self.cp_size)
        token_rows = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(token_rows)
        target_rows = torch.full_like(token_rows, LABEL_IGNORE_INDEX)
        reference_rows = torch.zeros((len(rows), width), dtype=torch.float32) if has_reference else None
        for index, (tokens, targets) in enumerate(zip(rows, labels, strict=True)):
            token_rows[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            target_rows[index, : len(targets)] = torch.tensor(targets, dtype=torch.long)
            attention[index, : len(tokens)] = 1
            if not features[index]["completion_input_ids"]:
                attention[index, len(features[index]["prompt_input_ids"])] = 0
            if reference_rows is not None:
                reference_rows[index, : len(references[index])] = torch.tensor(references[index], dtype=torch.float32)

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
