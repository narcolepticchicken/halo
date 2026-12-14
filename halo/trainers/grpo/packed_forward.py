"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from itertools import accumulate
from typing import NamedTuple

import torch

from halo.kernels.mamba_chunk_scan import mark_canonical_seq_idx
from halo.models.segment_markers import SegmentMarkers


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token."""
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = list(accumulate(lengths))
    total = ends[-1]
    # Empty spans have no position zero, so they don't start a document.
    docs = [length for length in lengths if length]
    seq_len = total if len(docs) > 1 and markers.seq_idx else 0
    cu_len = len(docs) + 1 if len(docs) > 1 and markers.cu_seq_lens else 0

    # One pinned transfer for the int64 indices and int32 document markers. Align both marker arrays
    # to 16 bytes even when a token count or the number of completion positions is odd.
    n_indices = 2 * total + sum(widths)
    marker_start = (n_indices + 1) // 2 * 2
    cu_start = (seq_len + 3) // 4 * 4
    device = input_ids.device
    host = torch.zeros(
        marker_start + (cu_start + cu_len + 1) // 2, dtype=torch.int64, device="cpu", pin_memory=device.type == "cuda"
    )
    ranges = [torch.arange(i * row_width + lo, i * row_width + hi, device="cpu") for i, (lo, hi) in enumerate(spans)]
    ranges.extend(torch.arange(length, device="cpu") for length in lengths)
    ranges.extend(
        torch.arange(end - 1 - width, end - 1, device="cpu") for end, width in zip(ends, widths, strict=True)
    )
    torch.cat(ranges, out=host[:n_indices])
    if seq_len or cu_len:
        marker_host = host[marker_start:].view(torch.int32)
        if seq_len:
            torch.cat(
                [torch.full((length,), idx, dtype=torch.int32, device="cpu") for idx, length in enumerate(docs)],
                out=marker_host[:seq_len],
            )
        if cu_len:
            boundaries = ends if len(docs) == len(lengths) else list(accumulate(docs))
            marker_host[cu_start : cu_start + cu_len] = torch.tensor([0, *boundaries], dtype=torch.int32, device="cpu")

    indices = host.to(device, non_blocking=True)
    source, positions, hidden = indices[:n_indices].split((total, total, n_indices - 2 * total))
    kwargs: dict[str, torch.Tensor | int] = {}
    if seq_len or cu_len:
        marker_data = indices[marker_start:].view(torch.int32)
        if seq_len:
            kwargs["seq_idx"] = mark_canonical_seq_idx(marker_data[:seq_len].unsqueeze(0))
        if cu_len:
            kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = marker_data[cu_start : cu_start + cu_len]
            kwargs["max_length_q"] = kwargs["max_length_k"] = max(docs)
    return PackedRows(input_ids.reshape(-1)[source].unsqueeze(0), positions.unsqueeze(0), kwargs, hidden)
