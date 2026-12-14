"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import numpy as np
import torch

from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs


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
    if len(spans) != len(widths):
        raise ValueError("Packed rows need one completion width per span.")
    starts, stops = np.asarray(spans, dtype=np.int64).T
    lengths = stops - starts
    ends = lengths.cumsum()
    counts = np.asarray(widths, dtype=np.int64)
    tokens, scored = int(ends[-1]), int(counts.sum())
    non_empty = lengths[lengths > 0]
    n_cu = len(non_empty) + 1 if markers.cu_seq_lens and len(non_empty) > 1 else 0
    n_seq = tokens if markers.seq_idx and len(non_empty) > 1 else 0

    # One transfer for the int64 gather indices and positions followed by the int32 segment markers.
    device = input_ids.device
    sizes = (tokens, tokens, scored)
    cu_offset = 2 * sum(sizes)
    seq_offset = cu_offset + n_cu
    host = torch.empty(seq_offset + n_seq, dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda")
    layout = host.numpy()
    indices = layout[:cu_offset].view(np.int64)
    positions = indices[tokens : 2 * tokens]
    # Subtract each run's start from one global range, then shift to its input or prediction column.
    np.subtract(np.arange(tokens), np.repeat(ends - lengths, lengths), out=positions)
    row_starts = np.arange(len(spans)) * input_ids.size(1) + starts
    np.add(positions, np.repeat(row_starts, lengths), out=indices[:tokens])
    np.add(np.arange(scored), np.repeat(ends - 1 - counts.cumsum(), counts), out=indices[2 * tokens :])
    if n_cu:
        layout[cu_offset] = 0
        np.cumsum(non_empty, out=layout[cu_offset + 1 : seq_offset])
    if n_seq:
        kwargs = packed_row_segment_kwargs(torch.from_numpy(positions).unsqueeze(0), SegmentMarkers(seq_idx=True))
        layout[seq_offset:] = np.asarray(kwargs["seq_idx"]).reshape(-1)

    packed = host.to(device, non_blocking=True)
    source, position_ids, hidden_index = packed[:cu_offset].view(torch.long).split(sizes)
    row_kwargs: dict = {}
    if n_cu:
        cu_seq_lens = packed[cu_offset:seq_offset]
        max_length = int(non_empty.max())
        row_kwargs = {
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": max_length,
            "max_length_k": max_length,
        }
    if n_seq:
        row_kwargs["seq_idx"] = packed[seq_offset:].unsqueeze(0)
    return PackedRows(
        input_ids.reshape(-1)[source].unsqueeze(0),
        position_ids.unsqueeze(0),
        row_kwargs,
        hidden_index,
    )
