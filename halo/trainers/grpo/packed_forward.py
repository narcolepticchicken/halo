"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.segment_markers import SegmentMarkers


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def _to_device_async(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token. Builds ``cu_seq_lens`` and ``seq_idx`` directly on CPU from ``spans``."""
    row_width = input_ids.size(1)
    device = input_ids.device
    if len(spans) == 1:
        lo, hi = spans[0]
        length = hi - lo
        width = widths[0]
        positions = torch.arange(length, dtype=torch.long, device=device).unsqueeze(0)
        hidden_index = torch.arange(length - 1 - width, length - 1, dtype=torch.long, device=device)
        return PackedRows(
            input_ids[0:1, lo:hi],
            positions,
            {},
            hidden_index,
        )

    lengths = [hi - lo for lo, hi in spans]
    ends: list[int] = []
    running = 0
    for length in lengths:
        running += length
        ends.append(running)

    source = torch.cat(
        [torch.arange(i * row_width + lo, i * row_width + hi, dtype=torch.long) for i, (lo, hi) in enumerate(spans)]
    )
    positions = torch.cat([torch.arange(length, dtype=torch.long) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat(
        [torch.arange(end - 1 - width, end - 1, dtype=torch.long) for end, width in zip(ends, widths, strict=True)]
    )

    kwargs: dict[str, torch.Tensor | int] = {}
    if markers.seq_idx:
        seq_idx = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32), torch.tensor(lengths, dtype=torch.long)
        ).unsqueeze(0)
        kwargs["seq_idx"] = _to_device_async(seq_idx, device)
    if markers.cu_seq_lens:
        cu_seq_lens = _to_device_async(torch.tensor([0, *ends], dtype=torch.int32), device)
        max_len = max(lengths)
        kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = cu_seq_lens
        kwargs["max_length_q"] = kwargs["max_length_k"] = max_len

    return PackedRows(
        input_ids.reshape(-1)[_to_device_async(source, device)].unsqueeze(0),
        _to_device_async(positions, device),
        kwargs,
        _to_device_async(hidden_index, device),
    )
