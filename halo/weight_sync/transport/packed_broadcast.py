"""Pack weights into ~1GB buffers and broadcast each as one NCCL op, alternating CUDA streams (the wire format is
vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching allocator
reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

from collections.abc import Callable, Sequence

import torch

from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_stream_sync
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

PACKED_BUFFER_BYTES = 1024 * 1024 * 1024
PACKED_NUM_BUFFERS = 2


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def packed_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """A flat wire view. A singleton last axis can be contiguous without having unit stride."""
    contig = tensor.contiguous()
    if contig.ndim > 0 and contig.stride(-1) != 1:
        contig = contig.clone(memory_format=torch.contiguous_format)
    return contig.view(-1).view(torch.uint8)


def packed_groups(
    parts: Sequence[tuple[torch.Tensor, ...]], buffer_size_bytes: int
) -> list[tuple[list[torch.Tensor], int]]:
    """Group flat byte spans. Only a complete parameter can cross the strict receiver threshold."""
    groups = []
    group = []
    size = 0
    for spans in parts:
        for flat in spans:
            group.append(flat)
            size += flat.numel()
        if size > buffer_size_bytes:
            groups.append((group, size))
            group = []
            size = 0
    if group:
        groups.append((group, size))
    return groups


def plan_packed_groups(
    tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES
) -> list[tuple[list[torch.Tensor], int]]:
    """Flat contiguous ``uint8`` views in wire order, paired with each group's exact byte total."""
    return packed_groups([(packed_bytes(tensor),) for tensor in tensors], buffer_size_bytes)


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with."""
    return [torch.cat(group, dim=0) for group, _ in plan_packed_groups(tensors, buffer_size_bytes)]


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
    on_buffer_queued: Callable[[int, torch.cuda.Stream], None] | None = None,
    spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
    continuing: bool = False,
) -> None:
    """Send one NCCL broadcast per buffer after packing. A continuation stays on the stream of the preceding
    broadcasts, so a dense group cannot overtake an expert or drain the stream on the host."""
    if len(streams) != PACKED_NUM_BUFFERS:
        raise ValueError(f"streams must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(streams)}")
    for index, buffer in enumerate(buffers):
        stream = streams[0 if continuing else index % PACKED_NUM_BUFFERS]
        # Drain each alternating stream once per declaration; additional buffers queued on the same stream execute
        # strictly in FIFO CUDA stream order against disjoint slots without stalling the host thread mid-declaration.
        if not continuing and index < PACKED_NUM_BUFFERS:
            bounded_stream_sync(
                stream, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort
            )
        with torch.cuda.stream(stream):
            if ready is not None and index < (1 if continuing else PACKED_NUM_BUFFERS):
                stream.wait_event(ready)
            hold_for_stream(buffer, stream)
            if spans is not None:
                start = stream.record_event(torch.cuda.Event(enable_timing=True))
            group.broadcast(buffer)
            if spans is not None:
                spans.append((start, stream.record_event(torch.cuda.Event(enable_timing=True))))
            if on_buffer_queued is not None:
                on_buffer_queued(index, stream)
