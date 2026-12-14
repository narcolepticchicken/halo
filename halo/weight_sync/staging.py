"""A weight-sync chunk staged once into the buffers a broadcast reads, for every communicator that sends it. Memory
held for staging is one chunk (the largest tensor, when it rides alone), however many servers receive it."""

import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext

import torch

from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    allocate_send_buffer,
    hold_for_stream,
    pack_tensors,
    packed_groups,
    plan_packed_groups,
)

_DEFAULT_PACK_TENSORS = pack_tensors


def _on(stream: torch.cuda.Stream | None) -> AbstractContextManager:
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


def _record_ready(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
    if stream is None:
        return None
    ready = torch.cuda.Event()
    ready.record(stream)
    return ready


class StagedChunk:
    """The tensors one chunk puts on the wire, in order, read-only to every sender. A sender queues its reads after
    :attr:`ready`, holds :attr:`wire` for its stream and reports the event its last read retires on."""

    def __init__(self, sources: Sequence[torch.Tensor], wire: list[torch.Tensor], ready: torch.cuda.Event | None):
        self.wire = wire
        self.ready = ready
        # Weak, so a staged chunk neither pins its snapshots nor matches a later sync's tensor at a reused address.
        self._sources = [weakref.ref(tensor) for tensor in sources]
        self._readers: list[torch.cuda.Event] = []
        self._slot_readers: dict[int, list[torch.cuda.Event]] = {}
        self._lock = threading.Lock()

    @property
    def readers(self) -> list[torch.cuda.Event]:
        """The events recorded after each sender's reads of :attr:`wire`."""
        with self._lock:
            return list(self._readers)

    @property
    def slot_readers(self) -> dict[int, list[torch.cuda.Event]]:
        """Per-wire-buffer reader events, allowing slot ``j`` to be repacked once its own broadcasts retired."""
        with self._lock:
            return {slot: list(events) for slot, events in self._slot_readers.items()}

    def add_reader(self, event: torch.cuda.Event) -> None:
        with self._lock:
            self._readers.append(event)

    def add_slot_reader(self, slot_index: int, event: torch.cuda.Event) -> None:
        with self._lock:
            self._slot_readers.setdefault(slot_index, []).append(event)
            self._readers.append(event)

    def stages(self, tensors: Sequence[torch.Tensor]) -> bool:
        """Whether these are the very tensors this was staged from."""
        return len(tensors) == len(self._sources) and all(
            ref() is tensor for ref, tensor in zip(self._sources, tensors, strict=True)
        )


class ChunkStager(ABC):
    """Stages each chunk once and hands the same :class:`StagedChunk` to every caller of it, so concurrent senders
    share one buffer. A new chunk replaces the last, and :meth:`release` ends a sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: StagedChunk | None = None

    @property
    @abstractmethod
    def staged_bytes(self) -> int:
        """Device bytes this stager holds for staging."""

    @abstractmethod
    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        """Stage ``tensors`` on the current stream. ``readers`` are the events of the senders of the chunk this one
        replaces, which a reused buffer must wait on."""

    @abstractmethod
    def _drop_buffers(self) -> None:
        """Free what is held across chunks."""

    def stage(self, chunk: Sequence[tuple[str, torch.Tensor]]) -> StagedChunk:
        """The staging of ``chunk``, made by whichever caller comes first. A snapshot must be complete."""
        tensors = [tensor for _, tensor in chunk]
        with self._lock:
            if self._staged is not None and self._staged.stages(tensors):
                return self._staged
            readers = [] if self._staged is None else self._staged.readers
            self._staged = None
            self._staged = self._stage(tensors, readers)
            return self._staged

    def release(self) -> None:
        """Drop the last chunk and every buffer; the senders must have queued their reads (the allocator keeps a block
        another stream still reads)."""
        with self._lock:
            self._staged = None
            self._drop_buffers()


class PackedChunkStager(ChunkStager):
    """A chunk packed into unpadded byte buffers of the packed wire format, reusing one growable ``uint8`` slot per
    packed group index across declarations so no ``torch.cat`` allocator churn occurs and no multi-buffer declaration
    ever overwrites an earlier group's slot within the same declaration."""

    def __init__(self, buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> None:
        super().__init__()
        self._buffer_size_bytes = buffer_size_bytes
        self._slots: list[torch.Tensor | None] = []
        self._stream: torch.cuda.Stream | None = None
        # Pending reader events accumulated per slot across prior chunks so a shorter intermediate chunk
        # (e.g. 3 slots -> 1 slot -> 2 slots) never drops an older slot's still-in-flight NCCL read fence.
        self._last_staged: StagedChunk | None = None
        self._pending_slot_readers: dict[int, list[torch.cuda.Event]] = {}
        self._pending_unindexed_readers: list[torch.cuda.Event] = []

    @property
    def buffer_size_bytes(self) -> int:
        """Strict crossing threshold negotiated with the receiver for the whole connection."""
        return self._buffer_size_bytes

    @property
    def staged_bytes(self) -> int:
        return sum(slot.nbytes for slot in self._slots if slot is not None)

    def stage_dense(
        self,
        chunk: Sequence[tuple[str, torch.Tensor]],
        parts: list[tuple[torch.Tensor, ...]],
        live: frozenset[tuple[torch.device, int]],
    ) -> StagedChunk:
        """Snapshot a standalone tail directly from parameter-ordered shard spans on the packing stream."""
        with self._lock:
            if self._staged is not None or self._last_staged is not None:
                raise RuntimeError("Cannot pack dense weights over an outstanding declaration")
            tensors = [tensor for _, tensor in chunk]
            for tensor, spans in zip(tensors, parts, strict=True):
                if sum(span.numel() for span in spans) != tensor.nbytes:
                    raise RuntimeError("Dense shard sizes disagree with the declared parameter")
            planned = packed_groups(parts, self._buffer_size_bytes)
            del self._slots[len(planned) :]
            for i, buf in enumerate(self._slots):
                if buf is not None and (
                    buf.numel() != planned[i][1] or (buf.device, buf.untyped_storage().data_ptr()) in live
                ):
                    self._slots[i] = None
            self._staged = self._stage(tensors, [], dense=planned)
            return self._staged

    def retire_dense(self) -> None:
        """After the combined drain, keep only the private wire buffers for the next push."""
        with self._lock:
            self._staged = self._last_staged = None

    def _stage(
        self,
        tensors: Sequence[torch.Tensor],
        readers: list[torch.cuda.Event],
        *,
        dense: list[tuple[list[torch.Tensor], int]] | None = None,
    ) -> StagedChunk:
        if dense is None and self._last_staged is None:
            # Only a direct push has checked the retained slots against today's live weights.
            self._slots.clear()
        if self._last_staged is not None:
            slot_map = self._last_staged.slot_readers
            accounted = {id(ev) for evs in slot_map.values() for ev in evs}
            for slot_idx, evs in slot_map.items():
                self._pending_slot_readers.setdefault(slot_idx, []).extend(evs)
            for ev in self._last_staged.readers:
                if id(ev) not in accounted:
                    self._pending_unindexed_readers.append(ev)
        device = tensors[0].device
        if dense is None and pack_tensors is not _DEFAULT_PACK_TENSORS:
            stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
            if stream is not None:
                for tensor in tensors:
                    hold_for_stream(tensor, stream)
            staged = StagedChunk(tensors, pack_tensors(tensors), _record_ready(stream))
            self._last_staged = staged
            return staged
        planned = dense if dense is not None else plan_packed_groups(tensors, self._buffer_size_bytes)
        known = {id(ev) for evs in self._pending_slot_readers.values() for ev in evs} | {
            id(ev) for ev in self._pending_unindexed_readers
        }
        unindexed_readers = [*self._pending_unindexed_readers, *(ev for ev in readers if id(ev) not in known)]
        self._pending_unindexed_readers.clear()

        caller = None
        if device.type == "cuda":
            caller = torch.cuda.current_stream(device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            self._stream.wait_stream(caller)
            for ev in unindexed_readers:
                self._stream.wait_event(ev)

        wire: list[torch.Tensor] = []
        with _on(self._stream if caller is not None else None):
            for slot_idx, (group, total_bytes) in enumerate(planned):
                pending_for_slot = self._pending_slot_readers.pop(slot_idx, ())
                if caller is not None:
                    for ev in pending_for_slot:
                        self._stream.wait_event(ev)
                if slot_idx >= len(self._slots):
                    self._slots.append(None)
                if dense is None and caller is not None and len(group) == 1:
                    # A single immutable snapshot (e.g. the embedding) is already the entire
                    # wire buffer. Each broadcast records its own stream on this view.
                    wire.append(group[0])
                    continue
                slot_buf = self._slots[slot_idx]
                if slot_buf is None or slot_buf.numel() < total_bytes or slot_buf.device != device:
                    slot_buf = self._slots[slot_idx] = (
                        torch.empty(total_bytes, dtype=torch.uint8, device=device)
                        if caller is None
                        else allocate_send_buffer(total_bytes, device, pool_stream=caller, send_stream=self._stream)
                    )
                target = slot_buf[:total_bytes]
                if dense is not None:
                    # Even a singleton may be a live parameter. Hold the actual local
                    # spans, not the DTensors used to describe the global shapes.
                    if caller is not None:
                        hold_for_stream(target, self._stream)
                        for flat in group:
                            hold_for_stream(flat, self._stream)
                    torch.cat(group, out=target)
                else:
                    offset = 0
                    for flat in group:
                        n = flat.numel()
                        target[offset : offset + n].copy_(flat, non_blocking=True)
                        offset += n
                wire.append(target)
            if dense is None and caller is not None:
                for tensor in tensors:
                    hold_for_stream(tensor, self._stream)

        staged = StagedChunk(tensors, wire, _record_ready(self._stream if caller is not None else None))
        self._last_staged = staged
        return staged

    def _drop_buffers(self) -> None:
        self._slots.clear()
        self._last_staged = None
        self._pending_slot_readers.clear()
        self._pending_unindexed_readers.clear()


class ArenaChunkStager(ChunkStager):
    """A chunk copied into one arena that every chunk of a sync reuses, as a block freed mid-chunk carries a pending
    NCCL event the next upload would wait on inside the allocator. The copies run on a stream of their own that waits
    for the previous chunk's senders."""

    def __init__(self) -> None:
        super().__init__()
        self._arena: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        return 0 if self._arena is None else self._arena.nbytes

    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        device = tensors[0].device
        offsets: list[int] = []
        total = 0
        for tensor in tensors:
            offsets.append(total)
            # 256-byte aligned, a multiple of every dtype's size, so a uint8 slice views as the tensor.
            total += (tensor.nbytes + 255) // 256 * 256
        caller = None
        if device.type == "cuda":
            caller = torch.cuda.current_stream(device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            # The arena's block may last have been used on the caller's stream (``allocate_send_buffer``), and a
            # reused arena is still being read by the previous chunk's senders.
            self._stream.wait_stream(caller)
            for reader in readers:
                self._stream.wait_event(reader)
        if self._arena is None or self._arena.numel() < total:
            size = max(total, WEIGHT_SYNC_CHUNK_BYTES)
            if caller is None:
                self._arena = torch.empty(size, dtype=torch.uint8, device=device)
            else:
                self._arena = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
        views = []
        with _on(self._stream if caller is not None else None):
            for tensor, offset in zip(tensors, offsets, strict=True):
                view = self._arena[offset : offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor, non_blocking=True)
                if caller is not None:
                    hold_for_stream(tensor, self._stream)
                views.append(view)
        return StagedChunk(tensors, views, _record_ready(self._stream if caller is not None else None))

    def _drop_buffers(self) -> None:
        self._arena = None
