"""One packed NCCL declaration for the leading BF16 GPT-OSS expert banks.

The IPC ring retains storage, never a snapshot to replay. Every push gathers and transmits the weights.
An exact match at the planned wire offset lets the sender skip the packing copy."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch

from halo.env import env_flag
from halo.runtime.collectives import GatherDestination
from halo.runtime.peer_dma import PeerRing
from halo.weight_sync.clients.server_calls import EncodedJson
from halo.weight_sync.staging import StagedChunk
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_event_sync
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, plan_packed_groups

_KEYS = ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias")
# ``bank_prefix`` admits whole EP layers of this many banks, in export order.
BANKS_PER_LAYER = len(_KEYS)
EXPERT_WIRE_SLOTS = 3
_LAYER_SLOTS = 4
EXPERT_STARTUP_SLOTS = 6
_MIN_WIDE_LAYER_SLOTS = 12
_WIDE_LAYER_SLOTS = 16


@dataclass(frozen=True)
class Bank:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def describe(cls, name: str, tensor: torch.Tensor) -> Bank:
        return cls(name, tuple(tensor.shape), tensor.dtype)


def bank_prefix(items: list[Bank]) -> tuple[Bank, ...]:
    """Only complete, distinct biased interleaved banks. Never batch the layerwise dense loaders."""
    seen = set()
    for i in range(0, len(items), 4):
        first = items[i]
        root, _, suffix = first.name.rpartition(".")
        if not root.endswith(".mlp.experts") or suffix != "gate_up_proj":
            return ()
        group = items[i : i + 4]
        if len(group) != 4 or root in seen or len(first.shape) != 3:
            return ()
        e, h, two_m = first.shape
        if min(e, h, two_m) <= 0 or two_m % 2:
            return ()
        shapes = (first.shape, (e, two_m // 2, h), (e, two_m), (e, h))
        # Some exporter versions put the two biases just before down_proj to end a pack
        # on the last weight. Keep the observed order for both the RPC and the wire.
        order = tuple(item.name.rsplit(".", 1)[-1] for item in group)
        if order not in (_KEYS, (_KEYS[0], _KEYS[2], _KEYS[3], _KEYS[1])):
            return ()
        expected = dict(zip(_KEYS, shapes, strict=True))
        for item, key in zip(group, order, strict=True):
            if item != Bank(f"{root}.{key}", expected[key], torch.bfloat16):
                return ()
        seen.add(root)
    return tuple(items) if len(seen) >= 2 else ()


@dataclass(frozen=True)
class _WireLayout:
    # (group, byte offset, byte count) per bank.
    places: tuple[tuple[int, int, int], ...]
    last: tuple[int, ...]
    sizes: tuple[int, ...]
    whole_layers: bool


@lru_cache(maxsize=8)
def _wire_layout(banks: tuple[Bank, ...], limit: int) -> _WireLayout:
    places, last, sizes = [], [], []
    size = 0
    for i, bank in enumerate(banks):
        nbytes = prod(bank.shape) * bank.dtype.itemsize
        places.append((len(last), size, nbytes))
        size += nbytes
        if size > limit or i + 1 == len(banks):
            last.append(i)
            sizes.append(size)
            size = 0
    whole = last == list(range(BANKS_PER_LAYER - 1, len(banks), BANKS_PER_LAYER))
    return _WireLayout(tuple(places), tuple(last), tuple(sizes), whole)


@lru_cache(maxsize=8)
def _slot_plan(layout: _WireLayout, slots: int) -> tuple[tuple[int, ...], int | None]:
    capacities = [0] * slots
    max_ahead = None
    for group, size in enumerate(layout.sizes):
        pos = group % slots
        capacities[pos] = max(capacities[pos], size)
        if group >= slots:
            first = (layout.last[group - 1] + 1) // BANKS_PER_LAYER
            previous = layout.last[group - slots] // BANKS_PER_LAYER
            safe = first - previous - 1
            max_ahead = safe if max_ahead is None else min(max_ahead, safe)
    return tuple(capacities), max_ahead


@lru_cache(maxsize=8)
def _update_payload(banks: tuple[Bank, ...], dense: tuple[tuple[str, torch.Size, torch.dtype], ...]) -> EncodedJson:
    metadata = [(b.name, b.shape, b.dtype) for b in banks]
    metadata.extend(dense)
    return EncodedJson(
        update_info={
            "names": [name for name, _, _ in metadata],
            "shapes": [list(shape) for _, shape, _ in metadata],
            "dtype_names": [str(dtype).split(".")[-1] for _, _, dtype in metadata],
        }
    )


class ExpertStream:
    """A push-scoped cursor over the bank layout of a previously completed update.

    Group ``g`` of the wire lives in slot ``g % len(slots)``. A slot is rewritten only once the broadcast that last
    read it was enqueued and its event is waited on by the writing CUDA stream."""

    def __init__(
        self,
        banks: tuple[Bank, ...],
        limit: int = PACKED_BUFFER_BYTES,
        *,
        slots: int = EXPERT_WIRE_SLOTS,
        layer_budget: int = 0,
        wire_budget: int = 0,
        max_slots: int = _WIDE_LAYER_SLOTS,
    ):
        self.banks = banks
        self.limit = limit
        layout = _wire_layout(banks, limit)
        self.places = layout.places
        self.group_last = list(layout.last)
        self.group_sizes = list(layout.sizes)
        self.whole_layers = layout.whole_layers
        self.default_ahead = 2
        self.online_depth: int | None = None
        self.peer_capacity = 0
        if layer_budget and layout.whole_layers and len(layout.last) >= _LAYER_SLOTS:
            largest = max(layout.sizes)
            if largest * _LAYER_SLOTS <= layer_budget:
                slots = _LAYER_SLOTS
                capacity = min(len(layout.last), wire_budget // largest, _WIDE_LAYER_SLOTS)
                self.peer_capacity = max(0, capacity)
                if capacity >= _MIN_WIDE_LAYER_SLOTS:
                    slots = capacity
                elif capacity >= EXPERT_STARTUP_SLOTS:
                    slots = EXPERT_STARTUP_SLOTS
                slots = min(slots, max_slots)
                self.default_ahead = slots - 1
        self.index = 0
        self.sent = 0
        self.call = None
        self.tail: StagedChunk | None = None
        self._dense_metadata = ()
        self.device: torch.device | None = None
        self.slots = [None] * slots
        self.readers = [None] * len(self.slots)
        self._producer_ready: torch.cuda.Event | None = None
        self._wire_ready: torch.cuda.Event | None = None
        self._turn = 0
        self.capacities, self._max_ahead = _slot_plan(layout, slots)
        self.queued = 0
        # Groups whose bytes already sat in their slot, and groups copied into one.
        self.direct_groups = 0
        self.copied_groups = 0
        self._events: list[torch.cuda.Event] = []
        self.timed = env_flag("HALO_WEIGHT_SYNC_TIMING_LOG")
        self.stats: dict[str, float] = {}
        self._prefill: list[torch.cuda.Event] = []
        self._cuda_spans: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._cuda_origin: torch.cuda.Event | None = None
        self._ep_host_done_ev: torch.cuda.Event | None = None
        self.send_intervals: list[tuple[float, float]] = []

    def bind_peer_slots(self, ring: PeerRing) -> None:
        """Borrow the persistent allocation. Only the push cursor's references are cleared at drain."""
        self.slots = ring.slots.copy()
        self.readers = [None] * len(self.slots)
        self.capacities, self._max_ahead = _slot_plan(_wire_layout(self.banks, self.limit), len(self.slots))
        self.default_ahead = len(self.slots) - 1
        self.online_depth = len(self.slots)

    def peer_layout(self) -> list[dict]:
        """One packed group per layer. The local parameter order can differ from the wire order."""
        layers = [{} for _ in self.group_sizes]
        for bank, (group, offset, _) in zip(self.banks, self.places, strict=True):
            layers[group][bank.name.rsplit(".", 1)[-1]] = (offset, bank.shape)
        return layers

    def record_peer_layer(self, ready: torch.cuda.Event) -> None:
        self._add("peer_layers", 1.0)
        if self.timed and self.call is None:
            self._prefill.append(ready)

    def measure_prefill(self) -> None:
        """Count completed layers just before declaration, without waiting for a transfer."""
        if self._prefill:
            self.stats["prefill_issued"] = float(len(self._prefill))
            self.stats["prefill_ready"] = float(sum(event.query() for event in self._prefill))
            self._prefill.clear()

    def set_origin(self, origin: torch.cuda.Event | None) -> None:
        """Bind shared rank-0 CUDA timing origin when ``timed`` is enabled."""
        if self.timed and origin is not None:
            self._cuda_origin = origin

    def set_ep_host_done_event(self, event: torch.cuda.Event | None) -> None:
        """Record host exit of EP forwarding phase for ``spill_ms`` calculation."""
        if self.timed and event is not None:
            self._ep_host_done_ev = event

    def report(self) -> dict[str, float]:
        """Host spans and CUDA-event times of this push, in ms; the spans only with ``HALO_WEIGHT_SYNC_TIMING_LOG`` set.
        ``combined_ack_ms`` measures the one reply when the declaration includes dense weights, else ``ack_ms``."""
        return {**self.stats, "direct_groups": float(self.direct_groups), "copied_groups": float(self.copied_groups)}

    def attach_tail(self, chunk: list[tuple[str, torch.Tensor]], staged: StagedChunk) -> None:
        """Append already packed snapshots only at a natural receiver boundary."""
        if self.call is not None or self.tail is not None or self.group_sizes[-1] <= self.limit:
            raise RuntimeError("Cannot append a dense tail inside an expert group or after declaration")
        if not staged.wire or not staged.stages([tensor for _, tensor in chunk]):
            raise RuntimeError("Dense wire does not match the snapshots to declare")
        self._dense_metadata = tuple((name, tensor.shape, tensor.dtype) for name, tensor in chunk)
        self.tail = staged

    def declaration(self) -> dict:
        return self.update_payload()["update_info"]

    def update_payload(self) -> EncodedJson:
        return _update_payload(self.banks, self._dense_metadata)

    def advance(self, bank: Bank, buffered: int) -> bool:
        if bank != self.banks[self.index]:
            raise RuntimeError(f"Expert stream changed at tensor {self.index}: {bank.name}")
        self.index += 1
        # vLLM 0.32.0 closes AFTER the first tensor past the threshold, including that tensor.
        return buffered > self.limit or self.index == len(self.banks)

    def _add(self, key: str, value: float) -> None:
        if self.timed:
            self.stats[key] = self.stats.get(key, 0.0) + value

    def window_fits(self, ahead: int) -> bool:
        """Whether gathering ``ahead`` layers before forwarding one never reaches a slot whose group is unsent.

        Layer ``j`` is gathered once the layers before ``j - ahead`` are forwarded, and a group is enqueued when the
        layer holding its last bank is forwarded. Group ``g`` first lands in layer ``first(g)``, so group ``g - n``
        (``n`` slots) must end in a layer before ``first(g) - ahead``."""
        if len(self.banks) % BANKS_PER_LAYER or ahead < 0:
            return False
        return self._max_ahead is None or ahead <= self._max_ahead

    def wire_target(self, layer: int, device: torch.device | None = None) -> GatherDestination | None:
        """Views of this EP layer's banks inside their wire slots, for a gather to receive into; ``None`` when any bank
        cannot be placed safely right now (the layer is out of range, a group it touches was already enqueued, or the
        last reader of a slot it reuses has not been enqueued yet), so the layer takes the ordinary path.

        Checked at call time as well as by :meth:`window_fits`: an unrecorded event would be waited on as a no-op."""
        first = layer * BANKS_PER_LAYER
        device = device or self.device
        if layer < 0 or device is None or first + BANKS_PER_LAYER > len(self.banks) or self.index > first:
            return None
        slots = len(self.slots)
        groups = {self.places[i][0] for i in range(first, first + BANKS_PER_LAYER)}
        # Writable only before its own enqueue, and once the group ``slots`` earlier left the slot for the network.
        if any(group < self.queued or self.queued < group - slots + 1 for group in groups):
            return None
        fresh: dict[int, torch.Tensor] = {}
        try:
            for group in groups:
                slot = group % slots
                if self.slots[slot] is None and slot not in fresh:
                    fresh[slot] = torch.empty(self.capacities[slot], device=device, dtype=torch.uint8)
        except torch.cuda.OutOfMemoryError:
            fresh.clear()
            return None
        for slot, buf in fresh.items():
            self.slots[slot] = buf
        # Fresh allocations can reuse blocks last written on the caller. Once populated, the
        # ring needs only the initial input fence and the previous readers of the slots in use.
        if device.type == "cuda" and (fresh or self._producer_ready is None):
            self._producer_ready = torch.cuda.current_stream(device).record_event()
        views = {}
        for i in range(first, first + BANKS_PER_LAYER):
            group, offset, nbytes = self.places[i]
            bank = self.banks[i]
            buf = self.slots[group % slots]
            views[bank.name.rsplit(".", 1)[-1]] = buf[offset : offset + nbytes].view(bank.dtype).view(bank.shape)
        after = tuple(
            self.readers[group % slots] for group in sorted(groups) if self.readers[group % slots] is not None
        )
        # The startup window may be larger than the sustained window. Once caught
        # up, pace the gather stream against an already queued broadcast, never the host.
        if self.online_depth is not None and self.online_depth < slots and layer >= slots and self.queued == layer:
            after += (self._events[layer - self.online_depth],)
        return GatherDestination(views, after, self._producer_ready)

    def _classify(self, chunk, buf: torch.Tensor | None) -> str:
        """``direct`` when every tensor of the chunk already sits at its planned offset in ``buf``, ``clean`` when none
        touches ``buf``, else ``mixed``, where copying into ``buf`` could overlap its own source."""
        if buf is None:
            return "clean"
        lo = buf.data_ptr()
        hi = lo + buf.numel()
        storage = buf.untyped_storage().data_ptr()
        direct = True
        touching = False
        for k, (_, tensor) in enumerate(chunk):
            bank = self.banks[self.sent + k]
            _, offset, nbytes = self.places[self.sent + k]
            if tensor.device != buf.device or tensor.numel() == 0:
                direct = False
                continue
            start = tensor.data_ptr()
            if start < hi and start + tensor.nbytes > lo:
                touching = True
            if not (
                tensor.is_contiguous()
                and tensor.dtype == bank.dtype
                and tuple(tensor.shape) == bank.shape
                and tensor.nbytes == nbytes
                and tensor.untyped_storage().data_ptr() == storage
                and start == lo + offset
            ):
                direct = False
        if direct:
            return "direct"
        return "mixed" if touching else "clean"

    def pack(self, chunk, group, *, ready: torch.cuda.Event | None = None):
        started = time.perf_counter()
        # The first layer can be fully snapshotted before either of its groups goes on the wire.
        group_index = self.places[self.sent][0]
        end = self.sent + len(chunk)
        if end > self.index or end != self.group_last[group_index] + 1:
            raise RuntimeError("Expert declaration and packed wire boundaries disagree")
        size = self.group_sizes[group_index]
        slot = self._turn
        if size > self.capacities[slot]:
            raise RuntimeError("Expert pack larger than declared slot")
        device = chunk[0][1].device
        buf = self.slots[slot]
        if buf is None:
            buf = self.slots[slot] = torch.empty(self.capacities[slot], device=device, dtype=torch.uint8)
        wire = buf[:size]
        kind = self._classify(chunk, buf)
        self._wire_ready = ready if kind == "direct" else None
        if kind == "direct":
            # Direct gathers already wait on the slot's reader. No temporary payload can
            # accumulate while the host queues the remaining broadcasts.
            self.direct_groups += 1
        else:
            self._bound_outstanding(group)
            groups = plan_packed_groups([tensor for _, tensor in chunk], self.limit)
            if len(groups) != 1 or groups[0][1] != size:
                raise RuntimeError("Expert declaration and packed wire boundaries disagree")
            flats = groups[0][0]
            reader = self.readers[slot]
            if reader is not None and device.type == "cuda":
                # The copy below overwrites the slot: this stream, not the host, waits for its last broadcast.
                torch.cuda.current_stream(device).wait_event(reader)
            span = self._open_span(device)
            if kind == "mixed":
                # Part of the chunk lives in the slot but not where it belongs; copy out of harm's way.
                wire = torch.cat(flats)
            else:
                torch.cat(flats, out=wire)
            self._close_span("pack_cuda_ms", span)
            self.copied_groups += 1
        self._add("pack_ms", (time.perf_counter() - started) * 1e3)
        return wire

    def _bound_outstanding(self, group) -> None:
        """Hold the host at most ``len(slots) + 1`` enqueued groups ahead of the network, and abort on a stuck peer.
        The slot's own reuse is ordered on the GPU, so this wait is one group older than the slot's last reader."""
        cap = len(self.slots) + 1
        if len(self._events) < cap or group is None:
            return
        started = time.perf_counter()
        bounded_event_sync(self._events[-cap], CHUNK_SYNC_TIMEOUT_S, "expert slot", abort=group.abort)
        self._add("host_fence_ms", (time.perf_counter() - started) * 1e3)

    def _open_span(self, device: torch.device, stream: torch.cuda.Stream | None = None):
        if not self.timed or device.type != "cuda":
            return None
        if self._cuda_origin is None:
            self._cuda_origin = torch.cuda.Event(enable_timing=True)
            self._cuda_origin.record(stream)
        start = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        return start

    def _close_span(self, key: str, start: torch.cuda.Event | None, stream: torch.cuda.Stream | None = None) -> None:
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record(stream)
            self._cuda_spans.append((key, start, end))

    def queue(self, wire, group, stream):
        # Use one ordered NCCL stream. Producer can gather/pack k+1 while k is in flight.
        started = time.perf_counter()
        if self._wire_ready is None:
            stream.wait_stream(torch.cuda.current_stream(wire.device))
        else:
            stream.wait_event(self._wire_ready)
            self._wire_ready = None
        with torch.cuda.stream(stream):
            wire.record_stream(stream)
            span = self._open_span(wire.device, stream)
            group.broadcast(wire)
            self._close_span("send_cuda_ms", span, stream)
            reader = self.readers[self._turn] = stream.record_event()
        self._events.append(reader)
        self.sent = self.group_last[self.queued] + 1
        self.queued += 1
        self._turn = (self._turn + 1) % len(self.slots)
        self._add("groups", 1.0)
        self._add("queue_ms", (time.perf_counter() - started) * 1e3)

    def drain(self, group):
        if self.sent != len(self.banks) or self.call is None:
            raise RuntimeError(f"Incomplete expert transfer ({self.sent}/{len(self.banks)})")
        tail_readers = self.tail.readers if self.tail is not None else []
        if self.tail is not None and len(tail_readers) != len(self.tail.wire):
            raise RuntimeError("Incomplete dense tail of the expert transfer")
        started = time.perf_counter()
        self.call.wait(timeout=CHUNK_SYNC_TIMEOUT_S)
        waited = time.perf_counter()
        self._add("combined_ack_ms" if self.tail is not None else "ack_ms", (waited - started) * 1e3)
        for ev in self.readers + tail_readers:
            if ev is not None:
                bounded_event_sync(ev, CHUNK_SYNC_TIMEOUT_S, "expert tail", abort=group.abort)
        self._add("tail_ms", (time.perf_counter() - waited) * 1e3)
        self.send_intervals = []
        send_starts: list[float] = []
        send_ends: list[float] = []
        origin = self._cuda_origin
        for key, start, end in self._cuda_spans:
            if end.query():
                self._add(key, start.elapsed_time(end))
                if key == "send_cuda_ms" and origin is not None:
                    s_t = origin.elapsed_time(start)
                    e_t = origin.elapsed_time(end)
                    send_starts.append(s_t)
                    send_ends.append(e_t)
                    self.send_intervals.append((s_t, e_t))
        if send_starts and send_ends:
            envelope = max(send_ends) - min(send_starts)
            self._add("send_envelope_ms", envelope)
            self._add("send_gaps_ms", max(0.0, envelope - self.stats.get("send_cuda_ms", 0.0)))
            if origin is not None and self._ep_host_done_ev is not None and self._ep_host_done_ev.query():
                self._add("spill_ms", max(0.0, max(send_ends) - origin.elapsed_time(self._ep_host_done_ev)))
        self._cuda_spans.clear()
        self.slots.clear()


@dataclass
class _PeerCache:
    group: object = None
    layout: tuple | None = None
    ring: PeerRing | None = None


# One ordered EP2 sender per two-rank trainer world. The vLLM communicator is owned by rank zero
# alone and cannot coordinate closing a mapping held by the other trainer.
_peer = _PeerCache()


def release_peer_ring() -> None:
    """COLLECTIVE. Unmap on the writer before releasing the sender's slab."""
    if _peer.ring is not None:
        _peer.ring.close()
    _peer.group = _peer.layout = _peer.ring = None


def peer_proposal(wire: ExpertStream | None, group) -> list[int]:
    """Local fields for the existing schedule vote. Only the forwarding rank proposes a capacity."""
    device = torch.device("cuda", torch.cuda.current_device())
    refresh = _peer.group is not group or (_peer.ring is not None and _peer.ring.device != device)
    slots = 0
    if wire is not None and wire.online_depth and wire.device == device:
        refresh |= _peer.layout != (wire.banks, wire.limit)
        if refresh:
            slots = wire.peer_capacity
        elif _peer.ring is not None:
            slots = len(_peer.ring.local)
    return [slots, int(refresh)]


def agree_peer_ring(wire: ExpertStream | None, group, slots: int, refresh: int) -> PeerRing | None:
    """COLLECTIVE after the schedule vote. Reuse matching handles on both ranks or rebuild together."""
    if refresh or (slots == 0 and _peer.ring is not None):
        release_peer_ring()
    if slots < EXPERT_WIRE_SLOTS:
        return None
    if _peer.ring is None:
        _peer.group = group
        if wire is not None:
            _peer.layout = wire.banks, wire.limit
        _peer.ring = PeerRing.connect(
            slots, max(wire.group_sizes) if wire is not None else 0, wire.peer_layout() if wire is not None else []
        )
    if _peer.ring is not None and wire is not None:
        wire.bind_peer_slots(_peer.ring)
    return _peer.ring
