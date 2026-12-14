"""Two-rank, single-node CUDA IPC into a fixed ring of BF16 gather destinations."""

from __future__ import annotations

import ctypes
import json
import logging
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d as c10d

logger = logging.getLogger(__name__)


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class _Cuda:
    """CUDA runtime calls absent from torch.cuda.cudart(). The runtime is already loaded by torch."""

    def __init__(self):
        self.lib = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}")
        ptr = ctypes.c_void_p
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ptr), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ptr]
        self.lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_Handle), ptr]
        self.lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ptr), _Handle, ctypes.c_uint]
        self.lib.cudaIpcCloseMemHandle.argtypes = [ptr]
        self.lib.cudaMemcpyAsync.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int, ptr]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p

    def call(self, fn, *args):
        rc = getattr(self.lib, fn)(*args)
        if rc:
            self.lib.cudaGetLastError()
            raise RuntimeError(f"{fn} failed: {self.lib.cudaGetErrorString(rc).decode()}")

    def copy(self, dst: int, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
        # cudaMemcpyDeviceToDevice on the source device's non-default stream.
        self.call("cudaMemcpyAsync", dst, src.data_ptr(), src.nbytes, 3, stream.cuda_stream)


class PeerRing:
    """One exporting trainer and one writer. The owner retains the allocation until the writer unmaps it."""

    def __init__(self, rank: int, store):
        self.rank = rank
        self.store = store
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.cuda = None
        self.ptr = ctypes.c_void_p()
        self.local = []
        self.remote = []
        self.slots = []
        self.copy_stream = None
        self.sequence = 0
        self.closed = False

    @classmethod
    def connect(cls, slots: int, stride: int, layout: list[dict]) -> PeerRing | None:
        """COLLECTIVE. Exchange allocation and event handles once, falling back together on setup failure."""
        rank = dist.get_rank()
        store = c10d._get_default_store()
        generation = store.add(f"halo:ep2-dma:generation:{rank}", 1)
        ring = cls(rank, dist.PrefixStore(f"halo:ep2-dma:{generation}", store))
        identity = None
        try:
            identity = [
                socket.gethostname(),
                ring.device.index,
                str(torch.cuda.get_device_properties(ring.device).uuid),
            ]
        except (AttributeError, OSError, RuntimeError) as exc:
            logger.warning("Cannot identify CUDA device for EP2 IPC: %s", exc)
        other = ring._exchange("device", identity)
        if identity is None or other is None:
            return None
        host, device, uuid = other
        try:
            capable = (
                host == identity[0]
                and device != ring.device.index
                and torch.cuda.can_device_access_peer(ring.device, device)
                and str(torch.cuda.get_device_properties(device).uuid) == uuid
            )
        except (RuntimeError, AssertionError, AttributeError, ValueError):
            capable = False
        if not ring._exchange("capable", capable) or not capable:
            logger.info("EP2 peer access unavailable, using collective gathers")
            return None
        offer = None
        try:
            ring.cuda = _Cuda()
            ring.local = [torch.cuda.Event(interprocess=True) for _ in range(slots)]
            events = [event.ipc_handle().hex() for event in ring.local]
            if rank == 0:
                handle = ring._allocate(slots, stride)
                offer = [events, handle, stride, layout]
            else:
                ring.copy_stream = torch.cuda.Stream(device=ring.device)
                offer = [events]
        except Exception as exc:
            logger.warning("Cannot export EP2 IPC buffers, using collective gathers: %s", exc)
        other = ring._exchange("offer", offer)
        if offer is None or other is None:
            ring.close()
            return None
        opened = False
        try:
            if rank != 0:
                _, handle, stride, layout = other
                # cudaIpcMemLazyEnablePeerAccess maps the allocation on this process's device.
                mapped = ctypes.c_void_p()
                ring.cuda.call(
                    "cudaIpcOpenMemHandle", ctypes.byref(mapped), _Handle.from_buffer_copy(bytes.fromhex(handle)), 1
                )
                ring.ptr = mapped
            ring.stride = stride
            ring.layout = [{key: (offset, tuple(shape)) for key, (offset, shape) in row.items()} for row in layout]
            ring.remote = [torch.cuda.Event.from_ipc_handle(ring.device, bytes.fromhex(h)) for h in other[0]]
            opened = len(ring.remote) == slots
        except Exception as exc:
            logger.warning("Cannot import EP2 IPC buffers, using collective gathers: %s", exc)
        if not ring._exchange("opened", opened) or not opened:
            ring.close()
            return None
        return ring

    def _allocate(self, slots, stride):
        # The trainer can use expandable segments. A dedicated cudaMalloc avoids both
        # VMM export restrictions and exposing unrelated allocations in a pooled block.
        size = slots * stride
        if torch.cuda.mem_get_info(self.device)[0] < size:
            torch.cuda.empty_cache()
        base = ctypes.c_void_p()
        self.cuda.call("cudaMalloc", ctypes.byref(base), size)
        self.ptr = base
        handle = _Handle()
        self.cuda.call("cudaIpcGetMemHandle", ctypes.byref(handle), self.ptr)
        owner = SimpleNamespace(
            __cuda_array_interface__={
                "shape": (size,),
                "typestr": "|u1",
                "data": (self.ptr.value, False),
                "version": 3,
            }
        )
        slab = torch.as_tensor(owner, device=self.device)
        if slab.data_ptr() != self.ptr.value or slab.nbytes != size or slab.dtype != torch.uint8:
            raise RuntimeError("CUDA wire slab must alias the exported allocation exactly")
        self.slots = list(slab.split(stride))
        return bytes(handle).hex()

    def _receive(self, key):
        value = self.store.get(key)
        self.store.delete_key(key)
        return value

    def _exchange(self, key, value):
        self.store.set(f"{key}/{self.rank}", json.dumps(value))
        return json.loads(self._receive(f"{key}/{1 - self.rank}"))

    def _close_step(self, action, operation, *args):
        error = None
        if operation is not None:
            try:
                operation(*args)
            except RuntimeError as exc:
                error = str(exc)
        other = self._exchange(action, error)
        if error or other:
            raise RuntimeError(f"Cannot {action} EP2 IPC slab: {error or other}")

    def close(self) -> None:
        """COLLECTIVE. Drain both devices, destroy imported events, then unmap before releasing the originals."""
        if self.closed:
            return
        with torch.cuda.device(self.device):
            self._close_step("drain", torch.cuda.synchronize if self.sequence else None, self.device)
            self.remote.clear()
            unmap = self.cuda.call if self.rank and self.ptr.value else None
            self._close_step("unmap", unmap, "cudaIpcCloseMemHandle", self.ptr)
            if self.rank:
                self.ptr = ctypes.c_void_p()
            self.local.clear()
            self.slots.clear()
            self.copy_stream = None
            free = self.cuda.call if not self.rank and self.ptr.value else None
            self._close_step("free", free, "cudaFree", self.ptr)
            self.ptr = ctypes.c_void_p()
            self.closed = True

    def layer(self, index: int) -> PeerLayer:
        self.sequence += 1
        return PeerLayer(self, index)


class PeerLayer:
    """One host handshake per layer. CUDA waits capture only the most recent *already recorded* event."""

    def __init__(self, ring: PeerRing, index: int):
        self.ring = ring
        self.layout = ring.layout[index]
        self.slot = index % len(ring.local)
        self.base = ring.ptr.value + self.slot * ring.stride
        self.key = str(ring.sequence)
        self.sent = False
        self.received = False
        self.copied = False
        self.released = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Even a failed interleave, before entering the gather, must wake the other host.
        missing = not self.sent or not self.received
        if not self.sent:
            self._send(b"error")
        if not self.received:
            self._receive()
        if exc is None and missing:
            raise RuntimeError("EP2 peer transfer was never issued")

    def _send(self, value):
        self.ring.store.set(f"{self.key}/{self.ring.rank}", value)
        self.sent = True

    def _receive(self):
        value = self.ring._receive(f"{self.key}/{1 - self.ring.rank}")
        self.received = True
        return value

    def _matches(self, local, into) -> bool:
        if local.keys() != self.layout.keys():
            return False
        for name, (offset, shape) in self.layout.items():
            shard = local[name]
            if (
                shard.device != self.ring.device
                or shard.dtype != torch.bfloat16
                or not shard.is_contiguous()
                or (2 * shard.shape[0], *shard.shape[1:]) != shape
                or not 0 <= offset <= self.ring.stride - 2 * shard.nbytes
            ):
                return False
            if not self.ring.rank:
                out = into.get(name) if into is not None else None
                if (
                    out is None
                    or out.data_ptr() != self.base + offset
                    or out.device != shard.device
                    or out.dtype != shard.dtype
                    or tuple(out.shape) != shape
                    or not out.is_contiguous()
                ):
                    return False
        return True

    def release(self, stream) -> None:
        """Record after the slot's previous reader, before assembling the disjoint local half."""
        self.ring.local[self.slot].record(stream)
        self.released = True

    def transfer(self, local, into) -> bool:
        """COLLECTIVE. Reach the same decision before any collective fallback. A started DMA must succeed."""
        ring, slot = self.ring, self.slot
        stream = torch.cuda.current_stream(ring.device)
        valid = self._matches(local, into)
        if not ring.rank:
            valid &= self.released
            self._send(b"free" if valid else b"fallback")
            reply = self._receive()
            if reply == b"done" and valid:
                self.copied = True
                return True
        else:
            reply = self._receive()
            if reply == b"free" and valid:
                copy = ring.copy_stream
                if copy != stream:
                    copy.wait_stream(stream)
                copy.wait_event(ring.remote[slot])
                for name, shard in local.items():
                    offset, _ = self.layout[name]
                    if copy != stream:
                        shard.record_stream(copy)
                    ring.cuda.copy(self.base + offset + shard.nbytes, shard, copy)
                ring.local[slot].record(copy)
                self.copied = True
                self._send(b"done")
                return True
            self._send(b"fallback")
        if reply == b"error":
            raise RuntimeError("EP2 peer failed before completing its wire transfer")
        return False
