"""EP2 IPC setup, host event generations, exact wire placement and collective fallback."""

import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.runtime import peer_dma
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync import expert_stream
from halo.weight_sync.expert_stream import ExpertStream
from halo.weight_sync.staging import PackedChunkStager
from tests.common.ep_stubs import bare_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.weight_sync import offline_client
from tests.cpu.weight_sync import test_wave3_r6_opt as r6


class _Event:
    def __init__(self, *, interprocess):
        assert interprocess
        self.generation = 0
        self.waited = 0

    def record(self, stream):
        assert self.waited == self.generation
        self.generation += 1

    def ipc_handle(self):
        return id(self).to_bytes(8)


class _Stream:
    def wait_event(self, event):
        assert event.generation == event.waited + 1
        event.waited += 1


@pytest.fixture
def pair(monkeypatch):
    """Two independently scheduled hosts sharing a real c10d store and a byte-addressed CPU slab."""
    host = threading.local()
    store = dist.HashStore()
    store.set_timeout(datetime.timedelta(seconds=5))
    state = SimpleNamespace(trace=[], fail=None, events={}, streams=[_Stream(), _Stream()], store=store)

    class Runtime:
        def call(self, name, *args):
            state.trace.append(name)
            if name == state.fail:
                raise RuntimeError(f"failed {name}")
            if name == "cudaMalloc":
                state.slab = torch.full((args[1],), 255, dtype=torch.uint8)
                args[0]._obj.value = state.slab.data_ptr()
            elif name == "cudaIpcGetMemHandle":
                args[0]._obj.reserved[63] = 71
            elif name == "cudaIpcOpenMemHandle":
                assert args[1].reserved[63] == 71 and args[2] == 1
                # IPC preserves offsets, but the two processes can map the slab at different addresses.
                state.mapped = state.slab.data_ptr() + (1 << 38)
                args[0]._obj.value = state.mapped
            elif name == "cudaIpcCloseMemHandle":
                assert args[0].value == state.mapped
            elif name == "cudaFree":
                assert args[0].value == state.slab.data_ptr()

        def copy(self, dst, src, stream):
            assert stream is state.streams[1]
            start = dst - state.mapped
            assert 0 <= start <= state.slab.nbytes - src.nbytes
            state.trace.append("copy")
            if state.fail == "second_copy" and state.trace.count("copy") == 2:
                raise RuntimeError("failed after first bank")
            state.slab[start : start + src.nbytes].copy_(src.flatten().view(torch.uint8))

    class Event(_Event):
        def ipc_handle(self):
            handle = super().ipc_handle()
            state.events[handle] = self
            return handle

        @classmethod
        def from_ipc_handle(cls, device, handle):
            if state.fail == "event" and host.rank == 1:
                raise RuntimeError("event import failed")
            return state.events[handle]

    as_tensor = torch.as_tensor

    def wrap(owner, device=None):
        if isinstance(owner, torch.Tensor):
            return as_tensor(owner, device=device)
        assert owner.__cuda_array_interface__["data"] == (state.slab.data_ptr(), False)
        return state.slab

    monkeypatch.setattr(peer_dma, "_Cuda", Runtime)
    monkeypatch.setattr(dist, "get_rank", lambda: host.rank)
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: host.rank)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: state.streams[host.rank])
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda d: SimpleNamespace(uuid=str(getattr(d, "index", d)))
    )
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda d, p: not (host.rank and state.fail == "p2p"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (1 << 30, 1 << 30))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: state.trace.append("sync"))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: state.streams[host.rank])
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch, "as_tensor", wrap)

    def both(fn):
        def run(rank):
            host.rank = rank
            return fn(rank)

        with ThreadPoolExecutor(max_workers=2) as executor:
            return list(executor.map(run, (0, 1)))

    state.both = both
    state.wire = ExpertStream(r6._BANKS, r6._LIMIT, slots=3)
    state.connect = lambda: both(
        lambda rank: peer_dma.PeerRing.connect(
            3, max(state.wire.group_sizes), state.wire.peer_layout() if not rank else []
        )
    )
    return state


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("p2p", []),
        ("cudaMalloc", ["cudaMalloc"]),
        ("cudaIpcGetMemHandle", ["cudaMalloc", "cudaIpcGetMemHandle", "cudaFree"]),
        ("cudaIpcOpenMemHandle", ["cudaMalloc", "cudaIpcGetMemHandle", "cudaIpcOpenMemHandle", "cudaFree"]),
        ("event", ["cudaMalloc", "cudaIpcGetMemHandle", "cudaIpcOpenMemHandle", "cudaIpcCloseMemHandle", "cudaFree"]),
    ],
)
def test_one_sided_setup_failure_falls_back_on_both_hosts(pair, failure, expected):
    pair.fail = failure
    assert pair.connect() == [None, None]
    assert pair.trace == expected


def test_fresh_shards_exact_offsets_and_generation_fences_across_wraps(pair, monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    rings = pair.connect()
    for ring in rings:
        ring.device = torch.device("cpu")
    wire = pair.wire
    wire.device = torch.device("cpu")
    wire.bind_peer_slots(rings[0])
    for step in range(2):
        for index in range(8):
            slot = index % 3
            dest = wire.wire_target(index)
            expected = {}
            for i, (name, shape) in enumerate(r6._SHAPES.items()):
                full = torch.arange(torch.Size(shape).numel(), dtype=torch.int16).view(shape)
                full.add_(1000 * step + 100 * index + i)
                full.view(-1)[0] = -32768
                full[1].view(-1)[0] = 0x7FC1
                expected[name] = full.view(torch.bfloat16)

            def gather(rank):
                local = {key: value[rank : rank + 1] for key, value in expected.items()}
                layer = bare_ep_layer(
                    EPGptOssMoELayer,
                    gate_proj_gmm=local["gate_up_proj"][..., ::2].contiguous(),
                    up_proj_gmm=local["gate_up_proj"][..., 1::2].contiguous(),
                    gate_proj_gmm_bias=local["gate_up_proj_bias"][..., ::2].contiguous(),
                    up_proj_gmm_bias=local["gate_up_proj_bias"][..., 1::2].contiguous(),
                    down_proj=local["down_proj"],
                    down_proj_bias=local["down_proj_bias"],
                )
                layer.ep_config = SimpleNamespace(ep_size=2, process_group=None, dispatch_ep_group=None)
                with rings[rank].layer(index) as peer:
                    pending = layer.start_gather_expert_state_dict(
                        dst=0, retain=not rank, destination=None if rank else dest, peer=peer, merge_lora=True
                    )
                    assert peer.copied
                    result = pending.finish()
                    if rank:
                        assert result == {}
                    else:
                        for name, view in dest.views.items():
                            assert result[f"experts.{name}"].data_ptr() == view.data_ptr()

            pair.both(gather)
            reference = torch.cat([t.flatten().view(torch.uint8) for t in expected.values()])
            assert torch.equal(wire.slots[slot], reference)
            wire.queued += 1
        wire.slots.clear()
        wire = ExpertStream(r6._BANKS, r6._LIMIT)
        wire.device = torch.device("cpu")
        wire.bind_peer_slots(rings[0])
    assert len(pair.events) == 6
    assert pair.trace.count("cudaIpcGetMemHandle") == pair.trace.count("cudaIpcOpenMemHandle") == 1
    assert pair.trace.count("copy") == 64
    assert pair.store.num_keys() == 2  # The two namespace counters only.
    pair.both(lambda rank: rings[rank].close())
    pair.both(lambda rank: rings[rank].close())
    assert pair.trace[-4:] == ["sync", "sync", "cudaIpcCloseMemHandle", "cudaFree"]


def test_bad_or_absent_destination_and_unreleased_slot_never_start_dma(pair):
    rings = pair.connect()
    for ring in rings:
        ring.device = torch.device("cpu")
    pair.wire.bind_peer_slots(rings[0])
    views = pair.wire.wire_target(0, torch.device("cpu")).views
    for target, release in [(None, False), (dict(views, down_proj=views["down_proj"].clone()), True), (views, False)]:

        def exchange(rank):
            with rings[rank].layer(0) as layer:
                if not rank and release:
                    layer.release(pair.streams[0])
                return layer.transfer({k: v[:1].clone() for k, v in views.items()}, target if not rank else None)

        assert pair.both(exchange) == [False, False]
    assert "copy" not in pair.trace
    pair.both(lambda rank: rings[rank].close())


def test_failed_peer_unmap_keeps_owner_alive_until_retry(pair):
    rings = pair.connect()
    pair.fail = "cudaIpcCloseMemHandle"

    def close(rank):
        with pytest.raises(RuntimeError, match="Cannot unmap"):
            rings[rank].close()

    pair.both(close)
    assert "cudaFree" not in pair.trace
    pair.fail = None
    pair.both(lambda rank: rings[rank].close())
    assert pair.trace[-2:] == ["cudaIpcCloseMemHandle", "cudaFree"]


@pytest.mark.parametrize("failure", ["owner", "second_copy"])
def test_aborted_layer_wakes_both_hosts_and_never_retries_a_partial_copy(pair, failure):
    rings = pair.connect()
    for ring in rings:
        ring.device = torch.device("cpu")
    pair.wire.bind_peer_slots(rings[0])
    views = pair.wire.wire_target(0, torch.device("cpu")).views
    pair.fail = failure

    def exchange(rank):
        with pytest.raises(RuntimeError, match="failed"):
            with rings[rank].layer(0) as layer:
                if not rank:
                    if failure == "owner":
                        raise RuntimeError("interleave failed")
                    layer.release(pair.streams[0])
                layer.transfer({k: v[:1].clone() for k, v in views.items()}, views if not rank else None)

    pair.both(exchange)
    assert pair.trace.count("copy") == (0 if failure == "owner" else 2)
    pair.both(lambda rank: rings[rank].close())
    assert pair.store.num_keys() == 2


def test_startup_counts_only_ready_gathers_before_declaration():
    wire = ExpertStream(r6._BANKS, r6._LIMIT)
    wire.timed = True
    wire.record_peer_layer(SimpleNamespace(query=lambda: True))
    wire.record_peer_layer(SimpleNamespace(query=lambda: False))
    wire.measure_prefill()
    wire.call = object()
    wire.record_peer_layer(SimpleNamespace(query=lambda: True))
    assert wire.stats == {"peer_layers": 3, "prefill_issued": 2, "prefill_ready": 1}


def test_persistent_ring_reserves_the_observed_training_peak(monkeypatch):
    client = offline_client(TrlVLLMClient, whole_layer_ep2=True)
    client.sync_device = torch.device("cuda", 0)
    client._stager = PackedChunkStager(r6._LIMIT)
    client._bank_template = r6._BANKS
    client._transport = SimpleNamespace(device=client.sync_device, aborted=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (30 << 30, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 50 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 49 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: (80 << 30) - 9 * r6._LAYER_BYTES + 1)
    stream = client._new_expert_stream()
    assert stream.peer_capacity == 8 and len(stream.slots) == 6
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 80 << 30)
    assert client._new_expert_stream().peer_capacity == 0
    client.close_http_session()


def test_matching_pushes_borrow_a_single_slab_and_device_change_refreshes(monkeypatch):
    current = [0]
    allocations = []
    group = object()

    def connect(count, stride, layout):
        slab = torch.empty(count * stride, dtype=torch.uint8)
        ring = SimpleNamespace(
            device=torch.device("cuda", current[0]), slots=list(slab.split(stride)), local=[None] * count, closed=False
        )
        ring.close = lambda: setattr(ring, "closed", True)
        allocations.append(ring)
        return ring

    def new_wire():
        wire = ExpertStream(r6._BANKS, r6._LIMIT, layer_budget=1024, wire_budget=32 * r6._LAYER_BYTES, max_slots=6)
        wire.device = torch.device("cuda", current[0])
        wire.online_depth = 3
        return wire

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(peer_dma.PeerRing, "connect", connect)
    try:
        for step in range(3):
            wire = new_wire()
            if step == 1:
                wire.peer_capacity = 0  # CUDA now counts the persistent allocation as used.
            proposal = expert_stream.peer_proposal(wire, group)
            assert proposal == [16, int(step != 1)]
            ring = expert_stream.agree_peer_ring(wire, group, *proposal)
            assert len(wire.slots) == 16 and wire.window_fits(15)
            assert wire.slots[0] is ring.slots[0]
            wire.slots.clear()
            if step == 1:
                assert len(allocations) == 1
                current[0] = 1
        assert len(allocations) == 2 and allocations[0].closed
    finally:
        expert_stream.release_peer_ring()
    assert allocations[-1].closed


def test_peer_window_issues_sixteen_fresh_layers_while_pause_is_pending(monkeypatch):
    issued = []
    sender = r6._Sender(issued, release_at=16)
    model = r6._model(issued, sender)
    wire = sender._new_expert_stream()
    ring = SimpleNamespace(slots=[torch.empty(r6._LAYER_BYTES, dtype=torch.uint8) for _ in range(16)])
    wire.bind_peer_slots(ring)
    monkeypatch.setattr(sender, "_new_expert_stream", lambda: wire)
    from_wire = []
    target = wire.wire_target

    def capture(index):
        destination = target(index)
        from_wire.append(destination is not None)
        return destination

    monkeypatch.setattr(wire, "wire_target", capture)
    sync_weights_to_client(model, sender, True, True)
    assert sender.joins == [(16, False)]
    assert sender.declared_at == 16
    assert from_wire == [True] * r6._LAYERS
    assert len(sender.wires) == r6._LAYERS + 1
    for index, buf in enumerate(sender.wires[:-1]):
        expected = torch.cat(
            [
                torch.full(shape, 4 * index + j, dtype=torch.bfloat16).flatten()
                for j, shape in enumerate(r6._SHAPES.values())
            ]
        )
        assert torch.equal(buf.view(torch.bfloat16), expected)


def _gloo_worker(rank):
    layer = bare_ep_layer(
        EPGptOssMoELayer,
        gate_proj_gmm=torch.full((1, 4, 3), rank + 1.0, dtype=torch.bfloat16),
        up_proj_gmm=torch.full((1, 4, 3), rank + 3.0, dtype=torch.bfloat16),
        down_proj=torch.full((1, 3, 4), rank + 5.0, dtype=torch.bfloat16),
    )
    layer.ep_config = SimpleNamespace(ep_size=2, process_group=None, dispatch_ep_group=None)
    layer._expert_lora_attrs = frozenset({"down_proj"})
    layer.down_proj_lora_A = torch.ones(1, 3, 1)
    layer.down_proj_lora_B = torch.full((1, 1, 4), rank + 1.0)
    layer.expert_lora_scaling = 0.5
    empty = torch.empty
    failed = False

    def allocate(shape, *args, **kwargs):
        nonlocal failed
        if not rank and not failed and shape == (2, 4, 6):
            failed = True
            raise torch.cuda.OutOfMemoryError("no wire destination")
        return empty(shape, *args, **kwargs)

    with patch.object(torch, "empty", allocate):
        if not rank:
            with pytest.raises(torch.cuda.OutOfMemoryError, match="no wire destination"):
                layer.gather_expert_state_dict(dst=0)
        else:
            assert layer.gather_expert_state_dict(dst=0, retain=False) == {}
    # The receiver drained the failed bank. A new push must still pair every shard correctly.
    result = layer.gather_expert_state_dict(dst=0, retain=not rank, merge_lora=True)
    if not rank:
        assert result["experts.gate_up_proj"][:, 0].tolist() == [[1, 3] * 3, [2, 4] * 3]
        assert result["experts.down_proj"][:, 0, 0].tolist() == [5.5, 7]
    assert torch.all(layer.down_proj == rank + 5.0)


def test_gloo_oom_drain_then_full_lora_push():
    run_gloo_ranks(_gloo_worker, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
