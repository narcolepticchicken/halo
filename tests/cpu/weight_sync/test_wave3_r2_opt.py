"""CPU coverage of EP2 wire reuse, session overlap and collective order during a push."""

import os
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime.collectives import GatherDestination
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout import weight_push
from halo.weight_sync import staging
from halo.weight_sync.clients import vllm
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.transport import packed_broadcast
from tests.common.weight_sync import StockModel, offline_client

_SHAPES = {"gate_up_proj": (2, 4, 6), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4), "down_proj": (2, 3, 4)}
_LAYERS = 7


def _banks(shapes=_SHAPES, layers=_LAYERS):
    return bank_prefix(
        [
            Bank(f"model.layers.{i}.mlp.experts.{key}", shape, torch.bfloat16)
            for i in range(layers)
            for key, shape in shapes.items()
        ]
    )


def _layer(i, events):
    def gather(*, retain, destination=None, **kwargs):
        events.append(f"gather-{i}")
        if not retain:
            assert destination is None
            return None
        assert destination is not None
        for j, key in enumerate(_SHAPES):
            destination.views[key].fill_(4 * i + j)
        return SimpleNamespace(finish=lambda: {f"experts.{k}": destination.views[k] for k in _SHAPES})

    return SimpleNamespace(
        FAMILY=GPT_OSS,
        ep_config=SimpleNamespace(ep_size=2),
        expert_tp_size=1,
        expert_named_params=lambda: [],
        start_gather_expert_state_dict=gather,
    )


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", raising=False)
    monkeypatch.setenv("HALO_WEIGHT_SYNC_TIMING_LOG", "1")
    events, wires, names = [], [], []
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.weight.data.fill_(127.25)
    layers = {f"model.layers.{i}.mlp": _layer(i, events) for i in range(_LAYERS)}
    monkeypatch.setattr(weight_push, "named_ep_layers", lambda model: layers.items())
    monkeypatch.setattr(weight_push, "collective_side_stream", lambda: None)
    client = offline_client(vllm.VLLMWeightSyncClient)
    client._bank_template = _banks()
    client._sync_device = torch.device("cuda", 0)
    client._transport = SimpleNamespace(aborted=False, abort=lambda: events.append("abort"))
    client._packed_streams = [None]
    client._group_instance = "initial"
    monkeypatch.setattr(type(client), "sync_device", property(lambda self: None))
    monkeypatch.setattr(client, "prepare_chunk_send", lambda chunk: None)
    stream = ExpertStream(client._bank_template, limit=144)
    stream.device = torch.device("cpu")
    monkeypatch.setattr(client, "_new_expert_stream", lambda: stream)

    def flags():
        events.append("identity")
        return SimpleNamespace(instance_id="initial")

    def rpc(path, **kwargs):
        assert path == "/update_weights"
        names.append(kwargs["json"]["update_info"]["names"])
        kind = "expert" if len(names) == 1 else "dense"
        events.append(f"declare-{kind}")
        return SimpleNamespace(error=None, wait=lambda timeout: events.append(f"ack-{kind}"))

    def queue(wire, group, send_stream):
        events.append("queue")
        wires.append(wire.clone())
        stream.sent = stream.index
        stream.queued += 1
        stream._turn = (stream._turn + 1) % len(stream.slots)

    def stage(chunk):
        events.append("stage")
        return client._stager.stage(chunk)

    def send(staged):
        events.append("send-dense")
        wires.extend(t.clone() for t in staged.wire)

    monkeypatch.setattr(client, "read_server_flags", flags)
    monkeypatch.setattr(client, "request", lambda method, path, **kwargs: events.append(path))
    monkeypatch.setattr(client, "_start_collective_rpc", rpc)
    monkeypatch.setattr(client, "_stage_dense_chunk", stage)
    monkeypatch.setattr(client, "send_staged", send)
    monkeypatch.setattr(stream, "queue", queue)
    return SimpleNamespace(model=model, client=client, stream=stream, events=events, wires=wires, names=names)


@pytest.mark.parametrize("ahead", [None, 0, 1, 2])
def test_overlap_preserves_wire_bytes_and_ack_order(pipeline, monkeypatch, ahead):
    p = pipeline
    if ahead is not None:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", str(ahead))
    paused, staged = Event(), Event()
    stage = p.client._stage_dense_chunk

    def request(method, path, **kwargs):
        p.events.append(path)
        if path == "/pause":
            paused.set()
            assert staged.wait(5)

    def prepare(chunk):
        assert paused.wait(5)
        result = stage(chunk)
        staged.set()
        return result

    monkeypatch.setattr(p.client, "request", request)
    monkeypatch.setattr(p.client, "_stage_dense_chunk", prepare)
    timings = {}
    weight_push.sync_weights_to_client(p.model, p.client, True, True, timings=timings)
    assert timings["client_early_dense"] == 1
    assert timings["client_open_wait_ms"] >= 0
    assert p.names == [[bank.name for bank in _banks()], ["weight"]]
    assert p.stream.direct_groups == _LAYERS and p.stream.copied_groups == 0
    assert len(p.wires) == _LAYERS + 1
    for i, actual in enumerate(p.wires[:-1]):
        reference = torch.cat(
            [
                torch.full(shape, 4 * i + j, dtype=torch.bfloat16).view(-1).view(torch.uint8)
                for j, shape in enumerate(_SHAPES.values())
            ]
        )
        assert torch.equal(actual, reference)
    assert torch.equal(p.wires[-1], p.model.weight.detach().view(torch.uint8))
    assert [e for e in p.events if not e.startswith("gather-")] == [
        "identity",
        "/pause",
        "stage",
        "/start_weight_update",
        "declare-expert",
        *(["queue"] * _LAYERS),
        "ack-expert",
        "declare-dense",
        "send-dense",
        "ack-dense",
        "/finish_weight_update",
        "/resume",
    ]
    issued = [e for e in p.events[: p.events.index("stage")] if e.startswith("gather-")]
    assert len(issued) == 1 + (2 if ahead is None else ahead)


@pytest.mark.parametrize("failure", ["restart", "snapshot", "pause", "stage", "queue"])
def test_failed_push_still_gathers_all_layers_and_refuses_partial_resume(pipeline, monkeypatch, failure):
    p = pipeline

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    if failure == "restart":
        p.client._group_instance = "stale"
    elif failure == "snapshot":
        monkeypatch.setattr(p.client, "complete_snapshots", fail)
    elif failure == "pause":
        monkeypatch.setattr(p.client, "_quiesce", fail)
    elif failure == "stage":
        monkeypatch.setattr(p.client, "_stage_dense_chunk", fail)
    else:
        monkeypatch.setattr(p.stream, "queue", fail)
    with pytest.raises(RuntimeError, match="restarted" if failure == "restart" else "injected failure"):
        weight_push.sync_weights_to_client(p.model, p.client, True, True)
    assert [e for e in p.events if e.startswith("gather-")] == [f"gather-{i}" for i in range(_LAYERS)]
    assert not p.wires and "declare-dense" not in p.events
    assert p.client._opening is None and p.client._identity is None and not p.client._dense_tail
    if failure == "queue":
        assert "abort" in p.events and "/resume" not in p.events and not p.client.can_replay_sync
    else:
        assert not p.names and p.client.can_replay_sync
        if failure in ("restart", "snapshot"):
            assert "/pause" not in p.events
        if failure == "stage":
            assert p.events[-2:] == ["/finish_weight_update", "/resume"]


def test_peer_follows_sender_schedule_without_a_client(pipeline, monkeypatch):
    def decide(values):
        assert values == [1, 0]
        return [2, 1]

    monkeypatch.setattr(weight_push, "rank_max", decide)
    monkeypatch.setattr(weight_push, "_send_dense_weights", lambda *args, **kwargs: pipeline.events.append("dense"))
    weight_push.sync_weights_to_client(pipeline.model, None, False, True)
    expected = [f"gather-{i}" for i in range(_LAYERS)]
    expected.insert(3, "dense")
    assert pipeline.events == expected


def test_release_geometry_and_oversize_tail(pipeline):
    shapes = {
        "gate_up_proj": (32, 2880, 5760),
        "gate_up_proj_bias": (32, 5760),
        "down_proj_bias": (32, 2880),
        "down_proj": (32, 2880, 2880),
    }
    stream = ExpertStream(_banks(shapes, layers=24))
    assert stream.group_last == list(range(3, 96, 4))
    assert stream.window_fits(2) and not stream.window_fits(3)
    old_order = ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias")
    split = ExpertStream(_banks({key: shapes[key] for key in old_order}, layers=24))
    assert len(split.group_last) == 25 and split.window_fits(1) and not split.window_fits(2)
    client = pipeline.client
    client.begin_expert_wire()
    assert not client.defer_first_expert_group(client._effective_chunk_budget() + 1)
    assert not client.defer_first_expert_group(0)
    client._experts = split
    assert not client.defer_first_expert_group(32)
    assert client._identity is None


@pytest.mark.parametrize("count", [2, 3, 4])
def test_receiver_geometry_does_not_change_strict_crossing_or_sender_count(monkeypatch, count):
    client = offline_client(vllm.VLLMWeightSyncClient)
    monkeypatch.setattr(client, "_start_collective_rpc", lambda path, **kwargs: kwargs["json"]["init_info"])
    monkeypatch.setenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", str(count))
    params = client.request_engine_join("localhost", 16001, 2, 1, None)
    assert params["packed_num_buffers"] == count
    assert params["packed_buffer_size_bytes"] == 2**30
    assert packed_broadcast.PACKED_NUM_BUFFERS == 2
    monkeypatch.setenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", "5")
    with pytest.raises(ValueError, match="RECV_BUFFERS"):
        client.request_engine_join("localhost", 16001, 2, 1, None)


def test_sender_waits_for_direct_snapshot_and_records_reader_after_broadcast(pipeline, monkeypatch):
    stream = pipeline.stream
    target = stream.wire_target(0)
    chunk = [(bank.name, target.views[bank.name.split(".")[-1]]) for bank in stream.banks[:4]]
    ready, reader = object(), object()
    stream.index = 4
    events = []
    send = SimpleNamespace(wait_event=events.append, record_event=lambda: reader)
    group = SimpleNamespace(broadcast=lambda wire: events.append("broadcast"))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: events.append("held"))
    wire = stream.pack(chunk, group, ready=ready)
    ExpertStream.queue(stream, wire, group, send)
    assert events == [ready, "held", "broadcast"]
    assert stream.wire_target(3).after == (reader,)


def test_gather_waits_for_inputs_and_reader_before_starting_timer(monkeypatch):
    events = []
    side = SimpleNamespace(wait_event=events.append)
    layer = _layer(0, events)
    layer._base_expert_named_params = lambda: []
    layer.gather_expert_tensors = lambda *args, **kwargs: events.append("gather") or {}
    destination = GatherDestination({}, after=("reader",), producer_ready="optimizer")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: side)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **kwargs: SimpleNamespace(record=lambda *args: events.append("record"))
    )
    EPGatherMixin.start_gather_expert_state_dict(layer, stream=side, destination=destination, timed=True)
    assert events == ["optimizer", "reader", "record", "gather", "record"]


def test_rank_local_dense_reconstruction_error_is_deferred(monkeypatch):
    bucket = [("a", torch.ones(2), (2,), 2), ("b", torch.ones(1), (1,), 1)]
    guard = DeferredRankFailure("dense test")
    original = torch.cat

    def concatenate(parts, **kwargs):
        if parts[0].numel() == parts[1].numel():
            raise RuntimeError("reconstruction failed")
        return original(parts, **kwargs)

    monkeypatch.setattr(torch, "cat", concatenate)
    monkeypatch.setattr(weight_push.dist, "all_gather_into_tensor", lambda recv, src, **kw: recv.copy_(src.repeat(2)))
    weight_push._flush_dense_bucket(bucket, (None, 2, torch.float32, "cpu"), object(), guard)
    assert not bucket
    with pytest.raises(RuntimeError, match="reconstruction failed"):
        guard.reject()


def test_startup_deadline_aborts_without_competing_close(pipeline):
    def timeout(*, timeout):
        raise TimeoutError("unconfirmed open")

    client = pipeline.client
    client._opening = SimpleNamespace(wait=timeout, error=None)
    with pytest.raises(TimeoutError, match="unconfirmed open"):
        client._join_open()
    client.abort_weight_update()
    assert pipeline.events == ["abort"]
    assert not client.can_replay_sync and client._opening is None


def test_cached_dense_indices_never_retain_resharded_weights():
    model = torch.nn.Module()
    model.mlp = torch.nn.Linear(2, 2)
    layers = {"mlp": SimpleNamespace(expert_named_params=lambda: [("weight", model.mlp.weight)])}
    assert list(weight_push._dense_params(model, layers)) == [("mlp.bias", model.mlp.bias)]
    model.mlp.bias = torch.nn.Parameter(torch.zeros(2))
    assert list(weight_push._dense_params(model, layers))[0][1] is model.mlp.bias
    model.mlp.extra = torch.nn.Parameter(torch.ones(3))
    assert [name for name, _ in weight_push._dense_params(model, layers)] == ["mlp.bias", "mlp.extra"]
    layers["mlp"].expert_named_params = lambda: [("bias", model.mlp.bias)]
    assert [name for name, _ in weight_push._dense_params(model, layers)] == ["mlp.weight", "mlp.extra"]


def test_cuda_singleton_reuses_snapshot_while_following_group_is_packed(monkeypatch):
    # Use real CPU byte views to exercise the CUDA staging branch with stream operations recorded.
    class Snapshot:
        device = torch.device("cuda")

    snapshots = [torch.arange(n, dtype=torch.uint8) for n in (9, 5, 6)]
    planned = packed_broadcast.plan_packed_groups(snapshots, 8)
    inputs = [Snapshot() for _ in snapshots]
    caller = object()
    waits = []
    pack = SimpleNamespace(wait_stream=waits.append, wait_event=waits.append)
    monkeypatch.setattr(staging, "plan_packed_groups", lambda tensors, limit: planned)
    monkeypatch.setattr(staging, "hold_for_stream", lambda tensor, stream: None)
    monkeypatch.setattr(staging, "_record_ready", lambda stream: None)
    monkeypatch.setattr(staging, "_on", lambda stream: nullcontext())
    monkeypatch.setattr(staging, "allocate_send_buffer", lambda n, device, **kw: torch.empty(n, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: pack)
    stager = staging.PackedChunkStager(8)
    staged = stager._stage(inputs, [])
    assert waits == [caller] and stager.staged_bytes == 11
    assert staged.wire[0].data_ptr() == snapshots[0].data_ptr()
    assert torch.equal(staged.wire[1], torch.cat(snapshots[1:]))


@pytest.mark.parametrize("world,initial,expected", [("2", "1", "8"), ("2", "4", "4"), ("8", "1", "1")])
def test_trainer_sets_queue_count_before_heavy_imports(monkeypatch, world, initial, expected):
    class StopAtDatasets:
        def __getattr__(self, name):
            raise RuntimeError("reached datasets import")

    monkeypatch.setenv("WORLD_SIZE", world)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", initial)
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "0")
    monkeypatch.delenv("NCCL_LAUNCH_ORDER_IMPLICIT")
    monkeypatch.setitem(sys.modules, "datasets", StopAtDatasets())
    script = Path(__file__).resolve().parents[3] / "scripts/training/grpo/online.py"
    with pytest.raises(RuntimeError, match="reached datasets import"):
        runpy.run_path(str(script), run_name="__main__")
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == expected
    assert os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") == ("1" if world == "2" else None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
