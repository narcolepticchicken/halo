"""Exercise the unwrapped online client, including the receiver's strict packed-group boundaries."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from halo.models.moe.family_specs import GPT_OSS
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.staging import PackedChunkStager
from tests.common.weight_sync import StockModel, offline_client

_LAYERS = 7
_CONFIG = SimpleNamespace(num_local_experts=32, hidden_size=2880, intermediate_size=2880)
_SHAPES = {"gate_up_proj": (2, 4, 6), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4), "down_proj": (2, 3, 4)}
_LIMIT = 40  # The two biases total exactly 40 bytes. The receiver must include down_proj as well.


@pytest.mark.parametrize("receivers", [None, 2, 3, 4, 6, 8])
def test_negotiated_groups_and_sender_capacity(monkeypatch, receivers):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", raising=False)
    if receivers:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", str(receivers))
    client = offline_client(TrlVLLMClient, ep2_config=_CONFIG)
    monkeypatch.setattr(client, "_start_collective_rpc", lambda path, **kw: kw["json"]["init_info"])
    info = client.request_engine_join("localhost", 12345, 2, 1, None)
    assert info["packed_num_buffers"] == (receivers or 4)
    assert info["packed_buffer_size_bytes"] == 400 << 20
    shapes = [(32, 2880, 5760), (32, 5760), (32, 2880), (32, 2880, 2880)]
    banks = bank_prefix(
        [
            Bank(f"model.layers.{i}.mlp.experts.{key}", shape, torch.bfloat16)
            for i in range(24)
            for key, shape in zip(_SHAPES, shapes, strict=True)
        ]
    )
    client._bank_template = banks
    stream = client._new_expert_stream()
    assert stream.limit == info["packed_buffer_size_bytes"]
    assert stream.group_sizes == [1_061_683_200, 531_394_560] * 24
    assert stream.window_fits(2) and not stream.window_fits(3)
    assert sum(stream.capacities) == sum(ExpertStream(banks).capacities)
    half_gib = ExpertStream(banks, 512 << 20)
    assert len(half_gib.group_sizes) == 25 and half_gib.group_sizes[-1] < half_gib.limit


@pytest.mark.parametrize("experts", [8, 128])
def test_other_bank_sizes_keep_the_original_ring(monkeypatch, experts):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", raising=False)
    config = SimpleNamespace(num_local_experts=experts, hidden_size=2880, intermediate_size=2880)
    client = offline_client(TrlVLLMClient, ep2_config=config)
    monkeypatch.setattr(client, "_start_collective_rpc", lambda path, **kw: kw["json"]["init_info"])
    info = client.request_engine_join("localhost", 12345, 2, 1, None)
    assert info["packed_num_buffers"] == 3
    assert info["packed_buffer_size_bytes"] == 1 << 30


def test_refuse_incomplete_boundary_or_stale_dense_metadata():
    chunk = [("dense", torch.ones(1))]
    staged = PackedChunkStager(_LIMIT).stage(chunk)
    for size in (_LIMIT - 1, _LIMIT, _LIMIT + 1):
        stream = ExpertStream((Bank("bank", (size,), torch.uint8),), _LIMIT)
        if size <= _LIMIT:
            with pytest.raises(RuntimeError, match="inside an expert group"):
                stream.attach_tail(chunk, staged)
        else:
            with pytest.raises(RuntimeError, match="snapshots"):
                stream.attach_tail([("dense", torch.zeros(1))], staged)
        assert stream.declaration()["names"] == ["bank"]


class _Event:
    def __init__(self, **kwargs):
        self.checked = False

    def record(self, stream):
        self.stream = stream

    def query(self):
        self.checked = True
        return True

    def elapsed_time(self, end):
        return 1.0


class _Stream:
    def __init__(self):
        self.waits = []

    def record_event(self, event=None):
        event = event or _Event()
        event.record(self)
        return event

    def wait_event(self, event):
        self.waits.append(event)

    def wait_stream(self, stream):
        self.waits.append(stream)


def _layer(i, state):
    def gather(*, retain, destination=None, **kwargs):
        state.gathers.append(i)
        if not retain:
            return None
        params = {}
        for j, (key, shape) in enumerate(_SHAPES.items()):
            values = torch.full(shape, state.step * 50 + i * 4 + j, dtype=torch.bfloat16)
            if destination is not None:
                values = destination.views[key].copy_(values)
            params[f"experts.{key}"] = values
        if state.failure == "change" and i == 4:
            params["experts.down_proj"] = params["experts.down_proj"].flatten()
        return SimpleNamespace(finish=lambda: params)

    return SimpleNamespace(
        FAMILY=GPT_OSS,
        ep_config=SimpleNamespace(ep_size=2),
        expert_tp_size=1,
        expert_named_params=lambda: [],
        start_gather_expert_state_dict=gather,
    )


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_TIMING_LOG", "1")
    monkeypatch.delenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", raising=False)
    monkeypatch.delenv("HALO_WEIGHT_SYNC_CHUNK_MB", raising=False)
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    client = offline_client(TrlVLLMClient, ep2_config=_CONFIG)
    client._stager = PackedChunkStager(_LIMIT)
    client._sync_device = torch.device("cuda", 0)
    client._packed_streams = [_Stream(), _Stream()]
    client._group_instance = "one"
    p = SimpleNamespace(
        model=model, client=client, failure=None, step=0, events=[], wires=[], metadata=[], gathers=[], active=None
    )
    layers = {f"model.layers.{i}.mlp": _layer(i, p) for i in range(_LAYERS)}
    monkeypatch.setattr(weight_push, "named_ep_layers", lambda model: layers.items())
    monkeypatch.setattr(weight_push, "collective_side_stream", lambda: None)
    monkeypatch.setattr(type(client), "sync_device", property(lambda self: None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)

    @contextmanager
    def on_stream(stream):
        p.active = stream
        try:
            yield
        finally:
            p.active = None

    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    new_stream = client._new_expert_stream

    def cpu_stream():
        stream = new_stream()
        stream.device = torch.device("cpu")
        return stream

    def stage(chunk):
        p.staged = client._stager.stage(chunk)
        p.staged.ready = _Event()
        return p.staged

    def broadcast(wire):
        if p.step and len(p.wires) >= 2 * _LAYERS and p.failure == "send":
            raise RuntimeError("dense broadcast failed")
        p.wires.append((p.active, wire.clone()))
        p.events.append("send")

    def rpc(path, **kwargs):
        p.events.append(path)
        p.metadata.append(kwargs["json"]["update_info"])

        def wait(timeout):
            p.events.append("ack")
            if p.failure == "ack":
                raise RuntimeError("missing reply")

        return SimpleNamespace(error=None, wait=wait)

    def verdict(self, tag):
        p.events.append("verdict")
        if p.failure == "peer":
            raise RuntimeError("peer refused")
        reject(self, tag)

    reject = DeferredRankFailure.store_reject
    monkeypatch.setattr(DeferredRankFailure, "store_reject", verdict)
    client._transport = SimpleNamespace(
        device=torch.device("cpu"), aborted=False, broadcast=broadcast, abort=lambda: p.events.append("abort")
    )
    monkeypatch.setattr(client, "_new_expert_stream", cpu_stream)
    monkeypatch.setattr(client, "_stage_dense_chunk", stage)
    monkeypatch.setattr(client, "_start_collective_rpc", rpc)
    monkeypatch.setattr(client, "read_server_flags", lambda: SimpleNamespace(instance_id="one"))
    monkeypatch.setattr(client, "request", lambda method, path, **kwargs: p.events.append(path))

    def push(step):
        p.step = step
        for items in (p.events, p.wires, p.metadata, p.gathers):
            items.clear()
        for i, size in enumerate([20, 1, 50, 3]):
            tensor = torch.full((size,), -10 * step - i, dtype=torch.bfloat16)
            setattr(model, "weight" if i == 0 else f"dense_{i}", torch.nn.Parameter(tensor))
        timing = {}
        weight_push.sync_weights_to_client(model, client, True, True, timings=timing)
        return timing

    p.push = push
    assert push(0)["client_early_dense"] == 0
    assert len(client._bank_template) == 4 * _LAYERS
    return p


@pytest.mark.parametrize("ahead", [0, 1, 2])
def test_one_declaration_with_fresh_experts_and_dense_tail(pipeline, monkeypatch, ahead):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", str(ahead))
    p = pipeline
    for step in (1, 2):
        timing = p.push(step)
        assert timing["client_combined_update"] == 1
        assert timing["expert_direct_groups"] == 2 * _LAYERS
        assert timing["client_dense_groups"] == 3
        assert "expert_combined_ack_ms" in timing and "expert_ack_ms" not in timing
        assert p.gathers == list(range(_LAYERS))
        expected = [
            (f"model.layers.{i}.mlp.experts.{key}", torch.full(shape, 50 * step + i * 4 + j, dtype=torch.bfloat16))
            for i in range(_LAYERS)
            for j, (key, shape) in enumerate(_SHAPES.items())
        ] + list(p.model.named_parameters())
        assert p.metadata == [
            {
                "names": [name for name, _ in expected],
                "shapes": [list(value.shape) for _, value in expected],
                "dtype_names": ["bfloat16"] * len(expected),
            }
        ]
        # Independent receiver reconstruction, including the final group below the threshold.
        groups, pending = [], []
        for _, tensor in expected:
            pending.append(tensor.detach().flatten().view(torch.uint8))
            if sum(t.numel() for t in pending) > _LIMIT:
                groups.append(torch.cat(pending))
                pending = []
        groups.append(torch.cat(pending))
        sender = p.client._packed_streams[0]
        for (stream, wire), reference in zip(p.wires, groups, strict=True):
            assert stream is sender and torch.equal(wire, reference)
        assert p.staged.ready in sender.waits
        assert len(p.staged.readers) == 3 and all(ev.checked for ev in p.staged.readers)
        assert p.events == [
            "/pause",
            "/start_weight_update",
            "/update_weights",
            *(["send"] * len(groups)),
            "verdict",
            "ack",
            "/finish_weight_update",
            "/resume",
        ]


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("send", "dense broadcast failed"),
        ("change", "Changed expert declaration"),
        ("ack", "missing reply"),
        ("peer", "peer refused"),
    ],
)
def test_failed_combined_update_cannot_resume_or_replay(pipeline, failure, reason):
    p = pipeline
    p.failure = failure
    with pytest.raises(RuntimeError, match=reason):
        p.push(1)
    assert p.gathers == list(range(_LAYERS))
    assert len(p.metadata) == 1
    assert "abort" in p.events and "/finish_weight_update" not in p.events and "/resume" not in p.events
    assert p.client._paused and not p.client.can_replay_sync


def test_first_layer_must_fit_before_both_groups_can_be_held(pipeline, monkeypatch):
    client = pipeline.client
    client._experts = client._new_expert_stream()
    assert client._experts.group_sizes[:2] == [96, 88]
    monkeypatch.setattr(client, "_effective_chunk_budget", lambda: 128)
    assert not client.defer_first_expert_group(64)
    assert client._identity is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
