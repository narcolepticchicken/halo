"""Online EP2 full-layer packing and HTTP startup under a learned weight push."""

from contextlib import nullcontext
from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.weight_sync.clients import vllm
from halo.weight_sync.expert_stream import Bank, bank_prefix
from halo.weight_sync.staging import PackedChunkStager
from tests.common.ep_stubs import ReadyGather, bare_ep_layer
from tests.common.weight_sync import StockModel, offline_client

_LAYERS = 7
_SHAPES = {"gate_up_proj": (2, 4, 6), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4), "down_proj": (2, 3, 4)}
_OPEN = ["/pause", "/start_weight_update"]
_CLOSE = ["/finish_weight_update", "/resume"]


@pytest.fixture
def client(monkeypatch):
    for knob in ("CHUNK_MB", "GATHER_AHEAD", "RECV_BUFFERS"):
        monkeypatch.delenv(f"HALO_WEIGHT_SYNC_{knob}", raising=False)
    sender = offline_client(TrlVLLMClient, whole_layer_ep2=True)
    sender.sync_device = torch.device("cuda", 0)
    return sender


@pytest.mark.parametrize("receivers", [None, 6])
def test_online_group_is_one_complete_layer(client, monkeypatch, receivers):
    if receivers:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_RECV_BUFFERS", str(receivers))
    monkeypatch.setattr(client, "_start_collective_rpc", lambda path, **kw: kw["json"]["init_info"])
    info = client.request_engine_join("localhost", 12345, 2, 1, None)
    assert info["packed_num_buffers"] == (receivers or 3)
    assert info["packed_buffer_size_bytes"] == 1 << 30
    shapes = [(32, 2880, 5760), (32, 5760), (32, 2880), (32, 2880, 2880)]
    client._bank_template = bank_prefix(
        [
            Bank(f"model.layers.{i}.mlp.experts.{key}", shape, torch.bfloat16)
            for i in range(24)
            for key, shape in zip(_SHAPES, shapes, strict=True)
        ]
    )
    stream = client.begin_expert_wire()
    assert stream.limit == info["packed_buffer_size_bytes"]
    assert stream.group_sizes == [1_593_077_760] * 24
    assert stream.group_last == list(range(3, 96, 4))
    assert stream.window_fits(3) and not stream.window_fits(4)
    assert sum(stream.capacities) <= 6 << 30
    client.abort_weight_update()
    monkeypatch.setattr(client, "_effective_chunk_budget", lambda: 5 << 30)
    smaller = client.begin_expert_wire()
    assert smaller.window_fits(2) and not smaller.window_fits(3)


@pytest.fixture
def replay(client, monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_TIMING_LOG", "1")
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    state = SimpleNamespace(step=0, failure=None, gathers=[], calls=[], metadata=[], wires=[], model=model)

    def gather(i, *, retain, destination=None, **kwargs):
        state.gathers.append(i)
        if not retain:
            return None
        params = {}
        for j, (key, shape) in enumerate(_SHAPES.items()):
            out = destination.views[key] if destination else torch.empty(shape, dtype=torch.bfloat16)
            params[f"experts.{key}"] = out.fill_(50 * state.step + 4 * i + j)
        if state.failure == "change" and i == 4:
            params["experts.down_proj"] = params["experts.down_proj"].flatten()
        return ReadyGather(params)

    model.layers = nn.ModuleList(nn.Module() for _ in range(_LAYERS))
    for i, layer in enumerate(model.layers):
        layer.mlp = bare_ep_layer(EPGptOssMoELayer)
        layer.mlp.ep_config.ep_size = 2
        layer.mlp.start_gather_expert_state_dict = partial(gather, i)
    monkeypatch.setattr(weight_push, "collective_side_stream", lambda: None)
    monkeypatch.setattr(type(client), "sync_device", property(lambda self: None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: Mock(query=lambda: True, elapsed_time=lambda end: 1.0))
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    # The gate and both biases equal 136 bytes. Only the final down bank crosses the threshold.
    client._stager = PackedChunkStager(136)
    client._packed_streams = [Mock(record_event=lambda event=None: event or torch.cuda.Event()) for _ in range(2)]
    client._group_instance = "one"
    client._transport = SimpleNamespace(
        device=torch.device("cpu"),
        aborted=False,
        broadcast=lambda wire: state.wires.append(wire.clone()),
        abort=lambda: state.calls.append("abort"),
    )
    new_stream = client._new_expert_stream

    def cpu_stream():
        stream = new_stream()
        stream.device = torch.device("cpu")
        return stream

    def declare(path, **kwargs):
        state.calls.append(path)
        state.metadata.append(kwargs["json"]["update_info"])
        return SimpleNamespace(error=None, wait=lambda timeout: state.calls.append("ack"))

    def push(step):
        for items in (state.gathers, state.calls, state.metadata, state.wires):
            items.clear()
        state.step = step
        model.weight = nn.Parameter(torch.full((step + 1,), -step, dtype=torch.bfloat16))
        timing = {}
        weight_push.sync_weights_to_client(model, client, True, True, timings=timing)
        return timing

    monkeypatch.setattr(client, "_new_expert_stream", cpu_stream)
    monkeypatch.setattr(client, "_stage_dense_chunk", client._stager.stage)
    monkeypatch.setattr(client, "_start_collective_rpc", declare)
    monkeypatch.setattr(client, "read_server_flags", lambda: SimpleNamespace(instance_id="one"))
    monkeypatch.setattr(client, "request", lambda method, path, **kwargs: state.calls.append(path))
    state.push = push
    assert not push(0).get("client_early_open")
    return state


def test_startup_overlaps_reshard_but_declaration_waits_for_fresh_snapshots(client, replay, monkeypatch):
    pause, staged = Event(), Event()

    def request(method, path, **kwargs):
        replay.calls.append(path)
        if path == "/pause":
            assert kwargs["params"] == {"mode": "keep"}
            pause.set()
            assert staged.wait(5)

    def reshard(model):
        assert pause.wait(5)
        model.weight = nn.Parameter(torch.full((replay.step + 3,), -replay.step - 5, dtype=torch.bfloat16))

    def stage(chunk):
        result = client._stager.stage(chunk)
        assert not replay.metadata and not replay.wires
        assert replay.gathers == [0, 1, 2, 3]
        staged.set()
        return result

    monkeypatch.setattr(client, "request", request)
    monkeypatch.setattr(weight_push, "reshard_fsdp2_modules", reshard)
    monkeypatch.setattr(client, "_stage_dense_chunk", stage)
    for step in (1, 2):
        pause.clear()
        staged.clear()
        timing = replay.push(step)
        assert timing["ep_setup_cached"] == 1
        assert timing["client_early_open"] == timing["client_combined_update"] == 1
        assert timing["expert_direct_groups"] == _LAYERS
        assert replay.calls == _OPEN + ["/update_weights", "ack"] + _CLOSE
        assert replay.gathers == list(range(_LAYERS))
        expected = [
            (f"layers.{i}.mlp.experts.{key}", torch.full(shape, step * 50 + 4 * i + j, dtype=torch.bfloat16))
            for i in range(_LAYERS)
            for j, (key, shape) in enumerate(_SHAPES.items())
        ] + [("weight", replay.model.weight.detach())]
        assert replay.metadata == [
            {
                "names": [name for name, _ in expected],
                "shapes": [list(t.shape) for _, t in expected],
                "dtype_names": ["bfloat16"] * len(expected),
            }
        ]
        assert [wire.nbytes for wire in replay.wires] == [184] * _LAYERS + [2 * (step + 3)]
        assert torch.equal(torch.cat(replay.wires), torch.cat([t.flatten() for _, t in expected]).view(torch.uint8))


def test_oversized_lookahead_joins_startup_once(replay, monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", "4")
    timing = replay.push(1)
    assert timing["client_early_open"] == 1 and timing["client_early_dense"] == 0
    assert replay.calls == _OPEN + ["/update_weights", "ack"] * 2 + _CLOSE
    assert [wire.nbytes for wire in replay.wires] == [184] * _LAYERS + [4]


def test_changed_layer_count_relearns_before_declaring(client, replay):
    replay.model.layers = replay.model.layers[:-1]
    timing = replay.push(1)
    assert timing["ep_setup_cached"] == timing["client_early_dense"] == 0
    assert replay.calls == _OPEN + ["/update_weights", "ack"] + _CLOSE
    assert len(replay.metadata[0]["names"]) == 4 * (_LAYERS - 1) + 1
    assert len(client._bank_template) == 4 * (_LAYERS - 1)
    assert replay.push(2)["expert_direct_groups"] == _LAYERS - 1


def test_snapshot_timeout_does_not_wait_again_when_closing(client, replay, monkeypatch):
    event = Mock(query=lambda: False)
    client._snapshot_event = event
    monkeypatch.setattr(vllm, "CHUNK_SYNC_TIMEOUT_S", 0.1)
    with pytest.raises(RuntimeError, match="snapshots did not complete"):
        replay.push(1)
    event.synchronize.assert_not_called()
    assert replay.calls == _OPEN + ["abort"] + _CLOSE
    assert not client._paused and client._opening is None


@pytest.mark.parametrize("fault", ["reshard", "snapshot", "stage", "restart", "change"])
def test_interrupted_startup_joins_worker_and_only_resumes_before_declaration(client, replay, monkeypatch, fault):
    def fail(*args):
        raise RuntimeError("injected failure")

    if fault == "restart":
        client._group_instance = "stale"
    elif fault == "change":
        replay.failure = "change"
    elif fault == "reshard":
        monkeypatch.setattr(weight_push, "reshard_fsdp2_modules", fail)
    else:
        monkeypatch.setattr(client, "complete_snapshots" if fault == "snapshot" else "_stage_dense_chunk", fail)
    reason = {"restart": "restarted", "change": "Changed expert declaration"}.get(fault, "injected failure")
    with pytest.raises(RuntimeError, match=reason):
        replay.push(1)
    assert client._opening is None
    assert replay.gathers == ([] if fault == "reshard" else list(range(_LAYERS)))
    if fault == "change":
        assert replay.calls == _OPEN + ["/update_weights", "abort"]
        assert client._paused and not client.can_replay_sync
    else:
        assert not replay.metadata and not replay.wires
        assert client.can_replay_sync and not client._paused
        assert replay.calls == ([] if fault == "restart" else _OPEN + _CLOSE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
