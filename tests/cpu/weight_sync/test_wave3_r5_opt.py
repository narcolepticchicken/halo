"""Warm online EP2 transfers, including the control-plane races before the first declaration."""

import json
from functools import partial
from threading import Event
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers.core_model_loading import WeightRenaming

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.staging import PackedChunkStager
from tests.common.ep_stubs import ReadyGather, bare_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.weight_sync import RecordingSender, StockModel, offline_client
from tests.cpu.weight_sync import test_wave3_r4_opt as r4

client = r4.client
replay = r4.replay


def _memory(monkeypatch, free, cached=0):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: cached + (1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1 << 30)


def test_six_slots_require_room_for_both_dense_copies(client, monkeypatch):
    shapes = [(32, 2880, 5760), (32, 5760), (32, 2880), (32, 2880, 2880)]
    keys = ("gate_up_proj", "gate_up_proj_bias", "down_proj_bias", "down_proj")
    client._bank_template = bank_prefix(
        [
            Bank(f"layers.{i}.mlp.experts.{name}", shape, torch.bfloat16)
            for i in range(24)
            for name, shape in zip(keys, shapes, strict=True)
        ]
    )
    ring = 6 * sum(torch.empty(shape, device="meta", dtype=torch.bfloat16).nbytes for shape in shapes)
    reserve = 2 * client._effective_chunk_budget()
    client._transport = SimpleNamespace(device=client._sync_device, aborted=False)
    _memory(monkeypatch, reserve + ring - 1)
    assert len(client._new_expert_stream().slots) == 4
    _memory(monkeypatch, reserve, ring)
    stream = client._new_expert_stream()
    assert len(stream.slots) == 6 and sum(stream.capacities) == ring
    assert stream.window_fits(5) and not stream.window_fits(6)
    assert client._effective_chunk_budget() == 6 << 30


def test_full_window_and_dense_stage_before_the_first_declaration(client, replay, monkeypatch):
    _memory(monkeypatch, 40 << 30)
    checking, pausing, staged = Event(), Event(), Event()
    first_snapshot = []
    complete = client.complete_snapshots
    join = client._join_open

    def probe():
        checking.set()
        assert pausing.wait(5)
        assert staged.wait(5)
        return SimpleNamespace(instance_id="one")

    def request(method, path, **kwargs):
        replay.calls.append(path)
        if path == "/pause":
            pausing.set()
            assert checking.wait(5)
            assert staged.wait(5)

    def snapshots():
        if not first_snapshot:
            assert staged.is_set()
            first_snapshot.extend(replay.gathers)
        complete()

    def stage(chunk):
        assert pausing.wait(5) and checking.wait(5)
        assert replay.gathers == list(range(6))
        result = client._stager.stage(chunk)
        staged.set()
        return result

    def before_send():
        if client._opening is not None:
            assert staged.is_set() and not replay.wires and not replay.metadata
            assert client._experts.direct_groups == 1
        join()

    monkeypatch.setattr(client, "read_server_flags", probe)
    monkeypatch.setattr(client, "request", request)
    monkeypatch.setattr(client, "complete_snapshots", snapshots)
    monkeypatch.setattr(client, "_stage_dense_chunk", stage)
    monkeypatch.setattr(client, "_join_open", before_send)
    timing = replay.push(1)
    assert first_snapshot == list(range(6))
    assert timing["client_sender_slots"] == 6
    assert timing["expert_direct_groups"] == 7
    assert replay.calls == [
        "/pause",
        "/start_weight_update",
        "/update_weights",
        "ack",
        "/finish_weight_update",
        "/resume",
    ]
    assert len(replay.wires) == 8
    for i, wire in enumerate(replay.wires[:-1]):
        expected = torch.repeat_interleave(torch.arange(4) + 50 + 4 * i, torch.tensor([48, 12, 8, 24]))
        assert torch.equal(wire.view(torch.bfloat16), expected.to(torch.bfloat16))
    assert torch.equal(replay.wires[-1].view(torch.bfloat16), replay.model.weight)


@pytest.mark.parametrize("failure", ["restart", "probe", "pause"])
def test_bad_startup_unwinds_a_concurrent_pause_without_opening(client, replay, monkeypatch, failure):
    paused, checked = Event(), Event()

    def probe():
        assert paused.wait(5)
        checked.set()
        if failure == "probe":
            raise RuntimeError("probe failed")
        return SimpleNamespace(instance_id="other" if failure == "restart" else "one")

    def request(method, path, **kwargs):
        replay.calls.append(path)
        if path == "/pause":
            paused.set()
            if failure == "pause":
                raise RuntimeError("pause failed")
        if path == "/resume":
            assert checked.is_set()

    monkeypatch.setattr(client, "read_server_flags", probe)
    monkeypatch.setattr(client, "request", request)
    with pytest.raises(RuntimeError, match="restarted" if failure == "restart" else f"{failure} failed"):
        replay.push(1)
    assert checked.is_set() and replay.calls == ["/pause", "/resume"]
    assert replay.gathers == list(range(7)) and not replay.wires and not replay.metadata
    assert client.can_replay_sync and not client._paused


def test_declaration_reuses_only_matching_metadata(monkeypatch):
    sender = offline_client(TrlVLLMClient)
    bodies = []

    def record(method, path, **kwargs):
        assert method == "POST" and path == "/update_weights" and not kwargs["retry"]
        assert kwargs["headers"]["Content-Type"] == "application/json"
        bodies.append(kwargs["data"])

    monkeypatch.setattr(sender, "request", record)
    banks = (Bank("expert", (2,), torch.bfloat16),)
    for name, t in (
        ("w", torch.zeros(4)),
        ("w", torch.ones(4)),
        ("w", torch.ones(2, 2)),
        ("b", torch.ones(2, 2)),
        ("b", torch.ones(2, 2, dtype=torch.int32)),
    ):
        stream = ExpertStream(banks, limit=2)
        chunk = [(name, t)]
        stream.attach_tail(chunk, PackedChunkStager().stage(chunk))
        stream.declaration()["names"].clear()
        assert stream.declaration()["names"] == ["expert", name]
        sender._start_collective_rpc("/update_weights", timeout=5, json=stream.update_payload()).wait(5)
        assert json.loads(bodies[-1])["update_info"] == {
            "names": ["expert", name],
            "shapes": [[2], list(t.shape)],
            "dtype_names": ["bfloat16", str(t.dtype).split(".")[-1]],
        }
    assert bodies[0] is bodies[1] and len(set(bodies)) == 4


def test_warm_bare_model_avoids_recursive_scans_and_honors_new_export_rules(replay, monkeypatch):
    def unexpected(model):
        pytest.fail("Repeated an invariant model scan")

    for name in ("is_peft_model", "base_transformers_model", "lora_fold_targets", "named_ep_layers"):
        monkeypatch.setattr(weight_push, name, unexpected)
    assert replay.push(1)["ep_setup_cached"] == 1
    replay.model._weight_conversions.append(WeightRenaming(source_patterns="renamed", target_patterns="weight"))
    assert replay.push(2)["ep_setup_cached"] == 1
    assert replay.metadata[0]["names"][-1] == "renamed"
    assert torch.equal(replay.wires[-1].view(torch.bfloat16), replay.model.weight)


def test_nested_traversal_override_invalidates_layout(replay, monkeypatch):
    layer = replay.model.layers[0]
    original = layer.named_modules
    visited = []

    def walk(*args, **kwargs):
        visited.append(True)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(layer, "named_modules", walk)
    assert replay.push(1)["ep_setup_cached"] == 0
    assert visited


def test_a_hidden_child_is_exported_when_standard_traversal_returns(replay, monkeypatch):
    replay.model.dense = torch.nn.Linear(1, 1, bias=False)
    with monkeypatch.context() as patch:
        patch.setattr(replay.model.dense, "named_modules", lambda *a, **kw: iter(()))
        replay.push(1)
        assert "dense.weight" not in replay.metadata[0]["names"]
    replay.push(2)
    assert replay.metadata[0]["names"][-1] == "dense.weight"


def _interrupted_window(rank, weight):
    # The seventh gather must run on both ranks even if the sender fails with six in flight.
    issued = []

    def gather(index, **kwargs):
        issued.append(index)
        value = torch.tensor(index)
        dist.all_reduce(value)
        assert value.item() == 2 * index
        return ReadyGather({})

    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.weight = weight
    model.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(7))
    banks = []
    for i, layer in enumerate(model.layers):
        layer.mlp = bare_ep_layer(EPGptOssMoELayer)
        layer.mlp.ep_config.ep_size = 2
        layer.mlp.start_gather_expert_state_dict = partial(gather, i)
        for key, shape in r4._SHAPES.items():
            banks.append(Bank(f"layers.{i}.mlp.experts.{key}", shape, torch.bfloat16))

    class Interrupted(RecordingSender):
        def begin_expert_wire(self):
            return ExpertStream(bank_prefix(banks), limit=136, layer_budget=1024, wire_budget=2048)

        def defer_first_expert_group(self, size):
            return True

        def start_dense_preparation(self):
            assert issued == list(range(6))

        def finish_dense_preparation(self):
            assert self.names == ["weight"]
            raise RuntimeError("late open failure")

    with pytest.raises(RuntimeError, match="late open failure"):
        weight_push.sync_weights_to_client(model, Interrupted() if rank == 0 else None, rank == 0, True)
    assert issued == list(range(7))


def _shard_replay(rank):
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.mlp = bare_ep_layer(EPGptOssMoELayer)
    model.mlp.ep_config.ep_size = 2
    model.mlp.start_gather_expert_state_dict = lambda **kw: ReadyGather({})
    for step, (size, sharded) in enumerate(((2, True), (2, True), (3, True), (3, False), (2, True))):
        for n, name in enumerate(("weight", "bias")):
            local = torch.full((size, 2), float(10 * step + n + (rank if sharded else 0)))
            placement = Shard(0) if sharded else Replicate()
            param = DTensor.from_local(local, mesh, [placement], run_check=False)
            setattr(model, name, torch.nn.Parameter(param))
        sender = RecordingSender(keep_values=True) if rank == 0 else None
        timings = {}
        weight_push.sync_weights_to_client(model, sender, rank == 0, True, timings=timings)
        assert timings["ep_setup_cached"] == float(step > 0)
        if sender is not None:
            assert sender.names == ["weight", "bias"]
            for n, item in enumerate(sender.params):
                expected = torch.full((size, 2), float(10 * step + n))
                if sharded:
                    expected = torch.cat([expected, expected + 1])
                assert torch.equal(item.value, expected)
    _interrupted_window(rank, model.weight)


def test_two_ranks_refresh_shards_and_drain_collectives_after_a_late_open_failure(monkeypatch):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", raising=False)
    run_gloo_ranks(_shard_replay, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
