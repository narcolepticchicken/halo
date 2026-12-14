"""Online sender pacing, startup ordering and dense packing against a CPU receiver."""

from threading import Event

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.expert_stream import ExpertStream
from tests.common.ep_stubs import ReadyGather
from tests.common.gloo import run_gloo_ranks
from tests.cpu.weight_sync import test_wave3_r4_opt as r4
from tests.cpu.weight_sync import test_wave3_r5_opt as r5
from tests.cpu.weight_sync import test_wave3_r6_opt as r6

client = r4.client
replay = r4.replay


@pytest.mark.parametrize("ahead,slots", [(None, 6), (2, 3), (3, 4), (5, 6)])
def test_online_capacity_and_steady_reader_fences(replay, monkeypatch, ahead, slots):
    r5._memory(monkeypatch, 80 << 30)
    if ahead is not None:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", str(ahead))
    fences, target = [], ExpertStream.wire_target

    def capture(wire, layer, device=None):
        destination = target(wire, layer, device)
        fences.append(tuple(wire._events.index(event) for event in destination.after))
        return destination

    monkeypatch.setattr(ExpertStream, "wire_target", capture)
    timing = replay.push(1)
    assert timing["client_sender_slots"] == slots
    assert fences == [()] * slots + [
        (i - slots, i - 3) if ahead is None else (i - slots,) for i in range(slots, r4._LAYERS)
    ]


def test_prefilled_exports_overlap_pause_and_dense_follows_the_last_expert(client, replay, monkeypatch):
    r5._memory(monkeypatch, 40 << 30)
    exported = []
    release = Event()
    finish, request, prestage = ReadyGather.finish, client.request, client.prestage_pending_tail

    def finish_export(pending):
        exported.append(len(replay.wires))
        if len(exported) == 6:
            release.set()
        return finish(pending)

    def hold_pause(method, path, **kwargs):
        if path == "/pause":
            assert release.wait(5)
        return request(method, path, **kwargs)

    def after_experts():
        assert len(replay.wires) == 8
        assert replay.calls == ["/pause", "/start_weight_update", "/update_weights"]
        prestage()

    monkeypatch.setattr(ReadyGather, "finish", finish_export)
    monkeypatch.setattr(client, "request", hold_pause)
    monkeypatch.setattr(client, "prestage_pending_tail", after_experts)
    timing = replay.push(1)
    assert exported == [0] * 6 + [6]
    assert timing["client_sender_depth"] == 3 and timing["expert_direct_groups"] == 7
    assert replay.calls[3:] == ["ack", "/finish_weight_update", "/resume"]


def _dense_model(issued, sender, widths):
    model = r6._model(issued, sender)
    model.weight = None
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(8, 9, dtype=torch.bfloat16)
    model.model.layers = nn.ModuleList(nn.Module() for _ in widths)
    for layer, width in zip(model.model.layers, widths, strict=True):
        layer.weight = nn.Parameter(torch.empty(width, dtype=torch.bfloat16))
    model.lm_head = nn.Linear(9, 8, bias=False, dtype=torch.bfloat16)
    return model


@pytest.mark.parametrize(
    "widths,split", [((32, 32, 32, 32), True), ((34, 34), False), ((34, 34, 34, 34), False), ((70, 70), False)]
)
def test_dense_receiver_gets_each_fresh_tensor_once_at_strict_boundaries(widths, split):
    issued = []
    sender = r6._Sender(issued, release_at=1)
    model = _dense_model(issued, sender, widths)
    original = list(dict(model.named_parameters()))
    for step in (1, 2):
        issued.clear()
        sender.wires.clear()
        sender.release.clear()
        for index, param in enumerate(model.parameters()):
            param.detach().fill_(step * 10 + index)
        sync_weights_to_client(model, sender, True, True)
        assert list(dict(model.named_parameters())) == original
        names = sender.metadata["names"][r6._LAYERS * 4 :]
        expected = original.copy()
        if split:
            expected.insert(2, expected.pop(0))
        assert names == expected
        groups, pending = [], []
        for name in names:
            pending.append(model.get_parameter(name).detach().flatten().view(torch.uint8))
            if sum(t.numel() for t in pending) > r6._LIMIT:
                groups.append(torch.cat(pending))
                pending.clear()
        assert not pending
        if split:
            assert len(groups) == 2
        assert all(torch.equal(a, b) for a, b in zip(sender.wires[r6._LAYERS :], groups, strict=True))


def _two_rank_dense(rank):
    issued = []
    sender = r6._Sender(issued, release_at=1) if rank == 0 else None
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
    model = _dense_model(issued, sender, [32] * 4)
    expected = []
    for index, (name, param) in enumerate(list(model.named_parameters())):
        full = torch.arange(param.numel(), dtype=torch.bfloat16).view_as(param) + index
        expected.append(full.flatten())
        local = full.chunk(2)[rank].clone()
        shard = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        model.get_submodule(name.rpartition(".")[0]).weight = nn.Parameter(shard)
    sync_weights_to_client(model, sender, rank == 0, True)
    if sender is not None:
        first, second = sender.wires[r6._LAYERS :]
        assert torch.equal(first.view(torch.bfloat16), torch.cat([expected[i] for i in (1, 2, 0)]))
        assert torch.equal(second.view(torch.bfloat16), torch.cat(expected[3:]))


def test_combined_dense_groups_keep_both_shards_in_rank_order():
    run_gloo_ranks(_two_rank_dense, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
