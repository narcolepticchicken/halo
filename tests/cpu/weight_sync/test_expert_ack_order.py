"""CPU tests for dense staging vs expert ACK ordering and wire-slot lifecycle safety."""

from types import SimpleNamespace

import torch

from halo.weight_sync.clients import vllm
from halo.weight_sync.clients.base import WeightSyncClientBase
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from tests.common.weight_sync import offline_client, push


def _expert_items(layers: int = 5):
    shapes = {"gate_up_proj": (2, 4, 6), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4), "down_proj": (2, 3, 4)}
    return [
        (f"model.layers.{layer}.mlp.experts.{key}", torch.randn(shape, dtype=torch.bfloat16))
        for layer in range(layers)
        for key, shape in shapes.items()
    ]


def test_dense_staging_runs_before_expert_ack_wait(monkeypatch):
    client = offline_client(vllm.VLLMWeightSyncClient)
    client._sync_device = torch.device("cuda", 0)
    client._packed_streams = [None]
    client._transport = SimpleNamespace(aborted=False, abort=lambda: None)
    order: list[str] = []

    monkeypatch.setattr(vllm.VLLMWeightSyncClient, "sync_device", property(lambda self: None))
    monkeypatch.setattr(client, "prepare_chunk_send", lambda chunk: None)
    monkeypatch.setattr(client, "_start_engine_update", lambda: order.append("start"))
    monkeypatch.setattr(client, "end_engine_update", lambda **kw: order.append("end"))
    monkeypatch.setattr(client, "abandon_update_session", lambda: None)
    monkeypatch.setattr(client, "resume_engine", lambda: None)
    monkeypatch.setattr(vllm, "ExpertStream", lambda banks: ExpertStream(banks, 144))

    def fake_stage(chunk):
        order.append(f"stage:{chunk[0][0]}")
        return SimpleNamespace(wire=[torch.ones(1)], ready=None)

    monkeypatch.setattr(client, "_stage_dense_chunk", fake_stage)
    monkeypatch.setattr(WeightSyncClientBase, "_broadcast_chunk", lambda self, chunk, final: order.append(f"dense:{chunk[0][0]}"))

    def fake_rpc(path, **kwargs):
        order.append("declare_experts")

        def wait(timeout):
            order.append("ack_experts")

        return SimpleNamespace(error=None, wait=wait)

    def fake_queue(self, wire, group, stream):
        order.append("queue_group")
        self.sent = self.index
        self.queued += 1
        self._turn = (self._turn + 1) % len(self.slots)

    monkeypatch.setattr(client, "_start_collective_rpc", fake_rpc)
    monkeypatch.setattr(ExpertStream, "queue", fake_queue)

    items = _expert_items()
    dense = [("model.norm.weight", torch.ones(4))]

    # Push 1 observes template and runs ordinary broadcast; begin_expert_wire returns None.
    assert client.begin_expert_wire() is None
    push(client, items + dense)
    order.clear()

    # Push 2 streams experts, stages dense chunk BEFORE waiting expert ACK, then sends dense.
    stream = client.begin_expert_wire()
    assert stream is not None and len(stream.banks) == len(items)
    push(client, items + dense)

    stage_idx = order.index("stage:model.norm.weight")
    ack_idx = order.index("ack_experts")
    dense_idx = order.index("dense:model.norm.weight")
    assert stage_idx < ack_idx < dense_idx
    assert client._prestaged is None


def test_begin_expert_wire_skipped_when_ineligible_or_empty_push(monkeypatch):
    client = offline_client(vllm.VLLMWeightSyncClient)
    client._sync_device = torch.device("cuda", 0)
    client._packed_streams = [None]
    client._transport = SimpleNamespace(aborted=False, abort=lambda: None)
    client._bank_template = bank_prefix([Bank.describe(k, t) for k, t in _expert_items()])
    monkeypatch.setattr(vllm.VLLMWeightSyncClient, "sync_device", property(lambda self: None))
    monkeypatch.setattr(client, "_start_engine_update", lambda: None)
    monkeypatch.setattr(client, "end_engine_update", lambda **kw: None)
    monkeypatch.setattr(client, "abandon_update_session", lambda: None)
    monkeypatch.setattr(client, "resume_engine", lambda: None)
    monkeypatch.setattr(WeightSyncClientBase, "_broadcast_chunk", lambda *args: None)

    # Empty/aborted push opened by begin_expert_wire cleans up without raising on finish.
    assert client.begin_expert_wire() is not None
    client.finish_weight_update()
    assert client._experts is None

    # Ineligible when co_load_groups non-empty.
    client._co_load_groups = (("gate_proj", "up_proj"),)
    assert client.begin_expert_wire() is None
