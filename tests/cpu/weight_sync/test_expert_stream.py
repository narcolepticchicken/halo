"""Check exact byte boundaries, changed weights and errors without a CUDA communicator."""

from types import SimpleNamespace

import pytest
import torch

from halo.models.moe.expert_layout import to_hub_expert_tensors
from halo.models.moe.family_specs import GPT_OSS
from halo.weight_sync.clients import vllm
from halo.weight_sync.clients.base import WeightSyncClientBase
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.transport.packed_broadcast import pack_tensors
from tests.common.weight_sync import offline_client, push


def _weights():
    shapes = {"gate_up_proj": (2, 4, 6), "down_proj": (2, 3, 4), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4)}
    return [
        (f"model.layers.{layer}.mlp.experts.{key}", torch.randn(shape, dtype=torch.bfloat16))
        for layer in range(5)
        for key, shape in shapes.items()
    ]


@pytest.mark.parametrize("limit", [48, 96, 144, 184, 8192])
def test_stream_uses_strict_crossing_and_current_bytes(limit):
    weights = _weights()
    banks = bank_prefix([Bank.describe(k, w) for k, w in weights])
    assert len(banks) == len(weights)
    assert not bank_prefix(list(banks[:-1]))
    assert not bank_prefix(list(banks[:4]) * 3)
    transfer = ExpertStream(banks, limit)
    payloads, chunk = [], []
    for name, tensor in weights:
        tensor.neg_()
        chunk.append((name, tensor))
        if transfer.advance(Bank.describe(name, tensor), sum(t.nbytes for _, t in chunk)):
            payloads.append(transfer.pack(chunk, None).clone())
            transfer.sent = transfer.index
            transfer._turn = (transfer._turn + 1) % 3
            chunk = []
    reference = pack_tensors([t for _, t in weights], limit)
    assert len(reference) == len(payloads)
    assert all(torch.equal(a, b) for a, b in zip(reference, payloads, strict=True))
    assert transfer.declaration()["names"] == [k for k, _ in weights]


def _client(monkeypatch, fail=False):
    client = offline_client(vllm.VLLMWeightSyncClient)
    client._sync_device = torch.device("cuda", 0)
    client._packed_streams = [None]
    client._transport = SimpleNamespace(aborted=False, abort=lambda: calls.append("abort"))
    calls = []
    monkeypatch.setattr(vllm.VLLMWeightSyncClient, "sync_device", property(lambda self: None))
    monkeypatch.setattr(client, "prepare_chunk_send", lambda chunk: None)
    monkeypatch.setattr(client, "_start_engine_update", lambda: calls.append("start"))
    monkeypatch.setattr(client, "end_engine_update", lambda **kw: calls.append("finish"))
    monkeypatch.setattr(client, "abandon_update_session", lambda: None)
    monkeypatch.setattr(client, "resume_engine", lambda: None)
    monkeypatch.setattr(WeightSyncClientBase, "_broadcast_chunk", lambda *args: calls.append("ordinary"))
    monkeypatch.setattr(vllm, "ExpertStream", lambda banks: ExpertStream(banks, 144))

    def rpc(path, **kwargs):
        calls.append(kwargs["json"]["update_info"]["names"])

        def ack(timeout):
            calls.append("ack")
            if fail:
                raise TimeoutError("no ACK")

        return SimpleNamespace(error=None, wait=ack)

    def send(self, wire, group, stream):
        calls.append(wire.clone())
        self.sent = self.index
        self._turn = (self._turn + 1) % 3

    monkeypatch.setattr(client, "_start_collective_rpc", rpc)
    monkeypatch.setattr(ExpertStream, "queue", send)
    return client, calls


def test_single_expert_rpc_drains_before_dense_and_relearns_after_reset(monkeypatch):
    client, calls = _client(monkeypatch)
    items = _weights()
    dense = [("model.norm.weight", torch.ones(4))]
    push(client, items + dense)
    assert calls == ["start", "ordinary", "finish"]
    calls.clear()
    items[0][1].add_(1)
    push(client, items + dense)
    assert calls[0] == "start"
    assert calls[1] == [k for k, _ in items]
    assert calls[-3:] == ["ack", "ordinary", "finish"]
    assert torch.equal(torch.cat(calls[2:-3]), torch.cat([t.flatten().view(torch.uint8) for _, t in items]))
    client._reset_buffer_state()
    assert client._bank_template is None


@pytest.mark.parametrize("fault", ["missing", "changed", "ack"])
def test_broken_stream_never_closes_as_success(monkeypatch, fault):
    client, calls = _client(monkeypatch, fail=fault == "ack")
    items = _weights()
    push(client, items)
    calls.clear()
    if fault == "missing":
        items.pop()
    if fault == "changed":
        items[7] = ("unexpected", items[7][1])
    with pytest.raises((RuntimeError, TimeoutError)):
        push(client, items)
    assert "abort" in calls and "finish" not in calls
    assert client._unusable_reason


def test_first_queue_failure_aborts_without_finish_or_resume(monkeypatch):
    client, calls = _client(monkeypatch)
    items = _weights()
    push(client, items)
    calls.clear()

    def fail(*args):
        raise RuntimeError("first send failure")

    monkeypatch.setattr(ExpertStream, "queue", fail)
    monkeypatch.setattr(client, "resume_engine", lambda: calls.append("resume"))
    with pytest.raises(RuntimeError, match="first send failure"):
        push(client, items)
    assert not client.can_replay_sync
    assert client._unusable_reason
    assert "abort" in calls and "finish" not in calls and "resume" not in calls


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 3, 1)])
def test_both_expert_export_orders_keep_exact_wire_order(monkeypatch, order):
    client, calls = _client(monkeypatch)
    items = _weights()
    raw = {k.rsplit(".", 1)[-1]: w for k, w in items[:4]}
    hub = to_hub_expert_tensors(GPT_OSS.expert_layout, raw, device="cpu")
    emitted = [(f"model.layers.{i}.mlp.{key}", w) for i in range(2) for key, w in hub.items()]
    assert bank_prefix([Bank.describe(k, w) for k, w in emitted])
    export = [items[i + j] for i in range(0, len(items), 4) for j in order]
    push(client, export)
    calls.clear()
    push(client, export)
    assert calls[1] == [key for key, _ in export]
    expected = pack_tensors([w for _, w in export], 144)
    assert len(calls[2:-2]) == len(expected)
    assert all(torch.equal(a, b) for a, b in zip(calls[2:-2], expected, strict=True))
    assert calls[-2:] == ["ack", "finish"]


@pytest.mark.parametrize("order,expected", [((0, 1, 2, 3), 25), ((0, 2, 3, 1), 24)])
def test_gpt_oss_release_pack_counts_without_allocating_weights(order, expected):
    shapes = ((32, 2880, 5760), (32, 2880, 2880), (32, 5760), (32, 2880))
    names = [key.rsplit(".", 1)[-1] for key, _ in _weights()[:4]]
    banks = bank_prefix(
        [Bank(f"model.layers.{i}.mlp.experts.{names[j]}", shapes[j], torch.bfloat16) for i in range(24) for j in order]
    )
    transfer = ExpertStream(banks)
    pending = packs = total = 0
    for item in banks:
        size = torch.empty(item.shape, dtype=item.dtype, device="meta").nbytes
        pending += size
        total += size
        if transfer.advance(item, pending):
            packs += 1
            pending = 0
    assert len(banks) == 96 and packs == expected and pending == 0
    assert total == 24 * 32 * 2 * (3 * 2880 * 2880 + 3 * 2880)
