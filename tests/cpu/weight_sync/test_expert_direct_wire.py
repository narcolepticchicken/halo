"""CPU parity and safety tests for direct-into-wire EP2 expert gathering."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime.collectives import gather_cat_to_rank
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.transport.packed_broadcast import pack_tensors

_SHAPES = ((2, 4, 6), (2, 3, 4), (2, 6), (2, 4))
_KEYS = ("gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias")


def _make_banks(order: tuple[int, ...], layers: int = 24) -> tuple[Bank, ...]:
    items = [
        Bank(f"model.layers.{layer}.mlp.experts.{_KEYS[j]}", _SHAPES[j], torch.bfloat16)
        for layer in range(layers)
        for j in order
    ]
    banks = bank_prefix(items)
    assert len(banks) == layers * 4
    return banks


@pytest.mark.parametrize("order", [(0, 2, 3, 1), (0, 1, 2, 3)])
@pytest.mark.parametrize("limit", [144, 184])
@pytest.mark.parametrize("ahead", [0, 1])
def test_direct_wire_matches_reference_packed_bytes(order, limit, ahead):
    torch.manual_seed(42)
    banks = _make_banks(order, layers=24)
    transfer = ExpertStream(banks, limit=limit)
    transfer.device = torch.device("cpu")
    assert transfer.window_fits(ahead)

    expected_tensors = [torch.randn(bank.shape, dtype=bank.dtype) for bank in banks]
    issued: deque[tuple[int, object]] = deque()
    for layer in range(min(ahead, 24)):
        issued.append((layer, transfer.wire_target(layer)))

    wire_payloads: list[torch.Tensor] = []
    chunk: list[tuple[str, torch.Tensor]] = []
    buffered = 0
    for layer in range(24):
        if layer + ahead < 24:
            issued.append((layer + ahead, transfer.wire_target(layer + ahead)))
        cur_layer, dest = issued.popleft()
        assert dest is not None
        for idx_in_layer in range(4):
            flat_idx = cur_layer * 4 + idx_in_layer
            bank = banks[flat_idx]
            suffix = bank.name.rsplit(".", 1)[-1]
            view = dest.views[suffix]
            view.copy_(expected_tensors[flat_idx])
            chunk.append((bank.name, view))
            buffered += view.nbytes
            if transfer.advance(bank, buffered):
                wire = transfer.pack(chunk, None)
                wire_payloads.append(wire.clone())
                transfer.readers[transfer._turn] = None
                transfer.queued += 1
                transfer._turn = (transfer._turn + 1) % len(transfer.slots)
                transfer.sent = transfer.index
                chunk, buffered = [], 0

    reference = pack_tensors(expected_tensors, limit)
    assert len(wire_payloads) == len(reference)
    assert transfer.direct_groups == len(reference)
    assert transfer.copied_groups == 0
    assert all(torch.equal(got, ref) for got, ref in zip(wire_payloads, reference, strict=True))


def test_direct_wire_falls_back_cleanly_on_window_overflow_or_mismatch():
    banks = _make_banks((0, 2, 3, 1), layers=8)
    # Tight limit causes more groups per layer than 3 slots can hold when ahead >= 1.
    tight = ExpertStream(banks, limit=48)
    tight.device = torch.device("cpu")
    assert not tight.window_fits(1)

    # Aliasing / offset mismatch classifies as mixed and still packs exact bytes safely.
    transfer = ExpertStream(banks, limit=144)
    transfer.device = torch.device("cpu")
    dest = transfer.wire_target(0)
    assert dest is not None
    dest.views["gate_up_proj"].fill_(1.0)
    dest.views["down_proj"].fill_(2.0)
    cloned_bias = dest.views["gate_up_proj_bias"].clone().fill_(3.0)
    chunk = [
        (banks[0].name, dest.views["gate_up_proj"]),
        (banks[1].name, cloned_bias),
        (banks[2].name, dest.views["down_proj_bias"].fill_(4.0)),
        (banks[3].name, dest.views["down_proj"]),
    ]
    running = 0
    for name, tensor in chunk:
        running += tensor.nbytes
        transfer.advance(Bank.describe(name, tensor), running)
    assert transfer._classify(chunk, transfer.slots[0]) == "mixed"
    out = transfer.pack(chunk, None)
    assert transfer.copied_groups == 1
    assert transfer.direct_groups == 0
    expected = pack_tensors([t for _, t in chunk], 144)[0]
    assert torch.equal(out, expected)


def test_gather_cat_to_rank_two_rank_symmetry_and_out_validation(monkeypatch):
    local = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    peer = torch.tensor([[5, 6], [7, 8]], dtype=torch.bfloat16)

    def _run(my_rank: int, *, out: torch.Tensor | None, receive: bool = True):
        ops: list[tuple[int, bytes]] = []
        monkeypatch.setattr(dist, "get_rank", lambda group=None: my_rank)
        monkeypatch.setattr(dist, "get_process_group_ranks", lambda group=None: [0, 1])

        def fake_broadcast(tensor, src, group=None):
            if my_rank == src:
                val = local if my_rank == 0 else peer
                tensor.copy_(val.view(-1).view(torch.uint8))
            else:
                src_val = peer if src == 1 else local
                tensor.copy_(src_val.view(-1).view(torch.uint8))
            ops.append((src, bytes(tensor.tolist())))

        monkeypatch.setattr(dist, "broadcast", fake_broadcast)
        src_t = local if my_rank == 0 else peer
        got = gather_cat_to_rank(src_t, None, 2, dst=0, receive=receive, out=out)
        return got, ops

    wire = torch.empty((4, 2), dtype=torch.bfloat16)
    got_dst, ops_dst = _run(0, out=wire)
    got_peer, ops_peer = _run(1, out=None)
    assert got_dst is wire
    assert got_peer is None
    assert ops_dst == ops_peer
    assert torch.equal(wire, torch.cat([local, peer], dim=0))

    # Non-matching out falls back to a fresh tensor while running identical collectives.
    bad_out = torch.empty((4, 2), dtype=torch.float32)
    got_fallback, ops_fallback = _run(0, out=bad_out)
    assert got_fallback is not bad_out and got_fallback.dtype == torch.bfloat16
    assert torch.equal(got_fallback, wire)
    assert ops_fallback == ops_peer


def test_ep_gather_mixin_passes_into_only_to_dst(monkeypatch):
    class _DummyEP(EPGatherMixin):
        FAMILY = GPT_OSS
        ep_config = SimpleNamespace(ep_size=2, dispatch_ep_group="ep", process_group="ep")
        expert_tp_size = 1
        expert_tp_group = None
        expert_lora_scaling = 1.0
        has_expert_lora = False
        _expert_lora_attrs = frozenset()

        def _base_expert_named_params(self):
            return []

    layer = _DummyEP()
    seen: list[dict] = []
    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.gather.group_holds_rank", lambda g, r: True)
    monkeypatch.setattr(
        "halo.distributed.expert_parallel.moe_layer.gather.gather_cat_to_rank",
        lambda t, g, ws, *, dst, receive=True, out=None: (seen.append({"out": out, "receive": receive}) or t),
    )
    into = {"gate_up_proj": torch.empty(4, 2)}
    layer.gather_expert_tensors({"gate_up_proj": torch.empty(2, 2)}, retain=True, dst=0, into=into)
    assert len(seen) == 1 and seen[0]["out"] is into["gate_up_proj"]
    assert ExpertLayout(kind=ExpertLayoutKind.INTERLEAVED_GLU).key_prefix == "experts."


def test_wire_target_oom_leaves_no_partial_slot_allocations(monkeypatch):
    banks = _make_banks((0, 1, 2, 3), layers=4)
    transfer = ExpertStream(banks, limit=144)
    transfer.device = torch.device("cpu")
    orig_empty = torch.empty
    calls = {"n": 0}

    def flaky_empty(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM on second slot")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", flaky_empty)
    # Layer 1 spans groups {1, 2}, forcing 2 slot allocations where the 2nd fails.
    assert transfer.wire_target(1) is None
    assert all(slot is None for slot in transfer.slots)
