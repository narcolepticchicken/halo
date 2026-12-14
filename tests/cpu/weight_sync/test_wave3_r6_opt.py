"""Whole-layer startup, dense wire snapshots and late failures with and without real trainer collectives."""

from threading import Event
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.expert_stream import Bank, ExpertStream, bank_prefix
from halo.weight_sync.staging import PackedChunkStager
from halo.weight_sync.transport.packed_broadcast import pack_tensors
from tests.common.ep_stubs import ReadyGather, bare_ep_layer
from tests.common.gloo import run_gloo_ranks
from tests.common.weight_sync import StockModel

_SHAPES = {"gate_up_proj": (2, 4, 6), "gate_up_proj_bias": (2, 6), "down_proj_bias": (2, 4), "down_proj": (2, 3, 4)}
_LIMIT = 136
_LAYERS = 19
_BANKS = bank_prefix(
    [
        Bank(f"layers.{i}.mlp.experts.{name}", shape, torch.bfloat16)
        for i in range(_LAYERS)
        for name, shape in _SHAPES.items()
    ]
)
_LAYER_BYTES = sum(torch.empty(shape, dtype=torch.bfloat16).nbytes for shape in _SHAPES.values())


@pytest.mark.parametrize("capacity,slots", [(5, 4), (6, 6), (11, 6), (12, 12), (14, 14), (18, 16)])
def test_ring_respects_wire_budget_and_first_wrap(capacity, slots):
    wire = ExpertStream(_BANKS, _LIMIT, layer_budget=1024, wire_budget=capacity * _LAYER_BYTES)
    assert sum(wire.capacities) == slots * _LAYER_BYTES
    assert wire.window_fits(slots - 1) and not wire.window_fits(slots)
    assert wire.wire_target(slots, torch.device("cpu")) is None


class _CpuWire(ExpertStream):
    def _retired(self):
        assert self.sent == len(self.banks), "host waited for a reader before the direct drain"
        return True

    def queue(self, wire, group, stream):
        group.broadcast(wire)
        reader = self.readers[self._turn] = SimpleNamespace(query=self._retired)
        self._events.append(reader)
        self.sent = self.group_last[self.queued] + 1
        self.queued += 1
        self._turn = self.queued % len(self.slots)


class _Sender(TrlVLLMClient):
    """A CPU receiver that holds the real HTTP worker until a chosen trainer gather."""

    def __init__(self, issued, release_at, failure=None):
        super().__init__("http://localhost", whole_layer_ep2=True)
        self.issued, self.release_at, self.failure = issued, release_at, failure
        self.sync_device = torch.device("cpu")
        self._stager = PackedChunkStager(_LIMIT)
        self._bank_template = _BANKS
        self._packed_streams = [None]
        self._transport = SimpleNamespace(
            device=self.sync_device, aborted=False, broadcast=lambda t: self.wires.append(t.clone()), abort=self.abort
        )
        self.calls, self.wires, self.joins, self.ptrs = [], [], [], []
        self.release = Event()

    def check_server(self, total_timeout):
        pass

    def _expert_stream_eligible(self):
        return True

    def _new_expert_stream(self):
        wire = _CpuWire(_BANKS, _LIMIT, layer_budget=1024, wire_budget=12 * _LAYER_BYTES)
        wire.device = self.sync_device
        return wire

    def request(self, method, path, **kwargs):
        self.calls.append(path)
        if path == "/pause":
            assert self.release.wait(10)
            if self.failure == "open":
                raise RuntimeError("late pause failure")

    def _join_open(self):
        if self._opening is not None:
            self.joins.append((len(self.issued), self._opening.is_alive()))
            self.release.set()
        super()._join_open()

    def update_named_param(self, name, weights, *, owned=False):
        assert ".mlp.experts." in name, "dense registration went through the individual snapshot path"
        super().update_named_param(name, weights, owned=owned)

    def _start_collective_rpc(self, path, **kwargs):
        self.calls.append(path)
        self.metadata = kwargs["json"]["update_info"]
        self.declared_at = len(self.issued)

        def ack(timeout):
            self.calls.append("ack")
            if self.failure == "ack":
                raise RuntimeError("dense reply lost")

        return SimpleNamespace(error=None, wait=ack)

    def send_staged(self, staged):
        self.ptrs.append([t.data_ptr() for t in staged.wire])
        for i, buf in enumerate(staged.wire):
            self._transport.broadcast(buf)
            staged.add_slot_reader(i, SimpleNamespace(query=lambda: True))

    def abort(self):
        self.calls.append("abort")


class _Layer(EPGptOssMoELayer):
    def start_gather_expert_state_dict(self, *, retain, destination=None, **kwargs):
        self.issued.append(self.index)
        if dist.is_initialized():
            check = torch.tensor(self.index)
            dist.all_reduce(check)
            assert check.item() == 2 * self.index
        if not retain:
            return None
        sender = self.sender
        if len(self.issued) == sender.release_at:
            sender.release.set()
            assert not sender._opening.join(5).is_alive()
        assert destination is not None
        return ReadyGather(
            {f"experts.{key}": destination.views[key].fill_(4 * self.index + j) for j, key in enumerate(_SHAPES)}
        )


def _model(issued, sender):
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.layers = nn.ModuleList(nn.Module() for _ in range(_LAYERS))
    for i, layer in enumerate(model.layers):
        layer.mlp = bare_ep_layer(_Layer)
        layer.mlp.ep_config.ep_size = 2
        layer.mlp.index, layer.mlp.issued, layer.mlp.sender = i, issued, sender
    return model


@pytest.mark.parametrize("release_at,join", [(9, (9, False)), (None, (12, True))])
def test_prefill_joins_on_completion_or_before_wrap_and_reuses_only_storage(release_at, join):
    issued = []
    sender = _Sender(issued, release_at)
    model = _model(issued, sender)
    for step in (1, 2):
        sender.calls.clear()
        sender.wires.clear()
        sender.release.clear()
        issued.clear()
        model.weight = nn.Parameter(torch.full((34,), float(step)))
        model.bias = nn.Parameter(torch.tensor([-0.0, -float(step)], dtype=torch.bfloat16))
        model.extra = nn.Parameter(torch.tensor([step + 0.25, 0.0])[::2])
        sync_weights_to_client(model, sender, True, True)
        assert sender.joins[-1] == join and sender.declared_at == join[0]
        assert issued == list(range(_LAYERS))
        assert sender.calls == [
            "/pause",
            "/start_weight_update",
            "/update_weights",
            "ack",
            "/finish_weight_update",
            "/resume",
        ]
        expected = [(b.name, torch.full(b.shape, i, dtype=b.dtype)) for i, b in enumerate(_BANKS)]
        expected.extend(model.named_parameters())
        assert sender.metadata == {
            "names": [name for name, _ in expected],
            "shapes": [list(t.shape) for _, t in expected],
            "dtype_names": [str(t.dtype).split(".")[-1] for _, t in expected],
        }
        reference = pack_tensors([t.detach() for _, t in expected], _LIMIT)
        assert all(torch.equal(a, b) for a, b in zip(sender.wires, reference, strict=True))
    assert sender.ptrs[0] == sender.ptrs[1]
    sender.abort_weight_update()
    assert sender._stager.staged_bytes == 0


def test_dense_slots_never_alias_a_live_parameter_even_after_rebinding():
    stager = PackedChunkStager(_LIMIT)
    data = torch.arange(140, dtype=torch.uint8)
    first = stager.stage_dense([("w", data)], [(data,)], frozenset())
    data.zero_()
    assert torch.equal(first.wire[0], torch.arange(140, dtype=torch.uint8))
    stager.retire_dense()
    live = first.wire[0]
    second = stager.stage_dense([("w", data)], [(data,)], frozenset({(live.device, live.data_ptr())}))
    assert torch.equal(second.wire[0], data)
    assert torch.equal(live, torch.arange(140, dtype=torch.uint8))


def _two_rank_push(rank):
    issued = []
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
    for failure in (None, "open", "ack"):
        issued.clear()
        sender = _Sender(issued, 10, failure) if rank == 0 else None
        model = _model(issued, sender)
        for index, name in enumerate(("weight", "bias", "other")):
            local = torch.full((2 + index, 3), 10.0 * index + rank)
            setattr(model, name, nn.Parameter(DTensor.from_local(local, mesh, [Shard(0)], run_check=False)))
        if failure:
            reason = "late pause failure" if failure == "open" else "dense reply lost"
            with pytest.raises(RuntimeError, match=reason):
                sync_weights_to_client(model, sender, rank == 0, True)
        else:
            sync_weights_to_client(model, sender, rank == 0, True)
        assert issued == list(range(_LAYERS))
        if sender is None:
            continue
        if failure == "open":
            assert not sender.wires and sender.calls == ["/pause", "/resume"]
            assert sender.can_replay_sync
        elif failure == "ack":
            assert sender.calls[-1] == "abort" and "/resume" not in sender.calls
            assert not sender.can_replay_sync
        else:
            expected = [torch.cat([torch.full((2 + i, 3), 10.0 * i + r) for r in range(2)]) for i in range(3)]
            reference = pack_tensors(expected, _LIMIT)
            assert all(torch.equal(a, b) for a, b in zip(sender.wires[_LAYERS:], reference, strict=True))


def test_wide_ring_on_two_ranks_preserves_shard_order_and_propagates_failures():
    run_gloo_ranks(_two_rank_push, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
