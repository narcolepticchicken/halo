#!/usr/bin/env python
"""CPU verification for EP2 peer-rooted broadcast gather, pre-interleaved GPT-OSS expert export,
reusable multi-slot PackedChunkStager, _live_storage_keys ownership veto, and 1-declaration async pipelining."""

from __future__ import annotations

import random
import threading
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind, interleave_gate_up, to_hub_expert_tensors
from halo.runtime import collectives
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.weight_push import _flush_dense_bucket, _HubForwarder
from halo.weight_sync import staging as staging_mod
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.staging import PackedChunkStager, StagedChunk
from halo.weight_sync.transport import packed_broadcast as pb
from halo.weight_sync.transport.packed_broadcast import broadcast_packed, pack_tensors, plan_packed_groups


def _reference_interleave(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty(*gate.shape[:-1], 2 * gate.shape[-1], device=gate.device, dtype=gate.dtype)
    out[..., ::2] = gate
    out[..., 1::2] = up
    return out


def test_vectorized_interleave_gate_up_is_bit_identical_across_subnormals_signed_zero_and_nan():
    raw_g = torch.tensor(
        [[0x0000, 0x8000, 0x0001, 0x8001, 0x7FC1, 0x3F80], [0xBF80, 0x7F7F, 0x007F, 0x807F, 0x7FFF, 0x4000]],
        dtype=torch.uint16,
    ).view(torch.bfloat16)
    raw_u = torch.tensor(
        [[0x8000, 0x0000, 0x8002, 0x0002, 0xFFC1, 0x4040], [0x3C00, 0xFF7F, 0x0042, 0x8042, 0x7FE0, 0xC000]],
        dtype=torch.uint16,
    ).view(torch.bfloat16)
    got = interleave_gate_up(raw_g, raw_u)
    ref = _reference_interleave(raw_g, raw_u)
    assert got.is_contiguous()
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))

    # Commutativity of per-rank local interleave + dim-0 concat vs dim-0 concat + Rank-0 interleave:
    r0_g, r1_g = raw_g[:1], raw_g[1:]
    r0_u, r1_u = raw_u[:1], raw_u[1:]
    per_rank_first = torch.cat([interleave_gate_up(r0_g, r0_u), interleave_gate_up(r1_g, r1_u)], dim=0)
    concat_first = _reference_interleave(torch.cat([r0_g, r1_g], dim=0), torch.cat([r0_u, r1_u], dim=0))
    assert torch.equal(per_rank_first.view(torch.uint16), concat_first.view(torch.uint16))


@pytest.mark.parametrize("ranks,dst", [([0, 1], 0), ([0, 1], 1), ([2, 5], 2), ([2, 5], 5)])
def test_ep2_two_rank_peer_gather_cat_matches_concat_and_preserves_oom_discard_lockstep(monkeypatch, ranks, dst):
    shard_by_rank = {
        ranks[0]: torch.tensor([[1.0, -0.0, 3.5], [0.0, -2.25, 7.0]], dtype=torch.bfloat16),
        ranks[1]: torch.tensor([[9.0, 11.5, -4.0], [1e-38, -1e-38, 42.0]], dtype=torch.bfloat16),
    }
    monkeypatch.setattr(collectives, "_EP2_PEER_BROADCAST_BYTES", 5)  # force multi-window boundary splits

    def simulate(receive_on_dst: bool):
        current_rank = [ranks[0]]
        broadcast_log_by_rank: dict[int, list[tuple[int, int]]] = {r: [] for r in ranks}
        monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g: list(ranks))
        monkeypatch.setattr(dist, "get_rank", lambda _g=None: current_rank[0])

        # Execute both ranks lockstep per window by recording the sender's bytes first, then replaying on receiver.
        peer_rank = ranks[1] if ranks[0] == dst else ranks[0]
        wire_payloads: list[torch.Tensor] = []

        def fake_bcast_sender(buf: torch.Tensor, src: int, group=None):
            assert src == peer_rank
            broadcast_log_by_rank[current_rank[0]].append((src, int(buf.numel())))
            wire_payloads.append(buf.clone())

        current_rank[0] = peer_rank
        monkeypatch.setattr(dist, "broadcast", fake_bcast_sender)
        peer_out = collectives.gather_cat_to_rank(shard_by_rank[peer_rank], "ep_grp", 2, dst=dst, receive=False)
        assert peer_out is None

        idx = [0]

        def fake_bcast_receiver(buf: torch.Tensor, src: int, group=None):
            assert src == peer_rank
            broadcast_log_by_rank[current_rank[0]].append((src, int(buf.numel())))
            buf.copy_(wire_payloads[idx[0]])
            idx[0] += 1

        current_rank[0] = dst
        monkeypatch.setattr(dist, "broadcast", fake_bcast_receiver)
        dst_out = collectives.gather_cat_to_rank(shard_by_rank[dst], "ep_grp", 2, dst=dst, receive=receive_on_dst)
        assert broadcast_log_by_rank[ranks[0]] == broadcast_log_by_rank[ranks[1]]
        assert len(wire_payloads) >= 2
        return dst_out

    assembled = simulate(receive_on_dst=True)
    expected = torch.cat([shard_by_rank[ranks[0]], shard_by_rank[ranks[1]]], dim=0)
    assert assembled is not None
    assert torch.equal(assembled.view(torch.uint16), expected.view(torch.uint16))

    discarded = simulate(receive_on_dst=False)
    assert discarded is None


def test_packed_chunk_stager_matches_pack_tensors_across_strict_crossing_boundaries_and_never_self_overwrites():
    rng = random.Random(20261212)
    buf_cap = 256
    stager = PackedChunkStager(buffer_size_bytes=buf_cap)

    edge_cases = [
        [256, 1, 7],  # exact equality stays open -> [257, 7]!
        [257, 7],  # strict crossing closes immediately -> [257, 7]!
        [600],  # single oversized tensor > buf_cap -> [600]
        [140, 140, 140, 140, 140, 10],  # 3 groups in ONE declaration -> must NOT overwrite slot 0 with group 2!
    ]
    for _ in range(120):
        n = rng.randint(1, 9)
        edge_cases.append([rng.choice([1, 2, 4, 63, 64, 127, 128, 255, 256, 257, 384]) for _ in range(n)])

    prev_ptrs: list[int] = []
    for case_idx, byte_sizes in enumerate(edge_cases):
        chunk = []
        raw_tensors = []
        for t_idx, bsz in enumerate(byte_sizes):
            if bsz % 4 == 0:
                base = torch.randn(bsz // 4, 2, dtype=torch.float32)[:, 0]  # non-contiguous input view!
                assert not base.is_contiguous() or base.numel() <= 1
            elif bsz % 2 == 0:
                base = torch.randint(0, 65535, (bsz // 2,), dtype=torch.uint16).view(torch.bfloat16)
            else:
                base = torch.randint(0, 255, (bsz,), dtype=torch.uint8)
            chunk.append((f"c{case_idx}.t{t_idx}", base))
            raw_tensors.append(base)

        expected_buffers = pack_tensors(raw_tensors, buffer_size_bytes=buf_cap)
        staged = stager.stage(chunk)
        assert len(staged.wire) == len(expected_buffers)
        # Every wire buffer in a multi-group declaration must occupy a distinct address (no 2-slot self-overwrite!)
        wire_ptrs = [w.data_ptr() for w in staged.wire]
        assert len(set(wire_ptrs)) == len(wire_ptrs)
        for got_buf, exp_buf in zip(staged.wire, expected_buffers, strict=True):
            assert torch.equal(got_buf, exp_buf)

        if prev_ptrs and len(staged.wire) >= 1 and staged.wire[0].numel() <= stager._slots[0].numel():
            # Verify slot 0 pointer reuse when capacity already suffices.
            assert staged.wire[0].data_ptr() == stager._slots[0].data_ptr()
        prev_ptrs = [s.data_ptr() for s in stager._slots]

    assert stager.staged_bytes > 0
    stager.release()
    assert stager.staged_bytes == 0


def test_hub_forwarder_ownership_vetoes_live_parameter_aliases_and_allows_fresh_ep_exports():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="gpt_oss")
            self.embed = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16))
            self.register_buffer("sink_buf", torch.tensor([5.0, 6.0], dtype=torch.bfloat16))

    model = TinyModel()
    recorded: list[tuple[str, torch.Tensor, bool]] = []

    class RecordingClient:
        def scope_co_load_groups(self, module_names):
            pass

        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False):
            # Emulate snapshot_to_sync_device: keep alias iff owned & contiguous, else clone!
            snap = weights if (owned and weights.is_contiguous()) else weights.clone()
            recorded.append((name, snap, owned))

        def finish_weight_update(self):
            pass

        def abort_weight_update(self):
            pass

    guard = DeferredRankFailure("test")
    fwd = _HubForwarder(RecordingClient(), model, {}, None, guard, None)

    # 1. Even if caller erroneously claims owned=True on a live param or offset slice of a live param, veto MUST fire!
    live_slice = model.embed.data[1:3]
    fwd.send("aliased_live_slice", live_slice, owned=True)
    model.embed.data.fill_(-99.0)  # mutate live weight after enqueue!
    assert recorded[-1][2] is False
    assert torch.equal(recorded[-1][1], torch.tensor([2.0, 3.0], dtype=torch.bfloat16))

    # 2. Freshly allocated contiguous EP2 export passes owned=True with zero extra snapshot allocation!
    fresh_ep = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.bfloat16)
    fresh_ptr = fresh_ep.data_ptr()
    fwd.send("fresh_ep_bank", fresh_ep, owned=True)
    assert recorded[-1][2] is True
    assert recorded[-1][1].data_ptr() == fresh_ptr


def test_one_declaration_async_pipeline_prepares_next_chunk_while_previous_ack_drains():
    events: list[str] = []
    ack_gate = threading.Event()

    class PipelinedClient(VLLMWeightSyncClient):
        def check_server(self, total_timeout: float = 0.0) -> None:
            pass

        def _start_engine_update(self) -> None:
            events.append("open")

        def prepare_chunk_send(self, chunk) -> None:
            pass

        def declare_chunk(self, chunk, final: bool) -> AsyncCall:
            name = chunk[0][0]
            events.append(f"declare:{name}")
            if name == "c1":

                def slow_ack():
                    ack_gate.wait(timeout=2.0)
                    events.append("ack:c1")

                return AsyncCall(slow_ack, name="update_weights:c1")
            return AsyncCall(lambda: events.append(f"ack:{name}"), name=f"update_weights:{name}")

        def send_staged(self, staged: StagedChunk) -> None:
            events.append(f"send:{len(staged.wire)}")

        def end_engine_update(self, *, flushed: bool) -> None:
            events.append("end_session")

        def resume_engine(self) -> None:
            self._paused = False
            events.append("resume")

        def require_resumed(self) -> None:
            pass

    client = PipelinedClient(base_url="http://localhost:8000")
    # Emulate CUDA sync_device to activate post-chunk-0 declaration pipelining without touching a real GPU.
    client._sync_device = torch.device("cuda", 0)
    # Use CPU tensors directly via buffer_param + flush_chunk to test pure control-plane pipelining order.
    t = torch.ones(16, dtype=torch.bfloat16)

    # Chunk 0 ("c0") must settle synchronously before returning so can_replay_sync is exact.
    client.buffer_param("c0", t)
    client.flush_chunk()
    assert "ack:c0" in events
    assert client._inflight_declared is None

    # Chunk 1 ("c1") is pipelined: flush_chunk returns WHILE ack:c1 is still blocked on ack_gate!
    client.buffer_param("c1", t)
    client.flush_chunk()
    assert client._inflight_declared is not None
    assert "ack:c1" not in events

    # Trainer prepares Chunk 2 ("c2") while c1's ACK is still in flight, then retires ack:c1 BEFORE declare:c2!
    events.append("prepare:c2")
    threading.Timer(0.03, ack_gate.set).start()
    client.buffer_param("c2", t)
    client.finish_weight_update()

    assert events.index("prepare:c2") < events.index("ack:c1") < events.index("declare:c2")
    assert events.index("ack:c2") < events.index("end_session") < events.index("resume")
    assert client._inflight_declared is None


def test_packed_chunk_stager_preserves_pending_slot_readers_across_shorter_intermediate_chunk(monkeypatch):
    """3-slot Chunk 0 -> 1-slot Chunk 1 -> 2-slot Chunk 2 must still fence slot 1 on Chunk 0's reader event."""
    waited_events: list[str] = []

    class _FakeStream:
        def wait_stream(self, _other) -> None:
            pass

        def wait_event(self, ev) -> None:
            waited_events.append(ev)

    class _FakeCudaDev:
        type = "cuda"

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], tag: str = "t"):
            self.shape = shape
            self._numel = 1
            for d in shape:
                self._numel *= d
            self.nbytes = self._numel
            self.dtype = torch.uint8
            self.device = _FakeCudaDev()
            self.tag = tag

        def contiguous(self):
            return self

        @property
        def ndim(self) -> int:
            return len(self.shape)

        def stride(self, _dim: int) -> int:
            return 1

        def numel(self) -> int:
            return self._numel

        def view(self, _dtype_or_shape):
            return self

        def record_stream(self, _stream) -> None:
            pass

        def __getitem__(self, item):
            if isinstance(item, slice):
                start = 0 if item.start is None else item.start
                stop = self._numel if item.stop is None else item.stop
                return _FakeSlotSlice(self, stop - start)
            return self

    class _FakeSlotSlice(_FakeCudaTensor):
        def __init__(self, parent, length: int):
            super().__init__((length,))
            self._parent = parent

        def copy_(self, _src, non_blocking: bool = False):
            return self

    monkeypatch.setattr(staging_mod, "_on", lambda _s: staging_mod.nullcontext())
    monkeypatch.setattr(staging_mod, "_record_ready", lambda _s: "ready_ev")
    monkeypatch.setattr(staging_mod, "hold_for_stream", lambda _t, _s: None)
    monkeypatch.setattr(staging_mod, "allocate_send_buffer", lambda n, _dev, **_kw: _FakeCudaTensor((n,)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream())

    stager = PackedChunkStager(buffer_size_bytes=100)

    # Chunk 0 uses 3 slots (each > 100 bytes)
    s0 = stager.stage([("a", _FakeCudaTensor((110,))), ("b", _FakeCudaTensor((110,))), ("c", _FakeCudaTensor((110,)))])
    assert len(s0.wire) == 3
    s0.add_slot_reader(0, "c0_slot0")
    s0.add_slot_reader(1, "c0_slot1")
    s0.add_slot_reader(2, "c0_slot2")

    # Chunk 1 uses ONLY 1 slot -> must wait on c0_slot0 ONLY, keeping c0_slot1 and c0_slot2 pending!
    s1 = stager.stage([("d", _FakeCudaTensor((80,)))])
    assert len(s1.wire) == 1
    assert waited_events == ["c0_slot0"]
    s1.add_slot_reader(0, "c1_slot0")
    waited_events.clear()

    # Chunk 2 uses 2 slots -> slot 0 waits on c1_slot0 AND slot 1 MUST STILL wait on c0_slot1!
    s2 = stager.stage([("e", _FakeCudaTensor((110,))), ("f", _FakeCudaTensor((110,)))])
    assert len(s2.wire) == 2
    assert "c1_slot0" in waited_events
    assert "c0_slot1" in waited_events
    assert "c0_slot2" not in waited_events
    assert stager._pending_slot_readers == {2: ["c0_slot2"]}
    stager.release()
    assert stager._pending_slot_readers == {}


def test_gpt_oss_interleaved_hub_order_eliminates_bias_tail_wire_buffer():
    """Placing biases before down_proj ensures each GPT-OSS layer closes strictly after down_proj with zero bias spillover."""
    layout = ExpertLayout(kind=ExpertLayoutKind.INTERLEAVED_GLU, key_prefix="")
    chunk_tensors = []
    # Scale all tensor byte sizes by 1/1048576 so 1 MiB == 1024 B (simulates 1 GiB strict-crossing rule on CPU).
    scale_cap = 1024
    for layer_idx in range(2):
        hub = to_hub_expert_tensors(
            layout,
            {
                "gate_up_proj": torch.zeros(1013, dtype=torch.uint8),
                "gate_up_proj_bias": torch.zeros(1, dtype=torch.uint8),
                "down_proj": torch.zeros(507, dtype=torch.uint8),
                "down_proj_bias": torch.zeros(1, dtype=torch.uint8),
            },
            device="cpu",
        )
        assert list(hub.keys()) == ["gate_up_proj", "gate_up_proj_bias", "down_proj_bias", "down_proj"]
        chunk_tensors.extend(hub.values())

    groups = plan_packed_groups(chunk_tensors, buffer_size_bytes=scale_cap)
    assert len(groups) == 2
    assert [total for _, total in groups] == [1522, 1522]


def test_broadcast_packed_drains_first_num_buffers_only_and_queues_later_fifo(monkeypatch):
    """For 4 wire buffers on 2 streams, bounded_stream_sync runs only once per stream instead of mid-declaration."""
    synced_streams = []

    class _Stream:
        def __init__(self, idx: int):
            self.idx = idx

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Group:
        def __init__(self):
            self.sent = []

        def broadcast(self, t):
            self.sent.append(int(t.numel()))

        def abort(self):
            pass

    monkeypatch.setattr(pb, "bounded_stream_sync", lambda stream, **kw: synced_streams.append(stream.idx))
    monkeypatch.setattr(pb, "hold_for_stream", lambda _t, _s: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)

    streams = [_Stream(0), _Stream(1)]
    group = _Group()
    buffers = [torch.zeros(n, dtype=torch.uint8) for n in (10, 20, 30, 40)]
    broadcast_packed(buffers, group, streams, ready=None)
    assert synced_streams == [0, 1]
    assert group.sent == [10, 20, 30, 40]


def test_coalesced_dense_bucket_matches_per_rank_shard_concat(monkeypatch):
    rank0_shards = [
        ("norm.weight", torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)),
        ("proj.weight", torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.bfloat16)),
    ]
    rank1_shards = [
        ("norm.weight", torch.tensor([11.0, 12.0, 13.0, 14.0], dtype=torch.bfloat16)),
        ("proj.weight", torch.tensor([[15.0, 16.0], [17.0, 18.0]], dtype=torch.bfloat16)),
    ]

    def fake_all_gather(recv_flat, send_flat, group=None):
        p1 = torch.cat([t.contiguous().view(-1) for _, t in rank1_shards], dim=0)
        recv_flat.copy_(torch.cat([send_flat, p1], dim=0))

    monkeypatch.setattr(weight_push.dist, "all_gather_into_tensor", fake_all_gather)

    emitted = []

    class _Forwarder:
        def send(self, name, tensor, *, owned=False):
            emitted.append((name, tensor.clone(), owned))

    bucket = [(n, t, tuple(t.shape), t.numel()) for n, t in rank0_shards]
    _flush_dense_bucket(bucket, ("grp", 2, torch.bfloat16, "cpu"), _Forwarder())
    assert [n for n, _, _ in emitted] == ["norm.weight", "proj.weight"]
    assert all(owned for _, _, owned in emitted)
    assert torch.equal(emitted[0][1], torch.tensor([1, 2, 3, 4, 11, 12, 13, 14], dtype=torch.bfloat16))
    assert torch.equal(emitted[1][1], torch.tensor([[5, 6], [7, 8], [15, 16], [17, 18]], dtype=torch.bfloat16))

