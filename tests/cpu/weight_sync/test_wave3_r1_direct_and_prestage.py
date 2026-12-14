#!/usr/bin/env python
"""CPU regression checks for Wave-3 GPT-OSS direct-to-wire interleave, dense tail prestaging, and bias kernels."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.kernels import moe_segmented_bias
from halo.models.moe.expert_layout import ExpertLayoutKind, interleave_gate_up
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime import collectives
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.expert_stream import Bank, ExpertStream
from halo.weight_sync.staging import PackedChunkStager


def test_moe_segmented_bias_kernels_do_not_specialize_row_counts(subtests):
    rows = (
        (moe_segmented_bias._segmented_row_sum_kernel, "n_rows"),
        (moe_segmented_bias._moe_segmented_bias_add_fwd_kernel, "n_rows"),
        (moe_segmented_bias._fused_gptoss_biased_glu_fwd_kernel, "n_rows"),
        (moe_segmented_bias._fused_gptoss_biased_glu_bwd_kernel, "n_rows"),
    )
    for kernel, arg in rows:
        if not hasattr(kernel, "params"):
            # macOS CPU venv lacks real Triton JIT; verified on Linux CUDA container.
            continue
        name = getattr(getattr(kernel, "fn", kernel), "__name__", str(kernel))
        with subtests.test(f"{name}-{arg}"):
            params = {p.name: p for p in kernel.params}
            assert params[arg].do_not_specialize


def test_direct_interleave_to_preplaced_slice_bit_exact_and_no_redundant_copy(monkeypatch):
    raw_g = torch.tensor(
        [[[0x0000, 0x8000, 0x7FC1], [0x0001, 0x8001, 0x3F80]]],
        dtype=torch.uint16,
    ).view(torch.bfloat16)
    raw_u = torch.tensor(
        [[[0x8000, 0x0000, 0xFFC1], [0x8002, 0x0002, 0x4040]]],
        dtype=torch.uint16,
    ).view(torch.bfloat16)
    peer_slice = interleave_gate_up(
        torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=torch.bfloat16),
        torch.tensor([[[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]]], dtype=torch.bfloat16),
    )

    for dst in (0, 1):
        ranks = [0, 1]
        peer_rank = 1 - dst
        wire_buf = torch.empty((2, 2, 6), dtype=torch.bfloat16)
        local_slice = wire_buf[dst : dst + 1]
        interleave_gate_up(raw_g, raw_u, out=local_slice)

        assert not collectives._is_destination(wire_buf, local_slice, tuple(wire_buf.shape))
        assert collectives._is_preplaced_destination(wire_buf, local_slice, tuple(wire_buf.shape), dst)
        assert not collectives._is_preplaced_destination(wire_buf, local_slice, tuple(wire_buf.shape), peer_rank)

        copy_calls = {"n": 0}
        orig_copy = torch.Tensor.copy_

        def spy_copy(self_t, src_t, *args, _cc=copy_calls, _oc=orig_copy, **kwargs):
            _cc["n"] += 1
            return _oc(self_t, src_t, *args, **kwargs)

        monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g=None, _r=ranks: list(_r))
        monkeypatch.setattr(dist, "get_rank", lambda _g=None, _d=dst: _d)
        monkeypatch.setattr(
            dist,
            "broadcast",
            lambda buf, src, group=None, _ps=peer_slice: buf.__setitem__(
                slice(None), _ps.view(-1).view(torch.uint8)
            ),
        )
        monkeypatch.setattr(torch.Tensor, "copy_", spy_copy)

        got = collectives.gather_cat_to_rank(
            local_slice, None, 2, dst=dst, receive=True, out=wire_buf, allow_preplaced=True
        )
        assert got is wire_buf
        assert copy_calls["n"] == 0, "preplaced slice must skip redundant local copy_"
        expected = (
            [interleave_gate_up(raw_g, raw_u), peer_slice]
            if dst == 0
            else [peer_slice, interleave_gate_up(raw_g, raw_u)]
        )
        assert torch.equal(wire_buf.view(torch.uint16), torch.cat(expected, dim=0).view(torch.uint16))


def test_gather_ahead_2_and_delayed_reader_wire_target():
    shapes = ((2, 4, 6), (2, 3, 4), (2, 6), (2, 4))
    keys = ("gate_up_proj", "gate_up_proj_bias", "down_proj_bias", "down_proj")
    banks_24 = tuple(
        Bank(f"model.layers.{layer}.mlp.experts.{k}", shapes[j], torch.bfloat16)
        for layer in range(24)
        for j, k in enumerate(keys)
    )
    stream_ok = ExpertStream(banks_24, limit=183)
    assert len(stream_ok.group_last) == 24
    assert stream_ok.window_fits(1)
    assert stream_ok.window_fits(2)
    assert not stream_ok.window_fits(3)

    # Delayed reader event must be returned inside GatherDestination.after when slot 0 wraps at group 3.
    stream_ok.device = torch.device("cpu")
    fake_reader = object()
    for g in range(3):
        stream_ok.readers[g] = fake_reader if g == 0 else None
        stream_ok.queued = g + 1
    dest3 = stream_ok.wire_target(3)
    assert dest3 is not None
    assert fake_reader in dest3.after

    stream_25 = ExpertStream(banks_24, limit=144)
    assert len(stream_25.group_last) > 24
    assert stream_25.window_fits(1)
    assert not stream_25.window_fits(2)


def test_start_gather_direct_interleave_with_dummy_ep(monkeypatch):
    class _DummyEP(EPGatherMixin):
        FAMILY = GPT_OSS
        ep_config = SimpleNamespace(ep_size=2, dispatch_ep_group="ep", process_group="ep")
        expert_tp_size = 1
        expert_tp_group = None
        expert_lora_scaling = 1.0
        has_expert_lora = False
        _expert_lora_attrs = frozenset()

        def __init__(self):
            self.gate_proj_gmm = torch.nn.Parameter(torch.randn(1, 4, 3, dtype=torch.bfloat16))
            self.up_proj_gmm = torch.nn.Parameter(torch.randn(1, 4, 3, dtype=torch.bfloat16))
            self.gate_proj_gmm_bias = torch.nn.Parameter(torch.randn(1, 3, dtype=torch.bfloat16))
            self.up_proj_gmm_bias = torch.nn.Parameter(torch.randn(1, 3, dtype=torch.bfloat16))
            self.down_proj = torch.nn.Parameter(torch.randn(1, 3, 4, dtype=torch.bfloat16))
            self.down_proj_bias = torch.nn.Parameter(torch.randn(1, 4, dtype=torch.bfloat16))

        def _base_expert_named_params(self):
            return [
                ("gate_proj_gmm", self.gate_proj_gmm),
                ("up_proj_gmm", self.up_proj_gmm),
                ("gate_proj_gmm_bias", self.gate_proj_gmm_bias),
                ("up_proj_gmm_bias", self.up_proj_gmm_bias),
                ("down_proj", self.down_proj),
                ("down_proj_bias", self.down_proj_bias),
            ]

    layer = _DummyEP()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g=None: [0, 1])
    monkeypatch.setattr(dist, "get_rank", lambda _g=None: 0)
    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.gather.group_holds_rank", lambda _g, r: r in (0, 1))
    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.gather.get_global_rank", lambda: 0)

    seen_preplaced: list[frozenset[str]] = []
    orig_gather = EPGatherMixin.gather_expert_tensors

    def spy_gather(self_obj, local, *, retain=True, dst=None, into=None, preplaced_keys=frozenset()):
        seen_preplaced.append(preplaced_keys)
        return dict(into)

    monkeypatch.setattr(EPGatherMixin, "gather_expert_tensors", spy_gather)
    dest = collectives.GatherDestination(
        views={
            "gate_up_proj": torch.empty((2, 4, 6), dtype=torch.bfloat16),
            "gate_up_proj_bias": torch.empty((2, 6), dtype=torch.bfloat16),
            "down_proj": torch.empty((2, 3, 4), dtype=torch.bfloat16),
            "down_proj_bias": torch.empty((2, 4), dtype=torch.bfloat16),
        },
        after=(),
    )
    out = layer.start_gather_expert_state_dict(device="cpu", retain=True, dst=0, destination=dest).finish()
    assert seen_preplaced == [frozenset({"gate_up_proj", "gate_up_proj_bias"})]
    assert set(out) == {"experts.gate_up_proj", "experts.gate_up_proj_bias", "experts.down_proj", "experts.down_proj_bias"}
    monkeypatch.setattr(EPGatherMixin, "gather_expert_tensors", orig_gather)
    assert ExpertLayoutKind.INTERLEAVED_GLU.value == "interleaved_glu"


def test_prestage_pending_tail_stages_once_and_declares_nothing(monkeypatch):
    monkeypatch.setattr(VLLMWeightSyncClient, "check_server", lambda *a, **k: None)
    client = VLLMWeightSyncClient("http://127.0.0.1:9999")
    tail = [("lm_head.weight", torch.randn(4, 4))]
    client._update_open = True
    client._owns_stager = True
    client._sync_device = SimpleNamespace(type="cuda")
    client._co_load_groups = ()
    client._param_buffer = tail
    client._snapshot_event = None
    client._experts = SimpleNamespace(call=object(), sent=4, banks=(1, 2, 3, 4))

    stager = PackedChunkStager(buffer_size_bytes=1024)
    stage_calls = {"n": 0}
    rpc_calls = {"n": 0}

    def fake_stage(chunk):
        stage_calls["n"] += 1
        return stager.stage(chunk)

    monkeypatch.setattr(client, "_stage_dense_chunk", fake_stage)
    monkeypatch.setattr(client, "_start_collective_rpc", lambda *a, **k: rpc_calls.__setitem__("n", rpc_calls["n"] + 1))

    client.prestage_pending_tail()
    assert stage_calls["n"] == 1
    assert rpc_calls["n"] == 0, "prestage must never declare /update_weights before consensus"
    assert client._prestaged is not None and client._prestaged[0] is tail

    # Idempotent if called again on the same tail, and stage_chunk_for_send reuses without re-staging.
    client.prestage_pending_tail()
    assert stage_calls["n"] == 1
    reused = client.stage_chunk_for_send(tail)
    assert reused is not None
    assert stage_calls["n"] == 1
