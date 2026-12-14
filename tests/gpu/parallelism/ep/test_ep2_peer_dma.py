#!/usr/bin/env python
"""Two CUDA trainers replay fresh EP2 banks into a slow wire reader across slot wraps and pushes."""

import json
import os

import torch
from torch import nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.expert_stream import release_peer_ring
from halo.weight_sync.staging import PackedChunkStager
from tests.common.ep_stubs import bare_ep_layer, signed_zero_nan
from tests.common.harness import gpu_test_main
from tests.common.weight_sync import StockModel, offline_client

_LAYERS = 23
_H, _M = 64, 96
# Exactly at the threshold after both biases. The down bank closes the group.
_LIMIT = 2 * torch.bfloat16.itemsize * (_H * 2 * _M + 2 * _M + _H)


class _Receiver:
    def __init__(self, device):
        self.device = device
        self.aborted = False
        self.requests = []
        self.declarations = []
        self.wires = []

    def request(self, method, path, **kwargs):
        self.requests.append(path)
        if path == "/update_weights":
            body = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
            self.declarations.append(body["update_info"])

    def broadcast(self, wire):
        if not self.wires:
            # Hold the first reader while the host issues enough layers to wrap the ring.
            torch.cuda._sleep(100_000_000)
        self.wires.append(wire.clone())

    def abort(self):
        self.aborted = True


def _model(ctx):
    config = EPConfig(ep_size=2, stage_world_size=2, nvlink_domain_size=2, experts_fsdp_managed=False)
    config.finalize_expert_assignment(2)
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.weight = nn.Parameter(torch.empty(7, device=ctx.device, dtype=torch.bfloat16))
    model.layers = nn.ModuleList(nn.Module() for _ in range(_LAYERS))

    def shard(*shape):
        # A contiguous shard whose data pointer is not the allocation base.
        return torch.empty(2, *shape, device=ctx.device, dtype=torch.bfloat16)[1:]

    for layer in model.layers:
        layer.mlp = bare_ep_layer(
            EPGptOssMoELayer,
            gate_proj_gmm=shard(_H, _M),
            up_proj_gmm=shard(_H, _M),
            gate_proj_gmm_bias=shard(_M),
            up_proj_gmm_bias=shard(_M),
            down_proj_bias=shard(_H),
            down_proj=shard(_M, _H),
        )
        layer.mlp.ep_config = config
    return model


@torch.no_grad()
def _load_shards(model, rank, step):
    """Build the reference in receiver order first, then split it into this rank's live parameters."""
    rng = torch.Generator().manual_seed(103 + step)

    def bank(*shape):
        return torch.stack([signed_zero_nan(torch.randn(*shape, generator=rng)) for _ in range(2)])

    names, shapes, wires = [], [], []
    for index, layer in enumerate(model.layers):
        banks = {
            "gate_up_proj": bank(_H, 2 * _M),
            "gate_up_proj_bias": bank(2 * _M),
            "down_proj_bias": bank(_H),
            "down_proj": bank(_M, _H),
        }
        for name, tensor in banks.items():
            names.append(f"layers.{index}.mlp.experts.{name}")
            shapes.append(list(tensor.shape))
            local = tensor[rank : rank + 1]
            if name.startswith("gate_up_proj"):
                suffix = name.removeprefix("gate_up_proj")
                getattr(layer.mlp, f"gate_proj_gmm{suffix}").copy_(local[..., ::2])
                getattr(layer.mlp, f"up_proj_gmm{suffix}").copy_(local[..., 1::2])
            else:
                getattr(layer.mlp, name).copy_(local)
        wires.append(torch.cat([t.flatten().view(torch.uint8) for t in banks.values()]))
    dense = torch.randn(model.weight.shape, generator=rng, dtype=torch.bfloat16)
    model.weight.copy_(dense)
    names.append("weight")
    shapes.append(list(dense.shape))
    metadata = {"names": names, "shapes": shapes, "dtype_names": ["bfloat16"] * len(names)}
    return metadata, [*wires, dense.view(torch.uint8)]


@gpu_test_main(exact_world_size=2, prefix="ep2_peer_dma")
def run(ctx):
    os.environ["HALO_WEIGHT_SYNC_TIMING_LOG"] = "1"
    os.environ.pop("HALO_WEIGHT_SYNC_GATHER_AHEAD", None)
    os.environ.pop("HALO_WEIGHT_SYNC_CHUNK_MB", None)
    model = _model(ctx)
    sender = None
    if ctx.rank == 0:
        receiver = _Receiver(ctx.device)
        sender = offline_client(TrlVLLMClient, whole_layer_ep2=True)
        sender.sync_device = ctx.device
        sender._stager = PackedChunkStager(_LIMIT)
        sender._transport = receiver
        sender.request = receiver.request
        ctx.on_teardown(sender.close_http_session)
    checks = {}
    try:
        for step in range(3):
            metadata, expected = _load_shards(model, ctx.rank, step)
            timings = {}
            sync_weights_to_client(model, sender, ctx.rank == 0, True, timings=timings)
            if sender is None:
                continue
            if step:  # Push zero learns the declaration.
                checks[f"ipc_wrap_{step}"] = (
                    timings.get("expert_peer_layers") == _LAYERS
                    and timings.get("expert_direct_groups") == _LAYERS
                    and 6 < timings["client_sender_slots"] < _LAYERS
                )
                checks[f"declaration_{step}"] = receiver.requests == [
                    "/pause",
                    "/start_weight_update",
                    "/update_weights",
                    "/finish_weight_update",
                    "/resume",
                ] and receiver.declarations == [metadata]
                checks[f"full_bytes_{step}"] = len(receiver.wires) == len(expected) and all(
                    torch.equal(wire.cpu(), ref) for wire, ref in zip(receiver.wires, expected, strict=True)
                )
            receiver.requests.clear()
            receiver.declarations.clear()
            receiver.wires.clear()
    finally:
        release_peer_ring()
    return {"checks": ctx.broadcast_checks(checks)}


if __name__ == "__main__":
    run()
