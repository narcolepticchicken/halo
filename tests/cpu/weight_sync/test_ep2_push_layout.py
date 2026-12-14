"""A warm EP2 push must export the current registrations, including new ties and replacement buffers."""

import weakref

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.trainers.grpo.rollout import weight_push
from tests.common.ep_stubs import ReadyGather, bare_ep_layer
from tests.common.weight_sync import RecordingSender, StockModel


def _layer(value):
    layer = bare_ep_layer(EPGptOssMoELayer, down_proj=torch.tensor([float(value)]))
    layer.ep_config.ep_size = 2
    layer.start_gather_expert_state_dict = lambda **kw: ReadyGather(
        {"experts.down_proj": layer.down_proj.detach()} if kw["retain"] else {}
    )
    return layer


def _push(model):
    timing = {}
    sender = RecordingSender(keep_values=True)
    weight_push.sync_weights_to_client(model, sender, True, True, timings=timing)
    assert len(sender.names) == len(set(sender.names))
    return {item.name: item.value.tolist() for item in sender.params}, timing["ep_setup_cached"]


def test_reshard_rebinds_parameters_and_invalidates_changed_layout(monkeypatch):
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.mlp = _layer(1)
    model.head = nn.Linear(1, 1, bias=False)
    model.head.weight = model.weight
    expert = "mlp.experts.down_proj"
    assert _push(model) == ({expert: [1.0], "weight": [0.0]}, 0)
    old = weakref.ref(model.weight)

    def reshard(module):
        module.weight = nn.Parameter(torch.tensor([2.0]))
        module.mlp.down_proj = nn.Parameter(torch.tensor([3.0]))

    monkeypatch.setattr(weight_push, "reshard_fsdp2_modules", reshard)
    assert _push(model) == ({expert: [3.0], "weight": [2.0], "head.weight": [0.0]}, 1)
    monkeypatch.setattr(weight_push, "reshard_fsdp2_modules", lambda module: None)
    model.head.weight = model.weight
    assert old() is None
    model.head.bias = nn.Parameter(torch.tensor([4.0]))
    assert _push(model) == ({expert: [3.0], "weight": [2.0], "head.bias": [4.0]}, 1)
    model.extra = nn.Parameter(torch.tensor([5.0]))
    assert _push(model) == ({expert: [3.0], "weight": [2.0], "extra": [5.0], "head.bias": [4.0]}, 0)
    model.mlp = _layer(6)
    assert _push(model) == ({expert: [6.0], "weight": [2.0], "extra": [5.0], "head.bias": [4.0]}, 0)


def test_rebound_buffer_still_vetoes_exclusive_ownership():
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.mlp = _layer(1)
    _push(model)
    model.register_buffer("source", torch.tensor([7.0]))
    model.mlp.start_gather_expert_state_dict = lambda **kw: ReadyGather({"experts.down_proj": model.source})

    class Sender(RecordingSender):
        def update_named_param(self, name, data, *, owned=False):
            assert not owned
            super().update_named_param(name, data, owned=owned)

    sender = Sender(keep_values=True)
    weight_push.sync_weights_to_client(model, sender, True, True)
    assert sender.names == ["mlp.experts.down_proj", "weight"]
    assert sender.params[0].value.item() == 7.0


@pytest.mark.parametrize("warm", [False, True])
def test_custom_parameter_iterator_keeps_its_export(monkeypatch, warm):
    model = StockModel("gpt_oss")
    model._weight_conversions = []
    model.mlp = _layer(1)
    if warm:
        _push(model)
    original = model.named_parameters
    monkeypatch.setattr(model, "named_parameters", lambda: ((k, p) for k, p in original() if k != "weight"))
    for _ in range(2):
        assert _push(model) == ({"mlp.experts.down_proj": [1.0]}, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
