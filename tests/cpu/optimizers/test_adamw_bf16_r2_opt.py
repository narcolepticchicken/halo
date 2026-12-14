"""CPU unit tests for Round 2A AdamWBF16 multi-tensor launch width configuration and SM90 selection."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16 as adamw_mod
from halo.optimizers.adamw_bf16 import AdamWBF16, adamw_bf16_optimizer_from_args
from halo.trainers.construction import optimizer_selection


def _make_bf16_model(n_params: int = 3) -> nn.Module:
    layers = [nn.Linear(8, 8, bias=False, dtype=torch.bfloat16) for _ in range(n_params)]
    return nn.Sequential(*layers)


def _dummy_args() -> SimpleNamespace:
    return SimpleNamespace(
        learning_rate=1e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.01,
        optim="adamw_torch",
    )


def test_validate_tensors_per_launch_rejects_invalid_and_accepts_powers_of_two():
    for invalid in (0, -1, 3, 512, True, False, 1.5):
        with pytest.raises(ValueError, match="tensors_per_launch"):
            AdamWBF16([{"params": [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))], "param_names": ["p"]}], tensors_per_launch=invalid)

    for valid in (None, 1, 2, 16, 256):
        opt = AdamWBF16(
            [{"params": [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))], "param_names": ["p"]}],
            tensors_per_launch=valid,
        )
        assert opt._tensors_per_launch_override == valid


def test_capability_set_and_default_launch_width_remain_compatible(monkeypatch):
    expected_caps = frozenset({(10, 0), (10, 3)})
    assert expected_caps == adamw_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES
    adamw_mod._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    # Existing capability table still returns 1 for (9, 0) unless tensors_per_launch is overridden.
    assert adamw_mod._tensors_per_launch(torch.device("cuda", 0)) == 1

    opt_default = AdamWBF16(
        [{"params": [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))], "param_names": ["p"]}]
    )
    opt_override = AdamWBF16(
        [{"params": [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))], "param_names": ["p"]}],
        tensors_per_launch=256,
    )
    assert opt_default._launch_width(torch.device("cuda", 0)) == 1
    assert opt_override._launch_width(torch.device("cuda", 0)) == 256
    adamw_mod._tensors_per_launch.cache_clear()


def test_step_passes_table_size_only_when_override_set(monkeypatch):
    class _FakeCudaParam(torch.nn.Parameter):
        is_cuda = True

    p0 = _FakeCudaParam(torch.zeros(8, dtype=torch.bfloat16))
    p1 = _FakeCudaParam(torch.zeros(8, dtype=torch.bfloat16))
    p2 = _FakeCudaParam(torch.zeros(8, dtype=torch.bfloat16))
    for p in (p0, p1, p2):
        p.grad = torch.ones_like(p)

    calls: list[tuple[int, dict]] = []

    def fake_fused_step(updates, grad_scale, skip, **kwargs):
        calls.append((len(updates), kwargs))

    monkeypatch.setattr(adamw_mod, "_fused_adam_bf16_step", fake_fused_step)
    monkeypatch.setattr(torch.autograd.graph, "increment_version", lambda *_a, **_kw: None)

    opt_default = AdamWBF16(
        [{"params": [p0, p1], "param_names": ["a", "b"]}],
    )
    monkeypatch.setattr(opt_default, "_launch_width", lambda _dev: 2)
    opt_default.step()
    assert calls == [(2, {})]

    calls.clear()
    opt_sm90 = AdamWBF16(
        [{"params": [p0, p1, p2], "param_names": ["a", "b", "c"]}],
        tensors_per_launch=256,
    )
    opt_sm90.step()
    assert calls == [(3, {"table_size": 256})]


def test_adamw_bf16_from_args_logs_override_launch_width(monkeypatch, caplog):
    class _FakeCudaParam(torch.nn.Parameter):
        is_cuda = True

    model = _make_bf16_model(1)
    model[0].weight = _FakeCudaParam(model[0].weight.detach().clone())

    monkeypatch.setattr(adamw_mod, "is_global_main_process", lambda: True)
    with caplog.at_level(logging.INFO, logger=adamw_mod.logger.name):
        opt = adamw_bf16_optimizer_from_args(model, _dummy_args(), [], tensors_per_launch=256)
    assert opt._tensors_per_launch_override == 256
    assert "up to 256 per launch" in caplog.text


def test_build_optimizer_enables_multi_tensor_on_sm90_only(monkeypatch):
    model = _make_bf16_model(1)
    args = _dummy_args()
    cfg = SimpleNamespace(fp32_non_ep_params=False)
    seen: list[int | None] = []

    def fake_from_args(_model, _args, _decay, *, tensors_per_launch=None):
        seen.append(tensors_per_launch)
        return "built"

    monkeypatch.setattr(optimizer_selection, "adamw_bf16_optimizer_from_args", fake_from_args)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    optimizer_selection.build_optimizer(
        model, args, [], bf16_optimizer=True, config=cfg, has_ep_layers=False, get_optimizer_cls_and_kwargs=None
    )
    assert seen[-1] is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    optimizer_selection.build_optimizer(
        model, args, [], bf16_optimizer=True, config=cfg, has_ep_layers=False, get_optimizer_cls_and_kwargs=None
    )
    assert seen[-1] is None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    optimizer_selection.build_optimizer(
        model, args, [], bf16_optimizer=True, config=cfg, has_ep_layers=False, get_optimizer_cls_and_kwargs=None
    )
    assert seen[-1] == 256

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 0))
    optimizer_selection.build_optimizer(
        model, args, [], bf16_optimizer=True, config=cfg, has_ep_layers=False, get_optimizer_cls_and_kwargs=None
    )
    assert seen[-1] == 256
