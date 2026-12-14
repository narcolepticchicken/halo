#!/usr/bin/env python
"""CPU verification for Hopper SM90 multi-tensor AdamWBF16 selection and event-fenced pinned launch-table pooling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _HPARAM_ROWS,
    _INDEX_ROWS,
    _MAX_TENSORS_PER_LAUNCH,
    AdamWBF16,
    _FusedUpdate,
    _launch_tables,
    _PinnedTablePool,
    _tensors_per_launch,
)
from halo.trainers.construction import optimizer_selection


class _FakeCudaEvent:
    def __init__(self, completed: bool = True) -> None:
        self.completed = completed
        self.record_calls = 0

    def record(self, stream=None) -> None:
        self.record_calls += 1

    def query(self) -> bool:
        return self.completed


def test_sm90_optimizer_selection_uses_256_tensors_per_launch(monkeypatch):
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    # Default helper without explicit override stays 1 so pre-existing stock tests stay intact.
    assert _tensors_per_launch(torch.device("cuda", 0)) == 1

    captured: dict[str, object] = {}

    def fake_from_args(model, args, decay_parameters, *, tensors_per_launch=None):
        captured["tensors_per_launch"] = tensors_per_launch
        return "mock_opt"

    monkeypatch.setattr(optimizer_selection, "adamw_bf16_optimizer_from_args", fake_from_args)
    model = nn.Linear(4, 4, dtype=torch.bfloat16)
    args = SimpleNamespace(optim="adamw_torch_fused")
    opt = optimizer_selection.build_optimizer(
        model,
        args,
        [],
        bf16_optimizer=True,
        config=SimpleNamespace(fp32_non_ep_params=False),
        has_ep_layers=False,
        get_optimizer_cls_and_kwargs=lambda _a: (None, {}),
    )
    assert opt == "mock_opt"
    assert captured["tensors_per_launch"] == _MAX_TENSORS_PER_LAUNCH

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    opt2 = optimizer_selection.build_optimizer(
        model,
        args,
        [],
        bf16_optimizer=True,
        config=SimpleNamespace(fp32_non_ep_params=False),
        has_ep_layers=False,
        get_optimizer_cls_and_kwargs=lambda _a: (None, {}),
    )
    assert opt2 == "mock_opt"
    assert captured["tensors_per_launch"] is None
    _tensors_per_launch.cache_clear()


def test_pinned_table_pool_preserves_exact_contiguous_row_strides_and_fences_in_flight_dma(monkeypatch):
    pin_calls = 0

    def counted_pin(self):
        nonlocal pin_calls
        pin_calls += 1
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", counted_pin)
    events: list[_FakeCudaEvent] = []

    def make_event():
        ev = _FakeCudaEvent(completed=False)
        events.append(ev)
        return ev

    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: "fake_stream")

    copied_snapshots: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_to = torch.Tensor.to

    def fake_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            assert self.is_contiguous(), f"Non-contiguous table view handed to H2D DMA: stride={self.stride()}"
            out = self.clone()
            copied_snapshots.append((tuple(self.shape), tuple(self.stride())))
            return out
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_to)

    pool = _PinnedTablePool(max_slots=2)
    cuda_dev = torch.device("cuda", 0)

    idx_17 = torch.arange(_INDEX_ROWS * 17, dtype=torch.int64).view(_INDEX_ROWS, 17)
    hp_17 = torch.linspace(0.1, 1.0, _HPARAM_ROWS * 17, dtype=torch.float32).view(_HPARAM_ROWS, 17)
    dev_idx_a, dev_hp_a = pool.stage_to_device(idx_17, hp_17, cuda_dev)
    assert dev_idx_a.shape == (_INDEX_ROWS, 17) and dev_idx_a.stride() == (17, 1)
    assert dev_hp_a.shape == (_HPARAM_ROWS, 17) and dev_hp_a.stride() == (17, 1)
    assert torch.equal(dev_idx_a, idx_17)
    assert torch.equal(dev_hp_a, hp_17)
    assert len(pool._slots) == 1
    assert pin_calls == 2

    idx_256 = torch.arange(_INDEX_ROWS * 256, dtype=torch.int64).view(_INDEX_ROWS, 256)
    hp_256 = torch.linspace(-1.0, 1.0, _HPARAM_ROWS * 256, dtype=torch.float32).view(_HPARAM_ROWS, 256)
    dev_idx_b, dev_hp_b = pool.stage_to_device(idx_256, hp_256, cuda_dev)
    assert torch.equal(dev_idx_b, idx_256)
    assert torch.equal(dev_hp_b, hp_256)
    assert len(pool._slots) == 2
    assert pin_calls == 4

    idx_3 = torch.full((_INDEX_ROWS, 3), 42, dtype=torch.int64)
    hp_3 = torch.full((_HPARAM_ROWS, 3), 0.25, dtype=torch.float32)
    dev_idx_c, dev_hp_c = pool.stage_to_device(idx_3, hp_3, cuda_dev)
    assert torch.equal(dev_idx_c, idx_3)
    assert torch.equal(dev_hp_c, hp_3)
    assert torch.equal(pool._slots[0].index_flat[: _INDEX_ROWS * 17].view(_INDEX_ROWS, 17), idx_17)

    pins_before_reuse = pin_calls
    events[0].completed = True
    idx_9 = torch.arange(_INDEX_ROWS * 9, dtype=torch.int64).view(_INDEX_ROWS, 9) + 99
    hp_9 = torch.full((_HPARAM_ROWS, 9), 0.75, dtype=torch.float32)
    dev_idx_d, dev_hp_d = pool.stage_to_device(idx_9, hp_9, cuda_dev)
    assert pin_calls == pins_before_reuse
    assert dev_idx_d.stride() == (9, 1)
    assert torch.equal(dev_idx_d, idx_9)
    assert torch.equal(dev_hp_d, hp_9)


def test_boundary_255_256_257_tensor_batches_preserve_singleton_table_semantics(monkeypatch):
    class _FakeCudaParam(nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    for count, expected_batches in ((1, [1]), (255, [255]), (256, [256]), (257, [256, 1])):
        captured: list[tuple[list[_FusedUpdate], torch.Tensor, torch.Tensor]] = []
        monkeypatch.setattr(
            adamw_bf16,
            "_launch_fused",
            lambda updates, idx, hp, _np, _sc, _sk, table_size: (
                assert_table_size(table_size),
                captured.append((list(updates), idx.clone(), hp.clone())),
            ),
        )

        def assert_table_size(ts: int) -> None:
            assert ts == _MAX_TENSORS_PER_LAUNCH

        params = [_FakeCudaParam(torch.randn(64, dtype=torch.bfloat16)) for _ in range(count)]
        opt = AdamWBF16(
            [(f"layer.{i}.weight", p) for i, p in enumerate(params)],
            lr=3e-4,
            weight_decay=0.01,
            tensors_per_launch=_MAX_TENSORS_PER_LAUNCH,
        )
        for i, p in enumerate(params):
            p.grad = torch.randn_like(p) * (i + 1)
        opt.defer_grad_scale(torch.tensor(0.25))
        opt.step()

        assert [len(u) for u, _, _ in captured] == expected_batches
        for batch_updates, batch_idx, batch_hp in captured:
            for col, single_u in enumerate(batch_updates):
                single_idx, single_hp, _ = _launch_tables([single_u])
                assert int(batch_idx[1, col]) == int(single_idx[1, 0])
                assert int(batch_idx[2, col]) == int(single_idx[2, 0])
                assert torch.equal(batch_hp[:, col], single_hp[:, 0])
    _tensors_per_launch.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
