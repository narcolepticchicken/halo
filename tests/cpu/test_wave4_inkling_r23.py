from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from halo.models.attention import inkling2_projections as proj_mod
from halo.models.families.inkling2_graph import Inkling2BackboneGraphRunner, inkling2_cuda_graph_enabled
from halo.trainers.sft import LoopedSacController


class _DummyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self._packed_projection_widths = (16, 16, 16, 16, 16)


class _DummyDrop(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.attention_dropout = dropout
        self.drop = nn.Dropout(p=dropout)


def test_packed_projection_retains_3_and_5_bases_and_shares_forward(monkeypatch):
    mod = _DummyAttention()
    w = torch.randn(80, 32, dtype=torch.bfloat16)
    x = torch.randn(1, 4, 32, dtype=torch.bfloat16)

    q_calls: list[int] = []
    cast_calls: list[tuple[int, ...]] = []
    fwd_seen_ptrs: dict[int, int] = {}

    monkeypatch.setattr(proj_mod, "supports_frozen_fp8_linear", lambda *_a, **_kw: True)

    def fake_quantize(weight: torch.Tensor):
        q_calls.append(weight.shape[0])
        wq = torch.arange(weight.numel(), dtype=torch.int8).reshape_as(weight).to(torch.float8_e4m3fn) if hasattr(torch, "float8_e4m3fn") else torch.ones_like(weight)
        ws = torch.ones((1, weight.shape[0]), dtype=torch.float32)
        wtq = torch.ones((weight.shape[1], weight.shape[0]), dtype=wq.dtype)
        wts = torch.ones((1, weight.shape[1]), dtype=torch.float32)
        return wq, ws, wtq, wts

    def fake_cast(weight_t: torch.Tensor):
        cast_calls.append(tuple(weight_t.shape))
        return torch.ones_like(weight_t), torch.ones((weight_t.shape[0],), dtype=torch.float32)

    def fake_frozen_linear(inp, w_q, w_s, wt_q, wt_s, fallback_weight=None):
        fwd_seen_ptrs[w_q.shape[0]] = w_q.untyped_storage().data_ptr()
        return inp.new_zeros(*inp.shape[:-1], w_q.shape[0])

    monkeypatch.setattr(proj_mod, "quantize_linear_weight_fp8", fake_quantize)
    monkeypatch.setattr(proj_mod, "cast_fp8_rows", fake_cast)
    monkeypatch.setattr(proj_mod, "frozen_fp8_linear", fake_frozen_linear)

    # Pass 0: 5 bases -> quantizes full matrix once.
    out5 = proj_mod._run_packed_projection(mod, w, x, 5)
    assert out5.shape[-1] == 80
    # Pass 1: 3 bases -> shares forward w_q/w_s storage from 5-base entry and quantizes transpose once.
    out3 = proj_mod._run_packed_projection(mod, w, x, 3)
    assert out3.shape[-1] == 48
    assert fwd_seen_ptrs[48] == fwd_seen_ptrs[80]

    # Repeat alternating passes: zero additional quantize or cast_fp8_rows calls!
    for _ in range(4):
        proj_mod._run_packed_projection(mod, w, x, 5)
        proj_mod._run_packed_projection(mod, w, x, 3)

    assert q_calls == [80]
    assert cast_calls == [(32, 48)]
    assert len(mod._packed_fp8_cache) == 2

    # Different weight storage pointer evicts stale entries cleanly.
    w2 = torch.randn(80, 32, dtype=torch.bfloat16)
    proj_mod._run_packed_projection(mod, w2, x, 5)
    assert len(q_calls) == 2
    assert all(k[1] == w2.data_ptr() for k in mod._packed_fp8_cache)


def test_deterministic_ckpt_sets_preserve_rng_state():
    class _Layer(nn.Module):
        def __init__(self, dropout: float = 0.0):
            super().__init__()
            self.gradient_checkpointing = True
            self.drop = nn.Dropout(p=dropout)

    def _make_ctrl(dropout: float) -> tuple[LoopedSacController, _Layer]:
        layer = _Layer(dropout)
        m = nn.Module()
        m.config = SimpleNamespace(attention_dropout=0.0, num_hidden_layers=1)
        m.add_module("layer0", layer)
        with (
            mock.patch("halo.trainers.sft.base_transformers_model", return_value=m),
            mock.patch("halo.trainers.sft.plan_layers", return_value=[layer]),
            mock.patch("halo.trainers.sft.looped_visit_schedule", return_value=()),
        ):
            return LoopedSacController(m), layer

    seen: list[bool] = []

    def fake_ckpt(fn, *args, use_reentrant=True, preserve_rng_state=True, **kwargs):
        seen.append(bool(preserve_rng_state))
        return fn(*args)

    ctrl, layer = _make_ctrl(0.0)
    assert ctrl._deterministic_ckpt is True
    wrapped = ctrl._wrap_checkpoint_func(layer, fake_ckpt)
    layer.train()
    out = wrapped(lambda z: z + 1, torch.ones(2))
    assert torch.equal(out, torch.full((2,), 2.0))
    assert seen == [False]

    ctrl_drop, layer_drop = _make_ctrl(0.1)
    assert ctrl_drop._deterministic_ckpt is False
    seen.clear()
    wrapped_drop = ctrl_drop._wrap_checkpoint_func(layer_drop, fake_ckpt)
    layer_drop.train()
    wrapped_drop(lambda z: z + 1, torch.ones(2))
    assert seen == [True]


def test_graph_runner_cpu_and_env_guard(monkeypatch):
    m = nn.Linear(4, 4)
    runner = Inkling2BackboneGraphRunner(m)
    x = torch.randn(1, 2, 4)
    pos = torch.arange(2).unsqueeze(0)
    assert (
        runner.run(
            inputs_embeds=x,
            position_ids=pos,
            causal_mask_mapping={"full_attention": None, "sliding_attention": None, "linear_attention": None},
            relative_distance_mapping={},
            run_eager_backbone=lambda *a: a[0],
            sliding_window=None,
        )
        is None
    )
    assert inkling2_cuda_graph_enabled() is True
    monkeypatch.setenv("HALO_INKLING_CUDA_GRAPH", "0")
    assert inkling2_cuda_graph_enabled() is False
