from __future__ import annotations

import importlib
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import triton.language as tl
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_sink_scale_transpose_and_gate_mul,
)
from halo.kernels.lowp.frozen_fp8 import (
    clear_fp8_w_t_cache,
    maybe_get_cached_w_t,
    set_fp8_w_t_cache_budget_bytes,
)
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map
from halo.kernels.relative_logit_attention import (
    compute_first_keys,
    compute_last_queries,
    relative_logit_attention_factorized,
)
from halo.trainers.sft import LoopedSacController


@contextmanager
def _bf16_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        yield
        return
    interp = importlib.import_module("triton.runtime.interpreter")
    dot = interp.interpreter_builder.create_dot
    cast = interp.interpreter_builder.cast_impl

    def bf16_dot(a, b, acc, *options):
        if a.dtype == b.dtype == tl.float32:
            return dot(a, b, acc, *options)
        assert a.dtype == b.dtype == tl.bfloat16 and acc.dtype == tl.float32
        return dot(cast(a, tl.float32), cast(b, tl.float32), acc, *options)

    def bf16_cast(src, dst):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return interp.TensorHandle(bits, tl.bfloat16)
        return cast(src, dst)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interp.interpreter_builder, "create_dot", bf16_dot)
        patch.setattr(interp.interpreter_builder, "cast_impl", bf16_cast)
        yield


def test_looped_sac_retains_partial_visits_at_16384_within_budget():
    torch.manual_seed(191)
    cfg = Inkling2LoopTextConfig(
        vocab_size=200058,
        unpadded_vocab_size=200058,
        hidden_size=2304,
        intermediate_size=1152,
        moe_intermediate_size=1152,
        num_hidden_layers=24,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=24,
        swa_num_key_value_heads=8,
        swa_head_dim=128,
        sliding_window_size=1024,
        rel_extent=1024,
        d_rel=16,
        num_experts=128,
        num_experts_per_tok=8,
        loop_num_passes=3,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        layer_types=["sliding_attention" if i % 6 != 5 else "full_attention" for i in range(24)],
    )

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *args, **kwargs: torch.utils.checkpoint.checkpoint(
                fn, *args, use_reentrant=True, **kwargs
            )
            self.w = nn.Parameter(torch.randn(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.w.sum() * 0.0

    layers = nn.ModuleList([_DummyLayer() for _ in range(24)])
    model = nn.Module()
    model.config = cfg
    model.model = SimpleNamespace(layers=layers)
    model.layers = layers
    for i, layer in enumerate(layers):
        model.add_module(f"layer_{i}", layer)

    gib = 1024**3
    peak_bytes = 42 * gib
    reserved_bytes = 43 * gib
    reader = MemoryReader(
        allocated=lambda: 25 * gib,
        peak=lambda: peak_bytes,
        reserved_peak=lambda: reserved_bytes,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    with (
        mock.patch("halo.models.gradient_checkpointing_plan.plan_layers", return_value=list(layers)),
        mock.patch("halo.trainers.sft.plan_layers", return_value=list(layers)),
        mock.patch("halo.trainers.sft.base_transformers_model", return_value=SimpleNamespace(config=cfg)),
    ):
        controller = LoopedSacController(
            model, reader=reader, total_device_bytes=141 * gib, memory_fraction=1.0, cuda_sync=False
        )
    controller.before_forward({"input_ids": torch.zeros((1, 16384), dtype=torch.long)})
    assert controller.preflight is not None
    assert controller.preflight.force_full_checkpoint is True
    assert controller.preflight.offload_checkpoint_inputs is False
    controller.before_forward({"input_ids": torch.zeros((1, 16384), dtype=torch.long)})
    assert controller._measuring is True
    for spec in controller.schedule:
        controller._recompute_bytes[spec.visit_index] = 2 * gib
        controller._forward_inputs[spec.visit_index] = int(0.1 * gib)
        controller._replay_ns[spec.visit_index] = 10_000_000
    controller.after_backward()
    assert controller.plan is not None
    # Partial retention must be unlocked within the 85% safety budget (119.85 GiB - 42 GiB -> ~40 visits)
    assert 20 <= controller.plan.retained_count < 48
    assert controller.plan.predicted_peak_bytes <= controller.preflight.budget_bytes
    set_fp8_w_t_cache_budget_bytes(0)
    clear_fp8_w_t_cache()
    assert maybe_get_cached_w_t(torch.empty((2, 8, 8), dtype=torch.uint8)) is None


def test_r19_ops_and_rla_basis_reuse_parity():
    torch.manual_seed(192)
    b, q, h, d = 1, 32, 24, 128
    x = torch.randn((b, q, h, d), dtype=torch.bfloat16, requires_grad=True)
    scale = torch.randn((h, d), dtype=torch.bfloat16, requires_grad=True)
    out = fused_l2_clip(x, scale, 8.0)
    out.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(scale.grad).all()

    ob = torch.randn((b, h, q, d), dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((b, h, q), dtype=torch.float32, requires_grad=True)
    sinks = torch.randn((b, h, q, 1), dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn((b, q, h * d), dtype=torch.bfloat16, requires_grad=True)
    y = fused_sink_scale_transpose_and_gate_mul(ob, lse, sinks, gate)
    y.sum().backward()
    assert y.shape == (b, q, h, d) and torch.isfinite(ob.grad).all()

    if os.environ.get("TRITON_INTERPRET") == "1":
        # Verify Triton L2Clip & SinkScaleGate kernels under TRITON_INTERPRET=1
        src = torch.randn((16, 2304), dtype=torch.bfloat16, requires_grad=True)
        perm = torch.arange(16, dtype=torch.long)
        inv_map = build_inv_map(perm, 16, 1)
        g_out = MoEGatherPermute.apply(src, perm, inv_map)
        g_out.sum().backward()
        assert torch.allclose(g_out, src) and torch.allclose(src.grad, torch.ones_like(src))

        exp_out = torch.randn((16, 2304), dtype=torch.bfloat16, requires_grad=True)
        wt = torch.rand((16,), dtype=torch.bfloat16, requires_grad=True)
        perm_u = torch.arange(8, dtype=torch.long).repeat_interleave(2)
        inv_u = build_inv_map(perm_u, 8, 2)
        u_out = MoEWeightedUnpermute.apply(exp_out, wt, perm_u, inv_u)
        u_out.sum().backward()
        assert u_out.shape == (8, 2304) and torch.isfinite(exp_out.grad).all()

        with _bf16_interpreter():
            q_r = torch.randn(1, 6, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            k_r = torch.randn(1, 2, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            v_r = torch.randn(1, 2, 96, 32, dtype=torch.bfloat16, requires_grad=True)
            rel_r = (torch.randn(1, 96, 6, 16) / 4).bfloat16().requires_grad_(True)
            proj_r = (torch.randn(16, 32) / 4).bfloat16()
            pos = torch.arange(96).unsqueeze(0)
            fk = compute_first_keys(pos, 32, 1, 96)
            lq = compute_last_queries(pos, 1, 96)
            out_r, _ = relative_logit_attention_factorized(
                q_r, k_r, v_r, rel_r, proj_r, pos, None, 32**-0.5, sliding_window=32, first_keys=fk, last_queries=lq
            )
            out_r.sum().backward()
            assert torch.isfinite(q_r.grad).all() and torch.isfinite(rel_r.grad).all()
