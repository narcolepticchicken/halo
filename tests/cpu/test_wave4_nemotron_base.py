"""Wave-4 baseline parity tests moved out of pre-existing immutable test files."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.grouped_mm import grouped_mm
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import (
    UPSTREAM_APPLY_MASK_TO_PADDING_STATES,
    UPSTREAM_MAMBA2_CHUNK_SCAN,
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_GATED_FORWARD,
    apply_nemotron_h_patches,
)
from halo.optimizers.adamw_bf16 import _MAX_TENSORS_PER_LAUNCH, AdamWBF16, _tensors_per_launch
from halo.trainers.construction.optimizer_selection import build_optimizer


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)
    return mat_a, mat_b, offs


def test_frozen_expert_weight_does_not_save_activation_tensor(monkeypatch):
    """Under LoRA, frozen expert weights skip saving mat_a while preserving exact input gradients."""
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    mat_a_ref, mat_b_ref, offs = _inputs()
    out_ref = grouped_mm(mat_a_ref, mat_b_ref, offs=offs)
    out_ref.float().sum().backward()

    mat_a = mat_a_ref.detach().clone().requires_grad_(True)
    mat_b = mat_b_ref.detach().clone().requires_grad_(False)
    saved: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append(t), t)[1],
        lambda t: t,
    ):
        out = grouped_mm(mat_a, mat_b, offs=offs)
    assert all(t.data_ptr() != mat_a.data_ptr() for t in saved), "frozen mat_b must not save mat_a for backward"
    out.float().sum().backward()
    assert mat_b.grad is None
    torch.testing.assert_close(mat_a.grad, mat_a_ref.grad, atol=0.0, rtol=0.0)


def test_frozen_input_does_not_save_weight_tensor(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)
    mat_a_ref, mat_b_ref, offs = _inputs()
    out_ref = grouped_mm(mat_a_ref, mat_b_ref, offs=offs)
    out_ref.float().sum().backward()

    mat_a = mat_a_ref.detach().clone().requires_grad_(False)
    mat_b = mat_b_ref.detach().clone().requires_grad_(True)
    saved: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append(t), t)[1],
        lambda t: t,
    ):
        out = grouped_mm(mat_a, mat_b, offs=offs)
    assert all(t.data_ptr() != mat_b.data_ptr() for t in saved), "frozen mat_a must not save mat_b for backward"
    out.float().sum().backward()
    assert mat_a.grad is None
    torch.testing.assert_close(mat_b.grad, mat_b_ref.grad, atol=0.0, rtol=0.0)


def test_the_scan_kernel_switch_falls_back_cleanly(monkeypatch):
    generator = torch.Generator().manual_seed(1234 + 13)
    heads, head_dim, groups, state_size, chunk_size = 8, 8, 2, 8, 8
    inputs = {
        "hidden_states": torch.randn(1, 13, heads, head_dim, generator=generator),
        "dt": torch.randn(1, 13, heads, generator=generator) - 3.0,
        "B": torch.randn(1, 13, groups, state_size, generator=generator),
        "C": torch.randn(1, 13, groups, state_size, generator=generator),
    }
    args = {
        "A": -0.1 * torch.arange(1, heads + 1, dtype=torch.float32),
        "chunk_size": chunk_size,
        "D": torch.linspace(0.5, 1.5, heads),
        "dt_bias": torch.linspace(-1.0, 1.0, heads),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
    }
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_KERNEL", "0")
    monkeypatch.setattr(
        nemotron_h, "mamba_grouped_chunk_scan", lambda *_a, **_k: pytest.fail("kernel ran with knob off")
    )
    out_off, state_off = nemotron_h._grouped_chunk_scan(**inputs, **args)
    monkeypatch.setenv("HALO_NEMOTRON_SCAN_KERNEL", "1")
    out_cpu, state_cpu = nemotron_h._grouped_chunk_scan(**inputs, **args)
    assert torch.equal(out_off, out_cpu) and torch.equal(state_off, state_cpu)


def test_nemotron_h_patch_restores_padding_norm_and_mlp_upstream_symbols(monkeypatch):
    monkeypatch.setattr(nemotron_modeling, "mamba2_chunk_scan", UPSTREAM_MAMBA2_CHUNK_SCAN)
    monkeypatch.setattr(nemotron_modeling, "apply_mask_to_padding_states", UPSTREAM_APPLY_MASK_TO_PADDING_STATES)
    monkeypatch.setattr(nemotron_modeling.NemotronHRMSNormGated, "forward", UPSTREAM_RMS_NORM_GATED_FORWARD)
    monkeypatch.setattr(nemotron_modeling.NemotronHMLP, "forward", UPSTREAM_MLP_FORWARD)
    apply_nemotron_h_patches()
    assert nemotron_modeling.apply_mask_to_padding_states is not UPSTREAM_APPLY_MASK_TO_PADDING_STATES
    assert nemotron_modeling.NemotronHRMSNormGated.forward is not UPSTREAM_RMS_NORM_GATED_FORWARD
    assert nemotron_modeling.NemotronHMLP.forward is not UPSTREAM_MLP_FORWARD


def test_sm90_build_optimizer_enables_multi_tensor_adamw_bf16(monkeypatch):
    model = nn.Linear(8, 8, dtype=torch.bfloat16)
    args = SimpleNamespace(
        optim="adamw_torch",
        learning_rate=1e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.0,
    )
    cfg = SimpleNamespace(fp32_non_ep_params=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (9, 0))
    _tensors_per_launch.cache_clear()
    try:
        opt = build_optimizer(
            model,
            args,
            [],
            bf16_optimizer=True,
            config=cfg,
            has_ep_layers=False,
            get_optimizer_cls_and_kwargs=None,
        )
        assert isinstance(opt, AdamWBF16)
        assert opt._launch_width(torch.device("cuda", 0)) == _MAX_TENSORS_PER_LAUNCH
        assert _tensors_per_launch(torch.device("cuda", 0)) == 1
    finally:
        _tensors_per_launch.cache_clear()
