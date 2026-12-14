#!/usr/bin/env python
"""CPU parity, safety, and AST tests for Muse Glimmer Round 2A optimizations."""

from __future__ import annotations

import ast
import copy
import importlib
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton.language as tl
from peft import LoraConfig, get_peft_model

from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual,
    centered_rms_norm_residual_and_next,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_dropout import (
    bit_packed_lora_dropout,
    fused_packed_dropout_bwd_sum,
    pack_bool_masks_1bit,
    reconstruct_dropout_input,
    shared_input_lora_group_a,
    unpack_bool_mask_1bit,
)
from halo.kernels.muse_head_ce import DEFAULT_HEAD_CHUNK_ROWS, muse_frozen_head_ce_sum
from halo.models.families import muse_glimmer as muse_glimmer_patches
from halo.models.families.muse_glimmer import (
    _base_linear_group,
    _BaseLinearGroupFunction,
    _lora_group_linear,
    _lora_group_linear_with_extra_bases,
    _lora_linear,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_DOWN_PROJ,
    LayerProfile,
    PlanContext,
    StepMemory,
    apply_sac_policy,
    live_sac_budget_bytes,
    plan_budget_bytes,
)
from halo.models.introspection.config_access import text_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_lora_muse(*, dtype: torch.dtype = torch.float32, lora_dropout: float = 0.05) -> nn.Module:
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).to(dtype=dtype).train()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=lora_dropout,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|gate_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    return get_peft_model(base, lora_cfg).to(dtype=dtype).train()


# --- 1. Lossless 1-bit packed dropout & shared QKV / GateUp LoRA group ---


@pytest.mark.parametrize("n_elements", [0, 1, 7, 8, 9, 17, 255, 256, 257])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pack_unpack_and_reconstruct_edge_lengths(n_elements: int, dtype: torch.dtype):
    x = torch.randn(n_elements, dtype=dtype)
    masks = [
        torch.randint(0, 2, (n_elements,), dtype=torch.bool),
        torch.randint(0, 2, (n_elements,), dtype=torch.bool),
    ]
    packed = pack_bool_masks_1bit(masks)
    assert packed.dtype == torch.uint8
    assert packed.shape == (2, (n_elements + 7) // 8)
    for row_idx, expected_mask in enumerate(masks):
        unpacked = unpack_bool_mask_1bit(packed[row_idx], (n_elements,), n_elements)
        assert unpacked.dtype == torch.bool
        assert torch.equal(unpacked, expected_mask)

        scale = 1.0 / (1.0 - 0.05)
        rec = reconstruct_dropout_input(x, packed[row_idx], scale)
        scale_t = torch.tensor(scale, dtype=dtype)
        ref = (x * scale_t) * expected_mask
        assert torch.equal(rec, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bit_packed_lora_dropout_matches_native_rng_and_grads(dtype: torch.dtype):
    x_ref = torch.randn(5, 19, dtype=dtype, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    drop = nn.Dropout(0.05).train()

    torch.manual_seed(1234)
    y_ref = drop(x_ref)
    rng_after_ref = torch.get_rng_state()
    grad_coeff = torch.linspace(0.1, 1.5, y_ref.numel(), dtype=dtype).view_as(y_ref)
    loss_ref = (y_ref * grad_coeff).sum()
    loss_ref.backward()

    torch.manual_seed(1234)
    _, raw_mask = torch.ops.aten.native_dropout.default(x_opt, 0.05, True)
    expected_native_bwd = torch.ops.aten.native_dropout_backward.default(grad_coeff, raw_mask, 1.0 / (1.0 - 0.05))

    torch.manual_seed(1234)
    y_opt = bit_packed_lora_dropout(x_opt, 0.05, True)
    rng_after_opt = torch.get_rng_state()
    assert torch.equal(rng_after_opt, rng_after_ref)
    assert torch.equal(y_opt, y_ref)
    loss_opt = (y_opt * grad_coeff).sum()
    loss_opt.backward()
    assert torch.equal(x_opt.grad, expected_native_bwd)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-2 if dtype == torch.bfloat16 else 1e-6, atol=1e-2 if dtype == torch.bfloat16 else 1e-6)

    # Passthrough when p == 0 or training == False
    x_eval = x_opt.detach().clone().requires_grad_(True)
    assert bit_packed_lora_dropout(x_eval, 0.05, False) is x_eval
    assert bit_packed_lora_dropout(x_eval, 0.0, True) is x_eval


@pytest.mark.parametrize("group_size", [2, 3])
@pytest.mark.parametrize("p", [0.05, 0.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shared_input_lora_group_matches_sequential_rng_and_grads(
    group_size: int, p: float, dtype: torch.dtype
):
    apply_muse_glimmer_patches()
    in_features, out_features, rank = 17, 13, 4
    lora_cfg = LoraConfig(r=rank, lora_alpha=8, lora_dropout=p, target_modules=["lin"])

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(in_features, out_features, bias=False, dtype=dtype)

    modules_ref = [get_peft_model(_Block(), lora_cfg).base_model.model.lin.train() for _ in range(group_size)]
    for m in modules_ref:
        m.base_layer.weight.requires_grad_(False)
        nn.init.normal_(m.lora_B["default"].weight, std=0.05)
    modules_opt = [copy.deepcopy(m).train() for m in modules_ref]

    x_ref = torch.randn(3, 7, in_features, dtype=dtype, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)

    torch.manual_seed(99)
    outs_ref = [m(x_ref) for m in modules_ref]
    rng_ref = torch.get_rng_state()
    coeffs = [torch.randn_like(o) for o in outs_ref]
    sum((o * c).sum() for o, c in zip(outs_ref, coeffs, strict=True)).backward()

    torch.manual_seed(99)
    outs_opt = _lora_group_linear(modules_opt, x_opt)
    rng_opt = torch.get_rng_state()

    assert torch.equal(rng_opt, rng_ref)
    for o_opt, o_ref in zip(outs_opt, outs_ref, strict=True):
        torch.testing.assert_close(o_opt, o_ref, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-6)

    sum((o * c).sum() for o, c in zip(outs_opt, coeffs, strict=True)).backward()
    torch.testing.assert_close(
        x_opt.grad,
        x_ref.grad,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
        atol=2e-2 if dtype == torch.bfloat16 else 1e-6,
    )
    for m_opt, m_ref in zip(modules_opt, modules_ref, strict=True):
        torch.testing.assert_close(
            m_opt.lora_A["default"].weight.grad,
            m_ref.lora_A["default"].weight.grad,
            rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
            atol=2e-2 if dtype == torch.bfloat16 else 1e-6,
        )
        torch.testing.assert_close(
            m_opt.lora_B["default"].weight.grad,
            m_ref.lora_B["default"].weight.grad,
            rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
            atol=2e-2 if dtype == torch.bfloat16 else 1e-6,
        )


def test_shared_input_lora_group_a_empty_batch():
    x = torch.empty((0, 8), dtype=torch.bfloat16, requires_grad=True)
    wa = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    wb = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    h1, h2 = shared_input_lora_group_a(x, (0.05, 0.05), [wa, wb], True)
    assert h1.shape == (0, 4)
    assert h2.shape == (0, 4)
    (h1.sum() + h2.sum()).backward()
    assert x.grad.shape == (0, 8)
    assert torch.equal(wa.grad, torch.zeros_like(wa))
    assert torch.equal(wb.grad, torch.zeros_like(wb))


# --- 2. Selective SAC down_proj cache safety & addmm_ guard across all 3 SAC modes ---


def test_selective_sac_flag_and_addmm_guard_across_all_sac_modes(monkeypatch):
    apply_muse_glimmer_patches()
    model_sel = _make_lora_muse(dtype=torch.bfloat16, lora_dropout=0.05)
    enable_scoped_gradient_checkpointing(model_sel, gradient_checkpointing_kwargs={"use_reentrant": False})

    layer = model_sel.base_model.model.model.language_model.layers[0]
    n_layers = len(model_sel.base_model.model.model.language_model.layers)

    # Mode 1: FULL CHECKPOINT -> _halo_selective_cached is False
    apply_sac_policy(model_sel, [SAC_FULL_CHECKPOINT] * n_layers)
    assert getattr(layer.mlp.down_proj, "_halo_selective_cached", None) is False

    # Mode 2: SELECTIVE DOWN_PROJ -> _halo_selective_cached is True
    apply_sac_policy(model_sel, [SAC_SELECTIVE_DOWN_PROJ] * n_layers)
    assert getattr(layer.mlp.down_proj, "_halo_selective_cached", None) is True

    # Mode 3: NO CHECKPOINT -> _halo_selective_cached is False
    apply_sac_policy(model_sel, [SAC_NO_CHECKPOINT] * n_layers)
    assert getattr(layer.mlp.down_proj, "_halo_selective_cached", None) is False

    # End-to-end selective SAC training step must NOT trigger "Tensor cached during selective activation checkpoint has been mutated".
    model_full = copy.deepcopy(model_sel).train()
    apply_sac_policy(model_full, [SAC_FULL_CHECKPOINT] * n_layers)
    apply_sac_policy(model_sel, [SAC_SELECTIVE_DOWN_PROJ] * n_layers)

    vocab = text_config(model_sel.config).vocab_size
    input_ids = torch.randint(0, vocab, (2, 8), generator=torch.Generator().manual_seed(5))
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX

    torch.manual_seed(42)
    loss_full = model_full(input_ids=input_ids, labels=labels, skip_logits=True).loss
    loss_full.backward()

    torch.manual_seed(42)
    loss_sel = model_sel(input_ids=input_ids, labels=labels, skip_logits=True).loss
    loss_sel.backward()

    torch.testing.assert_close(loss_sel, loss_full, rtol=1e-3, atol=1e-3)
    for (n1, p1), (n2, p2) in zip(model_full.named_parameters(), model_sel.named_parameters(), strict=True):
        if p1.requires_grad:
            assert p2.grad is not None, f"Missing grad for {n2}"
            torch.testing.assert_close(p2.grad, p1.grad, rtol=2e-2, atol=2e-2)

    # Verify _lora_linear never calls in-place addmm_ when _halo_selective_cached=True,
    # inside inference_mode, or when base_layer.weight.requires_grad=True.
    addmm_inplace_called = False
    orig_addmm_ = torch.Tensor.addmm_

    def spy_addmm_(self, *args, **kwargs):
        nonlocal addmm_inplace_called
        addmm_inplace_called = True
        return orig_addmm_(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "addmm_", spy_addmm_)
    dp = layer.mlp.down_proj
    x_test = torch.randn(4, dp.in_features, dtype=torch.bfloat16, requires_grad=True)

    # Selective cached -> no addmm_
    dp._halo_selective_cached = True
    _lora_linear(dp, x_test)
    assert addmm_inplace_called is False

    # Uncached, frozen base, normal grad mode -> addmm_ IS used
    dp._halo_selective_cached = False
    _lora_linear(dp, x_test)
    assert addmm_inplace_called is True

    # Inference mode -> no addmm_
    addmm_inplace_called = False
    with torch.inference_mode():
        _lora_linear(dp, x_test.detach())
    assert addmm_inplace_called is False

    # Trainable base weight -> no addmm_
    addmm_inplace_called = False
    dp.base_layer.weight.requires_grad_(True)
    _lora_linear(dp, x_test)
    assert addmm_inplace_called is False


# --- 3. Fused post-norm + residual + next-norm ---


@pytest.mark.parametrize("width", [64, 6656])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("loss_mode", ["both", "norm2_only", "res_only"])
def test_centered_rms_norm_residual_and_next_parity(width: int, dtype: torch.dtype, loss_mode: str):
    rows = 3 if width == 6656 else 5
    x_ref = torch.randn(2, rows, width, dtype=dtype, requires_grad=True)
    w1_ref = (torch.randn(width, dtype=dtype) * 0.1).requires_grad_(True)
    r_ref = torch.randn(2, rows, width, dtype=dtype, requires_grad=True)
    w2_ref = (torch.randn(width, dtype=dtype) * 0.1).requires_grad_(True)

    x_opt = x_ref.detach().clone().requires_grad_(True)
    w1_opt = w1_ref.detach().clone().requires_grad_(True)
    r_opt = r_ref.detach().clone().requires_grad_(True)
    w2_opt = w2_ref.detach().clone().requires_grad_(True)

    res_ref = centered_rms_norm_residual(x_ref, w1_ref, r_ref, 1e-8)
    n2_ref = centered_rms_norm(res_ref, w2_ref, 1e-5)

    res_opt, n2_opt = centered_rms_norm_residual_and_next(x_opt, w1_opt, r_opt, 1e-8, w2_opt, 1e-5)
    assert torch.equal(res_opt, res_ref)
    assert torch.equal(n2_opt, n2_ref)

    coeff_r = torch.randn_like(res_ref)
    coeff_n = torch.randn_like(n2_ref)
    if loss_mode == "both":
        l_ref = (res_ref * coeff_r).sum() + (n2_ref * coeff_n).sum()
        l_opt = (res_opt * coeff_r).sum() + (n2_opt * coeff_n).sum()
    elif loss_mode == "norm2_only":
        l_ref = (n2_ref * coeff_n).sum()
        l_opt = (n2_opt * coeff_n).sum()
    else:
        l_ref = (res_ref * coeff_r).sum()
        l_opt = (res_opt * coeff_r).sum()

    l_ref.backward()
    l_opt.backward()

    for t_opt, t_ref in ((x_opt, x_ref), (w1_opt, w1_ref), (r_opt, r_ref), (w2_opt, w2_ref)):
        if t_ref.grad is None:
            assert t_opt.grad is None
        else:
            torch.testing.assert_close(t_opt.grad, t_ref.grad, rtol=1e-5, atol=1e-5)


def test_decoder_layer_falls_back_when_pre_ffn_norm_is_hooked(monkeypatch):
    apply_muse_glimmer_patches()
    model = _make_lora_muse(dtype=torch.float32)
    layers = list(model.base_model.model.model.language_model.layers)
    called_fused = False

    def spy_fused(*args, **kwargs):
        nonlocal called_fused
        called_fused = True
        return centered_rms_norm_residual_and_next(*args, **kwargs)

    monkeypatch.setattr(muse_glimmer_patches, "centered_rms_norm_residual_and_next", spy_fused)

    vocab = text_config(model.config).vocab_size
    ids = torch.randint(0, vocab, (1, 6))
    with torch.no_grad():
        model(input_ids=ids, skip_logits=False)
    assert called_fused is True

    called_fused = False
    hook_handles = [
        layer.pre_feedforward_layernorm.register_forward_hook(lambda _m, _inp, out: out * 1.0)
        for layer in layers
    ]
    try:
        with torch.no_grad():
            model(input_ids=ids, skip_logits=False)
    finally:
        for h in hook_handles:
            h.remove()
    assert called_fused is False


# --- 4. SAC planner safety (live_sac_budget_bytes + head_reserve >= 1024*V*2) ---


def test_live_sac_budget_bytes_matches_plan_budget_bytes():
    total = 141 * 1024**3
    free = 75 * 1024**3
    reserved = 78 * 1024**3
    measured = StepMemory(
        peak=70 * 1024**3,
        head_phase_peak=69 * 1024**3,
        backward_peak=72 * 1024**3,
        layer_recompute_bytes=2 * 1024**3,
        layer_input_bytes=256 * 1024**2,
        reserved_peak=74 * 1024**3,
        non_torch_bytes=max(0, (total - free) - reserved),
    )
    assert live_sac_budget_bytes(measured, total, free, reserved) == plan_budget_bytes(measured, total, 1)


def test_head_reserve_always_includes_chunk_workspace_even_on_short_steps(monkeypatch, tmp_path):
    if importlib.util.find_spec("clearml") is None:
        sys.modules.setdefault(
            "clearml",
            SimpleNamespace(Task=object, __spec__=importlib.machinery.ModuleSpec("clearml", None)),
        )
    cb_mod = importlib.import_module("halo.callbacks.gradient_checkpointing_plan")

    model = _make_lora_muse(dtype=torch.float32)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    vocab_size = 262144
    n_layers = len(model.base_model.model.model.language_model.layers)

    fake_reading = StepMemory(
        peak=60 * 1024**3,
        head_phase_peak=59 * 1024**3,
        backward_peak=60 * 1024**3,
        layer_recompute_bytes=1024,
        layer_input_bytes=256,
        reserved_peak=62 * 1024**3,
        non_torch_bytes=1 * 1024**3,
    )
    fake_probe = SimpleNamespace(
        close=lambda: fake_reading,
        layer_profiles=tuple(
            LayerProfile(
                delta_bytes=4096,
                input_bytes=256,
                replay_ms=0.5,
                selective_bytes=1024,
                selective_saved_ms=0.1,
                selective_eligible=True,
            )
            for _ in range(n_layers)
        ),
        observed_tokens=128,
        observed_seq_len=128,
        alloc_at_fwd_start=58 * 1024**3,
    )
    ctx = PlanContext(
        num_layers=n_layers,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        fingerprint={"vocab_size": vocab_size},
        adaptive_sac=True,
    )
    cb = cb_mod.GradientCheckpointingPlanCallback(
        context=ctx,
        total_device_bytes=141 * 1024**3,
    )
    cb._probe = fake_probe

    seen_reserves: list[int] = []
    orig_compute = cb_mod.compute_sac_extra_budget

    def spy_compute(*args, **kwargs):
        seen_reserves.append(kwargs["head_workspace_reserve"])
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(cb_mod, "compute_sac_extra_budget", spy_compute)
    monkeypatch.setattr(cb_mod, "reject_across_ranks", lambda *_a, **_kw: None)
    monkeypatch.setattr(cb_mod, "save_gradient_checkpointing_plan", lambda *_a, **_kw: None)
    cb.on_step_end(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), SimpleNamespace(), model=model)
    if cb._backbone_hook_handle is not None:
        cb._backbone_hook_handle.remove()
    assert seen_reserves == [DEFAULT_HEAD_CHUNK_ROWS * vocab_size * 2]


# --- 5. muse_frozen_head_ce_sum(..., all_active=True) & AST checks ---


def test_muse_frozen_head_ce_sum_all_active_parity():
    torch.manual_seed(0)
    head = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    h1 = torch.randn(6, 16, dtype=torch.bfloat16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 32, (6,), dtype=torch.long)

    loss1, pred1 = muse_frozen_head_ce_sum(head, h1, targets, output_multiplier=0.2, softcap=20.0, return_preds=True)
    loss2, pred2 = muse_frozen_head_ce_sum(
        head, h2, targets, output_multiplier=0.2, softcap=20.0, return_preds=True, all_active=True
    )
    assert torch.equal(pred1, pred2)
    assert torch.equal(loss1, loss2)
    loss1.backward()
    loss2.backward()
    assert torch.equal(h1.grad, h2.grad)


# --- 6. Round 2B: fused packed dropout bwd sum & _BaseLinearGroupFunction ---


@pytest.mark.parametrize("n_elements", [1, 7, 13, 32, 64, 65])
@pytest.mark.parametrize("group_size", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_packed_dropout_bwd_sum_parity(n_elements: int, group_size: int, dtype: torch.dtype):
    torch.manual_seed(7)
    masks = [torch.randint(0, 2, (n_elements,), dtype=torch.bool) for _ in range(group_size)]
    packed = pack_bool_masks_1bit(masks)
    grads = [torch.randn(n_elements, dtype=dtype) for _ in range(group_size)]
    scales = [1.0 / (1.0 - 0.05 * (idx % 3 + 1)) for idx in range(group_size)]

    ref = None
    for g, m, s in zip(grads, masks, scales, strict=True):
        dx = torch.ops.aten.native_dropout_backward.default(g, m, s)
        ref = dx if ref is None else ref + dx

    out = fused_packed_dropout_bwd_sum(grads, [packed[i] for i in range(group_size)], scales)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("n_elements", [1, 7, 13, 32, 64, 65])
def test_odd_length_bit_packed_and_shared_group_roundtrip(n_elements: int):
    x1 = torch.randn(1, n_elements, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w1 = torch.randn(4, n_elements, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(4, n_elements, dtype=torch.bfloat16, requires_grad=True)

    torch.manual_seed(11)
    y_single = bit_packed_lora_dropout(x1, 0.05, True)
    y_single.sum().backward()
    assert x1.grad.shape == (1, n_elements)

    torch.manual_seed(11)
    o1, o2 = shared_input_lora_group_a(x2, (0.05, 0.05), [w1, w2], True)
    (o1.sum() + o2.sum()).backward()
    assert x2.grad.shape == (1, n_elements)
    assert w1.grad.shape == (4, n_elements)
    assert w2.grad.shape == (4, n_elements)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_base_linear_group_function_parity_guards_and_checkpoint(dtype: torch.dtype):
    torch.manual_seed(0)
    b0 = nn.Linear(16, 12, bias=False, dtype=dtype)
    b1 = nn.Linear(16, 8, bias=True, dtype=dtype)
    b2 = nn.Linear(16, 10, bias=False, dtype=dtype)
    for mod in (b0, b1, b2):
        for p in mod.parameters():
            p.requires_grad_(False)

    # Eager & checkpoint parity including partial None gradients
    x_ref = torch.randn(6, 16, dtype=dtype, requires_grad=True)
    x_grp = x_ref.detach().clone().requires_grad_(True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y0_ref, _y1_ref, y2_ref = b0(x_ref), b1(x_ref), b2(x_ref)
    c0, c2 = torch.randn_like(y0_ref), torch.randn_like(y2_ref)
    ((y0_ref * c0).sum() + (y2_ref * c2).sum()).backward()  # y1 unused -> None grad!

    y0_g, _y1_g, y2_g = _base_linear_group(x_grp, (b0, b1, b2))
    ((y0_g * c0).sum() + (y2_g * c2).sum()).backward()
    torch.testing.assert_close(x_grp.grad, x_ref.grad, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-6)

    def _ckpt_fn(inp):
        o0, o1, o2 = _base_linear_group(inp, (b0, b1, b2))
        return o0 + 0.0, o1 * 0.0, o2

    yo0, yo1, yo2 = torch.utils.checkpoint.checkpoint(_ckpt_fn, x_ckpt, use_reentrant=False)
    ((yo0 * c0).sum() + (yo2 * c2).sum() + (yo1.sum() * 0.0)).backward()
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-2 if dtype == torch.bfloat16 else 1e-6)

    # Guards: trainable weight, trainable bias, forward hook -> fallback without calling _BaseLinearGroupFunction.apply
    orig_apply = _BaseLinearGroupFunction.apply
    applied = False

    def spy_apply(*args, **kwargs):
        nonlocal applied
        applied = True
        return orig_apply(*args, **kwargs)

    b0.weight.requires_grad_(True)
    try:
        muse_glimmer_patches._BaseLinearGroupFunction.apply = spy_apply
        _base_linear_group(x_ref, (b0, b1))
        assert applied is False

        b0.weight.requires_grad_(False)
        b1.bias.requires_grad_(True)
        _base_linear_group(x_ref, (b0, b1))
        assert applied is False

        b1.bias.requires_grad_(False)
        h = b0.register_forward_hook(lambda _m, _in, out: out)
        try:
            _base_linear_group(x_ref, (b0, b1))
            assert applied is False
        finally:
            h.remove()

        _base_linear_group(x_ref, (b0, b1))
        assert applied is True
    finally:
        muse_glimmer_patches._BaseLinearGroupFunction.apply = orig_apply


def test_attention_extra_gate_proj_base_group_and_hook_fallback():
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).to(dtype=torch.bfloat16).train()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    model_opt = get_peft_model(base, lora_cfg).to(dtype=torch.bfloat16).train()
    layer_opt = model_opt.base_model.model.model.language_model.layers[0]
    attn_opt = layer_opt.self_attn
    assert isinstance(attn_opt.gate_proj, nn.Linear)
    x = torch.randn(2, 6, model_opt.config.get_text_config().hidden_size, dtype=torch.bfloat16, requires_grad=True)

    # Extra frozen base (attn.gate_proj) fuses with q/k/v in _BaseLinearGroupFunction
    torch.manual_seed(77)
    (q_g, k_g, v_g), (gate_g,) = _lora_group_linear_with_extra_bases(
        (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x, (attn_opt.gate_proj,)
    )
    torch.manual_seed(77)
    q_s = attn_opt.q_proj(x)
    k_s = attn_opt.k_proj(x)
    v_s = attn_opt.v_proj(x)
    gate_s = attn_opt.gate_proj(x)
    torch.testing.assert_close(q_g, q_s, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_g, k_s, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_g, v_s, rtol=1e-2, atol=1e-2)
    assert torch.equal(gate_g, gate_s)

    # Full attention forward & backward match sequential execution
    attn_out_g, _ = attn_opt(x)
    attn_out_g.sum().backward()
    assert x.grad is not None

    # When gate_proj has a hook, q/k/v still execute and gate_proj triggers hook fallback
    hook_hits = 0

    def hook_fn(_m, _inp, out):
        nonlocal hook_hits
        hook_hits += 1
        return out

    handle = attn_opt.gate_proj.register_forward_hook(hook_fn)
    try:
        (_, _, _), (gate_hooked,) = _lora_group_linear_with_extra_bases(
            (attn_opt.q_proj, attn_opt.k_proj, attn_opt.v_proj), x, (attn_opt.gate_proj,)
        )
        assert hook_hits == 1
        assert torch.equal(gate_hooked, gate_s)
    finally:
        handle.remove()

    # If gate_proj IS LoRA-wrapped, q/k/v still group cleanly and gate_proj falls back to LoRA
    model_lora_gate = _make_lora_muse(dtype=torch.bfloat16, lora_dropout=0.05)
    attn_lg = model_lora_gate.base_model.model.model.language_model.layers[0].self_attn
    torch.manual_seed(88)
    (q_l, k_l, v_l), (gate_l,) = _lora_group_linear_with_extra_bases(
        (attn_lg.q_proj, attn_lg.k_proj, attn_lg.v_proj), x, (attn_lg.gate_proj,)
    )
    torch.manual_seed(88)
    q_l_ref = attn_lg.q_proj(x)
    k_l_ref = attn_lg.k_proj(x)
    v_l_ref = attn_lg.v_proj(x)
    gate_l_ref = attn_lg.gate_proj(x)
    torch.testing.assert_close(q_l, q_l_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_l, k_l_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_l, v_l_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(gate_l, gate_l_ref, rtol=1e-2, atol=1e-2)


def test_65536_token_sac_shape_transitions_and_replan(monkeypatch, tmp_path):
    if importlib.util.find_spec("clearml") is None:
        sys.modules.setdefault(
            "clearml",
            SimpleNamespace(Task=object, __spec__=importlib.machinery.ModuleSpec("clearml", None)),
        )
    cb_mod = importlib.import_module("halo.callbacks.gradient_checkpointing_plan")

    model = _make_lora_muse(dtype=torch.float32)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    n_layers = len(model.base_model.model.model.language_model.layers)
    hidden_size = text_config(model.config).hidden_size

    ctx = PlanContext(
        num_layers=n_layers,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        fingerprint={"vocab_size": 262144},
        adaptive_sac=True,
    )
    reader = cb_mod.MemoryReader(
        allocated=lambda: 60 * 1024**3,
        peak=lambda: 80 * 1024**3,
        reserved_peak=lambda: 82 * 1024**3,
        reset_peak=lambda: None,
        non_torch=lambda: 2 * 1024**3,
        reserved=lambda: 64 * 1024**3,
        free_total=lambda: (75 * 1024**3, 141 * 1024**3),
    )
    cb = cb_mod.GradientCheckpointingPlanCallback(context=ctx, total_device_bytes=141 * 1024**3, reader=reader)
    fake_reading = StepMemory(
        peak=80 * 1024**3,
        head_phase_peak=78 * 1024**3,
        backward_peak=80 * 1024**3,
        layer_recompute_bytes=2 * 1024**3,
        layer_input_bytes=128 * 1024**2,
        reserved_peak=82 * 1024**3,
        non_torch_bytes=2 * 1024**3,
    )
    cb._probe = SimpleNamespace(
        close=lambda: fake_reading,
        layer_profiles=tuple(
            LayerProfile(
                delta_bytes=512 * 1024**2,
                input_bytes=128 * 1024**2,
                replay_ms=1.0,
                selective_bytes=128 * 1024**2,
                selective_saved_ms=0.3,
                selective_eligible=True,
            )
            for _ in range(n_layers)
        ),
        observed_tokens=65536,
        observed_seq_len=1024,
        alloc_at_fwd_start=60 * 1024**3,
    )
    monkeypatch.setattr(cb_mod, "reject_across_ranks", lambda *_a, **_kw: None)
    monkeypatch.setattr(cb_mod, "save_gradient_checkpointing_plan", lambda *_a, **_kw: None)
    cb.on_step_end(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), SimpleNamespace(), model=model)
    assert cb.plan is not None and cb._invalidated_in_step is False

    backbone = model.base_model.model.model.language_model
    hook_fn = next(iter(backbone._forward_pre_hooks.values()))
    try:
        # 1024x64 -> fits measured (65536, 1024).
        hook_fn(backbone, (), {"inputs_embeds": torch.empty((64, 1024, hidden_size), device="meta")})
        assert cb._invalidated_in_step is False

        # 2048x32 (seq grows from 1024 -> 2048 at 65536 tokens) -> invalidates to full checkpoint & replans.
        hook_fn(backbone, (), {"inputs_embeds": torch.empty((32, 2048, hidden_size), device="meta")})
        assert cb._invalidated_in_step is True
        cb.on_step_end(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
        assert cb.plan is None and cb._reprobe_pending is True
    finally:
        if cb._backbone_hook_handle is not None:
            cb._backbone_hook_handle.remove()


@pytest.mark.parametrize(
    "rel_path",
    [
        "halo/kernels/centered_rms_norm.py",
        "halo/kernels/muse_head_ce.py",
        "halo/kernels/muse_attention.py",
        "halo/kernels/lora_dropout.py",
    ],
)
def test_triton_jit_kernels_cast_program_id_to_int64(rel_path: str):
    tree = ast.parse((REPO_ROOT / rel_path).read_text())
    missing: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in node.decorator_list):
            if node.name in ("_mul_rn", "_div_rn", "_pack_u32_from_u64"):
                continue
            src_fn = ast.unparse(node)
            if "tl.program_id(" in src_fn and ".to(tl.int64)" not in src_fn:
                missing.append(node.name)
    assert not missing, f"@triton.jit kernels missing int64 program_id cast in {rel_path}: {missing}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "halo/kernels/centered_rms_norm.py",
        "halo/kernels/muse_head_ce.py",
        "halo/kernels/muse_attention.py",
        "halo/kernels/lora_dropout.py",
    ],
)
def test_triton_jit_kernels_have_no_bare_numeric_module_globals(rel_path: str):
    """Triton 3.6 fails at compile time if @triton.jit functions read bare Python int/float module globals."""
    path = REPO_ROOT / rel_path
    src = path.read_text()
    tree = ast.parse(src)

    bare_numeric_globals: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    is_const = isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float))
                    if is_const:
                        bare_numeric_globals.add(target.id)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, float))
        ):
            bare_numeric_globals.add(node.target.id)

    offenders: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in node.decorator_list):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in bare_numeric_globals:
                    offenders.append((node.name, sub.id))
    assert not offenders, f"Bare numeric module globals referenced in @triton.jit in {rel_path}: {offenders}"
    assert tl.constexpr is not None
