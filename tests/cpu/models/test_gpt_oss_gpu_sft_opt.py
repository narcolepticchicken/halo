#!/usr/bin/env python
"""CPU parity and contract tests for GptOss GPU SFT optimizations: segmented bias/GLU ops, EP FFN,
active-token fused cross-entropy on ``GptOssForCausalLM``, Liger dispatch interaction, and SFT trainer wiring."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

from halo.distributed.expert_parallel.families import gpt_oss as ep_gpt_oss
from halo.kernels import linear_cross_entropy as lce_module
from halo.kernels.fused_glu import GluCombine
from halo.kernels.linear_cross_entropy import linear_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.kernels.moe_segmented_bias import _offs_to_eids, fused_gptoss_biased_glu, moe_segmented_bias_add
from halo.model_loading.liger import applier as liger_applier
from halo.model_loading.liger import dispatch as liger_dispatch
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import gpt_oss as gpt_oss_family
from halo.models.families.gpt_oss import _vectorized_load_balancing_loss, apply_gpt_oss_patches
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.models.moe.router_logits import honors_router_logits_flag
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics
from tests.common.grouped_gemm_layers import gemm_layer
from tests.common.models import TINY_GPTOSS_CONFIG


def _counts_to_offs(counts: list[int]) -> torch.Tensor:
    return torch.tensor(counts, dtype=torch.int32).cumsum(0).to(torch.int32)


def _tiny_gptoss_model(*, router_aux_loss_coef: float = 0.001) -> GptOssForCausalLM:
    torch.manual_seed(17)
    cfg = GptOssConfig(
        **{
            **TINY_GPTOSS_CONFIG,
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "router_aux_loss_coef": router_aux_loss_coef,
        }
    )
    return GptOssForCausalLM(cfg)


@pytest.mark.parametrize(
    "counts",
    [
        [3, 1, 5, 2],
        [0, 4, 2, 1],
        [3, 0, 0, 4],
        [2, 5, 0, 0],
        [0, 0, 0, 0],
    ],
    ids=["uneven", "empty_start", "empty_middle", "empty_end", "zero_tokens"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_segmented_bias_add_parity(counts: list[int], dtype: torch.dtype):
    torch.manual_seed(0)
    offs = _counts_to_offs(counts)
    eids = _offs_to_eids(offs)
    n_rows = sum(counts)
    n_experts, width = len(counts), 48

    x_base = torch.randn(n_rows, width, dtype=dtype)
    b_base = torch.randn(n_experts, width, dtype=dtype)
    grad_out = torch.randn(n_rows, width, dtype=dtype)

    x_ref = x_base.clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True)
    out_ref = x_ref + MoEExpertBiasGather.apply(b_ref, eids)
    out_ref.backward(grad_out)

    x_fix = x_base.clone().requires_grad_(True)
    b_fix = b_base.clone().requires_grad_(True)
    out_fix = moe_segmented_bias_add(x_fix, b_fix, offs)
    out_fix.backward(grad_out)

    assert out_fix.shape == out_ref.shape and out_fix.dtype == out_ref.dtype
    torch.testing.assert_close(out_fix, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_fix.grad, x_ref.grad, rtol=0, atol=0)
    tol = 1e-6 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(b_fix.grad, b_ref.grad, rtol=tol, atol=tol)
    for idx, count in enumerate(counts):
        if count == 0:
            assert torch.equal(b_fix.grad[idx], torch.zeros(width, dtype=dtype))


def test_moe_segmented_bias_add_noncontiguous_inputs():
    torch.manual_seed(1)
    counts = [2, 0, 3]
    offs = _counts_to_offs(counts)
    eids = _offs_to_eids(offs)
    n_rows, width = sum(counts), 20

    x_full = torch.randn(n_rows, width * 2)
    b_base = torch.randn(len(counts), width)
    grad_full = torch.randn(n_rows, width * 2)

    x_ref = x_full[:, :width].detach().clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True)
    (x_ref + MoEExpertBiasGather.apply(b_ref, eids)).backward(grad_full[:, :width].clone())

    x_fix_leaf = x_full.clone().requires_grad_(True)
    b_fix = b_base.clone().requires_grad_(True)
    out_fix = moe_segmented_bias_add(x_fix_leaf[:, :width], b_fix, offs)
    out_fix.backward(grad_full[:, :width])

    torch.testing.assert_close(x_fix_leaf.grad[:, :width], x_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(b_fix.grad, b_ref.grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "counts",
    [
        [4, 2, 1, 5],
        [0, 3, 2, 1],
        [3, 0, 0, 2],
        [1, 4, 3, 0],
        [0, 0, 0, 0],
    ],
    ids=["uneven", "empty_start", "empty_middle", "empty_end", "zero_tokens"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_gptoss_biased_glu_parity(counts: list[int], dtype: torch.dtype):
    torch.manual_seed(2)
    alpha, limit = 1.702, 7.0
    offs = _counts_to_offs(counts)
    eids = _offs_to_eids(offs)
    n_rows = sum(counts)
    n_experts, width = len(counts), 36

    gate_base = torch.randn(n_rows, width, dtype=dtype) * 4.0
    up_base = torch.randn(n_rows, width, dtype=dtype) * 4.0
    gb_base = torch.randn(n_experts, width, dtype=dtype) * 4.0
    ub_base = torch.randn(n_experts, width, dtype=dtype) * 4.0
    if dtype == torch.bfloat16 and n_rows > 0:
        # Keep bf16 sums outside the 1-ULP deadband around +/-limit where bf16 vs fp32 addition differs on clamp side.
        g_sum = gate_base + gb_base.index_select(0, eids)
        u_sum = up_base + ub_base.index_select(0, eids)
        gate_base = torch.where((g_sum - limit).abs() < 0.25, gate_base - 0.5, gate_base)
        up_base = torch.where((u_sum.abs() - limit).abs() < 0.25, up_base - 0.5, up_base)
    grad_out = torch.randn(n_rows, width, dtype=dtype)

    combine = GluCombine.gptoss(alpha, limit)
    g_ref = gate_base.clone().requires_grad_(True)
    u_ref = up_base.clone().requires_grad_(True)
    gb_ref = gb_base.clone().requires_grad_(True)
    ub_ref = ub_base.clone().requires_grad_(True)
    out_ref = combine(
        g_ref + MoEExpertBiasGather.apply(gb_ref, eids),
        u_ref + MoEExpertBiasGather.apply(ub_ref, eids),
    )
    out_ref.backward(grad_out)

    g_fix = gate_base.clone().requires_grad_(True)
    u_fix = up_base.clone().requires_grad_(True)
    gb_fix = gb_base.clone().requires_grad_(True)
    ub_fix = ub_base.clone().requires_grad_(True)
    out_fix = fused_gptoss_biased_glu(g_fix, u_fix, gb_fix, ub_fix, offs, alpha, limit)
    out_fix.backward(grad_out)

    tol = 1e-5 if dtype == torch.float32 else 3e-2
    # CPU reference runs gptoss_glu_eager in bf16 while FusedGptOssBiasedGlu computes in fp32 (matching CUDA GluCombine);
    # summing per-row 1-ULP diffs across up to 5 tokens slightly exceeds 3e-2 on bias grads.
    bias_tol = 1e-5 if dtype == torch.float32 else 5e-2
    assert out_fix.shape == out_ref.shape and out_fix.dtype == out_ref.dtype
    torch.testing.assert_close(out_fix, out_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(g_fix.grad, g_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(u_fix.grad, u_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(gb_fix.grad, gb_ref.grad, rtol=bias_tol, atol=bias_tol)
    torch.testing.assert_close(ub_fix.grad, ub_ref.grad, rtol=bias_tol, atol=bias_tol)
    for idx, count in enumerate(counts):
        if count == 0:
            assert torch.equal(gb_fix.grad[idx], torch.zeros(width, dtype=dtype))
            assert torch.equal(ub_fix.grad[idx], torch.zeros(width, dtype=dtype))


def test_fused_gptoss_biased_glu_clamp_boundaries():
    """Exact derivative inequalities on ``g_biased <= limit`` and ``-limit <= u_biased <= limit``."""
    alpha, limit = 1.702, 3.0
    eps = 1e-3
    offs = torch.tensor([5], dtype=torch.int32)

    g_vals = torch.tensor([[limit - eps, limit, limit + eps, -limit, limit]], dtype=torch.float32)
    u_vals = torch.tensor([[-limit - eps, -limit, 0.0, limit, limit + eps]], dtype=torch.float32)
    gb = torch.zeros(1, 5, dtype=torch.float32, requires_grad=True)
    ub = torch.zeros(1, 5, dtype=torch.float32, requires_grad=True)
    g = g_vals.clone().requires_grad_(True)
    u = u_vals.clone().requires_grad_(True)

    out = fused_gptoss_biased_glu(g, u, gb, ub, offs, alpha, limit)
    out.sum().backward()

    # g <= limit passes gradient (indices 0, 1, 3, 4); g > limit zeroes it (index 2).
    assert g.grad[0, 0].item() != 0.0
    assert g.grad[0, 1].item() != 0.0
    assert g.grad[0, 2].item() == 0.0
    assert g.grad[0, 3].item() != 0.0
    assert g.grad[0, 4].item() != 0.0

    # -limit <= u <= limit passes gradient (indices 1, 2, 3); outside zeroes it (indices 0, 4).
    assert u.grad[0, 0].item() == 0.0
    assert u.grad[0, 1].item() != 0.0
    assert u.grad[0, 2].item() != 0.0
    assert u.grad[0, 3].item() != 0.0
    assert u.grad[0, 4].item() == 0.0

    # Bias gradients equal token gradients for the single-row expert.
    torch.testing.assert_close(gb.grad, g.grad, rtol=0, atol=0)
    torch.testing.assert_close(ub.grad, u.grad, rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["defaults", "fp32_experts"])
def test_ep_gpt_oss_grouped_expert_ffn_parity(monkeypatch, variant: str):
    torch.manual_seed(3)
    probe = gemm_layer("gpt_oss", "ep2", variant)
    n_experts = probe.experts_per_rank
    counts = [3, 0, 2, 4][:n_experts]
    if len(counts) < n_experts:
        counts += [1] * (n_experts - len(counts))
    offs = _counts_to_offs(counts)
    eids = _offs_to_eids(offs)
    n_rows = sum(counts)

    tokens = torch.randn(n_rows, probe.hidden_dim, dtype=torch.bfloat16)
    grad_out = torch.randn(n_rows, probe.hidden_dim, dtype=torch.bfloat16)

    def run_ffn(use_fused: bool):
        cloned = gemm_layer("gpt_oss", "ep2", variant)
        cloned.zero_grad(set_to_none=True)
        tok = tokens.clone().requires_grad_(True)
        with monkeypatch.context() as patched:
            patched.setattr(ep_gpt_oss, "fused_glu_enabled", lambda: use_fused)
            out = cloned._grouped_expert_ffn(tok, offs, eids, torch.bfloat16)
        out.backward(grad_out.to(out.dtype))
        grads = {name: p.grad.clone() for name, p in cloned.named_parameters() if p.grad is not None}
        return out.detach(), tok.grad.detach(), grads

    out_eager, tok_grad_eager, param_grads_eager = run_ffn(False)
    out_fused, tok_grad_fused, param_grads_fused = run_ffn(True)

    torch.testing.assert_close(out_fused, out_eager, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tok_grad_fused, tok_grad_eager, rtol=2e-2, atol=2e-2)
    assert set(param_grads_fused) == set(param_grads_eager)
    for name in param_grads_eager:
        torch.testing.assert_close(param_grads_fused[name], param_grads_eager[name], rtol=3e-2, atol=3e-2)


def test_apply_gpt_oss_patches_survives_liger_with_output_router_logits(monkeypatch):
    monkeypatch.setattr(liger_dispatch, "ensure_folded_output_classes", lambda: None)
    monkeypatch.setattr(liger_applier, "ensure_folded_output_classes", lambda: None)
    monkeypatch.setattr(liger_dispatch._TOOLKIT_LIGER_APPLIERS["gpt_oss"], "upstream", lambda **kw: None)
    model = _tiny_gptoss_model(router_aux_loss_coef=0.001)
    apply_family_patches(model.config, "eager")
    assert getattr(GptOssForCausalLM, "_supports_skip_logits", False) is True
    assert honors_router_logits_flag(model) is True

    # Neither default nor explicit FLCE may raise on output_router_logits=True or overwrite our forward.
    model.config.output_router_logits = True
    liger_dispatch.apply_liger_kernel(model.config, None, needs_ep_layers=True)
    assert getattr(GptOssForCausalLM.forward, "_halo_gpt_oss_patched", False) is True

    def overwrite_forward(**kwargs):
        if kwargs.get("fused_linear_cross_entropy"):
            GptOssForCausalLM.forward = lambda self, *a, **kw: None

    monkeypatch.setattr(liger_dispatch._TOOLKIT_LIGER_APPLIERS["gpt_oss"], "upstream", overwrite_forward)
    liger_dispatch.apply_liger_kernel(
        copy.deepcopy(model.config), {"fused_linear_cross_entropy": True}, needs_ep_layers=True
    )
    assert getattr(GptOssForCausalLM.forward, "_halo_gpt_oss_patched", False) is True


@pytest.mark.parametrize("num_items_in_batch", [None, 7])
def test_gpt_oss_causal_lm_forward_parity_vs_stock(num_items_in_batch: int | None):
    ref_model = _tiny_gptoss_model(router_aux_loss_coef=0.001)
    apply_gpt_oss_patches()
    opt_model = copy.deepcopy(ref_model)

    torch.manual_seed(99)
    input_ids = torch.randint(0, 64, (2, 10))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, -2:] = 0
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    labels[1, -2:] = LABEL_IGNORE_INDEX

    ref_model.zero_grad(set_to_none=True)
    ref_kwargs = {"num_items_in_batch": num_items_in_batch} if num_items_in_batch is not None else {}
    ref_out = gpt_oss_family.UPSTREAM_CAUSAL_LM_FORWARD(
        ref_model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_router_logits=True,
        **ref_kwargs,
    )
    ref_out.loss.backward()

    opt_model.zero_grad(set_to_none=True)
    opt_out = opt_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_router_logits=True,
        skip_logits=True,
        return_token_accuracy=True,
        **ref_kwargs,
    )
    opt_out.loss.backward()

    assert opt_out.logits is None
    torch.testing.assert_close(opt_out.loss, ref_out.loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_out.aux_loss, ref_out.aux_loss, rtol=1e-6, atol=1e-6)

    # Check skip_logits=False path too.
    unfused_out = opt_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_router_logits=True,
        skip_logits=False,
        return_token_accuracy=True,
        **ref_kwargs,
    )
    assert unfused_out.logits is not None
    torch.testing.assert_close(unfused_out.logits, ref_out.logits, rtol=0, atol=0)
    torch.testing.assert_close(unfused_out.loss, ref_out.loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_out.token_accuracy, unfused_out.token_accuracy, rtol=1e-6, atol=1e-6)

    for (name, p_opt), (_, p_ref) in zip(opt_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_opt.grad is None, f"Unexpected grad on {name}"
        else:
            assert p_opt.grad is not None, f"Missing grad on {name}"
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-4, atol=1e-4)


def test_gpt_oss_all_ignored_labels_connects_lm_head_grad():
    apply_gpt_oss_patches()
    model = _tiny_gptoss_model(router_aux_loss_coef=0.001)
    model.zero_grad(set_to_none=True)

    input_ids = torch.randint(0, 64, (2, 8))
    labels = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
    out = model(
        input_ids=input_ids,
        labels=labels,
        output_router_logits=True,
        skip_logits=True,
        return_token_accuracy=True,
    )
    out.loss.backward()

    assert model.lm_head.weight.grad is not None
    assert torch.equal(model.lm_head.weight.grad, torch.zeros_like(model.lm_head.weight))
    assert float(out.token_accuracy) == 0.0
    assert torch.isfinite(out.loss)


def test_sft_trainer_inputs_weigh_aux_loss_and_accuracy_metrics():
    apply_gpt_oss_patches()
    model = _tiny_gptoss_model(router_aux_loss_coef=0.001)

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.aux_loss_enabled = True
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.current_gradient_accumulation_steps = 2
    trainer.args = SimpleNamespace(
        use_liger_kernel=False,
        prediction_loss_only=False,
        loss_type="nll",
        average_tokens_across_devices=True,
        n_gpu=1,
    )
    trainer.accelerator = SimpleNamespace(num_processes=2)
    trainer.get_tp_size = lambda: 1
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)

    fwd_inputs: dict = {}
    trainer._add_trl_forward_inputs(fwd_inputs, prediction_loss_only=None)
    assert fwd_inputs == {
        "output_router_logits": True,
        "skip_logits": True,
        "return_token_accuracy": True,
        "use_token_scaling": False,
    }
    assert trainer._forward_accepts_skip_logits is True

    torch.manual_seed(7)
    input_ids = torch.randint(0, 64, (2, 8))
    labels = input_ids.clone()
    labels[:, :2] = LABEL_IGNORE_INDEX

    out_skip = model(input_ids=input_ids, labels=labels, num_items_in_batch=12, **fwd_inputs)
    out_full = model(
        input_ids=input_ids,
        labels=labels,
        num_items_in_batch=12,
        output_router_logits=True,
        skip_logits=False,
        return_token_accuracy=True,
    )

    # Trainer.compute_loss multiplies by hf_loss_scale (=2) before calling _weigh_router_aux_loss.
    weighed_skip = trainer._weigh_router_aux_loss(model, out_skip.loss * 2.0, out_skip, num_items_in_batch=12)
    weighed_full = trainer._weigh_router_aux_loss(model, out_full.loss * 2.0, out_full, num_items_in_batch=12)
    torch.testing.assert_close(weighed_skip, weighed_full, rtol=1e-5, atol=1e-5)

    m_skip, m_full = WorldMetrics(), WorldMetrics()
    batch = {"input_ids": input_ids}
    _record_loss_metrics(m_skip, out_skip, batch, labels, None, training=True)
    _record_loss_metrics(m_full, out_full, batch, labels, None, training=True)
    flushed_skip = m_skip.flush()
    flushed_full = m_full.flush()
    assert flushed_skip["mean_token_accuracy"] == pytest.approx(flushed_full["mean_token_accuracy"], rel=1e-5)
    assert flushed_skip["aux_loss"] == pytest.approx(flushed_full["aux_loss"], rel=1e-5)
    assert flushed_skip["attended_tokens"] == flushed_full["attended_tokens"]


def test_mocked_fused_head_ce_sum_called_on_active_tokens(monkeypatch):
    apply_gpt_oss_patches()
    model = _tiny_gptoss_model(router_aux_loss_coef=0.001)
    model.lm_head.weight.requires_grad_(False)

    calls: list[dict] = []

    def fake_fused_head_ce_sum(head, transform, hidden, targets, *, frozen_head=False):
        calls.append(
            {
                "head": head,
                "transform": transform,
                "hidden_shape": tuple(hidden.shape),
                "targets": targets.clone(),
                "frozen_head": frozen_head,
            }
        )
        logits = head(hidden).float()
        ce_sum = nn.functional.cross_entropy(logits, targets, reduction="sum")
        return ce_sum, logits.argmax(dim=-1)

    monkeypatch.setattr(gpt_oss_family, "fused_head_ce_sum", fake_fused_head_ce_sum)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    input_ids = torch.randint(0, 64, (2, 6))
    labels = input_ids.clone()
    labels[0, :3] = LABEL_IGNORE_INDEX
    labels[1, :4] = LABEL_IGNORE_INDEX
    # Shifted valid positions: row 0 has 3 valid (indices 3,4,5), row 1 has 2 valid (indices 4,5) -> 5 active tokens.
    out = model(input_ids=input_ids, labels=labels, skip_logits=True, return_token_accuracy=True)

    assert len(calls) == 1
    assert calls[0]["head"] is model.lm_head
    assert calls[0]["transform"] is IDENTITY_HEAD_TRANSFORM
    assert calls[0]["hidden_shape"] == (5, 32)
    assert calls[0]["frozen_head"] is True
    assert torch.equal(calls[0]["targets"], torch.cat([labels[0, 3:], labels[1, 4:]]))
    assert out.logits is None and torch.isfinite(out.loss)


@pytest.mark.parametrize("retain_logits", [True, False])
def test_trainable_head_ce_sum_parity(monkeypatch, retain_logits: bool):
    torch.manual_seed(7)
    monkeypatch.setattr(lce_module, "_VOCAB_STRIPE_SIZE", 16)
    monkeypatch.setattr(lce_module, "_TRITON_TILE_COLS", 7)
    monkeypatch.setattr(lce_module, "_RETAIN_LOGITS_MAX_BYTES", 10**9 if retain_logits else 0)

    head_ref = nn.Linear(16, 53, bias=True, dtype=torch.bfloat16)
    head_opt = copy.deepcopy(head_ref)
    h_ref = torch.randn(10, 16, dtype=torch.bfloat16, requires_grad=True)
    h_opt = h_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 53, (10,), dtype=torch.long)

    ref_logits = head_ref(h_ref).float()
    ref_loss = nn.functional.cross_entropy(ref_logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    ref_preds = ref_logits.detach().argmax(dim=-1)
    ref_loss.backward()

    opt_loss, opt_preds = gpt_oss_family._trainable_head_ce_sum(head_opt, h_opt, targets, return_preds=True)
    opt_loss.backward()

    torch.testing.assert_close(opt_loss, ref_loss, rtol=1e-5, atol=1e-5)
    assert opt_preds is not None and torch.equal(opt_preds, ref_preds)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(head_opt.bias.grad, head_ref.bias.grad, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("n_rows", [4095, 4096, 4097])
@pytest.mark.parametrize("retain_logits", [True, False])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_cross_entropy_forced_stripes_rows_and_nonunit_grad(
    monkeypatch, n_rows: int, retain_logits: bool, with_bias: bool
):
    torch.manual_seed(101 + n_rows)
    monkeypatch.setattr(lce_module, "_VOCAB_STRIPE_SIZE", 16)
    monkeypatch.setattr(lce_module, "_TRITON_TILE_COLS", 7)
    monkeypatch.setattr(lce_module, "_RETAIN_LOGITS_MAX_BYTES", 10**9 if retain_logits else 0)

    retained_shapes: list[tuple[int, int] | None] = []
    orig_apply = lce_module.LinearCrossEntropySum.apply

    def spy_apply(*args):
        return orig_apply(*args)

    orig_save = lce_module.LinearCrossEntropySum.forward

    def spy_forward(ctx, hidden, weight, targets, bias, ignore_index, return_preds):
        out = orig_save(ctx, hidden, weight, targets, bias, ignore_index, return_preds)
        logits_full = ctx.saved_tensors[-1]
        retained_shapes.append(None if logits_full is None else tuple(logits_full.shape))
        return out

    monkeypatch.setattr(lce_module.LinearCrossEntropySum, "forward", spy_forward)

    hidden_dim, vocab_size = 8, 37
    h_ref = torch.randn(n_rows, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    b_ref = torch.randn(vocab_size, dtype=torch.bfloat16, requires_grad=True) if with_bias else None

    h_opt = h_ref.detach().clone().requires_grad_(True)
    w_opt = w_ref.detach().clone().requires_grad_(True)
    b_opt = b_ref.detach().clone().requires_grad_(True) if b_ref is not None else None

    targets = torch.randint(0, vocab_size, (n_rows,), dtype=torch.long)
    targets[::11] = LABEL_IGNORE_INDEX
    upstream = 2.75

    ref_logits = nn.functional.linear(h_ref, w_ref, b_ref).float()
    ref_loss = nn.functional.cross_entropy(ref_logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    ref_preds = ref_logits.detach().argmax(dim=-1)
    (ref_loss * upstream).backward()

    opt_loss, opt_preds = spy_apply(h_opt, w_opt, targets, b_opt, LABEL_IGNORE_INDEX, True)
    (opt_loss * upstream).backward()

    expected_saved = (n_rows, vocab_size) if retain_logits else None
    assert retained_shapes == [expected_saved]
    torch.testing.assert_close(opt_loss, ref_loss, rtol=1e-4, atol=1e-2)
    assert opt_preds is not None and torch.equal(opt_preds, ref_preds)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_opt.grad, w_ref.grad, rtol=2e-2, atol=2e-2)
    if with_bias:
        torch.testing.assert_close(b_opt.grad, b_ref.grad, rtol=2e-2, atol=2e-2)


def test_linear_cross_entropy_tied_logits_first_index_argmax(monkeypatch):
    monkeypatch.setattr(lce_module, "_VOCAB_STRIPE_SIZE", 16)
    monkeypatch.setattr(lce_module, "_TRITON_TILE_COLS", 7)

    vocab_size, hidden_dim = 40, 4
    hidden = torch.zeros(3, hidden_dim, dtype=torch.bfloat16)
    weight = torch.zeros(vocab_size, hidden_dim, dtype=torch.bfloat16)
    bias = torch.full((vocab_size,), -5.0, dtype=torch.bfloat16)
    bias[3] = 4.0
    bias[19] = 4.0
    bias[35] = 4.0
    targets = torch.tensor([3, 19, 35], dtype=torch.long)

    loss, preds = linear_cross_entropy_sum(hidden, weight, targets, bias, return_preds=True)
    ref_logits = nn.functional.linear(hidden, weight, bias).float()
    assert preds is not None
    assert torch.equal(preds, torch.tensor([3, 3, 3], dtype=torch.long))
    assert torch.equal(preds, ref_logits.argmax(dim=-1))
    torch.testing.assert_close(
        loss, nn.functional.cross_entropy(ref_logits, targets, reduction="sum"), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("n_rows", [0, 5])
def test_linear_cross_entropy_empty_and_all_ignored(n_rows: int):
    vocab_size, hidden_dim = 29, 8
    hidden = torch.randn(n_rows, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(vocab_size, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.full((n_rows,), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, preds = linear_cross_entropy_sum(hidden, weight, targets, bias, return_preds=True)
    loss.backward()

    assert float(loss.detach()) == 0.0
    assert preds is not None and preds.shape == (n_rows,)
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))
    assert torch.equal(weight.grad, torch.zeros_like(weight))
    assert torch.equal(bias.grad, torch.zeros_like(bias))


@pytest.mark.parametrize("num_layers", [24, 10])
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_vectorized_load_balancing_loss_parity(num_layers: int, with_mask: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    batch_seq, num_experts, top_k = 12, 32, 4
    base_logits = [torch.randn(batch_seq, num_experts, dtype=dtype) for _ in range(num_layers)]
    ref_logits = tuple(t.clone().requires_grad_(True) for t in base_logits)
    opt_logits = tuple(t.clone().requires_grad_(True) for t in base_logits)
    mask = None
    if with_mask:
        mask = torch.ones(2, 6, dtype=torch.long)
        mask[1, -3:] = 0

    ref_aux = gpt_oss_modeling.load_balancing_loss_func(ref_logits, num_experts, top_k, mask)
    opt_aux = _vectorized_load_balancing_loss(opt_logits, num_experts, top_k, mask)

    ref_aux.backward()
    opt_aux.backward()

    tol = 1e-6 if dtype == torch.float32 else 1e-4
    torch.testing.assert_close(opt_aux, ref_aux, rtol=tol, atol=tol)
    for r, o in zip(ref_logits, opt_logits, strict=True):
        torch.testing.assert_close(o.grad, r.grad, rtol=tol, atol=tol)


def test_sft_prepare_inputs_precomputes_active_token_indices(monkeypatch):
    apply_gpt_oss_patches()
    model = _tiny_gptoss_model(router_aux_loss_coef=0.001)
    ref_model = copy.deepcopy(model)

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer._prepare_input = lambda x: x

    torch.manual_seed(55)
    input_ids = torch.randint(0, 64, (2, 9))
    labels = input_ids.clone()
    labels[0, :4] = LABEL_IGNORE_INDEX
    labels[1, 3:6] = LABEL_IGNORE_INDEX

    prepared = trainer._prepare_inputs({"input_ids": input_ids, "labels": labels})
    assert "_active_token_indices" in prepared
    expected_idx = torch.nonzero(labels[:, 1:].reshape(-1) != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
    assert torch.equal(prepared["_active_token_indices"], expected_idx)

    def forbid_nonzero(*args, **kwargs):
        raise AssertionError("torch.nonzero should not run when _active_token_indices is precomputed")

    ref_out = ref_model(input_ids=input_ids, labels=labels, skip_logits=True, return_token_accuracy=True)
    ref_out.loss.backward()

    with monkeypatch.context() as patched:
        patched.setattr(gpt_oss_family.torch, "nonzero", forbid_nonzero)
        opt_out = model(**prepared, skip_logits=True, return_token_accuracy=True)
    opt_out.loss.backward()

    torch.testing.assert_close(opt_out.loss, ref_out.loss, rtol=0, atol=0)
    torch.testing.assert_close(opt_out.token_accuracy, ref_out.token_accuracy, rtol=0, atol=0)
