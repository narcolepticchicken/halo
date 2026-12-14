#!/usr/bin/env python
"""CPU parity and wiring tests for Muse Glimmer GPU SFT optimizations."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import Trainer
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import centered_rms_norm as centered_rms_norm_mod
from halo.kernels.centered_rms_norm import (
    centered_rms_norm,
    centered_rms_norm_residual,
    muse_scale_softcap_to_fp32,
    muse_silu_mul,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_attention import muse_qk_norm_rope, muse_sigmoid_mul
from halo.kernels.muse_head_ce import muse_frozen_head_ce_sum
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import muse_glimmer as muse_glimmer_patches
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.kernel_warmups import _warmups, warm_registered_kernels
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]

# Capture stock unpatched forwards on first import before any test calls apply_muse_glimmer_patches().
_STOCK_RMS_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
_STOCK_CENTERED_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_STOCK_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_STOCK_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_STOCK_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
_STOCK_CG_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward


def _tiny_model(*, dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(FAMILY).to(dtype=dtype)


def _sample_ids(model: nn.Module, batch: int = 2, seq: int = 12, seed: int = 7) -> torch.Tensor:
    vocab = model.config.get_text_config().vocab_size
    return torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(seed))


def _masked_labels(ids: torch.Tensor, mask_prefix: int = 5) -> torch.Tensor:
    labels = ids.clone()
    labels[:, :mask_prefix] = LABEL_IGNORE_INDEX
    return labels


def _run_unpatched(model: nn.Module, **kwargs):
    """Run ``model`` with the stock transformers forwards temporarily restored."""
    cls_rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    cls_centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    cls_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    cls_attn = modeling_muse_glimmer.MuseGlimmerTextAttention
    cls_layer = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    cls_cg = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    saved = (
        cls_rms.forward,
        cls_centered.forward,
        cls_mlp.forward,
        cls_attn.forward,
        cls_layer.forward,
        cls_cg.forward,
    )
    cls_rms.forward = _STOCK_RMS_FORWARD
    cls_centered.forward = _STOCK_CENTERED_FORWARD
    cls_mlp.forward = _STOCK_MLP_FORWARD
    cls_attn.forward = _STOCK_ATTN_FORWARD
    cls_layer.forward = _STOCK_LAYER_FORWARD
    cls_cg.forward = _STOCK_CG_FORWARD
    try:
        return model(**kwargs)
    finally:
        (
            cls_rms.forward,
            cls_centered.forward,
            cls_mlp.forward,
            cls_attn.forward,
            cls_layer.forward,
            cls_cg.forward,
        ) = saved


# --- centered_rms_norm parity ---


@pytest.mark.parametrize(
    ("shape", "dtype", "non_contiguous"),
    [
        ((4, 17), torch.float32, False),
        ((2, 7, 129), torch.float32, False),
        ((3, 5, 64), torch.bfloat16, False),
        ((2, 6, 33), torch.float32, True),
        ((0, 17), torch.float32, False),
        ((2, 0, 33), torch.bfloat16, False),
    ],
)
def test_centered_rms_norm_matches_stock_forward_and_backward(shape, dtype, non_contiguous):
    width = shape[-1]
    eps = 1e-5
    torch.manual_seed(11)
    stock = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(width, eps=eps).to(dtype=dtype)
    with torch.no_grad():
        stock.weight.copy_(torch.randn(width, dtype=dtype) * 0.1)

    if non_contiguous:
        base = torch.randn(*shape[:-1], width * 2, dtype=dtype)
        x_ref = base[..., ::2].detach().requires_grad_(True)
        x_cand = base[..., ::2].detach().requires_grad_(True)
    else:
        base = torch.randn(*shape, dtype=dtype)
        x_ref = base.detach().clone().requires_grad_(True)
        x_cand = base.detach().clone().requires_grad_(True)

    w_cand = stock.weight.detach().clone().requires_grad_(True)

    y_ref = _STOCK_CENTERED_FORWARD(stock, x_ref)
    y_cand = centered_rms_norm(x_cand, w_cand, eps)

    assert y_cand.dtype == dtype
    assert y_cand.shape == shape
    atol, rtol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-6, 1e-5)
    torch.testing.assert_close(y_cand, y_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_cand.backward(grad_out)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_cand.grad, stock.weight.grad, atol=atol, rtol=rtol)


# --- apply_muse_glimmer_patches end-to-end vs stock ---


def test_apply_family_patches_installs_muse_glimmer_and_warmup():
    model = _tiny_model()
    expected_attn = "sdpa_flex_sliding" if torch.cuda.is_available() else "sdpa"
    assert apply_family_patches(model.config, "sdpa") == expected_attn
    assert apply_family_patches(model.config.text_config, "sdpa") in ("sdpa", expected_attn)
    assert getattr(modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, "_supports_skip_logits", False) is True
    assert muse_glimmer_patches.warm_muse_glimmer_kernels in _warmups
    # CPU model warmup is a clean no-op.
    warm_registered_kernels(model)


def test_patched_skip_logits_false_matches_stock_logits_loss_and_grads():
    stock_model = _tiny_model().train()
    ids = _sample_ids(stock_model)
    labels = _masked_labels(ids)

    stock_out = _run_unpatched(stock_model, input_ids=ids, labels=labels, use_cache=False)
    stock_out.loss.backward()
    stock_grads = {name: p.grad.clone() for name, p in stock_model.named_parameters() if p.grad is not None}

    apply_muse_glimmer_patches()
    patched_model = _tiny_model().train()
    patched_out = patched_model(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)
    patched_out.loss.backward()

    torch.testing.assert_close(patched_out.logits, stock_out.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(patched_out.loss, stock_out.loss, atol=1e-5, rtol=1e-5)
    for name, p in patched_model.named_parameters():
        if p.grad is None:
            assert name not in stock_grads
        else:
            torch.testing.assert_close(p.grad, stock_grads[name], atol=1e-5, rtol=1e-5, msg=name)

    # return_dict=False still returns a tuple.
    with torch.no_grad():
        tup = patched_model(input_ids=ids, use_cache=False, return_dict=False, logits_to_keep=3)
    assert isinstance(tup, tuple) and tup[0].shape == (ids.shape[0], 3, patched_model.config.text_config.vocab_size)


@pytest.mark.parametrize("with_num_items", [False, True])
def test_skip_logits_true_matches_stock_loss_grads_and_lora_with_gc(with_num_items):
    stock_model = _tiny_model().train()
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    stock_peft = get_peft_model(stock_model, lora_cfg)
    patched_base = copy.deepcopy(_tiny_model()).train()
    apply_muse_glimmer_patches()
    patched_peft = get_peft_model(patched_base, lora_cfg)
    patched_peft.load_state_dict(stock_peft.state_dict())

    patched_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stock_peft.train()
    patched_peft.train()

    ids = _sample_ids(stock_model)
    labels = _masked_labels(ids, mask_prefix=5)
    extra = {"num_items_in_batch": torch.tensor(20.0)} if with_num_items else {}

    stock_out = _run_unpatched(stock_peft, input_ids=ids, labels=labels, use_cache=False, **extra)
    stock_out.loss.backward()
    stock_grads = {name: p.grad.clone() for name, p in stock_peft.named_parameters() if p.requires_grad}

    patched_out = patched_peft(
        input_ids=ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True, **extra
    )
    assert patched_out.logits is None
    assert "token_accuracy" in patched_out
    torch.testing.assert_close(patched_out.loss, stock_out.loss, atol=1e-5, rtol=1e-5)

    patched_out.loss.backward()
    for name, p in patched_peft.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, stock_grads[name], atol=1e-5, rtol=1e-5, msg=name)
        else:
            assert p.grad is None, name


def test_skip_logits_edge_cases_all_masked_no_labels_token_scaling_and_lora_head():
    apply_muse_glimmer_patches()
    model = _tiny_model().train()
    ids = _sample_ids(model)

    # 1) All -100 batch: logits is None, loss is 0, and every trainable parameter gets a zero gradient.
    all_masked = torch.full_like(ids, LABEL_IGNORE_INDEX)
    out_masked = model(input_ids=ids, labels=all_masked, use_cache=False, skip_logits=True)
    assert out_masked.logits is None
    assert out_masked.loss.item() == 0.0
    assert out_masked["token_accuracy"].item() == 0.0
    out_masked.loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and ".vision_" not in name:
            assert param.grad is not None, f"dropped gradient for {name}"
            assert torch.equal(param.grad, torch.zeros_like(param.grad)), name
    model.zero_grad()

    # 2) labels=None even with skip_logits=True runs logits path and returns loss=None.
    out_no_labels = model(input_ids=ids, labels=None, use_cache=False, skip_logits=True)
    assert out_no_labels.loss is None and out_no_labels.logits is not None

    # 3) use_token_scaling=True falls back to logits + stock loss.
    labels = _masked_labels(ids)
    out_scaled = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True, use_token_scaling=True)
    assert out_scaled.logits is not None and out_scaled.loss is not None

    # 4) PEFT-wrapped lm_head (hasattr(lm_head, "base_layer")) falls back to logits.
    peft_with_head = get_peft_model(
        _tiny_model().train(),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "lm_head"]),
    )
    assert hasattr(peft_with_head.get_base_model().lm_head, "base_layer")
    out_head = peft_with_head(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    assert out_head.logits is not None and out_head.loss is not None

    # 5) Non-zero logits_to_keep with labels and skip_logits=True falls back cleanly to logits.
    out_keep = model(input_ids=ids, labels=labels[:, -3:], use_cache=False, skip_logits=True, logits_to_keep=3)
    assert out_keep.logits is not None and out_keep.logits.shape[1] == 3


# --- Trainer integration & token_accuracy parity ---


def test_trainer_add_trl_forward_inputs_and_record_loss_metrics_accuracy_parity():
    apply_muse_glimmer_patches()
    base = _tiny_model().train()
    peft_model = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=r".*language_model\.layers\.\d+\.self_attn\.q_proj"),
    )
    ids = _sample_ids(base)
    labels = _masked_labels(ids, mask_prefix=4)

    for model in (base, peft_model):
        trainer = object.__new__(DistributedSFTTrainer)
        trainer.model = model
        trainer.args = SimpleNamespace(use_liger_kernel=False, prediction_loss_only=False, loss_type="nll")
        trainer.aux_loss_enabled = False
        trainer.compute_metrics = None
        trainer.preprocess_logits_for_metrics = None

        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
        trainer._add_trl_forward_inputs(inputs, prediction_loss_only=None)
        assert inputs["skip_logits"] is True
        assert inputs["return_token_accuracy"] is True
        assert inputs["use_token_scaling"] is False

        with torch.no_grad():
            fused_out = model(**inputs, use_cache=False)
            stock_out = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=False)

        assert fused_out.logits is None
        fused_metrics = WorldMetrics()
        _record_loss_metrics(fused_metrics, fused_out, inputs, labels, cp_shard=None, training=True)
        stock_metrics = WorldMetrics()
        _record_loss_metrics(stock_metrics, stock_out, inputs, labels, cp_shard=None, training=True)

        fused_vals = fused_metrics.flush()
        stock_vals = stock_metrics.flush()
        assert fused_vals["mean_token_accuracy"] == pytest.approx(stock_vals["mean_token_accuracy"], abs=1e-6)

        # prediction_step also injects skip_logits=True for loss-only eval when use_liger_kernel=False.
        trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
        eval_seen = {}
        orig_pred_step = Trainer.prediction_step
        Trainer.prediction_step = lambda _s, _m, step_inputs, _plo, ignore_keys=None: (
            eval_seen.update(step_inputs) or (None, None, None)
        )
        try:
            trainer.prediction_step(model, {"input_ids": ids, "labels": labels}, prediction_loss_only=True)
        finally:
            Trainer.prediction_step = orig_pred_step
        assert eval_seen.get("skip_logits") is True


# --- Mock CUDA fused_head_ce_sum wiring ---


def test_cuda_branch_wires_muse_head_ce_sum_transform_and_compaction(monkeypatch):
    apply_muse_glimmer_patches()
    model = _tiny_model().train()
    model.lm_head.weight.requires_grad_(False)
    ids = _sample_ids(model, batch=2, seq=10)
    labels = _masked_labels(ids, mask_prefix=4)
    # 2 * (10 - 4) = 12 valid shifted tokens (last position has no next token).
    expected_valid = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item())

    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

    real_backbone_forward = model.model.forward

    def fake_backbone(*args, **kwargs):
        out = real_backbone_forward(*args, **kwargs)
        return modeling_muse_glimmer.MuseGlimmerModelOutputWithPast(
            last_hidden_state=out.last_hidden_state.as_subclass(_FakeCudaTensor),
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
        )

    monkeypatch.setattr(model.model, "forward", fake_backbone)

    captured = {}

    def fake_muse_head_ce_sum(
        head,
        hidden,
        targets,
        *,
        output_multiplier,
        softcap,
        frozen_head,
        return_preds,
    ):
        captured["head"] = head
        captured["output_multiplier"] = output_multiplier
        captured["softcap"] = softcap
        captured["hidden_shape"] = tuple(hidden.shape)
        captured["targets"] = targets.clone()
        captured["frozen_head"] = frozen_head
        captured["return_preds"] = return_preds
        # Mark first 3 targets as correctly predicted, rest wrong.
        preds = targets.clone()
        preds[3:] = (preds[3:] + 1) % model.config.text_config.vocab_size
        return (hidden.sum() * 0.0 + 24.0).float(), preds

    monkeypatch.setattr(muse_glimmer_patches, "_muse_head_ce_sum", fake_muse_head_ce_sum)

    out = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    text_cfg = model.config.text_config
    assert out.logits is None
    assert captured["head"] is model.lm_head
    assert captured["output_multiplier"] == text_cfg.output_multiplier
    assert captured["softcap"] == text_cfg.final_logit_softcapping
    assert captured["frozen_head"] is True
    assert captured["return_preds"] is True
    assert captured["hidden_shape"] == (expected_valid, text_cfg.hidden_size)
    assert torch.all(captured["targets"] != LABEL_IGNORE_INDEX)
    assert out.loss.item() == pytest.approx(24.0 / expected_valid)
    assert out["token_accuracy"].item() == pytest.approx(3.0 / expected_valid)

    # Verify num_items_in_batch overrides normalization and trainable lm_head passes frozen_head=False.
    model.lm_head.weight.requires_grad_(True)
    out_norm = model(
        input_ids=ids,
        labels=labels,
        use_cache=False,
        skip_logits=True,
        num_items_in_batch=torch.tensor(6.0),
    )
    assert captured["frozen_head"] is False
    assert out_norm.loss.item() == pytest.approx(24.0 / 6.0)


def test_muse_scale_softcap_to_fp32_exhaustive_bfloat16_bit_exact():
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = bits[torch.isfinite(bits)]
    mult = 0.19611613513818404
    cap = 20.0
    raw = finite.detach().clone().requires_grad_(True)
    raw_ref = finite.detach().clone().requires_grad_(True)
    y = muse_scale_softcap_to_fp32(raw, mult, cap)
    y_ref = (torch.tanh((raw_ref * mult) / cap) * cap).float()
    assert y.dtype == torch.float32
    assert torch.equal(y, y_ref)
    dy = torch.linspace(-1.0, 1.0, finite.numel(), dtype=torch.float32)
    y.backward(dy)
    y_ref.backward(dy)
    assert torch.equal(raw.grad, raw_ref.grad)


def test_muse_silu_mul_bfloat16_bit_exact():
    torch.manual_seed(17)
    gate = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    up = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    gate_ref = gate.detach().clone().requires_grad_(True)
    up_ref = up.detach().clone().requires_grad_(True)

    y = muse_silu_mul(gate, up)
    y_ref = torch.nn.functional.silu(gate_ref) * up_ref
    assert torch.equal(y, y_ref)
    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    assert torch.equal(gate.grad, gate_ref.grad)
    assert torch.equal(up.grad, up_ref.grad)


@pytest.mark.parametrize("use_chunked", [False, True])
def test_muse_head_ce_sum_parity(monkeypatch, use_chunked: bool):
    torch.manual_seed(19)
    if use_chunked:
        monkeypatch.setattr(muse_glimmer_patches, "_DIRECT_HEAD_MAX_ROWS", 4)
        monkeypatch.setattr(muse_glimmer_patches, "_CHECKPOINT_HEAD_CHUNK_ROWS", 3)
    head_ref = torch.nn.Linear(16, 40, bias=False, dtype=torch.bfloat16)
    head_opt = copy.deepcopy(head_ref)
    h_ref = torch.randn(10, 16, dtype=torch.bfloat16, requires_grad=True)
    h_opt = h_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 40, (10,), dtype=torch.long)
    mult = 0.19611613513818404
    cap = 20.0

    ref_logits = (torch.tanh((head_ref(h_ref) * mult) / cap) * cap).float()
    ref_loss = torch.nn.functional.cross_entropy(ref_logits, targets, ignore_index=-100, reduction="sum")
    ref_preds = ref_logits.detach().argmax(dim=-1)
    ref_loss.backward()

    opt_loss, opt_preds = muse_glimmer_patches._muse_head_ce_sum(
        head_opt,
        h_opt,
        targets,
        output_multiplier=mult,
        softcap=cap,
        frozen_head=False,
        return_preds=True,
    )
    opt_loss.backward()
    torch.testing.assert_close(opt_loss, ref_loss, rtol=1e-5, atol=1e-5)
    assert opt_preds is not None and torch.equal(opt_preds, ref_preds)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=0, atol=0)
    w_tol = (2e-2, 4e-2) if use_chunked else (0, 0)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=w_tol[0], atol=w_tol[1])


def test_centered_rms_norm_cuda_guard_dispatch(monkeypatch):
    """Verify CUDA dispatch enters CenteredRMSNormFunction (without launching Triton on CPU-only host)."""
    seen = {}

    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

    def fake_apply(x, w, eps):
        seen["called"] = True
        seen["shape"] = tuple(x.shape)
        return x.as_subclass(torch.Tensor)

    monkeypatch.setattr(centered_rms_norm_mod.CenteredRMSNormFunction, "apply", fake_apply)
    x = torch.randn(2, 5, 19).as_subclass(_FakeCudaTensor)
    w = torch.zeros(19)
    out = centered_rms_norm(x, w, 1e-5)
    assert seen == {"called": True, "shape": (2, 5, 19)}
    assert out.shape == (2, 5, 19)


@pytest.mark.parametrize("with_scale", [True, False])
def test_rms_norm_and_mlp_patches_match_stock(with_scale, monkeypatch):
    apply_muse_glimmer_patches()
    torch.manual_seed(3)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(32, eps=1e-5, with_scale=with_scale)
    x = torch.randn(2, 5, 32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y_patched = norm(x)
    y_stock = _STOCK_RMS_FORWARD(norm, x_ref)
    torch.testing.assert_close(y_patched, y_stock, atol=1e-6, rtol=1e-6)

    model = _tiny_model().train()
    mlp = model.model.language_model.layers[0].mlp
    x_mlp = torch.randn(2, 5, model.config.text_config.hidden_size, requires_grad=True)
    x_mlp_ref = x_mlp.detach().clone().requires_grad_(True)
    y_mlp_stock = _STOCK_MLP_FORWARD(mlp, x_mlp_ref)
    y_mlp_patched = mlp(x_mlp)
    torch.testing.assert_close(y_mlp_patched, y_mlp_stock, atol=1e-6, rtol=1e-6)

    monkeypatch.setattr(muse_glimmer_patches, "fused_glu_enabled", lambda: False)
    y_mlp_eager = mlp(x_mlp)
    torch.testing.assert_close(y_mlp_eager, y_mlp_stock, atol=1e-6, rtol=1e-6)


def test_cpu_chunked_head_ce_sum_multi_chunk_matches_stock(monkeypatch):
    apply_muse_glimmer_patches()
    monkeypatch.setattr(muse_glimmer_patches, "logit_chunk_rows", lambda _vocab: 3)
    model = _tiny_model().train()
    ids = _sample_ids(model, batch=2, seq=8)
    labels = _masked_labels(ids, mask_prefix=2)
    stock_out = _run_unpatched(model, input_ids=ids, labels=labels, use_cache=False)
    patched_out = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    assert patched_out.logits is None
    torch.testing.assert_close(patched_out.loss, stock_out.loss, atol=1e-5, rtol=1e-5)
    expected_acc = (
        (
            (stock_out.logits[:, :-1].argmax(-1) == labels[:, 1:]) & (labels[:, 1:] != LABEL_IGNORE_INDEX)
        ).sum().float()
        / (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().float()
    )
    torch.testing.assert_close(patched_out["token_accuracy"], expected_acc, atol=1e-6, rtol=1e-6)


# --- Round 1 fusions: residual norm, frozen-head CE, QK-norm+RoPE, sigmoid gate, LoRA RNG, AST sanity ---


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_centered_rms_norm_residual_parity(dtype):
    torch.manual_seed(23)
    width = 64
    eps = 1e-8
    stock = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(width, eps=eps).to(dtype=dtype)
    with torch.no_grad():
        stock.weight.copy_(torch.randn(width, dtype=dtype) * 0.1)

    x_ref = torch.randn(2, 7, width, dtype=dtype, requires_grad=True)
    r_ref = torch.randn(2, 7, width, dtype=dtype, requires_grad=True)
    x_cand = x_ref.detach().clone().requires_grad_(True)
    r_cand = r_ref.detach().clone().requires_grad_(True)
    w_cand = stock.weight.detach().clone().requires_grad_(True)

    y_ref = r_ref + _STOCK_CENTERED_FORWARD(stock, x_ref)
    y_cand = centered_rms_norm_residual(x_cand, w_cand, r_cand, eps)

    atol, rtol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-6, 1e-5)
    torch.testing.assert_close(y_cand, y_ref, atol=atol, rtol=rtol)
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_cand.backward(grad_out)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_cand.grad, stock.weight.grad, atol=atol, rtol=rtol)
    assert torch.equal(r_cand.grad, grad_out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_rope", [True, False])
def test_muse_qk_norm_rope_and_sigmoid_mul_parity(dtype, has_rope):
    torch.manual_seed(29)
    bsz, seq, h_q, h_kv, head_dim = 2, 9, 8, 2, 32
    eps, q_scale = 1e-5, 3.87
    q_base = torch.randn(bsz, seq, h_q, head_dim, dtype=dtype)
    k_base = torch.randn(bsz, seq, h_kv, head_dim, dtype=dtype)
    cos = torch.randn(1, seq, head_dim, dtype=dtype) if has_rope else None
    sin = torch.randn(1, seq, head_dim, dtype=dtype) if has_rope else None

    q_ref = q_base.detach().clone().requires_grad_(True)
    k_ref = k_base.detach().clone().requires_grad_(True)
    norm_mod = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=eps, with_scale=False)
    qr = _STOCK_RMS_FORWARD(norm_mod, q_ref.transpose(1, 2)) * q_scale
    kr = _STOCK_RMS_FORWARD(norm_mod, k_ref.transpose(1, 2))
    if has_rope:
        qr, kr = modeling_muse_glimmer.apply_rotary_pos_emb(qr, kr, cos, sin)

    q_cand = q_base.detach().clone().requires_grad_(True)
    k_cand = k_base.detach().clone().requires_grad_(True)
    qc, kc = muse_qk_norm_rope(q_cand, k_cand, cos, sin, eps=eps, q_scale=q_scale)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(qc, qr, atol=atol, rtol=rtol)
    torch.testing.assert_close(kc, kr, atol=atol, rtol=rtol)

    dq_out = torch.randn_like(qr)
    dk_out = torch.randn_like(kr)
    (qr * dq_out).sum().add((kr * dk_out).sum()).backward()
    (qc * dq_out).sum().add((kc * dk_out).sum()).backward()
    torch.testing.assert_close(q_cand.grad, q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_cand.grad, k_ref.grad, atol=atol, rtol=rtol)

    # Sigmoid gate fusion parity (including frozen gate projection passing input grad).
    gate_proj = nn.Linear(64, 64, bias=False, dtype=dtype)
    gate_proj.weight.requires_grad_(False)
    h_ref = torch.randn(bsz, seq, 64, dtype=dtype, requires_grad=True)
    a_ref = torch.randn(bsz, seq, 64, dtype=dtype, requires_grad=True)
    h_cand = h_ref.detach().clone().requires_grad_(True)
    a_cand = a_ref.detach().clone().requires_grad_(True)

    y_gate_ref = a_ref * torch.sigmoid(gate_proj(h_ref))
    y_gate_cand = muse_sigmoid_mul(a_cand, gate_proj(h_cand))
    assert torch.equal(y_gate_cand, y_gate_ref)
    dy = torch.randn_like(y_gate_ref)
    y_gate_ref.backward(dy)
    y_gate_cand.backward(dy)
    assert torch.equal(a_cand.grad, a_ref.grad)
    assert torch.equal(h_cand.grad, h_ref.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("divisor", [1.0, 7.0])
def test_muse_frozen_head_ce_sum_parity_edge_cases_and_no_weight_grad(dtype, divisor):
    torch.manual_seed(31)
    head = nn.Linear(16, 40, bias=False, dtype=dtype)
    head.weight.requires_grad_(False)
    h_ref = torch.randn(10, 16, dtype=dtype, requires_grad=True)
    h_cand = h_ref.detach().clone().requires_grad_(True)

    targets = torch.tensor([3, LABEL_IGNORE_INDEX, 19, 0, 39, LABEL_IGNORE_INDEX, 7, 12, 5, 22], dtype=torch.long)
    mult, cap = 0.19611613513818404, 20.0

    logits_ref = (torch.tanh((head(h_ref) * mult) / cap) * cap).float()
    loss_ref = torch.nn.functional.cross_entropy(logits_ref, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    loss_ref = loss_ref / divisor
    preds_ref = logits_ref.detach().argmax(dim=-1)
    loss_ref.backward()

    loss_sum_cand, preds_cand = muse_frozen_head_ce_sum(
        head,
        h_cand,
        targets,
        output_multiplier=mult,
        softcap=cap,
        return_preds=True,
        chunk_rows=3,
    )
    loss_cand = loss_sum_cand / divisor
    loss_cand.backward()

    assert head.weight.grad is None
    torch.testing.assert_close(loss_cand, loss_ref, atol=1e-5, rtol=1e-5)
    assert preds_cand is not None and torch.equal(preds_cand, preds_ref)
    atol, rtol = (2e-3, 2e-2) if dtype == torch.bfloat16 else (1e-6, 1e-5)
    torch.testing.assert_close(h_cand.grad, h_ref.grad, atol=atol, rtol=rtol)


def test_muse_frozen_head_ce_sum_saturation_ties_all_masked_and_empty():
    head = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[2, 0] = 100.0
        head.weight[4, 0] = 100.0  # tie at indices 2 and 4 -> first index 2 must win
    h = torch.tensor([[10.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
    targets = torch.tensor([2], dtype=torch.long)
    loss_sum, preds = muse_frozen_head_ce_sum(head, h, targets, output_multiplier=0.2, softcap=20.0, chunk_rows=1)
    assert preds is not None and preds.item() == 2
    assert torch.isfinite(loss_sum)
    loss_sum.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # All-masked batch returns 0 loss and zero gradient.
    h2 = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
    masked = torch.full((3,), LABEL_IGNORE_INDEX, dtype=torch.long)
    loss_m, preds_m = muse_frozen_head_ce_sum(head, h2, masked, output_multiplier=0.2, softcap=20.0)
    assert loss_m.item() == 0.0 and preds_m is not None
    loss_m.backward()
    assert torch.equal(h2.grad, torch.zeros_like(h2.grad))

    # Empty 0-row input.
    h0 = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
    t0 = torch.empty(0, dtype=torch.long)
    loss_0, preds_0 = muse_frozen_head_ce_sum(head, h0, t0, output_multiplier=0.2, softcap=20.0)
    assert loss_0.item() == 0.0 and preds_0 is not None and preds_0.numel() == 0
    loss_0.backward()
    assert h0.grad is not None and h0.grad.shape == (0, 4)


def test_muse_glimmer_lora_dropout_rng_order_preserved():
    """All 7 independent LoRA 5% dropouts execute in identical RNG order against stock MuseGlimmer."""
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=(
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    )
    stock_peft = get_peft_model(_tiny_model().train(), lora_cfg)
    # Give lora_B small non-zero weights so step-1 backward produces non-zero grads on lora_A too.
    torch.manual_seed(77)
    with torch.no_grad():
        for name, param in stock_peft.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.01)
    apply_muse_glimmer_patches()
    patched_peft = get_peft_model(copy.deepcopy(_tiny_model()).train(), lora_cfg)
    patched_peft.load_state_dict(stock_peft.state_dict())
    stock_peft.train()
    patched_peft.train()

    ids = _sample_ids(stock_peft)
    labels = _masked_labels(ids, mask_prefix=4)

    torch.manual_seed(1234)
    stock_out = _run_unpatched(stock_peft, input_ids=ids, labels=labels, use_cache=False)
    stock_out.loss.backward()
    stock_rng_after = torch.get_rng_state()

    torch.manual_seed(1234)
    patched_out = patched_peft(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    patched_out.loss.backward()
    patched_rng_after = torch.get_rng_state()

    assert torch.equal(stock_rng_after, patched_rng_after)
    torch.testing.assert_close(patched_out.loss, stock_out.loss, atol=1e-5, rtol=1e-5)
    for (name, p_pat), (_, p_stk) in zip(patched_peft.named_parameters(), stock_peft.named_parameters(), strict=True):
        if p_pat.requires_grad:
            assert p_pat.grad is not None and p_pat.grad.abs().sum() > 0, name
            torch.testing.assert_close(p_pat.grad, p_stk.grad, atol=1e-5, rtol=1e-5, msg=name)


def test_triton_kernels_have_no_bare_python_numeric_globals():
    """Triton 3.6 rejects bare Python float/int module globals inside @triton.jit functions."""
    repo_root = Path(__file__).resolve().parents[3]
    kernel_files = [
        repo_root / "halo" / "kernels" / "centered_rms_norm.py",
        repo_root / "halo" / "kernels" / "muse_head_ce.py",
        repo_root / "halo" / "kernels" / "muse_attention.py",
    ]
    for path in kernel_files:
        source = path.read_text()
        tree = ast.parse(source)
        bare_numeric_globals: set[str] = set()
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, (int, float))
                and not isinstance(node.value.value, bool)
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        bare_numeric_globals.add(tgt.id)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
                for d in node.decorator_list
            )
            if not is_jit:
                continue
            referenced = {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}
            bad = referenced & bare_numeric_globals
            assert not bad, f"{path.name}:{node.name} references bare Python numeric global(s) {sorted(bad)}"
