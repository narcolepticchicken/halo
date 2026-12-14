#!/usr/bin/env python
"""CPU tests for zero-D2H host precomputation of _halo_active_shift in DistributedSFTTrainer + Muse Glimmer."""

from __future__ import annotations

import copy
import importlib.machinery
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer

if importlib.util.find_spec("clearml") is None:
    sys.modules.setdefault(
        "clearml",
        SimpleNamespace(Task=object, __spec__=importlib.machinery.ModuleSpec("clearml", None)),
    )

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.trainers.sft import DistributedSFTTrainer
from scripts.benchmarks.reference import recording
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]


def _tiny_lora_muse():
    torch.manual_seed(0)
    base = tiny_family_model(FAMILY).train()
    return get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, target_modules=r".*language_model\.layers\.\d+\.self_attn\.q_proj"),
    )


def _dummy_trainer(model, *, cp_mode: bool = False, loss_type: str = "nll"):
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=cp_mode, cp_size=2 if cp_mode else 1)
    trainer.args = SimpleNamespace(use_liger_kernel=False, prediction_loss_only=False, loss_type=loss_type)
    trainer.aux_loss_enabled = False
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    return trainer


@pytest.mark.parametrize("mask_mode", ["partial", "all_active", "all_masked"])
def test_prepare_inputs_precomputes_active_shift_and_avoids_nonzero_in_forward(monkeypatch, mask_mode: str):
    apply_muse_glimmer_patches()
    model_ref = _tiny_lora_muse()
    model_opt = copy.deepcopy(model_ref).train()

    vocab = model_ref.config.get_text_config().vocab_size
    ids = torch.randint(0, vocab, (2, 10), generator=torch.Generator().manual_seed(11))
    attention_mask = torch.ones_like(ids)
    if mask_mode == "partial":
        labels = ids.clone()
        labels[:, :4] = LABEL_IGNORE_INDEX
    elif mask_mode == "all_active":
        labels = ids.clone()
    else:
        labels = torch.full_like(ids, LABEL_IGNORE_INDEX)

    raw_batch = {"input_ids": ids, "attention_mask": attention_mask, "labels": labels}
    trainer = _dummy_trainer(model_opt)

    monkeypatch.setattr(Trainer, "_prepare_inputs", lambda _self, inp: dict(inp))
    prepared = trainer._prepare_inputs(raw_batch)
    assert "_halo_active_shift" in prepared
    idx_dev, tgt_dev, all_active, total_shift = prepared["_halo_active_shift"]
    assert total_shift == 2 * 9
    assert all_active is (mask_mode == "all_active")
    if mask_mode == "partial":
        assert idx_dev.numel() == 12 and tgt_dev.numel() == 12
    elif mask_mode == "all_active":
        assert idx_dev.numel() == 0 and tgt_dev.numel() == 18
    else:
        assert idx_dev.numel() == 0 and tgt_dev.numel() == 0

    # BatchRecorder & digests must ignore tuple _halo_active_shift completely.
    assert recording.batch_digest(prepared) == recording.batch_digest(raw_batch)
    assert recording.layout_digest(prepared) == recording.layout_digest(raw_batch)

    trainer._add_trl_forward_inputs(prepared, prediction_loss_only=None)
    assert "_halo_active_shift" in prepared

    # Reference fallback without _halo_active_shift.
    out_ref = model_ref(
        input_ids=ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
        skip_logits=True,
        return_token_accuracy=True,
    )
    out_ref.loss.backward()

    # Optimized path MUST NOT invoke torch.nonzero inside forward!
    def forbid_nonzero(*_args, **_kwargs):
        raise AssertionError("torch.nonzero called during model forward with _halo_active_shift!")

    monkeypatch.setattr(torch, "nonzero", forbid_nonzero)
    out_opt = model_opt(**prepared, use_cache=False)
    assert out_opt.logits is None
    torch.testing.assert_close(out_opt.loss, out_ref.loss, atol=1e-6, rtol=1e-6)
    assert torch.equal(out_opt["token_accuracy"], out_ref["token_accuracy"])
    out_opt.loss.backward()
    for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
        if p1.requires_grad:
            assert p2.grad is not None, n2
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-5, msg=n1)


def test_prepare_inputs_and_cleanup_guards(monkeypatch):
    apply_muse_glimmer_patches()
    model = _tiny_lora_muse()
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(0, vocab, (2, 8))
    labels = ids.clone()
    monkeypatch.setattr(Trainer, "_prepare_inputs", lambda _self, inp: dict(inp))

    # 1) Skipped under CP mode.
    tr_cp = _dummy_trainer(model, cp_mode=True)
    assert "_halo_active_shift" not in tr_cp._prepare_inputs({"input_ids": ids, "labels": labels})

    # 2) Skipped when shift_labels already present.
    tr = _dummy_trainer(model)
    assert "_halo_active_shift" not in tr._prepare_inputs(
        {"input_ids": ids, "labels": labels, "shift_labels": labels[:, 1:]}
    )

    # 3) Skipped when model lacks _supports_skip_logits.
    plain_model = copy.deepcopy(model)
    tr_plain = _dummy_trainer(plain_model)
    monkeypatch.setattr(plain_model, "_supports_skip_logits", False)
    monkeypatch.setattr(plain_model.get_base_model(), "_supports_skip_logits", False)
    assert "_halo_active_shift" not in tr_plain._prepare_inputs({"input_ids": ids, "labels": labels})

    # 4) Popped by _add_trl_forward_inputs under DFT token scaling or eval when skip_logits=False.
    tr_dft = _dummy_trainer(model, loss_type="dft")
    prep_dft = tr_dft._prepare_inputs({"input_ids": ids, "labels": labels})
    assert "_halo_active_shift" in prep_dft
    tr_dft._add_trl_forward_inputs(prep_dft, prediction_loss_only=None)
    assert "_halo_active_shift" not in prep_dft

    model.eval()
    prep_eval = tr._prepare_inputs({"input_ids": ids, "labels": labels})
    assert "_halo_active_shift" in prep_eval
    tr._add_trl_forward_inputs(prep_eval, prediction_loss_only=False)
    assert prep_eval["skip_logits"] is False
    assert "_halo_active_shift" not in prep_eval
