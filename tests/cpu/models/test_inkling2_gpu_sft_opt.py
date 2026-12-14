#!/usr/bin/env python
"""CPU parity and contract tests for Inkling 2 GPU SFT optimizations: softcapped SwiGLU Triton/CPU autograd,
unweighted RMSNorm, active-token fused head CE (``skip_logits``), and ``DistributedSFTTrainer`` metric/flag hooks."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2ForCausalLM,
    Inkling2SoftcappedSwiGLU,
    Inkling2UnweightedRMSNorm,
)
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)

import halo.models.families.inkling2 as inkling2_patches
from halo.kernels.softcapped_swiglu import SoftcappedSwiGLUFunction, softcapped_swiglu
from halo.models import kernel_warmups
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_softcapped_swiglu
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_TEXT,
    excite_messages,
    tiny_inkling2_loop_config,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

TOLERANCE = 1e-4
LENGTH = 24
LORA_TARGET_PATTERN = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"

_STOCK_SWIGLU_AND_NORM = """
import sys, torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopUnweightedRMSNorm,
)
assert not any(name == "halo" or name.startswith("halo.") for name in sys.modules)
payload = torch.load(sys.argv[1])
cfg = Inkling2LoopTextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0, rms_norm_eps=1e-6)
swiglu = Inkling2LoopSoftcappedSwiGLU(cfg)
norm = Inkling2LoopUnweightedRMSNorm(eps=1e-6)

g = payload["gate"].clone().requires_grad_(True)
u = payload["up"].clone().requires_grad_(True)
swiglu_out = swiglu(g, u)
(swiglu_out * payload["swiglu_cotangent"]).sum().backward()

x = payload["norm_in"].clone().requires_grad_(True)
norm_out = norm(x)
(norm_out * payload["norm_cotangent"]).sum().backward()

torch.save(
    {
        "swiglu_out": swiglu_out.detach(),
        "gate_grad": g.grad.detach(),
        "up_grad": u.grad.detach(),
        "norm_out": norm_out.detach(),
        "norm_grad": x.grad.detach(),
    },
    sys.argv[2],
)
"""

_STOCK_HEAD_RUN = """
import sys, torch
sys.modules["causal_conv1d"] = None
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
assert not any(name == "halo" or name.startswith("halo.") for name in sys.modules)

model_dir, is_vlm, out_path = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
auto_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
model = auto_cls.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
lora_cfg = LoraConfig(
    r=4,
    lora_alpha=8,
    lora_dropout=0.0,
    target_modules=sys.argv[4],
    bias="none",
)
model = get_peft_model(model, lora_cfg).train()
for name, param in model.named_parameters():
    if "lora_" in name:
        with torch.no_grad():
            param.copy_(torch.load(f"{model_dir}/lora_weights.pt")[name])
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

batch = torch.load(f"{model_dir}/batch.pt")
kwargs = {"input_ids": batch["input_ids"], "labels": batch["labels"], "use_cache": False}
if "num_items_in_batch" in batch:
    kwargs["num_items_in_batch"] = batch["num_items_in_batch"]
out = model(**kwargs)
out.loss.backward()
grads = {name: param.grad.detach() for name, param in model.named_parameters() if param.grad is not None}
torch.save({"loss": out.loss.detach(), "logits": out.logits.detach(), "grads": grads}, out_path)
"""


def _gap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12)).item()


def _init_nonzero_lora_weights(peft_model: nn.Module) -> dict[str, torch.Tensor]:
    lora_weights = {}
    gen = torch.Generator().manual_seed(17)
    for name, param in peft_model.named_parameters():
        if "lora_B" in name:
            val = torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.1
            with torch.no_grad():
                param.copy_(val)
            lora_weights[name] = val
        elif "lora_A" in name:
            lora_weights[name] = param.detach().clone()
    return lora_weights


def test_softcapped_swiglu_gradcheck_fp64_and_fp32():
    values = [-150.0, -101.0, -8.0, -1.5, 0.0, 1.5, 8.0, 101.0, 150.0]
    gate = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    up = torch.tensor(list(reversed(values)), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(SoftcappedSwiGLUFunction.apply, (gate, up, 4.0, 25.0))
    assert torch.autograd.gradcheck(lambda g, u: softcapped_swiglu(g, u, 4.0, 25.0), (gate, up))

    # fp32 analytical gradient vs autograd over eager PyTorch expression (including saturated values)
    gate32 = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    up32 = torch.tensor(list(reversed(values)), dtype=torch.float32, requires_grad=True)
    cotangent = torch.linspace(-1.0, 1.0, len(values), dtype=torch.float32)
    actual_out = SoftcappedSwiGLUFunction.apply(gate32, up32, 4.0, 25.0)
    actual_g, actual_u = torch.autograd.grad(actual_out, (gate32, up32), cotangent)

    ref_g32 = gate32.detach().clone().requires_grad_(True)
    ref_u32 = up32.detach().clone().requires_grad_(True)
    ref_out = (4.0 * torch.tanh(ref_g32 / 4.0)) * torch.sigmoid(ref_g32) * (25.0 * torch.tanh(ref_u32 / 25.0))
    ref_g, ref_u = torch.autograd.grad(ref_out, (ref_g32, ref_u32), cotangent)
    torch.testing.assert_close(actual_out.detach(), ref_out.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_g, ref_g, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_u, ref_u, rtol=1e-6, atol=1e-6)


def test_softcapped_swiglu_empty_tensor_guard():
    gate = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    up = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
    out = softcapped_swiglu(gate, up, 4.0, 25.0)
    assert out.shape == (0, 16)
    out.sum().backward()
    assert gate.grad.shape == (0, 16)
    assert up.grad.shape == (0, 16)


def test_patched_swiglu_and_rmsnorm_match_stock(tmp_path):
    values = [-200.0, -105.0, -12.0, -3.0, -0.5, 0.0, 0.5, 3.0, 12.0, 105.0, 200.0, 1.25]
    gate = torch.tensor(values, dtype=torch.float32).reshape(3, 4)
    up = torch.tensor(list(reversed(values)), dtype=torch.float32).reshape(3, 4)
    swiglu_cotangent = torch.linspace(-1.0, 1.0, 12).reshape(3, 4)
    norm_in = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(11), dtype=torch.float32)
    norm_cotangent = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(12), dtype=torch.float32)

    in_path, out_path = tmp_path / "in.pt", tmp_path / "stock.pt"
    torch.save(
        {
            "gate": gate,
            "up": up,
            "swiglu_cotangent": swiglu_cotangent,
            "norm_in": norm_in,
            "norm_cotangent": norm_cotangent,
        },
        in_path,
    )
    subprocess.run(
        [sys.executable, "-I", "-c", _STOCK_SWIGLU_AND_NORM, str(in_path), str(out_path)],
        check=True,
        timeout=120,
    )
    expected = torch.load(out_path)

    apply_inkling2_patches()
    cfg = inkling2_loop_modeling.Inkling2LoopTextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0, rms_norm_eps=1e-6)
    swiglu = inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(cfg)
    norm = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(eps=1e-6)

    # Also exercise non-contiguous chunk(2, dim=-1) inputs as produced by Inkling2LoopExperts.
    gate_up = torch.cat([gate, up], dim=-1).requires_grad_(True)
    g_chunk, u_chunk = gate_up.chunk(2, dim=-1)
    actual_swiglu = swiglu(g_chunk, u_chunk)
    (actual_swiglu * swiglu_cotangent).sum().backward()
    g_grad, u_grad = gate_up.grad.chunk(2, dim=-1)

    torch.testing.assert_close(actual_swiglu.detach(), expected["swiglu_out"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(g_grad, expected["gate_grad"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(u_grad, expected["up_grad"], rtol=1e-6, atol=1e-6)

    x = norm_in.clone().requires_grad_(True)
    actual_norm = norm(x)
    (actual_norm * norm_cotangent).sum().backward()
    torch.testing.assert_close(actual_norm.detach(), expected["norm_out"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x.grad.detach(), expected["norm_grad"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("is_vlm", [True, False], ids=["conditional_generation", "causal_lm"])
def test_full_model_skip_logits_matches_stock_and_unfused(tmp_path, is_vlm):
    torch.manual_seed(0)
    if is_vlm:
        cfg = tiny_inkling2_loop_config()
        cfg.text_config.final_logit_softcapping = 30.0
        base_model = Inkling2LoopForConditionalGeneration(cfg)
    else:
        cfg = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": 30.0})
        base_model = Inkling2LoopForCausalLM(cfg)
    excite_messages(base_model)
    assert base_model.config.get_text_config().unpadded_vocab_size < base_model.config.get_text_config().vocab_size
    model_dir = tmp_path / "model"
    base_model.save_pretrained(model_dir)

    unpadded_vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    input_ids = torch.randint(3, unpadded_vocab, (2, LENGTH), generator=torch.Generator().manual_seed(5))
    labels = input_ids.clone()
    labels[:, : LENGTH // 2] = -100  # prompt masking
    batch = {"input_ids": input_ids, "labels": labels}
    if not is_vlm:
        batch["num_items_in_batch"] = torch.tensor(17)
    torch.save(batch, model_dir / "batch.pt")

    auto_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    apply_inkling2_patches()

    def build_peft(seed_lora: dict[str, torch.Tensor] | None = None):
        loaded = auto_cls.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
        lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGET_PATTERN, bias="none")
        peft_mod = get_peft_model(loaded, lora_cfg).train()
        if seed_lora is None:
            seed_lora = _init_nonzero_lora_weights(peft_mod)
        else:
            for name, param in peft_mod.named_parameters():
                if name in seed_lora:
                    with torch.no_grad():
                        param.copy_(seed_lora[name])
        peft_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        return peft_mod, seed_lora

    unfused_model, lora_weights = build_peft()
    torch.save(lora_weights, model_dir / "lora_weights.pt")

    stock_out_path = tmp_path / "stock_run.pt"
    subprocess.run(
        [sys.executable, "-I", "-c", _STOCK_HEAD_RUN, str(model_dir), "1" if is_vlm else "0", str(stock_out_path), LORA_TARGET_PATTERN],
        check=True,
        timeout=300,
    )
    expected = torch.load(stock_out_path)

    fwd_kwargs = {"input_ids": input_ids, "labels": labels, "use_cache": False}
    if "num_items_in_batch" in batch:
        fwd_kwargs["num_items_in_batch"] = batch["num_items_in_batch"]

    unfused_out = unfused_model(**fwd_kwargs, skip_logits=False)
    unfused_out.loss.backward()
    unfused_grads = {n: p.grad.detach() for n, p in unfused_model.named_parameters() if p.grad is not None}

    fused_model, _ = build_peft(lora_weights)
    fused_out = fused_model(**fwd_kwargs, skip_logits=True, return_token_accuracy=True)
    assert fused_out.logits is None
    assert "token_accuracy" in fused_out
    fused_out.loss.backward()
    fused_grads = {n: p.grad.detach() for n, p in fused_model.named_parameters() if p.grad is not None}

    assert _gap(unfused_out.logits.detach(), expected["logits"]) < TOLERANCE
    torch.testing.assert_close(unfused_out.loss.detach(), expected["loss"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(fused_out.loss.detach(), expected["loss"], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(fused_out.loss.detach(), unfused_out.loss.detach(), rtol=1e-5, atol=1e-6)

    assert fused_grads.keys() == expected["grads"].keys() == unfused_grads.keys()
    assert any("lora_" in name for name in fused_grads)
    for name in fused_grads:
        assert _gap(fused_grads[name], expected["grads"][name]) < TOLERANCE, f"grad mismatch on {name}"
        assert _gap(fused_grads[name], unfused_grads[name]) < TOLERANCE, f"fused vs unfused mismatch on {name}"

    # Token accuracy parity via DistributedSFTTrainer._record_loss_metrics
    unfused_metrics = WorldMetrics()
    fused_metrics = WorldMetrics()
    _record_loss_metrics(unfused_metrics, unfused_out, {"input_ids": input_ids}, labels, None, training=True)
    _record_loss_metrics(fused_metrics, fused_out, {"input_ids": input_ids}, labels, None, training=True)
    unfused_flushed = unfused_metrics.flush()
    fused_flushed = fused_metrics.flush()
    assert unfused_flushed["mean_token_accuracy"] == pytest.approx(
        fused_flushed["mean_token_accuracy"], rel=1e-5, abs=1e-6
    )
    assert unfused_flushed["attended_tokens"] == fused_flushed["attended_tokens"]


def test_inkling2_non_loop_patches_and_skip_logits():
    apply_inkling2_patches()
    cfg = Inkling2TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        vocab_size=128,
        unpadded_vocab_size=120,
        sliding_window_size=8,
        rel_extent=8,
        d_rel=4,
        n_layers_per_attn_res_block=2,
        final_logit_softcapping=30.0,
    )
    swiglu = Inkling2SoftcappedSwiGLU(cfg)
    g = torch.randn(2, 8, requires_grad=True)
    u = torch.randn(2, 8, requires_grad=True)
    torch.testing.assert_close(
        swiglu(g, u),
        (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0)),
    )
    norm = Inkling2UnweightedRMSNorm(eps=cfg.rms_norm_eps)
    x = torch.randn(2, 8, 64)
    torch.testing.assert_close(norm(x), x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.rms_norm_eps))

    model = Inkling2ForCausalLM(cfg).eval()
    input_ids = torch.randint(0, 120, (1, 10))
    labels = input_ids.clone()
    labels[:, :4] = -100
    unfused = model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    fused = model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True)
    assert fused.logits is None
    torch.testing.assert_close(fused.loss, unfused.loss, rtol=1e-5, atol=1e-6)


def test_all_ignored_labels_zero_connects_and_returns_zero_loss():
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGET_PATTERN, bias="none")
    peft_model = get_peft_model(model, lora_cfg).train()
    base = peft_model.get_base_model()
    base.lm_head.weight.requires_grad_(True)

    input_ids = torch.randint(3, TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], (2, 10))
    labels = torch.full_like(input_ids, -100)
    out = peft_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True)
    assert out.logits is None
    assert out.loss.item() == 0.0
    assert torch.isfinite(out.loss)
    assert out["token_accuracy"].item() == 0.0
    out.loss.backward()

    assert base.lm_head.weight.grad is not None
    assert torch.count_nonzero(base.lm_head.weight.grad) == 0
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in trainable)


def test_mocked_fused_head_ce_sum_called_with_compacted_active_tokens(monkeypatch):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(
        Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": 30.0})
    )
    hidden = torch.randn(2, 6, model.config.hidden_size, requires_grad=True)
    labels = torch.tensor(
        [
            [-100, -100, 10, 20, -100, 30],
            [-100, 5, -100, -100, 15, -100],
        ],
        dtype=torch.long,
    )
    # Shifted targets: [[-100, 10, 20, -100, 30], [5, -100, -100, 15, -100]] -> 5 active tokens
    expected_targets = [10, 20, 30, 5, 15]

    monkeypatch.setattr(
        model.model,
        "forward",
        lambda **kwargs: SimpleNamespace(
            last_hidden_state=hidden, cache=None, hidden_states=None, attentions=None, router_logits=None
        ),
    )

    calls = []

    def spy_fused_head_ce_sum(head, transform, active_hidden, active_targets, *, frozen_head=False):
        calls.append(
            {
                "head": head,
                "softcap": transform.softcap,
                "vocab_size": transform.vocab_size,
                "active_hidden_shape": tuple(active_hidden.shape),
                "active_targets": active_targets.tolist(),
                "frozen_head": frozen_head,
            }
        )
        logits = transform.scale_logits(head(active_hidden).float()[..., : transform.vocab_size])
        loss = torch.nn.functional.cross_entropy(logits, active_targets, reduction="sum")
        return loss, logits.argmax(dim=-1)

    monkeypatch.setattr(inkling2_patches, "fused_head_ce_sum", spy_fused_head_ce_sum)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    model.lm_head.weight.requires_grad_(False)
    out = model(
        input_ids=torch.zeros_like(labels),
        labels=labels,
        use_cache=False,
        skip_logits=True,
        return_token_accuracy=True,
    )
    assert out.logits is None
    assert len(calls) == 1
    assert calls[0]["head"] is model.lm_head
    assert calls[0]["softcap"] == 30.0
    assert calls[0]["vocab_size"] == TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    assert calls[0]["active_hidden_shape"] == (5, model.config.hidden_size)
    assert calls[0]["active_targets"] == expected_targets
    assert calls[0]["frozen_head"] is True
    assert "token_accuracy" in out


def test_sft_trainer_injects_skip_logits_for_inkling2_without_liger():
    apply_inkling2_patches()
    assert inkling2_modeling.Inkling2ForCausalLM._supports_skip_logits is True
    assert inkling2_modeling.Inkling2ForConditionalGeneration._supports_skip_logits is True
    assert inkling2_loop_modeling.Inkling2LoopForCausalLM._supports_skip_logits is True
    assert inkling2_loop_modeling.Inkling2LoopForConditionalGeneration._supports_skip_logits is True

    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    peft_model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGET_PATTERN, bias="none")
    )
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = peft_model
    trainer.args = SimpleNamespace(use_liger_kernel=False, prediction_loss_only=False, loss_type="nll")
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.aux_loss_enabled = False

    assert trainer._model_supports_skip_logits is True
    inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}
    trainer._add_trl_forward_inputs(inputs, prediction_loss_only=None)
    assert inputs["skip_logits"] is True
    assert inputs["return_token_accuracy"] is True
    assert inputs["use_token_scaling"] is False


def test_softcapped_swiglu_warmup_registration_and_mocked_cuda(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    assert warm_inkling2_softcapped_swiglu in kernel_warmups._warmups

    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    calls = []
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inkling2_patches, "warm_softcapped_swiglu_kernels", lambda *args: calls.append(args))
    orig_params = model.parameters
    monkeypatch.setattr(
        model,
        "parameters",
        lambda recurse=True: (
            SimpleNamespace(is_cuda=True, device=cuda, dtype=p.dtype) for p in orig_params(recurse=recurse)
        ),
    )
    warm_inkling2_softcapped_swiglu(model)
    assert len(calls) == 1
    assert calls[0][0] == cuda
    assert calls[0][1] == torch.float32
    assert calls[0][2:] == (
        float(TINY_INKLING2_LOOP_TEXT.get("mlp_gate_softcap", 4.0)),
        float(TINY_INKLING2_LOOP_TEXT.get("mlp_up_softcap", 25.0)),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
