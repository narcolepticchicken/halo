#!/usr/bin/env python
"""Ministral 3 and Mistral 4 fused fp32 Triton scaled-RoPE, ATen varlen FlashAttention-2, Liger RMSNorm + SwiGLU,
and packed varlen Offline GRPO log-prob scoring: exact forward and backward parity against eager and per-row dense
oracles, including stepped llama-4 query scaling past ``original_max_position_embeddings`` and load-time warm-up."""

import functools

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    Ministral3Config,
    Ministral3ForCausalLM,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    Mistral4Config,
)

from halo.env import env_pinned
from halo.kernels.mistral_scaled_rope import mistral_scaled_rope, mistral_scaled_rope_eager
from halo.kernels.varlen_flash_attention import (
    aten_varlen_flash_attention,
    hopper_fa3_dense_attention,
    supports_aten_varlen_flash_attention,
    supports_hopper_fa3_attention,
)
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.families.mistral_attention import apply_mistral_attention_patches, warm_mistral_kernels
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 42
_STEPPED_ROPE = {
    "rope_type": "yarn",
    "type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 32,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}
_FP32_TOL = 1e-5
_BF16_ROPE_TOL = 1e-2
_VARLEN_ATTN_TOL = 1e-2
_FP32_PACKED_LOGP_TOL = 1e-4
_BF16_PACKED_LOGP_TOL = 2.5e-2
_BF16_PACKED_GRAD_FRO_TOL = 3.5e-2


class _TestScorer(LogprobScoringMixin):
    temperature = 1.0


def _check_scaled_rope_parity(
    device: torch.device,
    *,
    dtype: torch.dtype,
    nope_dim: int,
    rope_dim: int,
    interleaved: bool,
    beta: float,
    max_pos: int,
) -> None:
    torch.manual_seed(_SEED)
    batch, seq_len, q_heads, k_heads = 2, 160, 8, 2 if nope_dim == 0 else 1
    q = torch.randn((batch, seq_len, q_heads, nope_dim + rope_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.randn((batch, seq_len, k_heads, rope_dim), device=device, dtype=dtype, requires_grad=True)
    angles = torch.randn((1, seq_len, rope_dim // 2), device=device, dtype=torch.float32)
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
    # Span positions [0, 5 * max_pos) with mid-sequence 0 restarts to exercise stepped scaling and packed segments.
    pos0 = torch.cat((torch.arange(96, device=device), torch.arange(64, device=device)))
    pos1 = torch.cat((torch.arange(45, device=device), torch.arange(115, device=device)))
    position_ids = torch.stack((pos0, pos1), dim=0)

    q_ref = q.detach().float().clone().requires_grad_(True)
    k_ref = k.detach().float().clone().requires_grad_(True)
    q_ref_out, k_ref_out = mistral_scaled_rope_eager(
        q_ref,
        k_ref,
        cos.float(),
        sin.float(),
        position_ids,
        beta=beta,
        max_position_embeddings=max_pos,
        nope_dim=nope_dim,
        interleaved=interleaved,
    )
    dq_seed = torch.randn_like(q)
    dk_seed = torch.randn_like(k)
    ((q_ref_out * dq_seed.float()).sum() + (k_ref_out * dk_seed.float()).sum()).backward()

    q_tri, k_tri = mistral_scaled_rope(
        q,
        k,
        cos,
        sin,
        position_ids,
        beta=beta,
        max_position_embeddings=max_pos,
        nope_dim=nope_dim,
        interleaved=interleaved,
    )
    ((q_tri * dq_seed).sum() + (k_tri * dk_seed).sum()).backward()

    tol = _FP32_TOL if dtype == torch.float32 else _BF16_ROPE_TOL
    errs = {
        "q_fwd": fro_rel_err(q_tri.float(), q_ref_out),
        "k_fwd": fro_rel_err(k_tri.float(), k_ref_out),
        "dq": fro_rel_err(q.grad.float(), q_ref.grad),
        "dk": fro_rel_err(k.grad.float(), k_ref.grad),
    }
    log(
        f"  scaled_rope[{dtype}, nope={nope_dim}, interleave={interleaved}, beta={beta}, max_pos={max_pos}]: "
        + " ".join(f"{name}={val:.2e}" for name, val in errs.items())
    )
    for name, err in errs.items():
        assert err <= tol, f"{name} error {err:.3e} > {tol:.3e}"


def _check_varlen_flash_attention_parity(device: torch.device, *, v_head_dim: int) -> None:
    head_dim = 128
    assert supports_aten_varlen_flash_attention(torch.bfloat16, head_dim)
    torch.manual_seed(_SEED)
    lengths = (96, 48, 128)
    total = sum(lengths)
    q = torch.randn((total, 8, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((total, 2, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((total, 2, v_head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 96, 144, 272], device=device, dtype=torch.int32)
    grad_out = torch.randn((total, 8, v_head_dim), device=device, dtype=torch.bfloat16)

    out = aten_varlen_flash_attention(q, k, v, cu, cu, max(lengths), max(lengths), is_causal=True)
    (out * grad_out).sum().backward()

    # Reference: per-segment SDPA with FlashAttention backend (padded value dim for MLA).
    ref_outs, ref_dqs, ref_dks, ref_dvs = [], [], [], []
    offset = 0
    for length in lengths:
        qs = q[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        ks = k[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        vs = v[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        vs_pad = torch.nn.functional.pad(vs, (0, head_dim - v_head_dim)) if v_head_dim != head_dim else vs
        so = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs_pad, is_causal=True, enable_gqa=True)
        if v_head_dim != head_dim:
            so = so[..., :v_head_dim]
        so_thd = so.squeeze(0).transpose(0, 1)
        (so_thd * grad_out[offset : offset + length]).sum().backward()
        ref_outs.append(so_thd.detach())
        ref_dqs.append(qs.grad.squeeze(0).transpose(0, 1))
        ref_dks.append(ks.grad.squeeze(0).transpose(0, 1))
        ref_dvs.append(vs.grad.squeeze(0).transpose(0, 1))
        offset += length

    ref_out = torch.cat(ref_outs, dim=0)
    ref_dq = torch.cat(ref_dqs, dim=0)
    ref_dk = torch.cat(ref_dks, dim=0)
    ref_dv = torch.cat(ref_dvs, dim=0)
    errs = {
        "out": max_abs_rel_err(out, ref_out),
        "dq": fro_rel_err(q.grad.float(), ref_dq.float()),
        "dk": fro_rel_err(k.grad.float(), ref_dk.float()),
        "dv": fro_rel_err(v.grad.float(), ref_dv.float()),
    }
    log(f"  aten_varlen_flash[v_dim={v_head_dim}]: " + " ".join(f"{k_}={v_:.2e}" for k_, v_ in errs.items()))
    for name, err in errs.items():
        assert err <= _VARLEN_ATTN_TOL, f"{name} error {err:.3e} > {_VARLEN_ATTN_TOL:.3e}"


def _tiny_ministral3_config() -> Ministral3Config:
    cfg = Ministral3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        rope_parameters=dict(_STEPPED_ROPE),
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _tiny_mistral4_composite_config() -> Mistral3Config:
    text = Mistral4Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
        kv_lora_rank=32,
        q_lora_rank=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        rope_interleave=True,
        rope_parameters=dict(_STEPPED_ROPE),
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    text._attn_implementation = "sdpa"
    cfg = Mistral3Config(text_config=text)
    cfg._attn_implementation = "sdpa"
    return cfg


def _ragged_batch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """4 ragged rows crossing ``original_max_position_embeddings=32`` up to 4x, left-padded prompts + right-padded completions."""
    torch.manual_seed(_SEED)
    prompt_lens = (40, 12, 75, 20)
    comp_lens = (36, 54, 28, 18)
    max_p, max_c = max(prompt_lens), max(comp_lens)
    total_w = max_p + max_c
    ids = torch.zeros((len(prompt_lens), total_w), dtype=torch.long, device=device)
    mask = torch.zeros((len(prompt_lens), total_w), dtype=torch.long, device=device)
    for row, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        lo = max_p - p_len
        hi = max_p + c_len
        ids[row, lo:hi] = torch.randint(3, 250, (p_len + c_len,), device=device)
        mask[row, lo:hi] = 1
    return ids, mask, max_c


def _check_packed_vs_serial_grpo_scoring(device: torch.device, model_builder, label: str) -> None:
    apply_mistral_attention_patches()
    torch.manual_seed(_SEED)
    model = model_builder().to(device=device, dtype=torch.bfloat16).train()
    warm_mistral_kernels(model)
    ids, mask, keep = _ragged_batch(device)
    scorer = _TestScorer()

    backbone = model.base_model
    call_counts = {"serial": 0, "packed": 0}
    mode = "serial"
    handle = backbone.register_forward_pre_hook(lambda *_args: call_counts.__setitem__(mode, call_counts[mode] + 1))
    try:
        model.zero_grad(set_to_none=True)
        with env_pinned("HALO_MISTRAL_PACKED_LOGPROBS", "0"):
            lp_serial, ent_serial, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), True)
            (lp_serial * mask[:, -keep:]).sum().backward()
        serial_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

        mode = "packed"
        model.zero_grad(set_to_none=True)
        with env_pinned("HALO_MISTRAL_PACKED_LOGPROBS", "1"):
            lp_packed, ent_packed, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), True)
            (lp_packed * mask[:, -keep:]).sum().backward()
        packed_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    finally:
        handle.remove()

    assert call_counts["serial"] == ids.size(0), f"expected {ids.size(0)} serial forwards, got {call_counts['serial']}"
    assert call_counts["packed"] == 1, f"expected 1 packed varlen forward, got {call_counts['packed']}"

    valid = mask[:, -keep:].bool()
    lp_err = (lp_packed[valid] - lp_serial[valid]).abs().max().item()
    ent_err = (ent_packed[valid] - ent_serial[valid]).abs().max().item()
    worst_grad = max(fro_rel_err(packed_grads[n], serial_grads[n]) for n in serial_grads)
    log(
        f"  packed_vs_serial[{label}]: calls {call_counts['serial']}->1, "
        f"lp_max_abs={lp_err:.2e}, ent_max_abs={ent_err:.2e}, worst_grad_fro={worst_grad:.2e}"
    )
    assert lp_err <= _BF16_PACKED_LOGP_TOL, f"{label} logprob max abs diff {lp_err:.3e} > {_BF16_PACKED_LOGP_TOL}"
    assert ent_err <= _BF16_PACKED_LOGP_TOL, f"{label} entropy max abs diff {ent_err:.3e} > {_BF16_PACKED_LOGP_TOL}"
    assert worst_grad <= _BF16_PACKED_GRAD_FRO_TOL, f"{label} grad Fro diff {worst_grad:.3e} > {_BF16_PACKED_GRAD_FRO_TOL}"


def _check_ministral3_liger_fusion_parity(device: torch.device) -> None:
    """Eager Ministral3 before Liger patch vs Liger-patched Ministral3 (native F.rms_norm + fused SwiGLU + scaled-RoPE)."""
    cfg = _tiny_ministral3_config()
    torch.manual_seed(_SEED)
    with env_pinned("HALO_MISTRAL_SCALED_ROPE", "0"):
        ref_model = Ministral3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
        ids, mask, _ = _ragged_batch(device)
        labels = ids.clone().masked_fill(mask == 0, -100)
        ref_loss = ref_model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
        ref_loss.backward()
        ref_grads = {n: p.grad.detach().float().clone() for n, p in ref_model.named_parameters() if p.grad is not None}
        state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    applied = apply_liger_kernel(cfg)
    assert applied is not None and applied.get("rms_norm") and applied.get("swiglu")
    apply_mistral_attention_patches()
    fused_model = Ministral3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    fused_model.load_state_dict(state)
    warm_mistral_kernels(fused_model)

    fused_loss = fused_model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
    fused_loss.backward()
    loss_diff = abs(fused_loss.item() - ref_loss.item())
    worst_grad = max(
        fro_rel_err(p.grad.detach().float(), ref_grads[n])
        for n, p in fused_model.named_parameters()
        if p.grad is not None
    )
    log(f"  ministral3_liger+rope_parity: loss_diff={loss_diff:.2e}, worst_grad_fro={worst_grad:.2e}")
    assert loss_diff <= 1e-2, f"Liger+RoPE Ministral3 loss diff {loss_diff:.3e}"
    assert worst_grad <= _BF16_PACKED_GRAD_FRO_TOL, f"Liger+RoPE Ministral3 grad diff {worst_grad:.3e}"


def _check_peft_gc_relax_fused_lora_and_fa3_dense_parity(device: torch.device) -> None:
    """PEFT Ministral3 composite: GC-relaxed + fused LoRA + FA3 dense/varlen matches GC-on stock LoRA + FA2."""
    apply_liger_kernel(_tiny_ministral3_config())
    apply_mistral_attention_patches()
    torch.manual_seed(_SEED)
    cfg = Mistral3Config(text_config=_tiny_ministral3_config())
    cfg._attn_implementation = "sdpa"
    target = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    model = get_peft_model(
        Mistral3ForConditionalGeneration(cfg),
        LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=target),
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    model = model.to(device=device, dtype=torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    warm_mistral_kernels(model)
    ids, mask, keep = _ragged_batch(device)
    scorer = _TestScorer()

    model.zero_grad(set_to_none=True)
    with (
        env_pinned("HALO_MISTRAL_AUTO_CHECKPOINT_RELAX", "0"),
        env_pinned("HALO_MISTRAL_FUSED_LORA", "0"),
        env_pinned("HALO_MISTRAL_FA3", "0"),
    ):
        lp_ref, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        (lp_ref * mask[:, -keep:]).sum().backward()
    ref_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    with (
        env_pinned("HALO_MISTRAL_AUTO_CHECKPOINT_RELAX", "1"),
        env_pinned("HALO_MISTRAL_FUSED_LORA", "1"),
        env_pinned("HALO_MISTRAL_FA3", "1"),
    ):
        lp_v2, _, _ = scorer._chunked_logps_impl(model, ids, mask, keep, ids.size(0), False)
        (lp_v2 * mask[:, -keep:]).sum().backward()
    v2_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

    valid = mask[:, -keep:].bool()
    lp_err = (lp_v2[valid] - lp_ref[valid]).abs().max().item()
    worst_grad = max(fro_rel_err(v2_grads[n], ref_grads[n]) for n in ref_grads)
    log(
        f"  peft_v2_parity[fa3={supports_hopper_fa3_attention(torch.bfloat16, 64, device, varlen=False)}]: "
        f"lp_max_abs={lp_err:.2e}, worst_grad_fro={worst_grad:.2e}"
    )
    assert lp_err <= _BF16_PACKED_LOGP_TOL, f"v2 logprob max abs diff {lp_err:.3e}"
    assert worst_grad <= _BF16_PACKED_GRAD_FRO_TOL, f"v2 grad Fro diff {worst_grad:.3e}"

    if supports_hopper_fa3_attention(torch.bfloat16, 128, device, varlen=False):
        torch.manual_seed(_SEED)
        q = torch.randn((1, 96, 8, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn((1, 96, 2, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn((1, 96, 2, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn_like(q)
        out = hopper_fa3_dense_attention(q, k, v, is_causal=True)
        (out * g).sum().backward()
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.detach().transpose(1, 2), k.detach().transpose(1, 2), v.detach().transpose(1, 2), is_causal=True, enable_gqa=True
        ).transpose(1, 2)
        err = max_abs_rel_err(out, ref)
        log(f"  hopper_fa3_dense: out={err:.2e}")
        assert err <= _VARLEN_ATTN_TOL, f"FA3 dense out error {err:.3e}"


@gpu_test_main(exact_world_size=1, prefix="ministral_grpo_and_kernels")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}

    for dtype in (torch.float32, torch.bfloat16):
        for nope_dim, rope_dim, interleaved in ((0, 128, False), (64, 64, False), (64, 64, True)):
            for beta in (0.0, 0.1):
                name = f"scaled_rope[{dtype}-nope{nope_dim}-interleave={interleaved}-beta={beta}]"
                record_check(
                    checks,
                    name,
                    functools.partial(
                        _check_scaled_rope_parity,
                        device,
                        dtype=dtype,
                        nope_dim=nope_dim,
                        rope_dim=rope_dim,
                        interleaved=interleaved,
                        beta=beta,
                        max_pos=32,
                    ),
                )

    for v_dim in (128, 64):
        record_check(
            checks,
            f"aten_varlen_flash_attention[v_dim={v_dim}]",
            functools.partial(_check_varlen_flash_attention_parity, device, v_head_dim=v_dim),
        )

    record_check(
        checks,
        "packed_vs_serial_grpo[ministral3_causal_lm]",
        functools.partial(
            _check_packed_vs_serial_grpo_scoring,
            device,
            lambda: Ministral3ForCausalLM(_tiny_ministral3_config()),
            "ministral3",
        ),
    )
    record_check(
        checks,
        "packed_vs_serial_grpo[ministral3_composite]",
        functools.partial(
            _check_packed_vs_serial_grpo_scoring,
            device,
            lambda: Mistral3ForConditionalGeneration(Mistral3Config(text_config=_tiny_ministral3_config())),
            "mistral3_dense_composite",
        ),
    )
    record_check(
        checks,
        "packed_vs_serial_grpo[mistral4_composite]",
        functools.partial(
            _check_packed_vs_serial_grpo_scoring,
            device,
            lambda: Mistral3ForConditionalGeneration(_tiny_mistral4_composite_config()),
            "mistral4_moe_composite",
        ),
    )
    record_check(
        checks,
        "ministral3_liger_and_scaled_rope_parity",
        functools.partial(_check_ministral3_liger_fusion_parity, device),
    )
    record_check(
        checks,
        "peft_gc_relax_fused_lora_and_fa3_dense_parity",
        functools.partial(_check_peft_gc_relax_fused_lora_and_fa3_dense_parity, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
