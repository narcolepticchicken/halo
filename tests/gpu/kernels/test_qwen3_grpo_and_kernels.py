#!/usr/bin/env python
"""Qwen3 fused fp32 Triton QK-RMSNorm+RoPE, Triton active-token log-probs, ATen varlen FlashAttention-2, fused
RMSNorm + SwiGLU layers, and packed varlen active-completion Offline GRPO parity & microbenchmark."""

import functools
import time
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned
from halo.kernels.active_logprobs import active_token_logprobs, active_token_logprobs_eager
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_norm_rope, qwen3_qk_norm_rope_eager
from halo.kernels.varlen_flash_attention import aten_varlen_flash_attention, supports_aten_varlen_flash_attention
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.families.qwen3_attention import apply_qwen3_patches, warm_qwen3_kernels
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 42
_FP32_TOL = 1e-5
_BF16_KERNEL_TOL = 1.5e-2
_VARLEN_ATTN_TOL = 1e-2
_BF16_LOGP_TOL = 2.5e-2
_BF16_GRAD_FRO_TOL = 3.5e-2


def _check_qk_norm_rope_parity(
    device: torch.device,
    *,
    dtype: torch.dtype,
    q_heads: int,
    k_heads: int,
    head_dim: int,
    broadcast_cos: bool,
    freeze_weights: bool,
) -> None:
    torch.manual_seed(_SEED)
    batch, seq_len = 2, 160
    q = torch.randn((batch, seq_len, q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.randn((batch, seq_len, k_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
    q_w = torch.randn((head_dim,), device=device, dtype=dtype, requires_grad=not freeze_weights)
    k_w = torch.randn((head_dim,), device=device, dtype=dtype, requires_grad=not freeze_weights)
    cos_b = 1 if broadcast_cos else batch
    angles = torch.randn((cos_b, seq_len, head_dim // 2), device=device, dtype=torch.float32)
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)

    q_ref = q.detach().float().clone().requires_grad_(True)
    k_ref = k.detach().float().clone().requires_grad_(True)
    qw_ref = q_w.detach().float().clone().requires_grad_(not freeze_weights)
    kw_ref = k_w.detach().float().clone().requires_grad_(not freeze_weights)
    q_ref_out, k_ref_out = qwen3_qk_norm_rope_eager(
        q_ref, k_ref, qw_ref, kw_ref, cos.float(), sin.float(), eps_q=1e-6, eps_k=1e-6
    )
    dq_seed = torch.randn_like(q)
    dk_seed = torch.randn_like(k)
    ((q_ref_out * dq_seed.float()).sum() + (k_ref_out * dk_seed.float()).sum()).backward()

    q_tri, k_tri = qwen3_qk_norm_rope(q, k, q_w, k_w, cos, sin, eps_q=1e-6, eps_k=1e-6)
    ((q_tri * dq_seed).sum() + (k_tri * dk_seed).sum()).backward()

    tol = _FP32_TOL if dtype == torch.float32 else _BF16_KERNEL_TOL
    errs = {
        "q_fwd": fro_rel_err(q_tri.float(), q_ref_out),
        "k_fwd": fro_rel_err(k_tri.float(), k_ref_out),
        "dq": fro_rel_err(q.grad.float(), q_ref.grad),
        "dk": fro_rel_err(k.grad.float(), k_ref.grad),
    }
    if not freeze_weights:
        errs["dq_w"] = fro_rel_err(q_w.grad.float(), qw_ref.grad)
        errs["dk_w"] = fro_rel_err(k_w.grad.float(), kw_ref.grad)
    else:
        assert q_w.grad is None and k_w.grad is None
    log(
        f"  qk_norm_rope[{dtype}, qh={q_heads}, kh={k_heads}, d={head_dim}, bcast={broadcast_cos}]: "
        + " ".join(f"{name}={val:.2e}" for name, val in errs.items())
    )
    for name, err in errs.items():
        assert err <= tol, f"{name} error {err:.3e} > {tol:.3e}"


def _check_active_logprobs_parity(device: torch.device, *, dtype: torch.dtype, n_rows: int, vocab_size: int) -> None:
    torch.manual_seed(_SEED)
    logits = torch.randn((n_rows, vocab_size), device=device, dtype=dtype, requires_grad=True)
    targets = torch.randint(0, vocab_size, (n_rows,), device=device, dtype=torch.long)
    grad_seed = torch.randn((n_rows,), device=device, dtype=torch.float32)

    logits_ref = logits.detach().float().clone().requires_grad_(True)
    ref_lp = active_token_logprobs_eager(logits_ref, targets)
    (ref_lp * grad_seed).sum().backward()

    tri_lp = active_token_logprobs(logits, targets)
    (tri_lp * grad_seed).sum().backward()

    tol = _FP32_TOL if dtype == torch.float32 else _BF16_KERNEL_TOL
    lp_err = max_abs_rel_err(tri_lp, ref_lp)
    dlog_err = fro_rel_err(logits.grad.float(), logits_ref.grad)
    log(f"  active_logprobs[{dtype}, N={n_rows}, V={vocab_size}]: lp_err={lp_err:.2e} dlogits_fro={dlog_err:.2e}")
    assert lp_err <= tol, f"active_logprobs fwd err {lp_err:.3e} > {tol:.3e}"
    assert dlog_err <= tol, f"active_logprobs bwd err {dlog_err:.3e} > {tol:.3e}"


def _check_varlen_gqa_flash_parity(device: torch.device) -> None:
    head_dim = 128
    assert supports_aten_varlen_flash_attention(torch.bfloat16, head_dim)
    torch.manual_seed(_SEED)
    lengths = (96, 48, 128)
    total = sum(lengths)
    q = torch.randn((total, 32, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((total, 8, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((total, 8, head_dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 96, 144, 272], device=device, dtype=torch.int32)
    grad_out = torch.randn((total, 32, head_dim), device=device, dtype=torch.bfloat16)

    out = aten_varlen_flash_attention(q, k, v, cu, cu, max(lengths), max(lengths), is_causal=True)
    (out * grad_out).sum().backward()

    ref_outs, ref_dqs, ref_dks, ref_dvs = [], [], [], []
    offset = 0
    for length in lengths:
        qs = q[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        ks = k[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        vs = v[offset : offset + length].detach().clone().transpose(0, 1).unsqueeze(0).requires_grad_(True)
        so = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)
        so_thd = so.squeeze(0).transpose(0, 1)
        (so_thd * grad_out[offset : offset + length]).sum().backward()
        ref_outs.append(so_thd.detach())
        ref_dqs.append(qs.grad.squeeze(0).transpose(0, 1))
        ref_dks.append(ks.grad.squeeze(0).transpose(0, 1))
        ref_dvs.append(vs.grad.squeeze(0).transpose(0, 1))
        offset += length

    errs = {
        "out": max_abs_rel_err(out, torch.cat(ref_outs, dim=0)),
        "dq": fro_rel_err(q.grad.float(), torch.cat(ref_dqs, dim=0).float()),
        "dk": fro_rel_err(k.grad.float(), torch.cat(ref_dks, dim=0).float()),
        "dv": fro_rel_err(v.grad.float(), torch.cat(ref_dvs, dim=0).float()),
    }
    log("  aten_varlen_flash_gqa32x8: " + " ".join(f"{k_}={v_:.2e}" for k_, v_ in errs.items()))
    for name, err in errs.items():
        assert err <= _VARLEN_ATTN_TOL, f"{name} error {err:.3e} > {_VARLEN_ATTN_TOL:.3e}"


def _tiny_qwen3_config(
    *,
    vocab_size: int = 256,
    hidden: int = 256,
    heads: int = 8,
    kv_heads: int = 2,
    layers: int = 2,
) -> Qwen3Config:
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=hidden * 3,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=64,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _ragged_batch(
    device: torch.device,
    prompt_lens: tuple[int, ...] = (48, 16, 75, 22, 60, 11, 33, 52),
    comp_lens: tuple[int, ...] = (64, 128, 36, 92, 48, 84, 24, 0),
    vocab_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    torch.manual_seed(_SEED)
    max_p = max(prompt_lens)
    max_c = max(max(comp_lens), 1)
    total_w = max_p + max_c
    ids = torch.zeros((len(prompt_lens), total_w), dtype=torch.long, device=device)
    mask = torch.zeros((len(prompt_lens), total_w), dtype=torch.long, device=device)
    comp_mask = torch.zeros((len(prompt_lens), max_c), dtype=torch.long, device=device)
    for row, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        lo = max_p - p_len
        hi = max_p + max(c_len, 1)
        ids[row, lo:hi] = torch.randint(3, vocab_size - 1, (p_len + max(c_len, 1),), device=device)
        mask[row, lo : max_p + c_len] = 1
        if c_len > 0:
            comp_mask[row, :c_len] = 1
    return ids, mask, comp_mask, max_c


def _stub_offline_trainer() -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.cp_config = None
    trainer._pp_runner = None
    trainer._pp_stage_group = None
    trainer._precompute_reference = False
    trainer.ref_model = None
    trainer._use_chunked_grpo_logprobs = False
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="prob_weighted")
    trainer.beta = 0.0
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 1024
    trainer.min_log_prob = -0.5
    trainer._sign_metrics = {
        "train": SimpleNamespace(moments=lambda *a, **kw: None),
        "eval": SimpleNamespace(moments=lambda *a, **kw: None),
    }
    return trainer


def _check_qwen3_fused_layers_and_liger_parity(device: torch.device, *, with_liger: bool) -> None:
    cfg = _tiny_qwen3_config()
    torch.manual_seed(_SEED)
    ref_model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    ids, mask, _, _ = _ragged_batch(device, prompt_lens=(32, 18), comp_lens=(40, 28))
    labels = ids.clone().masked_fill(mask == 0, -100)

    with env_pinned("HALO_QWEN3_FUSED_QK_ROPE", "0"), env_pinned("HALO_QWEN3_FUSED_LAYERS", "0"):
        ref_loss = ref_model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
        ref_loss.backward()
        ref_grads = {n: p.grad.detach().float().clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    apply_qwen3_patches()
    if with_liger:
        applied = apply_liger_kernel(cfg)
        assert applied is not None and applied.get("rms_norm") and applied.get("swiglu")
    fused_model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    fused_model.load_state_dict(state)
    fused_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    warm_qwen3_kernels(fused_model)

    fused_loss = fused_model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
    fused_loss.backward()
    loss_diff = abs(fused_loss.item() - ref_loss.item())
    worst_grad = max(
        fro_rel_err(p.grad.detach().float(), ref_grads[n])
        for n, p in fused_model.named_parameters()
        if p.grad is not None
    )
    log(f"  qwen3_fused[liger={with_liger}]: loss_diff={loss_diff:.2e}, worst_grad_fro={worst_grad:.2e}")
    assert loss_diff <= 1e-2, f"Qwen3 fused loss diff {loss_diff:.3e}"
    assert worst_grad <= _BF16_GRAD_FRO_TOL, f"Qwen3 fused grad diff {worst_grad:.3e}"


def _check_offline_grpo_packed_vs_full_parity(device: torch.device, *, batch_size: int) -> None:
    apply_qwen3_patches()
    cfg = _tiny_qwen3_config()
    torch.manual_seed(_SEED)
    model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    warm_qwen3_kernels(model)

    if batch_size == 1:
        ids, mask, comp_mask, keep = _ragged_batch(device, prompt_lens=(96,), comp_lens=(128,))
        advantages = torch.tensor([0.75], device=device, dtype=torch.float32)
        group_size = torch.tensor([4], device=device)
    else:
        ids, mask, comp_mask, keep = _ragged_batch(device)
        advantages = torch.tensor([0.8, -0.7, 0.3, -1.1, 0.5, -0.2, 0.9, -0.6], device=device, dtype=torch.float32)
        group_size = torch.full((8,), 4, device=device)

    trainer = _stub_offline_trainer()
    trainer.model = model
    trainer._sign_metrics = {"train": SimpleNamespace(moments=lambda *a, **kw: None), "eval": None}
    inputs = {
        "prompt_input_ids": ids[:, : ids.size(1) - keep],
        "prompt_attention_mask": mask[:, : ids.size(1) - keep],
        "completion_input_ids": ids[:, -keep:],
        "completion_attention_mask": comp_mask,
        "advantage": advantages,
        "group_size": group_size,
    }

    backbone = model.base_model
    call_counts = {"full": 0, "packed": 0}
    mode = "full"
    handle = backbone.register_forward_pre_hook(lambda *_args: call_counts.__setitem__(mode, call_counts[mode] + 1))
    try:
        model.zero_grad(set_to_none=True)
        with (
            env_pinned("HALO_QWEN3_PACKED_OFFLINE_GRPO", "0"),
            env_pinned("HALO_QWEN3_FUSED_QK_ROPE", "0"),
            env_pinned("HALO_QWEN3_FUSED_LAYERS", "0"),
        ):
            loss_full = trainer._compute_loss_inner(model, inputs)
            loss_full.backward()
        full_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

        mode = "packed"
        model.zero_grad(set_to_none=True)
        with (
            env_pinned("HALO_QWEN3_PACKED_OFFLINE_GRPO", "1"),
            env_pinned("HALO_QWEN3_FUSED_QK_ROPE", "1"),
            env_pinned("HALO_QWEN3_FUSED_LAYERS", "1"),
        ):
            loss_packed = trainer._compute_loss_inner(model, inputs)
            loss_packed.backward()
        packed_grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    finally:
        handle.remove()

    assert set(full_grads) == set(packed_grads)
    loss_diff = abs(loss_packed.item() - loss_full.item())
    worst_grad = max(fro_rel_err(packed_grads[n], full_grads[n]) for n in full_grads)
    log(
        f"  offline_grpo[batch={batch_size}]: loss_full={loss_full.item():.5f} loss_packed={loss_packed.item():.5f} "
        f"loss_diff={loss_diff:.2e} worst_grad_fro={worst_grad:.2e} calls={call_counts}"
    )
    assert loss_diff <= _BF16_LOGP_TOL, f"batch={batch_size} loss diff {loss_diff:.3e} > {_BF16_LOGP_TOL}"
    assert worst_grad <= _BF16_GRAD_FRO_TOL, (
        f"batch={batch_size} grad Fro diff {worst_grad:.3e} > {_BF16_GRAD_FRO_TOL}"
    )


def _microbench_qwen3_offline_grpo(device: torch.device) -> None:
    """Measure step wall time (fwd+bwd) at Qwen3-4B-like vocab (151936) and ragged batch=8."""
    apply_qwen3_patches()
    cfg = _tiny_qwen3_config(vocab_size=151936, hidden=1024, heads=16, kv_heads=4, layers=4)
    torch.manual_seed(_SEED)
    model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    warm_qwen3_kernels(model)

    ids, mask, comp_mask, keep = _ragged_batch(
        device,
        prompt_lens=(380, 140, 512, 210, 460, 95, 310, 250),
        comp_lens=(328, 820, 180, 410, 290, 640, 150, 340),
        vocab_size=151936,
    )
    trainer = _stub_offline_trainer()
    trainer.model = model
    trainer._sign_metrics = {"train": SimpleNamespace(moments=lambda *a, **kw: None), "eval": None}
    inputs = {
        "prompt_input_ids": ids[:, : ids.size(1) - keep],
        "prompt_attention_mask": mask[:, : ids.size(1) - keep],
        "completion_input_ids": ids[:, -keep:],
        "completion_attention_mask": comp_mask,
        "advantage": torch.tensor([0.8, -0.7, 0.3, -1.1, 0.5, -0.2, 0.9, -0.6], device=device),
        "group_size": torch.full((8,), 4, device=device),
    }

    def _bench(packed: str) -> float:
        with (
            env_pinned("HALO_QWEN3_PACKED_OFFLINE_GRPO", packed),
            env_pinned("HALO_QWEN3_FUSED_QK_ROPE", packed),
            env_pinned("HALO_QWEN3_FUSED_LAYERS", packed),
        ):
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                trainer._compute_loss_inner(model, inputs).backward()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                model.zero_grad(set_to_none=True)
                trainer._compute_loss_inner(model, inputs).backward()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 5.0 * 1000.0

    base_ms = _bench("0")
    opt_ms = _bench("1")
    log(f"  microbench[4L-151kV-b8]: baseline={base_ms:.2f}ms opt={opt_ms:.2f}ms speedup={base_ms / opt_ms:.2f}x")
    assert opt_ms > 0.0


@gpu_test_main(exact_world_size=1, prefix="qwen3_grpo_and_kernels")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}

    for dtype in (torch.float32, torch.bfloat16):
        for q_heads, k_heads, head_dim, bcast in ((8, 2, 128, False), (32, 8, 128, True), (4, 2, 64, False)):
            name = f"qk_norm_rope[{dtype}-qh{q_heads}-kh{k_heads}-d{head_dim}-bcast{bcast}]"
            record_check(
                checks,
                name,
                functools.partial(
                    _check_qk_norm_rope_parity,
                    device,
                    dtype=dtype,
                    q_heads=q_heads,
                    k_heads=k_heads,
                    head_dim=head_dim,
                    broadcast_cos=bcast,
                    freeze_weights=False,
                ),
            )
    record_check(
        checks,
        "qk_norm_rope[frozen_weights]",
        functools.partial(
            _check_qk_norm_rope_parity,
            device,
            dtype=torch.bfloat16,
            q_heads=8,
            k_heads=2,
            head_dim=128,
            broadcast_cos=True,
            freeze_weights=True,
        ),
    )

    for dtype in (torch.float32, torch.bfloat16):
        for n_rows, vocab in ((64, 256), (128, 151936)):
            record_check(
                checks,
                f"active_logprobs[{dtype}-N{n_rows}-V{vocab}]",
                functools.partial(_check_active_logprobs_parity, device, dtype=dtype, n_rows=n_rows, vocab_size=vocab),
            )

    record_check(checks, "aten_varlen_flash_gqa32x8", functools.partial(_check_varlen_gqa_flash_parity, device))
    record_check(
        checks,
        "qwen3_fused_layers[no_liger]",
        functools.partial(_check_qwen3_fused_layers_and_liger_parity, device, with_liger=False),
    )
    record_check(
        checks,
        "qwen3_fused_layers[with_liger]",
        functools.partial(_check_qwen3_fused_layers_and_liger_parity, device, with_liger=True),
    )
    record_check(
        checks,
        "offline_grpo_packed_vs_full[batch=1]",
        functools.partial(_check_offline_grpo_packed_vs_full_parity, device, batch_size=1),
    )
    record_check(
        checks,
        "offline_grpo_packed_vs_full[batch=8]",
        functools.partial(_check_offline_grpo_packed_vs_full_parity, device, batch_size=8),
    )
    record_check(checks, "microbench_qwen3_offline_grpo", functools.partial(_microbench_qwen3_offline_grpo, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
