#!/usr/bin/env python
"""CPU unit tests for Qwen3 offline GRPO packing, fused QK-RMSNorm+RoPE eager fallback, active-token log-prob
extraction, and active-completion scoring parity (including empty completions and multi-chunk head projection)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb

import halo.models.families.qwen3_attention as qwen3_attn_mod
import halo.trainers.grpo.logprob_scoring as logprob_scoring
from halo.env import (
    env_pinned,
    qwen3_compiled_layer_enabled,
    qwen3_fused_layers_enabled,
    qwen3_fused_qk_rope_enabled,
    qwen3_packed_offline_grpo_enabled,
)
from halo.kernels.active_logprobs import (
    _DEFAULT_BLOCK_V,
    _block_v_for,
    active_token_logprobs,
    active_token_logprobs_eager,
)
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_norm_rope, qwen3_qk_norm_rope_eager
from halo.models.families.qwen3_attention import (
    _WARMUP_VOCAB,
    _model_skips_causal_mask,
    _plan_checkpoint_relax_indices,
    _qwen3_decoder_layer_forward,
    _qwen3_layer_pure_forward,
    _warm_one_compiled_qwen3_layer,
    apply_qwen3_patches,
    estimate_qwen3_activation_bytes,
    forward_with_qwen3_checkpoint_relax,
    maybe_relax_qwen3_checkpointing,
)
from halo.trainers.grpo.logprob_scoring import supports_qwen3_packed_offline_grpo
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

SEED = 23


def _tiny_qwen3(seed: int = SEED) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(**{**TINY_QWEN3_CONFIG, "tie_word_embeddings": True})
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).float().train()


def _stub_trainer(chunked: bool = False) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="prob_weighted")
    trainer.beta = 0.0
    return trainer


def _ragged_batch(vocab_size: int):
    torch.manual_seed(SEED + 1)
    prompt_lens = (7, 4, 9, 2)
    comp_lens = (6, 3, 5, 0)
    max_p = max(prompt_lens)
    max_c = max(max(comp_lens), 1)
    input_ids = torch.zeros(len(prompt_lens), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(len(prompt_lens), max_c, dtype=torch.long)
    for i, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        tokens = torch.randint(1, vocab_size, (p_len + max(c_len, 1),))
        input_ids[i, max_p - p_len : max_p + max(c_len, 1)] = tokens
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
        if c_len > 0:
            comp_mask[i, :c_len] = 1
    return input_ids, attention_mask, comp_mask, max_c


def test_qwen3_env_flags_default_on_and_toggle():
    for getter, var in (
        (qwen3_packed_offline_grpo_enabled, "HALO_QWEN3_PACKED_OFFLINE_GRPO"),
        (qwen3_fused_qk_rope_enabled, "HALO_QWEN3_FUSED_QK_ROPE"),
        (qwen3_fused_layers_enabled, "HALO_QWEN3_FUSED_LAYERS"),
    ):
        assert getter() is True
        with env_pinned(var, "0"):
            assert getter() is False
        with env_pinned(var, "1"):
            assert getter() is True


def test_qwen3_qk_norm_rope_eager_matches_transformers_modules():
    torch.manual_seed(SEED)
    b, s, h_q, h_k, d = 2, 11, 8, 2, 32
    q = torch.randn(b, s, h_q, d, requires_grad=True)
    k = torch.randn(b, s, h_k, d, requires_grad=True)
    q_norm = Qwen3RMSNorm(d, eps=1e-6)
    k_norm = Qwen3RMSNorm(d, eps=1e-6)
    with torch.no_grad():
        q_norm.weight.normal_()
        k_norm.weight.normal_()
    angles = torch.randn(1, s, d // 2)
    emb = torch.cat((angles, angles), dim=-1)
    cos, sin = emb.cos(), emb.sin()

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    qw_ref = torch.nn.Parameter(q_norm.weight.detach().clone())
    kw_ref = torch.nn.Parameter(k_norm.weight.detach().clone())
    qn_ref = Qwen3RMSNorm(d, eps=1e-6)
    kn_ref = Qwen3RMSNorm(d, eps=1e-6)
    qn_ref.weight = qw_ref
    kn_ref.weight = kw_ref
    qt, kt = apply_rotary_pos_emb(qn_ref(q_ref).transpose(1, 2), kn_ref(k_ref).transpose(1, 2), cos, sin)
    q_out_ref, k_out_ref = qt.transpose(1, 2), kt.transpose(1, 2)
    dq_seed, dk_seed = torch.randn_like(q), torch.randn_like(k)
    ((q_out_ref * dq_seed).sum() + (k_out_ref * dk_seed).sum()).backward()

    q_out, k_out = qwen3_qk_norm_rope(q, k, q_norm.weight, k_norm.weight, cos, sin, eps_q=1e-6, eps_k=1e-6)
    ((q_out * dq_seed).sum() + (k_out * dk_seed).sum()).backward()

    torch.testing.assert_close(q_out, q_out_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_out, k_out_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q_norm.weight.grad, qn_ref.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_norm.weight.grad, kn_ref.weight.grad, atol=1e-5, rtol=1e-5)

    q_eager, k_eager = qwen3_qk_norm_rope_eager(
        q.detach(), k.detach(), q_norm.weight.detach(), k_norm.weight.detach(), cos, sin
    )
    torch.testing.assert_close(q_eager, q_out.detach())
    torch.testing.assert_close(k_eager, k_out.detach())


def test_active_token_logprobs_cpu_matches_eager_and_handles_empty():
    torch.manual_seed(SEED)
    logits = torch.randn(17, 128, requires_grad=True)
    targets = torch.randint(0, 128, (17,))
    grad = torch.randn(17)

    logits_ref = logits.detach().clone().requires_grad_(True)
    ref = active_token_logprobs_eager(logits_ref, targets)
    (ref * grad).sum().backward()

    got = active_token_logprobs(logits, targets)
    (got * grad).sum().backward()
    torch.testing.assert_close(got, ref)
    torch.testing.assert_close(logits.grad, logits_ref.grad)

    empty = active_token_logprobs(torch.empty(0, 128), torch.empty(0, dtype=torch.long))
    assert empty.shape == (0,) and empty.dtype == torch.float32


def test_qwen3_patches_idempotent_and_cpu_gates():
    apply_qwen3_patches()
    apply_qwen3_patches()
    model = _tiny_qwen3()
    assert supports_qwen3_packed_offline_grpo(model) is False
    with env_pinned("HALO_QWEN3_PACKED_OFFLINE_GRPO", "0"):
        assert supports_qwen3_packed_offline_grpo(model) is False


def test_packed_active_completion_logps_cpu_matches_full_logits():
    apply_qwen3_patches()
    ref_model = _tiny_qwen3()
    packed_model = _tiny_qwen3()
    input_ids, attention_mask, comp_mask, logits_to_keep = _ragged_batch(ref_model.config.vocab_size)
    mask_float = comp_mask.float()

    ref_trainer = _stub_trainer(chunked=False)
    ref_logps = ref_trainer._get_per_token_logps(ref_model, input_ids, attention_mask, logits_to_keep)
    (ref_logps * mask_float).sum().backward()

    packed_trainer = _stub_trainer(chunked=False)
    # Exercise both single-chunk and multi-chunk head projection on CPU.
    for seq_chunk in (4096, 4):
        packed_model.zero_grad(set_to_none=True)
        with patch.object(logprob_scoring, "_ACTIVE_LOGPROBS_SEQ_CHUNK", seq_chunk):
            packed_logps = packed_trainer._packed_active_completion_logps(
                packed_model, input_ids, attention_mask, logits_to_keep
            )
            (packed_logps * mask_float).sum().backward()

        valid = comp_mask.bool()
        torch.testing.assert_close(packed_logps[valid], ref_logps[valid], atol=1e-4, rtol=1e-4)
        for (name, p_ref), (_, p_pack) in zip(
            ref_model.named_parameters(), packed_model.named_parameters(), strict=True
        ):
            if p_ref.grad is None:
                assert p_pack.grad is None, name
            else:
                torch.testing.assert_close(p_pack.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=name)


@pytest.mark.parametrize("case", ["unpadded", "left_pad", "right_pad", "both_pad", "empty_comp"])
def test_single_row_active_completion_logps_cpu_parity(case: str):
    apply_qwen3_patches()
    ref_model = _tiny_qwen3()
    fast_model = _tiny_qwen3()
    vocab = ref_model.config.vocab_size
    torch.manual_seed(SEED + 10)
    left = 3 if case in ("left_pad", "both_pad") else 0
    right = 4 if case in ("right_pad", "both_pad") else 0
    prompt_len = 8
    comp_len = 0 if case == "empty_comp" else 6
    logits_to_keep = max(comp_len + right, 1)
    total_len = left + prompt_len + logits_to_keep

    input_ids = torch.zeros(1, total_len, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(1, logits_to_keep, dtype=torch.long)
    active_toks = torch.randint(1, vocab, (prompt_len + max(comp_len, 1),))
    input_ids[0, left : left + prompt_len + max(comp_len, 1)] = active_toks
    attention_mask[0, left : left + prompt_len + comp_len] = 1
    if comp_len > 0:
        comp_mask[0, :comp_len] = 1
    mask_float = comp_mask.float()

    ref_logps = _stub_trainer(chunked=False)._get_per_token_logps(ref_model, input_ids, attention_mask, logits_to_keep)
    ref_loss = (ref_logps * mask_float).sum()
    ref_loss.backward()

    with patch.object(logprob_scoring, "build_packed_rows", side_effect=AssertionError("B=1 must bypass packing")):
        fast_logps = _stub_trainer(chunked=False)._packed_active_completion_logps(
            fast_model, input_ids, attention_mask, logits_to_keep
        )
    fast_loss = (fast_logps * mask_float).sum()
    fast_loss.backward()

    assert (fast_loss - ref_loss).abs().item() <= 1e-5
    valid = comp_mask.bool()
    if valid.any():
        torch.testing.assert_close(fast_logps[valid], ref_logps[valid], atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_fast) in zip(ref_model.named_parameters(), fast_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_fast.grad is None, name
        else:
            torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=name)


@pytest.mark.parametrize("batch_size", [2, 4, 8])
def test_packed_active_completion_logps_batch_sizes_cpu_compat(batch_size: int):
    apply_qwen3_patches()
    ref_model = _tiny_qwen3()
    packed_model = _tiny_qwen3()
    vocab = ref_model.config.vocab_size
    torch.manual_seed(SEED + 20 + batch_size)
    prompt_lens = [5 + (i % 4) for i in range(batch_size)]
    comp_lens = [0 if i == batch_size - 1 else 2 + (i % 5) for i in range(batch_size)]
    max_p = max(prompt_lens)
    max_c = max(max(comp_lens), 1)
    input_ids = torch.zeros(batch_size, max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(batch_size, max_c, dtype=torch.long)
    for i, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, vocab, (p_len + max(c_len, 1),))
        input_ids[i, max_p - p_len : max_p + max(c_len, 1)] = toks
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
        if c_len > 0:
            comp_mask[i, :c_len] = 1
    mask_float = comp_mask.float()

    ref_logps = _stub_trainer(chunked=False)._get_per_token_logps(ref_model, input_ids, attention_mask, max_c)
    ref_loss = (ref_logps * mask_float).sum()
    ref_loss.backward()

    packed_logps = _stub_trainer(chunked=False)._packed_active_completion_logps(
        packed_model, input_ids, attention_mask, max_c
    )
    packed_loss = (packed_logps * mask_float).sum()
    packed_loss.backward()

    assert (packed_loss - ref_loss).abs().item() <= 1e-5
    valid = comp_mask.bool()
    torch.testing.assert_close(packed_logps[valid], ref_logps[valid], atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_pack) in zip(ref_model.named_parameters(), packed_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_pack.grad is None, name
        else:
            torch.testing.assert_close(p_pack.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen3_pure_layer_forward_parity(dtype: torch.dtype):
    model = _tiny_qwen3()
    model.config._attn_implementation = "sdpa"
    model = model.to(dtype=dtype)
    layer = model.model.layers[0]
    attn = layer.self_attn
    mlp = layer.mlp
    seq_len = 11
    torch.manual_seed(SEED + 30)
    x_ref = torch.randn(1, seq_len, model.config.hidden_size, dtype=dtype, requires_grad=True)
    x_pure = x_ref.detach().clone().requires_grad_(True)
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    cos, sin = model.model.rotary_emb(x_ref, pos_ids)

    out_ref = layer(x_ref, attention_mask=None, position_ids=pos_ids, position_embeddings=(cos, sin), use_cache=False)
    grad_out = torch.randn_like(out_ref)
    grads_ref = torch.autograd.grad(out_ref, [x_ref, *layer.parameters()], grad_out)

    out_pure = _qwen3_layer_pure_forward(
        x_pure,
        cos.unsqueeze(1),
        sin.unsqueeze(1),
        layer.input_layernorm.weight,
        attn.q_proj.weight,
        attn.k_proj.weight,
        attn.v_proj.weight,
        attn.o_proj.weight,
        attn.q_norm.weight,
        attn.k_norm.weight,
        layer.post_attention_layernorm.weight,
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        float(layer.input_layernorm.variance_epsilon),
        float(attn.q_norm.variance_epsilon),
        float(attn.k_norm.variance_epsilon),
        float(attn.scaling),
        attn.q_proj.weight.shape[0] // attn.head_dim,
        attn.k_proj.weight.shape[0] // attn.head_dim,
        attn.head_dim,
    )
    grads_pure = torch.autograd.grad(out_pure, [x_pure, *layer.parameters()], grad_out)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out_pure, out_ref, atol=tol, rtol=tol)
    for g_pure, g_ref in zip(grads_pure, grads_ref, strict=True):
        torch.testing.assert_close(g_pure, g_ref, atol=tol, rtol=tol)


def test_checkpoint_relax_plan_and_parity():
    assert _plan_checkpoint_relax_indices(60 * (1024**3), 10 * (1024**3), 8) == tuple(range(8))
    assert _plan_checkpoint_relax_indices(18 * (1024**3), 10 * (1024**3), 8) == (0, 2, 4, 6)
    assert _plan_checkpoint_relax_indices(8 * (1024**3), 10 * (1024**3), 8) == ()

    model_relaxed = _tiny_qwen3()
    model_kept = _tiny_qwen3()
    for m in (model_relaxed, model_kept):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    input_ids = torch.randint(1, model_relaxed.config.vocab_size, (1, 14))
    est = estimate_qwen3_activation_bytes(model_relaxed.config, 14, dtype_bytes=4)
    assert est > 0

    with maybe_relax_qwen3_checkpointing(model_kept, 14, mem_info_fn=lambda _dev: (1024**3, 80 * (1024**3))):
        assert all(layer.gradient_checkpointing for layer in model_kept.model.layers)
        loss_kept = model_kept(input_ids=input_ids, use_cache=False).logits.pow(2).mean()
        loss_kept.backward()

    with maybe_relax_qwen3_checkpointing(
        model_relaxed, 14, mem_info_fn=lambda _dev: (100 * (1024**3), 140 * (1024**3))
    ):
        assert not any(layer.gradient_checkpointing for layer in model_relaxed.model.layers)
        loss_rel = model_relaxed(input_ids=input_ids, use_cache=False).logits.pow(2).mean()
        loss_rel.backward()
    assert all(layer.gradient_checkpointing for layer in model_relaxed.model.layers)
    assert (loss_rel - loss_kept).abs().item() <= 1e-6
    for (name, p_kept), (_, p_rel) in zip(
        model_kept.named_parameters(), model_relaxed.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p_rel.grad, p_kept.grad, atol=1e-5, rtol=1e-5, msg=name)


def test_qwen3_pure_layer_torch_compile_aot_eager_dynamic_fullgraph():
    compiled = torch.compile(_qwen3_layer_pure_forward, backend="aot_eager", fullgraph=True, dynamic=True)
    model = _tiny_qwen3()
    model.config._attn_implementation = "sdpa"
    layer = model.model.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    torch.manual_seed(SEED + 40)

    for seq_len in (12, 1, 7):
        x_ref = torch.randn(1, seq_len, model.config.hidden_size, requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        pos_ids = torch.arange(seq_len).unsqueeze(0)
        cos, sin = model.model.rotary_emb(x_ref, pos_ids)

        out_ref = layer(
            x_ref, attention_mask=None, position_ids=pos_ids, position_embeddings=(cos, sin), use_cache=False
        )
        grad_out = torch.randn_like(out_ref)
        grads_ref = torch.autograd.grad(out_ref, [x_ref, *layer.parameters()], grad_out)

        out_cmp = compiled(
            x_cmp,
            cos.unsqueeze(1),
            sin.unsqueeze(1),
            layer.input_layernorm.weight,
            attn.q_proj.weight,
            attn.k_proj.weight,
            attn.v_proj.weight,
            attn.o_proj.weight,
            attn.q_norm.weight,
            attn.k_norm.weight,
            layer.post_attention_layernorm.weight,
            mlp.gate_proj.weight,
            mlp.up_proj.weight,
            mlp.down_proj.weight,
            float(layer.input_layernorm.variance_epsilon),
            float(attn.q_norm.variance_epsilon),
            float(attn.k_norm.variance_epsilon),
            float(attn.scaling),
            attn.q_proj.weight.shape[0] // attn.head_dim,
            attn.k_proj.weight.shape[0] // attn.head_dim,
            attn.head_dim,
            seq_len > 1,
            attn.q_proj.weight.shape[0] != attn.k_proj.weight.shape[0],
        )
        grads_cmp = torch.autograd.grad(out_cmp, [x_cmp, *layer.parameters()], grad_out)
        torch.testing.assert_close(out_cmp, out_ref, atol=1e-5, rtol=1e-5)
        for g_cmp, g_ref in zip(grads_cmp, grads_ref, strict=True):
            torch.testing.assert_close(g_cmp, g_ref, atol=1e-5, rtol=1e-5)


def test_qwen3_compiled_layer_parent_flags_and_warmup():
    model = _tiny_qwen3()
    model.config._attn_implementation = "sdpa"
    layer = model.model.layers[0]
    layer.gradient_checkpointing = False
    x = torch.randn(1, 6, model.config.hidden_size)
    pos_ids = torch.arange(6).unsqueeze(0)
    cos, sin = model.model.rotary_emb(x, pos_ids)

    compiled_eager = torch.compile(_qwen3_layer_pure_forward, backend="aot_eager", fullgraph=True, dynamic=True)
    # Low free VRAM skips warmup without compiling or mutating parameter gradients.
    assert (
        _warm_one_compiled_qwen3_layer(
            layer, compile_fn=lambda: compiled_eager, mem_info_fn=lambda _d: (100 * 1024**2, 1024**3)
        )
        is False
    )
    assert qwen3_compiled_layer_enabled() is True
    assert (
        _warm_one_compiled_qwen3_layer(
            layer, compile_fn=lambda: compiled_eager, mem_info_fn=lambda _d: (4 * 1024**3, 8 * 1024**3)
        )
        is True
    )
    assert all(p.grad is None for p in layer.parameters())

    calls = 0

    def spy_compile_fn():
        nonlocal calls
        calls += 1
        return compiled_eager

    # Verify parent flags gate _qwen3_decoder_layer_forward when compiled path would otherwise run.
    for var in ("HALO_QWEN3_COMPILED_LAYER", "HALO_QWEN3_FUSED_QK_ROPE", "HALO_QWEN3_FUSED_LAYERS"):
        with (
            env_pinned(var, "0"),
            patch.object(qwen3_attn_mod, "_get_compiled_qwen3_layer_fn", spy_compile_fn),
            patch.object(qwen3_attn_mod, "_tensor_is_cuda", lambda _t: True),
            patch.object(qwen3_attn_mod, "UPSTREAM_QWEN3_DECODER_LAYER_FORWARD", lambda *_a, **_kw: x),
        ):
            out = _qwen3_decoder_layer_forward(layer, x, position_embeddings=(cos, sin), use_cache=False)
            assert out is x
            assert calls == 0, var

    with (
        patch.object(qwen3_attn_mod, "_get_compiled_qwen3_layer_fn", spy_compile_fn),
        patch.object(qwen3_attn_mod, "_tensor_is_cuda", lambda _t: True),
    ):
        out = _qwen3_decoder_layer_forward(layer, x, position_embeddings=(cos, sin), use_cache=False)
        assert calls == 1
        assert out.shape == x.shape

        # Direct call with packed restarting position_ids and no 4D mask must refuse unsegmented compiled SDPA.
        packed_pos = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)
        with patch.object(qwen3_attn_mod, "UPSTREAM_QWEN3_DECODER_LAYER_FORWARD", lambda *_a, **_kw: x):
            out_packed = _qwen3_decoder_layer_forward(
                layer, x, position_ids=packed_pos, position_embeddings=(cos, sin), use_cache=False
            )
            assert out_packed is x
            assert calls == 1


def test_chunked_and_packed_logps_batch3_matches_individual_batch1_zero_leakage():
    """_chunked_logps_impl / _packed_logps with batch=3 must produce identical per-token logprobs and entropies to
    scoring each row individually at batch=1, pass cu_seq_lens when Qwen3 packed scoring is active, and show 0.0
    cross-example leakage when another row's tokens are mutated."""
    apply_qwen3_patches()
    model_batch = _tiny_qwen3()
    model_batch.config._attn_implementation = "sdpa"
    model_single = _tiny_qwen3()
    model_single.config._attn_implementation = "sdpa"
    vocab = model_batch.config.vocab_size

    torch.manual_seed(SEED + 55)
    prompt_lens = (6, 3, 8)
    comp_lens = (5, 4, 7)
    max_p = max(prompt_lens)
    max_c = max(comp_lens)
    input_ids = torch.zeros(3, max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(3, max_c, dtype=torch.long)
    for i, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, vocab, (p_len + c_len,))
        input_ids[i, max_p - p_len : max_p + c_len] = toks
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
        comp_mask[i, :c_len] = 1
    valid = comp_mask.bool()
    mask_float = comp_mask.float()

    # Score batch=3 together through _chunked_logps_impl routed into _packed_logps, verifying cu_seq_lens is passed.
    trainer = _stub_trainer(chunked=True)
    trainer.model = model_batch
    trainer._packs_microbatches = False
    trainer._armed_completion_term = None
    trainer._given_row_spans = None
    trainer._armed_row_spans = None
    trainer._armed_candidate_ids = None

    seen_backbone_kwargs: list[dict] = []
    orig_backbone_fwd = model_batch.model.forward

    def spy_backbone_fwd(*args, **kwargs):
        seen_backbone_kwargs.append(dict(kwargs))
        return orig_backbone_fwd(*args, **kwargs)

    with (
        patch.object(logprob_scoring, "supports_qwen3_packed_offline_grpo", return_value=True),
        patch.object(model_batch.model, "forward", side_effect=spy_backbone_fwd),
    ):
        batch_logps, batch_entropies, term_vals = trainer._chunked_logps_impl(
            model_batch, input_ids, attention_mask, max_c, batch_size=3, compute_entropy=True
        )
    assert term_vals is None
    assert len(seen_backbone_kwargs) == 1
    assert "cu_seq_lens_q" in seen_backbone_kwargs[0] and "cu_seq_lens_k" in seen_backbone_kwargs[0]
    expected_cu = [0, 6 + 5, 6 + 5 + 3 + 4, 6 + 5 + 3 + 4 + 8 + 7]
    assert seen_backbone_kwargs[0]["cu_seq_lens_q"].tolist() == expected_cu
    (batch_logps * mask_float).sum().backward()

    # Score each sequence individually at batch=1 and verify identical per-token logprobs, entropies, and gradients.
    single_trainer = _stub_trainer(chunked=True)
    single_trainer.model = model_single
    single_trainer._packs_microbatches = False
    single_trainer._armed_completion_term = None
    single_trainer._given_row_spans = None
    single_trainer._armed_row_spans = None
    single_trainer._armed_candidate_ids = None

    single_logps_list, single_ent_list = [], []
    for i in range(3):
        lp_i, ent_i, _ = single_trainer._chunked_logps_impl(
            model_single,
            input_ids[i : i + 1],
            attention_mask[i : i + 1],
            max_c,
            batch_size=1,
            compute_entropy=True,
        )
        single_logps_list.append(lp_i)
        single_ent_list.append(ent_i)
    single_logps = torch.cat(single_logps_list, dim=0)
    single_entropies = torch.cat(single_ent_list, dim=0)
    (single_logps * mask_float).sum().backward()

    torch.testing.assert_close(batch_logps[valid], single_logps[valid], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch_entropies[valid], single_entropies[valid], atol=1e-5, rtol=1e-5)
    for (name, p_b), (_, p_s) in zip(model_batch.named_parameters(), model_single.named_parameters(), strict=True):
        if p_s.grad is None:
            assert p_b.grad is None, name
        else:
            torch.testing.assert_close(p_b.grad, p_s.grad, atol=1e-4, rtol=1e-4, msg=name)

    # Mutate row 0 completely and confirm rows 1 and 2 have 0.0 cross-example leakage.
    mutated_ids = input_ids.clone()
    mutated_ids[0] = (mutated_ids[0] + 13) % (vocab - 1) + 1
    with (
        torch.no_grad(),
        patch.object(logprob_scoring, "supports_qwen3_packed_offline_grpo", return_value=True),
    ):
        mut_logps, mut_ent, _ = trainer._chunked_logps_impl(
            model_batch, mutated_ids, attention_mask, max_c, batch_size=3, compute_entropy=True
        )
    for row_idx in (1, 2):
        row_valid = valid[row_idx]
        torch.testing.assert_close(mut_logps[row_idx, row_valid], batch_logps[row_idx, row_valid], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(
            mut_ent[row_idx, row_valid], batch_entropies[row_idx, row_valid], atol=1e-6, rtol=0.0
        )


def test_qwen3_never_skips_causal_mask_without_varlen_or_unpacked_single_row():
    """_model_skips_causal_mask must return False whenever cu_seq_lens is absent and position_ids is provided or B > 1,
    and packed position_ids without cu_seq_lens must still isolate segments."""
    apply_qwen3_patches()
    model = _tiny_qwen3().eval()
    model.config._attn_implementation = "sdpa"

    class _FakeCudaProxy:
        is_cuda = True
        dtype = torch.bfloat16
        shape = (1, 7)

    packed_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2]], dtype=torch.long)
    # Without cu_seq_lens, passing packed position_ids must NEVER skip causal mask construction.
    assert _model_skips_causal_mask(model.model, _FakeCudaProxy(), None, None, packed_pos, None, {}) is False
    # Multi-row B > 1 without cu_seq_lens must also keep upstream causal mask checks active.
    multi_proxy = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(3, 7))
    assert _model_skips_causal_mask(model.model, multi_proxy, None, None, None, None, {}) is False
    # Single un-packed sequence with position_ids=None may skip causal mask construction on CUDA.
    with patch.object(qwen3_attn_mod, "supports_aten_varlen_flash_attention", return_value=True):
        assert _model_skips_causal_mask(model.model, _FakeCudaProxy(), None, None, None, None, {}) is True
        cu = torch.tensor([0, 4, 7], dtype=torch.int32)
        varlen_kw = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 4, "max_length_k": 4}
        assert _model_skips_causal_mask(model.model, _FakeCudaProxy(), None, None, packed_pos, None, varlen_kw) is True

    # End-to-end forward with packed position_ids and NO cu_seq_lens isolates segment 2 from segment 1.
    toks_a = torch.tensor([[5, 9, 12, 4]], dtype=torch.long)
    toks_b = torch.tensor([[7, 3, 15]], dtype=torch.long)
    packed_ids = torch.cat([toks_a, toks_b], dim=1)
    with torch.no_grad():
        h_packed = model.model(input_ids=packed_ids, attention_mask=None, position_ids=packed_pos, use_cache=False)
        h_b_alone = model.model(input_ids=toks_b, attention_mask=None, position_ids=None, use_cache=False)
    torch.testing.assert_close(h_packed.last_hidden_state[:, 4:], h_b_alone.last_hidden_state, atol=1e-5, rtol=1e-5)


def test_warmup_vocab_compiles_default_block_v_and_oom_relax_recovers():
    assert _WARMUP_VOCAB == 151936
    assert _block_v_for(_WARMUP_VOCAB) == _DEFAULT_BLOCK_V == 4096

    model = _tiny_qwen3()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    qwen3_attn_mod._checkpoint_relax_oom_ceiling.clear()
    attempts = 0

    def flaky_forward():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert not any(layer.gradient_checkpointing for layer in model.model.layers)
            raise torch.cuda.OutOfMemoryError("simulated OOM under relaxed checkpointing")
        assert all(layer.gradient_checkpointing for layer in model.model.layers)
        return torch.tensor(42.0)

    try:
        res = forward_with_qwen3_checkpoint_relax(
            model, 512, flaky_forward, mem_info_fn=lambda _dev: (100 * (1024**3), 140 * (1024**3))
        )
        assert res.item() == 42.0
        assert attempts == 2
        assert all(layer.gradient_checkpointing for layer in model.model.layers)
    finally:
        qwen3_attn_mod._checkpoint_relax_oom_ceiling.clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
