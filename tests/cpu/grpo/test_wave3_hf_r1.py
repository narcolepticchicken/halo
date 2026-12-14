#!/usr/bin/env python
"""CPU verification for Wave-3 Qwen3 Offline GRPO R1 upgrades:
1. SM90/SM120 multi-tensor AdamWBF16 selection via optimizer_selection + _PinnedTablePool + dense deferred clipping.
2. Hopper SM90 FA3 varlen/dense dispatch, functional custom_op single-compile dynamic=True parity, and ATen fallback.
3. Zero-sync CPU precomputed OfflineRowSpanMetadata, single cu_seq_lens build, B=1 zero-copy completion window,
   and caching-allocator headroom estimation.
"""

from __future__ import annotations

import pickle
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from accelerate.utils import send_to_device
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch.utils.data._utils.pin_memory import pin_memory
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.kernels.varlen_flash_attention as vfa
import halo.models.families.qwen3_attention as qwen3_attn_mod
import halo.trainers.grpo.logprob_scoring as logprob_scoring
import halo.trainers.grpo.packed_forward as packed_forward
from halo.data.collators.offline_grpo import (
    OFFLINE_ROW_SPANS_KEY,
    OfflineGRPODataCollatorWithPadding,
    OfflineRowSpanMetadata,
    validate_offline_row_spans,
)
from halo.env import (
    env_pinned,
    qwen3_fa3_dense_enabled,
    qwen3_fa3_enabled,
    qwen3_fa3_varlen_compile_enabled,
)
from halo.models.families.qwen3_attention import (
    _cuda_available_bytes,
    _qwen3_decoder_layer_forward,
    _qwen3_layer_pure_forward,
    _qwen3_varlen_layer_pure_forward,
    apply_qwen3_patches,
)
from halo.models.segment_markers import SegmentMarkers
from halo.optimizers.adamw_bf16 import (
    _HPARAM_ROWS,
    _INDEX_ROWS,
    _MAX_TENSORS_PER_LAUNCH,
    AdamWBF16,
    _PinnedTablePool,
    _tensors_per_launch,
)
from halo.trainers.construction import optimizer_selection
from halo.trainers.grpo.logprob_scoring import _completion_window, dense_row_spans
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient
from tests.common.models import TINY_QWEN3_CONFIG

SEED = 37


class _MockCudaEvent:
    def __init__(self, completed: bool = True) -> None:
        self.completed = completed
        self.record_calls = 0

    def record(self, _stream=None) -> None:
        self.record_calls += 1

    def query(self) -> bool:
        return self.completed


def _tiny_qwen3(seed: int = SEED, attn_impl: str = "sdpa") -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(**{**TINY_QWEN3_CONFIG, "tie_word_embeddings": True})
    cfg._attn_implementation = attn_impl
    return Qwen3ForCausalLM(cfg).float().train()


def _stub_offline_trainer(model: nn.Module) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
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
    trainer.max_completion_length = 64
    trainer.min_log_prob = -0.5
    trainer._sign_metrics = {
        "train": SimpleNamespace(moments=lambda *a, **kw: None),
        "eval": SimpleNamespace(moments=lambda *a, **kw: None),
    }
    return trainer


# ---------------------------------------------------------------------------
# 1. SM90/SM120 Multi-Tensor Optimizer Selection, Pool & Dense Deferred Clip
# ---------------------------------------------------------------------------


def test_sm90_optimizer_selection_and_pinned_table_pool(monkeypatch):
    _tensors_per_launch.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        captured: dict[str, object] = {}

        def fake_from_args(_model, _args, _decay, *, tensors_per_launch=None):
            captured["tensors_per_launch"] = tensors_per_launch
            return "mock_opt"

        monkeypatch.setattr(optimizer_selection, "adamw_bf16_optimizer_from_args", fake_from_args)
        model = nn.Linear(4, 4, dtype=torch.bfloat16)
        args = SimpleNamespace(optim="adamw_torch_fused")
        for cap, expected in (((9, 0), _MAX_TENSORS_PER_LAUNCH), ((12, 0), _MAX_TENSORS_PER_LAUNCH), ((8, 0), None)):
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None, c=cap: c)
            assert (
                optimizer_selection.build_optimizer(
                    model,
                    args,
                    [],
                    bf16_optimizer=True,
                    config=SimpleNamespace(fp32_non_ep_params=False),
                    has_ep_layers=False,
                    get_optimizer_cls_and_kwargs=lambda _a: (None, {}),
                )
                == "mock_opt"
            )
            assert captured["tensors_per_launch"] == expected

        pin_calls = 0

        def fake_pin(self):
            nonlocal pin_calls
            pin_calls += 1
            return self

        monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
        events: list[_MockCudaEvent] = []
        monkeypatch.setattr(torch.cuda, "Event", lambda: events.append(_MockCudaEvent(completed=False)) or events[-1])
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
        orig_to = torch.Tensor.to

        def fake_to(self, *t_args, **t_kw):
            if t_args and isinstance(t_args[0], torch.device) and t_args[0].type == "cuda":
                assert self.is_contiguous()
                return self.clone()
            return orig_to(self, *t_args, **t_kw)

        monkeypatch.setattr(torch.Tensor, "to", fake_to)
        pool = _PinnedTablePool(max_slots=1)
        dev = torch.device("cuda", 0)
        idx1 = torch.arange(_INDEX_ROWS * 5, dtype=torch.int64).view(_INDEX_ROWS, 5)
        hp1 = torch.ones((_HPARAM_ROWS, 5), dtype=torch.float32)
        d_i1, d_h1 = pool.stage_to_device(idx1, hp1, dev)
        assert torch.equal(d_i1, idx1) and torch.equal(d_h1, hp1) and pin_calls == 2
        events[0].completed = True
        idx2 = torch.arange(_INDEX_ROWS * 3, dtype=torch.int64).view(_INDEX_ROWS, 3) + 7
        hp2 = torch.full((_HPARAM_ROWS, 3), 0.5, dtype=torch.float32)
        d_i2, d_h2 = pool.stage_to_device(idx2, hp2, dev)
        assert pin_calls == 2 and torch.equal(d_i2, idx2) and torch.equal(d_h2, hp2)
    finally:
        _tensors_per_launch.cache_clear()


def test_dense_deferred_clip_defers_scale_and_matches_eager_clip():
    class _DummyDenseTrainer(GradientClippingMixin):
        def __init__(self, model: nn.Module, optimizer) -> None:
            self.model = model
            self.optimizer = optimizer
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._device_mesh = None
            self._fsdp_wrapped = False
            self._ep_config = None
            self._pp_chain_group = None

        def _get_sharded_expert_param_ids(self) -> set[int]:
            return set()

        def _tp_sharded_plain_param_ids(self) -> set[int]:
            return set()

        def _bucket_grad_shards(self, _params):
            raise AssertionError("dense fast path must not allocate empty buckets")

    torch.manual_seed(SEED)
    p_ref = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p_def = nn.Parameter(p_ref.detach().clone())
    grad = torch.randn(16, 16, dtype=torch.bfloat16) * 10.0
    p_ref.grad = grad.clone()
    p_def.grad = grad.clone()

    opt_ref = AdamWBF16([{"params": [p_ref], "param_names": ["w"]}], lr=1e-2)
    opt_def = AdamWBF16([{"params": [p_def], "param_names": ["w"]}], lr=1e-2)

    raw_norm = p_ref.grad.float().pow(2).sum().sqrt()
    p_ref.grad.mul_(clip_coefficient(1.0, raw_norm).to(p_ref.grad.dtype))
    opt_ref.step()

    trainer = _DummyDenseTrainer(nn.Module(), opt_def)
    trainer._install_dense_clip()
    got_norm = trainer.accelerator.clip_grad_norm_([p_def], max_norm=1.0, norm_type=2)
    torch.testing.assert_close(got_norm, raw_norm, atol=1e-4, rtol=1e-4)
    # Gradients remain unmutated in memory until AdamWBF16.step consumes deferred _grad_scale.
    assert torch.equal(p_def.grad, grad)
    assert opt_def._grad_scale is not None
    opt_def.step()
    assert torch.equal(p_def.data, p_ref.data)


# ---------------------------------------------------------------------------
# 2. Hopper SM90 FA3 Custom Ops & Varlen Compiled Decoder Layer
# ---------------------------------------------------------------------------


def _reference_attn_fwd_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    causal: bool,
    window_left: int = -1,
    window_right: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, sq, hq, _ = q.shape
    sk, hkv = k.shape[1], k.shape[2]
    rep = hq // hkv
    k_rep = k.repeat_interleave(rep, dim=2)
    v_rep = v.repeat_interleave(rep, dim=2)
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k_rep.float()) * scale
    q_idx = torch.arange(sq, device=q.device)[:, None]
    k_idx = torch.arange(sk, device=q.device)[None, :]
    if causal:
        scores = scores.masked_fill(k_idx > q_idx + (sk - sq), float("-inf"))
    if window_left >= 0:
        scores = scores.masked_fill(k_idx < q_idx + (sk - sq) - window_left, float("-inf"))
    if window_right >= 0:
        scores = scores.masked_fill(k_idx > q_idx + (sk - sq) + window_right, float("-inf"))
    m = scores.amax(dim=-1, keepdim=True)
    exps = torch.exp(scores - m)
    denom = exps.sum(dim=-1, keepdim=True)
    lse = (m + torch.log(denom)).squeeze(-1)
    probs = exps / denom
    out = torch.einsum("bhst,bthd->bshd", probs, v_rep.float()).to(q.dtype)
    return out, lse


def _reference_attn_bwd_bshd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    causal: bool,
    window_left: int = -1,
    window_right: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, sq, hq, _ = q.shape
    sk, hkv = k.shape[1], k.shape[2]
    rep = hq // hkv
    k_rep = k.repeat_interleave(rep, dim=2)
    v_rep = v.repeat_interleave(rep, dim=2)
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k_rep.float()) * scale
    q_idx = torch.arange(sq, device=q.device)[:, None]
    k_idx = torch.arange(sk, device=q.device)[None, :]
    if causal:
        scores = scores.masked_fill(k_idx > q_idx + (sk - sq), float("-inf"))
    if window_left >= 0:
        scores = scores.masked_fill(k_idx < q_idx + (sk - sq) - window_left, float("-inf"))
    if window_right >= 0:
        scores = scores.masked_fill(k_idx > q_idx + (sk - sq) + window_right, float("-inf"))
    probs = torch.exp(scores - lse.unsqueeze(-1))
    dv_rep = torch.einsum("bhst,bshd->bthd", probs, dout.float())
    dp = torch.einsum("bshd,bthd->bhst", dout.float(), v_rep.float())
    d_sum = (dout.float() * out.float()).sum(dim=-1).transpose(1, 2).unsqueeze(-1)
    ds = probs * (dp - d_sum) * scale
    dq = torch.einsum("bhst,bthd->bshd", ds, k_rep.float()).to(q.dtype)
    dk_rep = torch.einsum("bhst,bshd->bthd", ds, q.float())
    dk = dk_rep.view(bsz, sk, hkv, rep, k.shape[-1]).sum(dim=3).to(k.dtype)
    dv = dv_rep.view(bsz, sk, hkv, rep, v.shape[-1]).sum(dim=3).to(v.dtype)
    return dq, dk, dv


def _make_mock_fa3_module(
    calls: list[dict], *, return_tuple: bool = False, with_window_size: bool = True
) -> types.ModuleType:
    mod = types.ModuleType("flash_attn_interface")

    def _flash_attn_forward(
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=False,
        window_size_left=-1,
        window_size_right=-1,
    ):
        scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
        calls.append({"op": "_flash_attn_forward", "varlen": cu_seqlens_q is not None})
        if cu_seqlens_q is None:
            out, lse = _reference_attn_fwd_bshd(q, k, v, scale, causal, window_size_left, window_size_right)
            return out, lse, torch.empty(0), torch.empty(0)
        out = torch.empty((q.shape[0], q.shape[1], v.shape[-1]), dtype=q.dtype, device=q.device)
        lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
        cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        for qs, qe, ks, ke in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
            seg_out, seg_lse = _reference_attn_fwd_bshd(
                q[qs:qe].unsqueeze(0),
                k[ks:ke].unsqueeze(0),
                v[ks:ke].unsqueeze(0),
                scale,
                causal,
                window_size_left,
                window_size_right,
            )
            out[qs:qe] = seg_out[0]
            lse[:, qs:qe] = seg_lse[0]
        return out, lse, torch.empty(0), torch.empty(0)

    def _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        dq=None,
        dk=None,
        dv=None,
        softmax_scale=None,
        is_causal=False,
        window_size_left=-1,
        window_size_right=-1,
        deterministic=False,
    ):
        del max_seqlen_q, max_seqlen_k, deterministic
        scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
        calls.append({"op": "_flash_attn_backward", "varlen": cu_seqlens_q is not None})
        if cu_seqlens_q is None:
            gq, gk, gv = _reference_attn_bwd_bshd(
                dout, q, k, v, out, softmax_lse, scale, is_causal, window_size_left, window_size_right
            )
            dq.copy_(gq)
            dk.copy_(gk)
            dv.copy_(gv)
            return torch.empty_like(softmax_lse)
        cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        for qs, qe, ks, ke in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], strict=True):
            gq, gk, gv = _reference_attn_bwd_bshd(
                dout[qs:qe].unsqueeze(0),
                q[qs:qe].unsqueeze(0),
                k[ks:ke].unsqueeze(0),
                v[ks:ke].unsqueeze(0),
                out[qs:qe].unsqueeze(0),
                softmax_lse[:, qs:qe].unsqueeze(0),
                scale,
                is_causal,
                window_size_left,
                window_size_right,
            )
            dq[qs:qe], dk[ks:ke], dv[ks:ke] = gq[0], gk[0], gv[0]
        return torch.empty_like(softmax_lse)

    def _varlen_impl(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale, causal, window_size, _det):
        calls.append({"op": "flash_attn_varlen_func", "cu_dtype": cu_q.dtype, "max_q": max_q, "causal": causal})
        rep = q.shape[1] // k.shape[1]
        outs = []
        for qs, qe, ks, ke in zip(cu_q.tolist()[:-1], cu_q.tolist()[1:], cu_k.tolist()[:-1], cu_k.tolist()[1:], strict=True):
            qs_seg = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ks_seg = k[ks:ke].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
            vs_seg = v[ks:ke].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
            o_seg = F.scaled_dot_product_attention(qs_seg, ks_seg, vs_seg, is_causal=causal, scale=softmax_scale)
            outs.append(o_seg.squeeze(0).transpose(0, 1))
        out = torch.cat(outs, dim=0)
        return (out, torch.zeros((q.shape[1], q.shape[0]))) if return_tuple else out

    if with_window_size:

        def flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
        ):
            return _varlen_impl(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                softmax_scale, causal, window_size, deterministic,
            )
    else:

        def flash_attn_varlen_func(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale=None, causal=False, deterministic=False,
        ):
            return _varlen_impl(
                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                softmax_scale, causal, (-1, -1), deterministic,
            )

    mod._flash_attn_forward = _flash_attn_forward
    mod._flash_attn_backward = _flash_attn_backward
    mod.flash_attn_varlen_func = flash_attn_varlen_func
    return mod


def test_fa3_capability_and_fallback(monkeypatch):
    calls: list[dict] = []
    mock_mod = _make_mock_fa3_module(calls)
    vfa.clear_fa3_cache()
    try:
        assert qwen3_fa3_enabled() is True
        with patch.dict(sys.modules, {"flash_attn_interface": mock_mod, "flash_attn_3": None}):
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (9, 0))
            assert vfa.supports_fa3_varlen_attention(torch.bfloat16, 128) is True
            assert vfa.supports_fa3_custom_op(torch.bfloat16, 128) is True
            with env_pinned("HALO_QWEN3_FA3", "0"):
                assert vfa.supports_fa3_varlen_attention(torch.bfloat16, 128) is False
                assert vfa.supports_fa3_custom_op(torch.bfloat16, 128) is False
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
            assert vfa.supports_fa3_varlen_attention(torch.bfloat16, 128) is False
            assert vfa.supports_fa3_custom_op(torch.bfloat16, 128) is False
    finally:
        vfa.clear_fa3_cache()


def test_fa3_compiled_dense_and_varlen_layers_single_compile_and_parity():
    calls: list[dict] = []
    mock_mod = _make_mock_fa3_module(calls)
    vfa.clear_fa3_cache()
    dense_counts = {"fwd": 0, "bwd": 0}
    varlen_counts = {"fwd": 0, "bwd": 0}

    def _counter_backend(counter: dict[str, int]):
        return aot_autograd(
            fw_compiler=lambda gm, _: counter.__setitem__("fwd", counter["fwd"] + 1) or make_boxed_func(gm.forward),
            bw_compiler=lambda gm, _: counter.__setitem__("bwd", counter["bwd"] + 1) or make_boxed_func(gm.forward),
        )

    try:
        with patch.dict(sys.modules, {"flash_attn_interface": mock_mod, "flash_attn_3": None}):
            model = _tiny_qwen3(attn_impl="sdpa")
            layer = model.model.layers[0]
            attn, mlp = layer.self_attn, layer.mlp
            nh = attn.q_proj.weight.shape[0] // attn.head_dim
            nkv = attn.k_proj.weight.shape[0] // attn.head_dim
            weights = (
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
            )

            compiled_dense = torch.compile(
                _qwen3_layer_pure_forward, backend=_counter_backend(dense_counts), fullgraph=True, dynamic=True
            )
            torch.manual_seed(SEED + 1)
            for seq_len in (12, 7, 15):
                x_ref = torch.randn(1, seq_len, model.config.hidden_size, requires_grad=True)
                x_fa3 = x_ref.detach().clone().requires_grad_(True)
                pos = torch.arange(seq_len).unsqueeze(0)
                cos, sin = model.model.rotary_emb(x_ref, pos)
                out_ref = layer(x_ref, attention_mask=None, position_ids=pos, position_embeddings=(cos, sin), use_cache=False)
                g_out = torch.randn_like(out_ref)
                grads_ref = torch.autograd.grad(out_ref, [x_ref, *layer.parameters()], g_out)
                out_fa3 = compiled_dense(
                    x_fa3, cos.unsqueeze(1), sin.unsqueeze(1), *weights,
                    float(layer.input_layernorm.variance_epsilon), float(attn.q_norm.variance_epsilon),
                    float(attn.k_norm.variance_epsilon), float(attn.scaling), nh, nkv, attn.head_dim,
                    True, nh != nkv, True, False,
                )
                grads_fa3 = torch.autograd.grad(out_fa3, [x_fa3, *layer.parameters()], g_out)
                torch.testing.assert_close(out_fa3, out_ref, atol=1e-5, rtol=1e-5)
                for g_got, g_exp in zip(grads_fa3, grads_ref, strict=True):
                    torch.testing.assert_close(g_got, g_exp, atol=1e-5, rtol=1e-5)
            assert dense_counts == {"fwd": 1, "bwd": 1}

            compiled_varlen = torch.compile(
                _qwen3_varlen_layer_pure_forward, backend=_counter_backend(varlen_counts), fullgraph=True, dynamic=True
            )
            for seg_lens in ((5, 7, 3), (4, 11, 2, 6), (9, 8)):
                total = sum(seg_lens)
                cu = torch.tensor([0, *torch.tensor(seg_lens).cumsum(0).tolist()], dtype=torch.int32)
                pos = torch.cat([torch.arange(length) for length in seg_lens]).unsqueeze(0)
                x_var = torch.randn(1, total, model.config.hidden_size, requires_grad=True)
                cos, sin = model.model.rotary_emb(x_var, pos)
                out_var = compiled_varlen(
                    x_var, cos.unsqueeze(2), sin.unsqueeze(2), cu, cu, max(seg_lens), max(seg_lens), *weights,
                    float(layer.input_layernorm.variance_epsilon), float(attn.q_norm.variance_epsilon),
                    float(attn.k_norm.variance_epsilon), float(attn.scaling), nh, nkv, attn.head_dim, True, False,
                )
                g_out = torch.randn_like(out_var)
                grads_var = torch.autograd.grad(out_var, [x_var, *layer.parameters()], g_out)
                ref_outs, ref_dx, ref_pgrads = [], [], [torch.zeros_like(p) for p in layer.parameters()]
                off = 0
                for seg_len in seg_lens:
                    xs = x_var[:, off : off + seg_len].detach().clone().requires_grad_(True)
                    ps = torch.arange(seg_len).unsqueeze(0)
                    cs, ss = model.model.rotary_emb(xs, ps)
                    os_ = layer(xs, attention_mask=None, position_ids=ps, position_embeddings=(cs, ss), use_cache=False)
                    gs = torch.autograd.grad(os_, [xs, *layer.parameters()], g_out[:, off : off + seg_len])
                    ref_outs.append(os_.detach())
                    ref_dx.append(gs[0])
                    for acc, gp in zip(ref_pgrads, gs[1:], strict=True):
                        acc.add_(gp)
                    off += seg_len
                torch.testing.assert_close(out_var, torch.cat(ref_outs, dim=1), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(grads_var[0], torch.cat(ref_dx, dim=1), atol=1e-5, rtol=1e-5)
                for g_got, g_exp in zip(grads_var[1:], ref_pgrads, strict=True):
                    torch.testing.assert_close(g_got, g_exp, atol=1e-5, rtol=1e-5)
            assert varlen_counts == {"fwd": 1, "bwd": 1}
    finally:
        vfa.clear_fa3_cache()


def test_qwen3_decoder_layer_dispatches_compiled_varlen_fa3():
    model = _tiny_qwen3(attn_impl="sdpa")
    layer = model.model.layers[0]
    layer.gradient_checkpointing = False
    x = torch.randn(1, 10, model.config.hidden_size)
    pos = torch.cat([torch.arange(4), torch.arange(6)]).unsqueeze(0)
    cos, sin = model.model.rotary_emb(x, pos)
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    varlen_kw = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 6, "max_length_k": 6}
    calls = 0

    def spy_varlen():
        nonlocal calls
        calls += 1
        return torch.compile(_qwen3_varlen_layer_pure_forward, backend="aot_eager", fullgraph=True, dynamic=True)

    mock_mod = _make_mock_fa3_module([])
    vfa.clear_fa3_cache()
    try:
        assert qwen3_fa3_dense_enabled() is False
        assert qwen3_fa3_varlen_compile_enabled() is False
        with (
            patch.dict(sys.modules, {"flash_attn_interface": mock_mod, "flash_attn_3": None}),
            patch.object(qwen3_attn_mod, "_tensor_is_cuda", lambda _t: True),
            patch.object(qwen3_attn_mod, "supports_fa3_custom_op", lambda *_a, **_kw: True),
            patch.object(qwen3_attn_mod, "_get_compiled_qwen3_varlen_layer_fn", spy_varlen),
        ):
            with env_pinned("HALO_QWEN3_FA3_VARLEN_COMPILE", "0"):
                with patch.object(
                    qwen3_attn_mod,
                    "UPSTREAM_QWEN3_DECODER_LAYER_FORWARD",
                    lambda *_a, **_kw: x.clone(),
                ):
                    eager_out = _qwen3_decoder_layer_forward(
                        layer, x, position_embeddings=(cos, sin), use_cache=False, **varlen_kw
                    )
                assert eager_out.shape == x.shape and calls == 0
            with env_pinned("HALO_QWEN3_FA3_VARLEN_COMPILE", "1"):
                out = _qwen3_decoder_layer_forward(
                    layer, x, position_embeddings=(cos, sin), use_cache=False, **varlen_kw
                )
                assert out.shape == x.shape and calls == 1
    finally:
        vfa.clear_fa3_cache()


def test_qwen3_patches_after_liger_class_swap_keep_swapped_mlp_fallback():
    class _MockLigerMLP(nn.Module):
        def forward(self, x):
            return x + 1.0

    orig_cls = qwen3_modeling.Qwen3MLP
    orig_attn_fwd = qwen3_modeling.Qwen3Attention.forward
    orig_layer_fwd = qwen3_modeling.Qwen3DecoderLayer.forward
    orig_model_fwd = qwen3_modeling.Qwen3Model.forward
    orig_norm_fwd = qwen3_modeling.Qwen3RMSNorm.forward
    orig_mask_fn = qwen3_modeling.create_causal_mask
    orig_sliding_mask_fn = getattr(qwen3_modeling, "create_sliding_window_causal_mask", None)
    orig_fb_mlp = qwen3_attn_mod._FALLBACK_QWEN3_MLP_FORWARD
    orig_fb_norm = qwen3_attn_mod._FALLBACK_QWEN3_RMS_NORM_FORWARD
    try:
        qwen3_modeling.Qwen3Attention.forward = qwen3_attn_mod.UPSTREAM_QWEN3_ATTENTION_FORWARD
        qwen3_modeling.Qwen3MLP = _MockLigerMLP
        apply_qwen3_patches()
        x = torch.randn(1, 3, 4)
        torch.testing.assert_close(_MockLigerMLP()(x), x + 1.0)
    finally:
        qwen3_modeling.Qwen3MLP = orig_cls
        qwen3_modeling.Qwen3Attention.forward = orig_attn_fwd
        qwen3_modeling.Qwen3DecoderLayer.forward = orig_layer_fwd
        qwen3_modeling.Qwen3Model.forward = orig_model_fwd
        qwen3_modeling.Qwen3RMSNorm.forward = orig_norm_fwd
        qwen3_modeling.create_causal_mask = orig_mask_fn
        if orig_sliding_mask_fn is not None:
            qwen3_modeling.create_sliding_window_causal_mask = orig_sliding_mask_fn
        qwen3_attn_mod._FALLBACK_QWEN3_MLP_FORWARD = orig_fb_mlp
        qwen3_attn_mod._FALLBACK_QWEN3_RMS_NORM_FORWARD = orig_fb_norm


# ---------------------------------------------------------------------------
# 3. Zero-Sync Precomputed CPU Row Spans, Prebuilt cu_seq_lens & Headroom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        [{"prompt_input_ids": [3, 4, 5, 6], "completion_input_ids": [7, 8, 9]}],
        [{"prompt_input_ids": [3], "completion_input_ids": []}],
        [
            {"prompt_input_ids": [3, 4, 5, 6, 7], "completion_input_ids": [8, 9, 10, 11]},
            {"prompt_input_ids": [3], "completion_input_ids": []},
            {"prompt_input_ids": [3, 4], "completion_input_ids": [5]},
        ],
    ],
    ids=["b1_normal", "b1_thin_empty", "b3_ragged_thin_empty"],
)
def test_collator_precomputed_spans_match_dense_row_spans_and_survive_ipc(rows):
    features = [{"group_id": 0, "group_size": len(rows), "advantage": 0.5, **row} for row in rows]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
    meta = batch[OFFLINE_ROW_SPANS_KEY]
    assert isinstance(meta, OfflineRowSpanMetadata) and not hasattr(meta, "to")
    _ids, mask, keep = OfflineGRPOTrainer._joined_rows(batch)
    ref_spans, ref_comps = dense_row_spans(mask, keep)
    assert validate_offline_row_spans(batch, keep) == (ref_spans, ref_comps)
    assert isinstance(pickle.loads(pickle.dumps(batch))[OFFLINE_ROW_SPANS_KEY], OfflineRowSpanMetadata)
    assert send_to_device(batch, torch.device("cpu"))[OFFLINE_ROW_SPANS_KEY] is meta
    assert validate_offline_row_spans(pin_memory(batch), keep) == (ref_spans, ref_comps)


def test_offline_grpo_uses_precomputed_spans_without_dense_sync_and_rejects_mutated():
    apply_qwen3_patches()
    features = [
        {"prompt_input_ids": [3, 4, 5, 6], "completion_input_ids": [7, 8, 9], "group_id": 0, "group_size": 2, "advantage": 0.6},
        {"prompt_input_ids": [3, 4], "completion_input_ids": [], "group_id": 0, "group_size": 2, "advantage": -0.4},
    ]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
    ref_model = _tiny_qwen3(attn_impl="eager")
    fast_model = _tiny_qwen3(attn_impl="eager")

    with patch.object(OfflineGRPOTrainer, "_uses_packed_qwen3_active_logps", return_value=False):
        ref_loss = _stub_offline_trainer(ref_model)._compute_loss_inner(ref_model, batch)
        ref_loss.backward()

    with (
        patch.object(OfflineGRPOTrainer, "_uses_packed_qwen3_active_logps", return_value=True),
        patch.object(logprob_scoring, "dense_row_spans", side_effect=AssertionError("dense_row_spans must not run")),
    ):
        fast_loss = _stub_offline_trainer(fast_model)._compute_loss_inner(fast_model, batch)
        fast_loss.backward()
    torch.testing.assert_close(fast_loss, ref_loss, atol=1e-4, rtol=1e-4)

    batch["completion_attention_mask"][0, -1] = 0
    assert validate_offline_row_spans(batch, batch["completion_attention_mask"].size(1)) is None


def test_build_packed_rows_cu_seq_lens_completion_window_and_cuda_avail(monkeypatch):
    ids = torch.arange(1, 33).view(4, 8)
    with patch.object(
        packed_forward, "packed_row_segment_kwargs", side_effect=AssertionError("must build cu_seq_lens directly")
    ):
        rows = build_packed_rows(ids, [(2, 7), (0, 6), (3, 8), (1, 5)], [2, 3, 1, 2], SegmentMarkers(cu_seq_lens=True))
    assert rows.kwargs["cu_seq_lens_q"].tolist() == [0, 5, 11, 16, 20]
    assert rows.kwargs["max_length_q"] == 6

    x = torch.randn(7, requires_grad=True)
    exact = _completion_window((x,), 7)
    assert exact.shape == (1, 7) and exact.data_ptr() == x.data_ptr()
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40 * gib, 140 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 80 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 32 * gib)
    assert _cuda_available_bytes(torch.device("cuda", 0)) == (88 * gib, 140 * gib)
