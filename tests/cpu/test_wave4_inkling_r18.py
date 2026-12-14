from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton.language as tl
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.grouped_mm import frozen_fp8_grouped_mm, frozen_fp8_permute_grouped_mm
from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad_via_transpose,
    frozen_fp8_linear,
    quantize_linear_weight_fp8,
    transpose_fp8_3d,
)
from halo.kernels.moe_permute import MoEGatherPermute, build_inv_map
from halo.models.attention.inkling2_projections import (
    _FrozenLinear,
    pack_inkling2_projections,
    packed_attention_forward,
)


@contextmanager
def _fp8_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        yield
        return
    interp = importlib.import_module("triton.runtime.interpreter")
    fp_to_fp = interp.interpreter_builder.create_fp_to_fp

    def fp8_fp_to_fp(src, dst, rounding_mode):
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.float8e4nv:
            bits = torch.from_numpy(src.data).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
            return interp.TensorHandle(bits, tl.float8e4nv)
        return fp_to_fp(src, dst, rounding_mode)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interp.interpreter_builder, "create_fp_to_fp", fp8_fp_to_fp)
        yield


def _make_grouped_inputs(seed: int, m_total: int, num_experts: int, n_out: int, k_in: int):
    gen = torch.Generator().manual_seed(seed)
    counts = torch.full((num_experts,), m_total // num_experts, dtype=torch.int32)
    counts[: m_total % num_experts] += 1
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    ids = torch.repeat_interleave(torch.arange(num_experts, dtype=torch.int32), counts)
    w = (torch.randn(num_experts, n_out, k_in, generator=gen, dtype=torch.float32) * 0.25).bfloat16()
    w_q, w_s = cast_fp8_rows(w.view(-1, k_in))
    w_q = w_q.view(num_experts, n_out, k_in)
    w_s = w_s.view(num_experts, n_out)
    return w_q, w_s, offs, ids


def test_transpose_fp8_3d_matches_torch_transpose():
    with _fp8_interpreter():
        gen = torch.Generator().manual_seed(11)
        raw = torch.randint(0, 200, (6, 96, 128), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
        out = transpose_fp8_3d(raw)
        assert out.shape == (6, 128, 96)
        assert torch.equal(out.view(torch.uint8), raw.transpose(1, 2).contiguous().view(torch.uint8))


def test_fp8_grouped_dgrad_via_transpose_matches_reference():
    with _fp8_interpreter():
        m_total, num_experts, n_out, k_in = 128, 4, 128, 128
        w_q, w_s, offs, ids = _make_grouped_inputs(7, m_total, num_experts, n_out, k_in)
        gen = torch.Generator().manual_seed(19)
        dy = torch.randn(m_total, n_out, generator=gen, dtype=torch.bfloat16)

        dx = fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids)
        w_t = transpose_fp8_3d(w_q)
        dx_cached = fp8_grouped_dgrad_via_transpose(dy, w_q, w_s, offs, ids, w_t=w_t)
        assert torch.equal(dx, dx_cached)

        ref = torch.empty_like(dx)
        starts = torch.cat([offs.new_zeros(1), offs[:-1]])
        for eid in range(num_experts):
            s, e = int(starts[eid].item()), int(offs[eid].item())
            w_deq = w_q[eid].float() * w_s[eid].unsqueeze(1)
            ref[s:e] = (dy[s:e].float() @ w_deq).bfloat16()

        rel_err = (dx.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
        assert rel_err.item() < 0.05


def test_frozen_fp8_permute_grouped_mm_matches_gather_then_gemm():
    with _fp8_interpreter():
        t_rows, top_k, num_experts, n_out, k_in = 16, 4, 4, 128, 128
        m_total = t_rows * top_k
        w_q, w_s, offs, ids = _make_grouped_inputs(23, m_total, num_experts, n_out, k_in)
        gen = torch.Generator().manual_seed(31)
        perm = torch.randperm(m_total, generator=gen)
        sorted_token_idx = (perm // top_k).long()
        inv_map = build_inv_map(sorted_token_idx, t_rows, top_k)

        tokens_a = torch.randn(t_rows, k_in, generator=gen, dtype=torch.bfloat16, requires_grad=True)
        tokens_b = tokens_a.detach().clone().requires_grad_(True)
        grad_out = torch.randn(m_total, n_out, generator=gen, dtype=torch.bfloat16)

        y_fused = frozen_fp8_permute_grouped_mm(tokens_a, sorted_token_idx, inv_map, w_q, w_s, offs, ids)
        y_fused.backward(grad_out)

        x_perm = MoEGatherPermute.apply(tokens_b, sorted_token_idx, inv_map)
        y_ref = frozen_fp8_grouped_mm(x_perm, w_q, w_s, offs, ids)
        y_ref.backward(grad_out)

        assert torch.allclose(y_fused.float(), y_ref.float(), atol=1e-2, rtol=2e-2)
        assert torch.allclose(tokens_a.grad.float(), tokens_b.grad.float(), atol=5e-2, rtol=5e-2)


def test_frozen_fp8_linear_cpu_fallback_and_quantization():
    gen = torch.Generator().manual_seed(41)
    w = torch.randn(64, 32, generator=gen, dtype=torch.bfloat16)
    x = torch.randn(2, 16, 32, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    w_q, w_s, wt_q, wt_s = quantize_linear_weight_fp8(w)
    y = frozen_fp8_linear(x, w_q, w_s, wt_q, wt_s, fallback_weight=w)
    ref = F.linear(x, w)
    assert torch.equal(y, ref)
    grad = torch.randn_like(y)
    dx = torch.autograd.grad(y, x, grad)[0]
    dx_ref = torch.autograd.grad(ref, x, grad)[0]
    assert torch.equal(dx, dx_ref)


class _DummyProj(nn.Module):
    def __init__(self, in_f: int, out_f: int, with_lora: bool = True):
        super().__init__()
        base = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
        base.weight.requires_grad_(False)
        if with_lora:
            self.linear = LoraLinear(
                base, "default", LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0), r=4, lora_alpha=8
            )
            self.linear.to(torch.bfloat16)
            nn.init.normal_(self.linear.lora_B["default"].weight, std=0.05)
        else:
            self.linear = base

    def forward(self, x):
        return self.linear(x)


class _DummyOProj(nn.Module):
    def __init__(self, hidden: int, q_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, q_dim, bias=False, dtype=torch.bfloat16)
        self.gate_proj.weight.requires_grad_(False)
        self.linear = _DummyProj(q_dim, hidden, with_lora=True).linear


class _DummyAttention(nn.Module):
    def __init__(self, is_sliding: bool):
        super().__init__()
        self.is_sliding = is_sliding
        self.q_proj = _DummyProj(32, 64, with_lora=True)
        self.k_proj = _DummyProj(32, 16, with_lora=True)
        self.v_proj = _DummyProj(32, 16, with_lora=True)
        self.relative_position_bias = _DummyProj(32, 16, with_lora=True)
        self.o_proj = _DummyOProj(32, 64)
        self.sink_proj = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
        self.sink_proj.weight.requires_grad_(False)

    @packed_attention_forward
    def forward(self, hidden_states, key_hidden_states=None, value_hidden_states=None):
        q = self.q_proj(hidden_states)
        rel = self.relative_position_bias(hidden_states)
        gate = self.o_proj.gate_proj(hidden_states)
        sinks = self.sink_proj(hidden_states)
        k = self.k_proj(hidden_states if key_hidden_states is None else key_hidden_states)
        v = self.v_proj(hidden_states if value_hidden_states is None else value_hidden_states)
        return q.sum() + rel.sum() + gate.sum() + sinks.sum() + k.sum() + v.sum()


@pytest.mark.parametrize("is_sliding", [True, False])
def test_pack_inkling2_projections_keeps_sink_separate_and_preserves_state_dict(is_sliding: bool):
    attn = _DummyAttention(is_sliding=is_sliding)
    expected_keys = set(attn.state_dict().keys())
    x = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    ref_out = attn(x)
    assert pack_inkling2_projections(attn, attention=True)
    assert set(attn.state_dict().keys()) == expected_keys
    assert type(attn.sink_proj) is nn.Linear
    assert type(attn.q_proj.linear.base_layer) is _FrozenLinear
    assert type(attn.o_proj.linear.base_layer) is nn.Linear
    packed_out = attn(x)
    assert torch.allclose(packed_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    packed_out.backward()
    assert x.grad is not None


def test_inkling2_moe_frozen_fp8_dispatch_smoke():
    layer = EPInkling2LoopMoELayer.__new__(EPInkling2LoopMoELayer)
    nn.Module.__init__(layer)
    layer.ep_size = 1
    layer.experts_per_rank = 4
    layer.expert_tp_size = 1
    layer._use_grouped_mm = True
    layer._frozen_fp8 = True
    layer._expert_adapters_enabled = False
    layer._expert_lora_attrs = frozenset()

    class _ActFn:
        gate_softcap = 4.0
        up_softcap = 25.0

        def forward(self, gate, up):
            return (torch.tanh(gate / 4.0) * 4.0) * torch.sigmoid(torch.tanh(gate / 4.0) * 4.0) * (
                torch.tanh(up / 25.0) * 25.0
            )

    layer.act_fn = _ActFn()
    layer._fused_glu_mul = layer.act_fn.forward

    w_gu_q, w_gu_s, _, _ = _make_grouped_inputs(51, 32, 4, 32, 16)
    w_dn_q, w_dn_s, _, _ = _make_grouped_inputs(52, 32, 4, 16, 16)
    layer.gate_up_proj = w_gu_q.transpose(1, 2)
    layer.gate_up_proj_row_scales = w_gu_s
    layer.down_proj = w_dn_q.transpose(1, 2)
    layer.down_proj_row_scales = w_dn_s

    tokens = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    experts = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3], [2, 0], [3, 1]], dtype=torch.long)
    weights = torch.full((8, 2), 0.5, dtype=torch.bfloat16, requires_grad=True)
    out = layer._compute_experts_grouped(tokens, experts, weights, torch.bfloat16, recv_counts=None)
    assert out.shape == (8, 16)
    out.sum().backward()
    assert tokens.grad is not None and weights.grad is not None
