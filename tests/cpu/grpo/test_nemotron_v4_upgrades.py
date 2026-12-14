#!/usr/bin/env python
"""Rigorous CPU numerical and autograd verification for opt-nemotron-v4 upgrades:
- Native seq_idx Mamba-2 chunk-scan forward + manual backward equations (exact mirror of Triton kernels)
- Packed varlen Offline GRPO + active-token lm_head + fail-loud attention guards
- Dynamic VRAM-aware GC relaxation (full, partial Mamba-first, tight, LoRA + use_reentrant=True)
- @force_accelerate_hooks('conv1d') bypass & varlen kwarg stripping
- Hopper FA3 varlen attention dispatch + ATen FA2 fallback
- SM90 AdamWBF16 multi-tensor capability + HALO_EP_SHARED_OVERLAP default-on at ep_size=1
- Zero-sync CPU host row spans in OfflineGRPOTrainer
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from peft import LoraConfig, get_peft_model
from transformers import NemotronHConfig, NemotronHForCausalLM

import halo.kernels.mamba_chunk_scan as mcs_mod
import halo.kernels.varlen_flash_attention as vfa_mod
import halo.models.families.nemotron_h as nemotron_h_mod
import halo.trainers.grpo.logprob_scoring as scoring_mod
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import _shared_overlap_active
from halo.env import env_pinned
from halo.kernels.gated_rms_norm import gated_group_rms_norm
from halo.models.families.nemotron_h import (
    UPSTREAM_MAMBA2_CHUNK_SCAN,
    UPSTREAM_RMS_NORM_FORWARD,
    _nemotron_attention_forward,
    _nemotron_rms_norm_forward,
    _plan_nemotron_checkpoint_relax_indices,
    _supports_nemotron_varlen_attn,
    apply_nemotron_h_patches,
    estimate_nemotron_layer_activation_bytes,
    maybe_relax_nemotron_checkpointing,
)
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs
from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    AdamWBF16,
    _tensors_per_launch,
)
from halo.trainers.construction.optimizer_selection import build_optimizer
from halo.trainers.grpo.offline.trainer import (
    _HOST_ROW_SPANS_KEY,
    OfflineGRPOTrainer,
    _HostSpanOfflineGRPOCollator,
)
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.head_projection import HeadProjector
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_SEED = 41


def _rel(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12)).item()


def _seq_idx_from_lengths(lengths: tuple[int, ...]) -> torch.Tensor:
    return torch.cat([torch.full((n,), idx, dtype=torch.int32) for idx, n in enumerate(lengths)]).unsqueeze(0)


def _spans_of(lengths: tuple[int, ...], row: int = 0) -> list[tuple[int, int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return [(row, s, e) for s, e in zip(edges[:-1], edges[1:], strict=True)]


def _tiled_seq_idx_mamba_forward_backward(
    u: torch.Tensor,
    dt_in: torch.Tensor,
    A: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    seq_idx: torch.Tensor,
    dout: torch.Tensor,
    *,
    chunk_size: int,
    block_sub: int,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
):
    """Exact CPU mirror of the 11 tiled Triton forward + manual backward kernels in halo/kernels/mamba_chunk_scan.py
    under HAS_SEQ_IDX=True (branchless start/end dA_cs, rank-1 same_bridge off-diagonal factors, carry_in/pass_through
    state passing, and manual backward through every kernel)."""
    B_sz, T, H, P = u.shape
    G, N = B_in.shape[2], B_in.shape[3]
    Q = H // G
    C_cnt = math.ceil(T / chunk_size)
    num_sub = math.ceil(chunk_size / block_sub)
    L_round = num_sub * block_sub
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])

    # --- 1. _chunk_cumsum_fwd_kernel (with branchless start/end segmented dA_cs) ---
    dt_out = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    a_out = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    dA_cs = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            offs_l = torch.arange(chunk_size)
            t = c * chunk_size + offs_l
            valid = t < T
            t_clamped = t.clamp(max=T - 1)
            t_start = c * chunk_size
            t_end = min((c + 1) * chunk_size, T) - 1
            seq_start = seq_idx[b, t_start]
            seq_end = seq_idx[b, t_end]
            seq_l = torch.where(valid, seq_idx[b, t_clamped], torch.zeros_like(offs_l, dtype=torch.int32))
            is_start = valid & (seq_l == seq_start)
            is_end = valid & (seq_l == seq_end)
            for h in range(H):
                dt_val = torch.where(valid, dt_in[b, t_clamped, h].float(), 0.0)
                u_val = dt_val + dt_bias[h].float()
                s_val = (
                    torch.where(u_val > 20.0, u_val, torch.log1p(torch.exp(u_val.clamp(max=20.0))))
                    if dt_softplus
                    else u_val
                )
                dt_f = torch.where(valid, s_val.clamp(min=dt_min, max=dt_max), 0.0)
                a_v = A[h].float() * dt_f
                dA_s = torch.cumsum(torch.where(is_start, a_v, 0.0), dim=0)
                dA_e = torch.cumsum(torch.where(is_end, a_v, 0.0), dim=0)
                dt_out[b, c, h] = dt_f
                a_out[b, c, h] = a_v
                dA_cs[b, c, h] = torch.where(is_start, dA_s, dA_e)

    def segsum_diag(a_vec: torch.Tensor, b: int, c: int, m_sub: int) -> torch.Tensor:
        offs = torch.arange(block_sub)
        idx = m_sub * block_sub + offs
        in_c = idx < chunk_size
        t_idx = c * chunk_size + idx
        valid = in_c & (t_idx < T)
        a_m = torch.where(in_c, a_vec[idx.clamp(max=chunk_size - 1)], 0.0)
        seg = torch.where(offs[:, None] > offs[None, :], a_m[:, None], 0.0)
        seg = torch.cumsum(seg, dim=0)
        seq_m = torch.where(valid, seq_idx[b, t_idx.clamp(max=T - 1)], torch.zeros_like(offs, dtype=torch.int32))
        causal = (
            (offs[:, None] >= offs[None, :]) & valid[:, None] & valid[None, :] & (seq_m[:, None] == seq_m[None, :])
        )
        return torch.where(causal, torch.exp(torch.where(causal, seg, 0.0)), 0.0)

    def segsum_off(a_vec: torch.Tensor, b: int, c: int, m_sub: int, s_sub: int) -> tuple[torch.Tensor, torch.Tensor]:
        offs = torch.arange(block_sub)
        m_idx = m_sub * block_sub + offs
        s_idx = s_sub * block_sub + offs
        in_m = m_idx < chunk_size
        in_s = s_idx < chunk_size
        t_m = c * chunk_size + m_idx
        t_s = c * chunk_size + s_idx
        valid_m = in_m & (t_m < T)
        valid_s = in_s & (t_s < T)
        t_m_start = c * chunk_size + m_sub * block_sub
        s_end_idx = min((s_sub + 1) * block_sub, chunk_size) - 1
        t_s_end = c * chunk_size + s_end_idx
        valid_bridge = (m_sub * block_sub < chunk_size) and (t_m_start < T) and (t_s_end < T)
        if not valid_bridge:
            return torch.zeros(block_sub), torch.zeros(block_sub)
        seq_m_start = seq_idx[b, t_m_start]
        seq_s_end = seq_idx[b, t_s_end]
        same_bridge = bool((seq_m_start == seq_s_end).item())
        if not same_bridge:
            return torch.zeros(block_sub), torch.zeros(block_sub)
        seq_m = torch.where(valid_m, seq_idx[b, t_m.clamp(max=T - 1)], torch.zeros_like(offs, dtype=torch.int32))
        seq_s = torch.where(valid_s, seq_idx[b, t_s.clamp(max=T - 1)], torch.zeros_like(offs, dtype=torch.int32))
        keep_m = valid_m & (seq_m == seq_m_start)
        keep_s = valid_s & (seq_s == seq_s_end)
        a_m = torch.where(keep_m, a_vec[m_idx.clamp(max=chunk_size - 1)], 0.0)
        prefix_m = torch.cumsum(a_m, dim=0)
        s_next_idx = s_idx + 1
        t_s_next = c * chunk_size + s_next_idx
        valid_s_next = (offs < block_sub - 1) & (s_next_idx < chunk_size) & (t_s_next < T)
        seq_s_next = torch.where(
            valid_s_next, seq_idx[b, t_s_next.clamp(max=T - 1)], torch.zeros_like(offs, dtype=torch.int32)
        )
        keep_s_next = valid_s_next & (seq_s_next == seq_s_end)
        a_s_next = torch.where(keep_s_next, a_vec[s_next_idx.clamp(max=chunk_size - 1)], 0.0)
        suffix_s = torch.flip(torch.cumsum(torch.flip(a_s_next, [0]), dim=0), [0])
        mid_sum = 0.0
        for mid in range(s_sub + 1, m_sub):
            mid_idx = mid * block_sub + offs
            mid_sum = mid_sum + torch.where(mid_idx < chunk_size, a_vec[mid_idx.clamp(max=chunk_size - 1)], 0.0).sum()
        exp_pref = torch.where(keep_m, torch.exp(prefix_m), 0.0)
        exp_suff = torch.where(keep_s, torch.exp(mid_sum + suffix_s), 0.0)
        return exp_pref, exp_suff

    # --- 2. _chunk_state_fwd_kernel ---
    states = torch.zeros(B_sz, C_cnt, H, P, N, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            offs_l = torch.arange(chunk_size)
            t = c * chunk_size + offs_l
            valid = t < T
            t_end = min((c + 1) * chunk_size, T) - 1
            seq_end = seq_idx[b, t_end]
            seq_l = torch.where(valid, seq_idx[b, t.clamp(max=T - 1)], torch.zeros_like(offs_l, dtype=torch.int32))
            keep_l = valid & (seq_l == seq_end)
            for h in range(H):
                g = h // Q
                dA_last = dA_cs[b, c, h, chunk_size - 1]
                scale = torch.where(
                    keep_l, dt_out[b, c, h] * torch.exp(torch.where(keep_l, dA_last - dA_cs[b, c, h], 0.0)), 0.0
                )
                u_tile = torch.where(valid[:, None], u[b, t.clamp(max=T - 1), h].float(), 0.0)
                b_tile = torch.where(valid[:, None], B_in[b, t.clamp(max=T - 1), g].float(), 0.0)
                states[b, c, h] = (u_tile * scale[:, None]).T @ b_tile

    # --- 3. _state_passing_fwd_kernel ---
    final_state = torch.zeros(B_sz, H, P, N, dtype=torch.float32)
    for b in range(B_sz):
        for h in range(H):
            acc = torch.zeros(P, N, dtype=torch.float32)
            for c in range(C_cnt):
                t_start = c * chunk_size
                t_end = min((c + 1) * chunk_size, T) - 1
                seq_start = seq_idx[b, t_start]
                seq_end = seq_idx[b, t_end]
                prev_seq_end = seq_idx[b, max(t_start - 1, 0)]
                if not (c == 0 or seq_start == prev_seq_end):
                    acc = torch.zeros_like(acc)
                delta = states[b, c, h].clone()
                states[b, c, h] = acc
                g_c = dA_cs[b, c, h, chunk_size - 1]
                decay = torch.exp(g_c) if seq_start == seq_end else torch.tensor(0.0)
                acc = decay * acc + delta
            final_state[b, h] = acc

    # --- 4. _chunk_cb_fwd_kernel + _chunk_scan_out_fwd_kernel ---
    CB = torch.zeros(B_sz, C_cnt, G, L_round, L_round, dtype=torch.float32)
    out = torch.zeros(B_sz, T, H, P, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            offs_all = torch.arange(L_round)
            t_all = c * chunk_size + offs_all
            valid_all = (offs_all < chunk_size) & (t_all < T)
            for g in range(G):
                C_c = torch.where(valid_all[:, None], C_in[b, t_all.clamp(max=T - 1), g].float(), 0.0)
                B_c = torch.where(valid_all[:, None], B_in[b, t_all.clamp(max=T - 1), g].float(), 0.0)
                CB[b, c, g] = C_c @ B_c.T
            t_start = c * chunk_size
            seq_start = seq_idx[b, t_start]
            for h in range(H):
                g = h // Q
                for m_sub in range(num_sub):
                    offs_m = m_sub * block_sub + torch.arange(block_sub)
                    t_m = c * chunk_size + offs_m
                    in_m = offs_m < chunk_size
                    valid_m = in_m & (t_m < T)
                    C_m = torch.where(valid_m[:, None], C_in[b, t_m.clamp(max=T - 1), g].float(), 0.0)
                    acc_off = C_m @ states[b, c, h].T
                    dA_m = torch.where(in_m, dA_cs[b, c, h, offs_m.clamp(max=chunk_size - 1)], 0.0)
                    seq_m = torch.where(
                        valid_m, seq_idx[b, t_m.clamp(max=T - 1)], torch.zeros_like(offs_m, dtype=torch.int32)
                    )
                    scale_off = torch.where(valid_m & (seq_m == seq_start), torch.exp(dA_m), 0.0)
                    acc = acc_off * scale_off[:, None]
                    for s_sub in range(m_sub):
                        offs_s = s_sub * block_sub + torch.arange(block_sub)
                        t_s = c * chunk_size + offs_s
                        in_s = offs_s < chunk_size
                        valid_s = in_s & (t_s < T)
                        CB_ms = CB[b, c, g, offs_m[:, None], offs_s[None, :]]
                        exp_pref, exp_suff = segsum_off(a_out[b, c, h], b, c, m_sub, s_sub)
                        dt_s = torch.where(in_s, dt_out[b, c, h, offs_s.clamp(max=chunk_size - 1)], 0.0)
                        u_s = torch.where(valid_s[:, None], u[b, t_s.clamp(max=T - 1), h].float(), 0.0)
                        acc = acc + exp_pref[:, None] * (CB_ms @ (u_s * (dt_s * exp_suff)[:, None]))
                    CB_diag = CB[b, c, g, offs_m[:, None], offs_m[None, :]]
                    L_diag = segsum_diag(a_out[b, c, h], b, c, m_sub)
                    dt_m = torch.where(in_m, dt_out[b, c, h, offs_m.clamp(max=chunk_size - 1)], 0.0)
                    u_m = torch.where(valid_m[:, None], u[b, t_m.clamp(max=T - 1), h].float(), 0.0)
                    acc = acc + (CB_diag * L_diag) @ (u_m * dt_m[:, None])
                    out_m = acc + D[h].float() * u_m
                    for i_m in range(block_sub):
                        if valid_m[i_m]:
                            out[b, t_m[i_m], h] = out_m[i_m]

    # --- 5. Backward: _chunk_bwd_dstates_kernel ---
    dstates = torch.zeros(B_sz, C_cnt, H, P, N, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            offs_l = torch.arange(chunk_size)
            t = c * chunk_size + offs_l
            valid = t < T
            seq_start = seq_idx[b, c * chunk_size]
            seq_l = torch.where(valid, seq_idx[b, t.clamp(max=T - 1)], torch.zeros_like(offs_l, dtype=torch.int32))
            for h in range(H):
                g = h // Q
                scale = torch.where(valid & (seq_l == seq_start), torch.exp(dA_cs[b, c, h]), 0.0)
                dy_t = torch.where(valid[:, None], dout[b, t.clamp(max=T - 1), h].float(), 0.0)
                c_t = torch.where(valid[:, None], C_in[b, t.clamp(max=T - 1), g].float(), 0.0)
                dstates[b, c, h] = (dy_t * scale[:, None]).T @ c_t

    # --- 6. Backward: _state_passing_bwd_kernel ---
    dg_inter = torch.zeros(B_sz, C_cnt, H, dtype=torch.float32)
    for b in range(B_sz):
        for h in range(H):
            dnext = torch.zeros(P, N, dtype=torch.float32)
            for c in range(C_cnt - 1, -1, -1):
                S_c = states[b, c, h]
                dS_off_c = dstates[b, c, h].clone()
                dstates[b, c, h] = dnext
                t_start = c * chunk_size
                t_end = min((c + 1) * chunk_size, T) - 1
                seq_start = seq_idx[b, t_start]
                seq_end = seq_idx[b, t_end]
                g_c = dA_cs[b, c, h, chunk_size - 1]
                exp_g = torch.exp(g_c) if seq_start == seq_end else torch.tensor(0.0)
                dg_inter[b, c, h] = exp_g * (dnext * S_c).sum()
                d_in = dS_off_c + exp_g * dnext
                prev_seq_end = seq_idx[b, max(t_start - 1, 0)]
                dnext = d_in if (c == 0 or seq_start == prev_seq_end) else torch.zeros_like(d_in)

    # --- 7. Backward: _chunk_bwd_dx_kernel ---
    du = torch.zeros_like(u, dtype=torch.float32)
    w_state = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    w_off = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    ddelta_x = torch.zeros(B_sz, C_cnt, H, chunk_size, dtype=torch.float32)
    dD = torch.zeros(H, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            t_start = c * chunk_size
            t_end = min((c + 1) * chunk_size, T) - 1
            seq_start = seq_idx[b, t_start]
            seq_end = seq_idx[b, t_end]
            for h in range(H):
                g = h // Q
                dA_last = dA_cs[b, c, h, chunk_size - 1]
                for s_sub in range(num_sub):
                    offs_s = s_sub * block_sub + torch.arange(block_sub)
                    t_s = c * chunk_size + offs_s
                    in_s = offs_s < chunk_size
                    valid_s = in_s & (t_s < T)
                    dt_s = torch.where(in_s, dt_out[b, c, h, offs_s.clamp(max=chunk_size - 1)], 0.0)
                    dA_s = torch.where(in_s, dA_cs[b, c, h, offs_s.clamp(max=chunk_size - 1)], 0.0)
                    seq_s = torch.where(
                        valid_s, seq_idx[b, t_s.clamp(max=T - 1)], torch.zeros_like(offs_s, dtype=torch.int32)
                    )
                    is_start_s = valid_s & (seq_s == seq_start)
                    is_end_s = valid_s & (seq_s == seq_end)
                    decay_s = torch.where(is_end_s, torch.exp(torch.where(is_end_s, dA_last - dA_s, 0.0)), 0.0)
                    exp_dA_s = torch.where(is_start_s, torch.exp(dA_s), 0.0)
                    C_s = torch.where(valid_s[:, None], C_in[b, t_s.clamp(max=T - 1), g].float(), 0.0)
                    dy_s = torch.where(valid_s[:, None], dout[b, t_s.clamp(max=T - 1), h].float(), 0.0)
                    y_off_u = C_s @ states[b, c, h].T
                    B_s = torch.where(valid_s[:, None], B_in[b, t_s.clamp(max=T - 1), g].float(), 0.0)
                    dx_state = (B_s @ dstates[b, c, h].T) * decay_s[:, None]
                    u_s = torch.where(valid_s[:, None], u[b, t_s.clamp(max=T - 1), h].float(), 0.0)
                    CB_diag = CB[b, c, g, offs_s[:, None], offs_s[None, :]]
                    L_diag = segsum_diag(a_out[b, c, h], b, c, s_sub)
                    dx_acc = dx_state + (CB_diag * L_diag).T @ dy_s
                    for m_sub in range(s_sub + 1, num_sub):
                        offs_m = m_sub * block_sub + torch.arange(block_sub)
                        t_m = c * chunk_size + offs_m
                        valid_m = (offs_m < chunk_size) & (t_m < T)
                        CB_ms = CB[b, c, g, offs_m[:, None], offs_s[None, :]]
                        exp_pref, exp_suff = segsum_off(a_out[b, c, h], b, c, m_sub, s_sub)
                        dy_m = torch.where(valid_m[:, None], dout[b, t_m.clamp(max=T - 1), h].float(), 0.0)
                        dx_acc = dx_acc + exp_suff[:, None] * (CB_ms.T @ (dy_m * exp_pref[:, None]))
                    du_tile = dx_acc * dt_s[:, None] + D[h].float() * dy_s
                    w_off_v = (dy_s * (y_off_u * exp_dA_s[:, None])).sum(dim=1)
                    w_state_v = (dx_state * (u_s * dt_s[:, None])).sum(dim=1)
                    ddx_v = (dx_acc * u_s).sum(dim=1)
                    dD[h] += (dy_s * u_s).sum()
                    for i_s in range(block_sub):
                        if in_s[i_s]:
                            w_off[b, c, h, offs_s[i_s]] = w_off_v[i_s]
                            w_state[b, c, h, offs_s[i_s]] = w_state_v[i_s]
                            ddelta_x[b, c, h, offs_s[i_s]] = ddx_v[i_s]
                        if valid_s[i_s]:
                            du[b, t_s[i_s], h] = du_tile[i_s]

    # --- 8. Backward: _chunk_bwd_dG_diag + _chunk_bwd_dG_off + _chunk_bwd_da_fold ---
    dG = torch.zeros(B_sz, C_cnt, G, L_round, L_round, dtype=torch.float32)
    da_diag = torch.zeros(B_sz, C_cnt, H, L_round, dtype=torch.float32)
    num_off = num_sub * (num_sub - 1) // 2
    da_off_col = torch.zeros(B_sz, C_cnt, H, max(1, num_off), block_sub, dtype=torch.float32)
    da_off_row = torch.zeros(B_sz, C_cnt, H, max(1, num_off), block_sub, dtype=torch.float32)
    da_off_mid = torch.zeros(B_sz, C_cnt, H, max(1, num_off), dtype=torch.float32)
    offs_sub = torch.arange(block_sub)
    strict_upper = (offs_sub[:, None] < offs_sub[None, :]).float()
    for b in range(B_sz):
        for c in range(C_cnt):
            for g in range(G):
                for m_sub in range(num_sub):
                    offs_m = m_sub * block_sub + offs_sub
                    t_m = c * chunk_size + offs_m
                    in_m = offs_m < chunk_size
                    valid_m = in_m & (t_m < T)
                    CB_diag = CB[b, c, g, offs_m[:, None], offs_m[None, :]]
                    for q in range(Q):
                        h = g * Q + q
                        L_diag = segsum_diag(a_out[b, c, h], b, c, m_sub)
                        dt_m = torch.where(in_m, dt_out[b, c, h, offs_m.clamp(max=chunk_size - 1)], 0.0)
                        dy_m = torch.where(valid_m[:, None], dout[b, t_m.clamp(max=T - 1), h].float(), 0.0)
                        u_m = torch.where(valid_m[:, None], u[b, t_m.clamp(max=T - 1), h].float(), 0.0)
                        dG_h = (dy_m @ (u_m * dt_m[:, None]).T) * L_diag
                        dG[b, c, g, offs_m[:, None], offs_m[None, :]] += dG_h
                        W_strict = torch.where(offs_sub[:, None] > offs_sub[None, :], dG_h * CB_diag, 0.0)
                        P_diag = W_strict @ strict_upper
                        da_diag[b, c, h, offs_m] = torch.where(
                            offs_sub[:, None] >= offs_sub[None, :], P_diag, 0.0
                        ).sum(dim=0)
                for m_sub in range(1, num_sub):
                    for s_sub in range(m_sub):
                        off_idx = m_sub * (m_sub - 1) // 2 + s_sub
                        offs_m = m_sub * block_sub + offs_sub
                        offs_s = s_sub * block_sub + offs_sub
                        t_m = c * chunk_size + offs_m
                        t_s = c * chunk_size + offs_s
                        in_s = offs_s < chunk_size
                        valid_m = (offs_m < chunk_size) & (t_m < T)
                        valid_s = in_s & (t_s < T)
                        CB_ms = CB[b, c, g, offs_m[:, None], offs_s[None, :]]
                        for q in range(Q):
                            h = g * Q + q
                            exp_pref, exp_suff = segsum_off(a_out[b, c, h], b, c, m_sub, s_sub)
                            dt_s = torch.where(in_s, dt_out[b, c, h, offs_s.clamp(max=chunk_size - 1)], 0.0)
                            dy_m = torch.where(valid_m[:, None], dout[b, t_m.clamp(max=T - 1), h].float(), 0.0)
                            u_s = torch.where(valid_s[:, None], u[b, t_s.clamp(max=T - 1), h].float(), 0.0)
                            dG_h = (dy_m * exp_pref[:, None]) @ (u_s * (dt_s * exp_suff)[:, None]).T
                            dG[b, c, g, offs_m[:, None], offs_s[None, :]] += dG_h
                            W_ms = dG_h * CB_ms
                            da_off_col[b, c, h, off_idx] = W_ms.sum(dim=0)
                            da_off_row[b, c, h, off_idx] = W_ms.sum(dim=1)
                            da_off_mid[b, c, h, off_idx] = W_ms.sum()
            if num_off > 0:
                for h in range(H):
                    for sub_idx in range(num_sub):
                        offs_b = sub_idx * block_sub + offs_sub
                        acc = da_diag[b, c, h, offs_b].clone()
                        for m_sub in range(sub_idx + 1, num_sub):
                            off_idx = m_sub * (m_sub - 1) // 2 + sub_idx
                            col_prev = F.pad(da_off_col[b, c, h, off_idx, :-1], (1, 0))
                            acc = acc + torch.cumsum(col_prev, dim=0)
                        for s_sub in range(sub_idx):
                            off_idx = sub_idx * (sub_idx - 1) // 2 + s_sub
                            row_cur = da_off_row[b, c, h, off_idx]
                            acc = acc + torch.flip(torch.cumsum(torch.flip(row_cur, [0]), dim=0), [0])
                            for m_sub in range(sub_idx + 1, num_sub):
                                mid_off_idx = m_sub * (m_sub - 1) // 2 + s_sub
                                acc = acc + da_off_mid[b, c, h, mid_off_idx]
                        da_diag[b, c, h, offs_b] = acc

    # --- 9. Backward: _chunk_bwd_dt_dA_kernel ---
    ddt = torch.zeros_like(dt_in, dtype=torch.float32)
    dA = torch.zeros(H, dtype=torch.float32)
    ddt_bias = torch.zeros(H, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            offs_l = torch.arange(chunk_size)
            t = c * chunk_size + offs_l
            valid = t < T
            t_c = t.clamp(max=T - 1)
            for h in range(H):
                w_st_prev = F.pad(w_state[b, c, h, :-1], (1, 0))
                da_2 = torch.cumsum(w_st_prev, dim=0)
                da_3 = torch.flip(torch.cumsum(torch.flip(w_off[b, c, h], [0]), dim=0), [0])
                da_4 = da_diag[b, c, h, :chunk_size]
                da = dg_inter[b, c, h] + da_2 + da_3 + da_4
                dA[h] += torch.where(valid, da * dt_out[b, c, h], 0.0).sum()
                ddelta = torch.where(valid, da * A[h].float() + ddelta_x[b, c, h], 0.0)
                u_val = torch.where(valid, dt_in[b, t_c, h].float(), 0.0) + dt_bias[h].float()
                s_val = (
                    torch.where(u_val > 20.0, u_val, torch.log1p(torch.exp(u_val.clamp(max=20.0))))
                    if dt_softplus
                    else u_val
                )
                in_clamp = (s_val >= dt_min) & (s_val <= dt_max)
                ds = torch.where(valid & in_clamp, ddelta, 0.0)
                du_v = (
                    ds * torch.where(u_val > 20.0, torch.ones_like(u_val), torch.sigmoid(u_val)) if dt_softplus else ds
                )
                for i_l in range(chunk_size):
                    if valid[i_l]:
                        ddt[b, t[i_l], h] = du_v[i_l]
                ddt_bias[h] += torch.where(valid, du_v, 0.0).sum()

    # --- 10. Backward: _chunk_bwd_dBC_kernel ---
    dB = torch.zeros_like(B_in, dtype=torch.float32)
    dC = torch.zeros_like(C_in, dtype=torch.float32)
    for b in range(B_sz):
        for c in range(C_cnt):
            t_start = c * chunk_size
            t_end = min((c + 1) * chunk_size, T) - 1
            seq_start = seq_idx[b, t_start]
            seq_end = seq_idx[b, t_end]
            for g in range(G):
                for l_sub in range(num_sub):
                    offs_l = l_sub * block_sub + offs_sub
                    t_l = c * chunk_size + offs_l
                    in_l = offs_l < chunk_size
                    valid_l = in_l & (t_l < T)
                    seq_l = torch.where(
                        valid_l, seq_idx[b, t_l.clamp(max=T - 1)], torch.zeros_like(offs_l, dtype=torch.int32)
                    )
                    is_start_l = valid_l & (seq_l == seq_start)
                    is_end_l = valid_l & (seq_l == seq_end)
                    acc_dB = torch.zeros(block_sub, N, dtype=torch.float32)
                    acc_dC = torch.zeros(block_sub, N, dtype=torch.float32)
                    for q in range(Q):
                        h = g * Q + q
                        dA_last = dA_cs[b, c, h, chunk_size - 1]
                        dt_l = torch.where(in_l, dt_out[b, c, h, offs_l.clamp(max=chunk_size - 1)], 0.0)
                        dA_l = torch.where(in_l, dA_cs[b, c, h, offs_l.clamp(max=chunk_size - 1)], 0.0)
                        scale_b = torch.where(
                            is_end_l, dt_l * torch.exp(torch.where(is_end_l, dA_last - dA_l, 0.0)), 0.0
                        )
                        scale_c = torch.where(is_start_l, torch.exp(dA_l), 0.0)
                        u_l = torch.where(valid_l[:, None], u[b, t_l.clamp(max=T - 1), h].float(), 0.0)
                        dy_l = torch.where(valid_l[:, None], dout[b, t_l.clamp(max=T - 1), h].float(), 0.0)
                        acc_dB += (u_l * scale_b[:, None]) @ dstates[b, c, h]
                        acc_dC += (dy_l * scale_c[:, None]) @ states[b, c, h]
                    for m_sub in range(l_sub, num_sub):
                        offs_m = m_sub * block_sub + offs_sub
                        t_m = c * chunk_size + offs_m
                        valid_m = (offs_m < chunk_size) & (t_m < T)
                        C_m = torch.where(valid_m[:, None], C_in[b, t_m.clamp(max=T - 1), g].float(), 0.0)
                        acc_dB += dG[b, c, g, offs_m[:, None], offs_l[None, :]].T @ C_m
                    for s_sub in range(l_sub + 1):
                        offs_s = s_sub * block_sub + offs_sub
                        t_s = c * chunk_size + offs_s
                        valid_s = (offs_s < chunk_size) & (t_s < T)
                        B_s = torch.where(valid_s[:, None], B_in[b, t_s.clamp(max=T - 1), g].float(), 0.0)
                        acc_dC += dG[b, c, g, offs_l[:, None], offs_s[None, :]] @ B_s
                    for i_l in range(block_sub):
                        if valid_l[i_l]:
                            dB[b, t_l[i_l], g] = acc_dB[i_l]
                            dC[b, t_l[i_l], g] = acc_dC[i_l]

    return out, {"u": du, "dt": ddt, "A": dA, "B": dB, "C": dC, "D": dD, "dt_bias": ddt_bias}


@pytest.mark.parametrize(
    ("row_lengths", "chunk_size", "block_sub", "dt_softplus", "dt_limit"),
    [
        (((20, 7, 33, 8, 1),), 8, 4, True, (0.0, float("inf"))),
        (((3, 3, 2, 4, 20),), 12, 4, True, (0.0, float("inf"))),
        (((16, 16),), 16, 4, True, (0.0, float("inf"))),
        (((5, 35, 7),), 16, 4, True, (0.0, float("inf"))),
        (((12, 13, 10),), 16, 4, False, (0.05, 1.5)),
        (((9, 15), (24,), (3, 3, 18)), 8, 4, True, (0.0, float("inf"))),
    ],
    ids=[
        "mixed_five_docs",
        "three_docs_in_one_chunk_and_partial_tail",
        "boundary_on_chunk_edge",
        "doc_spanning_three_chunks",
        "no_softplus_finite_clamp_partial_upper_subtile",
        "multi_row_batch_mixed",
    ],
)
def test_native_seq_idx_tiled_mamba_equations_match_per_doc_forward_and_backward(
    row_lengths, chunk_size, block_sub, dt_softplus, dt_limit
):
    """Exact forward + ALL 7 gradients of the native seq_idx Triton algorithm match separate per-document
    UPSTREAM_MAMBA2_CHUNK_SCAN to <=1e-5 with zero cross-document leakage."""
    gen = torch.Generator().manual_seed(101 + chunk_size + len(row_lengths))
    B_sz = len(row_lengths)
    T = sum(row_lengths[0])
    H, P, G, N = 6, 8, 2, 8

    u = torch.randn(B_sz, T, H, P, generator=gen, requires_grad=True)
    dt = (torch.randn(B_sz, T, H, generator=gen) - 0.5).requires_grad_(True)
    A = (-0.15 * torch.arange(1, H + 1, dtype=torch.float32)).requires_grad_(True)
    B_t = torch.randn(B_sz, T, G, N, generator=gen, requires_grad=True)
    C_t = torch.randn(B_sz, T, G, N, generator=gen, requires_grad=True)
    D = torch.linspace(0.5, 1.5, H).requires_grad_(True)
    dt_bias = torch.linspace(-0.5, 0.5, H).requires_grad_(True)
    seq_idx = torch.cat([_seq_idx_from_lengths(r) for r in row_lengths], dim=0)
    dout = torch.randn(B_sz, T, H, P, generator=gen)

    # Reference: run every document completely alone through UPSTREAM_MAMBA2_CHUNK_SCAN.
    ref_rows = []
    for row_i, lengths in enumerate(row_lengths):
        pieces = []
        for _, s, e in _spans_of(lengths, row_i):
            pieces.append(
                UPSTREAM_MAMBA2_CHUNK_SCAN(
                    u[row_i : row_i + 1, s:e],
                    dt[row_i : row_i + 1, s:e],
                    A,
                    B_t[row_i : row_i + 1, s:e],
                    C_t[row_i : row_i + 1, s:e],
                    chunk_size=chunk_size,
                    D=D,
                    dt_bias=dt_bias,
                    initial_states=None,
                    dt_softplus=dt_softplus,
                    dt_limit=dt_limit,
                    return_final_states=False,
                )
            )
        ref_rows.append(torch.cat(pieces, dim=1))
    ref_out = torch.cat(ref_rows, dim=0)
    ref_tensors = (u, dt, A, B_t, C_t, D, dt_bias)
    ref_grads = dict(
        zip(
            ("u", "dt", "A", "B", "C", "D", "dt_bias"),
            torch.autograd.grad((ref_out * dout).sum(), ref_tensors),
            strict=True,
        )
    )

    out, grads = _tiled_seq_idx_mamba_forward_backward(
        u.detach(),
        dt.detach(),
        A.detach(),
        B_t.detach(),
        C_t.detach(),
        D.detach(),
        dt_bias.detach(),
        seq_idx,
        dout,
        chunk_size=chunk_size,
        block_sub=block_sub,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
    )

    assert _rel(out, ref_out.detach()) <= 1e-5
    for name, ref_g in ref_grads.items():
        assert _rel(grads[name], ref_g) <= 1e-5, f"grad mismatch on {name}: rel={_rel(grads[name], ref_g):.3e}"


def _tiny_nemotron(seed: int = _SEED, attn_impl: str = "sdpa") -> NemotronHForCausalLM:
    torch.manual_seed(seed)
    cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "tie_word_embeddings": False})
    cfg._attn_implementation = attn_impl
    return NemotronHForCausalLM(cfg).float().train()


def _stub_trainer(chunked: bool = True) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="prob_weighted",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
    )
    trainer.beta = 0.0
    trainer._pp_runner = None
    return trainer


def _ragged_batch(vocab_size: int, batch_size: int):
    torch.manual_seed(_SEED + 7 + batch_size)
    prompt_lens = [6 + (i % 5) for i in range(batch_size)]
    comp_lens = [0 if (batch_size > 1 and i == batch_size - 1) else 2 + (i % 4) for i in range(batch_size)]
    max_p = max(prompt_lens)
    max_c = max(max(comp_lens), 1)
    input_ids = torch.zeros(batch_size, max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(batch_size, max_c, dtype=torch.long)
    for i, (p_len, c_len) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(4, vocab_size, (p_len + max(c_len, 1),))
        input_ids[i, max_p - p_len : max_p + max(c_len, 1)] = toks
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
        if c_len > 0:
            comp_mask[i, :c_len] = 1
    return input_ids, attention_mask, comp_mask, max_c


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("use_reentrant_gc", [False, True])
def test_packed_nemotron_logps_cpu_matches_unpacked_baseline(batch_size: int, use_reentrant_gc: bool):
    apply_nemotron_h_patches()
    ref_model = _tiny_nemotron()
    packed_model = _tiny_nemotron()
    if use_reentrant_gc:
        for model in (ref_model, packed_model):
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    input_ids, attention_mask, comp_mask, logits_to_keep = _ragged_batch(ref_model.config.vocab_size, batch_size)
    mask_float = comp_mask.float()

    ref_trainer = _stub_trainer(chunked=True)
    ref_trainer.model = ref_model
    with env_pinned("HALO_NEMOTRON_PACKED_OFFLINE_GRPO", "0"):
        ref_logps, _ = ref_trainer._chunked_completion_logps(ref_model, input_ids, attention_mask, logits_to_keep)
    ref_loss = (ref_logps * mask_float).sum()
    ref_loss.backward()

    packed_trainer = _stub_trainer(chunked=True)
    packed_trainer.model = packed_model
    head = packed_trainer._head_projector(packed_model)
    packed_logps, _ = packed_trainer._packed_nemotron_logps(
        packed_model, input_ids, attention_mask, logits_to_keep, False, head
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
            assert p_pack.grad is not None, name
            torch.testing.assert_close(p_pack.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=name)


def test_packed_nemotron_lora_adapters_match_baseline_and_active_head_only():
    apply_nemotron_h_patches()
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["out_proj", "in_proj", "q_proj", "v_proj"])
    ref_model = get_peft_model(_tiny_nemotron(), lora_cfg).train()
    packed_model = get_peft_model(_tiny_nemotron(), lora_cfg).train()
    packed_model.load_state_dict(ref_model.state_dict())

    input_ids, attention_mask, comp_mask, logits_to_keep = _ragged_batch(ref_model.config.vocab_size, 3)
    mask_float = comp_mask.float()

    ref_trainer = _stub_trainer(chunked=True)
    ref_trainer.model = ref_model
    ref_logps, _ = ref_trainer._chunked_completion_logps(ref_model, input_ids, attention_mask, logits_to_keep)
    (ref_logps * mask_float).sum().backward()

    packed_trainer = _stub_trainer(chunked=True)
    packed_trainer.model = packed_model
    head = packed_trainer._head_projector(packed_model)
    head_token_counts: list[int] = []
    real_logprobs = HeadProjector.logprobs

    def spy_logprobs(self, inputs, targets, temperature, compute_entropy):
        head_token_counts.append(inputs[0].shape[0])
        return real_logprobs(self, inputs, targets, temperature, compute_entropy)

    with patch.object(HeadProjector, "logprobs", spy_logprobs):
        packed_logps, _ = packed_trainer._packed_nemotron_logps(
            packed_model, input_ids, attention_mask, logits_to_keep, False, head
        )
    (packed_logps * mask_float).sum().backward()

    expected_active = sum(max(int(row.sum().item()), 1) for row in comp_mask)
    assert head_token_counts == [expected_active]
    assert expected_active < input_ids.shape[0] * logits_to_keep
    valid = comp_mask.bool()
    torch.testing.assert_close(packed_logps[valid], ref_logps[valid], atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_pack) in zip(ref_model.named_parameters(), packed_model.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_pack.grad is not None, name
            torch.testing.assert_close(p_pack.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=name)


@pytest.mark.parametrize("use_lora", [False, True], ids=["full_ft", "lora"])
@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_dynamic_gc_relaxation_full_and_partial_exact_grad_parity(use_lora: bool, use_reentrant: bool):
    """GC-relaxed forward+backward (both full and Mamba-first partial) matches GC-on gradients identically."""
    apply_nemotron_h_patches()
    lora_cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["out_proj", "in_proj", "q_proj", "v_proj"]
    )

    def build_model():
        base = _tiny_nemotron()
        m = get_peft_model(base, lora_cfg).train() if use_lora else base
        m.enable_input_require_grads()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        return m

    ref_model = build_model()
    full_relax_model = build_model()
    partial_relax_model = build_model()
    full_relax_model.load_state_dict(ref_model.state_dict())
    partial_relax_model.load_state_dict(ref_model.state_dict())

    input_ids, attention_mask, comp_mask, logits_to_keep = _ragged_batch(ref_model.config.vocab_size, 2)
    mask_float = comp_mask.float()

    # Baseline: GC ON on every layer.
    ref_trainer = _stub_trainer(chunked=True)
    ref_trainer.model = ref_model
    with env_pinned("HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX", "0"):
        ref_logps, _ = ref_trainer._packed_nemotron_logps(
            ref_model, input_ids, attention_mask, logits_to_keep, False, ref_trainer._head_projector(ref_model)
        )
    (ref_logps * mask_float).sum().backward()

    # Full relaxation: plenty of VRAM -> all layers relaxed.
    backbone_full = full_relax_model.base_model.model.model if use_lora else full_relax_model.model
    observed_full: list[bool] = []
    with maybe_relax_nemotron_checkpointing(
        full_relax_model,
        input_ids.numel(),
        mem_info_fn=lambda _d: (80 * 1024**3, 140 * 1024**3),
        reserve_bytes=16 * 1024**3,
    ):
        observed_full = [layer.gradient_checkpointing for layer in backbone_full.layers]
        full_trainer = _stub_trainer(chunked=True)
        full_trainer.model = full_relax_model
        full_logps, _ = full_trainer._packed_nemotron_logps(
            full_relax_model,
            input_ids,
            attention_mask,
            logits_to_keep,
            False,
            full_trainer._head_projector(full_relax_model),
        )
    assert observed_full == [False] * len(backbone_full.layers), "all layers should relax under 80 GiB free"
    assert all(layer.gradient_checkpointing for layer in backbone_full.layers), "flags must restore on exit"
    (full_logps * mask_float).sum().backward()

    # Partial relaxation: exact budget to relax Mamba layers only.
    backbone_part = partial_relax_model.base_model.model.model if use_lora else partial_relax_model.model
    mamba_budget = sum(
        estimate_nemotron_layer_activation_bytes(partial_relax_model.config, layer, input_ids.numel(), dtype_bytes=4)
        for layer in backbone_part.layers
        if layer.block_type == "linear_attention"
    )
    reserve = 1024
    with maybe_relax_nemotron_checkpointing(
        partial_relax_model,
        input_ids.numel(),
        mem_info_fn=lambda _d: (reserve + mamba_budget, 140 * 1024**3),
        reserve_bytes=reserve,
    ):
        for layer in backbone_part.layers:
            if layer.block_type == "linear_attention":
                assert layer.gradient_checkpointing is False
            else:
                assert layer.gradient_checkpointing is True
        part_trainer = _stub_trainer(chunked=True)
        part_trainer.model = partial_relax_model
        part_logps, _ = part_trainer._packed_nemotron_logps(
            partial_relax_model,
            input_ids,
            attention_mask,
            logits_to_keep,
            False,
            part_trainer._head_projector(partial_relax_model),
        )
    assert all(layer.gradient_checkpointing for layer in backbone_part.layers)
    (part_logps * mask_float).sum().backward()

    valid = comp_mask.bool()
    torch.testing.assert_close(full_logps[valid], ref_logps[valid], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(part_logps[valid], ref_logps[valid], atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_full), (_, p_part) in zip(
        ref_model.named_parameters(),
        full_relax_model.named_parameters(),
        partial_relax_model.named_parameters(),
        strict=True,
    ):
        if p_ref.requires_grad:
            assert p_ref.grad is not None and p_full.grad is not None and p_part.grad is not None, name
            torch.testing.assert_close(p_full.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=f"full:{name}")
            torch.testing.assert_close(p_part.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=f"part:{name}")


def test_gc_relaxation_safety_guards_and_exception_restore():
    apply_nemotron_h_patches()
    model = _tiny_nemotron()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    # Tight VRAM -> 0 layers relaxed.
    with maybe_relax_nemotron_checkpointing(
        model, 1024, mem_info_fn=lambda _d: (8 * 1024**3, 140 * 1024**3), reserve_bytes=16 * 1024**3
    ):
        assert all(layer.gradient_checkpointing for layer in model.model.layers)

    # Priority ordering check: Mamba (0) before MoE (1) before Attention (3).
    chosen = _plan_nemotron_checkpoint_relax_indices(
        free_bytes=1000 + 250,
        layer_costs=[(0, 3, 100), (1, 1, 100), (2, 0, 100), (3, 0, 100)],
        reserve_bytes=1000,
    )
    assert chosen == (2, 3)

    # Env knob off -> 0 layers relaxed.
    with (
        env_pinned("HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX", "0"),
        maybe_relax_nemotron_checkpointing(model, 16, mem_info_fn=lambda _d: (80 * 1024**3, 140 * 1024**3)),
    ):
        assert all(layer.gradient_checkpointing for layer in model.model.layers)

    # Active dropout -> 0 layers relaxed.
    model.model.layers[0].extra_drop = nn.Dropout(p=0.1)
    with maybe_relax_nemotron_checkpointing(model, 16, mem_info_fn=lambda _d: (80 * 1024**3, 140 * 1024**3)):
        assert all(layer.gradient_checkpointing for layer in model.model.layers)
    del model.model.layers[0].extra_drop

    # ep_size > 1 -> 0 layers relaxed.
    model.model.layers[0].ep_size = 8
    with maybe_relax_nemotron_checkpointing(model, 16, mem_info_fn=lambda _d: (80 * 1024**3, 140 * 1024**3)):
        assert all(layer.gradient_checkpointing for layer in model.model.layers)
    del model.model.layers[0].ep_size

    # Exception inside block restores all gradient_checkpointing flags.
    with pytest.raises(RuntimeError, match="boom"):
        with maybe_relax_nemotron_checkpointing(
            model, 16, mem_info_fn=lambda _d: (80 * 1024**3, 140 * 1024**3), reserve_bytes=1024
        ):
            assert not any(layer.gradient_checkpointing for layer in model.model.layers)
            raise RuntimeError("boom")
    assert all(layer.gradient_checkpointing for layer in model.model.layers)


def test_mamba_mixer_bypasses_accelerate_hooks_and_strips_varlen_kwargs():
    apply_nemotron_h_patches()
    model = _tiny_nemotron()
    mixer = next(m for m in model.modules() if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer))
    seen_kwargs: list[dict] = []
    real_conv = nemotron_modeling.causal_conv1d_fn

    def spy_conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return real_conv(hidden_states, weight, bias=bias, activation=activation, **kwargs)

    hidden = torch.randn(1, 10, model.config.hidden_size)
    seq_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    with patch.object(nemotron_modeling, "causal_conv1d_fn", side_effect=spy_conv):
        out_fast = mixer(hidden, seq_idx=seq_idx, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=6, max_length_k=6)
    assert len(seen_kwargs) == 1
    assert "seq_idx" in seen_kwargs[0]
    for key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"):
        assert key not in seen_kwargs[0]

    # When an accelerate _hf_hook IS present on conv1d, it must still fire both pre_forward and post_forward.
    events: list[str] = []
    mixer.conv1d._hf_hook = SimpleNamespace(
        pre_forward=lambda _m: events.append("pre"),
        post_forward=lambda _m, _o: events.append("post"),
    )
    try:
        out_hooked = mixer(hidden, seq_idx=seq_idx, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=6, max_length_k=6)
    finally:
        del mixer.conv1d._hf_hook
    assert events == ["pre", "post"]
    torch.testing.assert_close(out_fast, out_hooked, atol=0.0, rtol=0.0)


def test_varlen_flash_attention_prefers_hopper_fa3_and_falls_back_to_aten():
    calls: list[dict] = []

    def fake_fa3(q, k, v, **kwargs):
        calls.append({"shape": (q.shape, k.shape, v.shape), "kwargs": kwargs})
        return (v.clone(), torch.zeros(q.shape[0]))

    q = torch.randn(6, 4, 16, dtype=torch.bfloat16)
    k = torch.randn(6, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(6, 2, 12, dtype=torch.bfloat16)  # narrow v_head_dim tests pad + crop
    cu = torch.tensor([0, 2, 6], dtype=torch.int64)

    with (
        patch.object(vfa_mod, "supports_hopper_fa3_varlen", return_value=True),
        patch.object(
            vfa_mod,
            "_hopper_fa3_varlen_kernel",
            return_value=(fake_fa3, frozenset({"window_size", "deterministic"})),
        ),
        env_pinned("FLASH_ATTENTION_DETERMINISTIC", "1"),
    ):
        out = vfa_mod.varlen_flash_attention(q, k, v, cu, cu, 4, 4, scale=0.25, is_causal=True, sliding_window=8)
    assert out.shape == (6, 2, 12)
    assert len(calls) == 1
    assert calls[0]["shape"] == ((6, 4, 16), (6, 2, 16), (6, 2, 16))
    assert calls[0]["kwargs"]["cu_seqlens_q"].dtype == torch.int32
    assert calls[0]["kwargs"]["window_size"] == (7, 0)
    assert calls[0]["kwargs"]["deterministic"] is True
    assert calls[0]["kwargs"]["softmax_scale"] == 0.25
    assert calls[0]["kwargs"]["causal"] is True

    # Fallback to ATen FA2 when FA3 unavailable.
    aten_calls: list[tuple] = []
    with (
        patch.object(vfa_mod, "supports_hopper_fa3_varlen", return_value=False),
        patch.object(
            vfa_mod._ATenVarlenFlashAttention,
            "apply",
            side_effect=lambda *args: (aten_calls.append(args), args[2].clone())[1],
        ),
    ):
        out_fb = vfa_mod.varlen_flash_attention(q, k, v, cu, cu, 4, 4, scale=0.25, is_causal=True)
    assert out_fb.shape == (6, 2, 12)
    assert len(aten_calls) == 1


def test_adamw_bf16_sm90_multi_tensor_and_shared_overlap_defaults(monkeypatch):
    assert frozenset({(10, 0), (10, 3)}) == _MULTI_TENSOR_LAUNCH_CAPABILITIES
    _tensors_per_launch.cache_clear()
    try:
        for cap, expected in [((9, 0), 1), ((10, 0), _MAX_TENSORS_PER_LAUNCH), ((8, 0), 1)]:
            _tensors_per_launch.cache_clear()
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
            assert _tensors_per_launch(torch.device("cuda", 0)) == expected
    finally:
        _tensors_per_launch.cache_clear()

    tiny = nn.Linear(4, 4, dtype=torch.bfloat16)
    args = SimpleNamespace(
        optim="adamw_torch",
        learning_rate=1e-4,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.0,
    )
    cfg = SimpleNamespace(fp32_non_ep_params=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for cap, expected_width in [((9, 0), _MAX_TENSORS_PER_LAUNCH), ((10, 0), _MAX_TENSORS_PER_LAUNCH), ((8, 0), 1)]:
        _tensors_per_launch.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, c=cap: c)
        opt = build_optimizer(
            tiny,
            args,
            [],
            bf16_optimizer=True,
            config=cfg,
            has_ep_layers=False,
            get_optimizer_cls_and_kwargs=None,
        )
        assert isinstance(opt, AdamWBF16)
        assert opt._launch_width(torch.device("cuda", 0)) == expected_width
    _tensors_per_launch.cache_clear()

    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    assert _shared_overlap_active(1) is True
    assert _shared_overlap_active(8) is False
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    assert _shared_overlap_active(1) is False
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert _shared_overlap_active(1) is True
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    with env_pinned("HALO_EP_SHARED_OVERLAP", "0"):
        assert _shared_overlap_active(1) is False
    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        assert _shared_overlap_active(8) is True


def test_offline_grpo_zero_sync_host_row_spans_and_batch_digest_invariance():
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    features = [
        {
            "prompt_input_ids": [10, 11, 12],
            "completion_input_ids": [20, 21],
            "group_id": 0,
            "group_size": 2,
            "advantage": 1.0,
        },
        {
            "prompt_input_ids": [13, 14, 15, 16, 17],
            "completion_input_ids": [22, 23, 24, 25],
            "group_id": 0,
            "group_size": 2,
            "advantage": -1.0,
        },
    ]
    batch = collator(features)
    expected_keys = {
        "prompt_input_ids",
        "prompt_attention_mask",
        "completion_input_ids",
        "completion_attention_mask",
        "group_id",
        "group_size",
        "advantage",
    }
    assert set(batch.keys()) == expected_keys
    snap = {k: v.clone() for k, v in batch.items()}

    trainer = _stub_trainer(chunked=True)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.model = _tiny_nemotron()
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 64
    trainer.min_log_prob = None
    trainer._sign_metrics = {
        "train": SimpleNamespace(moments=lambda *a, **k: None),
        "eval": SimpleNamespace(moments=lambda *a, **k: None),
    }

    with patch.object(OfflineGRPOTrainer.__mro__[-2], "_prepare_inputs", lambda self, x: x):
        prepared = trainer._prepare_inputs(batch)
    assert set(prepared.keys()) == expected_keys
    for k, v in snap.items():
        assert torch.equal(prepared[k], v), k
    assert trainer._prepared_host_row_spans is not None

    with patch.object(scoring_mod, "dense_row_spans", side_effect=AssertionError("should not D2H sync row spans")):
        loss = trainer._compute_loss_inner(trainer.model, prepared)
    assert torch.isfinite(loss)


def test_nemotron_rms_norm_fused_and_varlen_guard_fail_loud():
    norm = nemotron_modeling.NemotronHRMSNorm(64, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.25)
    x_ref = torch.randn(2, 13, 64, dtype=torch.bfloat16)
    ref = UPSTREAM_RMS_NORM_FORWARD(norm, x_ref)
    fast = F.rms_norm(x_ref, (x_ref.shape[-1],), norm.weight, norm.variance_epsilon)
    torch.testing.assert_close(fast, ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(_nemotron_rms_norm_forward(norm, x_ref), ref, atol=0.0, rtol=0.0)

    cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "attention_dropout": 0.1})
    cfg._attn_implementation = "sdpa"
    with patch.object(nemotron_h_mod, "supports_varlen_flash_attention", return_value=True):
        assert (
            _supports_nemotron_varlen_attn(
                cfg,
                training=True,
                attention_dropout=cfg.attention_dropout,
                is_cuda=True,
                dtype=torch.bfloat16,
                head_dim=16,
                attention_mask=None,
                cache=None,
            )
            is False
        )
    attn_mod = nemotron_modeling.NemotronHAttention(cfg, layer_idx=0)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    tok = nemotron_h_mod._skip_nemotron_masks.set(True)
    try:
        with pytest.raises(RuntimeError, match="refusing unmasked upstream fallback"):
            _nemotron_attention_forward(
                attn_mod,
                torch.randn(1, 8, cfg.hidden_size),
                attention_mask=None,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=4,
                max_length_k=4,
            )
    finally:
        nemotron_h_mod._skip_nemotron_masks.reset(tok)


def test_prepare_seq_idx_bounds_and_non_monotonic_document_isolation():
    """_prepare_seq_idx must reject negative or int32-overflowing document indices and canonicalize non-monotonic
    contiguous runs (e.g. [0, 1, 0], [2, 1, 0]) so Mamba-2 state never leaks across a middle document."""
    cpu = torch.device("cpu")

    # Negative and int32-overflowing indices fail loud with ValueError.
    with pytest.raises(ValueError, match="must lie in"):
        mcs_mod._prepare_seq_idx(torch.tensor([[-1, 0, 1]], dtype=torch.int32), 1, 3, cpu)
    with pytest.raises(ValueError, match="must lie in"):
        mcs_mod._prepare_seq_idx(torch.tensor([[0, 1 << 32]], dtype=torch.int64), 1, 2, cpu)

    # Non-monotonic [0, 0, 1, 1, 0, 0] and decreasing [5, 5, 2, 2, 1] canonicalize to strictly monotonic runs.
    s_non_mono, stride_b, has_seq = mcs_mod._prepare_seq_idx(
        torch.tensor([[0, 0, 1, 1, 0, 0]], dtype=torch.int32), 1, 6, cpu
    )
    assert has_seq is True and stride_b == 6
    assert s_non_mono.tolist() == [[0, 0, 1, 1, 2, 2]]

    s_dec, _, _ = mcs_mod._prepare_seq_idx(torch.tensor([[5, 5, 2, 2, 1]], dtype=torch.int64), 1, 5, cpu)
    assert s_dec.tolist() == [[0, 0, 1, 1, 2]]

    # Full forward + all-7-gradient isolation check on a single 16-token chunk holding non-monotonic [0, 1, 0]
    # (lengths 5, 4, 7 inside chunk_size=16) vs running each of the 3 segments completely alone!
    torch.manual_seed(_SEED + 99)
    lengths = (5, 4, 7)
    T = sum(lengths)
    H, G, P, N = 4, 2, 8, 8
    u = torch.randn(1, T, H, P, dtype=torch.float32)
    dt_in = torch.randn(1, T, H, dtype=torch.float32) - 2.0
    A = -0.2 * torch.arange(1, H + 1, dtype=torch.float32)
    B_in = torch.randn(1, T, G, N, dtype=torch.float32)
    C_in = torch.randn(1, T, G, N, dtype=torch.float32)
    D = torch.linspace(0.25, 1.25, H, dtype=torch.float32)
    dt_bias = torch.linspace(-0.5, 0.5, H, dtype=torch.float32)
    dout = torch.randn(1, T, H, P, dtype=torch.float32)

    raw_non_mono = torch.tensor([[0] * 5 + [1] * 4 + [0] * 7], dtype=torch.int32)
    canon_seq_idx, _, _ = mcs_mod._prepare_seq_idx(raw_non_mono, 1, T, cpu)
    assert canon_seq_idx.tolist() == [[0] * 5 + [1] * 4 + [2] * 7]

    out_packed, grads_packed = _tiled_seq_idx_mamba_forward_backward(
        u, dt_in, A, B_in, C_in, D, dt_bias, canon_seq_idx, dout, chunk_size=16, block_sub=8
    )

    out_parts, du_parts, ddt_parts, dB_parts, dC_parts = [], [], [], [], []
    dA_tot = torch.zeros_like(A)
    dD_tot = torch.zeros_like(D)
    dbias_tot = torch.zeros_like(dt_bias)
    for _, s_i, e_i in _spans_of(lengths):
        u_i = u[:, s_i:e_i].detach().clone().requires_grad_(True)
        dt_i = dt_in[:, s_i:e_i].detach().clone().requires_grad_(True)
        A_i = A.detach().clone().requires_grad_(True)
        B_i = B_in[:, s_i:e_i].detach().clone().requires_grad_(True)
        C_i = C_in[:, s_i:e_i].detach().clone().requires_grad_(True)
        D_i = D.detach().clone().requires_grad_(True)
        bias_i = dt_bias.detach().clone().requires_grad_(True)
        y_i = UPSTREAM_MAMBA2_CHUNK_SCAN(
            u_i, dt_i, A_i, B_i, C_i, 16, D_i, bias_i, None, True, (0.0, float("inf")), False
        )
        g_i = torch.autograd.grad((y_i * dout[:, s_i:e_i]).sum(), (u_i, dt_i, A_i, B_i, C_i, D_i, bias_i))
        out_parts.append(y_i.detach())
        du_parts.append(g_i[0])
        ddt_parts.append(g_i[1])
        dA_tot += g_i[2]
        dB_parts.append(g_i[3])
        dC_parts.append(g_i[4])
        dD_tot += g_i[5]
        dbias_tot += g_i[6]

    torch.testing.assert_close(out_packed, torch.cat(out_parts, dim=1), atol=1e-5, rtol=1e-5)
    ref_grads = dict(
        zip(
            ("u", "dt", "A", "B", "C", "D", "dt_bias"),
            (
                torch.cat(du_parts, dim=1),
                torch.cat(ddt_parts, dim=1),
                dA_tot,
                torch.cat(dB_parts, dim=1),
                torch.cat(dC_parts, dim=1),
                dD_tot,
                dbias_tot,
            ),
            strict=True,
        )
    )
    for name, want in ref_grads.items():
        torch.testing.assert_close(grads_packed[name], want, atol=1e-5, rtol=1e-5, msg=name)


def test_nemotron_not_varlen_preserves_packed_masks_and_warmup_keys_chunk_size():
    """When cu_seq_lens is absent (not varlen), _nemotron_model_forward must NEVER set _skip_nemotron_masks=True,
    so packed position_ids build a 4D causal mask and prevent cross-document attention leakage."""
    apply_nemotron_h_patches()
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = "sdpa"
    model = NemotronHForCausalLM(cfg).eval()

    observed_skip_flags: list[bool] = []
    orig_create_causal = nemotron_h_mod.UPSTREAM_CREATE_CAUSAL_MASK

    def spy_create_causal(*args, **kwargs):
        observed_skip_flags.append(nemotron_h_mod._skip_nemotron_masks.get())
        return orig_create_causal(*args, **kwargs)

    toks_a = torch.tensor([[3, 7, 11, 5]], dtype=torch.long)
    toks_b = torch.tensor([[9, 4, 13]], dtype=torch.long)
    packed_ids = torch.cat([toks_a, toks_b], dim=1)
    packed_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2]], dtype=torch.long)
    packed_seq_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.int32)

    with (
        patch.object(
            nemotron_modeling, "create_causal_mask", nemotron_h_mod._wrap_nemotron_mask_fn(spy_create_causal)
        ),
        patch.object(nemotron_h_mod, "supports_varlen_flash_attention", return_value=True),
        torch.no_grad(),
    ):
        out_packed = model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            seq_idx=packed_seq_idx,
            attention_mask=None,
            use_cache=False,
        ).logits
        out_b_alone = model(input_ids=toks_b, attention_mask=None, use_cache=False).logits

    assert observed_skip_flags and all(flag is False for flag in observed_skip_flags)
    torch.testing.assert_close(out_packed[:, 4:], out_b_alone, atol=1e-4, rtol=1e-4)

    # Verify warm_mamba_chunk_scan_kernels keys separately on chunk_size=64, 128, 256 and dt_softplus=True/False.
    saved_keys = set(mcs_mod._warmed_keys)
    mcs_mod._warmed_keys.clear()
    seen_calls: list[tuple[int, int, bool, bool]] = []

    def fake_scan(
        hidden,
        dt,
        A,
        B,
        C,
        chunk_size,
        D,
        dt_bias,
        init,
        softplus,
        dt_limit,
        seq_idx=None,
        return_final_states=True,
    ):
        seen_calls.append((int(chunk_size), int(hidden.shape[1]), bool(softplus), seq_idx is not None))
        out = (
            hidden.float()
            + dt.float().unsqueeze(-1) * 0.0
            + A.view(1, 1, -1, 1) * 0.0
            + D.view(1, 1, -1, 1) * 0.0
            + dt_bias.view(1, 1, -1, 1) * 0.0
            + B.float().mean() * 0.0
            + C.float().mean() * 0.0
        )
        final_st = torch.zeros(1, hidden.shape[2], hidden.shape[3], B.shape[3]) if return_final_states else None
        return out, final_st

    try:
        with patch.object(mcs_mod, "mamba_grouped_chunk_scan", side_effect=fake_scan):
            for cs in (64, 128, 256):
                mcs_mod.warm_mamba_chunk_scan_kernels(
                    torch.device("cpu"), heads=16, head_dim=64, state_size=128, groups=8, chunk_size=cs
                )
        warmed_chunk_sizes = {c[0] for c in seen_calls}
        warmed_softplus = {c[2] for c in seen_calls}
        assert warmed_chunk_sizes == {64, 128, 256}
        assert warmed_softplus == {True, False}
    finally:
        mcs_mod._warmed_keys.clear()
        mcs_mod._warmed_keys.update(saved_keys)


@pytest.mark.parametrize("gc_mode", ["off", "reentrant", "non_reentrant"])
def test_frozen_prefix_no_grad_cutoff_exact_lora_and_full_ft_grad_parity(gc_mode: str):
    """Frozen prefix layers (0..3) executed under torch.no_grad() in _fast_nemotron_backbone_forward must yield
    identical outputs and LoRA gradients (with non-zero lora_B) to full upstream autograd across all GC modes,
    and unfreezing embed_tokens must disable prefix pruning."""
    apply_nemotron_h_patches()
    deep_cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 8,
            "layers_block_type": ["mamba", "moe", "mamba", "attention", "moe", "mamba", "moe", "attention"],
            "tie_word_embeddings": False,
        }
    )
    deep_cfg._attn_implementation = "sdpa"
    # Target only layers 4..7 so layers 0..3 form a genuine 4-layer frozen prefix.
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "in_proj", "out_proj"],
        layers_to_transform=[4, 5, 6, 7],
    )

    def make_peft():
        torch.manual_seed(_SEED + 313)
        base = NemotronHForCausalLM(deep_cfg).float().train()
        peft_m = get_peft_model(base, lora_cfg).train()
        with torch.no_grad():
            for name, param in peft_m.named_parameters():
                if "lora_B" in name:
                    param.normal_(0.0, 0.05)
        if gc_mode != "off":
            peft_m.enable_input_require_grads()
            peft_m.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": gc_mode == "reentrant"}
            )
        return peft_m

    fast_model = make_peft()
    ref_model = make_peft()
    ref_model.load_state_dict(fast_model.state_dict())

    backbone_fast = fast_model.base_model.model.model
    observed_grad_enabled: list[tuple[int, bool]] = []
    real_run_block = nemotron_h_mod._run_nemotron_block

    def spy_run_block(block, hidden_states, **kw):
        idx = next(i for i, lyr in enumerate(backbone_fast.layers) if lyr is block)
        observed_grad_enabled.append((idx, torch.is_grad_enabled()))
        return real_run_block(block, hidden_states, **kw)

    input_ids = torch.randint(4, deep_cfg.vocab_size, (2, 11))
    grad_out = torch.randn(2, 11, deep_cfg.hidden_size)

    with patch.object(nemotron_h_mod, "_run_nemotron_block", side_effect=spy_run_block):
        out_fast = backbone_fast(input_ids=input_ids, attention_mask=None, use_cache=False).last_hidden_state
    assert observed_grad_enabled == [
        (0, False),
        (1, False),
        (2, False),
        (3, False),
        (4, False),
        (5, True),
        (6, True),
        (7, True),
    ]
    (out_fast * grad_out).sum().backward()

    backbone_ref = ref_model.base_model.model.model
    out_ref = nemotron_h_mod.UPSTREAM_MODEL_FORWARD(
        backbone_ref, input_ids=input_ids, attention_mask=None, use_cache=False
    ).last_hidden_state
    (out_ref * grad_out).sum().backward()

    torch.testing.assert_close(out_fast, out_ref, atol=1e-6, rtol=1e-6)
    checked = 0
    for (name, p_ref), (_, p_fast) in zip(ref_model.named_parameters(), fast_model.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_ref.grad is not None and p_fast.grad is not None, name
            assert p_ref.grad.abs().max().item() > 0.0, f"expected non-zero grad on {name}"
            torch.testing.assert_close(p_fast.grad, p_ref.grad, atol=1e-5, rtol=1e-5, msg=name)
            checked += 1
        else:
            assert p_fast.grad is None, name
    assert checked >= 8

    # Unfreezing embeddings.weight must immediately disable prefix pruning so all layers run with grad enabled.
    backbone_fast.embeddings.weight.requires_grad_(True)
    observed_grad_enabled.clear()
    fast_model.zero_grad(set_to_none=True)
    with patch.object(nemotron_h_mod, "_run_nemotron_block", side_effect=spy_run_block):
        out_unfrozen = backbone_fast(input_ids=input_ids, attention_mask=None, use_cache=False).last_hidden_state
    assert observed_grad_enabled == [(i, True) for i in range(8)]
    (out_unfrozen * grad_out).sum().backward()
    assert backbone_fast.embeddings.weight.grad is not None
    assert backbone_fast.embeddings.weight.grad.abs().max().item() > 0.0


def test_fast_linear_or_lora_parity_across_adapter_states():
    """_fast_linear_or_lora must match stock LoraLinear.__call__ across active, disabled, merged, and dropout>0."""
    torch.manual_seed(_SEED + 505)

    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 24, bias=True)

        def forward(self, x):
            return self.proj(x)

    peft_m = get_peft_model(_Toy().to(torch.bfloat16), LoraConfig(r=4, lora_alpha=12, target_modules=["proj"])).train()
    lora_layer = peft_m.base_model.model.proj
    with torch.no_grad():
        lora_layer.lora_B["default"].weight.normal_(0.0, 0.1)

    x1 = torch.randn(3, 7, 16, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(3, 7, 24, dtype=torch.bfloat16)

    y_ref = lora_layer(x1)
    (y_ref.float() * dy.float()).sum().backward()
    grad_a_ref = lora_layer.lora_A["default"].weight.grad.clone()
    grad_b_ref = lora_layer.lora_B["default"].weight.grad.clone()
    peft_m.zero_grad(set_to_none=True)

    y_fast = nemotron_h_mod._fast_linear_or_lora(lora_layer, x2)
    (y_fast.float() * dy.float()).sum().backward()

    torch.testing.assert_close(y_fast, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x2.grad, x1.grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(lora_layer.lora_A["default"].weight.grad, grad_a_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(lora_layer.lora_B["default"].weight.grad, grad_b_ref, atol=0.0, rtol=0.0)

    # Disabled adapters must return pure base linear output.
    with peft_m.disable_adapter(), torch.no_grad():
        torch.testing.assert_close(
            nemotron_h_mod._fast_linear_or_lora(lora_layer, x1.detach()),
            lora_layer(x1.detach()),
            atol=0.0,
            rtol=0.0,
        )

    # Merged adapter must also return exact merged base output without double-counting LoRA.
    lora_layer.merge()
    try:
        with torch.no_grad():
            torch.testing.assert_close(
                nemotron_h_mod._fast_linear_or_lora(lora_layer, x1.detach()),
                lora_layer(x1.detach()),
                atol=0.0,
                rtol=0.0,
            )
    finally:
        lora_layer.unmerge()


@pytest.mark.parametrize("norm_topk", [True, False])
@pytest.mark.parametrize("with_bias", [False, True])
def test_route_tokens_to_experts_n_group1_detached_topk_exact_grad_parity(norm_topk: bool, with_bias: bool):
    """Detached top-k + [T, k] gather-sigmoid in EPGroupLimitedMoELayerBase.route_tokens_to_experts must match
    full-[T, E]-sigmoid _group_limited_topk to 0.0 bitwise in both forward and router_logits.grad."""
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    layer.num_experts = 32
    layer.top_k = 6
    layer.n_group = 1
    layer.topk_group = 1
    layer.norm_topk_prob = norm_topk
    layer.routed_scaling_factor = 2.5
    layer.gate = nn.Module()
    bias_vals = torch.linspace(-0.2, 0.2, 32) if with_bias else torch.zeros(32)
    layer.gate.e_score_correction_bias = nn.Parameter(bias_vals, requires_grad=False)
    layer._forced_topk_indices = None
    layer.balancing_bias = None

    torch.manual_seed(_SEED + 707)
    logits_fast = torch.randn(19, 32, dtype=torch.float32, requires_grad=True)
    logits_ref = logits_fast.detach().clone().requires_grad_(True)
    upstream_w = torch.randn(19, 6, dtype=torch.float32)

    idx_fast, w_fast = layer.route_tokens_to_experts(logits_fast)
    (w_fast * upstream_w).sum().backward()

    scores_ref = layer._routing_scores(logits_ref)
    idx_ref, w_ref = layer._group_limited_topk(layer._selection_scores(scores_ref), scores_ref)
    (w_ref * upstream_w).sum().backward()

    assert torch.equal(idx_fast, idx_ref)
    torch.testing.assert_close(w_fast, w_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(logits_fast.grad, logits_ref.grad, atol=0.0, rtol=0.0)


def test_host_span_collator_and_stashed_batch_digest_invariance():
    """_HostSpanOfflineGRPOCollator + _get_num_items_in_batch must strip _host_row_spans BEFORE recording.py sees
    the batch (preserving exact batch_digest & layout_digest) while preventing dense_row_spans D2H syncs."""
    stubbed_clearml = False
    if importlib.util.find_spec("clearml") is None and "clearml" not in sys.modules:
        sys.modules["clearml"] = SimpleNamespace(Task=object)
        stubbed_clearml = True
    try:
        rec_mod = importlib.import_module("scripts.benchmarks.reference.recording")
        batch_digest, layout_digest = rec_mod.batch_digest, rec_mod.layout_digest
    finally:
        if stubbed_clearml:
            sys.modules.pop("clearml", None)

    features = [
        {
            "prompt_input_ids": [10, 11, 12],
            "completion_input_ids": [20, 21],
            "group_id": 0,
            "group_size": 2,
            "advantage": 1.0,
        },
        {
            "prompt_input_ids": [13, 14, 15, 16, 17],
            "completion_input_ids": [22, 23, 24, 25],
            "group_id": 0,
            "group_size": 2,
            "advantage": -1.0,
        },
    ]
    base_batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
    host_batch = _HostSpanOfflineGRPOCollator(pad_token_id=0)(features)
    assert _HOST_ROW_SPANS_KEY in host_batch

    trainer = _stub_trainer(chunked=True)
    trainer.parallelism_config = SimpleNamespace(
        is_cp_mode=False, is_pp_mode=False, is_tp_mode=False, is_expert_tp_mode=False
    )
    trainer.model = _tiny_nemotron()
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 64
    trainer.min_log_prob = None
    trainer._replica_mean_across_ranks = lambda x: x
    trainer._sign_metrics = {
        "train": SimpleNamespace(moments=lambda *a, **k: None),
        "eval": SimpleNamespace(moments=lambda *a, **k: None),
    }

    # Step 1: Trainer.get_batch_samples calls _get_num_items_in_batch BEFORE recording.py's training_step.
    norm = trainer._get_num_items_in_batch([host_batch], torch.device("cpu"))
    assert _HOST_ROW_SPANS_KEY not in host_batch
    assert set(host_batch.keys()) == set(base_batch.keys())
    assert batch_digest(host_batch) == batch_digest(base_batch)
    assert layout_digest(host_batch) == layout_digest(base_batch)

    # Step 2: _prepare_inputs recovers the stashed host spans by batch id even when tensors were already moved.
    with patch.object(OfflineGRPOTrainer.__mro__[-2], "_prepare_inputs", lambda self, x: x):
        prepared = trainer._prepare_inputs(host_batch)
    assert trainer._prepared_host_row_spans is not None

    # Step 3: _compute_loss_inner consumes cached spans with zero dense_row_spans sync calls.
    with patch.object(scoring_mod, "dense_row_spans", side_effect=AssertionError("unexpected D2H sync")):
        loss = trainer._compute_loss_inner(trainer.model, prepared, normalizer=norm)
    assert torch.isfinite(loss)

    # Also test direct _prepare_inputs path (prediction_step / _score_reference_batches without _get_num_items_in_batch).
    eval_batch = _HostSpanOfflineGRPOCollator(pad_token_id=0)(features)
    with patch.object(OfflineGRPOTrainer.__mro__[-2], "_prepare_inputs", lambda self, x: x):
        eval_prepared = trainer._prepare_inputs(eval_batch)
    assert _HOST_ROW_SPANS_KEY not in eval_prepared
    with patch.object(scoring_mod, "dense_row_spans", side_effect=AssertionError("unexpected D2H sync")):
        eval_loss = trainer._compute_loss_inner(trainer.model, eval_prepared)
    assert torch.isfinite(eval_loss)


def test_build_packed_rows_canonical_seq_idx_and_gated_rms_norm_out_dtype():
    """build_packed_rows must mark canonical seq_idx so _prepare_seq_idx skips amin/amax scans, match
    packed_row_segment_kwargs on single-doc and multi-doc inputs, and gated_group_rms_norm must validate out_dtype."""
    ids_multi = torch.arange(20, dtype=torch.long).view(2, 10)
    packed_multi = build_packed_rows(
        ids_multi, [(2, 7), (0, 6)], [2, 3], SegmentMarkers(seq_idx=True, cu_seq_lens=True)
    )
    ref_kwargs = packed_row_segment_kwargs(packed_multi.position_ids, SegmentMarkers(seq_idx=True, cu_seq_lens=True))
    assert set(packed_multi.kwargs.keys()) == set(ref_kwargs.keys())
    for key, val in ref_kwargs.items():
        if torch.is_tensor(val):
            assert torch.equal(packed_multi.kwargs[key], val), key
            assert packed_multi.kwargs[key].dtype == val.dtype
        else:
            assert packed_multi.kwargs[key] == val

    # Canonical seq_idx must bypass amin/amax inside _prepare_seq_idx.
    seq_marked = packed_multi.kwargs["seq_idx"]
    with patch.object(torch.Tensor, "amin", side_effect=AssertionError("canonical seq_idx should skip amin")):
        s_out, stride_b, has_seq = mcs_mod._prepare_seq_idx(seq_marked, 1, seq_marked.size(1), torch.device("cpu"))
    assert s_out is seq_marked and stride_b == seq_marked.size(1) and has_seq is True

    # Single-doc row must emit empty marker kwargs.
    packed_single = build_packed_rows(ids_multi[:1], [(1, 8)], [3], SegmentMarkers(seq_idx=True, cu_seq_lens=True))
    assert packed_single.kwargs == {}

    # gated_group_rms_norm out_dtype validation raises ValueError on non-floating out_dtype.
    with pytest.raises(ValueError, match="must be a floating-point dtype"):
        gated_group_rms_norm(
            torch.randn(2, 8),
            torch.randn(2, 8),
            torch.ones(8),
            group_size=4,
            eps=1e-5,
            out_dtype=torch.int32,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
