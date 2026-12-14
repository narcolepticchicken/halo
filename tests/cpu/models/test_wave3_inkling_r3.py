"""CPU parity tests for Inkling 2 Wave-3 R3 frozen softcap head CE, attention ops, and last-query bounds."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.inkling2_attention_ops import (
    fused_l2_clip,
    fused_l2_clip_eager,
    fused_sigmoid_gate_mul,
    fused_sink_scale_and_transpose,
)
from halo.kernels.inkling2_head_ce import DEFAULT_HEAD_CHUNK_ROWS, inkling2_frozen_head_ce_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.relative_logit_attention import compute_last_queries
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.head_transform import HeadTransform
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def test_inkling2_frozen_head_ce_matches_eager_and_handles_empty() -> None:
    torch.manual_seed(7)
    vocab_full = 256
    unpadded = 211
    hidden_dim = 48
    head = nn.Linear(hidden_dim, vocab_full, bias=False, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    transform = HeadTransform(softcap=30.0, vocab_size=unpadded)

    # Empty batch guard
    h_empty = torch.empty((0, hidden_dim), dtype=torch.bfloat16, requires_grad=True)
    t_empty = torch.empty((0,), dtype=torch.long)
    loss_e, preds_e = inkling2_frozen_head_ce_sum(head, transform, h_empty, t_empty, return_preds=True)
    assert loss_e.item() == 0.0 and preds_e is not None and preds_e.numel() == 0
    (g_empty,) = torch.autograd.grad(loss_e, (h_empty,))
    assert g_empty.shape == h_empty.shape

    for rows, chunk_rows, return_preds in ((1, 4, True), (17, 5, False), (33, DEFAULT_HEAD_CHUNK_ROWS, True)):
        h = torch.randn((rows, hidden_dim), dtype=torch.bfloat16, requires_grad=True)
        targets = torch.randint(0, unpadded, (rows,), dtype=torch.long)
        targets[::4] = LABEL_IGNORE_INDEX
        h_ref = h.detach().clone().requires_grad_(True)

        logits_ref = transform.project(head, h_ref).float()
        loss_ref = F.cross_entropy(logits_ref, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
        loss_got, preds_got = inkling2_frozen_head_ce_sum(
            head, transform, h, targets, return_preds=return_preds, chunk_rows=chunk_rows
        )
        torch.testing.assert_close(loss_got, loss_ref, rtol=1e-4, atol=1e-3)
        if return_preds:
            assert preds_got is not None
            valid = targets >= 0
            torch.testing.assert_close(preds_got[valid], logits_ref.argmax(dim=-1)[valid])
            assert torch.all(preds_got[~valid] == -1)
        else:
            assert preds_got is None

        (gh_got,) = torch.autograd.grad(loss_got * 0.25, (h,))
        (gh_ref,) = torch.autograd.grad(loss_ref * 0.25, (h_ref,))
        torch.testing.assert_close(gh_got, gh_ref, rtol=2e-2, atol=2e-2)


def test_inkling2_attention_ops_cpu_parity() -> None:
    torch.manual_seed(13)
    # L2Clip / ScaledL2Clip / LogScaledL2Clip
    for has_scale, has_log in ((False, False), (True, False), (True, True)):
        b, s, h, d = 2, 11, 6, 16
        x = torch.randn((b, s, h, d), dtype=torch.bfloat16) * 4.0
        x[0, 0, 0] = 0.0  # ensure norm == 0 path stays finite
        x.requires_grad_(True)
        sc = torch.randn((h, d), dtype=torch.bfloat16, requires_grad=has_scale) if has_scale else None
        pos = torch.cat([torch.arange(6), torch.arange(s - 6)]).unsqueeze(0) + (9000 if has_log else 0)
        got = fused_l2_clip(
            x, sc, 8.0, position_ids=pos if has_log else None, log_alpha=0.1 if has_log else None, log_floor=8192.0 if has_log else None
        )
        ref = fused_l2_clip_eager(
            x, sc, 8.0, position_ids=pos if has_log else None, log_alpha=0.1 if has_log else None, log_floor=8192.0 if has_log else None
        )
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    # Sigmoid gate + sink scale & transpose
    a = torch.randn((2, 9, 48), dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn((2, 9, 48), dtype=torch.bfloat16, requires_grad=True)
    torch.testing.assert_close(
        fused_sigmoid_gate_mul(a, g), (a.float() * torch.sigmoid(g.float())).to(a.dtype), rtol=0, atol=0
    )

    out_bhqd = torch.randn((2, 6, 7, 16), dtype=torch.bfloat16, requires_grad=True)
    lse = torch.randn((2, 6, 7), dtype=torch.float32, requires_grad=True)
    lse.data[0, 0, 0] = float("-inf")
    sinks_bqh = torch.randn((2, 7, 6), dtype=torch.bfloat16, requires_grad=True)
    sinks_4d = sinks_bqh.transpose(1, 2).unsqueeze(-1)
    y_got = fused_sink_scale_and_transpose(out_bhqd, lse, sinks_4d)
    share = torch.sigmoid(lse - sinks_4d.squeeze(-1).float())
    y_ref = (out_bhqd * share.unsqueeze(-1)).to(out_bhqd.dtype).transpose(1, 2).contiguous()
    torch.testing.assert_close(y_got, y_ref, rtol=0, atol=0)


def test_compute_last_queries_packed_docs() -> None:
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]], dtype=torch.long)
    last = compute_last_queries(pos, 1, 8)
    assert last.tolist() == [[2, 2, 2, 4, 4, 7, 7, 7]]

    pos_dup = torch.tensor([[0, 0]], dtype=torch.long)
    assert compute_last_queries(pos_dup, 2, 2).tolist() == [[0, 1], [0, 1]]
    assert compute_last_queries(pos_dup[:, :0], 1, 0).shape == (1, 0)


def test_inkling2_loop_tiny_patched_forward_backward_parity(monkeypatch) -> None:
    apply_inkling2_patches()
    torch.manual_seed(42)
    m = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    ids = torch.randint(1, m.config.vocab_size, (1, 13))
    labels = ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    pos = torch.cat([torch.arange(6), torch.arange(7)]).unsqueeze(0)

    out_patched = m(input_ids=ids, labels=labels, position_ids=pos, skip_logits=True, use_cache=False)
    grads_patched = torch.autograd.grad(out_patched.loss, [p for p in m.parameters() if p.requires_grad])

    monkeypatch.setenv("HALO_INKLING_FUSED_HEAD_CE", "0")
    monkeypatch.setenv("HALO_INKLING_FUSED_L2_CLIP", "0")
    monkeypatch.setenv("HALO_INKLING_FUSED_GATE_PROJ", "0")
    monkeypatch.setenv("HALO_INKLING_FUSED_SINK_SCALE", "0")
    out_ref = m(input_ids=ids, labels=labels, position_ids=pos, skip_logits=False, use_cache=False)
    grads_ref = torch.autograd.grad(out_ref.loss, [p for p in m.parameters() if p.requires_grad])

    torch.testing.assert_close(out_patched.loss, out_ref.loss, rtol=1e-4, atol=1e-4)
    for g1, g2 in zip(grads_patched, grads_ref, strict=True):
        torch.testing.assert_close(g1, g2, rtol=1e-3, atol=1e-3)
