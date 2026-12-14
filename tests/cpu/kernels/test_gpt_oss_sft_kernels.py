"""GPT-OSS active-token projection and expert tiles against PyTorch, including the Triton programs on CPU."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

from halo.kernels import linear_cross_entropy as lce
from halo.kernels.moe_segmented_bias import fused_gptoss_biased_glu, moe_segmented_bias_add
from tests.common.repo import probe_findings


@pytest.mark.parametrize("retain", [True, False])
@pytest.mark.parametrize("rows", [0, 257])
def test_projection_storage_and_directional_derivative(monkeypatch, retain, rows):
    monkeypatch.setattr(lce, "_VOCAB_STRIPE_SIZE", 16)
    monkeypatch.setattr(lce, "_RETAIN_LOGITS_MAX_BYTES", 1 << 20 if retain else 0)
    rng = torch.Generator().manual_seed(42)
    inputs = [torch.randn(shape, generator=rng, requires_grad=True) for shape in [(rows, 8), (37, 8), (37,)]]
    directions = [torch.randn(p.shape, generator=rng) for p in inputs]
    targets = torch.randint(37, (rows,), generator=rng)
    targets[::5] = -100
    expected = F.cross_entropy(F.linear(*inputs), targets, reduction="sum")
    grads = torch.autograd.grad(expected, inputs)
    derivative = sum((g * v).sum() for g, v in zip(grads, directions, strict=True))
    with forward_ad.dual_level(), patch.object(lce, "_project_stripe", wraps=lce._project_stripe) as project:
        x, w, b = [forward_ad.make_dual(p, v) for p, v in zip(inputs, directions, strict=True)]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            dual, _ = lce.linear_cross_entropy_sum(x, w, targets, b, return_preds=True)
        loss, tangent = forward_ad.unpack_dual(dual)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(tangent, derivative, atol=2e-4, rtol=1e-5)
        widths = [call.args[1].size(0) for call in project.call_args_list]
        assert widths == ([] if not rows else [37] if retain else [16, 16, 5])
    torch.testing.assert_close(torch.autograd.grad(loss, inputs), grads, atol=1e-5, rtol=1e-5)


def test_mixed_head_casts_only_a_stripe_and_reuses_row_capacity(monkeypatch):
    monkeypatch.setattr(lce, "_VOCAB_STRIPE_SIZE", 16)
    rng = torch.Generator().manual_seed(34)
    w = torch.randn(35, 8, generator=rng, requires_grad=True)
    capacities = []
    for rows in (257, 300):
        x = torch.randn(rows, 8, generator=rng, dtype=torch.bfloat16, requires_grad=True)
        targets = torch.randint(w.size(0), (rows,), generator=rng)
        with patch.object(lce, "_project_stripe", wraps=lce._project_stripe) as project:
            loss, _ = lce.linear_cross_entropy_sum(x, w, targets)
        assert [call.args[1].size(0) for call in project.call_args_list] == [16, 16, 3]
        logits = loss.grad_fn.saved_tensors[-1]
        capacities.append(logits.untyped_storage().nbytes())
        expected = F.linear(x, w.bfloat16())
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(loss, F.cross_entropy(expected.float(), targets, reduction="sum"))
    assert capacities[0] == capacities[1]


def _check_expert_tiles():
    counts = torch.tensor([0, 1, 63, 64, 0, 0, 65, 131, 0])
    offsets = counts.cumsum(0, dtype=torch.int32)
    ids = torch.arange(len(counts)).repeat_interleave(counts)
    gate, up = (torch.randn(len(ids), 35, requires_grad=True) for _ in range(2))
    gb, ub, db = (torch.randn(len(counts), 35, requires_grad=True) for _ in range(3))
    params = (gate, up, gb, ub, db)
    g = (gate + gb[ids]).clamp(max=1.0)
    ref = g * torch.sigmoid(g * 1.702) * ((up + ub[ids]).clamp(-1.0, 1.0) + 1) + db[ids]
    dout = torch.randn_like(ref)
    grads = torch.autograd.grad(ref, params, dout)
    with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
        actual = fused_gptoss_biased_glu(gate, up, gb, ub, offsets, 1.702, 1.0)
        actual = moe_segmented_bias_add(actual, db, offsets)
        actual_grads = torch.autograd.grad(actual, params, dout)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(actual_grads, grads, rtol=2e-5, atol=2e-5)


def _check_vocab_tiles(retain):
    lce._RETAIN_LOGITS_MAX_BYTES = 1 << 30 if retain else 0
    vocab = lce._VOCAB_STRIPE_SIZE + 13
    x = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(vocab, 8, requires_grad=True)
    b = torch.zeros(vocab, requires_grad=True)
    with torch.no_grad():
        w[[7, vocab - 1]] = 0
        b[[7, vocab - 1]] = 100
    targets = torch.tensor([0, lce._VOCAB_STRIPE_SIZE - 1, vocab - 1, -100])
    ref = F.linear(x, w, b)
    expected = F.cross_entropy(ref, targets, reduction="sum")
    grads = torch.autograd.grad(expected * 0.37, (x, w, b))
    with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
        loss, preds = lce.linear_cross_entropy_sum(x, w, targets, b, return_preds=True)
        actual_grads = torch.autograd.grad(loss * 0.37, (x, w, b))
    torch.testing.assert_close(preds, ref.argmax(-1))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(actual_grads, grads)


def test_triton_expert_and_vocab_tiles_in_interpreter():
    pytest.importorskip("triton._C.libtriton", reason="Triton's CPU interpreter needs the native runtime")
    marker = "TILE_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.cpu.kernels.test_gpt_oss_sft_kernels import _check_expert_tiles, _check_vocab_tiles
torch.manual_seed(20)
_check_expert_tiles()
_check_vocab_tiles(True)
_check_vocab_tiles(False)
print({marker!r})
"""
    assert probe_findings(probe, marker) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
