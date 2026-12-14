"""BF16 expert activation replay against the separately saved GLU and grouped projection."""

from unittest.mock import patch

import pytest
import torch

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_segmented_bias import fused_gptoss_biased_glu, moe_segmented_bias_add
from tests.common.repo import probe_findings


def _check_replay(counts, with_gate, with_up, broadcast):
    rng = torch.Generator().manual_seed(24)
    rows, width, hidden = sum(counts), 32, 48
    offs = torch.tensor(counts).cumsum(0, dtype=torch.int32)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16, requires_grad=True)

    gate, up = tensor(rows, width), tensor(rows, width)
    gb = tensor(len(counts), width) if with_gate else None
    ub = tensor(len(counts), width) if with_up else None
    bank = tensor(len(counts), width, hidden)
    inputs = tuple(x for x in (gate, up, gb, ub, bank) if x is not None)
    grad = tensor(1, 1).detach().expand(rows, hidden) if broadcast else tensor(rows, hidden).detach()
    original_grad = grad.clone()
    if rows:
        with torch.no_grad():
            gate[0, :3] = torch.tensor([1.0, 1.125, -1.125])
            up[0, :3] = torch.tensor([-1.0, 1.0, 1.125])
            for bias in (gb, ub):
                if bias is not None:
                    bias[:, :3] = 0

    def run(replay):
        saved = {}

        def pack(t):
            storage = t.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return t.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = fused_gptoss_biased_glu(gate, up, gb, ub, offs, 1.702, 1.0, down_proj=bank if replay else None)
            if not replay:
                out = grouped_mm(out, bank, offs=offs)
        return (out, *torch.autograd.grad(out, inputs, grad)), sum(saved.values())

    expected, old_bytes = run(False)
    actual, new_bytes = run(True)
    assert old_bytes - new_bytes == gate.numel() * gate.element_size()
    assert torch.equal(grad, original_grad)
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype == torch.bfloat16
        torch.testing.assert_close(a.view(torch.int16), b.view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize(("gate_bias", "up_bias"), [(True, True), (False, True), (True, False), (False, False)])
def test_replay_saves_one_activation_and_matches_each_gradient(gate_bias, up_bias):
    _check_replay([0, 1, 63, 64, 0, 0, 65, 131, 0], gate_bias, up_bias, False)


@pytest.mark.parametrize("counts", [[0, 0], [1, 0, 7]])
def test_replay_handles_an_expanded_gradient(counts):
    _check_replay(counts, True, True, True)


def test_private_down_projection_reuses_its_storage():
    offs = torch.tensor([0, 1, 1, 78], dtype=torch.int32)
    x = torch.randn(78, 48, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(4, 48, dtype=x.dtype, requires_grad=True)
    projection = x.clone()
    ptr = projection.data_ptr()
    expected = moe_segmented_bias_add(x, bias, offs)
    assert x.data_ptr() != expected.data_ptr()
    actual = moe_segmented_bias_add(projection, bias, offs, inplace=True)
    assert actual.data_ptr() == ptr
    grad = torch.randn_like(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, bias), grad), torch.autograd.grad(expected, (x, bias), grad), rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="dtype promotion"):
        moe_segmented_bias_add(x.clone(), bias.float(), offs, inplace=True)


def test_replay_in_triton_interpreter():
    pytest.importorskip("triton._C.libtriton", reason="The Triton interpreter needs the native runtime")
    marker = "REPLAY_MISMATCHES:"
    probe = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_gpt_oss_glu_replay import _check_triton_replay
_check_triton_replay()
print({marker!r})
"""
    assert probe_findings(probe, marker) == []


def _check_triton_replay():
    with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
        _check_replay([0, 1, 63, 64, 0, 65, 129, 0], True, True, False)
        _check_replay([0, 11, 0, 1], False, True, True)
        test_private_down_projection_reuses_its_storage()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
