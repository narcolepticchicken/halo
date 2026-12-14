from __future__ import annotations

import torch
import torch.nn as nn

from halo.kernels.inkling2_head_ce import (
    _get_fp8_head_weights,
    fused_inkling2_fp8_head_enabled,
    inkling2_frozen_head_ce_sum,
)
from halo.models.head_transform import HeadTransform


def test_fp8_head_guards_and_cpu_parity():
    torch.manual_seed(211)
    assert fused_inkling2_fp8_head_enabled()
    w = torch.randn((2048, 256), dtype=torch.bfloat16)
    assert _get_fp8_head_weights(w, 2000, 4096, None) is None  # CPU -> None

    head = nn.Linear(64, 250, bias=False, dtype=torch.bfloat16)
    head.weight.requires_grad_(False)
    x = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 240, (16,), dtype=torch.long)
    tf = HeadTransform(softcap=30.0, vocab_size=240)
    loss, preds = inkling2_frozen_head_ce_sum(head, tf, x, targets, return_preds=True)
    loss.backward()
    assert preds is not None and preds.shape == (16,)
    assert x.grad is not None and torch.isfinite(x.grad).all()
