from __future__ import annotations

import torch

from halo.kernels.lowp.frozen_fp8 import _grouped_tile_cfg
from halo.kernels.relative_logit_attention import _dkv_tile_cfg
from halo.kernels.short_convolution import _prepare_mask_and_pos, dynamic_short_conv, static_short_conv


def test_short_conv_dummy_cache_and_cpu_parity():
    torch.manual_seed(220)
    dev = torch.device("cpu")
    pos = torch.arange(16, device=dev).unsqueeze(0)
    has_r, pos_1d, has_m, mask_u8 = _prepare_mask_and_pos(None, None, False, 1, 16, dev)
    assert not has_r and not has_m and pos_1d.shape == (1,) and mask_u8.shape == (1,)
    has_r2, pos_1d2, has_m2, mask_u82 = _prepare_mask_and_pos(pos, None, True, 1, 16, dev)
    assert has_r2 and pos_1d2.data_ptr() == pos[0].data_ptr()
    assert not has_m2 and mask_u82.data_ptr() == mask_u8.data_ptr()

    x = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(32, 4, dtype=torch.bfloat16, requires_grad=True)
    y = static_short_conv(x, w, None, position_ids=pos[:, :16], apply_restart_mask=True)
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    xd = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    dw = torch.randn(2, 16, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    sw = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=True)
    yd = dynamic_short_conv(xd, dw, sw, num_heads=4, position_ids=pos[:, :16], apply_restart_mask=True)
    yd.sum().backward()
    assert torch.isfinite(xd.grad).all() and torch.isfinite(dw.grad).all() and torch.isfinite(sw.grad).all()


def test_tile_cfg_helpers(monkeypatch):
    monkeypatch.delenv("HALO_INKLING_RLA_DKV_CFG", raising=False)
    monkeypatch.delenv("HALO_INKLING_FP8_GROUPED_TILE", raising=False)
    assert _dkv_tile_cfg() == (32, 32, 4, 2)
    assert _grouped_tile_cfg() == (64, 128, 128, 4, 3)

    monkeypatch.setenv("HALO_INKLING_RLA_DKV_CFG", "32x64_w8_s2")
    monkeypatch.setenv("HALO_INKLING_FP8_GROUPED_TILE", "64x128x64_4_4")
    assert _dkv_tile_cfg() == (32, 64, 8, 2)
    assert _grouped_tile_cfg() == (64, 128, 64, 4, 4)
