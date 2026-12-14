#!/usr/bin/env python
"""CPU references for packed Muse attention, frozen head CE, dropout gradients and memory planning."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.callbacks import gradient_checkpointing_plan as planning
from halo.kernels import lora_dropout
from halo.kernels.centered_rms_norm import muse_silu_mul
from halo.kernels.muse_attention import muse_sigmoid_mul
from halo.kernels.muse_fp8 import (
    MuseFP8Slab,
    MuseFP8Workspace,
    pack_muse_fp8_group,
    quantize_muse_rows,
    retain_muse_fp8_transposes,
)
from halo.kernels.muse_head_ce import muse_frozen_head_ce_sum
from halo.model_loading.tokenizer_setup import grow_vocabulary
from halo.models.families.muse_glimmer import (
    _lora_group_linear_with_extra_bases,
    _lora_linear,
    _run_compact_fused_proj,
    apply_muse_fp8_backbone,
)
from halo.models.gradient_checkpointing_plan import (
    DENSE_ADAPTIVE_FRAG_MIN_FRACTION,
    SAC_FULL_CHECKPOINT,
    SAC_NO_CHECKPOINT,
    SAC_SELECTIVE_ALL_PROJ,
    SAC_SELECTIVE_DOWN_PROJ,
    SAC_SELECTIVE_MLP,
    LayerProfile,
    PlanContext,
    StepMemory,
    apply_sac_policy,
    plan_layers,
)
from scripts.training.sft import _muse_fp8_options
from tests.cpu.models.test_wave4_muse_fp8 import _tiny_muse


def _round(x):
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = x.float().abs().amax(1, keepdim=True).div(limit).clamp_min(1e-12)
    return (x.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).float(), scale


def _project(x, weight):
    xq, sx = _round(x)
    wq, sw = _round(weight)
    return ((xq @ wq.t()) * sx * sw.t()).bfloat16()


def _input_grad(dy, weight):
    wq, sw = _round(weight)
    dq, sd = _round(dy.float() * sw.t())
    return ((dq @ wq) * sd).bfloat16()


def test_qkv_gate_shares_one_projection_and_one_folded_dx(monkeypatch):
    model = _tiny_muse(2)
    layers = plan_layers(model)
    attn = layers[0].self_attn
    adapters = (attn.q_proj, attn.k_proj, attn.v_proj)
    gate = attn.gate_proj
    bases = tuple(p.base_layer for p in adapters) + (gate,)
    weight = torch.cat([b.weight for b in bases])
    sizes = tuple(b.out_features for b in bases)
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True) == 8 * len(layers)
    slab = gate.slab
    assert all(b.slab is slab for b in bases)
    assert slab.sizes == sizes and not gate.weight.requires_grad
    assert torch.equal(slab.weight.float(), _round(weight)[0])
    calls = Counter()
    project, input_grad = MuseFP8Slab.project, MuseFP8Slab.input_grad

    def counted_project(s, x):
        calls["fwd"] += 1
        return project(s, x)

    def counted_grad(s, grads):
        calls["bwd"] += 1
        assert tuple(g.size(1) for g in grads) == sizes
        return input_grad(s, grads)

    x = torch.randn(13, weight.size(1), dtype=weight.dtype, requires_grad=True)
    dy = torch.randn(x.size(0), weight.size(0), dtype=x.dtype)
    # The gate dominates some rows' maxima. Omitting it from quantization changes the other gradients too.
    dy[::2, -sizes[-1] :] *= 8
    dy[0].zero_()
    expected = _project(x.detach(), weight)
    base_dx = _input_grad(dy, weight)
    expected_adapter_grads = []
    adapter_dx = None
    torch.manual_seed(977)
    for i, proj in enumerate(adapters):
        a, b = proj.lora_A["default"].weight.detach(), proj.lora_B["default"].weight.detach()
        p, scale = proj.lora_dropout["default"].p, proj.scaling["default"]
        dropped, mask = torch.ops.aten.native_dropout.default(x.detach(), p, True)
        h = dropped @ a.t()
        expected.split(sizes, 1)[i].addmm_(h, b.t(), alpha=scale)
        g = dy.split(sizes, 1)[i]
        dh = (g @ b) * scale
        dx = torch.ops.aten.native_dropout_backward.default(dh @ a, mask, 1 / (1 - p))
        adapter_dx = dx if adapter_dx is None else adapter_dx + dx
        expected_adapter_grads.append((dh.t() @ dropped, (g.t() @ h) * scale))
    rng = torch.get_rng_state()
    torch.manual_seed(977)
    with monkeypatch.context() as patch:
        patch.setattr(MuseFP8Slab, "project", counted_project)
        patch.setattr(MuseFP8Slab, "input_grad", counted_grad)
        outputs, (gate_out,) = _lora_group_linear_with_extra_bases(adapters, x, (gate,))
        views = (*outputs, gate_out)
        assert len({o.untyped_storage().data_ptr() for o in views}) == 1
        actual = torch.cat(views, dim=1)
        actual.backward(dy)
    assert calls == {"fwd": 1, "bwd": 1}
    assert torch.equal(actual, expected) and torch.equal(x.grad, base_dx + adapter_dx)
    assert torch.equal(torch.get_rng_state(), rng)
    for proj, (da, db) in zip(adapters, expected_adapter_grads, strict=True):
        assert torch.equal(proj.lora_A["default"].weight.grad, da)
        assert torch.equal(proj.lora_B["default"].weight.grad, db)
    x.grad = None
    gate(x).backward(dy[:, -sizes[-1] :])
    assert torch.equal(x.grad, _input_grad(dy[:, -sizes[-1] :], weight[-sizes[-1] :]))


def test_four_way_quantization_preserves_strides_nonfinite_and_tail_rows():
    torch.manual_seed(45)
    sizes = (11, 3, 3, 11)
    x = torch.randn(7, sum(sizes), dtype=torch.bfloat16)
    x[0].zero_()
    x[1, -1] = torch.inf
    x[2, -2] = torch.nan
    scale = torch.rand(1, x.size(1))
    q, sx = quantize_muse_rows(x.split(sizes, 1), scale)
    valid = torch.isfinite(x).all(1)
    ref, sr = _round(x[valid].float() * scale)
    assert torch.equal(q.float()[valid], ref) and torch.equal(sx[valid], sr)
    assert sx[~valid].isnan().all()
    with pytest.raises(ValueError, match="one to four"):
        quantize_muse_rows((x,) * 5)


def test_meta_rowwise_layout_with_single_token_tail():
    device = torch.device("meta")
    hidden, heads, kv = 96, 64, 16
    for sizes in ((heads, kv, kv, heads), (hidden * 11,)):
        w = torch.empty(sum(sizes), hidden, dtype=torch.float8_e4m3fn, device=device)
        ws = MuseFP8Workspace(device, hidden * (heads + kv) * 2, hidden)
        slab = MuseFP8Slab(w, torch.empty(1, sum(sizes), device=device), sizes, ws, unadapted_tail=1)
        for rows in (17, 1):
            x = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
            y = slab.project(x)
            assert y.shape == (rows, sum(sizes)) and y.dtype == x.dtype
            dx = slab.input_grad(y.split(sizes, 1))
            assert dx.shape == x.shape and dx.dtype == x.dtype


@pytest.mark.parametrize("invalid", ["bias", "trainable", "hook", "tied", "unaligned", "shared_gate"])
def test_unsupported_layout_is_rejected_before_any_conversion(invalid):
    model = _tiny_muse(2)
    base = model.get_base_model()
    layers = plan_layers(model)
    gate = layers[-1].self_attn.gate_proj
    if invalid == "bias":
        gate.bias = nn.Parameter(gate.weight.new_zeros(gate.out_features), requires_grad=False)
    elif invalid == "trainable":
        gate.requires_grad_(True)
    elif invalid == "hook":
        gate.register_forward_hook(lambda *_: None)
    elif invalid == "tied":
        base.lm_head.weight = base.get_input_embeddings().weight
    elif invalid == "unaligned":
        base.lm_head = nn.Linear(gate.in_features, 37, bias=False, dtype=gate.weight.dtype).requires_grad_(False)
    else:
        gate.weight = layers[0].self_attn.gate_proj.weight
    ptrs = {k: v.data_ptr() for k, v in model.named_parameters()}
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True) == 0
    assert all(t.dtype == torch.bfloat16 and ptrs[k] == t.data_ptr() for k, t in model.named_parameters())


def _head_reference(x, w, targets, mult, cap):
    # Spell out the BF16 round points of the softcap and its adjoint. CE is reduced in FP32.
    r = _project(x, w)
    scaled = (r.float() * mult).bfloat16()
    t = torch.tanh((scaled.float() / cap).bfloat16().float()).bfloat16()
    logits = (t.float() * cap).bfloat16().float().requires_grad_()
    loss = F.cross_entropy(logits, targets, reduction="sum")
    (dc,) = torch.autograd.grad(loss, logits)
    dt = (dc.bfloat16().float() * cap).bfloat16()
    dz = dt * (1 - t.square())
    dr = ((dz.float() / cap).bfloat16().float() * mult).bfloat16()
    return loss.detach(), logits.argmax(1), _input_grad(dr, w)


@pytest.mark.parametrize("predictions", [True, False])
def test_chunked_fp8_ce_and_dh_match_staged_torch_and_borrow_no_live_storage(monkeypatch, predictions):
    torch.manual_seed(846)
    head = nn.Linear(64, 2080, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    weight = head.weight.clone()
    ws = MuseFP8Workspace(weight.device, weight.numel() // 3, weight.size(1))
    pack_muse_fp8_group((head,), ws, unadapted_tail=1)
    x = torch.randn(11, weight.size(1) * 2, dtype=weight.dtype)[:, ::2].requires_grad_()
    targets = torch.randint(weight.size(0), (x.size(0),))
    targets[::3] = -100
    mult, cap = 0.375, 3.25
    expected_loss, pred, dh = _head_reference(x.detach(), weight, targets, mult, cap)
    transposes = []
    transpose = ws.owned_transpose

    def counted(w):
        transposes.append(w.shape)
        return transpose(w)

    monkeypatch.setattr(ws, "owned_transpose", counted)
    options = {"output_multiplier": mult, "softcap": cap, "chunk_rows": 5, "return_preds": predictions}
    loss, actual_pred = muse_frozen_head_ce_sum(head, x, targets, **options)
    assert transposes == [weight.shape]
    with torch.no_grad():
        second, _ = muse_frozen_head_ce_sum(head, x, targets, **options)
        assert torch.equal(loss, second) and len(transposes) == 1
        ws.scratch.zero_()
    (loss * 0.375).backward()
    torch.testing.assert_close(loss, expected_loss, atol=1e-5, rtol=1e-6)
    assert torch.equal(actual_pred, pred) if predictions else actual_pred is None
    assert torch.equal(x.grad, (dh.float() * 0.375).bfloat16())
    assert head.weight.grad is None
    x.grad = None
    head(x).sum().backward()
    assert torch.equal(x.grad, _input_grad(torch.ones(x.size(0), weight.size(0)), weight))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_masked_dx_adds_frozen_gradient_after_adapter_rounding(count):
    torch.manual_seed(16)
    shape = (7, 19)
    grads = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(count)]
    masks = [torch.rand(shape) > 0.2 for _ in grads]
    scales = [1 / (1 - 0.075 * (i + 1)) for i in range(count)]
    residual = torch.randn(shape[::-1], dtype=torch.bfloat16).t()
    terms = [
        torch.ops.aten.native_dropout_backward.default(g, m, s) for g, m, s in zip(grads, masks, scales, strict=True)
    ]
    expected = residual + sum(terms)
    if count > 1:
        assert not torch.equal(expected, sum(terms, residual))
    packed = lora_dropout.pack_bool_masks_1bit(masks)
    result = lora_dropout.fused_packed_dropout_bwd_sum(grads, packed.unbind(), scales, residual=residual)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("mlp", [False, True])
def test_output_projection_fuses_base_dx_after_native_lora_gradient(mlp):
    model = _tiny_muse(2)
    layer = plan_layers(model)[0]
    module = layer.mlp.down_proj if mlp else layer.self_attn.o_proj
    activation = muse_silu_mul if mlp else muse_sigmoid_mul
    weight = module.base_layer.weight.detach().clone()
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
    scale, p = module.scaling["default"], module.lora_dropout["default"].p
    left, right = torch.randn(3, 5, 2 * weight.size(1), dtype=weight.dtype).chunk(2, dim=-1)
    inputs = (left.requires_grad_(), right.requires_grad_(), a, b)
    dy = torch.randn(3, 5, weight.size(0), dtype=weight.dtype)
    x = (F.silu(left) * right if mlp else left * right.sigmoid()).flatten(0, 1)
    torch.manual_seed(99)
    dropped, _ = torch.ops.aten.native_dropout.default(x, p, True)
    adapted = torch.addmm(_project(x.detach(), weight), F.linear(dropped, a), b.t(), alpha=scale)
    rng = torch.get_rng_state()
    # Supply the reference frozen dX as a second output gradient. Autograd computes the full adapter branch.
    flat_grad = dy.flatten(0, 1)
    grads = torch.autograd.grad((adapted, x), inputs, (flat_grad, _input_grad(flat_grad, weight)))
    for compact in (False, True):
        torch.manual_seed(99)
        out = (
            _run_compact_fused_proj(activation, left, right, module)
            if compact
            else _lora_linear(module, activation(left, right))
        )
        actual = torch.autograd.grad(out, inputs, dy)
        assert torch.equal(rng, torch.get_rng_state())
        assert torch.equal(out.flatten(0, 1), adapted)
        torch.testing.assert_close(actual, grads, rtol=0, atol=0)


def test_replay_and_compact_dropout_preserve_every_adapter_and_rng(monkeypatch):
    model = _tiny_muse()
    layers = plan_layers(model)
    n = len(layers)
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True) == 8 * n + 1
    ids = torch.arange(26).view(2, -1)
    labels = ids.clone()
    labels[:, ::4] = -100
    params = [p for p in model.parameters() if p.requires_grad]
    calls = Counter()
    dropout_backward = lora_dropout.fused_packed_dropout_bwd_sum

    def counted(grads, masks, scales, *, residual=None):
        calls[len(grads), residual is not None] += 1
        return dropout_backward(grads, masks, scales, residual=residual)

    def step(mode, compact):
        calls.clear()
        model.zero_grad(set_to_none=True)
        apply_sac_policy(model, [mode] * n, compact_layers=[compact] * n)
        torch.manual_seed(37)
        output = model(input_ids=ids, labels=labels, skip_logits=True, use_cache=False)
        output.loss.backward()
        assert output.logits is None and output.loss.isfinite()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        return output.loss.detach(), output.token_accuracy, torch.get_rng_state(), *(p.grad for p in params)

    monkeypatch.setattr(lora_dropout, "fused_packed_dropout_bwd_sum", counted)
    reference = step(SAC_NO_CHECKPOINT, False)
    assert calls[1, True] == n * 2 and calls[2, True] == n and calls[3, True] >= n - 1
    for mode, compact in (
        (SAC_NO_CHECKPOINT, True),
        (SAC_FULL_CHECKPOINT, False),
        (SAC_SELECTIVE_ALL_PROJ, False),
        (SAC_SELECTIVE_MLP, False),
        (SAC_SELECTIVE_DOWN_PROJ, False),
    ):
        torch.testing.assert_close(step(mode, compact), reference, rtol=0, atol=0)
        assert calls[1, True] == n * 2
    ws = retain_muse_fp8_transposes(model, sum(p.nbytes for p in model.parameters()))
    assert ws.group_input_bytes_per_token == sum(
        m.in_features * torch.bfloat16.itemsize
        for layer in layers
        for m in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        )
    )
    ws.retain_group_inputs = True
    torch.testing.assert_close(step(SAC_NO_CHECKPOINT, False), reference, rtol=0, atol=0)
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits
        assert logits.shape[:-1] == ids.shape and logits.isfinite().all()
        ignored = torch.full_like(ids, -100)
        assert model(input_ids=ids, labels=ignored, skip_logits=True, use_cache=False).loss.item() == 0


def test_sft_defaults_and_grown_vocabulary_protect_head_checkpoint(monkeypatch):
    model = _tiny_muse(2)
    base = model.get_base_model()
    monkeypatch.delenv("HALO_MUSE_FP8_GATE", raising=False)
    monkeypatch.delenv("HALO_MUSE_FP8_HEAD", raising=False)
    assert _muse_fp8_options(model) == {"pack_gate": True, "pack_head": False}
    monkeypatch.setenv("HALO_MUSE_FP8_GATE", "0")
    monkeypatch.setenv("HALO_MUSE_FP8_HEAD", "1")
    assert _muse_fp8_options(model) == {"pack_gate": False, "pack_head": True}
    grow_vocabulary(base, base.lm_head.out_features + 16, mean_resizing=False)
    saved = base.lm_head.weight.detach().clone()
    assert apply_muse_fp8_backbone(model, emulate=True, **_muse_fp8_options(model)) == 7 * len(plan_layers(model))
    assert base.lm_head.weight.dtype == torch.bfloat16 and torch.equal(base.lm_head.weight, saved)


@pytest.mark.parametrize("overcharge", [False, True])
def test_partial_transposes_use_live_free_memory_after_compact_activations(monkeypatch, tmp_path, overcharge):
    model = _tiny_muse(2)
    layers = plan_layers(model)
    assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True) == 8 * len(layers)
    wide = layers[0].mlp.gate_proj.base_layer.slab
    narrow = layers[0].self_attn.o_proj.base_layer.slab
    ws = wide.workspace
    size = wide.weight.nbytes
    total = 100 * size
    reserve = int(total * DENSE_ADAPTIVE_FRAG_MIN_FRACTION)
    free = reserve + size
    # The activation plan has room for compact layers plus two slabs, but live free memory allows only one.
    cap = (len(layers) + 2) * size
    monkeypatch.setattr(planning, "live_sac_budget_bytes", lambda *args, **kwargs: cap)
    monkeypatch.setattr(planning, "compute_sac_extra_budget", lambda *args, **kwargs: (cap, cap))
    # Before the cache, after allocation, and after a possible release.
    charges = iter((0, size + int(overcharge), 0))
    reader = planning.MemoryReader(
        allocated=lambda: next(charges, 0),
        peak=lambda: 0,
        reserved_peak=lambda: 0,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
        reserved=lambda: 0,
        free_total=lambda: (free, total),
    )
    context = PlanContext(
        num_layers=len(layers),
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=False,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        adaptive_sac=True,
    )
    cb = planning.GradientCheckpointingPlanCallback(context, total_device_bytes=total, reader=reader)
    ids = torch.arange(7).unsqueeze(0)
    cb._probe = SimpleNamespace(
        close=lambda: StepMemory(0, 0, 0, 0, 0, 0, 0),
        layer_profiles=(LayerProfile(size, 0, 1.0, compact_saved_bytes=cap),) * len(layers),
        observed_tokens=ids.numel(),
        observed_seq_len=ids.size(1),
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    cb.on_step_end(args, state, None, model=model)
    try:
        model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss.backward()
        assert all(layer.mlp.down_proj._halo_compact_mode2 for layer in layers)
        if overcharge:
            assert ws.transpose_for_grad(wide.weight)[1] == size
            assert not ws.retain_group_inputs
            return
        assert ws.transpose_for_grad(wide.weight)[1] == 0
        assert ws.transpose_for_grad(layers[1].mlp.gate_proj.base_layer.slab.weight)[1] == size
        assert ws.transpose_for_grad(narrow.weight)[1] == narrow.weight.nbytes
        assert not ws.retain_group_inputs
        # The fourth alias has its own version counter.
        gate = layers[0].self_attn.gate_proj
        assert retain_muse_fp8_transposes(model, gate.slab.weight.nbytes) is ws
        assert ws.transpose_for_grad(gate.slab.weight)[1] == 0
        gate.weight.zero_()
        assert torch.equal(ws.transpose(gate.slab.weight).float(), gate.slab.weight.float().t())
        model(input_ids=ids.repeat(1, 2), use_cache=False)
        assert ws.transpose_for_grad(gate.slab.weight)[1] == gate.slab.weight.nbytes
        assert all(layer.gradient_checkpointing for layer in layers)
    finally:
        cb.on_train_end(args, state, None)


def _tiny_losses(packed, head):
    model = _tiny_muse()
    n = len(plan_layers(model))
    if packed:
        assert apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=head) == 8 * n + int(head)
    apply_sac_policy(model, [SAC_NO_CHECKPOINT] * n)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    torch.manual_seed(42)
    losses = []
    for step in range(6):
        ids = torch.arange(32).view(2, -1) + step
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False).loss
        losses.append(loss.detach().float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
    return torch.stack(losses)


def test_tiny_gate_and_head_loss_drift_against_bf16():
    reference = _tiny_losses(False, False)
    for head in (False, True):
        candidate = _tiny_losses(True, head)
        torch.testing.assert_close(candidate[0], reference[0], rtol=0.005, atol=0)
        torch.testing.assert_close(candidate[1:].mean(), reference[1:].mean(), rtol=0.005, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
