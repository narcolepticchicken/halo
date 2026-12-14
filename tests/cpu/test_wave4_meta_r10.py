#!/usr/bin/env python
"""Muse decoder replay, activation budgeting, fused norm quantization and grouped adapter parity."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from halo.callbacks import gradient_checkpointing_plan as callback
from halo.kernels import centered_rms_norm as rms
from halo.kernels import lora_dropout as lora
from halo.kernels import muse_fp8 as fp8
from halo.models import gradient_checkpointing_plan as sac
from halo.models.families import muse_decoder_graph as graphs
from halo.models.families import muse_glimmer as muse
from halo.models.segment_markers import single_row_varlen_kwargs
from tests.cpu.models.test_wave4_muse_fp8 import _tiny_muse
from tests.cpu.test_wave4_meta_r9 import _CpuKernel, _TensorOps


@pytest.fixture
def kernels(monkeypatch):
    """Execute the actual Triton bodies over PyTorch CPU tensors, including strided and partial tiles."""
    ops = _TensorOps()
    ops.minimum = lambda a, b: torch.minimum(a, torch.as_tensor(b))
    for module, names in (
        (
            rms,
            (
                "magnitude",
                "row_scale",
                "round_row",
                "_load_norm_row",
                "_store_norm_row",
                "_centered_rms_norm_fwd_kernel",
                "_centered_rms_norm_residual_and_next_fwd_kernel",
                "_centered_rms_norm_bwd_dx_kernel",
                "_centered_rms_norm_bwd_dw_partial_kernel",
                "_centered_rms_norm_bwd_dw_reduce_kernel",
            ),
        ),
        (fp8, ("_magnitude", "_row_scale", "_round_row", "_read_row", "_quantize_rows_kernel")),
        (lora, ("_group_addmm_kernel",)),
    ):
        monkeypatch.setattr(module, "tl", ops)
        for name in names:
            jit = getattr(module, name)
            monkeypatch.setattr(module, name, _CpuKernel(jit, ops) if name.endswith("_kernel") else jit.fn)
    monkeypatch.setattr(rms, "_mul_rn", torch.mul)
    monkeypatch.setattr(rms, "_div_rn", torch.div)
    return patch.object(torch.Tensor, "is_cuda", property(lambda _: True))


@pytest.mark.parametrize("width,rows", [(19, 0), (19, 4), (5177, 3), (6656, 3), (8431, 3)])
@pytest.mark.parametrize("residual", [False, True])
def test_norm_emits_the_projected_bf16_values_and_preserves_all_gradients(kernels, width, rows, residual):
    torch.manual_seed(171)
    x, r = torch.randn(2, rows, width * 2, dtype=torch.bfloat16)[..., ::2].unbind()
    w1, w2 = torch.randn(2, width, dtype=torch.bfloat16).unbind()
    inputs = (x, w1, r, w2) if residual else (x, w1)
    for t in inputs:
        t.requires_grad_()

    def run(flag):
        if residual:
            return rms.centered_rms_norm_residual_and_next(x, w1, r, 1e-5, w2, 1e-6, return_fp8=flag)
        result = rms.centered_rms_norm(x, w1, 1e-5, return_fp8=flag)
        return result if flag else (result,)

    with kernels:
        got, plain = run(True), run(False)
    q, scale = fp8.quantize_muse_rows((plain[-1].detach().reshape(-1, width),))
    assert not got[-2].requires_grad and not got[-1].requires_grad
    assert got[-2].is_contiguous() and got[-1].is_contiguous()
    torch.testing.assert_close((*got[:-2], got[-2].float(), got[-1]), (*plain, q.float(), scale), rtol=0, atol=0)
    grad = tuple(torch.randn_like(y) for y in plain)
    torch.testing.assert_close(
        torch.autograd.grad(got[:-2], inputs, grad), torch.autograd.grad(plain, inputs, grad), rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [37, 5973])
def test_norm_rows_do_not_hide_nonfinite_or_zero_inputs(kernels, width):
    x = torch.zeros(3, width, dtype=torch.bfloat16)
    x[0, 0] = torch.nan
    x[1, -1] = torch.inf
    with kernels:
        y, q, scales = rms.centered_rms_norm(x, torch.zeros(width), 1e-5, return_fp8=True)
    expected, reference = fp8.quantize_muse_rows((y,))
    assert torch.isnan(scales[:2]).all() and scales[-1].item() > 0
    torch.testing.assert_close((q.float(), scales), (expected.float(), reference), equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize(
    "sizes", [(37,), (31, 17), (19968, 19968), (65, 3, 11), (4096, 256, 256, 4096), (73, 3, 0, 5), (21017, 22001)]
)
def test_split_kernel_matches_one_scale_across_all_sources(kernels, sizes, folded):
    torch.manual_seed(74)
    parts = tuple(torch.randn(5, width + 7, dtype=torch.bfloat16)[:, 3 : 3 + width] for width in sizes)
    for p in parts:
        p[0].zero_()
    parts[-1][1, -1] = torch.inf
    parts[0][2, 0] = torch.nan
    parts[-1][3, -1] = 4096
    fold = torch.randn(1, sum(sizes)) if folded else None
    reference = torch.cat(parts, 1).float()
    if folded:
        reference *= fold
    maximum = reference.abs().amax(1, keepdim=True)
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = (maximum / limit).clamp_min(1e-12).masked_fill(~maximum.isfinite(), torch.nan)
    expected = (reference / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
    with kernels:
        actual, scales = fp8.quantize_muse_rows(parts, fold)
    torch.testing.assert_close((actual.float(), scales), (expected.float(), scale), equal_nan=True, atol=0, rtol=0)


@pytest.mark.parametrize("widths", [(144, 144), (160, 32, 16)])
@pytest.mark.parametrize("rank,scale", [(16, 0.5), (64, 2.0), (128, -4.0), (7, 2.0), (64, 1.3)])
def test_grouped_adapter_updates_leave_unadapted_columns_untouched(kernels, widths, rank, scale, monkeypatch):
    torch.manual_seed(907)

    def tensor(*shape):
        return torch.randint(-16, 17, shape, dtype=torch.bfloat16) / 8

    frozen = tensor(73, sum(widths) + 16)
    reference = frozen.clone()
    h = tuple(tensor(73, rank) for _ in widths)
    weights = tuple(tensor(w, rank) for w in widths)
    for y, a, b in zip(reference[:, :-16].split(widths, 1), h, weights, strict=True):
        y.addmm_(a, b.t(), alpha=scale)
    calls = []
    body = lora._group_addmm_kernel.body

    def count_tiles(*args):
        calls.append(1)
        body(*args)

    monkeypatch.setattr(lora._group_addmm_kernel, "body", count_tiles)
    with kernels:
        lora.add_lora_group(frozen[:, :-16].split(widths, 1), h, weights, (scale,) * len(h), packed=True)
    assert bool(calls) == (rank != 7 and scale != 1.3)
    assert torch.equal(frozen, reference)


def test_dh_batch_reuses_only_consecutive_unmodified_views():
    torch.manual_seed(904)
    batch = torch.randn(3, 11, 16, dtype=torch.bfloat16)
    grads = batch.unbind()
    assert lora._batch_hidden_grads(grads) is batch
    for inputs in (grads[::-1], (grads[0], grads[1].clone(), grads[2]), tuple(-g for g in grads)):
        assert torch.equal(lora._batch_hidden_grads(inputs), torch.stack(inputs))


def test_compact_group_backward_delivers_the_batch_without_a_stack(monkeypatch):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    batches = []
    batch_grads = lora._batch_hidden_grads

    def observe(grads):
        batch = batch_grads(grads)
        assert batch is grads[0]._base
        batches.append(batch.size(0))
        return batch

    monkeypatch.setattr(lora, "_batch_hidden_grads", observe)
    ids = torch.arange(16).view(1, -1)
    model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss.backward()
    assert sorted(batches) == [2, 2, 3, 3]


@pytest.mark.parametrize("retain", [True, False])
def test_fp8_decoder_reuses_both_norm_outputs_and_budgeted_gates(monkeypatch, retain):
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    layers = sac.plan_layers(model)
    sac.apply_sac_policy(model, [sac.SAC_NO_CHECKPOINT] * len(layers), compact_layers=[True] * len(layers))
    ws = fp8.retain_muse_fp8_transposes(model, sum(t.nbytes for t in model.parameters()))
    params = tuple(p for p in model.parameters() if p.requires_grad)
    ids = torch.arange(17).view(1, -1)
    calls = []
    gate = fp8._gate_activation

    def record(*args, **kwargs):
        calls.append(kwargs.get("workspace") is None)
        return gate(*args, **kwargs)

    def step():
        model.zero_grad(set_to_none=True)
        torch.manual_seed(65)
        loss = model(input_ids=ids, labels=ids, use_cache=False, skip_logits=True).loss
        loss.backward()
        return loss.detach(), torch.get_rng_state(), *(p.grad for p in params)

    with patch.object(muse, "_uses_fp8_rows", return_value=False):
        expected = step()
    ws.retain_gated_inputs = retain
    monkeypatch.setattr(fp8, "_gate_activation", record)
    with patch.object(fp8, "quantize_muse_rows", wraps=fp8.quantize_muse_rows) as quantize:
        got = step()
    # The CPU gate implementation quantizes its own products separately. Only those calls should remain in forward.
    forward_rows = [call for call in quantize.call_args_list if len(call.args) == 1]
    assert len(forward_rows) == 2 * len(layers)
    assert calls.count(True) == (0 if retain else 2 * len(layers))
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_live_budget_charges_each_gated_copy_once_and_releases_under_pressure():
    model = _tiny_muse(2)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True, pack_head=True)
    layers = sac.plan_layers(model)
    ws = layers[0].mlp.gate_proj.base_layer.slab.workspace
    transposes = sum(s.weight.nbytes for s in {m.slab for m in model.modules() if isinstance(m, fp8.MuseFP8Linear)})
    tokens = 11
    gate_cost = sum(m.in_features * 2 for layer in layers for m in (layer.mlp.down_proj, layer.self_attn.o_proj))
    group_cost = sum(5 * layer.mlp.gate_proj.in_features * 2 for layer in layers)
    budget = transposes + (gate_cost + group_cost) * tokens
    reader = callback.MemoryReader(lambda: ws.retained_bytes, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    cb = callback.GradientCheckpointingPlanCallback(SimpleNamespace(), total_device_bytes=budget * 2, reader=reader)
    cb._measured_tokens = tokens
    cb._compact_layers = (True,) * len(layers)
    cb._fp8_spare_bytes = budget
    for extra, gated, grouped in (
        ((gate_cost + group_cost) * tokens, True, True),
        (gate_cost * tokens, True, False),
        (gate_cost * tokens - 1, False, False),
        ((gate_cost + group_cost) * tokens - 1, True, False),
    ):
        cb._reserve_fp8_storage(model, transposes + extra, ws.retained_bytes, budget * 2, 0)
        assert ws.gated_input_bytes_per_token == gate_cost and ws.group_input_bytes_per_token == group_cost
        assert (ws.retain_gated_inputs, ws.retain_group_inputs) == (gated, grouped)
    cb._reserve_fp8_storage(model, 0, ws.retained_bytes, 0, 0)
    assert not ws.retain_gated_inputs and not ws.retain_group_inputs and not ws.retained_bytes


def test_workspace_rejects_foreign_eager_stream_but_allows_capture(monkeypatch):
    ws = fp8.MuseFP8Workspace(torch.device("cpu"), 4096, 16)
    ws.stream = object()
    foreign = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: foreign)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(RuntimeError, match="training stream"):
        ws.row_buffers(2, 16, 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    rows, _ = ws.row_buffers(2, 16, 0)
    assert rows.data_ptr() == ws.scratch.data_ptr() and ws.stream is not foreign


@pytest.fixture
def decoder(monkeypatch):
    """Use real PEFT, attention, FP8 and dropout, replacing the CUDA runtime boundary and the FA backend."""
    model = _tiny_muse(4)
    muse.apply_muse_fp8_backbone(model, emulate=True, pack_gate=True)
    backbone = model.get_base_model().model.language_model
    workspace = backbone.layers[0].mlp.gate_proj.base_layer.slab.workspace
    interface = muse.ALL_ATTENTION_FUNCTIONS.get_interface(backbone.config._attn_implementation, None)
    backbone.config._attn_implementation = "flash_attention_3"
    monkeypatch.setattr(muse.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda *args: interface)
    workspace.stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: workspace.stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: 7)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: torch.set_rng_state(state))
    fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: fork_rng(devices=[]))
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "1")
    modes = (sac.SAC_NO_CHECKPOINT,) * 4
    sac.apply_sac_policy(model, modes, compact_layers=(True,) * 4)
    profiles = (sac.LayerProfile(512, 256, 1.0, compact_saved_bytes=256),) * 4
    return model, backbone, modes, profiles, workspace


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("varlen,oom", [(False, None), (True, None), (True, "capture"), (True, "replay")])
def test_decoder_capture_replay_and_oom_preserve_dropout_and_adapter_grads(decoder, monkeypatch, partial, varlen, oom):
    model, backbone, modes, profiles, ws = decoder
    if partial:
        modes = (sac.SAC_FULL_CHECKPOINT, *modes[1:-1], sac.SAC_FULL_CHECKPOINT)
        sac.apply_sac_policy(model, modes, compact_layers=(False, True, True, False))
    params = tuple(p for p in model.parameters() if p.requires_grad)
    ids = torch.arange(13).unsqueeze(0)
    batch = {"use_cache": False, "skip_logits": True, "output_hidden_states": None, "output_attentions": None}
    if varlen:
        batch["attention_mask"] = torch.ones_like(ids)
        batch.update(single_row_varlen_kwargs({"input_ids": ids}))
    calls = []

    def capture(run, samples, *, num_warmup_iters, pool):
        calls.append((pool, num_warmup_iters))
        aliases = samples[5 if varlen else 3 :]
        assert all(s.is_leaf and s.grad is None and s.requires_grad for s in aliases)
        assert {s.data_ptr() for s in aliases} == {p.data_ptr() for _, p in graph.named}
        assert not ({id(s) for s in aliases} & {id(p) for p in params})
        h = run(*samples)
        grads = torch.autograd.grad(h, tuple(s for s in samples if s.requires_grad), torch.ones_like(h))
        assert len(grads) >= len(aliases) and all(p.grad is None for p in params)
        if oom == "capture":
            raise torch.cuda.OutOfMemoryError("capture allocation")
        if oom == "replay":

            def failed_replay(*args):
                torch.rand(10)
                raise torch.cuda.OutOfMemoryError("replay allocation")

            return failed_replay
        return run

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)

    def step(tokens):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=tokens, **batch).loss
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-0.125)
        return loss.detach(), torch.get_rng_state(), *(p.grad for p in params)

    initial = tuple(p.detach().clone() for p in params)
    torch.manual_seed(77)
    expected = [step(ids), step(ids.flip(1))]
    with torch.no_grad():
        for p, value in zip(params, initial, strict=True):
            p.copy_(value)
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, 1 << 30, 1024)
    assert graph.span == ([1, 2] if partial else [0, 1, 2, 3])
    torch.manual_seed(77)
    actual = [step(ids), step(ids.flip(1))]
    assert calls == [(7, 0)] and not graph.busy
    assert (graph.replay is None) == bool(oom)
    assert hasattr(backbone, "_halo_muse_graph") != bool(oom)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph.close()
    assert not hasattr(backbone, "_halo_muse_graph")


def test_sac_arms_first_steady_step_once_and_releases_on_growth(decoder, monkeypatch, tmp_path):
    model, backbone, modes, profiles, ws = decoder
    total = 1 << 30
    reader = callback.MemoryReader(
        lambda: ws.retained_bytes,
        lambda: 0,
        lambda: 0,
        lambda: None,
        lambda: 0,
        reserved=lambda: ws.retained_bytes,
        free_total=lambda: (total - ws.retained_bytes, total),
    )
    ctx = SimpleNamespace(adaptive_sac=True, ep_group_size=1, packed_rows=False, multimodal_rows=False, fingerprint={})
    cb = callback.GradientCheckpointingPlanCallback(ctx, total_device_bytes=total, reader=reader)
    cb._probe = SimpleNamespace(
        close=lambda: sac.StepMemory(0, 0, 0, 0, 0, 0, 0),
        layer_profiles=profiles,
        observed_tokens=9,
        observed_seq_len=9,
        alloc_at_fwd_start=0,
    )
    args, state = SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2)
    calls = []

    def capture(run, samples, **kwargs):
        calls.append(kwargs["pool"])
        return run

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)

    def step(tokens):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=tokens, use_cache=False, skip_logits=True).loss
        loss.backward()
        cb.on_step_end(args, state, None, model=model)

    cb.on_step_end(args, state, None, model=model)
    try:
        assert cb.plan.layer_modes == modes and not hasattr(backbone, "_halo_muse_graph")
        step(torch.arange(9).view(1, -1))
        assert calls == [7] and ws.retain_gated_inputs and ws.retain_group_inputs
        assert cb._graph is backbone._halo_muse_graph
        step(torch.arange(9).view(1, -1))
        assert calls == [7]
        step(torch.arange(10).view(1, -1))
        assert not hasattr(backbone, "_halo_muse_graph") and cb.plan is None
        assert not ws.retain_gated_inputs and not ws.retained_bytes
    finally:
        cb.on_train_end(args, state, None)


def test_graph_budget_flag_and_noncontiguous_modes(decoder, monkeypatch):
    _, backbone, modes, profiles, ws = decoder
    install = graphs.MuseDecoderGraph.install
    assert install(backbone, modes, profiles, ws, 1, 0) is None
    assert install(backbone, (sac.SAC_FULL_CHECKPOINT,) * 4, profiles, ws, 1 << 30, 1) is None
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "0")
    assert install(backbone, modes, profiles, ws, 1 << 30, 1) is None
    monkeypatch.setenv("HALO_MUSE_CUDAGRAPH", "1")
    graph = install(backbone, (modes[0], sac.SAC_FULL_CHECKPOINT, *modes[2:]), profiles, ws, 1 << 30, 1)
    assert graph.span == [2, 3]
    graph.close()


@pytest.mark.parametrize(
    "case",
    [
        "padding",
        "mask_mapping",
        "mask_change",
        "cache",
        "cache_position",
        "use_cache",
        "kwarg",
        "hidden_states",
        "unknown",
        "positions",
        "offsets",
        "shape",
        "dtype",
        "busy",
        "eval",
        "grad",
        "plan",
        "inplace",
        "adapter",
        "hook",
        "parameter",
        "module",
        "rotary",
        "compact",
        "storage",
        "retention",
    ],
)
def test_graph_rejects_mismatched_training_state_and_never_recaptures(decoder, monkeypatch, case):
    model, backbone, modes, profiles, ws = decoder
    calls = []
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", lambda run, args, **kw: run)

    def eager(self, **kwargs):
        calls.append("eager")
        return self

    dispatch = graphs.with_muse_decoder_graph(eager)
    graph = graphs.MuseDecoderGraph.install(backbone, modes, profiles, ws, 1 << 30, 0)
    x = torch.randn(1, 11, backbone.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    args = {"inputs_embeds": x, "use_cache": False}
    y = dispatch(backbone, **args)
    assert graph.key == (tuple(x.shape), x.dtype, modes, False) and graph.busy
    if case != "busy":
        y.last_hidden_state.float().sum().backward()
        if case != "grad":
            model.zero_grad(set_to_none=True)
    if case == "padding":
        args["attention_mask"] = torch.zeros(1, 11, dtype=torch.bool)
    elif case == "mask_mapping":
        args["attention_mask"] = {"full_attention": None}
    elif case == "mask_change":
        args["attention_mask"] = torch.ones(1, 11, dtype=torch.bool)
    elif case == "cache":
        args["cache"] = object()
    elif case == "cache_position":
        args["cache_position"] = torch.arange(11)
    elif case == "use_cache":
        args["use_cache"] = True
    elif case == "kwarg":
        args["output_attentions"] = True
    elif case == "hidden_states":
        args["output_hidden_states"] = True
    elif case == "unknown":
        args["custom_keyword"] = 42
    elif case == "positions":
        args["position_ids"] = torch.arange(11).view(1, -1)
    elif case == "offsets":
        args.update(single_row_varlen_kwargs({"input_ids": torch.arange(11).view(1, -1)}))
        args["cu_seq_lens_q"][0] = 1
    elif case == "shape":
        args["inputs_embeds"] = x[:, :-1]
    elif case == "dtype":
        args["inputs_embeds"] = x.float()
    elif case == "eval":
        model.eval()
    elif case == "plan":
        backbone.layers[1].gradient_checkpointing = True
    elif case == "inplace":
        with torch.no_grad():
            graph.named[0][1].add_(0.01)
        assert dispatch(backbone, **args).last_hidden_state.shape == x.shape
        assert not calls
        graph.close()
        return
    elif case == "adapter":
        backbone.layers[0].self_attn.q_proj.scaling["default"] *= 2
    elif case == "hook":
        backbone.layers[0].register_forward_hook(lambda *a: None)
    elif case == "parameter":
        proj = backbone.layers[0].self_attn.q_proj.lora_A["default"]
        proj.weight = nn.Parameter(proj.weight.detach().clone())
    elif case == "module":
        proj = backbone.layers[0].self_attn.q_proj.lora_A
        proj["default"] = nn.Linear(proj["default"].in_features, proj["default"].out_features, bias=False)
    elif case == "rotary":
        backbone.config.layer_rope_theta[0] = int(not graph.block.rotary[0])
    elif case == "compact":
        backbone.layers[0].mlp.down_proj._halo_compact_mode2 = False
    elif case == "storage":
        ws.clear_transposes()
    elif case == "retention":
        ws.retain_gated_inputs = True
    assert dispatch(backbone, **args) is backbone
    assert dispatch(backbone, **args) is backbone
    assert calls == ["eager", "eager"] and graph.replay is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
