"""Batch-aware Qwen3 graph admission, live offline GRPO head adjoints and backward-only MLP precision."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from halo.callbacks.variable_scheduler import VariableSchedulerCallback
from halo.env import (
    env_pinned,
    grpo_head_compaction_enabled,
    qwen3_bwd_mlp_fp8_enabled,
    qwen3_fp8_linear_enabled,
    qwen3_graph_diag_enabled,
    qwen3_packed_cuda_graph_enabled,
)
from halo.kernels import fp8_linear as fp8
from halo.kernels.active_logprobs import active_linear_logprobs, active_token_logprobs
from halo.models.families import qwen3_attention as qa
from halo.models.families import qwen3_cuda_graph as cg
from halo.models.head_transform import HeadTransform
from halo.trainers.grpo import logprob_scoring as scoring
from halo.trainers.grpo.objective.offline_loss import clamp_negative_advantage_logps
from halo.trainers.head_projection import HeadProjector
from tests.common.repo import probe_findings
from tests.cpu.grpo.test_qwen3_offline_grpo_packing import _stub_trainer
from tests.cpu.grpo.test_wave3_hf_r4 import _model
from tests.cpu.test_wave4_hf_r11 import _reference_layer
from tests.cpu.test_wave4_hf_r13 import _cpu_graphs, _inputs, _varlen_backend


def test_precision_and_diagnostics_are_opt_in(monkeypatch):
    for name, read, default in (
        ("HALO_QWEN3_FP8_LINEAR", qwen3_fp8_linear_enabled, False),
        ("HALO_QWEN3_BWD_MLP_FP8", qwen3_bwd_mlp_fp8_enabled, False),
        ("HALO_QWEN3_PACKED_CUDA_GRAPH", qwen3_packed_cuda_graph_enabled, False),
        ("HALO_QWEN3_GRAPH_DIAG", qwen3_graph_diag_enabled, False),
        ("HALO_GRPO_HEAD_COMPACTION", grpo_head_compaction_enabled, True),
    ):
        monkeypatch.delenv(name, raising=False)
        assert read() is default
        with env_pinned(name, str(int(not default))):
            assert read() is not default
    with env_pinned("HALO_QWEN3_BWD_MLP_FP8", "1"), pytest.raises(RuntimeError, match="single-device bf16"):
        qa.configure_qwen3_offline(_model().bfloat16(), batch_size=1)


def test_training_keys_cover_dense_grid_and_bound_packed_captures():
    assert tuple(range(128, 1793, 128)) == cg._DENSE_CAPACITIES
    assert len(cg._DENSE_CAPACITIES) <= cg._MAX_DENSE_GRAPHS
    for n in range(2, 1793):
        assert cg._bucket_key(n, None, batch_size=1) == (n + 127) // 128 * 128
    assert cg._bucket_key(1793, None, batch_size=1) is None
    segments = cg.Qwen3Segments(torch.arange(9, dtype=torch.int32), 1024)
    keys = {cg._bucket_key(n, segments, batch_size=8) for n in range(2048, 6144)}
    assert {key.tokens for key in keys} == {2560, 3072, 3584, 4096, 4608, 5120, 6144}
    assert len(keys) == 7 and all(key.sequences == 8 and key.maximum == key.tokens for key in keys)
    smaller = {cg._bucket_key(n, segments, batch_size=8) for n in range(8, 2048)}
    assert len(keys | smaller) <= cg._MAX_PACKED_GRAPHS
    for key in keys:
        assert cg._bucket_key(key.tokens - 1, segments, batch_size=8) == key
        assert cg._bucket_key(key.tokens, segments, batch_size=8) != key


def test_dense_training_warms_a_subset_and_reuses_lazy_capture_without_stale_tail(caplog):
    torch.manual_seed(721)
    model = _model(1).bfloat16()
    backbone = model.model
    with (
        _varlen_backend(True),
        _cpu_graphs(),
        env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"),
        caplog.at_level(logging.INFO, logger=cg.__name__),
    ):
        qa.configure_qwen3_offline(model, batch_size=1)
        graph = backbone._halo_cuda_graph_decoder
        assert sorted(graph.buckets) == list(cg._DENSE_WARM)
        assert not graph._full
        layers = qa._cuda_graph_layers(backbone.layers)
        for n, capacity in ((1595, 1664), (1700, 1792), (1680, 1792)):
            x, cos, sin = _inputs(backbone, n)
            dy = torch.randn_like(x)
            tail = (0, 0, 0, capacity - n)
            ref = _reference_layer(
                backbone.layers[0], F.pad(x, tail), F.pad(cos[:, None], tail, value=1), F.pad(sin[:, None], tail)
            )[:, :n]
            params = (x, *backbone.layers.parameters())
            expected = torch.autograd.grad(ref, params, dy)
            got = graph(x, cos, sin, layers)
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            torch.testing.assert_close(torch.autograd.grad(got, params, dy), expected, atol=0, rtol=0)
            bucket = graph.buckets[capacity]
            assert not bucket.static_x[:, n:].count_nonzero() and not bucket.static_dout[:, n:].count_nonzero()
        assert graph.stats["captures"] == len(cg._DENSE_WARM) + 1 and graph.stats["hits"] == 2
        assert "phase=setup" in caplog.text and "phase=lazy" in caplog.text
        assert graph.stats["capture_seconds"] == pytest.approx(
            graph.stats["setup_seconds"] + graph.stats["lazy_seconds"]
        )
        assert graph.stats["evictions"] == graph.stats["eager"] == 0
        assert graph.stats["padding"] == 69 + 92 + 112
        assert "real=1595 padding=69" in caplog.text
        with patch.object(torch.cuda, "mem_get_info", return_value=(0, 1024)):
            assert graph(*_inputs(backbone, 120), layers) is None
        assert graph.stats["eager"] == 1 and len(graph.buckets) == len(cg._DENSE_WARM) + 1
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = torch.randint(0, model.config.vocab_size, (1, 10))
        qa._single_row_decoder(backbone, ids).last_hidden_state.sum().backward()
        assert graph.stats["eager"] == 2 and "reason=checkpointing" in caplog.text
        empty = cg.CUDAGraphQwen3Decoder(batch_size=1, reserve_bytes=1)
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(0, 1024)),
            patch.object(torch.cuda, "empty_cache") as trim,
        ):
            assert not empty._reserve_bucket(128, ())
            assert not empty._reserve_bucket(128, ())
            trim.assert_called_once()


def test_packed_warmup_uses_synthetic_offsets_and_refreshes_boundaries():
    torch.manual_seed(777)
    model = _model(1).bfloat16()
    backbone = model.model
    with (
        _varlen_backend(True) as calls,
        _cpu_graphs(),
        env_pinned("HALO_QWEN3_PACKED_CUDA_GRAPH", "1"),
        env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"),
    ):
        state = torch.random.get_rng_state()
        qa.configure_qwen3_offline(model, batch_size=8)
        assert torch.equal(state, torch.random.get_rng_state())
        graph = backbone._halo_cuda_graph_decoder
        assert sorted(k.tokens for k in graph.buckets) == [3584, 4096, 4608]
        assert all(k.sequences == 8 for k in graph.buckets)
        assert all(p.grad is None for p in model.parameters())
        layers = qa._cuda_graph_layers(backbone.layers, packed=True)
        for lengths in ((430,) * 8, (411, 531, 519, 408, 409, 419, 422, 433)):
            n = sum(lengths)
            cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
            segments = cg.Qwen3Segments(cu, max(lengths))
            x, cos, sin = _inputs(backbone, n)
            calls.clear()
            out = graph(x, cos, sin, layers, segments)
            out[:, : lengths[0]].sum().backward()
            assert not x.grad[:, lengths[0] :].count_nonzero()
            backbone.zero_grad(set_to_none=True)
            assert calls and all(offsets == [*cu.tolist(), 3584] for offsets, _, _ in calls)
        assert graph.stats["captures"] == 3 and graph.stats["hits"] == 2
        assert graph.stats["eager"] == graph.stats["evictions"] == 0
        partial = cg.Qwen3Segments(torch.tensor([0, 11, 21], dtype=torch.int32), 11)
        assert graph(*_inputs(backbone, 21), layers, partial) is None
        assert graph.stats["eager"] == 1 and len(graph.buckets) == 3


def test_checkpoint_diagnostics_count_only_newly_relaxed_layers(caplog):
    model = _model(3)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.layers[1].gradient_checkpointing = False
    with env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"), caplog.at_level(logging.INFO, logger=qa.__name__):
        qa.forward_with_qwen3_checkpoint_relax(model, 99, lambda: None, mem_info_fn=lambda _: (1 << 38, 1 << 38))
        assert "relaxed=2/3 remaining=0" in caplog.text
        fail = Mock(side_effect=torch.cuda.OutOfMemoryError)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            qa.forward_with_qwen3_checkpoint_relax(model, 99, fail, mem_info_fn=lambda _: (0, 1 << 38))
        fail.assert_called_once()
        assert "relaxed=0/3 remaining=2" in caplog.text
        assert [layer.gradient_checkpointing for layer in model.model.layers] == [True, False, True]


def test_head_uses_scheduled_clamp_and_preserves_loss_metrics_and_denominator(caplog):
    trainer = _stub_trainer()
    trainer.model = SimpleNamespace()
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.min_log_prob = -0.5
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 3
    trainer._record_sign_metrics = Mock()
    state = SimpleNamespace(max_steps=100)
    scheduler = VariableSchedulerCallback("min_log_prob", -0.5, -3.0)
    scheduler.on_train_begin(None, state, None, model=trainer.model)
    hidden = torch.tensor([[2.0, 0], [0.0, 0], [-2.0, 0]] * 2, requires_grad=True)
    weight = torch.eye(2, requires_grad=True)
    head = HeadProjector(weight, None, (), HeadTransform(), False)
    targets = torch.zeros(6, dtype=torch.long)
    inputs = {
        "prompt_input_ids": torch.ones(2, 1, dtype=torch.long),
        "prompt_attention_mask": torch.ones(2, 1, dtype=torch.long),
        "completion_input_ids": targets.view(2, 3),
        "completion_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "group_size": torch.tensor([2, 4]),
        "advantage": torch.tensor([-1.0, 1.0]),
    }

    def score(*_args):
        return trainer._project_active_token_logps(head, hidden, targets).view(2, 3)

    trainer._get_per_token_logps = score

    def run(enabled):
        with env_pinned("HALO_GRPO_HEAD_COMPACTION", enabled):
            loss = trainer._compute_loss_inner(trainer.model, inputs)
            metrics = trainer._record_sign_metrics.call_args.args[0]
            grads = torch.autograd.grad(loss, (hidden, weight))
            return loss, metrics, grads

    with env_pinned("HALO_QWEN3_GRAPH_DIAG", "1"), caplog.at_level(logging.INFO):
        for step, count in ((0, 3), (50, 4), (100, 5)):
            state.global_step = step
            scheduler.on_step_begin(None, state, None, model=trainer.model)
            assert trainer._live_min_log_prob == -0.5 - 2.5 * step / 100
            expected = run("0")
            with patch.object(torch, "mm", wraps=torch.mm) as products:
                actual = run("1")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert [tuple(c.args[0].shape) for c in products.call_args_list] == [(count, 2), (2, count)]
            assert f"live={count}/6 a={count / 6:.6f}" in caplog.text
            assert actual[2][0].any(1).sum() == count
            assert not actual[2][0][-1].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_head_zero_all_and_partial_adjoints_including_boundary(dtype):
    torch.manual_seed(780)
    hidden = torch.randn(9, 16, dtype=dtype, requires_grad=True)
    weight = torch.randn(23, 16, dtype=dtype, requires_grad=True)
    targets = torch.arange(9)
    for dy in (torch.zeros(9), torch.ones(9), torch.arange(9).remainder(3).float()):
        ref = active_token_logprobs(F.linear(hidden, weight) / 0.75, targets)
        got = active_linear_logprobs(hidden, weight, targets, 0.75)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        expected = torch.autograd.grad(ref, (hidden, weight), dy)
        with patch.object(torch, "mm", wraps=torch.mm) as products:
            dx, dw = torch.autograd.grad(got, (hidden, weight), dy)
        assert products.call_count == (2 if dy.any() else 0)
        assert not dx[dy == 0].count_nonzero()
        torch.testing.assert_close((dx, dw), expected)
    scores = active_linear_logprobs(hidden, weight, targets)
    clamped = clamp_negative_advantage_logps(scores[None], torch.tensor([-1.0]), scores[1].item())
    (dx,) = torch.autograd.grad(clamped.sum(), hidden)
    assert dx[1].count_nonzero()


def test_head_chunking_and_transformed_fallback():
    torch.manual_seed(947)
    trainer = _stub_trainer()
    x = torch.randn(7, 12, requires_grad=True)
    w = torch.randn(32, 12, requires_grad=True)
    targets = torch.arange(7)
    with (
        patch.object(scoring, "_ACTIVE_LOGPROBS_SEQ_CHUNK", 3),
        patch.object(scoring, "active_linear_logprobs", wraps=active_linear_logprobs) as compact,
    ):
        for head, expected_calls in (
            (HeadProjector(w, None, (), HeadTransform(), False), 3),
            (HeadProjector(w, None, (), HeadTransform(softcap=2.0), False), 0),
            (HeadProjector(w, torch.ones(32), (), HeadTransform(), False), 0),
        ):
            compact.reset_mock()
            scores = trainer._project_active_token_logps(head, x, targets)
            assert compact.call_count == expected_calls
            with env_pinned("HALO_GRPO_HEAD_COMPACTION", "0"):
                ref = trainer._project_active_token_logps(head, x, targets)
            torch.testing.assert_close(scores, ref, rtol=0, atol=0)
            dy = torch.tensor([0.0, 0, 0, 1, 0, -1, 1])
            torch.testing.assert_close(torch.autograd.grad(scores, (x, w), dy), torch.autograd.grad(ref, (x, w), dy))


def _product(a, b, *, weight_grad=False, valid_rows=None, destination=None):
    if weight_grad:
        if valid_rows is not None:
            a, b = a[:valid_rows], b[:valid_rows]
        a = a.t()
    return torch.mm(a, b, out=destination)


@pytest.mark.parametrize("packed", [False, True])
def test_only_mlp_gradients_use_fp8_and_checkpoint_recompute_keeps_bf16_forward(packed):
    torch.manual_seed(179)
    model = _model(1).bfloat16()
    backbone = model.model
    with (
        _varlen_backend(True),
        env_pinned("HALO_QWEN3_BWD_MLP_FP8", "1"),
        env_pinned("HALO_QWEN3_FP8_LINEAR", "0"),
        patch.object(qa, "require_fp8_linear") as check,
        patch.object(fp8, "_partitioned_product", side_effect=_product) as product,
        patch.object(cg, "fp8_linear", side_effect=AssertionError("full FP8 projection")),
    ):
        batch = 3 if packed else 1
        ids = torch.randint(0, model.config.vocab_size, (1, 17))
        segments = cg.Qwen3Segments(torch.tensor([0, 6, 9, 17], dtype=torch.int32), 8) if packed else None
        positions = torch.cat([torch.arange(n) for n in (6, 3, 8)])[None] if packed else None
        dy = torch.randn_like(backbone.embed_tokens(ids))
        params = tuple(backbone.parameters())
        for checkpoint in (False, True):
            if checkpoint:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            with env_pinned("HALO_QWEN3_BWD_MLP_FP8", "0"):
                qa.configure_qwen3_offline(model, batch_size=batch)
                ref = qa._single_row_decoder(
                    backbone, ids, position_ids=positions, segments=segments
                ).last_hidden_state
                ref_grads = torch.autograd.grad(ref, params, dy)
            check.reset_mock()
            qa.configure_qwen3_offline(model, batch_size=batch)
            assert check.call_count == 2 and backbone._halo_fp8_weights is None
            assert not backbone._halo_fp8_linear and backbone._halo_bwd_mlp_fp8
            specs = qa._cuda_graph_layers(backbone.layers, packed=packed)
            product.reset_mock()
            got = qa._single_row_decoder(backbone, ids, position_ids=positions, segments=segments).last_hidden_state
            product.assert_not_called()
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            grads = torch.autograd.grad(got, params, dy)
            torch.testing.assert_close(grads, ref_grads, atol=0, rtol=0)
            # Each MLP product reads G twice. QKV and attention output have different shapes.
            assert [call.args[0].size(1) for call in product.call_args_list] == [32, 32, 96, 96]
            assert [call.kwargs.get("weight_grad", False) for call in product.call_args_list] == [False, True] * 2
            assert product.call_args_list[0].args[1].data_ptr() == specs[0].weights[10].data_ptr()
            assert product.call_args_list[2].args[1].data_ptr() == specs[0].gate_up_slab.data_ptr()


def test_backward_only_capture_refreshes_dense_live_length():
    model = _model(1).bfloat16()
    backbone = model.model
    with (
        _varlen_backend(True),
        _cpu_graphs(),
        env_pinned("HALO_QWEN3_BWD_MLP_FP8", "1"),
        env_pinned("HALO_QWEN3_FP8_LINEAR", "0"),
        patch.object(qa, "require_fp8_linear"),
        patch.object(fp8, "_partitioned_product", side_effect=_product) as product,
    ):
        qa.configure_qwen3_offline(model, batch_size=1)
        graph = backbone._halo_cuda_graph_decoder
        bucket = graph.buckets[384]
        assert any(call.kwargs.get("valid_rows") is bucket.valid_rows for call in product.call_args_list)
        product.reset_mock()
        for tokens in (361, 263):
            ids = torch.randint(0, model.config.vocab_size, (1, tokens))
            output = qa._single_row_decoder(backbone, ids).last_hidden_state
            assert bucket.valid_rows.item() == tokens
            output.sum().backward()
            assert not bucket.static_dout[:, tokens:].count_nonzero()
            backbone.zero_grad(set_to_none=True)


def test_interpreted_partitioned_products_indexed_softmax_and_clipping_tails():
    interpreter = pytest.importorskip("triton.runtime.interpreter")
    if not hasattr(interpreter.InterpretedFunction, "run"):
        pytest.skip("The local Triton build has no CPU interpreter.")
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fp8_linear import fp8_backward_linear
from halo.kernels.active_logprobs import _score_rows, _logits_gradient
from halo.trainers.parallelism.grad_clipping import _grad_sum_squares_kernel

# Separate scales are essential on both sides of each 128-element boundary.
x = torch.zeros((131, 16), dtype=torch.bfloat16)
w = torch.zeros((144, 16), dtype=x.dtype)
g = torch.zeros((131, 144), dtype=x.dtype)
p = 2.**-16
x[0], x[128], x[130] = 7*p, 7, 2.**24
w[0], w[128] = 7*p, 7
g[0,0], g[0,128], g[128,0], g[128,128] = 7, 7*p, 7*p, 7*p*p
x.requires_grad_()
w.requires_grad_()
dst = torch.full_like(w, float("nan"))
y = fp8_backward_linear(x, w, dst, torch.tensor(130, dtype=torch.int32))
dx, dw = torch.autograd.grad(y, (x, w), g)
torch.testing.assert_close((y, dx, dw), (x @ w.T, g @ w, g.T @ x), rtol=0, atol=0)
assert dw.data_ptr() == dst.data_ptr()

torch.manual_seed(701)
for vocab in (13, 4097):
    logits = torch.randn(6, vocab)
    targets = torch.tensor([0, 3, 0, 7, vocab-1, 2, 1])[1:]
    grad = torch.tensor([0., -3., 0., 1., 2., 0.])
    live = grad.nonzero().flatten()
    logps, z = _score_rows(logits, targets)
    dense = _logits_gradient(logits, targets, z, grad)
    compact = _logits_gradient(logits, targets, z, grad, live)
    torch.testing.assert_close(compact, dense[live], rtol=0, atol=0)
    ref = torch.log_softmax(logits, -1)[torch.arange(6), targets]
    torch.testing.assert_close(logps, ref, rtol=0, atol=3e-6)

base = torch.arange(4113).remainder(7).bfloat16()
partials = torch.full((2,), float("nan"))
_grad_sum_squares_kernel[(2,)](base, torch.tensor([0, 4113, 0]), torch.tensor([0, 0]), partials, TILE=4096)
assert torch.equal(partials, torch.stack([row.float().square().sum() for row in base.split(4096)]))
print("PRODUCTS:")
"""
    assert probe_findings(probe, "PRODUCTS:") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
