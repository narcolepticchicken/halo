"""Nemotron-H scan gradients and backward timings on one GPU (--scan-only), plus DeepEP checkpoint replay on eight."""

import argparse
import math
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.callbacks.balancing import BalancingBiasCallback, apply_balancing_mode
from halo.callbacks.gradient_checkpointing_plan import configure_nemotron_checkpointing
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_pinned
from halo.kernels.mamba_chunk_scan import mamba_grouped_chunk_scan
from halo.models.families.nemotron_h import (
    estimate_nemotron_layer_activation_bytes,
    maybe_relax_nemotron_checkpointing,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.distributed import pin_deterministic_ep_dispatch
from tests.common.ep_reference import ep_layers, random_token_batch, sweep_ep_grads
from tests.common.harness import gpu_test_main
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import cos_sim, fro_rel_err, relative_l2
from tests.common.tiny_models import TINY_MOE_FAMILIES, fill_release_scale_bias, tiny_family_model


def _recurrence(x, dt, a, b, c, d, bias, state, seq):
    """Token-by-token reference with no chunk or tile boundaries."""
    b, c = (v.repeat_interleave(x.size(2) // v.size(2), dim=2) for v in (b, c))
    delta = F.softplus(dt + bias)
    outputs = []
    for t in range(x.size(1)):
        if t:
            state = state * (seq[:, t] == seq[:, t - 1])[:, None, None, None]
        carry = (delta[:, t] * a).exp()
        update = x[:, t] * delta[:, t, :, None]
        state = state * carry[..., None, None] + update.unsqueeze(-1) * b[:, t, :, None, :]
        outputs.append((state * c[:, t, :, None, :]).sum(-1) + d[:, None] * x[:, t])
    return torch.stack(outputs, dim=1), state


def _small_decay_check(device):
    """A unit self-score and a much larger interval in the same column must each leave the tiny decay intact."""
    x = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], device=device).view(1, 3, 2, 1)
    dt = torch.tensor([[[1.0, 1.0], [25 * math.log(2), 2**-27], [1.0, 1.0]]], device=device)
    a = torch.full((2,), -1.0, device=device, requires_grad=True)
    bc = torch.ones((1, 3, 1, 1), device=device)
    zero = torch.zeros_like(a)
    out, _ = mamba_grouped_chunk_scan(x, dt, a, bc, bc, 32, zero, zero, None, False, (0.0, float("inf")))
    (grad,) = torch.autograd.grad(out[0, 1].sum() + out[0, 2, 1, 0] * 2**-25, a)
    expected = torch.tensor([25 * math.log(2) * 2**-25, 2**-27 + math.exp(-1) * 2**-25], device=device)
    return torch.allclose(grad, expected, rtol=1e-5, atol=0)


def _scan_checks(device, *, timed):
    config = nemotron_h_lightning_config()
    length, chunk = (8192 if timed else 193), config["chunk_size"]
    heads, width = (config["mamba_num_heads"], config["mamba_head_dim"]) if timed else (8, 32)
    groups, state = (config["n_groups"], config["ssm_state_size"]) if timed else (2, 32)
    gen = torch.Generator(device=device).manual_seed(532)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, device=device)

    inputs = (
        draw(1, length, heads, width),
        draw(1, length, heads) - 2,
        -torch.linspace(0.05, 1.25, heads, device=device),
        draw(1, length, groups, state),
        draw(1, length, groups, state),
        torch.ones(heads, device=device),
        draw(heads) * 0.25,
    )
    upstream = (draw(*inputs[0].shape),)
    seq = None
    if not timed:
        inputs += (draw(1, heads, width, state),)
        upstream += (draw(*inputs[-1].shape),)
        pos = torch.arange(length, device=device)[None]
        seq = (pos >= 17).int() + (pos >= 159).int()
    inputs = tuple(v.requires_grad_() for v in inputs)
    checks, metrics = {}, {}
    runs = []
    for precision in ("ieee", "tf32"):
        with env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", precision):
            out, final = mamba_grouped_chunk_scan(
                *inputs[:5],
                chunk,
                *inputs[5:7],
                None if timed else inputs[-1],
                True,
                (0.0, float("inf")),
                seq,
                return_final_states=not timed,
            )
            outputs = (out,) if timed else (out, final)
            if not timed and precision == "ieee":
                (dt_grad,) = torch.autograd.grad(out[:, :17].sum(), inputs[1], retain_graph=True)
                checks["packed_decay_isolated"] = bool(dt_grad[:, :17].any()) and not bool(dt_grad[:, 17:].any())
            grads = torch.autograd.grad(outputs, inputs, upstream, retain_graph=timed)
            if timed:
                samples = []
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(5):
                    start.record()
                    torch.autograd.grad(outputs, inputs, upstream, retain_graph=True)
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end))
                metrics[f"{precision}_8k_bwd_ms"] = statistics.median(samples)
            runs.append((tuple(v.detach() for v in outputs), grads))
    (actual, ieee), (probe, tf32) = runs
    case = "8k" if timed else "packed"
    checks[f"{case}_forward_bitwise"] = all(torch.equal(v, w) for v, w in zip(actual, probe, strict=True))
    checks[f"{case}_precision_changes_dx"] = not torch.equal(ieee[0], tf32[0])
    names = ("x", "dt", "A", "B", "C", "D", "bias") + (() if timed else ("initial",))
    for name, grad, ref in zip(names, tf32, ieee, strict=True):
        cosine = cos_sim(grad, ref, label=name)
        metrics[f"{case}_{name}_cos"] = cosine
        checks[f"{case}_{name}_cos"] = cosine > 0.9999
    if timed:
        metrics["8k_bwd_speedup"] = metrics["ieee_8k_bwd_ms"] / metrics["tf32_8k_bwd_ms"]
    else:
        reference_inputs = tuple(v.detach().double().requires_grad_() for v in inputs)
        expected = _recurrence(*reference_inputs, seq)
        gradients = torch.autograd.grad(expected, reference_inputs, tuple(v.double() for v in upstream))
        for name, value, ref in zip(("out", "state", *names), (*actual, *ieee), (*expected, *gradients), strict=True):
            error = fro_rel_err(value, ref)
            metrics[f"{name}_fro"] = error
            checks[f"{name}_fro"] = error <= 1e-5
    return checks, metrics


def _ep_checks(ctx):
    """Collectively check the bitmap before dispatch, then compare reentrant replay with mixed and fully saved layers."""
    pin_deterministic_ep_dispatch()
    ctx.broadcast_seed(1234)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["nemotron_h"],
        overrides={"moe_latent_size": None, "layers_block_type": ["moe", "mamba", "moe"], "chunk_size": 32},
    ).bfloat16()
    fill_release_scale_bias(model)
    pc = ParallelismConfig(ep_size=8, fp32_grad_reduce=True)
    apply_ep_layers(model.to(ctx.device).train(), pc.ep_config())
    apply_balancing_mode(model, "bias_update", is_moe=True)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    configure_nemotron_checkpointing(model)
    layers, routers = model.base_model.layers, ep_layers(model)
    passes = {layer.mixer: [] for layer in layers}
    for mixer in passes:
        mixer.register_forward_pre_hook(lambda module, _: passes[module].append(torch.is_grad_enabled()))
    checks = {"ep8": len(routers) == 2 and all(r.ep_size == 8 for r in routers)}
    tokens, max_tokens = 64 + ctx.rank, 64 + ctx.world_size - 1
    ids, labels = random_token_batch(model.config.vocab_size, 1, tokens, ctx.device, seed=100 + ctx.rank)
    mamba_cost = estimate_nemotron_layer_activation_bytes(model.config, layers[1], max_tokens)
    moe_cost = estimate_nemotron_layer_activation_bytes(model.config, layers[0], max_tokens)
    ample = 1 << 30
    callback = BalancingBiasCallback()
    callback.on_train_begin(None, None, None, model=model)
    before = torch.stack([r.balancing_biases for r in routers])
    baselines = None
    for case, budget, expected in (
        ("checkpointed", 0, [1, 1, 1]),
        ("mamba", mamba_cost + moe_cost - 1, [1, 0, 1]),
        ("mixed", mamba_cost + moe_cost, [0, 0, 1]),
        ("all", ample, [0, 0, 0]),
    ):
        model.zero_grad(set_to_none=True)
        free = budget if ctx.rank == 0 else ample
        with maybe_relax_nemotron_checkpointing(
            model, tokens, device=ctx.device, mem_info_fn=lambda _, free=free: (free, ample), reserve_bytes=0
        ):
            flags = torch.tensor([int(layer.gradient_checkpointing) for layer in layers], device=ctx.device)
            dist.all_reduce(flags)
            assert flags.tolist() == [v * ctx.world_size for v in expected], (case, flags)
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        checks[f"{case}_restored"] = all(layer.gradient_checkpointing for layer in layers)
        loss.backward()
        sweep_ep_grads(model)
        checks[f"{case}_replay"] = all(
            events == ([False, True] if checkpointed else [True])
            for events, checkpointed in zip(passes.values(), expected, strict=True)
        )
        for events in passes.values():
            events.clear()
        counts = torch.stack([r.expert_load_counter for r in routers])
        checks[f"{case}_one_load"] = bool((counts.sum(1) == tokens * model.config.num_experts_per_tok).all())
        grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
        if baselines is None:
            baselines = loss.detach(), grads, counts
        else:
            ref_loss, ref_grads, ref_counts = baselines
            checks[f"{case}_loss"] = torch.equal(loss, ref_loss) and bool(loss.isfinite())
            checks[f"{case}_grads"] = relative_l2(grads, ref_grads) <= 1e-5
            checks[f"{case}_load"] = torch.equal(counts, ref_counts)
        global_counts = counts.clone()
        dist.all_reduce(global_counts)
        update = callback.update_rate * (global_counts.mean(dim=1, keepdim=True) - global_counts).sign()
        callback.on_step_end(None, SimpleNamespace(global_step=1), None, model=model)
        after = torch.stack([r.balancing_biases for r in routers])
        checks[f"{case}_one_bias_update"] = not torch.equal(before, after) and torch.equal(after, before + update)
        for router, bias in zip(routers, before, strict=True):
            router.balancing_biases.copy_(bias)
    return checks


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    @gpu_test_main(exact_world_size=1 if args.scan_only else 8, prefix="nemotron_ep8_mamba")
    def run(ctx):
        checks, metrics = _scan_checks(ctx.device, timed=False)
        with env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee"):
            checks["small_decay"] = _small_decay_check(ctx.device)
        if args.scan_only:
            timed_checks, times = _scan_checks(ctx.device, timed=True)
            checks.update(timed_checks)
            metrics.update(times)
        else:
            with (
                env_pinned("HALO_NEMOTRON_AUTO_CHECKPOINT_RELAX", "1"),
                env_pinned("HALO_NEMOTRON_SCAN_BWD_PRECISION", "ieee"),
            ):
                checks.update(_ep_checks(ctx))
        return {"checks": checks, "metrics": metrics}

    run()


if __name__ == "__main__":
    main()
