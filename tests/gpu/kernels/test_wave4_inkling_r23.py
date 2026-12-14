from __future__ import annotations

import functools
import logging
import os
import time
import traceback
import warnings
from types import SimpleNamespace

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

import halo.models.families.inkling2_graph as _ig
from halo.distributed.expert_parallel.families.inkling2 import install_inkling2_fp8_experts
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.lowp.frozen_fp8 import (
    cast_fp8_rows,
    fp8_grouped_dgrad,
    fp8_grouped_dgrad_via_transpose,
    transpose_fp8_3d,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches, install_inkling2_projections
from halo.models.gradient_checkpointing_plan import LoopedSacPlan
from halo.trainers.sft import LoopedSacController
from tests.common.inkling2 import excite_messages, tiny_inkling2_loop_config
from tests.common.parallelism import single_process_ep_config


def _bench(fn, warmup: int = 4, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _build_lora_loop_model(dev: torch.device, seed: int = 230) -> Inkling2LoopForConditionalGeneration:
    torch.manual_seed(seed)
    register_inkling2_relative_flex()
    cfg = tiny_inkling2_loop_config()
    cfg.text_config._attn_implementation = INKLING2_RELATIVE_FLEX if dev.type == "cuda" else "eager"
    base = Inkling2LoopForConditionalGeneration(cfg).to(device=dev, dtype=torch.bfloat16)
    excite_messages(base)
    apply_ep_layers(
        base,
        single_process_ep_config(use_grouped_gemm=(dev.type == "cuda"), experts_fsdp_managed=False),
    )
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    peft_model = get_peft_model(base, lora_cfg)
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
                p.requires_grad_(True)
            elif "lora_" in name:
                p.requires_grad_(True)
    install_inkling2_projections(peft_model)
    if dev.type == "cuda":
        install_inkling2_fp8_experts(peft_model)
    return peft_model


def _reset_runners(model: nn.Module) -> None:
    for mod in model.modules():
        runner = getattr(mod, "_halo_graph_runner", None)
        if runner is not None:
            runner.reset()


def _attach_sac(model: nn.Module, retain_all: bool) -> LoopedSacController:
    text_model = model.base_model.model.model.language_model
    layers = text_model.layers
    for layer in layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=True
        )

    ctrl = LoopedSacController(model)
    n_visits = len(ctrl.schedule)
    retain_visits = (True,) * n_visits if retain_all else tuple(i % 2 == 0 for i in range(n_visits))
    ctrl.preflight = SimpleNamespace(
        force_full_checkpoint=False,
        offload_checkpoint_inputs=False,
        budget_bytes=1 << 30,
    )
    ctrl.plan = LoopedSacPlan(
        retain_visits=retain_visits,
        predicted_peak_bytes=1 << 20,
        budget_bytes=1 << 30,
        retained_count=sum(retain_visits),
        offload_checkpoint_inputs=False,
        retain_attention=(False,) * n_visits,
    )
    ctrl.ensure_wrapped()
    for mod in text_model.modules():
        runner = getattr(mod, "_halo_graph_runner", None)
        if runner is not None:
            runner.attach_sac_controller(ctrl)
    return ctrl


def _run_step(
    model: nn.Module,
    ctrl: LoopedSacController | None,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    force_step: int | None = None,
    ac_cache_enabled: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.train()
    model.zero_grad(set_to_none=True)
    if ctrl is not None:
        ctrl._visit_cursor = 0
        if force_step is not None:
            ctrl._shape_step_count = force_step
    text_model = model.base_model.model.model.language_model
    embeds = text_model.embed_tokens(input_ids).detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=ac_cache_enabled):
        out = text_model(inputs_embeds=embeds, position_ids=position_ids, use_cache=False)
        loss = out.last_hidden_state[:, :-1, :].float().square().mean()
    loss.backward()
    grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    grads["_embeds"] = embeds.grad.detach().clone()
    return loss.detach(), grads


def _verify_parity_mode(dev: torch.device, retain_all: bool) -> float:
    eager_model = _build_lora_loop_model(dev, seed=230)
    graph_model = _build_lora_loop_model(dev, seed=230)

    eager_ctrl = _attach_sac(eager_model, retain_all=True)
    graph_ctrl = _attach_sac(graph_model, retain_all=retain_all)
    _reset_runners(eager_model)
    _reset_runners(graph_model)

    S = 512
    x1 = torch.randint(0, 500, (1, S), device=dev)
    p1 = torch.arange(S, device=dev).unsqueeze(0)
    x2 = torch.randint(0, 500, (1, S), device=dev)
    p2 = torch.cat([torch.arange(256, device=dev), torch.arange(256, device=dev)]).unsqueeze(0)

    os.environ["HALO_INKLING_CUDA_GRAPH"] = "0"
    loss_e1, grad_e1 = _run_step(eager_model, eager_ctrl, x1, p1, force_step=5, ac_cache_enabled=False)
    loss_e2, grad_e2 = _run_step(eager_model, eager_ctrl, x2, p2, force_step=6, ac_cache_enabled=False)

    if not retain_all:
        # Verify eager non-reentrant matches un-checkpointed ground truth:
        eager_nr_ctrl = _attach_sac(eager_model, retain_all=False)
        tok_e = _ig._IN_GRAPH_CAPTURE.set(True)
        try:
            loss_enr, grad_enr = _run_step(eager_model, eager_nr_ctrl, x1, p1, force_step=5, ac_cache_enabled=False)
        finally:
            _ig._IN_GRAPH_CAPTURE.reset(tok_e)
        enr_rel = max(
            (grad_e1[k].float() - grad_enr[k].float()).norm().item() / max(grad_e1[k].float().norm().item(), 1e-6)
            for k in grad_e1
        )
        assert enr_rel < 2e-3, f"eager non-reentrant vs nockpt fail: {enr_rel}"
        print(f"[R23 EAGER_NONRE_VS_NOCKPT] loss_rel={abs(loss_e1.item()-loss_enr.item())/max(abs(loss_e1.item()),1e-6):.2e} max_grad_rel={enr_rel:.2e}", flush=True)
        eager_ctrl = _attach_sac(eager_model, retain_all=True)

    os.environ["HALO_INKLING_CUDA_GRAPH"] = "1"
    for s in (1, 2, 3, 4):
        _run_step(graph_model, graph_ctrl, x1, p1, force_step=s)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss_g1, grad_g1 = _run_step(graph_model, graph_ctrl, x1, p1, force_step=5)
    torch.cuda.synchronize()
    cap_step_ms = (time.perf_counter() - t0) * 1000.0

    loss_g2, grad_g2 = _run_step(graph_model, graph_ctrl, x2, p2, force_step=6)

    for tag, le, lg, ge, gg in (
        (f"capture(retain_all={retain_all})", loss_e1, loss_g1, grad_e1, grad_g1),
        (f"replay(retain_all={retain_all})", loss_e2, loss_g2, grad_e2, grad_g2),
    ):
        loss_diff = abs(le.item() - lg.item()) / max(abs(le.item()), 1e-6)
        assert loss_diff < 5e-4, f"{tag} loss mismatch: {loss_diff}"
        max_g_rel = 0.0
        assert set(ge.keys()) == set(gg.keys()), f"{tag} missing grad keys"
        bad = []
        for k in ge:
            a, b = ge[k].float(), gg[k].float()
            rel = (a - b).norm().item() / max(a.norm().item(), 1e-6)
            max_g_rel = max(max_g_rel, rel)
            if rel >= 2e-3:
                cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
                bad.append((k, rel, a.norm().item(), b.norm().item(), cos))
        if bad:
            emb_rel = (ge["_embeds"].float() - gg["_embeds"].float()).norm().item() / max(ge["_embeds"].float().norm().item(), 1e-6)
            layer_rels = []
            for li in range(8):
                lbad = [r for k, r, *_ in bad if f".layers.{li}." in k]
                layer_rels.append(f"L{li}:{max(lbad):.4f}" if lbad else f"L{li}:OK")
            proj_rels = []
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias"):
                pbad = [r for k, r, *_ in bad if f".{pname}." in k]
                proj_rels.append(f"{pname}:{max(pbad):.4f}" if pbad else f"{pname}:OK")
            bad.sort(key=lambda x: -x[1])
            top2 = "; ".join(f"{k.split('language_model.')[-1]}:{r:.4e}(ne={ne:.2e},ng={ng:.2e},cos={c:.6f})" for k, r, ne, ng, c in bad[:2])
            print(
                f"[R23 DIAG {tag}] max={max_g_rel:.2e} bad={len(bad)}/{len(ge)} emb={emb_rel:.2e} | {' '.join(layer_rels)} | {top2}",
                flush=True,
            )
        else:
            print(f"[R23 GRAPH {tag}] loss_rel={loss_diff:.2e} max_grad_rel={max_g_rel:.2e} n_grads={len(ge)}", flush=True)
        assert loss_diff < 5e-4, f"[R23 {tag}] loss_diff={loss_diff:.4e}"
        assert max_g_rel < 2e-3, f"[R23 {tag}] max_g_rel={max_g_rel:.4e} bad={len(bad)}/{len(ge)}"

    # Verify same-key replay with different input_ids + optimizer step updates weights cleanly:
    x3 = torch.randint(0, 500, (1, S), device=dev)
    p3 = torch.arange(S, device=dev).unsqueeze(0)
    opt_e = torch.optim.AdamW([p for p in eager_model.parameters() if p.requires_grad], lr=1e-3)
    opt_g = torch.optim.AdamW([p for p in graph_model.parameters() if p.requires_grad], lr=1e-3)
    for m, g_dict in ((eager_model, grad_e1), (graph_model, grad_g1)):
        for n, p in m.named_parameters():
            if n in g_dict:
                p.grad = g_dict[n].clone()
    opt_e.step()
    opt_g.step()
    os.environ["HALO_INKLING_CUDA_GRAPH"] = "0"
    loss_e3, grad_e3 = _run_step(eager_model, eager_ctrl, x3, p3, force_step=6, ac_cache_enabled=False)
    os.environ["HALO_INKLING_CUDA_GRAPH"] = "1"
    loss_g3, grad_g3 = _run_step(graph_model, graph_ctrl, x3, p3, force_step=6)
    l3_diff = (loss_e3 - loss_g3).abs().item() / max(loss_e3.abs().item(), 1e-6)
    g3_rel = max(
        (grad_e3[k].float() - grad_g3[k].float()).norm().item() / max(grad_e3[k].float().norm().item(), 1e-6)
        for k in grad_e3
    )
    assert l3_diff < 5e-4 and g3_rel < 2e-3, f"[R23 STEP_REPLAY] l3_diff={l3_diff:.4e} g3_rel={g3_rel:.4e}"
    print(f"[R23 STEP_REPLAY retain_all={retain_all}] loss_rel={l3_diff:.2e} max_grad_rel={g3_rel:.2e}", flush=True)

    # Benchmark steady-state step: eager vs graph replay.
    os.environ["HALO_INKLING_CUDA_GRAPH"] = "0"
    eager_ms = _bench(lambda: _run_step(eager_model, eager_ctrl, x2, p2, force_step=6), warmup=2, iters=5)
    os.environ["HALO_INKLING_CUDA_GRAPH"] = "1"
    graph_ms = _bench(lambda: _run_step(graph_model, graph_ctrl, x2, p2, force_step=6), warmup=2, iters=5)
    print(
        f"[R23 SPEED retain_all={retain_all}] cap_step={cap_step_ms:.1f}ms eager={eager_ms:.2f}ms graph={graph_ms:.2f}ms ({eager_ms/graph_ms:.2f}x)",
        flush=True,
    )
    return eager_ms / graph_ms


def main() -> int:
    logging.basicConfig(level=logging.ERROR)
    orig_warn = warnings.showwarning
    acc_warnings: list[str] = []

    def _trace_warn(message, category, filename, lineno, file=None, line=None):
        if "AccumulateGrad" in str(message):
            frames = traceback.extract_stack(limit=10)
            locs = " -> ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in frames[:-1])
            acc_warnings.append(locs)
            print(f"[R23 WARN] AccumulateGrad at {locs}", flush=True)
        else:
            orig_warn(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = _trace_warn
    apply_inkling2_patches()
    dev = torch.device("cuda")
    print(f"[R23 GPU] {torch.cuda.get_device_name(dev)} SM={torch.cuda.get_device_capability(dev)}", flush=True)

    _verify_parity_mode(dev, retain_all=True)
    _verify_parity_mode(dev, retain_all=False)
    assert not acc_warnings, f"Unexpected AccumulateGrad warnings: {acc_warnings}"

    # Fixed dgrad direct vs via_transpose benchmark & parity check
    torch.manual_seed(231)
    E, M_TOT, K, N = 64, 4096, 2304, 1536
    counts = torch.full((E,), M_TOT // E, device=dev, dtype=torch.int32)
    ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    ids = torch.repeat_interleave(torch.arange(E, device=dev, dtype=torch.int32), counts)
    w_bf = torch.randn((E, N, K), device=dev, dtype=torch.bfloat16) * 0.02
    q_pairs = [cast_fp8_rows(w_bf[e]) for e in range(E)]
    w_q = torch.stack([p[0] for p in q_pairs]).contiguous()
    w_s = torch.stack([p[1] for p in q_pairs]).contiguous()
    w_t = transpose_fp8_3d(w_q)
    dy_bf = torch.randn((M_TOT, N), device=dev, dtype=torch.bfloat16)

    dy8, sy = cast_fp8_rows(dy_bf, ids, w_s)
    out_direct = fp8_grouped_dgrad(dy8, sy, w_q, ends)
    out_trans = fp8_grouped_dgrad_via_transpose(dy_bf, w_q, w_s, ends, ids, w_t=w_t)
    rel = (out_direct.float() - out_trans.float()).norm().item() / max(out_trans.float().norm().item(), 1e-6)
    ms_direct = _bench(lambda: fp8_grouped_dgrad(*cast_fp8_rows(dy_bf, ids, w_s), w_q, ends))
    ms_trans = _bench(lambda: fp8_grouped_dgrad_via_transpose(dy_bf, w_q, w_s, ends, ids, w_t=w_t))
    print(f"[R23 DGRAD] rel={rel:.5f} direct={ms_direct:.3f}ms via_transpose={ms_trans:.3f}ms", flush=True)
    assert rel < 0.05, f"dgrad parity fail: {rel}"

    print("RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
