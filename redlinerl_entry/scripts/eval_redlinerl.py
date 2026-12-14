#!/usr/bin/env python3
"""3-Seed RedlineRL Benchmark Evaluator for Base vs Post-Trained `Muse-Glimmer-30B`.

Supports:
- Single-GPU batched evaluation OR automatic multi-GPU data-parallel evaluation (`--auto-multi-gpu`)
  across up to 8 GPUs (each A100-80GB runs an independent shard of test items).
- Deterministic `--oracle-smoke` CPU preflight grading unchanged copies (0.0%), naive boilerplate
  rewrites (0.0%), dumb regex scripts (0.0%), and gold surgical redlines (100.0%).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.inference import (  # noqa: E402
    DEFAULT_MUSE_GLIMMER_MODEL,
    DEFAULT_MUSE_GLIMMER_REVISION,
    generate_muse_glimmer_batch,
    load_muse_glimmer_for_inference,
)
from redlinerl.prompts import build_redline_messages  # noqa: E402
from redlinerl.schemas import CLAUSE_FAMILIES, RedlineClauseItem, load_items_jsonl  # noqa: E402
from redlinerl.verifier import verify_redline_prediction  # noqa: E402


def _naive_regex_baseline(clause: str) -> str:
    out = clause
    out = re.sub(r"\b[123]\s+months\b", "12 months", out)
    out = re.sub(r"\b(30|45|60|90|120|180)\s+days\b", "0 days", out)
    out = re.sub(r"\b(72|96|120|168)\s+hours\b", "48 hours", out)
    out = re.sub(r"\b(12|14|15|18|20|22)%", "5%", out)
    out = re.sub(r"\b(24|36)[\s-]month\b", "12-month", out)
    return out


def compute_deterministic_baselines(items: list[RedlineClauseItem]) -> dict[str, float]:
    """Verify non-AI script baselines (unchanged, naive boilerplate, dumb regex) and gold oracle on `items`."""
    n = float(max(1, len(items)))
    unchanged_ok = 0
    boiler_ok = 0
    regex_ok = 0
    gold_ok = 0
    for it in items:
        if verify_redline_prediction(
            it, json.dumps({"redlined_clause": it.original_clause, "rationale": "Retained original language unchanged."})
        ).strict_pass:
            unchanged_ok += 1
        if verify_redline_prediction(
            it,
            json.dumps(
                {
                    "redlined_clause": it.naive_boilerplate_rewrite,
                    "rationale": "Replaced counterparty clause wholesale with pre-approved counsel rider template.",
                }
            ),
        ).strict_pass:
            boiler_ok += 1
        if verify_redline_prediction(
            it,
            json.dumps(
                {
                    "redlined_clause": _naive_regex_baseline(it.original_clause),
                    "rationale": "Applied deterministic numeric substitution patterns across the clause text.",
                }
            ),
        ).strict_pass:
            regex_ok += 1
        if verify_redline_prediction(
            it, json.dumps({"redlined_clause": it.gold_surgical_redline, "rationale": it.gold_rationale})
        ).strict_pass:
            gold_ok += 1

    return {
        "unchanged_clause_pass_rate": round(unchanged_ok / n, 4),
        "naive_boilerplate_pass_rate": round(boiler_ok / n, 4),
        "dumb_regex_script_pass_rate": round(regex_ok / n, 4),
        "gold_surgical_oracle_pass_rate": round(gold_ok / n, 4),
    }


def _aggregate_records(
    records_by_seed: dict[int, list[dict[str, Any]]],
    *,
    base_model: str,
    adapter_dir: str | None,
    items: list[RedlineClauseItem],
    elapsed_seconds: float,
) -> dict[str, Any]:
    seeds = sorted(records_by_seed.keys())
    per_seed_summary: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    for seed in seeds:
        recs = sorted(records_by_seed[seed], key=lambda r: r["item_id"])
        all_records.extend(recs)
        n = float(max(1, len(recs)))
        per_seed_summary[str(seed)] = {
            "num_items": len(recs),
            "strict_clause_pass_count": sum(1 for r in recs if r["strict_pass"]),
            "strict_clause_pass_rate": round(sum(1 for r in recs if r["strict_pass"]) / n, 4),
            "gate1_surgical_edit_rate": round(sum(1 for r in recs if r["gate1_passed"]) / n, 4),
            "gate2_context_preservation_rate": round(sum(1 for r in recs if r["gate2_passed"]) / n, 4),
            "gate3_trap_elimination_rate": round(sum(1 for r in recs if r["gate3_passed"]) / n, 4),
            "gate4_structural_integrity_rate": round(sum(1 for r in recs if r["gate4_passed"]) / n, 4),
            "json_valid_rate": round(sum(1 for r in recs if r["json_valid"]) / n, 4),
            "mean_shaped_reward": round(sum(r["shaped_reward"] for r in recs) / n, 4),
            "mean_word_edit_ratio": round(sum(r["word_edit_ratio"] for r in recs) / n, 4),
        }

    total_n = float(max(1, len(all_records)))
    per_family: dict[str, float] = {}
    for fam in CLAUSE_FAMILIES:
        fam_recs = [r for r in all_records if r["family"] == fam]
        if fam_recs:
            per_family[fam] = round(sum(1 for r in fam_recs if r["strict_pass"]) / float(len(fam_recs)), 4)

    return {
        "benchmark": "RedlineRL",
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "seeds": seeds,
        "num_test_items": len(items),
        "total_rollouts": len(all_records),
        "strict_clause_pass_count": sum(1 for r in all_records if r["strict_pass"]),
        "strict_clause_pass_rate": round(sum(1 for r in all_records if r["strict_pass"]) / total_n, 4),
        "gate1_surgical_edit_rate": round(sum(1 for r in all_records if r["gate1_passed"]) / total_n, 4),
        "gate2_context_preservation_rate": round(sum(1 for r in all_records if r["gate2_passed"]) / total_n, 4),
        "gate3_trap_elimination_rate": round(sum(1 for r in all_records if r["gate3_passed"]) / total_n, 4),
        "gate4_structural_integrity_rate": round(sum(1 for r in all_records if r["gate4_passed"]) / total_n, 4),
        "json_valid_rate": round(sum(1 for r in all_records if r["json_valid"]) / total_n, 4),
        "mean_shaped_reward": round(sum(r["shaped_reward"] for r in all_records) / total_n, 4),
        "mean_word_edit_ratio": round(sum(r["word_edit_ratio"] for r in all_records) / total_n, 4),
        "per_family_strict_pass_rate": per_family,
        "per_seed": per_seed_summary,
        "script_baselines": compute_deterministic_baselines(items),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "records": all_records,
    }


def _evaluate_single_worker(
    items: list[RedlineClauseItem],
    *,
    base_model: str,
    revision: str | None,
    adapter_dir: str | None,
    seeds: list[int],
    batch_size: int,
    reasoning_effort: str,
    temperature: float,
    max_new_tokens: int,
) -> dict[int, list[dict[str, Any]]]:
    model, tokenizer, stop_ids = load_muse_glimmer_for_inference(
        base_model,
        revision=revision,
        adapter_dir=adapter_dir,
    )
    convs = [build_redline_messages(it) for it in items]
    records_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}

    for seed in seeds:
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            batch_convs = convs[start : start + batch_size]
            gens = generate_muse_glimmer_batch(
                model,
                tokenizer,
                stop_ids,
                batch_convs,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                seed=seed * 10007 + start,
            )
            for it, gen in zip(batch_items, gens, strict=True):
                verdict = verify_redline_prediction(it, gen["raw_completion"])
                records_by_seed[seed].append(
                    {
                        "seed": seed,
                        "item_id": it.item_id,
                        "template_id": it.template_id,
                        "family": it.family,
                        "strict_pass": verdict.strict_pass,
                        "shaped_reward": verdict.shaped_reward,
                        "word_edit_ratio": verdict.word_edit_ratio,
                        "json_valid": verdict.json_valid,
                        "gate1_passed": verdict.gate1_surgical_edit.passed,
                        "gate2_passed": verdict.gate2_context_preservation.passed,
                        "gate3_passed": verdict.gate3_trap_elimination.passed,
                        "gate4_passed": verdict.gate4_structural_integrity.passed,
                        "failure_codes": verdict.failure_codes,
                        "num_generated_tokens": gen["num_generated_tokens"],
                        "redlined_clause": verdict.extracted_redline,
                        "rationale": verdict.extracted_rationale,
                    }
                )
    return records_by_seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Base or Post-Trained Muse-Glimmer-30B on RedlineRL.")
    ap.add_argument("--base-model", default=DEFAULT_MUSE_GLIMMER_MODEL)
    ap.add_argument("--revision", default=DEFAULT_MUSE_GLIMMER_REVISION)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--eval-file", type=Path, default=ENTRY_ROOT / "data" / "redlinerl_bench" / "test.jsonl")
    ap.add_argument("--max-items", type=int, default=0, help="0 = evaluate full split")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--auto-multi-gpu", action="store_true", help="Shard automatically across visible CUDA devices")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--worker-raw-out", type=Path, default=None)
    ap.add_argument("--oracle-smoke", action="store_true", help="Run CPU oracle & baseline verification")
    ap.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "eval_redlinerl.json")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    all_items = load_items_jsonl(args.eval_file)
    if args.max_items > 0:
        all_items = all_items[: args.max_items]

    if args.oracle_smoke:
        baselines = compute_deterministic_baselines(all_items)
        out = {
            "mode": "oracle_smoke",
            "eval_file": str(args.eval_file),
            "num_test_items": len(all_items),
            "seeds": seeds,
            "script_baselines": baselines,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        assert baselines["unchanged_clause_pass_rate"] == 0.0
        assert baselines["naive_boilerplate_pass_rate"] == 0.0
        assert baselines["dumb_regex_script_pass_rate"] == 0.0
        assert baselines["gold_surgical_oracle_pass_rate"] == 1.0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0

    # Sub-worker mode when spawned by --auto-multi-gpu
    if args.worker_raw_out is not None:
        shard_items = [it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_id]
        recs = _evaluate_single_worker(
            shard_items,
            base_model=args.base_model,
            revision=args.revision,
            adapter_dir=args.adapter_dir,
            seeds=seeds,
            batch_size=args.batch_size,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
        args.worker_raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.worker_raw_out.write_text(
            json.dumps({str(k): v for k, v in recs.items()}),
            encoding="utf-8",
        )
        return 0

    import torch

    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_env:
        gpu_ids = [g.strip() for g in visible_env.split(",") if g.strip()]
    else:
        gpu_ids = [str(i) for i in range(torch.cuda.device_count())]

    if args.auto_multi_gpu and len(gpu_ids) > 1 and len(all_items) >= len(gpu_ids):
        num_workers = min(len(gpu_ids), len(all_items))
        with tempfile.TemporaryDirectory(prefix="redlinerl_eval_shards_") as tmp_dir:
            procs: list[tuple[int, subprocess.Popen[str], Path]] = []
            for wid in range(num_workers):
                shard_out = Path(tmp_dir) / f"shard_{wid}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--base-model",
                    args.base_model,
                    "--revision",
                    args.revision or "",
                    "--eval-file",
                    str(args.eval_file),
                    "--max-items",
                    str(args.max_items),
                    "--batch-size",
                    str(args.batch_size),
                    "--seeds",
                    args.seeds,
                    "--temperature",
                    str(args.temperature),
                    "--reasoning-effort",
                    args.reasoning_effort,
                    "--max-new-tokens",
                    str(args.max_new_tokens),
                    "--num-shards",
                    str(num_workers),
                    "--shard-id",
                    str(wid),
                    "--worker-raw-out",
                    str(shard_out),
                ]
                if args.adapter_dir:
                    cmd.extend(["--adapter-dir", args.adapter_dir])
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[wid]
                procs.append((wid, subprocess.Popen(cmd, env=env, text=True), shard_out))

            merged_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}
            for wid, proc, shard_out in procs:
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"Eval shard worker {wid} exited with code {rc}")
                raw_shard = json.loads(shard_out.read_text(encoding="utf-8"))
                for s in seeds:
                    merged_by_seed[s].extend(raw_shard[str(s)])
    else:
        merged_by_seed = _evaluate_single_worker(
            all_items,
            base_model=args.base_model,
            revision=args.revision,
            adapter_dir=args.adapter_dir,
            seeds=seeds,
            batch_size=args.batch_size,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )

    report = _aggregate_records(
        merged_by_seed,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        items=all_items,
        elapsed_seconds=time.monotonic() - t0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "records"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
