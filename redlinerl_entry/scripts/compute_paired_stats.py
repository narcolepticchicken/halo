#!/usr/bin/env python3
"""Paired 90-clause bootstrap 95% CI and two-sided exact McNemar p-value for 3-seed RedlineRL evals."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import random
from typing import Any


def exact_mcnemar_two_sided(b01: int, b10: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs `(base=0,tuned=1)` vs `(base=1,tuned=0)`."""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def compute_paired_stats(base_path: Path, tuned_path: Path, *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    base_obj = json.loads(base_path.read_text(encoding="utf-8"))
    tuned_obj = json.loads(tuned_path.read_text(encoding="utf-8"))

    base_by_key = {(int(r["seed"]), str(r["item_id"])): r for r in base_obj["records"]}
    tuned_by_key = {(int(r["seed"]), str(r["item_id"])): r for r in tuned_obj["records"]}
    keys = sorted(set(base_by_key.keys()) & set(tuned_by_key.keys()))
    if len(keys) != len(base_by_key) or len(keys) != len(tuned_by_key):
        raise ValueError(f"Mismatched (seed, item_id) keys: base={len(base_by_key)}, tuned={len(tuned_by_key)}")

    # Group by clause `item_id` (90 independent clauses, each averaged over 3 seeds)
    clause_base: dict[str, list[float]] = defaultdict(list)
    clause_tuned: dict[str, list[float]] = defaultdict(list)

    rollout_b00 = rollout_b01 = rollout_b10 = rollout_b11 = 0
    for k in keys:
        b_ok = bool(base_by_key[k]["strict_pass"])
        t_ok = bool(tuned_by_key[k]["strict_pass"])
        clause_base[k[1]].append(1.0 if b_ok else 0.0)
        clause_tuned[k[1]].append(1.0 if t_ok else 0.0)
        if not b_ok and not t_ok:
            rollout_b00 += 1
        elif not b_ok and t_ok:
            rollout_b01 += 1
        elif b_ok and not t_ok:
            rollout_b10 += 1
        else:
            rollout_b11 += 1

    clause_ids = sorted(clause_base.keys())
    n_clauses = len(clause_ids)
    base_clause_means = [sum(clause_base[cid]) / len(clause_base[cid]) for cid in clause_ids]
    tuned_clause_means = [sum(clause_tuned[cid]) / len(clause_tuned[cid]) for cid in clause_ids]
    clause_diffs = [t - b for b, t in zip(base_clause_means, tuned_clause_means, strict=True)]

    # Clause-level majority pass (>=2/3 seeds) exact McNemar as well as rollout-level exact McNemar
    maj_b01 = sum(1 for b, t in zip(base_clause_means, tuned_clause_means, strict=True) if b < 0.5 and t > 0.5)
    maj_b10 = sum(1 for b, t in zip(base_clause_means, tuned_clause_means, strict=True) if b > 0.5 and t < 0.5)

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n_clauses) for _ in range(n_clauses)]
        boot_deltas.append(sum(clause_diffs[i] for i in idxs) / float(n_clauses))
    boot_deltas.sort()

    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)
    mean_base = sum(base_clause_means) / float(n_clauses)
    mean_tuned = sum(tuned_clause_means) / float(n_clauses)
    mean_delta = mean_tuned - mean_base

    return {
        "num_clauses": n_clauses,
        "total_paired_rollouts": len(keys),
        "base_pass_count": rollout_b10 + rollout_b11,
        "tuned_pass_count": rollout_b01 + rollout_b11,
        "base_strict_pass_rate": round(mean_base, 4),
        "tuned_strict_pass_rate": round(mean_tuned, 4),
        "delta_strict_pass_rate": round(mean_delta, 4),
        "paired_90_clause_bootstrap_95ci": [
            round(boot_deltas[lo_idx], 4),
            round(boot_deltas[hi_idx], 4),
        ],
        "bootstrap_prob_delta_gt_0": round(sum(1 for d in boot_deltas if d > 0) / float(n_boot), 6),
        "rollout_discordant_pairs": {
            "both_fail_00": rollout_b00,
            "base_fail_tuned_pass_01": rollout_b01,
            "base_pass_tuned_fail_10": rollout_b10,
            "both_pass_11": rollout_b11,
            "exact_mcnemar_p_two_sided": float(f"{exact_mcnemar_two_sided(rollout_b01, rollout_b10):.6g}"),
        },
        "clause_majority_2of3_mcnemar": {
            "base_fail_tuned_pass_01": maj_b01,
            "base_pass_tuned_fail_10": maj_b10,
            "exact_mcnemar_p_two_sided": float(f"{exact_mcnemar_two_sided(maj_b01, maj_b10):.6g}"),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute paired 90-clause bootstrap CI and exact McNemar p-value.")
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--tuned", required=True, type=Path)
    ap.add_argument("--output", default=None, type=Path)
    args = ap.parse_args()

    res = compute_paired_stats(args.base, args.tuned)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
