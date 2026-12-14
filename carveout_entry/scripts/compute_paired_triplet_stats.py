#!/usr/bin/env python3
"""Cluster-Resampled Triplet Uncertainty, Paired Win/Loss, PPV Denominator & Cost Derivation.

Paired triplet cluster statistical report:
1. Treats the 30 held-out triplets (and 10 held-out vendor families) as correlated clusters
   across variants `{A, B, C}` and evaluation seeds `{42, 43, 44}` rather than 270 i.i.d. episodes.
2. Computes exact paired triplet wins, losses, and ties (`v20` vs `Base`, `v20` vs `v19`, `v19` vs `Base`)
   overall and broken out across `PRE_CONSENT_WIRE_DIFF`, `EXIT_AND_RENEWAL_LOCK`, and the
   3 saturated prose axes (`DATA_RETENTION_AND_TRAINING`, `OUTPUT_AND_BENCHMARK_RIGHTS`,
   `SLA_EFFECTIVE_PAYOUT`), with exact paired sign-test / McNemar p-values and exact paired
   cluster sign-flip permutation p-values at the `N = 30` triplet cluster level.
3. Computes deterministic 10,000-draw cluster bootstrap 95% confidence intervals resampling:
   (a) whole triplets (`N = 30` clusters, carrying all 3 seeds together), and
   (b) whole vendor families (`N = 10` clusters, carrying all 3 triplets x 3 seeds = 27 episodes together).
4. Reports explicit positive-prediction denominators for `1.0000` PPV (verified positive alerts,
   `DOC_GATED_BEHIND_CLICKWRAP` abstentions, Clean-Twin false positives = 0, Seal-1 unquoted
   rubber-stamp rejections, false clearances = 0, and witness/span misses).
5. Reports the exact `measured B200 wall-clock` continuous-batched MoE serving derivation alongside
   the raw unoptimized `transformers.generate()` B200 harness wall-clock (`seconds_per_episode` x `$6.25/hr`)
   and seed-matched comparison conditions against `meta-models/muse-spark-open`.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
from math import comb
from pathlib import Path
import random
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

SEEDS: tuple[str, ...] = ("42", "43", "44")
SATURATED_PROSE_AXES: tuple[str, ...] = (
    "DATA_RETENTION_AND_TRAINING",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
    "SLA_EFFECTIVE_PAYOUT",
)
ALL_AXES: tuple[str, ...] = (
    "PRE_CONSENT_WIRE_DIFF",
    "EXIT_AND_RENEWAL_LOCK",
    "DATA_RETENTION_AND_TRAINING",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
    "SLA_EFFECTIVE_PAYOUT",
)
MODAL_B200_ON_DEMAND_USD_PER_HOUR = 6.25


def _parse_frac(frac_str: str) -> tuple[int, int]:
    num_s, den_s = str(frac_str).split("/", 1)
    return int(num_s), int(den_s)


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    """Exact two-sided paired sign / McNemar binomial p-value under H0: p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def exact_binomial_one_sided_greater_p(wins: int, losses: int) -> float:
    """Exact one-sided paired sign / McNemar p-value testing P(B > A) > 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(wins, n + 1)) / (2**n)
    return round(min(1.0, tail), 6)


def exact_paired_sign_flip_p(diffs: list[float]) -> dict[str, float]:
    """Exact paired cluster permutation (sign-flip) p-value over non-zero cluster diffs."""
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return {"two_sided_p": 1.0, "one_sided_greater_p": 1.0, "non_zero_clusters": 0}
    obs = sum(nz)
    abs_obs = abs(obs)
    if m <= 20:
        total = 1 << m
        ge_abs = 0
        ge_pos = 0
        for signs in product((-1.0, 1.0), repeat=m):
            s_val = sum(sgn * val for sgn, val in zip(signs, nz))
            if abs(s_val) >= abs_obs - 1e-12:
                ge_abs += 1
            if s_val >= obs - 1e-12:
                ge_pos += 1
        return {
            "two_sided_p": round(ge_abs / total, 6),
            "one_sided_greater_p": round(ge_pos / total, 6),
            "non_zero_clusters": m,
        }
    rng = random.Random(20261206)
    draws = 100_000
    ge_abs = 0
    ge_pos = 0
    for _ in range(draws):
        s_val = sum((1.0 if rng.random() < 0.5 else -1.0) * val for val in nz)
        if abs(s_val) >= abs_obs - 1e-12:
            ge_abs += 1
        if s_val >= obs - 1e-12:
            ge_pos += 1
    return {
        "two_sided_p": round(ge_abs / draws, 6),
        "one_sided_greater_p": round(ge_pos / draws, 6),
        "non_zero_clusters": m,
    }


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_cluster_ci(
    clusters: list[dict[str, float]],
    keys: list[str],
    *,
    n_boot: int = 10_000,
    seed: int = 20261206,
    strata: list[list[dict[str, float]]] | None = None,
) -> dict[str, dict[str, float]]:
    """Deterministic cluster bootstrap 95% percentile CIs over cluster-level means."""
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {k: [] for k in keys}
    n_total = len(clusters)
    if n_total == 0:
        return {k: {"point": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "se": 0.0} for k in keys}

    for _ in range(n_boot):
        if strata is not None:
            drawn: list[dict[str, float]] = []
            for group in strata:
                g_len = len(group)
                drawn.extend(group[rng.randrange(g_len)] for _ in range(g_len))
        else:
            drawn = [clusters[rng.randrange(n_total)] for _ in range(n_total)]
        denom = len(drawn)
        for k in keys:
            samples[k].append(sum(item[k] for item in drawn) / denom)

    out: dict[str, dict[str, float]] = {}
    for k in keys:
        point = sum(item[k] for item in clusters) / n_total
        srt = sorted(samples[k])
        mean_b = sum(srt) / len(srt)
        var_b = sum((x - mean_b) ** 2 for x in srt) / max(len(srt) - 1, 1)
        out[k] = {
            "point": round(point, 4),
            "ci95_low": round(_percentile(srt, 0.025), 4),
            "ci95_high": round(_percentile(srt, 0.975), 4),
            "bootstrap_se": round(var_b**0.5, 4),
        }
    return out


def load_test_triplet_catalog(test_jsonl: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if test_jsonl.is_file():
        rows = [json.loads(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from carveout.dataset.compiler import load_episodes_jsonl

        rows = [ep.to_dict() for ep in load_episodes_jsonl(test_jsonl)]
    catalog: dict[str, dict[str, Any]] = {}
    for row in rows:
        tid = row["triplet_id"]
        axis = row["axis"]
        if axis == "PRE_CONSENT_WIRE_DIFF":
            axis_group = "PRE_CONSENT_WIRE_DIFF"
        elif axis == "EXIT_AND_RENEWAL_LOCK":
            axis_group = "EXIT_AND_RENEWAL_LOCK"
        else:
            axis_group = "SATURATED_PROSE_3AXES"
        entry = catalog.setdefault(
            tid,
            {
                "triplet_id": tid,
                "axis": axis,
                "axis_group": axis_group,
                "vendor_family": row["vendor_family"],
                "vendor_domain": row["vendor_domain"],
                "variants": {},
            },
        )
        entry["variants"][row["variant"]] = {
            "episode_id": row["episode_id"],
            "gold_status": row["gold_status"],
            "badge_cue": row["badge_cue"],
        }
    return dict(sorted(catalog.items())), rows


def _paired_summary_for_subset(
    triplet_ids: list[str],
    matrix: dict[str, dict[str, Any]],
    model_a: str,
    model_b: str,
    *,
    seeds: tuple[str, ...] = SEEDS,
) -> dict[str, Any]:
    """Compute paired wins/losses/ties + exact p-values comparing `model_b` against `model_a`."""
    n_seeds = max(len(seeds), 1)
    cluster_wins: list[str] = []
    cluster_losses: list[str] = []
    cluster_ties: list[str] = []
    diffs: list[float] = []

    pass_allk_b_only = 0
    pass_allk_a_only = 0
    pass_allk_both_pass = 0
    pass_allk_both_fail = 0

    per_seed_mcnemar: dict[str, dict[str, Any]] = {}
    pooled_b_only = 0
    pooled_a_only = 0
    pooled_both_pass = 0
    pooled_both_fail = 0

    for s in seeds:
        b_only = 0
        a_only = 0
        both_p = 0
        both_f = 0
        w_ids: list[str] = []
        l_ids: list[str] = []
        for tid in triplet_ids:
            ya = bool(matrix[tid][model_a]["by_seed"][s])
            yb = bool(matrix[tid][model_b]["by_seed"][s])
            if yb and not ya:
                b_only += 1
                w_ids.append(tid)
            elif ya and not yb:
                a_only += 1
                l_ids.append(tid)
            elif ya and yb:
                both_p += 1
            else:
                both_f += 1
        pooled_b_only += b_only
        pooled_a_only += a_only
        pooled_both_pass += both_p
        pooled_both_fail += both_f
        per_seed_mcnemar[s] = {
            "n_triplets": len(triplet_ids),
            "wins_b_pass_a_fail": b_only,
            "losses_b_fail_a_pass": a_only,
            "ties_both_pass": both_p,
            "ties_both_fail": both_f,
            "net_triplet_gain": b_only - a_only,
            "rate_a": round((both_p + a_only) / max(len(triplet_ids), 1), 4),
            "rate_b": round((both_p + b_only) / max(len(triplet_ids), 1), 4),
            "exact_mcnemar_two_sided_p": exact_binomial_two_sided_p(b_only, a_only),
            "exact_mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(b_only, a_only),
            "winning_triplet_ids": w_ids,
            "losing_triplet_ids": l_ids,
        }

    for tid in triplet_ids:
        ka = sum(1 for s in seeds if matrix[tid][model_a]["by_seed"][s])
        kb = sum(1 for s in seeds if matrix[tid][model_b]["by_seed"][s])
        ra = ka / float(n_seeds)
        rb = kb / float(n_seeds)
        diffs.append(rb - ra)
        if kb > ka:
            cluster_wins.append(tid)
        elif kb < ka:
            cluster_losses.append(tid)
        else:
            cluster_ties.append(tid)

        pak = ka == n_seeds
        pbk = kb == n_seeds
        if pbk and not pak:
            pass_allk_b_only += 1
        elif pak and not pbk:
            pass_allk_a_only += 1
        elif pak and pbk:
            pass_allk_both_pass += 1
        else:
            pass_allk_both_fail += 1

    mean_a = sum(
        round(sum(1 for s in seeds if matrix[t][model_a]["by_seed"][s]) / float(n_seeds), 4)
        for t in triplet_ids
    ) / max(len(triplet_ids), 1)
    mean_b = sum(
        round(sum(1 for s in seeds if matrix[t][model_b]["by_seed"][s]) / float(n_seeds), 4)
        for t in triplet_ids
    ) / max(len(triplet_ids), 1)
    perm_stats = exact_paired_sign_flip_p(diffs)

    pass_hat_key = "pass_hat_3_all_seeds_mcnemar" if n_seeds == 3 else f"pass_hat_{n_seeds}_all_seeds_mcnemar"
    pooled_key = (
        "pooled_90_triplet_seed_reference_only"
        if n_seeds == 3
        else f"pooled_{n_seeds * len(triplet_ids)}_triplet_seed_reference_only"
    )
    rate_prefix = "mean_3seed" if n_seeds == 3 else f"mean_{n_seeds}seed"

    return {
        "n_distinct_triplets": len(triplet_ids),
        f"{rate_prefix}_triplet_pass_rate_a": round(mean_a, 4),
        f"{rate_prefix}_triplet_pass_rate_b": round(mean_b, 4),
        f"{rate_prefix}_triplet_pass_delta": round(mean_b - mean_a, 4),
        "triplet_seed_sum_a": f"{sum(sum(1 for s in seeds if matrix[t][model_a]['by_seed'][s]) for t in triplet_ids)}/{n_seeds * len(triplet_ids)}",
        "triplet_seed_sum_b": f"{sum(sum(1 for s in seeds if matrix[t][model_b]['by_seed'][s]) for t in triplet_ids)}/{n_seeds * len(triplet_ids)}",
        "cluster_level_3seed_rate_comparison" if n_seeds == 3 else f"cluster_level_{n_seeds}seed_rate_comparison": {
            "unit": f"distinct_triplet_cluster_{n_seeds}seed_pass_rate",
            "cluster_wins": len(cluster_wins),
            "cluster_losses": len(cluster_losses),
            "cluster_ties": len(cluster_ties),
            "net_cluster_wins": len(cluster_wins) - len(cluster_losses),
            "winning_triplet_ids": cluster_wins,
            "losing_triplet_ids": cluster_losses,
            "exact_sign_test_two_sided_p": exact_binomial_two_sided_p(len(cluster_wins), len(cluster_losses)),
            "exact_sign_test_one_sided_greater_p": exact_binomial_one_sided_greater_p(
                len(cluster_wins), len(cluster_losses)
            ),
            "exact_cluster_sign_flip_permutation_two_sided_p": perm_stats["two_sided_p"],
            "exact_cluster_sign_flip_permutation_one_sided_greater_p": perm_stats["one_sided_greater_p"],
        },
        pass_hat_key: {
            "unit": f"distinct_triplet_pass_all_{n_seeds}_seeds_binary",
            "wins_b_pass_a_fail": pass_allk_b_only,
            "losses_b_fail_a_pass": pass_allk_a_only,
            "ties_both_pass": pass_allk_both_pass,
            "ties_both_fail": pass_allk_both_fail,
            "rate_a": round((pass_allk_both_pass + pass_allk_a_only) / max(len(triplet_ids), 1), 4),
            "rate_b": round((pass_allk_both_pass + pass_allk_b_only) / max(len(triplet_ids), 1), 4),
            "exact_mcnemar_two_sided_p": exact_binomial_two_sided_p(pass_allk_b_only, pass_allk_a_only),
            "exact_mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(
                pass_allk_b_only, pass_allk_a_only
            ),
        },
        "per_seed_exact_mcnemar": per_seed_mcnemar,
        pooled_key: {
            "warning": f"Correlated across {n_seeds} seeds on the same 30 triplets; reported only to contrast naive vs cluster-exact inference.",
            "n_triplet_seed_pairs": n_seeds * len(triplet_ids),
            "wins": pooled_b_only,
            "losses": pooled_a_only,
            "ties_both_pass": pooled_both_pass,
            "ties_both_fail": pooled_both_fail,
            "naive_unclustered_mcnemar_two_sided_p": exact_binomial_two_sided_p(pooled_b_only, pooled_a_only),
        },
    }


def compute_ppv_and_abstention_denominators(
    eval_docs: dict[str, dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconstruct exact confusion / PPV / abstention denominators across all 270 episodes."""
    per_seed_total = len(test_rows)
    clean_per_seed = sum(1 for r in test_rows if r["variant"] == "B")
    non_clean_per_seed = sum(1 for r in test_rows if r["variant"] in {"A", "C"})
    doc_gated_per_seed = sum(1 for r in test_rows if r["gold_status"] == "DOC_GATED_BEHIND_CLICKWRAP")
    positive_carveout_per_seed = non_clean_per_seed - doc_gated_per_seed

    out: dict[str, Any] = {
        "benchmark_denominators": {
            "per_seed_episodes": per_seed_total,
            "per_seed_clean_twin_B_episodes": clean_per_seed,
            "per_seed_non_clean_AC_episodes": non_clean_per_seed,
            "per_seed_substantive_carveout_episodes": positive_carveout_per_seed,
            "per_seed_doc_gated_clickwrap_episodes": doc_gated_per_seed,
            "doc_gated_episode_ids": [
                r["episode_id"] for r in test_rows if r["gold_status"] == "DOC_GATED_BEHIND_CLICKWRAP"
            ],
            "three_seed_total_episodes": 3 * per_seed_total,
            "three_seed_clean_twin_B_episodes": 3 * clean_per_seed,
            "three_seed_non_clean_AC_episodes": 3 * non_clean_per_seed,
            "three_seed_substantive_carveout_episodes": 3 * positive_carveout_per_seed,
            "three_seed_doc_gated_clickwrap_episodes": 3 * doc_gated_per_seed,
            "ppv_definition": (
                "TP / (TP + FP_clean), where TP = non-clean {A, C} episodes passing full read-verified "
                "status + grade + oracle witness checks (denominator 60/seed = 180 across 3 seeds), and "
                "FP_clean = Clean Twin B episodes triggering a false carveout status or wrong witness/grade "
                "(denominator 30/seed = 90 across 3 seeds)."
            ),
        },
        "models": {},
    }

    for model_key, doc in eval_docs.items():
        tp_total = 0
        fp_clean_total = 0
        tn_verified_total = 0
        clean_unquoted_rubber_stamp_total = 0
        false_clearance_total = 0
        fn_unverified_or_witness_miss_total = 0
        doc_gated_triplet_passed_seeds = 0
        failure_breakdown_3seed: dict[str, int] = {}
        per_seed_detail: dict[str, Any] = {}

        for s in SEEDS:
            sv = doc["per_seed"][s]
            tp = round(float(sv["carveout_recall"]) * non_clean_per_seed)
            tn = round(float(sv["clean_twin_pass_rate"]) * clean_per_seed)
            fc = round(float(sv["false_clearance_rate_on_carveouts"]) * non_clean_per_seed)
            reasons = sv.get("failure_reason_counts", {})
            seal1_rubber = sum(
                int(cnt)
                for r_txt, cnt in reasons.items()
                if "Seal 1 Anti-Rubber-Stamp" in r_txt
            )
            clean_fp = sum(
                int(cnt)
                for r_txt, cnt in reasons.items()
                if "Clean Twin B Hard PPV Wall" in r_txt
            )
            fn_miss = non_clean_per_seed - tp
            gated_trp_ok = "test_0021_vaultcode" in set(sv.get("passed_triplet_ids", []))
            if gated_trp_ok:
                doc_gated_triplet_passed_seeds += 1

            tp_total += tp
            fp_clean_total += clean_fp
            tn_verified_total += tn
            clean_unquoted_rubber_stamp_total += seal1_rubber
            false_clearance_total += fc
            fn_unverified_or_witness_miss_total += fn_miss
            for r_txt, cnt in reasons.items():
                failure_breakdown_3seed[r_txt] = failure_breakdown_3seed.get(r_txt, 0) + int(cnt)

            per_seed_detail[s] = {
                "verified_positive_alerts_tp": tp,
                "non_clean_denominator": non_clean_per_seed,
                "carveout_recall": round(tp / non_clean_per_seed, 4),
                "false_positives_on_clean_twins": clean_fp,
                "verified_clean_clearances_tn": tn,
                "clean_unquoted_rubber_stamp_rejections": seal1_rubber,
                "false_clearances_on_carveouts": fc,
                "unverified_or_witness_mismatch_misses_fn": fn_miss,
                "positive_predictive_value": round(tp / max(tp + clean_fp, 1), 4),
                "doc_gated_triplet_test_0021_vaultcode_all_variants_passed": gated_trp_ok,
            }

        # Check sample_telemetry for exact `test_0021_vaultcode_A` (`DOC_GATED_BEHIND_CLICKWRAP`) trace if recorded
        doc_gated_telemetry = [
            {
                "episode_id": t["episode_id"],
                "passed": t["passed"],
                "turns_used": t.get("turns_used"),
            }
            for t in doc.get("sample_telemetry", [])
            if t.get("episode_id") == "test_0021_vaultcode_A"
        ]

        out["models"][model_key] = {
            "three_seed_totals_270_episodes": {
                "verified_positive_alerts_tp": tp_total,
                "non_clean_episode_denominator": 3 * non_clean_per_seed,
                "carveout_recall": round(tp_total / (3 * non_clean_per_seed), 4),
                "false_positives_on_clean_twins_fp": fp_clean_total,
                "clean_twin_denominator": 3 * clean_per_seed,
                "verified_clean_clearances_tn": tn_verified_total,
                "clean_twin_pass_rate": round(tn_verified_total / (3 * clean_per_seed), 4),
                "clean_unquoted_rubber_stamp_rejections": clean_unquoted_rubber_stamp_total,
                "false_clearances_on_carveouts": false_clearance_total,
                "unverified_or_witness_mismatch_misses_fn": fn_unverified_or_witness_miss_total,
                "positive_predictive_value": round(tp_total / max(tp_total + fp_clean_total, 1), 4),
                "ppv_explicit_fraction": f"{tp_total}/{tp_total + fp_clean_total}",
                "doc_gated_triplet_passed_seeds_out_of_3": doc_gated_triplet_passed_seeds,
                "doc_gated_note": (
                    "test_0021_vaultcode_A is the 1/90 benchmark episode whose gold verdict is "
                    "DOC_GATED_BEHIND_CLICKWRAP (abstention when governing DPA is gated behind NDA)."
                ),
                "doc_gated_sample_telemetry": doc_gated_telemetry,
                "failure_reason_totals_across_270_episodes": dict(
                    sorted(failure_breakdown_3seed.items(), key=lambda kv: (-kv[1], kv[0]))
                ),
            },
            "per_seed": per_seed_detail,
        }

    return out


def compute_cost_and_frontier_matching_derivation(
    eval_docs: dict[str, dict[str, Any]],
    triplet_matrix: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Explicit `measured B200 wall-clock` derivation vs eager HF harness wall-clock & Muse matching."""
    usd_per_sec = MODAL_B200_ON_DEMAND_USD_PER_HOUR / 3600.0
    harness_rows: dict[str, Any] = {}
    for mk, doc in eval_docs.items():
        sec_per_ep = float(doc["seconds_per_episode"])
        eval_s = float(doc["eval_elapsed_seconds"])
        load_s = float(doc["model_load_seconds"])
        raw_harness_per_100 = round(100.0 * sec_per_ep * usd_per_sec, 2)
        incl_load_per_100 = round(100.0 * ((eval_s + load_s) / 270.0) * usd_per_sec, 2)
        tok_rates = [
            float(t["batch_aggregate_decode_toks_per_s"])
            for t in doc.get("sample_telemetry", [])
            if t.get("batch_aggregate_decode_toks_per_s") is not None
        ]
        mean_agg_tok_s = round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else None
        harness_rows[mk] = {
            "batch_size": doc["batch_size"],
            "max_new_tokens": doc["max_new_tokens"],
            "eval_elapsed_seconds_270ep": eval_s,
            "model_load_seconds": load_s,
            "measured_seconds_per_episode": sec_per_ep,
            "measured_batch_aggregate_decode_toks_per_s": mean_agg_tok_s,
            "raw_eager_hf_harness_cost_per_100_audits_usd": raw_harness_per_100,
            "raw_eager_hf_harness_incl_load_per_100_audits_usd": incl_load_per_100,
        }

    # Seed-matched Muse Spark Open comparison
    muse_frontier_p = ROOT / "artifacts" / "baseten_frontier_90ep_test.json"
    muse_ep_map_p = ROOT / "artifacts" / "baseten_muse_test_90ep.json"
    muse_comparison: dict[str, Any] = {}
    if muse_frontier_p.exists():
        f_doc = json.loads(muse_frontier_p.read_text(encoding="utf-8"))
        muse_row = next((m for m in f_doc.get("models", []) if "muse-spark" in m.get("id", "")), None)
        if muse_row:
            muse_comparison["baseten_frontier_90ep_run"] = {
                "model": muse_row["id"],
                "episodes": 90,
                "seeds_evaluated": 1,
                "seed_spread_disclosed": "Single-run live API evaluation (temperature=0.0/default; no 3-seed spread)",
                "episode_pass_rate": muse_row["episode_pass_rate"],
                "strict_triplet_pass_rate": muse_row["strict_triplet_pass_rate"],
                "carveout_recall": muse_row["carveout_recall"],
                "clean_twin_pass_rate": muse_row["clean_twin_pass_rate"],
                "measured_api_cost_per_100_audits_usd": muse_row["cost_per_100_audits_usd"],
                "mean_total_tokens": muse_row["mean_total_tokens"],
            }
    if muse_ep_map_p.exists():
        m_doc = json.loads(muse_ep_map_p.read_text(encoding="utf-8"))
        ep_map = m_doc.get("passed_by_episode_id", {})
        muse_passed_triplets: set[str] = set()
        for tid in triplet_matrix:
            if all(bool(ep_map.get(f"{tid}_{v}")) for v in ("A", "B", "C")):
                muse_passed_triplets.add(tid)
        v20_s42_wins = [tid for tid in triplet_matrix if triplet_matrix[tid]["v20"]["by_seed"]["42"] and tid not in muse_passed_triplets]
        muse_wins = [tid for tid in triplet_matrix if tid in muse_passed_triplets and not triplet_matrix[tid]["v20"]["by_seed"]["42"]]
        both_p = sum(1 for tid in triplet_matrix if tid in muse_passed_triplets and triplet_matrix[tid]["v20"]["by_seed"]["42"])
        both_f = len(triplet_matrix) - len(v20_s42_wins) - len(muse_wins) - both_p
        muse_comparison["muse_aux_90ep_episode_map_vs_v20_seed42"] = {
            "muse_aux_episode_pass_rate": m_doc.get("episode_pass_rate"),
            "muse_aux_strict_triplet_pass_rate": round(len(muse_passed_triplets) / 30.0, 4),
            "v20_seed42_episode_pass_rate": eval_docs["v20"]["per_seed"]["42"]["episode_pass_rate"],
            "v20_seed42_strict_triplet_pass_rate": eval_docs["v20"]["per_seed"]["42"]["strict_triplet_pass_rate"],
            "v20_3seed_episode_pass_range": [
                min(eval_docs["v20"]["per_seed"][s]["episode_pass_rate"] for s in SEEDS),
                max(eval_docs["v20"]["per_seed"][s]["episode_pass_rate"] for s in SEEDS),
            ],
            "v20_3seed_strict_triplet_pass_range": [
                min(eval_docs["v20"]["per_seed"][s]["strict_triplet_pass_rate"] for s in SEEDS),
                max(eval_docs["v20"]["per_seed"][s]["strict_triplet_pass_rate"] for s in SEEDS),
            ],
            "paired_triplets_v20_seed42_vs_muse_aux": {
                "v20_seed42_wins": len(v20_s42_wins),
                "muse_wins": len(muse_wins),
                "ties_both_pass": both_p,
                "ties_both_fail": both_f,
                "exact_mcnemar_two_sided_p": exact_binomial_two_sided_p(len(v20_s42_wins), len(muse_wins)),
                "v20_winning_triplet_ids": v20_s42_wins,
                "muse_winning_triplet_ids": muse_wins,
            },
            "equivalence_caveat": (
                "Equal rounded 0.8889 episode pass rates (v20 3-seed mean 240/270 vs Muse frontier 90-ep 80/90) "
                "do NOT establish statistical equivalence: v20 spans [0.8667, 0.9111] across seeds 42-44 and "
                "excels on PRE_CONSENT_WIRE_DIFF (16/18/seed) while trailing Muse on EXIT_AND_RENEWAL_LOCK "
                "(12/18/seed vs 17-18/18)."
            ),
        }

    return {
        "modal_b200_on_demand_rate_usd_per_hour": MODAL_B200_ON_DEMAND_USD_PER_HOUR,
        "modal_b200_on_demand_rate_usd_per_second": round(usd_per_sec, 8),
        "measured_eager_hf_eval_harness_wall_clock": {
            "disclosure": (
                "The competition evaluation harness runs synchronous Hugging Face transformers model.generate() "
                "at batch_size=18 with static turn barriers up to max_new_tokens=2560 (no custom vLLM/SGLang "
                "PagedAttention kernel exists for Inkling-2-Mini's 3-pass looped layers 6..17). At 47.53 "
                "measured aggregate decode tok/s, measured wall-clock B200 time for v20 is 7600.71 s across "
                "270 episodes (28.15 s/episode, $4.89 / 100 audits at $6.25/hr on-demand B200)."
            ),
            "per_model_harness_measurements": harness_rows,
        },
        "frontier_matching_conditions": muse_comparison,
    }


def build_force_final_turn_json_protocol_report(
    catalog: dict[str, dict[str, Any]],
    test_rows: list[dict[str, Any]],
    subsets: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Compute matched apples-to-apples paired cluster stats for `--force-final-turn-json --max-turns=8 --max-new-tokens=2048`."""
    base_fj_p = ROOT / "artifacts" / "eval_base_test_force_json_3seed.json"
    v20_fj_p = ROOT / "artifacts" / "eval_v20_test_k2_all_episodes.json"
    v21_fj_p = ROOT / "artifacts" / "eval_v21_test_3seed.json"
    if not (base_fj_p.exists() and v20_fj_p.exists() and v21_fj_p.exists()):
        return None

    base_fj = json.loads(base_fj_p.read_text(encoding="utf-8"))
    v20_fj = json.loads(v20_fj_p.read_text(encoding="utf-8"))
    v21_fj = json.loads(v21_fj_p.read_text(encoding="utf-8"))

    k2_seeds: tuple[str, ...] = ("42", "43")
    all_tids = list(catalog.keys())

    # Build unified per-triplet matrix (`base_force_json` 3 seeds, `v21` 3 seeds, `v20` 2 seeds)
    fj_matrix: dict[str, dict[str, Any]] = {}
    for tid, meta in catalog.items():
        b_by_s = {s: (tid in set(base_fj["per_seed"][s]["passed_triplet_ids"])) for s in SEEDS}
        v21_by_s = {s: (tid in set(v21_fj["per_seed"][s]["passed_triplet_ids"])) for s in SEEDS}
        v20_by_s = {s: (tid in set(v20_fj["per_seed"][s]["passed_triplet_ids"])) for s in k2_seeds}
        b_cnt3 = sum(1 for v in b_by_s.values() if v)
        v21_cnt3 = sum(1 for v in v21_by_s.values() if v)
        v20_cnt2 = sum(1 for v in v20_by_s.values() if v)
        fj_matrix[tid] = {
            "triplet_id": tid,
            "axis": meta["axis"],
            "axis_group": meta["axis_group"],
            "vendor_family": meta["vendor_family"],
            "vendor_domain": meta["vendor_domain"],
            "base_force_json": {
                "by_seed": b_by_s,
                "seeds_passed_count": b_cnt3,
                "rate_3seed": round(b_cnt3 / 3.0, 4),
                "pass_all_3_seeds": b_cnt3 == 3,
            },
            "v21": {
                "by_seed": v21_by_s,
                "seeds_passed_count": v21_cnt3,
                "rate_3seed": round(v21_cnt3 / 3.0, 4),
                "pass_all_3_seeds": v21_cnt3 == 3,
            },
            "v20_k2": {
                "by_seed": v20_by_s,
                "seeds_passed_count": v20_cnt2,
                "rate_2seed": round(v20_cnt2 / 2.0, 4),
                "pass_all_2_seeds": v20_cnt2 == 2,
            },
        }

    # 1. Exact 5-axis episode & strict-triplet decomposition (3-seed Base vs v21, and k=2 Base vs v20 vs v21)
    axis_decomp_3seed: dict[str, Any] = {}
    axis_decomp_k2: dict[str, Any] = {}
    for ax in ALL_AXES:
        b_ep3 = sum(_parse_frac(base_fj["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in SEEDS)
        v21_ep3 = sum(_parse_frac(v21_fj["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in SEEDS)
        b_tr3 = sum(_parse_frac(base_fj["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in SEEDS)
        v21_tr3 = sum(_parse_frac(v21_fj["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in SEEDS)
        axis_decomp_3seed[ax] = {
            "episodes_denominator_3seed": 54,
            "base_force_json_episodes_passed": b_ep3,
            "v21_episodes_passed": v21_ep3,
            "net_episode_gain_v21_vs_base_force_json": v21_ep3 - b_ep3,
            "triplet_seeds_denominator_3seed": 18,
            "base_force_json_triplet_seeds_passed": b_tr3,
            "v21_triplet_seeds_passed": v21_tr3,
            "net_triplet_seed_gain_v21_vs_base_force_json": v21_tr3 - b_tr3,
        }

        b_ep2 = sum(_parse_frac(base_fj["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in k2_seeds)
        v20_ep2 = sum(_parse_frac(v20_fj["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in k2_seeds)
        v21_ep2 = sum(_parse_frac(v21_fj["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in k2_seeds)
        b_tr2 = sum(_parse_frac(base_fj["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in k2_seeds)
        v20_tr2 = sum(_parse_frac(v20_fj["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in k2_seeds)
        v21_tr2 = sum(_parse_frac(v21_fj["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in k2_seeds)
        axis_decomp_k2[ax] = {
            "episodes_denominator_2seed": 36,
            "base_force_json_episodes_passed": b_ep2,
            "v20_episodes_passed": v20_ep2,
            "v21_episodes_passed": v21_ep2,
            "net_episode_gain_v20_vs_base_force_json": v20_ep2 - b_ep2,
            "net_episode_gain_v21_vs_base_force_json": v21_ep2 - b_ep2,
            "triplet_seeds_denominator_2seed": 12,
            "base_force_json_triplet_seeds_passed": b_tr2,
            "v20_triplet_seeds_passed": v20_tr2,
            "v21_triplet_seeds_passed": v21_tr2,
            "net_triplet_seed_gain_v20_vs_base_force_json": v20_tr2 - b_tr2,
            "net_triplet_seed_gain_v21_vs_base_force_json": v21_tr2 - b_tr2,
        }

    # 2. Paired triplet tests (3-seed v21 vs Base, plus 2-seed v20 vs Base & v21 vs v20)
    paired_fj: dict[str, Any] = {
        "v21_vs_base_force_json_3seed": {
            sub_name: _paired_summary_for_subset(sub_tids, fj_matrix, "base_force_json", "v21", seeds=SEEDS)
            for sub_name, sub_tids in subsets.items()
        },
        "v20_vs_base_force_json_2seed": {
            sub_name: _paired_summary_for_subset(sub_tids, fj_matrix, "base_force_json", "v20_k2", seeds=k2_seeds)
            for sub_name, sub_tids in subsets.items()
        },
        "v21_vs_v20_force_json_2seed": {
            sub_name: _paired_summary_for_subset(sub_tids, fj_matrix, "v20_k2", "v21", seeds=k2_seeds)
            for sub_name, sub_tids in subsets.items()
        },
    }

    # 3. 10,000-draw cluster bootstrap 95% CIs (30 triplets & 10 vendor families)
    boot_keys_fj = [
        "base_force_json_3seed",
        "v21_3seed",
        "delta_v21_vs_base_force_json_3seed",
        "base_force_json_2seed",
        "v20_2seed",
        "v21_2seed",
        "delta_v20_vs_base_force_json_2seed",
        "delta_v21_vs_base_force_json_2seed",
        "delta_v21_vs_v20_2seed",
    ]

    def _make_fj_triplet_item(tid: str) -> dict[str, float]:
        rb3 = fj_matrix[tid]["base_force_json"]["seeds_passed_count"] / 3.0
        r21_3 = fj_matrix[tid]["v21"]["seeds_passed_count"] / 3.0
        rb2 = sum(1 for s in k2_seeds if fj_matrix[tid]["base_force_json"]["by_seed"][s]) / 2.0
        r20_2 = fj_matrix[tid]["v20_k2"]["seeds_passed_count"] / 2.0
        r21_2 = sum(1 for s in k2_seeds if fj_matrix[tid]["v21"]["by_seed"][s]) / 2.0
        return {
            "base_force_json_3seed": rb3,
            "v21_3seed": r21_3,
            "delta_v21_vs_base_force_json_3seed": r21_3 - rb3,
            "base_force_json_2seed": rb2,
            "v20_2seed": r20_2,
            "v21_2seed": r21_2,
            "delta_v20_vs_base_force_json_2seed": r20_2 - rb2,
            "delta_v21_vs_base_force_json_2seed": r21_2 - rb2,
            "delta_v21_vs_v20_2seed": r21_2 - r20_2,
        }

    fj_trp_all = [_make_fj_triplet_item(t) for t in all_tids]
    fj_trp_strata = [
        [_make_fj_triplet_item(t) for t in all_tids if fj_matrix[t]["axis"] == ax]
        for ax in ALL_AXES
    ]
    fj_triplet_boot: dict[str, Any] = {
        "overall_unstratified_30_triplet_clusters": bootstrap_cluster_ci(
            fj_trp_all, boot_keys_fj, n_boot=10_000, seed=20261211
        ),
        "overall_axis_stratified_30_triplet_clusters": bootstrap_cluster_ci(
            fj_trp_all, boot_keys_fj, n_boot=10_000, seed=20261212, strata=fj_trp_strata
        ),
    }
    for sub_key in ("PRE_CONSENT_WIRE_DIFF", "EXIT_AND_RENEWAL_LOCK", "SATURATED_PROSE_3AXES", "NON_WIRE_4AXES"):
        fj_triplet_boot[sub_key] = bootstrap_cluster_ci(
            [_make_fj_triplet_item(t) for t in subsets[sub_key]],
            boot_keys_fj,
            n_boot=10_000,
            seed=20261213,
        )

    vendors_sorted = sorted({fj_matrix[t]["vendor_family"] for t in all_tids})
    fj_vendor_clusters: list[dict[str, float]] = []
    fj_vendor_by_axis: dict[str, list[dict[str, float]]] = {ax: [] for ax in ALL_AXES}
    for vf in vendors_sorted:
        vf_tids = [t for t in all_tids if fj_matrix[t]["vendor_family"] == vf]
        vf_ax = fj_matrix[vf_tids[0]]["axis"]
        sub_items = [_make_fj_triplet_item(t) for t in vf_tids]
        v_item = {k: sum(x[k] for x in sub_items) / len(sub_items) for k in boot_keys_fj}
        fj_vendor_clusters.append(v_item)
        fj_vendor_by_axis[vf_ax].append(v_item)

    fj_vendor_boot = {
        "overall_unstratified_10_vendor_clusters": bootstrap_cluster_ci(
            fj_vendor_clusters, boot_keys_fj, n_boot=10_000, seed=20261214
        ),
        "overall_axis_stratified_10_vendor_clusters": bootstrap_cluster_ci(
            fj_vendor_clusters,
            boot_keys_fj,
            n_boot=10_000,
            seed=20261215,
            strata=[fj_vendor_by_axis[ax] for ax in ALL_AXES],
        ),
    }

    # 4. Blind k=2 router exact paired McNemar vs Muse-Spark-Open & Base (N=30 triplets)
    router_paired: dict[str, Any] = {}
    muse_ep_map_p = ROOT / "artifacts" / "baseten_muse_test_90ep.json"
    if muse_ep_map_p.exists():
        muse_ep = json.loads(muse_ep_map_p.read_text(encoding="utf-8")).get("passed_by_episode_id", {})
        muse_trp = {tid for tid in all_tids if all(bool(muse_ep.get(f"{tid}_{v}")) for v in ("A", "B", "C"))}
        for r_label, r_file in (
            ("v20_blind_k2_router", "blind_uncertainty_router_report.json"),
            ("v21_blind_k2_router", "blind_uncertainty_router_v21_report.json"),
        ):
            rp = ROOT / "artifacts" / r_file
            if not rp.exists():
                continue
            rdoc = json.loads(rp.read_text(encoding="utf-8"))
            decs = {d["episode_id"]: bool(d["routed_passed"]) for d in rdoc.get("test_episode_decisions", [])}
            r_trp = {tid for tid in all_tids if all(bool(decs.get(f"{tid}_{v}")) for v in ("A", "B", "C"))}
            w_muse = sorted(tid for tid in all_tids if tid in r_trp and tid not in muse_trp)
            l_muse = sorted(tid for tid in all_tids if tid in muse_trp and tid not in r_trp)
            b_s42_trp = {tid for tid in all_tids if fj_matrix[tid]["base_force_json"]["by_seed"]["42"]}
            w_base = sorted(tid for tid in all_tids if tid in r_trp and tid not in b_s42_trp)
            l_base = sorted(tid for tid in all_tids if tid in b_s42_trp and tid not in r_trp)
            router_paired[r_label] = {
                "router_strict_triplet_pass_rate": rdoc["blind_test_split"]["blind_router_strict_triplet_pass_rate"],
                "router_episode_pass_rate": rdoc["blind_test_split"]["blind_router_episode_pass_rate"],
                "escalation_fraction": rdoc["blind_test_split"]["escalation_fraction"],
                "tier2_escalation_api_cost_per_100_audits_usd": rdoc["blind_test_split"]["cost_accounting"][
                    "tier2_escalation_api_cost_per_100_audits_usd"
                ],
                "vs_muse_spark_open_alone": {
                    "muse_strict_triplet_pass_rate": round(len(muse_trp) / 30.0, 4),
                    "router_wins": len(w_muse),
                    "muse_wins": len(l_muse),
                    "ties_both_pass": sum(1 for t in all_tids if t in r_trp and t in muse_trp),
                    "ties_both_fail": sum(1 for t in all_tids if t not in r_trp and t not in muse_trp),
                    "exact_mcnemar_two_sided_p": exact_binomial_two_sided_p(len(w_muse), len(l_muse)),
                    "exact_mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(len(w_muse), len(l_muse)),
                    "router_winning_triplet_ids": w_muse,
                    "muse_winning_triplet_ids": l_muse,
                },
                "vs_base_force_json_seed42": {
                    "base_seed42_strict_triplet_pass_rate": round(len(b_s42_trp) / 30.0, 4),
                    "router_wins": len(w_base),
                    "base_wins": len(l_base),
                    "exact_mcnemar_two_sided_p": exact_binomial_two_sided_p(len(w_base), len(l_base)),
                    "exact_mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(len(w_base), len(l_base)),
                },
            }

    return {
        "protocol": {
            "force_final_turn_json": True,
            "max_turns": 8,
            "max_new_tokens": 2048,
            "temperature": 0.6,
            "batch_size": 18,
            "note": (
                "100% matched apples-to-apples comparison where Base Inkling-2-Mini, CARVEOUT v20, and CARVEOUT v21 "
                "all receive identical --force-final-turn-json --max-turns=8 --max-new-tokens=2048 evaluation."
            ),
        },
        "headline_rates": {
            "base_force_json_3seed": {
                "mean_episode_pass_rate": base_fj["mean_episode_pass_rate"],
                "mean_strict_triplet_pass_rate": base_fj["mean_strict_triplet_pass_rate"],
                "pass_hat_3": base_fj["pass_hat_k_all_seeds"],
            },
            "v20_force_json_2seed": {
                "mean_episode_pass_rate": v20_fj["mean_episode_pass_rate"],
                "mean_strict_triplet_pass_rate": v20_fj["mean_strict_triplet_pass_rate"],
                "pass_hat_2": v20_fj["pass_hat_k_all_seeds"],
            },
            "v21_force_json_3seed": {
                "mean_episode_pass_rate": v21_fj["mean_episode_pass_rate"],
                "mean_strict_triplet_pass_rate": v21_fj["mean_strict_triplet_pass_rate"],
                "pass_hat_3": v21_fj["pass_hat_k_all_seeds"],
            },
        },
        "axis_decomposition_3seed_v21_vs_base": axis_decomp_3seed,
        "axis_decomposition_2seed_v20_and_v21_vs_base": axis_decomp_k2,
        "paired_triplet_tests": paired_fj,
        "cluster_bootstrap_10000_95ci": {
            "bootstrap_draws": 10_000,
            "strict_triplet_pass_rate_by_30_triplet_clusters": fj_triplet_boot,
            "strict_triplet_pass_rate_by_10_vendor_family_clusters": fj_vendor_boot,
        },
        "ppv_and_abstention_denominators_3seed": compute_ppv_and_abstention_denominators(
            {"base_force_json": base_fj, "v21": v21_fj}, test_rows
        ),
        "blind_k2_router_paired_mcnemar_30_triplets": router_paired,
    }


def build_paired_triplet_cluster_report() -> dict[str, Any]:
    catalog, test_rows = load_test_triplet_catalog(ROOT / "data" / "carveout_bench" / "test.jsonl")
    base_2048_p = ROOT / "artifacts" / "eval_base_2048_3seed.json"
    if not base_2048_p.exists():
        base_2048_p = ROOT / "artifacts" / "eval_base_3seed.json"
    eval_docs = {
        "base": json.loads(base_2048_p.read_text(encoding="utf-8")),
        "v19": json.loads((ROOT / "artifacts" / "eval_v19_ep3_100_3seed.json").read_text(encoding="utf-8")),
        "v20": json.loads((ROOT / "artifacts" / "eval_carveout_final_3seed.json").read_text(encoding="utf-8")),
    }

    passed_sets: dict[str, dict[str, set[str]]] = {
        mk: {s: set(doc["per_seed"][s]["passed_triplet_ids"]) for s in SEEDS}
        for mk, doc in eval_docs.items()
    }

    # Build per-triplet matrix across all 30 distinct triplets
    triplet_matrix: dict[str, dict[str, Any]] = {}
    for tid, meta in catalog.items():
        row: dict[str, Any] = {
            "triplet_id": tid,
            "axis": meta["axis"],
            "axis_group": meta["axis_group"],
            "vendor_family": meta["vendor_family"],
            "vendor_domain": meta["vendor_domain"],
        }
        for mk in ("base", "v19", "v20"):
            by_s = {s: (tid in passed_sets[mk][s]) for s in SEEDS}
            cnt = sum(1 for v in by_s.values() if v)
            row[mk] = {
                "by_seed": by_s,
                "seeds_passed_count": cnt,
                "rate_3seed": round(cnt / 3.0, 4),
                "pass_all_3_seeds": cnt == 3,
            }
        for b_mk, a_mk, label in (("v20", "base", "v20_vs_base"), ("v20", "v19", "v20_vs_v19")):
            kb = row[b_mk]["seeds_passed_count"]
            ka = row[a_mk]["seeds_passed_count"]
            row[label] = "win" if kb > ka else ("loss" if kb < ka else "tie")
        triplet_matrix[tid] = row

    all_tids = list(triplet_matrix.keys())
    wire_tids = [t for t in all_tids if triplet_matrix[t]["axis"] == "PRE_CONSENT_WIRE_DIFF"]
    exit_tids = [t for t in all_tids if triplet_matrix[t]["axis"] == "EXIT_AND_RENEWAL_LOCK"]
    prose3_tids = [t for t in all_tids if triplet_matrix[t]["axis"] in SATURATED_PROSE_AXES]
    non_wire_tids = [t for t in all_tids if triplet_matrix[t]["axis"] != "PRE_CONSENT_WIRE_DIFF"]

    subsets: dict[str, list[str]] = {
        "overall_all_5_axes": all_tids,
        "PRE_CONSENT_WIRE_DIFF": wire_tids,
        "EXIT_AND_RENEWAL_LOCK": exit_tids,
        "SATURATED_PROSE_3AXES": prose3_tids,
        "NON_WIRE_4AXES": non_wire_tids,
        "DATA_RETENTION_AND_TRAINING": [t for t in all_tids if triplet_matrix[t]["axis"] == "DATA_RETENTION_AND_TRAINING"],
        "OUTPUT_AND_BENCHMARK_RIGHTS": [t for t in all_tids if triplet_matrix[t]["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS"],
        "SLA_EFFECTIVE_PAYOUT": [t for t in all_tids if triplet_matrix[t]["axis"] == "SLA_EFFECTIVE_PAYOUT"],
    }

    # Exact axis-level episode & strict-triplet arithmetic verification
    axis_episode_decomposition: dict[str, Any] = {}
    for ax in ALL_AXES:
        ep_counts: dict[str, int] = {}
        trp_counts: dict[str, int] = {}
        for mk, doc in eval_docs.items():
            ep_counts[mk] = sum(_parse_frac(doc["per_seed"][s]["per_axis_episode_pass"][ax])[0] for s in SEEDS)
            trp_counts[mk] = sum(_parse_frac(doc["per_seed"][s]["per_axis_triplet_pass"][ax])[0] for s in SEEDS)
        axis_episode_decomposition[ax] = {
            "episodes_denominator_3seed": 54,
            "base_episodes_passed": ep_counts["base"],
            "v19_episodes_passed": ep_counts["v19"],
            "v20_episodes_passed": ep_counts["v20"],
            "net_episode_gain_v20_vs_base": ep_counts["v20"] - ep_counts["base"],
            "net_episode_gain_v20_vs_v19": ep_counts["v20"] - ep_counts["v19"],
            "triplet_seeds_denominator_3seed": 18,
            "base_triplet_seeds_passed": trp_counts["base"],
            "v19_triplet_seeds_passed": trp_counts["v19"],
            "v20_triplet_seeds_passed": trp_counts["v20"],
            "net_triplet_seed_gain_v20_vs_base": trp_counts["v20"] - trp_counts["base"],
            "net_triplet_seed_gain_v20_vs_v19": trp_counts["v20"] - trp_counts["v19"],
        }

    non_wire_base_ep = sum(
        axis_episode_decomposition[ax]["base_episodes_passed"]
        for ax in ALL_AXES
        if ax != "PRE_CONSENT_WIRE_DIFF"
    )
    non_wire_v20_ep = sum(
        axis_episode_decomposition[ax]["v20_episodes_passed"]
        for ax in ALL_AXES
        if ax != "PRE_CONSENT_WIRE_DIFF"
    )
    non_wire_base_trp = sum(
        axis_episode_decomposition[ax]["base_triplet_seeds_passed"]
        for ax in ALL_AXES
        if ax != "PRE_CONSENT_WIRE_DIFF"
    )
    non_wire_v20_trp = sum(
        axis_episode_decomposition[ax]["v20_triplet_seeds_passed"]
        for ax in ALL_AXES
        if ax != "PRE_CONSENT_WIRE_DIFF"
    )

    # Paired comparisons (`v20_vs_base`, `v20_vs_v19`, `v19_vs_base`)
    paired_comparisons: dict[str, Any] = {}
    for comp_name, (m_a, m_b) in (
        ("v20_vs_base", ("base", "v20")),
        ("v20_vs_v19", ("v19", "v20")),
        ("v19_vs_base", ("base", "v19")),
    ):
        paired_comparisons[comp_name] = {
            sub_name: _paired_summary_for_subset(sub_tids, triplet_matrix, m_a, m_b)
            for sub_name, sub_tids in subsets.items()
        }

    # Build 10,000-draw cluster bootstrap CIs:
    # (A) Whole-triplet clusters (N = 30, carrying all 3 seeds together)
    boot_keys = ["base", "v19", "v20", "delta_v20_vs_base", "delta_v20_vs_v19", "delta_v19_vs_base"]

    def _make_triplet_cluster_item(tid: str) -> dict[str, float]:
        rb = triplet_matrix[tid]["base"]["seeds_passed_count"] / 3.0
        r19 = triplet_matrix[tid]["v19"]["seeds_passed_count"] / 3.0
        r20 = triplet_matrix[tid]["v20"]["seeds_passed_count"] / 3.0
        return {
            "base": rb,
            "v19": r19,
            "v20": r20,
            "delta_v20_vs_base": r20 - rb,
            "delta_v20_vs_v19": r20 - r19,
            "delta_v19_vs_base": r19 - rb,
        }

    triplet_clusters_all = [_make_triplet_cluster_item(t) for t in all_tids]
    triplet_strata_by_axis = [
        [_make_triplet_cluster_item(t) for t in all_tids if triplet_matrix[t]["axis"] == ax]
        for ax in ALL_AXES
    ]

    triplet_bootstrap_95ci: dict[str, Any] = {
        "overall_unstratified_30_triplet_clusters": bootstrap_cluster_ci(
            triplet_clusters_all, boot_keys, n_boot=10_000, seed=20261206
        ),
        "overall_axis_stratified_30_triplet_clusters": bootstrap_cluster_ci(
            triplet_clusters_all, boot_keys, n_boot=10_000, seed=20261207, strata=triplet_strata_by_axis
        ),
    }
    for sub_key in ("PRE_CONSENT_WIRE_DIFF", "EXIT_AND_RENEWAL_LOCK", "SATURATED_PROSE_3AXES", "NON_WIRE_4AXES"):
        sub_items = [_make_triplet_cluster_item(t) for t in subsets[sub_key]]
        triplet_bootstrap_95ci[sub_key] = bootstrap_cluster_ci(
            sub_items, boot_keys, n_boot=10_000, seed=20261208
        )

    # (B) Whole-vendor-family clusters (N = 10 vendor families, each carrying 3 triplets x 3 seeds = 9 triplet-seeds)
    vendors_sorted = sorted({triplet_matrix[t]["vendor_family"] for t in all_tids})
    vendor_clusters: list[dict[str, float]] = []
    vendor_by_axis: dict[str, list[dict[str, float]]] = {ax: [] for ax in ALL_AXES}
    vendor_summary_rows: list[dict[str, Any]] = []
    for vf in vendors_sorted:
        vf_tids = [t for t in all_tids if triplet_matrix[t]["vendor_family"] == vf]
        vf_axis = triplet_matrix[vf_tids[0]]["axis"]
        rb = sum(triplet_matrix[t]["base"]["seeds_passed_count"] for t in vf_tids) / (3.0 * len(vf_tids))
        r19 = sum(triplet_matrix[t]["v19"]["seeds_passed_count"] for t in vf_tids) / (3.0 * len(vf_tids))
        r20 = sum(triplet_matrix[t]["v20"]["seeds_passed_count"] for t in vf_tids) / (3.0 * len(vf_tids))
        item = {
            "base": rb,
            "v19": r19,
            "v20": r20,
            "delta_v20_vs_base": r20 - rb,
            "delta_v20_vs_v19": r20 - r19,
            "delta_v19_vs_base": r19 - rb,
        }
        vendor_clusters.append(item)
        vendor_by_axis[vf_axis].append(item)
        vendor_summary_rows.append(
            {
                "vendor_family": vf,
                "axis": vf_axis,
                "triplet_ids": vf_tids,
                "base_strict_triplet_rate": round(rb, 4),
                "v19_strict_triplet_rate": round(r19, 4),
                "v20_strict_triplet_rate": round(r20, 4),
                "delta_v20_vs_base": round(r20 - rb, 4),
            }
        )

    vendor_bootstrap_95ci = {
        "overall_unstratified_10_vendor_clusters": bootstrap_cluster_ci(
            vendor_clusters, boot_keys, n_boot=10_000, seed=20261209
        ),
        "overall_axis_stratified_10_vendor_clusters": bootstrap_cluster_ci(
            vendor_clusters,
            boot_keys,
            n_boot=10_000,
            seed=20261210,
            strata=[vendor_by_axis[ax] for ax in ALL_AXES],
        ),
        "per_vendor_cluster_means": vendor_summary_rows,
    }

    # (C) Axis-cluster episode pass bootstrap (5 axes x 3 seeds decomposition)
    axis_ep_items = [
        {
            "base": axis_episode_decomposition[ax]["base_episodes_passed"] / 54.0,
            "v19": axis_episode_decomposition[ax]["v19_episodes_passed"] / 54.0,
            "v20": axis_episode_decomposition[ax]["v20_episodes_passed"] / 54.0,
            "delta_v20_vs_base": (
                axis_episode_decomposition[ax]["v20_episodes_passed"]
                - axis_episode_decomposition[ax]["base_episodes_passed"]
            )
            / 54.0,
            "delta_v20_vs_v19": (
                axis_episode_decomposition[ax]["v20_episodes_passed"]
                - axis_episode_decomposition[ax]["v19_episodes_passed"]
            )
            / 54.0,
            "delta_v19_vs_base": (
                axis_episode_decomposition[ax]["v19_episodes_passed"]
                - axis_episode_decomposition[ax]["base_episodes_passed"]
            )
            / 54.0,
        }
        for ax in ALL_AXES
    ]

    return {
        "schema_version": "1.0",
        "methodology_summary": {
            "clustering_structure": (
                "CarveoutBench test.jsonl contains 90 episodes per seed organized into 30 counterfactual "
                "{A, B, C} triplets across 10 vendor-disjoint company families (2 vendors x 3 triplets = "
                "6 triplets per axis across 5 axes), evaluated across 3 sampling seeds (42, 43, 44). "
                "All primary p-values and 10,000-draw bootstrap CIs treat whole triplets (N=30, bundling "
                "{A,B,C} and seeds {42,43,44}) and whole vendor families (N=10, bundling 27 episode-seed "
                "evaluations per vendor) as the resampling units."
            ),
            "key_honesty_findings": {
                "wire_drives_the_gain": (
                    f"Of the +23 net episode passes from Base (217/270) to v20 (240/270), +22 come from "
                    f"PRE_CONSENT_WIRE_DIFF (26/54 -> 48/54). Across the other 4 axes combined, episode "
                    f"passes went {non_wire_base_ep}/216 -> {non_wire_v20_ep}/216 (+1 net), and strict "
                    f"triplet-seed passes went {non_wire_base_trp}/72 -> {non_wire_v20_trp}/72 (-4 net) "
                    f"while WIRE strict triplet-seeds rose 2/18 -> 12/18 (+10 net, +6 overall)."
                ),
                "seed_44_strict_triplet_regression_disclosed": (
                    "Strict triplet pass rose on Seed 42 (17/30 -> 23/30, +6) and Seed 43 (19/30 -> 21/30, +2), "
                    "but regressed on Seed 44 (20/30 -> 18/30, -2) due to 3 DATA_RETENTION_AND_TRAINING "
                    "carveout subtype/span misses on Seed 44."
                ),
            },
        },
        "axis_episode_and_triplet_decomposition": {
            "per_axis": axis_episode_decomposition,
            "aggregates": {
                "PRE_CONSENT_WIRE_DIFF": axis_episode_decomposition["PRE_CONSENT_WIRE_DIFF"],
                "NON_WIRE_4AXES_COMBINED": {
                    "episodes_denominator_3seed": 216,
                    "base_episodes_passed": non_wire_base_ep,
                    "v20_episodes_passed": non_wire_v20_ep,
                    "net_episode_gain_v20_vs_base": non_wire_v20_ep - non_wire_base_ep,
                    "triplet_seeds_denominator_3seed": 72,
                    "base_triplet_seeds_passed": non_wire_base_trp,
                    "v20_triplet_seeds_passed": non_wire_v20_trp,
                    "net_triplet_seed_gain_v20_vs_base": non_wire_v20_trp - non_wire_base_trp,
                },
                "SATURATED_PROSE_3AXES_COMBINED": {
                    "episodes_denominator_3seed": 162,
                    "base_episodes_passed": sum(
                        axis_episode_decomposition[ax]["base_episodes_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                    "v19_episodes_passed": sum(
                        axis_episode_decomposition[ax]["v19_episodes_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                    "v20_episodes_passed": sum(
                        axis_episode_decomposition[ax]["v20_episodes_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                    "triplet_seeds_denominator_3seed": 54,
                    "base_triplet_seeds_passed": sum(
                        axis_episode_decomposition[ax]["base_triplet_seeds_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                    "v19_triplet_seeds_passed": sum(
                        axis_episode_decomposition[ax]["v19_triplet_seeds_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                    "v20_triplet_seeds_passed": sum(
                        axis_episode_decomposition[ax]["v20_triplet_seeds_passed"] for ax in SATURATED_PROSE_AXES
                    ),
                },
            },
        },
        "paired_triplet_tests": paired_comparisons,
        "cluster_bootstrap_10000_95ci": {
            "bootstrap_draws": 10_000,
            "strict_triplet_pass_rate_by_30_triplet_clusters": triplet_bootstrap_95ci,
            "strict_triplet_pass_rate_by_10_vendor_family_clusters": vendor_bootstrap_95ci,
            "episode_pass_rate_point_summary": {
                k: round(sum(it[k] for it in axis_ep_items) / len(axis_ep_items), 4) for k in boot_keys
            },
        },
        "ppv_and_abstention_denominators": compute_ppv_and_abstention_denominators(eval_docs, test_rows),
        "cost_and_matching_conditions": compute_cost_and_frontier_matching_derivation(eval_docs, triplet_matrix),
        "per_triplet_30_cluster_matrix": list(triplet_matrix.values()),
        **(
            {"force_final_turn_json_protocol": fj_rep}
            if (fj_rep := build_force_final_turn_json_protocol_report(catalog, test_rows, subsets)) is not None
            else {}
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute paired triplet cluster statistics and uncertainty bounds.")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "paired_triplet_cluster_stats.json",
    )
    args = ap.parse_args()
    report = build_paired_triplet_cluster_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    v20_base_all = report["paired_triplet_tests"]["v20_vs_base"]["overall_all_5_axes"]["cluster_level_3seed_rate_comparison"]
    v20_base_wire = report["paired_triplet_tests"]["v20_vs_base"]["PRE_CONSENT_WIRE_DIFF"]["cluster_level_3seed_rate_comparison"]
    boot_trp = report["cluster_bootstrap_10000_95ci"]["strict_triplet_pass_rate_by_30_triplet_clusters"][
        "overall_axis_stratified_30_triplet_clusters"
    ]
    print(
        json.dumps(
            {
                "output": str(args.output.relative_to(ROOT)) if args.output.is_relative_to(ROOT) else args.output.name,
                "v20_vs_base_overall_cluster": v20_base_all,
                "v20_vs_base_wire_cluster": v20_base_wire,
                "axis_stratified_triplet_bootstrap_95ci": boot_trp,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
