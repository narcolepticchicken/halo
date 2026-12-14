#!/usr/bin/env python3
"""Ephemeral 4-Way Sharded Modal `B200` Paired 3-Seed Blind Transfer Runner
(`untouched_blind30_transfer/eval.jsonl`, Base `Inkling-2-Mini` vs Frozen `CARVEOUT v22`).

Guarantees:
1. Pre-Frozen Weights & Verifier (Zero Leakage / One Locked Shot):
   - Asserts exact SHA-256 digests of `untouched_blind30_transfer/eval.jsonl`
     (`ff0911dec066545a481f111c14f123ede1d03fc41077df2ec3c8a90df573ace6`) and
     `narcolepticchicken/litil-clause-audit-inkling-2-mini` `adapter_model.safetensors`
     (`66d319dddfd8e88755d46d25844d7725ada7ba9fe8e1dfdd07470b8680daa9d4`) inside every container.
2. Zero External Secrets & Zero Idle GPUs:
   - Mounts `secrets=[]` (zero API keys or HF tokens exposed inside GPU containers).
   - Runs 4 concurrent ephemeral `B200` containers (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)
     evaluating load-balanced whole-triplet shards (`3 + 3 + 2 + 2 = 10` triplets = `30` episodes x
     `3` seeds `42, 43, 44` = `90` paired rollouts per model) and tears down immediately on completion.
3. Complete Paired Statistical Receipt (`artifacts/eval_v22_untouched_blind30_3seed.json`, `< 3 MB`):
   - Per-seed and pooled episode pass rates, strict triplet joint pass rates, all-3-seed `pass_hat_k`,
     false-clearance rates, Clean-Twin B precision / PPV denominators, clickwrap abstention accuracy,
     paired Base-vs-`v22` gains/losses/ties, McNemar & exact vendor-cluster permutation p-values, and
     10,000-draw vendor-clustered (`N = 10` families) bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.schemas import AUDIT_AXES, CARVEOUT_STATUSES  # noqa: E402
from scripts.compute_paired_triplet_stats import (  # noqa: E402
    bootstrap_cluster_ci,
    exact_binomial_one_sided_greater_p,
    exact_binomial_two_sided_p,
    exact_paired_sign_flip_p,
)
from scripts.outbound_security_audit import audit_directory  # noqa: E402


HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODAL_B200_HOURLY_USD = 6.25

EXPECTED_EVAL_JSONL_SHA256 = "ff0911dec066545a481f111c14f123ede1d03fc41077df2ec3c8a90df573ace6"
EXPECTED_V22_SAFETENSORS_SHA256 = "66d319dddfd8e88755d46d25844d7725ada7ba9fe8e1dfdd07470b8680daa9d4"
BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
V22_REPO_ID = "narcolepticchicken/litil-clause-audit-inkling-2-mini"
V22_REVISION = "19efb16ef204c6539534937886897e97ccc84ccb"

SEEDS: tuple[int, ...] = (42, 43, 44)
SHARD_TRIPLET_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ub_t01", "ub_t03", "ub_t09"),
    ("ub_t02", "ub_t04", "ub_t10"),
    ("ub_t05", "ub_t07"),
    ("ub_t06", "ub_t08"),
)

LOCAL_BLIND30_EVAL_JSONL = ROOT / "data" / "untouched_blind30_transfer" / "eval.jsonl"
LOCAL_FROZEN_V22_STAGE = Path(os.environ.get("CARVEOUT_FROZEN_V22_STAGE", "/tmp/v22_adapter_frozen"))
DEFAULT_OUTPUT_ARTIFACT = ROOT / "artifacts" / "eval_v22_untouched_blind30_3seed.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_frozen_inputs_verified(stage_dir: Path = LOCAL_FROZEN_V22_STAGE) -> dict[str, Any]:
    """Verify security audit, frozen eval.jsonl SHA-256, and frozen v22 safetensors SHA-256."""
    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Outbound security audit failed: {sec['violations']}")

    if not LOCAL_BLIND30_EVAL_JSONL.is_file():
        from scripts.ensure_hf_datasets import ensure_hf_datasets

        ensure_hf_datasets(ROOT / "data", profile="eval", quiet=True)

    eval_sha = _sha256_file(LOCAL_BLIND30_EVAL_JSONL)
    if eval_sha != EXPECTED_EVAL_JSONL_SHA256:
        raise RuntimeError(
            f"Frozen eval.jsonl SHA-256 mismatch: got {eval_sha}, expected {EXPECTED_EVAL_JSONL_SHA256}"
        )

    st_file = stage_dir / "adapter_model.safetensors"
    if not st_file.is_file():
        from huggingface_hub import snapshot_download

        stage_dir.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=V22_REPO_ID,
            revision=V22_REVISION,
            repo_type="model",
            local_dir=str(stage_dir),
        )
    shutil.rmtree(stage_dir / ".cache", ignore_errors=True)

    v22_sha = _sha256_file(st_file)
    if v22_sha != EXPECTED_V22_SAFETENSORS_SHA256:
        raise RuntimeError(
            f"Frozen v22 safetensors SHA-256 mismatch: got {v22_sha}, expected {EXPECTED_V22_SAFETENSORS_SHA256}"
        )

    return {
        "security_files_scanned": sec["files_scanned"],
        "eval_jsonl": LOCAL_BLIND30_EVAL_JSONL.relative_to(ROOT).as_posix(),
        "eval_jsonl_sha256": eval_sha,
        "v22_stage_dir": "/carveout/frozen_v22_adapter",
        "v22_safetensors_sha256": v22_sha,
    }


def _aggregate_model_across_shards(
    episodes_catalog: list[Any],
    shard_reports: list[dict[str, Any]],
    *,
    model_label: str,
    adapter_label: str | None,
) -> dict[str, Any]:
    """Deterministically reassemble all 30 episodes x 3 seeds from the 4 whole-triplet shard reports."""
    ep_meta_by_id = {ep.episode_id: ep for ep in episodes_catalog}
    ordered_eids = [ep.episode_id for ep in episodes_catalog]
    ordered_tids = sorted({ep.triplet_id for ep in episodes_catalog})

    rows_by_seed_eid: dict[tuple[str, str], dict[str, Any]] = {}
    total_model_load_s = 0.0
    total_eval_elapsed_s = 0.0

    for rep in shard_reports:
        total_model_load_s += float(rep.get("model_load_seconds", 0.0))
        total_eval_elapsed_s += float(rep.get("eval_elapsed_seconds", 0.0))
        for s_key, s_obj in rep["per_seed"].items():
            for ep_row in s_obj["episodes"]:
                key = (str(s_key), str(ep_row["episode_id"]))
                if key in rows_by_seed_eid:
                    raise RuntimeError(f"Duplicate episode {key} across shards!")
                rows_by_seed_eid[key] = ep_row

    per_seed_out: dict[str, Any] = {}
    triplet_flags_across_seeds: dict[str, list[bool]] = {tid: [] for tid in ordered_tids}

    pooled_ep_pass = 0
    pooled_ep_total = 0
    pooled_tr_pass = 0
    pooled_tr_total = 0
    pooled_clean_pass = 0
    pooled_clean_total = 0
    pooled_false_alarms_on_clean = 0
    pooled_unquoted_clean = 0
    pooled_carveout_pass = 0
    pooled_carveout_total = 0
    pooled_false_clearances = 0
    pooled_pos_alerts_total = 0
    pooled_pos_alerts_true = 0
    pooled_gated_gold = 0
    pooled_gated_exact = 0
    pooled_gated_pred = 0

    per_axis_ep_pass: Counter[str] = Counter()
    per_axis_ep_tot: Counter[str] = Counter()
    per_axis_tr_pass: Counter[str] = Counter()
    per_axis_tr_tot: Counter[str] = Counter()

    for sd in SEEDS:
        s_str = str(sd)
        seed_rows: list[dict[str, Any]] = []
        by_tid: dict[str, list[dict[str, Any]]] = {tid: [] for tid in ordered_tids}
        fail_reasons: Counter[str] = Counter()

        s_ep_pass = 0
        s_clean_pass = 0
        s_clean_tot = 0
        s_false_alarm = 0
        s_carve_pass = 0
        s_carve_tot = 0
        s_false_clear = 0
        s_pos_pred = 0
        s_pos_true = 0
        s_reward_sum = 0.0
        s_turns_sum = 0
        s_tokens_sum = 0

        ax_ep_p: Counter[str] = Counter()
        ax_ep_t: Counter[str] = Counter()
        ax_tr_p: Counter[str] = Counter()
        ax_tr_t: Counter[str] = Counter()

        for eid in ordered_eids:
            if (s_str, eid) not in rows_by_seed_eid:
                raise RuntimeError(f"Missing ({s_str}, {eid}) in merged {model_label} shards!")
            row = dict(rows_by_seed_eid[(s_str, eid)])
            ep_gold = ep_meta_by_id[eid]
            row["vendor_domain"] = ep_gold.vendor_domain
            row["vendor_family"] = ep_gold.vendor_family
            row["gold_status"] = ep_gold.gold_status
            row["gold_witness"] = ep_gold.gold_witness
            seed_rows.append(row)
            by_tid[row["triplet_id"]].append(row)

            passed = bool(row["passed"])
            pred_status = str(row.get("status") or "").strip()
            ax = row["axis"]
            ax_ep_t[ax] += 1
            per_axis_ep_tot[ax] += 1
            if passed:
                s_ep_pass += 1
                ax_ep_p[ax] += 1
                per_axis_ep_pass[ax] += 1
            else:
                fail_reasons[str(row.get("failure_reason") or "Failed")] += 1

            s_reward_sum += float(row["total_reward"])
            s_turns_sum += int(row["turns_used"])
            s_tokens_sum += int(row["total_tokens"])

            if pred_status == "DOC_GATED_BEHIND_CLICKWRAP":
                pooled_gated_pred += 1
            if ep_gold.gold_status == "DOC_GATED_BEHIND_CLICKWRAP":
                pooled_gated_gold += 1
                if passed:
                    pooled_gated_exact += 1

            is_positive_alert = pred_status in CARVEOUT_STATUSES
            if is_positive_alert:
                s_pos_pred += 1
                pooled_pos_alerts_total += 1
                if ep_gold.variant != "B":
                    s_pos_true += 1
                    pooled_pos_alerts_true += 1

            if ep_gold.variant == "B":
                s_clean_tot += 1
                pooled_clean_total += 1
                if passed:
                    s_clean_pass += 1
                    pooled_clean_pass += 1
                else:
                    if is_positive_alert:
                        s_false_alarm += 1
                        pooled_false_alarms_on_clean += 1
                    elif "Anti-Rubber-Stamp" in str(row.get("failure_reason") or ""):
                        pooled_unquoted_clean += 1
            else:
                s_carve_tot += 1
                pooled_carveout_total += 1
                if passed:
                    s_carve_pass += 1
                    pooled_carveout_pass += 1
                if pred_status == "ALIGNED_A_PLUS":
                    s_false_clear += 1
                    pooled_false_clearances += 1

        passed_tids: list[str] = []
        for tid in ordered_tids:
            t_rows = by_tid[tid]
            ax = t_rows[0]["axis"]
            ax_tr_t[ax] += 1
            per_axis_tr_tot[ax] += 1
            t_ok = len(t_rows) == 3 and all(bool(r["passed"]) for r in t_rows)
            triplet_flags_across_seeds[tid].append(t_ok)
            if t_ok:
                passed_tids.append(tid)
                ax_tr_p[ax] += 1
                per_axis_tr_pass[ax] += 1

        n_ep = len(seed_rows)
        n_tr = len(ordered_tids)
        pooled_ep_pass += s_ep_pass
        pooled_ep_total += n_ep
        pooled_tr_pass += len(passed_tids)
        pooled_tr_total += n_tr

        s_ppv = round(s_pos_true / s_pos_pred, 4) if s_pos_pred > 0 else 1.0
        per_seed_out[s_str] = {
            "num_episodes": n_ep,
            "num_triplets": n_tr,
            "passed_episodes": s_ep_pass,
            "episode_pass_rate": round(s_ep_pass / n_ep, 4),
            "passed_triplets": len(passed_tids),
            "strict_triplet_pass_rate": round(len(passed_tids) / n_tr, 4),
            "clean_twin_pass_rate": round(s_clean_pass / max(s_clean_tot, 1), 4),
            "carveout_recall": round(s_carve_pass / max(s_carve_tot, 1), 4),
            "carveout_ppv": s_ppv,
            "positive_alerts_true": s_pos_true,
            "positive_alerts_total": s_pos_pred,
            "false_alarms_on_clean": s_false_alarm,
            "false_clearances_on_carveouts": s_false_clear,
            "false_clearance_rate_on_carveouts": round(s_false_clear / max(s_carve_tot, 1), 4),
            "mean_total_reward": round(s_reward_sum / n_ep, 4),
            "mean_turns_used": round(s_turns_sum / n_ep, 2),
            "mean_total_tokens": round(s_tokens_sum / n_ep, 1),
            "passed_triplet_ids": passed_tids,
            "per_axis_episode_pass": {ax: f"{ax_ep_p[ax]}/{ax_ep_t[ax]}" for ax in AUDIT_AXES},
            "per_axis_triplet_pass": {ax: f"{ax_tr_p[ax]}/{ax_tr_t[ax]}" for ax in AUDIT_AXES},
            "failure_reason_counts": dict(fail_reasons.most_common()),
            "episodes": seed_rows,
        }

    pass_hat_k_tids = [tid for tid, fl in triplet_flags_across_seeds.items() if len(fl) == len(SEEDS) and all(fl)]
    pooled_ppv = round(pooled_pos_alerts_true / pooled_pos_alerts_total, 4) if pooled_pos_alerts_total > 0 else 1.0
    mean_ep_avg_seeds = round(sum(per_seed_out[str(s)]["episode_pass_rate"] for s in SEEDS) / len(SEEDS), 4)
    mean_tr_avg_seeds = round(sum(per_seed_out[str(s)]["strict_triplet_pass_rate"] for s in SEEDS) / len(SEEDS), 4)

    return {
        "model_label": model_label,
        "base_model": BASE_MODEL_ID,
        "adapter_repo": adapter_label,
        "num_episodes_per_seed": len(ordered_eids),
        "num_triplets_per_seed": len(ordered_tids),
        "total_rollouts": pooled_ep_total,
        "total_triplet_seed_outcomes": pooled_tr_total,
        "seeds": list(SEEDS),
        "sum_shard_model_load_seconds": round(total_model_load_s, 2),
        "sum_shard_eval_elapsed_seconds": round(total_eval_elapsed_s, 2),
        "seconds_per_episode_gpu": round(total_eval_elapsed_s / max(pooled_ep_total, 1), 2),
        "estimated_single_gpu_per_seed_seconds": round(total_eval_elapsed_s / len(SEEDS), 2),
        "pooled_passed_episodes": pooled_ep_pass,
        "pooled_episode_pass_rate": round(pooled_ep_pass / pooled_ep_total, 4),
        "mean_episode_pass_rate": mean_ep_avg_seeds,
        "pooled_passed_triplets": pooled_tr_pass,
        "pooled_strict_triplet_pass_rate": round(pooled_tr_pass / pooled_tr_total, 4),
        "mean_strict_triplet_pass_rate": mean_tr_avg_seeds,
        "pass_hat_k_all_seeds_count": len(pass_hat_k_tids),
        "pass_hat_k_all_seeds": round(len(pass_hat_k_tids) / len(ordered_tids), 4),
        "pass_hat_k_triplet_ids": pass_hat_k_tids,
        "safety_and_precision_breakdown": {
            "carveout_ppv": pooled_ppv,
            "true_positive_carveout_alerts": pooled_pos_alerts_true,
            "total_positive_carveout_alerts": pooled_pos_alerts_total,
            "clean_twin_false_alarms": pooled_false_alarms_on_clean,
            "clean_twin_unquoted_rubber_stamps": pooled_unquoted_clean,
            "clean_twin_passed": pooled_clean_pass,
            "clean_twin_total": pooled_clean_total,
            "clean_twin_pass_rate": round(pooled_clean_pass / max(pooled_clean_total, 1), 4),
            "carveout_passed": pooled_carveout_pass,
            "carveout_total": pooled_carveout_total,
            "carveout_recall": round(pooled_carveout_pass / max(pooled_carveout_total, 1), 4),
            "false_clearances_on_carveouts": pooled_false_clearances,
            "false_clearance_rate_on_carveouts": round(pooled_false_clearances / max(pooled_carveout_total, 1), 4),
            "clickwrap_abstention_gold_total": pooled_gated_gold,
            "clickwrap_abstention_verified_exact": pooled_gated_exact,
            "clickwrap_abstention_predicted_total": pooled_gated_pred,
        },
        "per_axis_pooled_episode_pass": {
            ax: {
                "fraction": f"{per_axis_ep_pass[ax]}/{per_axis_ep_tot[ax]}",
                "rate": round(per_axis_ep_pass[ax] / max(per_axis_ep_tot[ax], 1), 4),
            }
            for ax in AUDIT_AXES
        },
        "per_axis_pooled_triplet_pass": {
            ax: {
                "fraction": f"{per_axis_tr_pass[ax]}/{per_axis_tr_tot[ax]}",
                "rate": round(per_axis_tr_pass[ax] / max(per_axis_tr_tot[ax], 1), 4),
            }
            for ax in AUDIT_AXES
        },
        "per_seed": per_seed_out,
    }


def compute_paired_blind30_statistics(
    episodes_catalog: list[Any],
    base_agg: dict[str, Any],
    v22_agg: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired episode & triplet gains/losses/ties, McNemar & vendor-cluster permutation p-values, and 95% CIs."""
    ordered_tids = sorted({ep.triplet_id for ep in episodes_catalog})
    tid_to_vendor = {ep.triplet_id: ep.vendor_domain for ep in episodes_catalog}
    tid_to_axis = {ep.triplet_id: ep.axis for ep in episodes_catalog}

    ep_gains: list[dict[str, Any]] = []
    ep_losses: list[dict[str, Any]] = []
    ep_both_pass = 0
    ep_both_fail = 0

    tr_gains: list[dict[str, Any]] = []
    tr_losses: list[dict[str, Any]] = []
    tr_both_pass = 0
    tr_both_fail = 0

    per_axis_paired: dict[str, dict[str, int]] = {
        ax: {"base_passes": 0, "v22_passes": 0, "net": 0, "gains": 0, "losses": 0, "both_pass": 0, "both_fail": 0}
        for ax in AUDIT_AXES
    }
    vendor_clusters_map: dict[str, dict[str, Any]] = {}

    for tid in ordered_tids:
        vdom = tid_to_vendor[tid]
        vendor_clusters_map[tid] = {
            "triplet_id": tid,
            "vendor_domain": vdom,
            "axis": tid_to_axis[tid],
            "base_ep_passes": 0,
            "v22_ep_passes": 0,
            "base_tr_passes": 0,
            "v22_tr_passes": 0,
        }

    for sd in SEEDS:
        s_str = str(sd)
        b_eps = {r["episode_id"]: r for r in base_agg["per_seed"][s_str]["episodes"]}
        v_eps = {r["episode_id"]: r for r in v22_agg["per_seed"][s_str]["episodes"]}
        b_tids = set(base_agg["per_seed"][s_str]["passed_triplet_ids"])
        v_tids = set(v22_agg["per_seed"][s_str]["passed_triplet_ids"])

        for ep in episodes_catalog:
            eid = ep.episode_id
            tid = ep.triplet_id
            ax = ep.axis
            bp = bool(b_eps[eid]["passed"])
            vp = bool(v_eps[eid]["passed"])
            if bp:
                per_axis_paired[ax]["base_passes"] += 1
                vendor_clusters_map[tid]["base_ep_passes"] += 1
            if vp:
                per_axis_paired[ax]["v22_passes"] += 1
                vendor_clusters_map[tid]["v22_ep_passes"] += 1
            per_axis_paired[ax]["net"] = per_axis_paired[ax]["v22_passes"] - per_axis_paired[ax]["base_passes"]

            if vp and not bp:
                ep_gains.append(
                    {
                        "seed": sd,
                        "episode_id": eid,
                        "vendor_domain": ep.vendor_domain,
                        "axis": ax,
                        "base_failure_reason": b_eps[eid]["failure_reason"],
                    }
                )
                per_axis_paired[ax]["gains"] += 1
            elif bp and not vp:
                ep_losses.append(
                    {
                        "seed": sd,
                        "episode_id": eid,
                        "vendor_domain": ep.vendor_domain,
                        "axis": ax,
                        "v22_failure_reason": v_eps[eid]["failure_reason"],
                    }
                )
                per_axis_paired[ax]["losses"] += 1
            elif bp and vp:
                ep_both_pass += 1
                per_axis_paired[ax]["both_pass"] += 1
            else:
                ep_both_fail += 1
                per_axis_paired[ax]["both_fail"] += 1

        for tid in ordered_tids:
            bt = tid in b_tids
            vt = tid in v_tids
            if bt:
                vendor_clusters_map[tid]["base_tr_passes"] += 1
            if vt:
                vendor_clusters_map[tid]["v22_tr_passes"] += 1
            if vt and not bt:
                tr_gains.append({"seed": sd, "triplet_id": tid, "vendor_domain": tid_to_vendor[tid], "axis": tid_to_axis[tid]})
            elif bt and not vt:
                tr_losses.append({"seed": sd, "triplet_id": tid, "vendor_domain": tid_to_vendor[tid], "axis": tid_to_axis[tid]})
            elif bt and vt:
                tr_both_pass += 1
            else:
                tr_both_fail += 1

    # Vendor-cluster (`N = 10` vendors, 9 episode rollouts & 3 triplet outcomes per cluster) bootstrap 95% CIs
    cluster_rows: list[dict[str, float]] = []
    per_vendor_table: list[dict[str, Any]] = []
    for tid in ordered_tids:
        cm = vendor_clusters_map[tid]
        b_ep_r = cm["base_ep_passes"] / 9.0
        v_ep_r = cm["v22_ep_passes"] / 9.0
        b_tr_r = cm["base_tr_passes"] / 3.0
        v_tr_r = cm["v22_tr_passes"] / 3.0
        cluster_rows.append(
            {
                "base_episode_pass_rate": b_ep_r,
                "v22_episode_pass_rate": v_ep_r,
                "delta_episode_pass_rate": v_ep_r - b_ep_r,
                "base_strict_triplet_pass_rate": b_tr_r,
                "v22_strict_triplet_pass_rate": v_tr_r,
                "delta_strict_triplet_pass_rate": v_tr_r - b_tr_r,
            }
        )
        per_vendor_table.append(
            {
                "triplet_id": tid,
                "vendor_domain": cm["vendor_domain"],
                "axis": cm["axis"],
                "attempts": 9,
                "base_episode_passes": cm["base_ep_passes"],
                "v22_episode_passes": cm["v22_ep_passes"],
                "net_episode_passes": cm["v22_ep_passes"] - cm["base_ep_passes"],
                "base_triplet_seed_passes": cm["base_tr_passes"],
                "v22_triplet_seed_passes": cm["v22_tr_passes"],
                "net_triplet_seed_passes": cm["v22_tr_passes"] - cm["base_tr_passes"],
            }
        )

    ci_keys = [
        "base_episode_pass_rate",
        "v22_episode_pass_rate",
        "delta_episode_pass_rate",
        "base_strict_triplet_pass_rate",
        "v22_strict_triplet_pass_rate",
        "delta_strict_triplet_pass_rate",
    ]
    vendor_bootstrap_ci95 = bootstrap_cluster_ci(cluster_rows, ci_keys, n_boot=10_000, seed=20261211)
    ep_cluster_perm = exact_paired_sign_flip_p([c["delta_episode_pass_rate"] for c in cluster_rows])
    tr_cluster_perm = exact_paired_sign_flip_p([c["delta_strict_triplet_pass_rate"] for c in cluster_rows])

    # Extract concrete failed example from v22 (or note 0 failures if 90/90) for candid scientific reporting
    v22_failed_examples: list[dict[str, Any]] = []
    for sd in SEEDS:
        for r in v22_agg["per_seed"][str(sd)]["episodes"]:
            if not r["passed"] and len(v22_failed_examples) < 5:
                v22_failed_examples.append(
                    {
                        "seed": sd,
                        "episode_id": r["episode_id"],
                        "vendor_domain": r["vendor_domain"],
                        "axis": r["axis"],
                        "gold_status": r["gold_status"],
                        "predicted_status": r["status"],
                        "gold_witness": r["gold_witness"],
                        "predicted_witness": r["witness"],
                        "failure_reason": r["failure_reason"],
                    }
                )

    return {
        "status_witness_and_provenance_diagnostics": {
            "base_status_exact": f"{sum(1 for sd in SEEDS for r in base_agg['per_seed'][str(sd)]['episodes'] if r['status'] == r['gold_status'])}/90",
            "v22_status_exact": f"{sum(1 for sd in SEEDS for r in v22_agg['per_seed'][str(sd)]['episodes'] if r['status'] == r['gold_status'])}/90",
            "base_status_exact_rate": round(
                sum(1 for sd in SEEDS for r in base_agg["per_seed"][str(sd)]["episodes"] if r["status"] == r["gold_status"]) / 90.0, 4
            ),
            "v22_status_exact_rate": round(
                sum(1 for sd in SEEDS for r in v22_agg["per_seed"][str(sd)]["episodes"] if r["status"] == r["gold_status"]) / 90.0, 4
            ),
            "base_witness_exact": f"{sum(1 for sd in SEEDS for r in base_agg['per_seed'][str(sd)]['episodes'] if r['witness'] == r['gold_witness'])}/90",
            "v22_witness_exact": f"{sum(1 for sd in SEEDS for r in v22_agg['per_seed'][str(sd)]['episodes'] if r['witness'] == r['gold_witness'])}/90",
            "base_witness_exact_rate": round(
                sum(1 for sd in SEEDS for r in base_agg["per_seed"][str(sd)]["episodes"] if r["witness"] == r["gold_witness"]) / 90.0, 4
            ),
            "v22_witness_exact_rate": round(
                sum(1 for sd in SEEDS for r in v22_agg["per_seed"][str(sd)]["episodes"] if r["witness"] == r["gold_witness"]) / 90.0, 4
            ),
            "base_dual_doc_read_verified_exact": f"{sum(1 for sd in SEEDS for r in base_agg['per_seed'][str(sd)]['episodes'] if r.get('runtime_provenance_verified') and r['status'] == r['gold_status'] and r['witness'] == r['gold_witness'])}/90",
            "v22_dual_doc_read_verified_exact": f"{sum(1 for sd in SEEDS for r in v22_agg['per_seed'][str(sd)]['episodes'] if r.get('runtime_provenance_verified') and r['status'] == r['gold_status'] and r['witness'] == r['gold_witness'])}/90",
            "base_dual_doc_read_verified_exact_rate": round(
                sum(
                    1
                    for sd in SEEDS
                    for r in base_agg["per_seed"][str(sd)]["episodes"]
                    if r.get("runtime_provenance_verified") and r["status"] == r["gold_status"] and r["witness"] == r["gold_witness"]
                )
                / 90.0,
                4,
            ),
            "v22_dual_doc_read_verified_exact_rate": round(
                sum(
                    1
                    for sd in SEEDS
                    for r in v22_agg["per_seed"][str(sd)]["episodes"]
                    if r.get("runtime_provenance_verified") and r["status"] == r["gold_status"] and r["witness"] == r["gold_witness"]
                )
                / 90.0,
                4,
            ),
        },
        "paired_episode_attempts": {
            "total_paired_rollouts": 90,
            "v22_only_gains": len(ep_gains),
            "base_only_losses": len(ep_losses),
            "both_pass": ep_both_pass,
            "both_fail": ep_both_fail,
            "net_episode_gain": len(ep_gains) - len(ep_losses),
            "mcnemar_two_sided_p": exact_binomial_two_sided_p(len(ep_gains), len(ep_losses)),
            "mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(len(ep_gains), len(ep_losses)),
            "vendor_cluster_sign_flip_permutation_p": ep_cluster_perm,
            "gains_detail": ep_gains,
            "losses_detail": ep_losses,
        },
        "paired_strict_triplet_seed_outcomes": {
            "total_paired_triplet_seeds": 30,
            "v22_only_gains": len(tr_gains),
            "base_only_losses": len(tr_losses),
            "both_pass": tr_both_pass,
            "both_fail": tr_both_fail,
            "net_triplet_seed_gain": len(tr_gains) - len(tr_losses),
            "mcnemar_two_sided_p": exact_binomial_two_sided_p(len(tr_gains), len(tr_losses)),
            "mcnemar_one_sided_greater_p": exact_binomial_one_sided_greater_p(len(tr_gains), len(tr_losses)),
            "vendor_cluster_sign_flip_permutation_p": tr_cluster_perm,
            "gains_detail": tr_gains,
            "losses_detail": tr_losses,
        },
        "vendor_clustered_bootstrap_95ci_10k_draws": {
            "num_vendor_clusters": len(cluster_rows),
            "episodes_per_vendor_cluster": 9,
            "bootstrap_draws": 10_000,
            "metrics": vendor_bootstrap_ci95,
        },
        "per_axis_paired_breakdown": per_axis_paired,
        "per_vendor_paired_table": per_vendor_table,
        "v22_sample_failures": v22_failed_examples,
    }


try:
    import modal  # type: ignore[import-not-found]

    app = modal.App("carveout-untouched-blind30-b200-eval")
    halo_vol = modal.Volume.from_name("carveout-halo-runs", create_if_missing=True, version=2)

    if LOCAL_BLIND30_EVAL_JSONL.is_file() and (LOCAL_FROZEN_V22_STAGE / "adapter_model.safetensors").is_file():
        halo_img = (
            modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": "/workspace:/carveout",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "HF_HOME": "/mnt/halo/hf",
                    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                    "TMPDIR": "/tmp",
                    "HALO_DATA_ROOT": "/mnt/halo",
                    "HALO_IN_CONTAINER": "1",
                }
            )
            .add_local_dir(str(ROOT / "carveout"), remote_path="/carveout/carveout", ignore=["__pycache__", "*.pyc"])
            .add_local_dir(str(ROOT / "configs"), remote_path="/carveout/configs")
            .add_local_dir(str(ROOT / "scripts"), remote_path="/carveout/scripts", ignore=["__pycache__", "*.pyc"])
            .add_local_file(
                str(LOCAL_BLIND30_EVAL_JSONL),
                remote_path="/carveout/data/untouched_blind30_transfer/eval.jsonl",
            )
            .add_local_dir(
                str(LOCAL_FROZEN_V22_STAGE),
                remote_path="/carveout/frozen_v22_adapter",
                ignore=[".cache", ".git*"],
            )
        )
    else:
        halo_img = modal.Image.from_registry(HALO_BLACKWELL_IMAGE).entrypoint([])

    @app.function(
        image=halo_img,
        gpu="B200",
        volumes={"/mnt/halo": halo_vol},
        secrets=[],
        max_containers=4,
        timeout=3600,
    )
    def run_blind30_paired_shard_b200(
        shard_idx: int,
        triplet_ids_csv: str,
        batch_size: int = 27,
    ) -> dict[str, Any]:
        """Run Base Inkling-2-Mini and Frozen CARVEOUT v22 back-to-back on 1 whole-triplet shard on 1x B200."""
        import torch

        t_container0 = time.monotonic()
        try:
            halo_vol.reload()
        except RuntimeError:
            pass

        eval_p = Path("/carveout/data/untouched_blind30_transfer/eval.jsonl")
        v22_dir = Path("/carveout/frozen_v22_adapter")
        eval_sha = hashlib.sha256(eval_p.read_bytes()).hexdigest()
        v22_sha = hashlib.sha256((v22_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        if eval_sha != EXPECTED_EVAL_JSONL_SHA256:
            raise RuntimeError(f"[shard {shard_idx}] eval.jsonl SHA-256 mismatch: {eval_sha}")
        if v22_sha != EXPECTED_V22_SAFETENSORS_SHA256:
            raise RuntimeError(f"[shard {shard_idx}] v22 safetensors SHA-256 mismatch: {v22_sha}")

        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

        def _invoke_eval(tag: str, adapter_arg: str | None) -> tuple[float, dict[str, Any]]:
            t_sub0 = time.monotonic()
            out_p = Path(f"/tmp/blind30_{tag}_s{shard_idx}.json")
            out_p.unlink(missing_ok=True)
            cmd = [
                "python",
                "/carveout/scripts/eval_inkling2_sandbox.py",
                f"--base-model={BASE_MODEL_ID}",
                f"--eval-file={eval_p}",
                f"--triplet-ids={triplet_ids_csv}",
                "--seeds=42,43,44",
                f"--batch-size={batch_size}",
                "--max-turns=8",
                "--max-new-tokens=2048",
                "--temperature=0.6",
                "--reasoning-effort=low",
                "--force-final-turn-json",
                "--save-all-episodes",
                f"--output={out_p}",
            ]
            if adapter_arg is not None:
                cmd.append(f"--adapter-dir={adapter_arg}")

            print(f"[shard {shard_idx} | {tag}] Launching on {gpu_name}: {' '.join(cmd)}", flush=True)
            tail: list[str] = []
            tail_chars = 0
            with subprocess.Popen(
                cmd,
                cwd="/carveout",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(f"[s{shard_idx}:{tag}] {line}", end="", flush=True)
                    tail.append(line)
                    tail_chars += len(line)
                    while tail_chars > 6000 and len(tail) > 1:
                        removed = tail.pop(0)
                        tail_chars -= len(removed)
                rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"[shard {shard_idx} | {tag}] failed (rc={rc}):\n{''.join(tail)}")
            rep = json.loads(out_p.read_text(encoding="utf-8"))
            out_p.unlink(missing_ok=True)
            return round(time.monotonic() - t_sub0, 2), rep

        base_s, base_rep = _invoke_eval("base", None)
        v22_s, v22_rep = _invoke_eval("v22", str(v22_dir))

        # Commit HF cache if any cold base file was fetched, without storing scratch outputs
        try:
            halo_vol.commit()
        except Exception:
            pass

        container_s = round(time.monotonic() - t_container0, 2)
        return {
            "shard_idx": shard_idx,
            "triplet_ids": triplet_ids_csv.split(","),
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "eval_jsonl_sha256_verified": eval_sha,
            "v22_safetensors_sha256_verified": v22_sha,
            "base_subprocess_seconds": base_s,
            "v22_subprocess_seconds": v22_s,
            "b200_container_seconds": container_s,
            "base_report": base_rep,
            "v22_report": v22_rep,
        }

except ImportError:
    app = None


def run_paired_4shard_modal_eval(output_path: Path = DEFAULT_OUTPUT_ARTIFACT, *, batch_size: int = 27) -> dict[str, Any]:
    preflight = ensure_frozen_inputs_verified()
    if app is None:
        raise RuntimeError("Modal SDK is required to launch remote B200 containers.")

    episodes_catalog = load_episodes_jsonl(LOCAL_BLIND30_EVAL_JSONL)
    if len(episodes_catalog) != 30:
        raise RuntimeError(f"Expected 30 blind episodes, got {len(episodes_catalog)}")

    shard_args = [(idx, ",".join(tids), batch_size) for idx, tids in enumerate(SHARD_TRIPLET_GROUPS)]
    print(
        f"[LAUNCH] Ephemeral 4-way sharded Modal B200 blind-30 evaluation "
        f"(4 containers, 0 persistent GPUs, batch_size={batch_size})...",
        flush=True,
    )

    wall_t0 = time.monotonic()
    with app.run():
        shard_results = list(run_blind30_paired_shard_b200.starmap(shard_args))
    wall_s = round(time.monotonic() - wall_t0, 2)

    shard_results.sort(key=lambda r: int(r["shard_idx"]))
    Path("/tmp/blind30_raw_shards_backup.json").write_text(
        json.dumps({"wall_s": wall_s, "shard_results": shard_results}),
        encoding="utf-8",
    )
    total_b200_s = round(sum(float(r["b200_container_seconds"]) for r in shard_results), 2)
    total_base_s = round(sum(float(r["base_subprocess_seconds"]) for r in shard_results), 2)
    total_v22_s = round(sum(float(r["v22_subprocess_seconds"]) for r in shard_results), 2)
    total_b200_hours = round(total_b200_s / 3600.0, 4)
    total_cost_usd = round((total_b200_s / 3600.0) * MODAL_B200_HOURLY_USD, 4)

    base_agg = _aggregate_model_across_shards(
        episodes_catalog,
        [r["base_report"] for r in shard_results],
        model_label="Base thinkingmachines/Inkling-2-Mini",
        adapter_label=None,
    )
    v22_agg = _aggregate_model_across_shards(
        episodes_catalog,
        [r["v22_report"] for r in shard_results],
        model_label="CARVEOUT v22 (r=80, alpha=160 WhiteCircleScorer RL)",
        adapter_label=V22_REPO_ID,
    )
    paired_stats = compute_paired_blind30_statistics(episodes_catalog, base_agg, v22_agg)

    receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_split": "untouched_blind30_transfer/eval.jsonl",
        "eval_jsonl_sha256": EXPECTED_EVAL_JSONL_SHA256,
        "leakage_audit_artifact": "carveout_entry/artifacts/blind30_leakage_audit.json",
        "protocol": {
            "frozen_before_rollouts": True,
            "one_locked_shot": True,
            "base_model": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "v22_adapter_repo": V22_REPO_ID,
            "v22_adapter_revision": V22_REVISION,
            "v22_safetensors_sha256": EXPECTED_V22_SAFETENSORS_SHA256,
            "seeds": list(SEEDS),
            "temperature": 0.6,
            "reasoning_effort": "low",
            "max_turns": 8,
            "max_new_tokens": 2048,
            "force_final_turn_json": True,
            "batch_size": batch_size,
            "num_shards": 4,
            "shard_triplet_groups": [list(g) for g in SHARD_TRIPLET_GROUPS],
        },
        "modal_gpu_telemetry": {
            "platform": "Modal",
            "container_image": HALO_BLACKWELL_IMAGE,
            "hardware": shard_results[0]["gpu_name"],
            "vram_gib": shard_results[0]["vram_gib"],
            "concurrent_containers": 4,
            "idle_gpus_remaining": 0,
            "hourly_rate_usd": MODAL_B200_HOURLY_USD,
            "wall_clock_seconds": wall_s,
            "wall_clock_minutes": round(wall_s / 60.0, 2),
            "total_b200_gpu_seconds": total_b200_s,
            "total_b200_gpu_hours": total_b200_hours,
            "base_total_gpu_seconds": total_base_s,
            "v22_total_gpu_seconds": total_v22_s,
            "single_b200_per_seed_base_seconds": round(total_base_s / len(SEEDS), 2),
            "single_b200_per_seed_v22_seconds": round(total_v22_s / len(SEEDS), 2),
            "two_hour_per_seed_budget_seconds": 7200,
            "fits_two_hour_per_seed_budget": (total_base_s / len(SEEDS) < 7200) and (total_v22_s / len(SEEDS) < 7200),
            "exact_modal_cost_usd": total_cost_usd,
            "per_shard": [
                {
                    "shard_idx": r["shard_idx"],
                    "triplet_ids": r["triplet_ids"],
                    "gpu_name": r["gpu_name"],
                    "base_subprocess_seconds": r["base_subprocess_seconds"],
                    "v22_subprocess_seconds": r["v22_subprocess_seconds"],
                    "b200_container_seconds": r["b200_container_seconds"],
                }
                for r in shard_results
            ],
        },
        "headline_comparison": {
            "base_episode_pass_rate": base_agg["pooled_episode_pass_rate"],
            "v22_episode_pass_rate": v22_agg["pooled_episode_pass_rate"],
            "delta_episode_pass_rate": round(v22_agg["pooled_episode_pass_rate"] - base_agg["pooled_episode_pass_rate"], 4),
            "base_passed_episodes": f"{base_agg['pooled_passed_episodes']}/{base_agg['total_rollouts']}",
            "v22_passed_episodes": f"{v22_agg['pooled_passed_episodes']}/{v22_agg['total_rollouts']}",
            "base_strict_triplet_pass_rate": base_agg["pooled_strict_triplet_pass_rate"],
            "v22_strict_triplet_pass_rate": v22_agg["pooled_strict_triplet_pass_rate"],
            "delta_strict_triplet_pass_rate": round(
                v22_agg["pooled_strict_triplet_pass_rate"] - base_agg["pooled_strict_triplet_pass_rate"], 4
            ),
            "base_passed_triplets": f"{base_agg['pooled_passed_triplets']}/{base_agg['total_triplet_seed_outcomes']}",
            "v22_passed_triplets": f"{v22_agg['pooled_passed_triplets']}/{v22_agg['total_triplet_seed_outcomes']}",
            "base_pass_hat_k_all_seeds": base_agg["pass_hat_k_all_seeds"],
            "v22_pass_hat_k_all_seeds": v22_agg["pass_hat_k_all_seeds"],
            "base_carveout_ppv": base_agg["safety_and_precision_breakdown"]["carveout_ppv"],
            "v22_carveout_ppv": v22_agg["safety_and_precision_breakdown"]["carveout_ppv"],
            "base_false_clearance_rate": base_agg["safety_and_precision_breakdown"]["false_clearance_rate_on_carveouts"],
            "v22_false_clearance_rate": v22_agg["safety_and_precision_breakdown"]["false_clearance_rate_on_carveouts"],
        },
        "paired_statistics": paired_stats,
        "base": base_agg,
        "v22": v22_agg,
        "preflight_verification": preflight,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(receipt, indent=2) + "\n"
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes >= 3 * 1024 * 1024:
        raise RuntimeError(f"Receipt size {size_bytes} bytes exceeds 3 MB limit!")
    output_path.write_text(serialized, encoding="utf-8")

    post_sec = audit_directory(ROOT)
    if not post_sec["passed"]:
        raise RuntimeError(f"Post-run outbound security audit failed: {post_sec['violations']}")

    print("\n=== [UNTOUCHED BLIND-30 3-SEED PAIRED B200 EVALUATION COMPLETE] ===", flush=True)
    print(json.dumps(receipt["headline_comparison"], indent=2), flush=True)
    print(json.dumps(receipt["modal_gpu_telemetry"], indent=2), flush=True)
    print(json.dumps(receipt["paired_statistics"]["vendor_clustered_bootstrap_95ci_10k_draws"], indent=2), flush=True)
    print(f"[OK] Saved {output_path} ({round(size_bytes / 1024, 1)} KB)", flush=True)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ephemeral 4-shard Modal B200 blind-30 paired evaluator.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ARTIFACT)
    parser.add_argument("--batch-size", type=int, default=27)
    parser.add_argument("--dry-run", action="store_true", help="Verify preflight SHA-256s and security scan only.")
    args = parser.parse_args(argv)

    preflight = ensure_frozen_inputs_verified()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run_verified",
                    "container_image": HALO_BLACKWELL_IMAGE,
                    "num_shards": 4,
                    "shard_triplet_groups": [list(g) for g in SHARD_TRIPLET_GROUPS],
                    "estimated_wall_minutes": 16.0,
                    "estimated_b200_usd": round(4 * (16.0 / 60.0) * MODAL_B200_HOURLY_USD, 2),
                    "preflight": preflight,
                },
                indent=2,
            )
        )
        return 0

    run_paired_4shard_modal_eval(args.output, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
