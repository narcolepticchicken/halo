#!/usr/bin/env python3
"""Genuine Blind `k=2` Self-Consistency + Runtime Provenance Escalation Router.

Strict Anti-Leakage Guarantees:
1. ZERO access to `episode.axis`, `passed`, `citations_verified` (gold target IoU),
   `gold_status`, `gold_witness`, `gold_front_door_span`, or `gold_governing_spans`.
2. `strip_ground_truth_for_router(...)` strips every non-runtime field BEFORE routing
   features are computed.
3. Purely runtime-observable Tier-1 (`Inkling-2-Mini` `carveout` @ `T=0.6`, `k=2`) signals:
   (a) Runtime JSON & `read_span` provenance check on `Sample 1` and `Sample 2`:
       - Did the sample parse as valid schema JSON with Evidence-Scoped Neutral Reporting prose?
       - Did every cited span in `front_door_citations` and `governing_citations` come
         verbatim from lines actually read via `read_span`?
       - On `ALIGNED_A_PLUS`, did the agent read and cite `>= 2` distinct bundle docs?
   (b) Self-consistency disagreement check across `(Sample 1, Sample 2)`:
       - Do `Sample 1` and `Sample 2` disagree on `status`, `grade`, or normalized `witness`?
4. Threshold `tau*` is tuned strictly on `val.jsonl` (`60` eps), frozen once, and evaluated
   blind on held-out `test.jsonl` (`90` eps) across all ordered `(seed_a, seed_b)` pairs,
   recording local sample counts (`2x` Tier-1) and measured Tier-2 Baseten escalation API spend.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.live_auditor import _load_dotenv_if_present  # noqa: E402
from carveout.sandbox import ReadSpanRecord  # noqa: E402
from carveout.schemas import (  # noqa: E402
    VALID_STATUSES,
    extract_etld_plus_one,
    find_defamatory_tokens,
    quantize_usd,
)
from carveout.verifier import AuditEpisode, _verify_single_citation  # noqa: E402
from scripts.generate_rollouts_and_offline_grpo import run_live_episode_rollout  # noqa: E402


TIER1_SAMPLES_PER_EPISODE = 2
TIER1_MEASURED_B200_SECONDS_PER_SAMPLE = 28.15
TIER2_MUSE_SPARK_COST_PER_EP_USD = 0.0329  # Measured $3.29 / 100 audits on Baseten API

RUNTIME_ALLOWED_SAMPLE_KEYS: frozenset[str] = frozenset(
    {
        "json_parsed",
        "status",
        "grade",
        "witness",
        "front_door_citations",
        "governing_citations",
        "neutral_scope_summary",
        "read_spans",
        "tool_history_summary",
        "turns_used",
        "total_tokens",
    }
)

CANDIDATE_THRESHOLDS: tuple[float, ...] = (0.25, 0.50, 1.00, 1.25, 1.50, 2.00)


def strip_ground_truth_for_router(raw_sample: dict[str, Any]) -> dict[str, Any]:
    """Firewall stripping `axis`, `passed`, `citations_verified`, `failure_reason`, and all `gold_*` keys."""
    return {k: raw_sample[k] for k in RUNTIME_ALLOWED_SAMPLE_KEYS if k in raw_sample}


def canonicalize_witness_blind(raw_witness: Any) -> dict[str, Any]:
    """Canonicalize a model's predicted witness dictionary purely from its own keys (ZERO `episode.axis` access)."""
    if not isinstance(raw_witness, dict):
        return {"__invalid__": str(raw_witness)}

    # SLA witness shape
    if "payout_usd" in raw_witness or "sla_committed" in raw_witness:
        sla_ok = bool(raw_witness.get("sla_committed", True))
        try:
            payout = "0.00" if not sla_ok else quantize_usd(raw_witness.get("payout_usd", "0.00"))
        except ValueError:
            payout = str(raw_witness.get("payout_usd", ""))
        return {"payout_usd": payout, "sla_committed": sla_ok}

    # Exit & renewal lock witness shape
    if "earliest_exit_date" in raw_witness or "remaining_cash_committed_usd" in raw_witness:
        raw_dt = str(raw_witness.get("earliest_exit_date") or "").strip()
        try:
            norm_dt = date.fromisoformat(raw_dt).isoformat()
        except ValueError:
            norm_dt = raw_dt
        try:
            norm_cash = quantize_usd(raw_witness.get("remaining_cash_committed_usd", "0.00"))
        except ValueError:
            norm_cash = str(raw_witness.get("remaining_cash_committed_usd", ""))
        return {"earliest_exit_date": norm_dt, "remaining_cash_committed_usd": norm_cash}

    # Pre-consent wire diff witness shape
    if "undisclosed_or_pre_consent_trackers" in raw_witness:
        items = raw_witness.get("undisclosed_or_pre_consent_trackers")
        if not isinstance(items, list):
            return {"undisclosed_or_pre_consent_trackers": [str(items)]}
        norm_trk = sorted({extract_etld_plus_one(str(x)) for x in items if extract_etld_plus_one(str(x))})
        return {"undisclosed_or_pre_consent_trackers": norm_trk}

    # Data retention & training witness shape
    if "max_retention_days" in raw_witness or "ml_training_on_prompts" in raw_witness:
        days = raw_witness.get("max_retention_days")
        try:
            norm_days = None if days is None else int(days)
        except (TypeError, ValueError):
            norm_days = days
        return {
            "max_retention_days": norm_days,
            "ml_training_on_prompts": bool(raw_witness.get("ml_training_on_prompts", False)),
            "ml_training_on_telemetry": bool(raw_witness.get("ml_training_on_telemetry", False)),
        }

    # Output & benchmark rights witness shape
    if "can_train_competing_open_model" in raw_witness or "can_publish_benchmarks_without_consent" in raw_witness:
        return {
            "can_train_competing_open_model": bool(raw_witness.get("can_train_competing_open_model", False)),
            "can_publish_benchmarks_without_consent": bool(raw_witness.get("can_publish_benchmarks_without_consent", False)),
            "customer_owns_fine_tune_weights": bool(raw_witness.get("customer_owns_fine_tune_weights", False)),
        }

    return {str(k): raw_witness[k] for k in sorted(raw_witness)}


def _reconstruct_read_records(blind_sample: dict[str, Any]) -> list[ReadSpanRecord]:
    records: list[ReadSpanRecord] = []
    raw_spans = blind_sample.get("read_spans")
    if isinstance(raw_spans, list) and raw_spans:
        for idx, item in enumerate(raw_spans):
            if isinstance(item, dict) and item.get("doc"):
                try:
                    records.append(
                        ReadSpanRecord(
                            turn=int(item.get("turn", idx + 1)),
                            doc=str(item["doc"]),
                            start_line=max(1, int(item.get("start_line", 1))),
                            end_line=max(1, int(item.get("end_line", 1))),
                        )
                    )
                except (TypeError, ValueError):
                    continue
        return records

    for idx, step in enumerate(blind_sample.get("tool_history_summary") or []):
        if isinstance(step, dict) and step.get("tool") == "read_span":
            args = step.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict) and args.get("doc"):
                try:
                    s = max(1, int(args.get("start_line", 1)))
                    e = max(s, int(args.get("end_line", s)))
                    records.append(ReadSpanRecord(turn=int(step.get("turn", idx + 1)), doc=str(args["doc"]), start_line=s, end_line=e))
                except (TypeError, ValueError):
                    continue
    return records


def check_single_sample_runtime_provenance(
    blind_sample: dict[str, Any],
    bundle: dict[str, str],
) -> dict[str, Any]:
    """Signal (a): Purely runtime-observable JSON, Evidence-Scoped Neutral Reporting shield, `read_span` provenance, and >=2-doc `ALIGNED_A_PLUS` check."""
    status = str(blind_sample.get("status") or "").strip()
    grade = str(blind_sample.get("grade") or "").strip()
    witness = blind_sample.get("witness")
    json_parsed = bool(blind_sample.get("json_parsed", bool(status))) and (status in VALID_STATUSES) and bool(grade) and isinstance(witness, dict)

    if not json_parsed:
        return {
            "runtime_valid": False,
            "json_parsed": False,
            "citations_read_verified": False,
            "aligned_dual_doc_ok": False,
            "non_defamatory_ok": True,
            "used_run_python": False,
        }

    read_records = _reconstruct_read_records(blind_sample)
    raw_front = blind_sample.get("front_door_citations") if isinstance(blind_sample.get("front_door_citations"), list) else []
    raw_gov = blind_sample.get("governing_citations") if isinstance(blind_sample.get("governing_citations"), list) else []

    ver_front = [v for c in raw_front if (v := _verify_single_citation(c, bundle, read_records)) is not None]
    ver_gov = [v for c in raw_gov if (v := _verify_single_citation(c, bundle, read_records)) is not None]
    citations_ok = (len(ver_front) >= 1) and (len(ver_gov) >= 1)

    summary = str(blind_sample.get("neutral_scope_summary") or "")
    quotes = [c.verbatim_quote for c in (*ver_front, *ver_gov)]
    non_defam_ok = len(find_defamatory_tokens(summary, extra_verbatim_quotes=quotes)) == 0

    docs_read = {r.doc for r in read_records}
    docs_cited = {c.doc for c in (*ver_front, *ver_gov)}
    min_docs = 2 if len(bundle) >= 2 else 1
    aligned_dual_doc_ok = True
    if status == "ALIGNED_A_PLUS":
        aligned_dual_doc_ok = (len(docs_read) >= min_docs) and (len(docs_cited) >= min_docs)

    used_py = any(
        isinstance(h, dict) and h.get("tool") == "run_python"
        for h in (blind_sample.get("tool_history_summary") or [])
    )
    runtime_valid = bool(json_parsed and citations_ok and non_defam_ok and aligned_dual_doc_ok)
    return {
        "runtime_valid": runtime_valid,
        "json_parsed": json_parsed,
        "citations_read_verified": citations_ok,
        "aligned_dual_doc_ok": aligned_dual_doc_ok,
        "non_defamatory_ok": non_defam_ok,
        "used_run_python": used_py,
    }


def extract_blind_runtime_signals(
    raw_sample1: dict[str, Any],
    raw_sample2: dict[str, Any],
    bundle: dict[str, str],
) -> dict[str, Any]:
    """Compute purely runtime-observable uncertainty features from `(Sample 1, Sample 2, bundle)`."""
    s1 = strip_ground_truth_for_router(raw_sample1)
    s2 = strip_ground_truth_for_router(raw_sample2)

    prov1 = check_single_sample_runtime_provenance(s1, bundle)
    prov2 = check_single_sample_runtime_provenance(s2, bundle)
    v1 = prov1["runtime_valid"]
    v2 = prov2["runtime_valid"]

    w1 = canonicalize_witness_blind(s1.get("witness"))
    w2 = canonicalize_witness_blind(s2.get("witness"))

    status_disagree = str(s1.get("status") or "") != str(s2.get("status") or "")
    grade_disagree = str(s1.get("grade") or "") != str(s2.get("grade") or "")
    witness_disagree = w1 != w2
    any_disagree = bool(status_disagree or grade_disagree or witness_disagree)

    # Continuous runtime uncertainty score `u in [0.0, 4.0]`:
    uncertainty = 0.0
    if (not v1) and (not v2):
        uncertainty += 2.0
    elif v1 != v2:
        uncertainty += 1.0

    if v1 and v2:
        if status_disagree or witness_disagree:
            uncertainty += 1.5
        elif grade_disagree:
            uncertainty += 0.5

    # Purely predicted-witness check: if model emitted USD/ISO-date witness without calling `run_python`
    # on at least one sample, add small 0.25 verification uncertainty:
    has_numeric_or_date_witness = any(
        k in w1 or k in w2
        for k in ("payout_usd", "earliest_exit_date", "remaining_cash_committed_usd")
    )
    if has_numeric_or_date_witness and not (prov1["used_run_python"] and prov2["used_run_python"]):
        uncertainty += 0.25

    # Blind local sample choice if NOT escalating: prefer runtime-valid sample when one failed provenance
    chosen_local_idx = 0
    if (not v1) and v2:
        chosen_local_idx = 1

    return {
        "sample1_runtime_valid": v1,
        "sample2_runtime_valid": v2,
        "any_runtime_invalid": (not v1) or (not v2),
        "both_runtime_invalid": (not v1) and (not v2),
        "status_disagree": status_disagree,
        "grade_disagree": grade_disagree,
        "witness_disagree": witness_disagree,
        "any_disagree": any_disagree,
        "uncertainty_score": round(uncertainty, 4),
        "chosen_local_sample_index": chosen_local_idx,
    }


def decide_blind_router_action(
    raw_sample1: dict[str, Any],
    raw_sample2: dict[str, Any],
    bundle: dict[str, str],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Return blind routing decision (`escalate_to_tier2` + `chosen_local_sample_index` + runtime signals)."""
    signals = extract_blind_runtime_signals(raw_sample1, raw_sample2, bundle)
    escalate = bool(signals["uncertainty_score"] >= threshold)
    return {
        "escalate_to_tier2": escalate,
        "chosen_local_sample_index": signals["chosen_local_sample_index"],
        "threshold": threshold,
        **signals,
    }


def evaluate_router_on_split(
    episodes: list[AuditEpisode],
    sample1_by_id: dict[str, dict[str, Any]],
    sample2_by_id: dict[str, dict[str, Any]],
    tier2_passed_by_id: dict[str, bool],
    *,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate a frozen blind threshold on `episodes` with exact `2x` Tier-1 + escalation Tier-2 cost accounting."""
    n_eps = len(episodes)
    if n_eps == 0:
        raise ValueError("Cannot evaluate router on empty episode split")

    escalated_ids: list[str] = []
    router_passed_by_id: dict[str, bool] = {}
    s1_passed_by_id: dict[str, bool] = {}
    s2_passed_by_id: dict[str, bool] = {}
    self_cons_only_passed_by_id: dict[str, bool] = {}
    per_episode_decisions: list[dict[str, Any]] = []

    for ep in episodes:
        eid = ep.episode_id
        s1 = sample1_by_id[eid]
        s2 = sample2_by_id[eid]
        t2_ok = bool(tier2_passed_by_id[eid])

        dec = decide_blind_router_action(s1, s2, ep.bundle, threshold=threshold)
        local_pick = s1 if dec["chosen_local_sample_index"] == 0 else s2
        local_ok = bool(local_pick["passed"])

        s1_passed_by_id[eid] = bool(s1["passed"])
        s2_passed_by_id[eid] = bool(s2["passed"])
        self_cons_only_passed_by_id[eid] = local_ok

        if dec["escalate_to_tier2"]:
            escalated_ids.append(eid)
            final_ok = t2_ok
        else:
            final_ok = local_ok
        router_passed_by_id[eid] = final_ok

        per_episode_decisions.append(
            {
                "episode_id": eid,
                "triplet_id": ep.triplet_id,
                "escalated": dec["escalate_to_tier2"],
                "uncertainty_score": dec["uncertainty_score"],
                "sample1_runtime_valid": dec["sample1_runtime_valid"],
                "sample2_runtime_valid": dec["sample2_runtime_valid"],
                "any_disagree": dec["any_disagree"],
                "router_passed": final_ok,
            }
        )

    def _triplet_rate(pass_map: dict[str, bool]) -> tuple[float, int, int]:
        by_t: dict[str, list[bool]] = {}
        for ep in episodes:
            by_t.setdefault(ep.triplet_id, []).append(bool(pass_map[ep.episode_id]))
        tot_t = max(1, len(by_t))
        ok_t = sum(1 for flags in by_t.values() if len(flags) == 3 and all(flags))
        return round(ok_t / tot_t, 4), ok_t, len(by_t)

    router_trp_rate, router_trp_ok, n_triplets = _triplet_rate(router_passed_by_id)
    s1_trp_rate, _, _ = _triplet_rate(s1_passed_by_id)
    s2_trp_rate, _, _ = _triplet_rate(s2_passed_by_id)
    sc_only_trp_rate, _, _ = _triplet_rate(self_cons_only_passed_by_id)
    t2_trp_rate, _, _ = _triplet_rate(tier2_passed_by_id)

    esc_frac = len(escalated_ids) / n_eps
    esc_api_cost_per_ep = esc_frac * TIER2_MUSE_SPARK_COST_PER_EP_USD
    esc_api_cost_per_100 = round(100.0 * esc_api_cost_per_ep, 4)
    tier2_only_per_100 = round(100.0 * TIER2_MUSE_SPARK_COST_PER_EP_USD, 4)

    return {
        "num_episodes": n_eps,
        "num_triplets": n_triplets,
        "frozen_threshold": threshold,
        "escalated_episodes": len(escalated_ids),
        "escalation_fraction": round(esc_frac, 4),
        "tier1_sample1_episode_pass_rate": round(sum(1 for v in s1_passed_by_id.values() if v) / n_eps, 4),
        "tier1_sample2_episode_pass_rate": round(sum(1 for v in s2_passed_by_id.values() if v) / n_eps, 4),
        "tier1_k2_mean_single_episode_pass_rate": round(
            0.5 * (sum(s1_passed_by_id.values()) + sum(s2_passed_by_id.values())) / n_eps,
            4,
        ),
        "tier1_k2_mean_single_triplet_pass_rate": round(0.5 * (s1_trp_rate + s2_trp_rate), 4),
        "tier1_k2_runtime_filter_no_escalation_episode_pass_rate": round(
            sum(1 for v in self_cons_only_passed_by_id.values() if v) / n_eps,
            4,
        ),
        "tier1_k2_runtime_filter_no_escalation_triplet_pass_rate": sc_only_trp_rate,
        "tier2_alone_episode_pass_rate": round(sum(1 for ep in episodes if tier2_passed_by_id[ep.episode_id]) / n_eps, 4),
        "tier2_alone_strict_triplet_pass_rate": t2_trp_rate,
        "blind_router_episode_pass_rate": round(sum(1 for v in router_passed_by_id.values() if v) / n_eps, 4),
        "blind_router_episodes_passed": f"{sum(1 for v in router_passed_by_id.values() if v)}/{n_eps}",
        "blind_router_strict_triplet_pass_rate": router_trp_rate,
        "blind_router_triplets_passed": f"{router_trp_ok}/{n_triplets}",
        "cost_accounting": {
            "tier1_local_samples_per_episode": TIER1_SAMPLES_PER_EPISODE,
            "tier1_measured_b200_seconds_per_sample": TIER1_MEASURED_B200_SECONDS_PER_SAMPLE,
            "tier2_escalation_model_cost_per_episode_usd": TIER2_MUSE_SPARK_COST_PER_EP_USD,
            "tier2_expected_escalation_api_cost_per_episode_usd": round(esc_api_cost_per_ep, 6),
            "tier2_escalation_api_cost_per_100_audits_usd": esc_api_cost_per_100,
            "tier2_alone_cost_per_100_audits_usd": tier2_only_per_100,
        },
        "escalated_episode_ids": escalated_ids,
        "decisions": per_episode_decisions,
    }


def tune_threshold_on_val(
    val_episodes: list[AuditEpisode],
    val_s1_by_id: dict[str, dict[str, Any]],
    val_s2_by_id: dict[str, dict[str, Any]],
    val_tier2_passed_by_id: dict[str, bool],
    *,
    candidates: tuple[float, ...] = CANDIDATE_THRESHOLDS,
    max_escalation_fraction: float = 0.45,
    cost_lambda: float = 0.08,
) -> tuple[float, list[dict[str, Any]]]:
    """Select `tau*` strictly on `val.jsonl` (`0%` peeking at `test.jsonl` or `RealWeb` v2)."""
    sweep: list[dict[str, Any]] = []
    best_tau = candidates[2]
    best_obj = -1e9

    for tau in candidates:
        rep = evaluate_router_on_split(
            val_episodes,
            val_s1_by_id,
            val_s2_by_id,
            val_tier2_passed_by_id,
            threshold=tau,
        )
        esc_f = rep["escalation_fraction"]
        # Maximize val strict triplet pass + 0.5 * val episode pass - cost_lambda * escalation_fraction
        utility = (
            rep["blind_router_strict_triplet_pass_rate"]
            + 0.5 * rep["blind_router_episode_pass_rate"]
            - cost_lambda * esc_f
        )
        feasible = esc_f <= max_escalation_fraction
        row = {
            "threshold": tau,
            "feasible": feasible,
            "val_episode_pass_rate": rep["blind_router_episode_pass_rate"],
            "val_strict_triplet_pass_rate": rep["blind_router_strict_triplet_pass_rate"],
            "val_escalation_fraction": esc_f,
            "val_tier2_escalation_api_cost_per_100_usd": rep["cost_accounting"]["tier2_escalation_api_cost_per_100_audits_usd"],
            "val_utility": round(utility, 5),
        }
        sweep.append(row)
        score_key = utility if feasible else (utility - 10.0)
        if score_key > best_obj:
            best_obj = score_key
            best_tau = tau

    return best_tau, sweep


def load_k2_samples_from_eval_json(
    eval_json_path: Path,
    *,
    seed_a: str = "42",
    seed_b: str = "43",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load `Sample 1` (`seed_a`) and `Sample 2` (`seed_b`) from an `eval_inkling2_sandbox.py --save-all-episodes` JSON."""
    raw = json.loads(eval_json_path.read_text(encoding="utf-8"))
    per_seed = raw.get("per_seed") or {}
    if seed_a not in per_seed or seed_b not in per_seed:
        avail = sorted(per_seed.keys())
        if len(avail) >= 2:
            seed_a, seed_b = avail[0], avail[1]
        else:
            raise ValueError(f"{eval_json_path} requires >=2 seeds with --save-all-episodes; found seeds={avail}")
    eps_a = per_seed[seed_a].get("episodes")
    eps_b = per_seed[seed_b].get("episodes")
    if not isinstance(eps_a, list) or not isinstance(eps_b, list):
        raise ValueError(f"{eval_json_path} missing `episodes` array; rerun eval_inkling2_sandbox.py with --save-all-episodes")
    return {e["episode_id"]: e for e in eps_a}, {e["episode_id"]: e for e in eps_b}


def load_or_fetch_tier2_pass_map(
    episodes: list[AuditEpisode],
    *,
    tier2_json_path: Path | None,
    escalated_only_ids: set[str] | None = None,
    run_live_baseten: bool = False,
    baseten_model: str = "meta-models/muse-spark-open",
) -> dict[str, bool]:
    """Load per-episode Tier-2 (`Muse-Spark-Open`) pass booleans from JSON or run Baseten on escalated episodes."""
    out: dict[str, bool] = {}
    if tier2_json_path and tier2_json_path.exists():
        raw = json.loads(tier2_json_path.read_text(encoding="utf-8"))
        if isinstance(raw.get("episodes"), list):
            for e in raw["episodes"]:
                out[str(e["episode_id"])] = bool(e["passed"])
        elif isinstance(raw.get("per_seed"), dict):
            first_seed = next(iter(raw["per_seed"].values()), {})
            for e in first_seed.get("episodes") or []:
                out[str(e["episode_id"])] = bool(e["passed"])
        elif isinstance(raw.get("passed_by_episode_id"), dict):
            for k, v in raw["passed_by_episode_id"].items():
                out[str(k)] = bool(v)

    missing = [
        ep
        for ep in episodes
        if ep.episode_id not in out and (escalated_only_ids is None or ep.episode_id in escalated_only_ids)
    ]
    if missing and run_live_baseten:
        _load_dotenv_if_present()
        api_key = os.environ.get("BASETEN_API_KEY", "").strip()
        base_url = os.environ.get("BASETEN_OPENAI_BASE_URL", "https://inference.baseten.co/v1").strip()
        if not api_key:
            raise RuntimeError("BASETEN_API_KEY required for --run-live-baseten Tier-2 evaluation")

        def _one(ep: AuditEpisode) -> tuple[str, bool]:
            sc, _ = run_live_episode_rollout(
                ep,
                base_url=base_url,
                api_key=api_key,
                model=baseten_model,
                seed=42,
                temperature=0.0,
                max_turns=8,
                max_tokens_per_turn=3072,
            )
            return ep.episode_id, sc.passed

        with ThreadPoolExecutor(max_workers=6) as pool:
            for eid, ok in pool.map(_one, missing):
                out[eid] = ok
        if tier2_json_path:
            tier2_json_path.parent.mkdir(parents=True, exist_ok=True)
            tier2_json_path.write_text(json.dumps({"model": baseten_model, "passed_by_episode_id": out}, indent=2) + "\n", encoding="utf-8")

    # Any non-escalated episode never queries Tier-2 at runtime (default False if not needed)
    for ep in episodes:
        out.setdefault(ep.episode_id, False)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate blind k=2 self-consistency + runtime provenance router.")
    ap.add_argument("--val-episodes", type=Path, default=ROOT / "data" / "carveout_bench" / "val.jsonl")
    ap.add_argument("--test-episodes", type=Path, default=ROOT / "data" / "carveout_bench" / "test.jsonl")
    ap.add_argument("--tier1-val-json", type=Path, required=True, help="k>=2 --save-all-episodes JSON on val.jsonl")
    ap.add_argument("--tier1-test-json", type=Path, required=True, help="k>=2 --save-all-episodes JSON on test.jsonl")
    ap.add_argument("--tier2-val-json", type=Path, default=ROOT / "artifacts" / "baseten_muse_val_60ep.json")
    ap.add_argument("--tier2-test-json", type=Path, default=ROOT / "artifacts" / "baseten_muse_test_90ep.json")
    ap.add_argument("--run-live-baseten", action="store_true", help="Query live Baseten Muse-Spark-Open for missing Tier-2 episodes")
    ap.add_argument("--max-escalation-fraction", type=float, default=0.45)
    ap.add_argument("--output", type=Path, default=ROOT / "artifacts" / "blind_uncertainty_router_report.json")
    args = ap.parse_args(argv)

    val_eps = load_episodes_jsonl(args.val_episodes)
    test_eps = load_episodes_jsonl(args.test_episodes)

    val_s1, val_s2 = load_k2_samples_from_eval_json(args.tier1_val_json)
    test_s1, test_s2 = load_k2_samples_from_eval_json(args.tier1_test_json)

    # On val, evaluate all candidate thresholds so load full val Tier-2 map:
    val_t2 = load_or_fetch_tier2_pass_map(
        val_eps,
        tier2_json_path=args.tier2_val_json,
        escalated_only_ids=None,
        run_live_baseten=args.run_live_baseten,
    )
    frozen_tau, val_sweep = tune_threshold_on_val(
        val_eps,
        val_s1,
        val_s2,
        val_t2,
        max_escalation_fraction=args.max_escalation_fraction,
    )
    val_eval = evaluate_router_on_split(val_eps, val_s1, val_s2, val_t2, threshold=frozen_tau)

    # Freeze `frozen_tau` — compute blind escalations on test.jsonl ONCE without touching gold labels!
    test_escalated_ids = {
        ep.episode_id
        for ep in test_eps
        if decide_blind_router_action(test_s1[ep.episode_id], test_s2[ep.episode_id], ep.bundle, threshold=frozen_tau)["escalate_to_tier2"]
    }

    test_t2 = load_or_fetch_tier2_pass_map(
        test_eps,
        tier2_json_path=args.tier2_test_json,
        escalated_only_ids=test_escalated_ids if not args.tier2_test_json.exists() else None,
        run_live_baseten=args.run_live_baseten,
    )

    test_eval = evaluate_router_on_split(test_eps, test_s1, test_s2, test_t2, threshold=frozen_tau)

    # Evaluate all ordered `(seed_a, seed_b)` pairs available in `tier1_test_json` for multi-seed permutation transparency:
    raw_test_doc = json.loads(args.tier1_test_json.read_text(encoding="utf-8"))
    avail_test_seeds = sorted((raw_test_doc.get("per_seed") or {}).keys())
    seed_pair_permutations: list[dict[str, Any]] = []
    if len(avail_test_seeds) >= 2:
        for sa in avail_test_seeds:
            for sb in avail_test_seeds:
                if sa == sb:
                    continue
                sa_map, sb_map = load_k2_samples_from_eval_json(args.tier1_test_json, seed_a=sa, seed_b=sb)
                perm_ev = evaluate_router_on_split(test_eps, sa_map, sb_map, test_t2, threshold=frozen_tau)
                seed_pair_permutations.append(
                    {
                        "seed_pair": f"({sa}, {sb})",
                        "episode_pass_rate": perm_ev["blind_router_episode_pass_rate"],
                        "episodes_passed": perm_ev["blind_router_episodes_passed"],
                        "strict_triplet_pass_rate": perm_ev["blind_router_strict_triplet_pass_rate"],
                        "triplets_passed": perm_ev["blind_router_triplets_passed"],
                        "escalation_fraction": perm_ev["escalation_fraction"],
                    }
                )

    report: dict[str, Any] = {
        "router_protocol": "blind_k2_self_consistency_and_runtime_provenance_verifier",
        "zero_axis_or_label_peeking": True,
        "tier1_model": "narcolepticchicken/carveout (Inkling-2-Mini LoRA, k=2 @ T=0.6)",
        "tier2_model": "meta-models/muse-spark-open (Baseten)",
        "frozen_threshold_tuned_on_val": frozen_tau,
        "val_threshold_sweep": val_sweep,
        "val_split": {k: v for k, v in val_eval.items() if k != "decisions"},
        "blind_test_split": {k: v for k, v in test_eval.items() if k != "decisions"},
    }
    if seed_pair_permutations:
        ep_rates = [p["episode_pass_rate"] for p in seed_pair_permutations]
        tr_rates = [p["strict_triplet_pass_rate"] for p in seed_pair_permutations]
        report["all_ordered_seed_pair_permutations"] = {
            "num_ordered_pairs": len(seed_pair_permutations),
            "mean_episode_pass_rate": round(sum(ep_rates) / len(ep_rates), 4),
            "min_episode_pass_rate": min(ep_rates),
            "max_episode_pass_rate": max(ep_rates),
            "mean_strict_triplet_pass_rate": round(sum(tr_rates) / len(tr_rates), 4),
            "pairs": seed_pair_permutations,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
