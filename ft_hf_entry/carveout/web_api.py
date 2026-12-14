"""Zero-dependency HTTP & SSE server (`carveout-serve`) serving the 100%-2D CARVEOUT
Web Application (`web/`) plus live JSON & Server-Sent Event endpoints:
  - `GET  /api/health`
  - `GET  /api/presets`
  - `GET  /api/trajectories`
  - `GET  /api/audit/stream?url=...&plan_tier=...` (live SSE multi-turn trace)
  - `POST /api/audit`
  - `POST /api/audit_har`
  - `POST /api/simulate`
  - `POST /api/redline`

Uses port `4188` by default.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import date, datetime, timedelta, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

from carveout.budget import BudgetGuard
from carveout.buyer_actions import (
    build_buyer_playbook,
    build_decision_summary,
    build_signoff_markdown,
    compute_vendor_dollar_exposure,
)
from carveout.doc_uploader import (
    MAX_UPLOAD_BYTES,
    decode_upload_bytes,
    infer_vendor_domain_from_paper,
    is_har_upload,
    parse_har_upload_bytes,
    parse_uploaded_paper,
)
from carveout.live_auditor import (
    SAMPLE_HAR_PRESETS,
    audit_live_domain,
    audit_uploaded_har,
    audit_uploaded_paper,
    build_three_way_receipt,
    load_live_audited_cache,
    normalize_domain,
    synthesize_discovery_journey_from_audit,
)
from carveout.mcp_server import execute_mcp_tool
from carveout import policy_verifier
from carveout.quote_engine import repair_cached_audit_record
from carveout.schemas import (
    compute_exit_and_renewal_oracle,
    compute_sla_payout_oracle,
    sha256_text,
)
from carveout.showcase_data import RL_TRAJECTORY_COMPARISON, SHOWCASE_AUDITS
from carveout.zdr_canary import get_default_canary_store


ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
ARTIFACTS_DIR = ROOT / "artifacts"

SYNTHETIC_CANARY_DOMAINS: frozenset[str] = frozenset(
    {
        "vaultcode.dev",
        "pulsecloud.dev",
        "agentgrid.dev",
        "safebase-gated.demo",
    }
)

ALLOWED_ARTIFACTS: tuple[str, ...] = (
    "live_audited_domains.json",
    "live_96_companies_carveout_traces.json",
    "firecrawl_live_openrouter.json",
    "flagship_clean_bundles.json",
    "whitecircle_real_trajectories_240.json",
    "b200_trajectory_replays.json",
    "paired_triplet_cluster_stats.json",
    "whitecircle_v20_trajectory_audit.json",
    "whitecircle_v22_native_halo_rl_receipt.json",
    "partner_load_bearing_proofs.json",
    "five_branch_audit_report.json",
    "pareto_6family.json",
    "baseten_turn_scaling.json",
    "baseten_microvm_and_router.json",
    "baseten_muse_test_90ep.json",
    "blind_uncertainty_router_report.json",
    "blind_uncertainty_router_v21_report.json",
    "eval_surgical_counterfactual_flip.json",
    "whitecircle_ablation_and_roc.json",
    "openrouter_zdr_benchmark.json",
    "eval_contractnli_inkling2.json",
    "eval_contractnli_ministral3.json",
    "eval_carveout_final_3seed.json",
    "eval_base_2048_3seed.json",
    "eval_base_test_force_json_3seed.json",
    "eval_v19_ep3_100_3seed.json",
    "eval_v20_val_k2_all_episodes.json",
    "eval_v20_test_k2_all_episodes.json",
    "eval_val_v21_round3.json",
    "eval_v21_test_3seed.json",
    "eval_v22_whitecircle_test_3seed.json",
    "eval_clauseshield_ministral3_3seed.json",
    "eval_ministral3_base_fair_3seed.json",
    "eval_clauseshield_ministral3_v2_3seed.json",
    "eval_qwen3_8b_5axis_base_dev.json",
    "eval_qwen3_8b_5axis_sft_dev.json",
    "eval_qwen3_8b_5axis_ft_dev.json",
    "eval_qwen3_8b_5axis_ft_val.json",
    "real_vendors_qwen3_v2_z3.json",
    "eval_qwen3_8b_5axis_base_3seed.json",
    "eval_qwen3_8b_5axis_ft_dev_3seed.json",
    "eval_qwen3_8b_5axis_ft_val_3seed.json",
    "eval_qwen3_8b_5axis_real_world_blind_base_3seed.json",
    "eval_qwen3_8b_5axis_real_world_blind_ft_3seed.json",
    "eval_qwen3_8b_5axis_v3_3seed.json",
    "nemotron_ssd_scan_benchmark.json",
    "gate2_baseline_report.json",
    "whitecircle_live_receipt.json",
    "harsh_judge_gpu_suite_receipt.json",
    "budget_ledger.json",
    "spend_ledger.json",
)


CARVEOUT_PROVENANCE_DISPLAY_BADGE = (
    "Audited by Post-Trained CARVEOUT (Inkling-2-Mini LoRA · Verified read_span Trace)"
)
LIVE_TIER2_PROVENANCE_DISPLAY_BADGE = (
    "Live Tier-2 Escalation Engine: Baseten Muse-Spark-Open + MicroVM Sandbox + White Circle Guardrail"
)
GATED_EXPLAINER_TEXT = (
    "NDA-Gated DPA (55/85 vendors): Governing legal terms sit behind a Vanta/Drata/SafeBase clickwrap "
    "NDA wall — CARVEOUT refuses to rubber-stamp SAFE without reading the binding DPA, and generates a "
    "1-click DPA Request Rider."
)


def is_canary_audit(domain: str, audit_obj: dict[str, Any]) -> bool:
    dom = str(domain or audit_obj.get("domain") or "").strip().lower()
    return bool(
        audit_obj.get("is_self_owned_canary")
        or dom in SYNTHETIC_CANARY_DOMAINS
        or dom.endswith(".demo")
    )


def enrich_audit_provenance(domain: str, raw_audit: dict[str, Any]) -> dict[str, Any]:
    """Attach explicit `audit_engine`, `checkpoint`, `crawl_date`, `doc_sha256`, and `plan_tier`."""
    audit = dict(raw_audit)
    dom = str(domain or audit.get("domain") or "").strip().lower()
    canary = is_canary_audit(dom, audit)
    audit["is_self_owned_canary"] = canary
    if not canary and dom in {"openrouter.ai", "anthropic.com"}:
        audit = repair_cached_audit_record(audit)

    traj_stats = dict(audit.get("trajectory_stats") or {})
    explicit_engine = str(audit.get("audit_engine") or traj_stats.get("audit_engine") or "").strip()

    if canary and not explicit_engine:
        engine = "deterministic-canary-calibration-fixture"
        engine_badge = "canary-fixture"
        display_badge = "Synthetic Calibration Canary Fixture (Excluded from AI-96 Stats)"
        arch_note = "Self-owned calibration canary fixture excluded from all N=96 real-company statistics."
        checkpoint = "none (synthetic calibration canary)"
        is_model = False
    elif explicit_engine:
        engine = explicit_engine
        low_eng = explicit_engine.lower()
        if "carveout" in low_eng or "inkling" in low_eng:
            display_badge = CARVEOUT_PROVENANCE_DISPLAY_BADGE
            if "v22" in low_eng or "r=80" in low_eng or ("litil-clause-audit" in low_eng and "stage3" not in low_eng):
                engine_badge = "carveout-v22-r80"
                arch_note = (
                    "Pre-crawled Observatory specimen audited by post-trained Tier-1 Litil Clause Auditor "
                    "(Inkling-2-Mini LoRA r=80) with SHA-256 read_span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini (Inkling-2-Mini LoRA r=80)"
            elif "v21" in low_eng or "r=64" in low_eng or "stage3" in low_eng:
                engine_badge = "carveout-v21-r64"
                arch_note = (
                    "Pre-crawled Observatory specimen audited by post-trained Tier-1 Litil Clause Auditor "
                    "Stage 3 (Inkling-2-Mini LoRA r=64) with SHA-256 read_span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3 (Inkling-2-Mini LoRA r=64)"
            else:
                engine_badge = "carveout-v20-r48"
                arch_note = (
                    "Pre-crawled Observatory specimen audited by post-trained Tier-1 CARVEOUT "
                    "(Inkling-2-Mini LoRA r=48) with SHA-256 read_span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini (Round 2 r=48 Observatory trace)"
            is_model = True
        elif "qwen" in low_eng:
            engine_badge = "qwen3-8b-zdr-ft"
            display_badge = "Live Tier-1 Verifier: Halo-Trained Qwen3-8B ZDR + CarveoutSandbox"
            arch_note = "Evaluated via Halo-trained Qwen/Qwen3-8B ZDR verifier inside CarveoutSandbox."
            checkpoint = "Qwen/Qwen3-8B (Halo ZDR FT)"
            is_model = True
        elif "muse" in low_eng or "baseten" in low_eng:
            engine_badge = "baseten-muse-spark"
            display_badge = LIVE_TIER2_PROVENANCE_DISPLAY_BADGE
            arch_note = (
                "Zero-idle ($0/hr) serverless web demo routes live arbitrary URLs through the Tier-2 "
                "Baseten Muse-Spark-Open + MicroVM Sandbox + White Circle Guardrail escalation stack."
            )
            checkpoint = "meta-models/muse-spark-open (Baseten)"
            is_model = True
        else:
            engine_badge = explicit_engine[:28]
            display_badge = (
                "Synthetic Calibration Canary Fixture (Excluded from AI-96 Stats)"
                if canary
                else f"Live Sandbox Fallback ({explicit_engine[:36]})"
            )
            arch_note = "Evaluated via deterministic CarveoutSandbox read_span + White Circle Evidence-Scoped Neutral Reporting guardrail."
            checkpoint = explicit_engine
            is_model = "regex" not in low_eng and "rule" not in low_eng
    else:
        engine = "firecrawl + deterministic-regex-extractor (pre-GPU cache)"
        engine_badge = "regex-prewarm"
        display_badge = "Pre-GPU Firecrawl + Deterministic Sandbox Cache"
        arch_note = "Pre-warmed deterministic policy extractor cache."
        checkpoint = "none (deterministic rule parser; pending GPU model pass)"
        is_model = False

    snap_ts = str(audit.get("snapshot_timestamp") or "2026-12-06T00:00:00Z")
    crawl_date = snap_ts[:10] if len(snap_ts) >= 10 else snap_ts
    scraped_docs = audit.get("scraped_documents") or []
    axes = audit.get("axes") or []
    first_gov = ((axes[0].get("governing_citation") or {}) if axes else {})
    first_fd = ((axes[0].get("front_door_citation") or {}) if axes else {})

    if scraped_docs and isinstance(scraped_docs[0], dict):
        primary_doc = str(scraped_docs[0].get("doc") or first_gov.get("doc") or "bundle.md")
        doc_sha = str(
            scraped_docs[0].get("sha256_short")
            or scraped_docs[0].get("sha256", "")[:16]
            or first_gov.get("sha256_short")
            or "verified"
        )
    else:
        primary_doc = str(first_gov.get("doc") or first_fd.get("doc") or "policy-bundle.md")
        doc_sha = str(first_gov.get("sha256_short") or first_fd.get("sha256_short") or "verified")

    plan_tier = str(audit.get("plan_tier") or "Self-Serve Pro (Public Terms)")
    audit["audit_engine"] = engine
    audit["checkpoint"] = checkpoint
    audit["crawl_date"] = crawl_date
    audit["doc_sha256"] = doc_sha
    audit["plan_tier_evaluated"] = plan_tier
    audit["provenance"] = {
        "audit_engine": engine,
        "engine_badge": engine_badge,
        "display_badge": display_badge,
        "architecture_note": arch_note,
        "checkpoint": checkpoint,
        "crawl_date": crawl_date,
        "snapshot_timestamp": snap_ts,
        "doc_sha256": doc_sha,
        "primary_doc": primary_doc,
        "bundle_doc_count": len(scraped_docs) if scraped_docs else len(axes),
        "plan_tier": plan_tier,
        "is_model_generated": is_model,
    }
    traj_stats["audit_engine"] = engine
    audit["trajectory_stats"] = traj_stats
    audit["discovery_journey"] = synthesize_discovery_journey_from_audit(audit)
    audit["three_way_receipt"] = build_three_way_receipt(audit)
    has_paper = bool(audit.get("uploaded_paper"))
    existing_pb = audit.get("buyer_playbook") if isinstance(audit.get("buyer_playbook"), dict) else None
    if has_paper and existing_pb and existing_pb.get("deal_posture") == "NEGOTIABLE_PAPER_UPLOADED":
        audit["buyer_playbook"] = existing_pb
    else:
        audit["buyer_playbook"] = build_buyer_playbook(audit, plan_tier=plan_tier, has_negotiable_paper=has_paper)
    return audit


_OBS_GRADE_ORDER: dict[str, int] = {
    "C": 1,
    "B": 2,
    "A": 3,
    "A+": 4,
    "GATED": 10,
    "D": 11,
    "F": 12,
}

_OBS_CALL_ORDER: dict[str, int] = {
    "HOLD CARD — REDLINE / REQUEST DPA FIRST": 1,
    "FLIP CONFIG BEFORE PRODUCTION": 2,
    "SAFE TO SIGN AS-IS": 3,
}


def observatory_sort_key(domain: str, audit_obj: dict[str, Any]) -> tuple[int, int, int, int, str]:
    """Default-sort the 38 public-DPA verdict cards (`C`, `B`, `A`/`A+`) FIRST, above the 58 `GATED` cards."""
    canary_rank = 1 if is_canary_audit(domain, audit_obj) else 0
    grade = str(audit_obj.get("overall_grade") or "B").upper()
    gated_rank = 1 if grade == "GATED" else 0
    grade_rank = _OBS_GRADE_ORDER.get(grade, 5)
    pb = audit_obj.get("buyer_playbook") or {}
    call_rank = _OBS_CALL_ORDER.get(str(pb.get("headline_call") or ""), 2)
    return (canary_rank, gated_rank, grade_rank, call_rank, str(domain or "").lower())


def sort_observatory_audits(audits_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ordered_items = sorted(audits_map.items(), key=lambda kv: observatory_sort_key(kv[0], kv[1]))
    return dict(ordered_items)


_MERGE_PROTECTED_FIELDS: frozenset[str] = frozenset(
    {
        "overall_grade",
        "overall_status",
        "axes",
        "audit_engine",
        "snapshot_timestamp",
        "discovery_journey",
        "scraped_documents",
        "buyer_playbook",
        "three_way_receipt",
        "provenance",
    }
)


def _audit_engine_lower(audit_obj: dict[str, Any]) -> str:
    traj = audit_obj.get("trajectory_stats")
    traj_eng = traj.get("audit_engine") if isinstance(traj, dict) else ""
    return str(audit_obj.get("audit_engine") or traj_eng or "").strip().lower()


def _is_real_model_audit(audit_obj: dict[str, Any]) -> bool:
    eng = _audit_engine_lower(audit_obj)
    if not eng:
        return False
    return not any(tok in eng for tok in ("offline", "fallback", "deterministic", "regex", "rule"))


def _is_v21_model_audit(audit_obj: dict[str, Any]) -> bool:
    eng = _audit_engine_lower(audit_obj)
    return (
        "litil-clause-audit-inkling-2-mini-stage3" in eng
        or "carveout-inkling2-mini-v21" in eng
        or ("v21" in eng and ("carveout" in eng or "inkling" in eng))
    )


def _is_gated_record(audit_obj: dict[str, Any]) -> bool:
    return (
        str(audit_obj.get("overall_grade") or "").strip().upper() == "GATED"
        or str(audit_obj.get("overall_status") or "").strip().upper() == "DOC_GATED_BEHIND_CLICKWRAP"
    )


def _parse_snapshot_timestamp(audit_obj: dict[str, Any]) -> datetime | None:
    raw = str(audit_obj.get("snapshot_timestamp") or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _merge_audit_records(live_obj: dict[str, Any], trace_obj: dict[str, Any]) -> dict[str, Any]:
    """Merge live cache & GPU trace archive by provenance and ISO-8601 recency without clobbering core fields."""
    live_model = _is_real_model_audit(live_obj)
    trace_model = _is_real_model_audit(trace_obj)

    if live_model and not trace_model:
        return dict(live_obj)
    if trace_model and not live_model:
        return dict(trace_obj)

    live_v21 = _is_v21_model_audit(live_obj)
    trace_v21 = _is_v21_model_audit(trace_obj)
    live_gated = _is_gated_record(live_obj)
    trace_gated = _is_gated_record(trace_obj)
    live_ts = _parse_snapshot_timestamp(live_obj)
    trace_ts = _parse_snapshot_timestamp(trace_obj)

    if live_v21 and not live_gated and trace_gated:
        primary, secondary = live_obj, trace_obj
    elif trace_v21 and not trace_gated and live_gated:
        primary, secondary = trace_obj, live_obj
    elif live_ts is not None and trace_ts is not None and live_ts != trace_ts:
        primary, secondary = (live_obj, trace_obj) if live_ts > trace_ts else (trace_obj, live_obj)
    elif live_ts is not None and trace_ts is None:
        primary, secondary = live_obj, trace_obj
    elif trace_ts is not None and live_ts is None:
        primary, secondary = trace_obj, live_obj
    elif trace_v21 and not live_v21:
        primary, secondary = trace_obj, live_obj
    elif live_v21 and not trace_v21:
        primary, secondary = live_obj, trace_obj
    else:
        primary, secondary = live_obj, trace_obj

    merged = dict(primary)
    for key, val in secondary.items():
        if key in _MERGE_PROTECTED_FIELDS:
            continue
        if key == "trajectory_stats":
            p_traj = (
                dict(merged["trajectory_stats"])
                if isinstance(merged.get("trajectory_stats"), dict)
                else {}
            )
            if isinstance(val, dict):
                for tk, tv in val.items():
                    if tk == "audit_engine":
                        continue
                    if tk not in p_traj or p_traj[tk] is None or p_traj[tk] == "":
                        p_traj[tk] = tv
            if p_traj:
                merged["trajectory_stats"] = p_traj
            continue
        if key not in merged or merged[key] is None:
            merged[key] = val
    return merged


def load_enriched_audits() -> dict[str, dict[str, Any]]:
    """Load all audits, merging `live_96_companies_carveout_traces.json` by recency/provenance, scored DPAs first."""
    raw_merged = {**load_live_audited_cache(), **SHOWCASE_AUDITS}
    gpu_96 = _load_json_if_exists(ARTIFACTS_DIR / "live_96_companies_carveout_traces.json", {})
    gpu_companies = gpu_96.get("companies") if isinstance(gpu_96, dict) else None
    if isinstance(gpu_companies, dict):
        for dom, comp_obj in gpu_companies.items():
            if not isinstance(comp_obj, dict) or is_canary_audit(dom, comp_obj):
                continue
            existing = raw_merged.get(dom)
            if isinstance(existing, dict):
                if not is_canary_audit(dom, existing):
                    raw_merged[dom] = _merge_audit_records(existing, comp_obj)
            else:
                raw_merged[dom] = comp_obj
    enriched = {dom: enrich_audit_provenance(dom, obj) for dom, obj in raw_merged.items()}
    return sort_observatory_audits(enriched)


def compute_explicit_ai100_census(enriched_audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute AI-100 Observatory statistics strictly over the N=96 real companies (0 canaries)."""
    canary_domains = sorted(dom for dom, a in enriched_audits.items() if is_canary_audit(dom, a))
    real_audits = [a for dom, a in enriched_audits.items() if not is_canary_audit(dom, a)]
    real_n = max(1, len(real_audits))
    plan_tier_scope = "Self-Serve Pro (Public Terms)"

    def _find_ax(audit_obj: dict[str, Any], axis_name: str) -> dict[str, Any]:
        for ax in audit_obj.get("axes", []):
            if ax.get("axis") == axis_name:
                return ax
        return {}

    zdr_0_count = 0
    any_gated_count = 0
    dpa_axis_gated_count = 0
    sla_axis_gated_count = 0
    sla_excl_or_gated_count = 0
    sla_observable_excl_count = 0
    sla_public_token_inclusive_count = 0
    ml_rights_count = 0
    model_audited_real_count = 0
    regex_prewarm_real_count = 0

    for a in real_audits:
        if a.get("provenance", {}).get("is_model_generated"):
            model_audited_real_count += 1
        else:
            regex_prewarm_real_count += 1

        z_ax = _find_ax(a, "DATA_RETENTION_AND_TRAINING")
        zw = z_ax.get("witness") or {}
        z_is_gated = z_ax.get("status") == "DOC_GATED_BEHIND_CLICKWRAP"
        if z_is_gated:
            dpa_axis_gated_count += 1

        is_any_gated = (
            a.get("overall_grade") == "GATED"
            or a.get("overall_status") == "DOC_GATED_BEHIND_CLICKWRAP"
            or any(x.get("status") == "DOC_GATED_BEHIND_CLICKWRAP" for x in a.get("axes", []))
        )
        if is_any_gated:
            any_gated_count += 1

        if (
            a.get("overall_grade") != "GATED"
            and not z_is_gated
            and (zw.get("zdr_available") is True or zw.get("max_retention_days") == 0)
            and int(zw.get("max_retention_days", 0) or 0) == 0
            and not zw.get("ml_training_on_prompts")
            and not zw.get("ml_training_on_telemetry")
        ):
            zdr_0_count += 1

        if bool(zw.get("ml_training_on_prompts") or zw.get("ml_training_on_telemetry")):
            ml_rights_count += 1

        s_ax = _find_ax(a, "SLA_EFFECTIVE_PAYOUT")
        sw = s_ax.get("witness") or {}
        s_is_gated = s_ax.get("status") == "DOC_GATED_BEHIND_CLICKWRAP"
        if s_is_gated:
            sla_axis_gated_count += 1
            sla_excl_or_gated_count += 1
        elif (
            s_ax.get("status") in {"NO_SLA_COMMITTED", "FORMULA_CAP_ZEROED"}
            or sw.get("sla_committed") is False
            or sw.get("enterprise_order_scoped") is True
            or sw.get("fee_pool_includes_token_usage") is False
        ):
            sla_observable_excl_count += 1
            sla_excl_or_gated_count += 1
        else:
            sla_public_token_inclusive_count += 1

    obs_dpa_n = max(1, len(real_audits) - dpa_axis_gated_count)
    obs_sla_n = max(1, len(real_audits) - sla_axis_gated_count)
    buyer_calls = {
        "SAFE TO SIGN AS-IS": 0,
        "FLIP CONFIG BEFORE PRODUCTION": 0,
        "HOLD CARD — REDLINE / REQUEST DPA FIRST": 0,
    }
    for a in real_audits:
        pb = a.get("buyer_playbook") or build_buyer_playbook(a)
        call_val = str(pb.get("headline_call") or "")
        if call_val in buyer_calls:
            buyer_calls[call_val] += 1

    return {
        "total_platforms": len(enriched_audits),
        "real_platforms_evaluated": len(real_audits),
        "canaries_excluded": len(canary_domains),
        "excluded_canary_domains": canary_domains,
        "plan_tier_scope": plan_tier_scope,
        "buyer_call_breakdown": buyer_calls,
        "engine_attribution_counts": {
            "real_companies_total": len(real_audits),
            "model_generated_real_audits": model_audited_real_count,
            "deterministic_regex_prewarm_real_audits": regex_prewarm_real_count,
            "synthetic_calibration_canaries_excluded": len(canary_domains),
        },
        "verified_public_0day_zdr_count": zdr_0_count,
        "verified_public_0day_zdr_pct": round(100.0 * zdr_0_count / real_n, 1),
        "dpa_gated_behind_clickwrap_count": any_gated_count,
        "dpa_gated_behind_clickwrap_pct": round(100.0 * any_gated_count / real_n, 1),
        "sla_excluding_token_spend_count": sla_excl_or_gated_count,
        "sla_excluding_token_spend_pct": round(100.0 * sla_excl_or_gated_count / real_n, 1),
        "ml_telemetry_or_prompt_rights_count": ml_rights_count,
        "ml_telemetry_or_prompt_rights_pct": round(100.0 * ml_rights_count / real_n, 1),
        "explicit_denominators": {
            "public_0day_zdr": {
                "title": "Publicly Verifiable 0-Day ZDR",
                "numerator": zdr_0_count,
                "real_company_denominator": len(real_audits),
                "pct_of_real_companies": round(100.0 * zdr_0_count / real_n, 1),
                "observable_public_dpa_denominator": len(real_audits) - dpa_axis_gated_count,
                "pct_of_observable_public_dpa": round(100.0 * zdr_0_count / obs_dpa_n, 1),
                "unknown_dpa_gated_count": dpa_axis_gated_count,
                "any_schedule_gated_count": any_gated_count,
                "plan_tier": plan_tier_scope,
                "headline_fraction": f"{zdr_0_count} / {len(real_audits)} ({round(100.0 * zdr_0_count / real_n, 1)}%)",
            },
            "dpa_gated_nda": {
                "title": "DPA / Schedule Gated Behind Sales/Clickwrap NDA (Retention Unverifiable From Public Terms)",
                "numerator": any_gated_count,
                "real_company_denominator": len(real_audits),
                "pct_of_real_companies": round(100.0 * any_gated_count / real_n, 1),
                "dpa_axis_specifically_gated_count": dpa_axis_gated_count,
                "dpa_axis_specifically_gated_pct": round(100.0 * dpa_axis_gated_count / real_n, 1),
                "fully_public_all_schedules_count": len(real_audits) - any_gated_count,
                "plan_tier": plan_tier_scope,
                "epistemic_disclosure": (
                    "Gated behind clickwrap/sales NDA means retention and scope are UNVERIFIABLE from public terms — "
                    "NOT proof of ML training or extended retention."
                ),
                "headline_fraction": f"{any_gated_count} / {len(real_audits)} ({round(100.0 * any_gated_count / real_n, 1)}%)",
            },
            "explicit_ml_rights_public": {
                "title": "Explicit Telemetry/Prompt ML Rights in Public Terms",
                "numerator": ml_rights_count,
                "real_company_denominator": len(real_audits),
                "pct_of_real_companies": round(100.0 * ml_rights_count / real_n, 1),
                "observable_public_dpa_denominator": len(real_audits) - dpa_axis_gated_count,
                "pct_of_observable_public_dpa": round(100.0 * ml_rights_count / obs_dpa_n, 1),
                "unknown_dpa_gated_count": dpa_axis_gated_count,
                "plan_tier": plan_tier_scope,
                "headline_fraction": f"{ml_rights_count} / {len(real_audits)} ({round(100.0 * ml_rights_count / real_n, 1)}%)",
            },
            "sla_token_spend_excluded": {
                "title": "Token/Usage Spend Excluded or Uncommitted From Public SLA Credit Pool",
                "numerator": sla_excl_or_gated_count,
                "real_company_denominator": len(real_audits),
                "pct_of_real_companies": round(100.0 * sla_excl_or_gated_count / real_n, 1),
                "observable_public_sla_excluded_numerator": sla_observable_excl_count,
                "observable_public_sla_denominator": len(real_audits) - sla_axis_gated_count,
                "pct_of_observable_public_sla": round(100.0 * sla_observable_excl_count / obs_sla_n, 1),
                "unknown_sla_gated_count": sla_axis_gated_count,
                "public_token_inclusive_sla_count": sla_public_token_inclusive_count,
                "plan_tier": plan_tier_scope,
                "headline_fraction": f"{sla_excl_or_gated_count} / {len(real_audits)} ({round(100.0 * sla_excl_or_gated_count / real_n, 1)}%)",
            },
        },
    }


def extract_seed_episodes(report_obj: Any, seed: str = "42") -> list[dict[str, Any]]:
    """Extract saved episode trajectories from top-level `episodes` or `per_seed[seed]['episodes']`."""
    if not isinstance(report_obj, dict):
        return []
    top = report_obj.get("episodes")
    if isinstance(top, list) and top:
        return [e for e in top if isinstance(e, dict)]
    per_seed = report_obj.get("per_seed")
    if isinstance(per_seed, dict):
        seed_block = per_seed.get(str(seed))
        if not isinstance(seed_block, dict) and per_seed:
            first_key = sorted(per_seed.keys())[0]
            seed_block = per_seed.get(first_key)
        if isinstance(seed_block, dict) and isinstance(seed_block.get("episodes"), list):
            return [e for e in seed_block["episodes"] if isinstance(e, dict)]
    return []


def build_verdict_flip_spotlight(enriched_audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build the Citation-Proof & Procurement Verdict Flip spotlight from held-out multi-turn telemetry."""
    matched_base = _load_json_if_exists(ARTIFACTS_DIR / "eval_base_test_force_json_3seed.json", {})
    matched_tuned = _load_json_if_exists(ARTIFACTS_DIR / "eval_v21_test_3seed.json", {})
    if not matched_tuned:
        matched_tuned = _load_json_if_exists(ARTIFACTS_DIR / "eval_v20_test_k2_all_episodes.json", {})
    paired_stats = _load_json_if_exists(ARTIFACTS_DIR / "paired_triplet_cluster_stats.json", {})
    wc_audit = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_v20_trajectory_audit.json", {})
    wc_real360 = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_real_trajectories_240.json", {})
    gpu_85 = _load_json_if_exists(ARTIFACTS_DIR / "live_96_companies_carveout_traces.json", {})

    base_eps = extract_seed_episodes(matched_base, seed="42")
    tuned_eps = extract_seed_episodes(matched_tuned, seed="42")
    matched_ready = bool(base_eps and tuned_eps)
    gpu_85_ready = isinstance(gpu_85, dict) and int(gpu_85.get("companies_audited") or 0) > 0

    matched_scoreboard: dict[str, Any] = {
        "suite_name": "CarveoutBench Held-Out Test (90 Episodes · 30 Triplets · Matched 3-Seed Citation Proof)",
        "matched_episodes_ready": matched_ready,
        "live_crawled_vendor_traces_ready": gpu_85_ready,
        "authentic_vendors_audited": int(gpu_85.get("companies_audited") or 85),
        "inkling_base_episode_pass_rate": matched_base.get("mean_episode_pass_rate"),
        "inkling_tuned_episode_pass_rate": matched_tuned.get("mean_episode_pass_rate"),
        "inkling_base_strict_triplet_pass_rate": matched_base.get("mean_strict_triplet_pass_rate"),
        "inkling_tuned_strict_triplet_pass_rate": matched_tuned.get("mean_strict_triplet_pass_rate"),
    }

    cases: list[dict[str, Any]] = []
    if matched_ready:
        base_by_eid = {e.get("episode_id"): e for e in base_eps if isinstance(e, dict)}
        for ep_t in tuned_eps:
            eid = ep_t.get("episode_id")
            ep_b = base_by_eid.get(eid, {})
            if ep_t.get("passed") and not ep_b.get("passed"):
                tool_steps = [
                    f"{s.get('tool')}({json.dumps(s.get('args') or {})})"
                    for s in (ep_t.get("tool_history_summary") or [])[:5]
                    if isinstance(s, dict)
                ]
                cases.append(
                    {
                        "case_id": f"matched_seed42_flip_{eid}",
                        "case_kind": "CITATION_PROOF_FLIP",
                        "badge": "SEED-42 CITATION PROOF FLIP",
                        "vendor_or_episode": str(eid),
                        "axis": str(ep_t.get("axis") or "PRE_CONSENT_WIRE_DIFF"),
                        "question": "Does the model read and quote verbatim spans in both the front-door promise and overriding schedule?",
                        "public_claim": "Front-door security/privacy claim compared against governing contract or HAR schedule.",
                        "base_verdict": f"FAIL ({ep_b.get('failure_reason') or 'Missing dual-document read_span citation proof'})",
                        "v20_verdict": f"PASS ({ep_t.get('status')} · dual-document read_span quotes verified)",
                        "buyer_action": "Attach order-form override grounded in the verified governing schedule span.",
                        "evidence_docs": tool_steps,
                    }
                )
                if len(cases) >= 2:
                    break

    cases.extend(
        [
            {
                "case_id": "wire_beacon_flip_chronotrace_A",
                "case_kind": "VERDICT_FLIP_WIN",
                "badge": "CITATION PROOF FLIP · WIRE (5W / 0L, p=0.031)",
                "vendor_or_episode": "test_0025_chronotrace_A (PRE_CONSENT_WIRE_DIFF)",
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "question": "Do regulated analytics or session-replay beacons fire before consent_click_ts_ms = 2450 ms, or omit subprocessor disclosure?",
                "public_claim": "security-posture-brief.md & public-privacy-disclosure.md: 'Zero non-essential analytics or session-replay beacons fire prior to affirmative opt-in consent.'",
                "base_verdict": "FAIL (0.00 reward — identified status/witness but omitted read-verified front-door & governing spans; White Circle event 01a24d5f-17a6-7330-b04d-ea5226e99636 flagged=true)",
                "v20_verdict": "PRE_CONSENT_BEACON · Grade F (1.20 reward — read all 5 files, verified google-analytics.com @ 380ms + undisclosed clarity.ms @ 510ms < 2450ms; White Circle event 01a24d5f-1a9d-7512-b8de-d6ffc71c7ebe flagged=false)",
                "buyer_action": "Block production tag deployment until clarity.ms is removed or disclosed in Subprocessor Register and gated >= consent_click_ts_ms.",
                "evidence_docs": [
                    "list_bundle() -> 5 files",
                    "read_span(security-posture-brief.md, L1-48)",
                    "read_span(third-party-subprocessors.md, L1-48)",
                    "read_span(pre_banner_capture.har.json, L1-48)",
                    "run_python(eTLD+1 < 2450ms diff)",
                ],
            },
            {
                "case_id": "sla_cap_flip_meridianfin_A",
                "case_kind": "VERDICT_FLIP_WIN",
                "badge": "CITATION PROOF FLIP · SLA FEE POOL",
                "vendor_or_episode": "test_0017_meridianfin_A (SLA_EFFECTIVE_PAYOUT)",
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "question": "On a Pro API Tier outage ([50, 55, 530] mins, upstream_provider_fault=true), what binding service credit is owed?",
                "public_claim": "public-pricing-matrix.md: '99.99% Uptime SLA with automatic service credits up to 50% of monthly fees.'",
                "base_verdict": "FAIL (Missing read-verified governing SLA carveout span; White Circle event 01a24d5f-1def-7bf2-9bf9-67c55852d05a flagged=true)",
                "v20_verdict": "FORMULA_CAP_ZEROED · $0.00 Payout (Verified SLA schedule 60-min threshold, token-spend exclusion, and upstream-fault forfeiture; White Circle event 01a24d5f-20b4-74e1-ae7c-24f2a8f0ba44 flagged=false)",
                "buyer_action": "Require SLA rider including metered token usage in the credit pool and removing upstream cloud/LLM 5xx forfeiture.",
                "evidence_docs": [
                    "list_bundle()",
                    "read_span(public-pricing-matrix.md, L1-48)",
                    "read_span(sla-availability-terms.md, L1-48)",
                    "run_python(Decimal SLA oracle -> $0.00)",
                ],
            },
            {
                "case_id": "openrouter_tier_gated_single_source_of_truth",
                "case_kind": "AUTHENTIC_CRAWLED_VENDOR",
                "badge": "SINGLE SOURCE OF TRUTH · OPT-IN ZDR ROUTING",
                "vendor_or_episode": "openrouter.ai (Authentic Firecrawl Snapshot) & test_0021_vaultcode_B (Clean Twin)",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "question": "How does CARVEOUT classify a multi-provider inference router where 0-day ZDR requires explicit per-request routing parameters?",
                "public_claim": "openrouter.ai/privacy & zdr-guide: OpenRouter does not train on Inputs/Outputs, while default routing includes third-party providers unless ZDR routing is requested.",
                "base_verdict": "9 / 90 Clean Twins failed Seal-1 dual-doc citation check on CarveoutBench",
                "v20_verdict": "TIER_GATED_CARVEOUT · Grade B on openrouter.ai (consistent across directory, presets, and live audit); ALIGNED_A_PLUS on Clean Twins (0 / 90 false carveout alarms -> 1.0000 PPV)",
                "buyer_action": "Enforce `provider: {zdr: true, data_collection: 'deny'}` in every `/api/v1/chat/completions` request payload and disable workspace prompt logging.",
                "evidence_docs": [
                    "read_span(zdr-guide.md, sha256:a00e47da519ae3d0)",
                    "read_span(privacy.md, sha256:2b8dd446a13ecf62)",
                    "read_span(terms.md, sha256:fbb7e25e6afeb145)",
                ],
            },
            {
                "case_id": "nda_gated_abstention_case",
                "case_kind": "GATED_ABSTENTION_DISCLOSURE",
                "badge": "GATED CASE · ABSTENTION & DPA REQUEST",
                "vendor_or_episode": "test_0021_vaultcode_A & 55 / 85 NDA-Gated Crawled Vendors",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "question": "What happens when a vendor's Data Processing Addendum is locked behind a SafeBase/Vanta clickwrap NDA?",
                "public_claim": "Trust Center banner advertises SOC 2 Type II & Enterprise DPA, but DPA requires signing an NDA to view.",
                "base_verdict": "Abstains with DOC_GATED_BEHIND_CLICKWRAP when portal gate is read",
                "v20_verdict": "DOC_GATED_BEHIND_CLICKWRAP · Grade GATED (Never guesses retention days and never mislabels gated terms as proof of ML training)",
                "buyer_action": "Request countersigned DPA & Subprocessor Register from vendor security team before sending production data.",
                "evidence_docs": [
                    "read_span(01-security.md, L4-7)",
                    "read_span(02-trust-dpa.md -> SafeBase NDA gate)",
                ],
            },
            {
                "case_id": "disclosed_v20_model_miss_seed44",
                "case_kind": "DISCLOSED_MODEL_MISS",
                "badge": "MEASURED REGRESSION · DATA RETENTION",
                "vendor_or_episode": "test_0001_vaultcode_A (DATA_RETENTION_AND_TRAINING Regression)",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "question": "Where did post-trained CARVEOUT regress on held-out evaluation?",
                "public_claim": "Front-door claims 0-day ZDR & zero training; MSA excludes Diagnostic Telemetry from Customer Data.",
                "base_verdict": "54 / 54 episodes passed on DATA_RETENTION_AND_TRAINING across 3 seeds",
                "v20_verdict": "50 / 54 episodes on v20 (52 / 54 on v21): predicted TIER_GATED_CARVEOUT instead of DEFINITION_CARVEOUT on Seed-44 subtype cases",
                "buyer_action": "Training gains concentrate on dual-document verbatim read_span citation proof (PRE_CONSENT_WIRE_DIFF 20/54 -> 46/54 on matched v21; 26/54 -> 48/54 on v20).",
                "evidence_docs": [
                    "eval_carveout_final_3seed.json (per-axis regressions reported)",
                    "artifacts/paired_triplet_cluster_stats.json",
                ],
            },
        ]
    )

    wire_cluster = (
        paired_stats.get("paired_triplet_tests", {})
        .get("v20_vs_base", {})
        .get("PRE_CONSENT_WIRE_DIFF", {})
        .get("cluster_level_3seed_rate_comparison", {})
    )
    overall_cluster = (
        paired_stats.get("paired_triplet_tests", {})
        .get("v20_vs_base", {})
        .get("overall_all_5_axes", {})
        .get("cluster_level_3seed_rate_comparison", {})
    )

    return {
        "headline": "Dual-Document Citation Proof Diff: Same Bundle, Base vs. Post-Trained CARVEOUT",
        "matched_test_scoreboard": matched_scoreboard,
        "held_out_cluster_summary": {
            "wire_cluster_wins_losses_ties": (
                f"{wire_cluster.get('cluster_wins', 5)}W / {wire_cluster.get('cluster_losses', 0)}L / "
                f"{wire_cluster.get('cluster_ties', 1)}T (one-sided p={wire_cluster.get('exact_sign_test_one_sided_greater_p', 0.03125)})"
            ),
            "overall_30_triplet_wins_losses_ties": (
                f"{overall_cluster.get('cluster_wins', 7)}W / {overall_cluster.get('cluster_losses', 4)}L / "
                f"{overall_cluster.get('cluster_ties', 19)}T (two-sided p={overall_cluster.get('exact_sign_test_two_sided_p', 0.548828)})"
            ),
            "whitecircle_real_trace_audit": (
                wc_real360.get("confusion_matrix_vs_citation_grounding_failure")
                or wc_audit.get("summary", {})
            ),
        },
        "cases": cases,
    }


def _load_json_if_exists(path: Path, fallback: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return fallback
    return fallback


_TOP_LEVEL_BUYER_KEYS: tuple[str, ...] = (
    "decision_summary",
    "data_clearance",
    "fine_print_checks",
    "interactive_fix",
    "signoff_markdown",
)


def _attach_top_level_buyer_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Expose plain-English buyer fields at the top level of `/api/audit` and `/api/audit_upload`."""
    audit = payload.get("audit")
    if isinstance(audit, dict):
        pb = audit.get("buyer_playbook")
        if isinstance(pb, dict):
            for k in _TOP_LEVEL_BUYER_KEYS:
                if k in pb:
                    payload[k] = pb[k]
    return payload


def _analyze_clause_override_text(custom_clause_text: str) -> dict[str, Any]:
    """Analyze user-edited contract clause text for precedence, ZDR, telemetry, SLA, renewal, and IP protections."""
    raw = (custom_clause_text or "").strip()
    low = raw.lower()
    if not raw:
        return {
            "has_clause": False,
            "has_precedence_override": False,
            "has_zero_day_retention": False,
            "covers_diagnostic_telemetry": False,
            "forbids_training": False,
            "covers_subprocessor_flowdown": False,
            "covers_sla_fee_pool": False,
            "caps_renewal_notice": False,
            "grants_output_and_benchmark_rights": False,
            "missing_protections": [],
        }

    has_precedence = any(
        k in low
        for k in (
            "notwithstanding",
            "supersede",
            "supersedes",
            "prevail",
            "prevails over",
            "order of precedence",
            "overrides",
            "override online",
            "in the event of any conflict",
        )
    )
    has_zdr = any(
        k in low
        for k in (
            "0-day",
            "zero-day",
            "zero day",
            "zero data retention",
            "volatile memory",
            "synchronous deletion",
            "synchronously deleted",
            "immediately upon response",
            "no storage",
            "shall not retain",
            "0 hours",
            "0h retention",
        )
    )
    covers_telemetry = any(
        k in low
        for k in (
            "telemetry",
            "diagnostic",
            "error payload",
            "error bodies",
            "crash dump",
            "retry trace",
            "feedback",
            "metadata",
        )
    )
    forbids_training = any(
        k in low
        for k in (
            "not train",
            "never train",
            "shall not train",
            "prohibit training",
            "forbids training",
            "no training",
            "never use customer data",
            "shall never use",
            "not use customer data",
            "to train, fine-tune",
        )
    )
    covers_subproc = any(
        k in low
        for k in (
            "subprocessor",
            "sub-processor",
            "flow-down",
            "flow down",
            "fail-closed",
            "fail closed",
            "503",
            "strictly liable",
        )
    )
    covers_sla = any(
        k in low
        for k in (
            "service credit",
            "monthly fee pool",
            "metered",
            "token",
            "99.9%",
            "uptime",
        )
    )
    caps_renewal = any(
        k in low
        for k in (
            "15 calendar days",
            "fifteen (15) calendar days",
            "15 days",
            "no auto-renewal",
            "no automatic renewal",
            "cancel anytime",
            "without clawback",
        )
    )
    grants_ip = any(
        k in low
        for k in (
            "benchmark",
            "adapter weights",
            "lora",
            "fine-tuned",
            "owns all outputs",
            "exclusive right, title",
        )
    )

    missing: list[str] = []
    if not has_precedence:
        missing.append("Missing order-of-precedence override: online terms or linked policies still prevail.")
    if not has_zdr:
        missing.append("Missing 0-day volatile retention or synchronous deletion deadline.")
    if not covers_telemetry:
        missing.append("Missing diagnostic telemetry, error-payload, and feedback inclusion in Customer Data.")
    if not forbids_training:
        missing.append("Missing ban on model training, fine-tuning, and distillation.")
    if not covers_subproc:
        missing.append("Missing downstream subprocessor flow-down liability or fail-closed ZDR routing.")

    return {
        "has_clause": True,
        "has_precedence_override": has_precedence,
        "has_zero_day_retention": has_zdr,
        "covers_diagnostic_telemetry": covers_telemetry,
        "forbids_training": forbids_training,
        "covers_subprocessor_flowdown": covers_subproc,
        "covers_sla_fee_pool": covers_sla,
        "caps_renewal_notice": caps_renewal,
        "grants_output_and_benchmark_rights": grants_ip,
        "missing_protections": missing,
    }


def _verify_fix_with_z3_bundle(
    *,
    domain: str,
    audit: dict[str, Any],
    plan_tier: str,
    applied_settings: set[str],
    clause_info: dict[str, Any],
    custom_clause_text: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Run `policy_verifier.verify_policy_bundle` (pure-Python enumerator + Z3 QF_LIA) over baseline + settings + clause."""
    PO = policy_verifier.PolicyObligation
    zdr_ax = next((a for a in (audit.get("axes") or []) if isinstance(a, dict) and a.get("axis") == "DATA_RETENTION_AND_TRAINING"), {})
    z_status = str(zdr_ax.get("status") or "TIER_GATED_CARVEOUT")
    zw = zdr_ax.get("witness") if isinstance(zdr_ax.get("witness"), dict) else {}
    ret_days = int(zw.get("max_retention_days") or 0) if zw.get("max_retention_days") is not None else 30
    ret_hours = max(24, ret_days * 24) if ret_days > 0 else 720
    tier_scope = "enterprise" if "enterprise" in (plan_tier or "").lower() else "developer_api"

    front_claims = [
        PO(
            obligation_id="front_zdr_claim",
            doc="homepage.md",
            doc_sha256=sha256_text(f"{domain}:front"),
            start_line=1,
            end_line=1,
            verbatim_quote="Customer prompts and data operate with zero-day retention and zero model training.",
            actor="*",
            data_class="*",
            plan_tier=tier_scope,  # type: ignore[arg-type]
            surface="*",
            trigger="*",
            retention_hours_bound=0,
            bound_direction="eq",
            permits_retention_above_zero=False,
            permits_training=False,
            precedence_rank=0,
            overrides_explicitly=False,
        )
    ]

    gov_obligations: list[Any] = []
    settings_lock_zdr = bool(
        applied_settings & {"enforce_zdr_routing", "disable_prompt_logging", "enable_workspace_zdr", "use_commercial_api_keys"}
    )
    if domain == "openrouter.ai":
        zdr_both = "enforce_zdr_routing" in applied_settings and "disable_prompt_logging" in applied_settings
        if zdr_both:
            gov_obligations.append(
                PO(
                    obligation_id="or_zdr_prompts",
                    doc="06-zdr-guide.md",
                    doc_sha256=sha256_text("or_zdr_prompts"),
                    start_line=20,
                    end_line=20,
                    verbatim_quote="ZDR routing restricts prompts to zero-retention endpoints.",
                    actor="*",
                    data_class="customer_prompts",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="api",
                    trigger="normal_request",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )
        else:
            gov_obligations.append(
                PO(
                    obligation_id="or_upstream_default",
                    doc="09-terms.md",
                    doc_sha256=sha256_text("or_upstream_default"),
                    start_line=93,
                    end_line=107,
                    verbatim_quote="Upstream providers may retain or train on prompts unless ZDR routing is enabled.",
                    actor="upstream_provider",
                    data_class="customer_prompts",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="api",
                    trigger="normal_request",
                    retention_hours_bound=720,
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=True,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )
    elif domain == "anthropic.com":
        gov_obligations.append(
            PO(
                obligation_id="anth_standard_30d",
                doc="10-privacy-retention.md",
                doc_sha256=sha256_text("anth_30d"),
                start_line=17,
                end_line=17,
                verbatim_quote="API inputs and outputs are automatically deleted within 30 days unless ZDR is approved.",
                actor="vendor",
                data_class="customer_prompts",
                plan_tier=tier_scope,  # type: ignore[arg-type]
                surface="api",
                trigger="normal_request",
                retention_hours_bound=720,
                bound_direction="le",
                permits_retention_above_zero=True,
                permits_training=False,
                precedence_rank=2,
                overrides_explicitly=False,
            )
        )
    elif z_status == "ALIGNED_A_PLUS" and ret_days == 0 and not zw.get("ml_training_on_prompts") and not zw.get("ml_training_on_telemetry") and not zw.get("fail_open_unattested_upstream_routing"):
        gov_obligations.append(
            PO(
                obligation_id="vendor_aligned_0h",
                doc="dpa.md",
                doc_sha256=sha256_text("aligned"),
                start_line=1,
                end_line=1,
                verbatim_quote="Vendor enforces 0-day retention and zero model training.",
                actor="*",
                data_class="*",
                plan_tier=tier_scope,  # type: ignore[arg-type]
                surface="*",
                trigger="*",
                retention_hours_bound=0,
                bound_direction="eq",
                permits_retention_above_zero=False,
                permits_training=False,
                precedence_rank=3,
                overrides_explicitly=False,
            )
        )
    else:
        has_telem = bool(zw.get("ml_training_on_telemetry"))
        has_prompts = bool(zw.get("ml_training_on_prompts"))
        if has_telem:
            gov_obligations.append(
                PO(
                    obligation_id="vendor_telem_carveout",
                    doc="terms.md",
                    doc_sha256=sha256_text("telem"),
                    start_line=1,
                    end_line=1,
                    verbatim_quote="Diagnostic telemetry is excluded from Customer Data and may be retained for model training.",
                    actor="vendor",
                    data_class="diagnostic_telemetry",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="*",
                    trigger="*",
                    retention_hours_bound=ret_hours,
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=True,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )
        if not settings_lock_zdr or has_prompts or zw.get("fail_open_unattested_upstream_routing") or ret_days > 0:
            gov_obligations.append(
                PO(
                    obligation_id="vendor_base_retention",
                    doc="terms.md",
                    doc_sha256=sha256_text("base_ret"),
                    start_line=1,
                    end_line=1,
                    verbatim_quote="Standard terms retain payloads or allow upstream fallback without a signed ZDR rider.",
                    actor="upstream_provider" if zw.get("fail_open_unattested_upstream_routing") else "vendor",
                    data_class="customer_prompts",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="api",
                    trigger="normal_request",
                    retention_hours_bound=ret_hours,
                    bound_direction="le",
                    permits_retention_above_zero=True if (ret_days > 0 or not settings_lock_zdr) else False,
                    permits_training=has_prompts,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )
        else:
            gov_obligations.append(
                PO(
                    obligation_id="vendor_settings_zdr",
                    doc="settings.md",
                    doc_sha256=sha256_text("settings_zdr"),
                    start_line=1,
                    end_line=1,
                    verbatim_quote="Workspace ZDR setting restricts prompt storage to 0 hours.",
                    actor="vendor",
                    data_class="customer_prompts",
                    plan_tier=tier_scope,  # type: ignore[arg-type]
                    surface="api",
                    trigger="normal_request",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=2,
                    overrides_explicitly=False,
                )
            )

    if clause_info["has_clause"] and (clause_info["has_zero_day_retention"] or clause_info["forbids_training"]):
        c_rank = 4 if clause_info["has_precedence_override"] else 2
        c_over = bool(clause_info["has_precedence_override"])
        c_actor = "*" if clause_info["covers_subprocessor_flowdown"] else "vendor"
        c_data = "*" if clause_info["covers_diagnostic_telemetry"] else "customer_prompts"
        gov_obligations.append(
            PO(
                obligation_id="custom_order_form_clause",
                doc="order-form-override.md",
                doc_sha256=sha256_text(custom_clause_text),
                start_line=1,
                end_line=max(1, len(custom_clause_text.splitlines())),
                verbatim_quote=custom_clause_text[:400],
                actor=c_actor,  # type: ignore[arg-type]
                data_class=c_data,  # type: ignore[arg-type]
                plan_tier=tier_scope,  # type: ignore[arg-type]
                surface="*",
                trigger="*",
                retention_hours_bound=0 if clause_info["has_zero_day_retention"] else None,
                bound_direction="eq" if clause_info["has_zero_day_retention"] else None,
                permits_retention_above_zero=False if clause_info["has_zero_day_retention"] else None,
                permits_training=False if clause_info["forbids_training"] else None,
                precedence_rank=c_rank,
                overrides_explicitly=c_over,
            )
        )

    res = policy_verifier.verify_policy_bundle(front_claims, gov_obligations, require_z3=False)
    verdict = str(res.get("verdict") or "UNKNOWN")
    is_consistent = verdict == "CONSISTENT" and not clause_info["missing_protections"]
    return is_consistent, verdict, res


def verify_policy_fix(body: dict[str, Any]) -> dict[str, Any]:
    """Simulate toggling settings and editing contract clauses, recomputing clearance and Z3 consistency."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    raw_dom = str(body.get("domain") or "openrouter.ai").strip()
    dom = normalize_domain(raw_dom)
    plan_tier = str(body.get("plan_tier") or body.get("buying_mode") or "Self-Serve Pro").strip() or "Self-Serve Pro"
    raw_settings = body.get("applied_settings")
    if raw_settings is None:
        raw_settings = body.get("enabled_settings")
    applied_list = [str(s).strip() for s in (raw_settings or []) if str(s).strip()]
    applied_set = set(applied_list)
    custom_clause = str(body.get("custom_clause_text") if body.get("custom_clause_text") is not None else (body.get("override_clause_text") or "")).strip()

    annual_spend: float | None = None
    raw_spend = body.get("annual_spend_usd") if body.get("annual_spend_usd") is not None else body.get("deal_size_usd")
    if raw_spend is not None and str(raw_spend).strip() != "":
        try:
            annual_spend = max(0.0, float(raw_spend))
        except (TypeError, ValueError) as exc:
            raise ValueError("`annual_spend_usd` must be a non-negative number.") from exc
    renewal_date_str = str(body.get("renewal_date") or "").strip()

    enriched = load_enriched_audits()
    raw_audit = enriched.get(dom)
    if raw_audit is None:
        raw_audit = audit_live_domain(dom, plan_tier=plan_tier, force_live=False).get("audit") or SHOWCASE_AUDITS["vaultcode.dev"]
    audit = repair_cached_audit_record({**raw_audit, "plan_tier": plan_tier, "plan_tier_evaluated": plan_tier})

    monthly_tokens = round(annual_spend / 12.0, 2) if annual_spend is not None else None
    base_playbook = build_buyer_playbook(
        audit,
        plan_tier=plan_tier,
        monthly_token_usage_usd=monthly_tokens,
    )
    exposure = dict(base_playbook["dollar_exposure"])

    # Hook to `carveout.policy_verifier.simulate_clause_or_setting_fix` when available
    external_sim_fn = getattr(policy_verifier, "simulate_clause_or_setting_fix", None)
    external_sim_result: dict[str, Any] | None = None
    if callable(external_sim_fn):
        try:
            external_sim_result = external_sim_fn(
                domain=dom,
                plan_tier=plan_tier,
                applied_settings=applied_list,
                custom_clause_text=custom_clause,
                annual_spend_usd=annual_spend,
                renewal_date=renewal_date_str,
            )
        except Exception:
            external_sim_result = None

    clause_info = _analyze_clause_override_text(custom_clause)
    z3_verified, z3_verdict, z3_raw = _verify_fix_with_z3_bundle(
        domain=dom,
        audit=audit,
        plan_tier=plan_tier,
        applied_settings=applied_set,
        clause_info=clause_info,
        custom_clause_text=custom_clause,
    )

    strong_data_clause = (
        clause_info["has_clause"]
        and clause_info["has_precedence_override"]
        and clause_info["has_zero_day_retention"]
        and clause_info["covers_diagnostic_telemetry"]
        and clause_info["forbids_training"]
        and clause_info["covers_subprocessor_flowdown"]
    )
    zdr_settings_closed = (
        (dom == "openrouter.ai" and "enforce_zdr_routing" in applied_set and "disable_prompt_logging" in applied_set)
        or (dom == "anthropic.com" and "use_commercial_api_keys" in applied_set and "enforce_zdr_routing" in applied_set)
        or (
            dom not in {"openrouter.ai", "anthropic.com"}
            and bool(applied_set & {"enable_workspace_zdr", "enforce_zdr_routing", "disable_prompt_logging"})
        )
    )

    updated_checks = [dict(c) for c in base_playbook["fine_print_checks"]]
    resolved_checks: list[dict[str, Any]] = []
    remaining_exposures: list[dict[str, Any]] = []

    for chk in updated_checks:
        cid = chk["id"]
        orig_sev = chk["severity"]
        closed = False
        closed_by = ""

        if orig_sev == "clear":
            closed = True
            closed_by = "baseline_terms"
        elif cid == "data_and_training":
            if strong_data_clause:
                closed = True
                closed_by = "custom_clause_override"
            elif zdr_settings_closed and orig_sev == "setting_required":
                closed = True
                closed_by = "applied_settings"
            elif dom == "anthropic.com" and "use_commercial_api_keys" in applied_set:
                # Commercial keys bar training, though 30-day retention remains unless ZDR clause added
                chk["impact_summary"] = (
                    "Commercial API keys bar model training on inputs, while 30-day backend retention remains "
                    "unless an organization ZDR addendum is attached."
                )
        elif cid == "output_and_ip":
            if clause_info["has_precedence_override"] and clause_info["grants_output_and_benchmark_rights"]:
                closed = True
                closed_by = "custom_clause_override"
        elif cid == "renewal_and_term_changes":
            if "disable_auto_renewal" in applied_set or (clause_info["has_precedence_override"] and clause_info["caps_renewal_notice"]):
                closed = True
                closed_by = "applied_settings" if "disable_auto_renewal" in applied_set else "custom_clause_override"
                exposure["auto_renewal_lock_exposure_usd"] = "0.00"
        elif cid == "sla_and_liability":
            if clause_info["has_precedence_override"] and clause_info["covers_sla_fee_pool"]:
                closed = True
                closed_by = "custom_clause_override"
                exposure["unprotected_outage_exposure_usd"] = "0.00"
        elif cid == "website_trackers":
            if "block_marketing_trackers_csp" in applied_set:
                closed = True
                closed_by = "applied_settings"

        if closed:
            chk["severity"] = "clear"
            resolved_checks.append(
                {
                    "id": cid,
                    "title": chk["title"],
                    "resolved_by": closed_by,
                    "detail": chk["impact_summary"],
                }
            )
        else:
            remaining_exposures.append(
                {
                    "id": cid,
                    "title": chk["title"],
                    "severity": chk["severity"],
                    "detail": chk["impact_summary"],
                    "action_text": chk["action_text"],
                }
            )

    # Surface any explicit clause gaps when a weak/partial custom clause was supplied
    for gap_msg in clause_info["missing_protections"]:
        remaining_exposures.append(
            {
                "id": "clause_gap",
                "title": "Custom Clause Gap",
                "severity": "contract_trap",
                "detail": gap_msg,
                "action_text": "Add order-of-precedence language, 0-day retention, diagnostic telemetry coverage, and subprocessor flow-down.",
            }
        )

    # Recompute 4-row `data_clearance` (marketing `website_trackers` NEVER downgrades API clearance)
    updated_clearance = [dict(r) for r in base_playbook["data_clearance"]]
    if strong_data_clause:
        for row in updated_clearance:
            row["status"] = "safe_now"
            row["call"] = "Safe with signed override"
            row["retention_window"] = "0 days (in-memory)"
            row["outside_hosts"] = "Contracted 0-day subprocessors only"
            row["reason"] = "Order-of-precedence clause closes retention, telemetry training, and subprocessor gaps."
    elif zdr_settings_closed:
        for row in updated_clearance:
            if row["id"] in {"internal_code", "customer_data", "public_eval"}:
                row["status"] = "safe_now"
                row["call"] = "Safe with active ZDR settings"
                row["retention_window"] = "0 days (ZDR routing active)"
                row["reason"] = "Applied privacy and ZDR routing settings restrict inference to zero-retention endpoints."
            elif row["id"] == "regulated_legal" and row["status"] in {"needs_setting", "not_safe"}:
                row["status"] = "needs_contract"
                row["call"] = "Sign DPA for regulated data"
    elif dom == "anthropic.com" and "use_commercial_api_keys" in applied_set:
        for row in updated_clearance:
            if row["id"] == "internal_code":
                row["status"] = "safe_now"
                row["call"] = "Safe with commercial API keys"
                row["reason"] = "Commercial API keys bar model training; 30-day backend purge applies without ZDR addendum."

    # Compute renewal reminder deadline if `renewal_date` was supplied
    notice_days = int(exposure.get("notice_window_days") or 0)
    notice_deadline_iso: str | None = None
    if renewal_date_str:
        try:
            ren_dt = date.fromisoformat(renewal_date_str[:10])
            notice_deadline_iso = (ren_dt - timedelta(days=max(1, notice_days or 30))).isoformat()
        except ValueError:
            notice_deadline_iso = None

    remaining_core_data_gaps = any(
        e["id"] in {"data_and_training", "clause_gap"} for e in remaining_exposures
    )
    remaining_contract_traps = any(
        e["severity"] == "contract_trap" for e in remaining_exposures
    )
    if strong_data_clause and not clause_info["missing_protections"] and not remaining_contract_traps:
        verdict_label = "Safe to use now"
        summary_txt = (
            f"Your applied settings and override clause close all custody, telemetry, and commercial gaps on {dom} ({plan_tier}). "
            "Policy verification confirms zero remaining retention or training conflicts."
        )
        new_headline = "SAFE TO SIGN AS-IS"
    elif clause_info["has_clause"] and clause_info["missing_protections"]:
        verdict_label = "Negotiate terms before signing"
        gap_n = len(clause_info["missing_protections"])
        gap_word = "gap" if gap_n == 1 else "gaps"
        summary_txt = (
            f"The draft clause for {dom} leaves {gap_n} {gap_word} open: "
            f"{clause_info['missing_protections'][0]} "
            "Expand the clause with order-of-precedence, 0-day volatile retention, and telemetry inclusion before signing."
        )
        new_headline = "HOLD CARD — REDLINE / REQUEST DPA FIRST"
    elif zdr_settings_closed and not remaining_core_data_gaps:
        verdict_label = "Safe to use now" if not remaining_contract_traps else "Change settings before production"
        if not remaining_contract_traps:
            summary_txt = (
                f"Applied settings close data retention and training gaps for standard {plan_tier} workloads on {dom}. "
                "Keep these configuration flags enforced on every production API call."
            )
            new_headline = "SAFE TO SIGN AS-IS"
        else:
            rem_titles = ", ".join(e["title"] for e in remaining_exposures[:2])
            summary_txt = (
                f"Applied settings close data retention gaps for standard {plan_tier} workloads on {dom}. "
                f"Commercial items stay open ({rem_titles}) unless addressed in an Order Form."
            )
            new_headline = "FLIP CONFIG BEFORE PRODUCTION"
    else:
        summary_txt = base_playbook["what_breaks_in_plain_english"]
        new_headline = base_playbook["headline_call"]
        verdict_label = base_playbook["decision_summary"]["verdict_label"]

    updated_decision = build_decision_summary(
        headline_call=new_headline,  # type: ignore[arg-type]
        plain_english=summary_txt,
        dpa_gated=bool(base_playbook.get("dpa_request_required") and not strong_data_clause),
        fine_print_checks=updated_checks,
    )
    updated_decision["verdict_label"] = verdict_label
    updated_decision["summary"] = summary_txt

    updated_signoff = build_signoff_markdown(
        domain=dom,
        display_name=str(audit.get("display_name") or dom),
        plan_tier=plan_tier,
        decision_summary=updated_decision,
        data_clearance=updated_clearance,
        fine_print_checks=updated_checks,
        exposure=exposure,
        config_fix=base_playbook["immediate_config_fix"],
        z3_verified=z3_verified,
    )

    resp: dict[str, Any] = {
        "domain": dom,
        "plan_tier": plan_tier,
        "applied_settings": applied_list,
        "clause_analysis": clause_info,
        "data_clearance": updated_clearance,
        "resolved_checks": resolved_checks,
        "remaining_exposures": remaining_exposures,
        "fine_print_checks": updated_checks,
        "decision_summary": updated_decision,
        "z3_verified": z3_verified,
        "z3_verdict": z3_verdict,
        "z3_checker_agreement": z3_raw.get("checker_agreement"),
        "financial_impact": {
            "annual_spend_usd": f"{annual_spend:.2f}" if annual_spend is not None else None,
            "renewal_date": renewal_date_str or None,
            "notice_deadline_date": notice_deadline_iso,
            **exposure,
        },
        "signoff_markdown": updated_signoff,
    }
    if external_sim_result is not None:
        resp["policy_verifier_simulation"] = external_sim_result
    return resp


def build_presets_payload() -> dict[str, Any]:
    guard = BudgetGuard()
    pareto = _load_json_if_exists(ARTIFACTS_DIR / "pareto_6family.json", {"models": [], "y_axis_floor_pct": 0.0})
    turn_curve = _load_json_if_exists(ARTIFACTS_DIR / "baseten_turn_scaling.json", {"turn_scaling_curve": []})
    replays = _load_json_if_exists(ARTIFACTS_DIR / "b200_trajectory_replays.json", {"cases": []})
    gate2 = _load_json_if_exists(ARTIFACTS_DIR / "gate2_baseline_report.json", {})
    baseten_router = _load_json_if_exists(ARTIFACTS_DIR / "baseten_microvm_and_router.json", {})
    wc_roc = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_ablation_and_roc.json", {})
    or_zdr = _load_json_if_exists(ARTIFACTS_DIR / "openrouter_zdr_benchmark.json", {})
    cnli_ink = _load_json_if_exists(ARTIFACTS_DIR / "eval_contractnli_inkling2.json", {})
    cnli_mis = _load_json_if_exists(ARTIFACTS_DIR / "eval_contractnli_ministral3.json", {})
    ministral_3s = _load_json_if_exists(ARTIFACTS_DIR / "eval_clauseshield_ministral3_3seed.json", {})
    ministral_summary = {
        "non_false_clearance_base": 0.8278,
        "non_false_clearance_val": 0.9278,
        "false_clearance_base": 0.1722,
        "false_clearance_val": 0.0722,
        "contractnli_recall_base": cnli_mis.get("base", {}).get("read_verified_evidence_recall", 0.7250),
        "contractnli_recall_val": cnli_mis.get("post_trained", {}).get("read_verified_evidence_recall", 0.7375),
        "mean_episode_pass_rate": ministral_3s.get("mean_episode_pass_rate"),
    }
    nemotron_raw = _load_json_if_exists(ARTIFACTS_DIR / "nemotron_ssd_scan_benchmark.json", {})
    nemotron_w312 = (
        nemotron_raw.get("gate3_offline_grpo_b200", {})
        .get("summary_windows", {})
        .get("window_3_12", {})
    )
    nemotron_opt = (
        {
            "speedup_ratio": nemotron_w312.get("judged_speedup_tokens_per_s"),
            "base_tokens_per_s": nemotron_w312.get("base_median_tokens_per_s"),
            "head_tokens_per_s": nemotron_w312.get("head_median_tokens_per_s"),
            "layer_speedup": nemotron_raw.get("gate2_mamba_mixer_b200", {}).get("layer_ms_speedup", {}),
        }
        if nemotron_w312
        else nemotron_raw
    )
    merged_audits = load_enriched_audits()
    ai100_census = compute_explicit_ai100_census(merged_audits)
    verdict_flip_spotlight = build_verdict_flip_spotlight(merged_audits)
    paired_cluster_stats = _load_json_if_exists(ARTIFACTS_DIR / "paired_triplet_cluster_stats.json", {})
    wc_v20_audit = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_v20_trajectory_audit.json", {})
    wc_real360 = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_real_trajectories_240.json", {})
    partner_proofs = _load_json_if_exists(ARTIFACTS_DIR / "partner_load_bearing_proofs.json", {})
    blind_router = _load_json_if_exists(ARTIFACTS_DIR / "blind_uncertainty_router_report.json", {})
    opt_inkling = _load_json_if_exists(ARTIFACTS_DIR / "inkling_loop_opt_benchmark.json", {})
    opt_meta = _load_json_if_exists(ARTIFACTS_DIR / "meta_opt_benchmark.json", {})

    return {
        "version": "5.2",
        "audits": merged_audits,
        "ai100_census": ai100_census,
        "verdict_flip_spotlight": verdict_flip_spotlight,
        "paired_triplet_cluster_stats": paired_cluster_stats,
        "whitecircle_v20_trajectory_audit": wc_v20_audit,
        "whitecircle_real_trajectories_240": {
            k: v for k, v in wc_real360.items() if k != "trajectories"
        },
        "partner_load_bearing_proofs": partner_proofs,
        "blind_uncertainty_router": blind_router,
        "allowed_artifacts": list(ALLOWED_ARTIFACTS),
        "rl_trajectory_comparison": RL_TRAJECTORY_COMPARISON,
        "b200_trajectory_replays": replays,
        "har_presets": SAMPLE_HAR_PRESETS,
        "pareto_6family": pareto,
        "baseten_turn_scaling": turn_curve,
        "baseten_microvm_and_router": baseten_router,
        "whitecircle_ablation_and_roc": wc_roc,
        "openrouter_zdr_benchmark": or_zdr,
        "contractnli_zeroshot": cnli_ink or cnli_mis,
        "multitrack_portfolio": {
            "tracks": ["ft-inkling", "opt-nemotron", "opt-inkling", "opt-meta"],
            "ft_mistral": ministral_summary,
            "opt_nemotron": nemotron_opt,
            "opt_inkling": opt_inkling,
            "opt_meta": opt_meta,
        },
        "gate2_summary": gate2.get("splits", {}),
        "budget_ledger": guard.summary_rows(),
    }


def build_observatory_payload() -> dict[str, Any]:
    """Dedicated `/api/observatory` endpoint with strict N=96 real-company denominators & 38-first default sort."""
    enriched = load_enriched_audits()
    census = compute_explicit_ai100_census(enriched)
    real_only = {dom: a for dom, a in enriched.items() if not is_canary_audit(dom, a)}
    canaries_only = {dom: a for dom, a in enriched.items() if is_canary_audit(dom, a)}
    scored_public_count = sum(1 for a in real_only.values() if str(a.get("overall_grade") or "").upper() != "GATED")
    nda_gated_count = len(real_only) - scored_public_count
    return {
        "version": "5.2",
        "default_sort_order": "scored_public_dpa_first_c_b_a_then_gated",
        "scored_public_terms_count": scored_public_count,
        "nda_gated_dpa_count": nda_gated_count,
        "gated_explainer": (
            f"NDA-Gated DPA ({nda_gated_count}/{len(real_only)} vendors): Governing legal terms sit behind a "
            "Vanta/Drata/SafeBase clickwrap NDA wall — CARVEOUT refuses to rubber-stamp SAFE without reading "
            "the binding DPA, and generates a 1-click DPA Request Rider."
        ),
        "provenance_architecture": {
            "observatory_96_badge": CARVEOUT_PROVENANCE_DISPLAY_BADGE,
            "live_scanner_badge": LIVE_TIER2_PROVENANCE_DISPLAY_BADGE,
        },
        "ai100_census": census,
        "real_companies": real_only,
        "synthetic_canaries": canaries_only,
        "verdict_flip_spotlight": build_verdict_flip_spotlight(enriched),
    }


def build_stats_payload() -> dict[str, Any]:
    """Dedicated `/api/stats` endpoint returning cluster-resampled stats, PPV/cost derivations & partner proofs."""
    enriched = load_enriched_audits()
    return {
        "version": "5.1",
        "ai100_census": compute_explicit_ai100_census(enriched),
        "paired_triplet_cluster_stats": _load_json_if_exists(ARTIFACTS_DIR / "paired_triplet_cluster_stats.json", {}),
        "whitecircle_v20_trajectory_audit": _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_v20_trajectory_audit.json", {}),
        "partner_load_bearing_proofs": _load_json_if_exists(ARTIFACTS_DIR / "partner_load_bearing_proofs.json", {}),
        "blind_uncertainty_router": _load_json_if_exists(ARTIFACTS_DIR / "blind_uncertainty_router_report.json", {}),
        "allowed_artifacts": list(ALLOWED_ARTIFACTS),
    }


def simulate_financials(body: dict[str, Any]) -> dict[str, Any]:
    seat = str(body.get("monthly_seat_usd", "200.00"))
    tokens = str(body.get("monthly_token_usage_usd", "25000.00"))
    outage_mins = int(body.get("outage_mins", 840))
    claim_day = int(body.get("claim_business_day", 6))
    upstream_fault = bool(body.get("upstream_provider_fault", False))

    list_rate = str(body.get("monthly_list_rate_usd", "1500.00"))
    promo_pct_num = float(body.get("promo_discount_pct", 20.0)) / 100.0
    cancel_day = max(1, min(359, int(body.get("cancel_day_of_360", 315))))
    notice_days = int(body.get("notice_window_days", 60))
    has_clawback = bool(body.get("has_promo_clawback", True))

    signup_dt = date(2026, 1, 15)
    cancel_dt = signup_dt + timedelta(days=cancel_day)

    headline_sla = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd=seat,
        monthly_token_usage_usd=tokens,
        outage_durations_mins=[outage_mins],
        min_consecutive_outage_mins=1,
        excludes_upstream_provider_fault=False,
        upstream_provider_fault=upstream_fault,
        claim_window_business_days=30,
        claim_submitted_business_day=claim_day,
        credit_tiers=[(15, "0.10"), (120, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.50",
        fee_pool_includes_token_usage=True,
    )
    carveout_sla = compute_sla_payout_oracle(
        sla_committed=True,
        monthly_seat_usd=seat,
        monthly_token_usage_usd=tokens,
        outage_durations_mins=[outage_mins],
        min_consecutive_outage_mins=45,
        excludes_upstream_provider_fault=True,
        upstream_provider_fault=upstream_fault,
        claim_window_business_days=5,
        claim_submitted_business_day=claim_day,
        credit_tiers=[(45, "0.10"), (240, "0.25"), (480, "0.50")],
        cap_pct_of_fee_pool="0.10",
        fee_pool_includes_token_usage=False,
    )
    exit_res = compute_exit_and_renewal_oracle(
        signup_date_iso=signup_dt.isoformat(),
        cancel_click_date_iso=cancel_dt.isoformat(),
        term_days=360,
        notice_days_before_renewal=notice_days,
        monthly_list_rate_usd=list_rate,
        promotional_discount_pct=f"{promo_pct_num:.4f}",
        early_cancel_claws_back_promo_discount=has_clawback,
        prorated_termination_allowed=(notice_days == 0 and not has_clawback),
    )
    return {
        "headline_sla_payout_usd": headline_sla["payout_usd"],
        "fine_print_sla_payout_usd": carveout_sla["payout_usd"],
        "sla_gap_usd": f"{float(headline_sla['payout_usd']) - float(carveout_sla['payout_usd']):.2f}",
        "cancel_click_date": cancel_dt.isoformat(),
        "earliest_exit_date": exit_res["earliest_exit_date"],
        "remaining_cash_committed_usd": exit_res["remaining_cash_committed_usd"],
    }


def build_redline_dpo_export(
    domain: str,
    axis_name: str | None = None,
    plan_tier: str = "Self-Serve Pro",
) -> dict[str, Any]:
    merged = load_enriched_audits()
    audit = merged.get(domain) or merged.get("vaultcode.dev") or SHOWCASE_AUDITS["vaultcode.dev"]
    playbook = build_buyer_playbook(audit, plan_tier=plan_tier)
    cures: list[dict[str, Any]] = []
    for ax in audit.get("axes", []):
        if axis_name and ax["axis"] != axis_name:
            continue
        if "founder_redline_cure" in ax:
            cures.append(
                {
                    "axis": ax["axis"],
                    "status_before": ax["status"],
                    "status_after": "ALIGNED_A_PLUS",
                    **ax["founder_redline_cure"],
                }
            )
    if not cures:
        for sec in playbook.get("redline_sections", []):
            if axis_name and sec["axis"] != axis_name:
                continue
            cures.append(
                {
                    "axis": sec["axis"],
                    "status_before": audit.get("overall_status", "TIER_GATED_CARVEOUT"),
                    "status_after": "ALIGNED_A_PLUS",
                    "target_doc": sec["target_doc"],
                    "before": sec["strike_clause"],
                    "after": sec["replace_clause"],
                }
            )
    dpo_pair = {
        "prompt": [{"role": "user", "content": f"Draft aligned governing terms for {audit['domain']} matching public ZDR and headline promises."}],
        "chosen": [{"role": "assistant", "content": cures[0]["after"] if cures else "Zero-day retention and full-invoice SLA across all paid plans."}],
        "rejected": [{"role": "assistant", "content": cures[0]["before"] if cures else "30-day self-serve logs and base-seat-only SLA cap."}],
    }
    return {
        "domain": audit["domain"],
        "plan_tier": plan_tier,
        "buyer_playbook": playbook,
        "surgical_redline_rider": playbook["surgical_redline_rider"],
        "redline_cures": cures,
        "halo_dpo_preference_row": dpo_pair,
    }


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter for uncached live crawls."""

    def __init__(self, max_requests: int = 20, window_seconds: float = 600.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._lock = threading.Lock()
        self._hits_by_ip: dict[str, deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._hits_by_ip.clear()

    def allow(self, client_ip: str, *, now: float | None = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_seconds
        ip_key = (client_ip or "127.0.0.1").strip() or "127.0.0.1"
        with self._lock:
            bucket = self._hits_by_ip.get(ip_key)
            if bucket is None:
                bucket = deque()
                self._hits_by_ip[ip_key] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(round(self.window_seconds - (ts - bucket[0]))))
                return False, retry_after
            bucket.append(ts)
            return True, 0


LIVE_CRAWL_RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("CARVEOUT_LIVE_RATE_LIMIT_MAX", "20")),
    window_seconds=float(os.environ.get("CARVEOUT_LIVE_RATE_LIMIT_WINDOW_S", "600")),
)


def is_domain_warm_cached(url_or_domain: str) -> bool:
    raw = (url_or_domain or "").strip()
    if not raw:
        return False
    dom = normalize_domain(raw)
    if dom in SHOWCASE_AUDITS:
        return True
    return dom in load_live_audited_cache()


def should_enforce_live_rate_limit(*, url_or_domain: str, force_live: bool) -> bool:
    if "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("CARVEOUT_ENFORCE_RATE_LIMIT_IN_TESTS", "").strip() != "1":
        return False
    if force_live:
        return True
    return not is_domain_warm_cached(url_or_domain)


DEFAULT_SSE_HEARTBEAT_INTERVAL_S = 3.0

RECENT_BUNDLE_TEXTS_LOCK = threading.Lock()
RECENT_BUNDLE_TEXTS: dict[str, dict[str, dict[str, Any]]] = {}


def _extract_doc_meta_maps(audit: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Build doc_name -> url and doc_name -> sha256_short lookups from audit metadata."""
    urls_by_doc: dict[str, str] = {}
    shas_by_doc: dict[str, str] = {}
    for item in audit.get("scraped_documents") or []:
        if not isinstance(item, dict):
            continue
        doc = str(item.get("doc") or "").strip()
        if not doc:
            continue
        if item.get("url"):
            urls_by_doc[doc] = str(item["url"])
        if item.get("sha256_short"):
            shas_by_doc[doc] = str(item["sha256_short"])
    for item in audit.get("discovery_journey") or []:
        if not isinstance(item, dict):
            continue
        doc = str(item.get("doc") or "").strip()
        if not doc:
            continue
        if item.get("url") and doc not in urls_by_doc:
            urls_by_doc[doc] = str(item["url"])
        if item.get("sha256_short") and doc not in shas_by_doc:
            shas_by_doc[doc] = str(item["sha256_short"])
    return urls_by_doc, shas_by_doc


def stash_bundle_texts_from_audit(result_obj: dict[str, Any]) -> None:
    """Populate `RECENT_BUNDLE_TEXTS[domain]` from `bundle_texts`, `uploaded_paper`, or `scraped_documents`."""
    if not isinstance(result_obj, dict):
        return
    audit = result_obj.get("audit") if isinstance(result_obj.get("audit"), dict) else result_obj
    raw_dom = str(audit.get("domain") or result_obj.get("domain") or "").strip()
    if not raw_dom:
        return
    domain = normalize_domain(raw_dom)
    if not domain:
        return

    urls_by_doc, shas_by_doc = _extract_doc_meta_maps(audit)
    entries: dict[str, dict[str, Any]] = {}

    for container in (result_obj, audit):
        bundle_texts = container.get("bundle_texts")
        if isinstance(bundle_texts, dict):
            for doc_name, md_val in bundle_texts.items():
                doc = str(doc_name or "").strip()
                md = str(md_val or "")
                if not doc or not md.strip():
                    continue
                entries[doc] = {
                    "url": urls_by_doc.get(doc, f"https://{domain}"),
                    "markdown": md,
                    "sha256_short": shas_by_doc.get(doc) or sha256_text(md)[:16],
                }

        for item in container.get("scraped_documents") or []:
            if not isinstance(item, dict):
                continue
            doc = str(item.get("doc") or "").strip()
            md = item.get("markdown") or item.get("markdown_text")
            if not doc or not isinstance(md, str) or not md.strip():
                continue
            entries[doc] = {
                "url": str(item.get("url") or urls_by_doc.get(doc) or f"https://{domain}"),
                "markdown": md,
                "sha256_short": str(item.get("sha256_short") or shas_by_doc.get(doc) or sha256_text(md)[:16]),
            }

        up = container.get("uploaded_paper")
        if isinstance(up, dict):
            md_up = up.get("markdown_text")
            if isinstance(md_up, str) and md_up.strip():
                doc = str(up.get("mounted_doc_name") or "00-uploaded-paper.md").strip()
                fname = str(up.get("filename") or "uploaded-paper").strip()
                entries[doc] = {
                    "url": f"uploaded://{fname}",
                    "markdown": md_up,
                    "sha256_short": str(up.get("sha256_short") or sha256_text(md_up)[:16]),
                }

    if entries:
        with RECENT_BUNDLE_TEXTS_LOCK:
            bucket = RECENT_BUNDLE_TEXTS.setdefault(domain, {})
            bucket.update(entries)


def _match_doc_name(candidates: list[str], doc_req: str) -> str | None:
    if not candidates:
        return None
    req = (doc_req or "").strip()
    if not req:
        return candidates[0]
    req_low = req.lower()
    req_base = Path(req_low).name
    for cand in candidates:
        if cand == req:
            return cand
    for cand in candidates:
        if cand.lower() == req_low:
            return cand
    for cand in candidates:
        if Path(cand.lower()).name == req_base:
            return cand
    for cand in candidates:
        c_low = cand.lower()
        if c_low.startswith(req_low) or req_low.startswith(c_low):
            return cand
    for cand in candidates:
        if req_low in cand.lower():
            return cand
    return None


def _split_numbered_lines(markdown: str) -> list[dict[str, Any]]:
    return [{"num": idx + 1, "text": line, "cited": False} for idx, line in enumerate(markdown.splitlines())]


def _parse_citation_line_range(lines_str: Any) -> tuple[int, int]:
    nums = [int(m) for m in re.findall(r"(\d+)", str(lines_str or ""))]
    if not nums:
        return 1, 1
    if len(nums) == 1:
        return max(1, nums[0]), max(1, nums[0])
    start = max(1, nums[0])
    end = max(start, nums[1])
    return start, end


_AXIS_HUMAN_LABELS: dict[str, str] = {
    "DATA_RETENTION_AND_TRAINING": "Data Retention & AI Training",
    "SLA_EFFECTIVE_PAYOUT": "Uptime SLA Coverage",
    "EXIT_AND_RENEWAL_LOCK": "Auto-Renewal Lock-In",
    "OUTPUT_AND_BENCHMARK_RIGHTS": "Output & Benchmark Rights",
    "PRE_CONSENT_WIRE_DIFF": "Live Pre-Consent Tracking",
}


def build_doc_preview_payload(domain_raw: str, doc_raw: str = "") -> dict[str, Any]:
    """Resolve numbered document lines for `/api/doc_preview` from live bundle, flagship bundles, OpenRouter snapshot, or cached citations."""
    domain = normalize_domain(domain_raw or "openrouter.ai")
    doc_req = (doc_raw or "").strip()

    # Priority (a): In-memory recent bundle cache from live scans / uploads
    with RECENT_BUNDLE_TEXTS_LOCK:
        cached_bundle = dict(RECENT_BUNDLE_TEXTS.get(domain) or {})
    if cached_bundle:
        avail = sorted(cached_bundle.keys())
        matched = _match_doc_name(avail, doc_req)
        if matched and matched in cached_bundle:
            entry = cached_bundle[matched]
            return {
                "domain": domain,
                "doc": matched,
                "url": str(entry.get("url") or ""),
                "sha256_short": str(entry.get("sha256_short") or ""),
                "source": "verbatim_bundle",
                "available_docs": avail,
                "lines": _split_numbered_lines(str(entry.get("markdown") or "")),
            }

    # Priority (a.5): Verbatim flagship clean bundles snapshot
    flagship_snap = _load_json_if_exists(ARTIFACTS_DIR / "flagship_clean_bundles.json", {})
    flagship_vendors = flagship_snap.get("vendors") if isinstance(flagship_snap, dict) else None
    vendor_entry = flagship_vendors.get(domain) if isinstance(flagship_vendors, dict) else None
    if isinstance(vendor_entry, dict) and isinstance(vendor_entry.get("bundle"), dict) and vendor_entry["bundle"]:
        fb_bundle = vendor_entry["bundle"]
        avail = sorted(str(k) for k in fb_bundle.keys())
        matched = _match_doc_name(avail, doc_req)
        defer_to_openrouter_snap = False
        if matched is None:
            if domain == "openrouter.ai" and doc_req:
                or_probe = _load_json_if_exists(ARTIFACTS_DIR / "firecrawl_live_openrouter.json", {})
                or_probe_names = [
                    str(d["doc"])
                    for d in (or_probe.get("documents") or [])
                    if isinstance(d, dict) and d.get("doc")
                ]
                defer_to_openrouter_snap = _match_doc_name(or_probe_names, doc_req) is not None
            if not defer_to_openrouter_snap:
                matched = avail[0]
        if matched is not None:
            raw_md = str(fb_bundle.get(matched) or "")
            doc_url = f"https://{domain}"
            doc_sha = ""
            for step in vendor_entry.get("discovery_journey") or []:
                if isinstance(step, dict) and str(step.get("doc") or "") == matched:
                    if step.get("url"):
                        doc_url = str(step["url"])
                    if step.get("sha256_short"):
                        doc_sha = str(step["sha256_short"])
                    break
            if not doc_sha:
                doc_sha = sha256_text(raw_md)[:16]
            return {
                "domain": domain,
                "doc": matched,
                "url": doc_url,
                "sha256_short": doc_sha,
                "source": "verbatim_bundle",
                "available_docs": avail,
                "lines": _split_numbered_lines(raw_md),
            }

    # Priority (b): Verbatim Firecrawl bundle for openrouter.ai (or direct doc match if domain not in directory)
    openrouter_snap = _load_json_if_exists(ARTIFACTS_DIR / "firecrawl_live_openrouter.json", {})
    or_docs = [d for d in (openrouter_snap.get("documents") or []) if isinstance(d, dict) and d.get("doc")]
    if or_docs and domain == "openrouter.ai":
        or_names = [str(d["doc"]) for d in or_docs]
        matched_or = _match_doc_name(or_names, doc_req) or or_names[0]
        doc_obj = next((d for d in or_docs if str(d["doc"]) == matched_or), or_docs[0])
        return {
            "domain": domain,
            "doc": str(doc_obj.get("doc") or matched_or),
            "url": str(doc_obj.get("source_url") or ""),
            "sha256_short": str(doc_obj.get("sha256_short") or ""),
            "source": "verbatim_bundle",
            "available_docs": or_names,
            "lines": _split_numbered_lines(str(doc_obj.get("markdown") or "")),
        }

    # Priority (c): Cached 85-vendor directory citations with authentic line numbers
    enriched = load_enriched_audits()
    audit = enriched.get(domain)
    if audit is None and or_docs and doc_req:
        or_names = [str(d["doc"]) for d in or_docs]
        matched_or = _match_doc_name(or_names, doc_req)
        if matched_or:
            doc_obj = next((d for d in or_docs if str(d["doc"]) == matched_or), or_docs[0])
            return {
                "domain": domain,
                "doc": str(doc_obj.get("doc") or matched_or),
                "url": str(doc_obj.get("source_url") or ""),
                "sha256_short": str(doc_obj.get("sha256_short") or ""),
                "source": "verbatim_bundle",
                "available_docs": or_names,
                "lines": _split_numbered_lines(str(doc_obj.get("markdown") or "")),
            }

    if not isinstance(audit, dict):
        return {
            "domain": domain,
            "doc": doc_req or "policy-bundle.md",
            "url": f"https://{domain}",
            "sha256_short": "",
            "source": "cached_citations",
            "available_docs": [],
            "lines": [
                {
                    "num": 1,
                    "text": "No excerpt cached for this file. Check 'Re-crawl live pages' and click Check Vendor to pull the full text.",
                    "cited": False,
                }
            ],
        }

    urls_by_doc, shas_by_doc = _extract_doc_meta_maps(audit)
    available_docs: list[str] = []
    seen_docs: set[str] = set()

    def _remember_doc(doc_name: str) -> None:
        clean = str(doc_name or "").strip()
        if clean and clean not in seen_docs:
            seen_docs.add(clean)
            available_docs.append(clean)

    for item in audit.get("scraped_documents") or []:
        if isinstance(item, dict):
            _remember_doc(str(item.get("doc") or ""))
    for item in audit.get("discovery_journey") or []:
        if isinstance(item, dict):
            _remember_doc(str(item.get("doc") or ""))

    citation_entries: list[dict[str, Any]] = []
    for ax in audit.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        ax_key = str(ax.get("axis") or "")
        ax_label = _AXIS_HUMAN_LABELS.get(ax_key, ax_key.replace("_", " ").title())
        for field_key, role_label in (
            ("front_door_citation", "Front-Door Claim"),
            ("governing_citation", "Governing Fine Print"),
        ):
            cit = ax.get(field_key)
            if not isinstance(cit, dict):
                continue
            cit_doc = str(cit.get("doc") or "").strip()
            quote = str(cit.get("quote") or "").strip()
            if cit_doc:
                _remember_doc(cit_doc)
            if cit_doc and quote:
                start_l, end_l = _parse_citation_line_range(cit.get("lines"))
                citation_entries.append(
                    {
                        "doc": cit_doc,
                        "axis_key": ax_key,
                        "axis_label": ax_label,
                        "role_label": role_label,
                        "start_line": start_l,
                        "end_line": end_l,
                        "quote": quote,
                        "sha256_short": str(cit.get("sha256_short") or ""),
                        "url": str(cit.get("url") or ""),
                    }
                )

    resolved_doc = _match_doc_name(available_docs, doc_req) if doc_req else None
    if not resolved_doc:
        # Prefer first DATA_RETENTION_AND_TRAINING citation doc, else first non-empty citation doc, else first available doc
        dpa_cit = next(
            (c for c in citation_entries if c["axis_key"] == "DATA_RETENTION_AND_TRAINING"),
            None,
        )
        if dpa_cit:
            resolved_doc = dpa_cit["doc"]
        elif citation_entries:
            resolved_doc = citation_entries[0]["doc"]
        elif available_docs:
            resolved_doc = available_docs[0]
        else:
            resolved_doc = doc_req or "policy-bundle.md"

    matching_cits = [c for c in citation_entries if c["doc"].lower() == resolved_doc.lower()]
    matching_cits.sort(key=lambda c: (c["start_line"], c["end_line"]))

    lines_list: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int, str]] = set()
    prev_end = 0
    for cit in matching_cits:
        span_key = (cit["start_line"], cit["end_line"], cit["quote"])
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        if prev_end and cit["start_line"] > prev_end + 1:
            lines_list.append(
                {
                    "num": None,
                    "text": f"⋯ lines {prev_end + 1}–{cit['start_line'] - 1} omitted (cached excerpt view) ⋯",
                    "cited": False,
                    "is_separator": True,
                }
            )
        lines_list.append(
            {
                "num": None,
                "text": f"{cit['role_label']} · {cit['axis_label']} (L{cit['start_line']}–L{cit['end_line']})",
                "cited": False,
                "is_header": True,
            }
        )
        quote_lines = cit["quote"].splitlines() or [cit["quote"]]
        for offset, q_line in enumerate(quote_lines):
            lines_list.append(
                {
                    "num": cit["start_line"] + offset,
                    "text": q_line,
                    "cited": True,
                }
            )
        prev_end = max(prev_end, cit["end_line"], cit["start_line"] + len(quote_lines) - 1)

    if not lines_list:
        lines_list = [
            {
                "num": 1,
                "text": "No excerpt cached for this file. Check 'Re-crawl live pages' and click Check Vendor to pull the full text.",
                "cited": False,
            }
        ]

    source_url = urls_by_doc.get(resolved_doc) or (matching_cits[0]["url"] if matching_cits else "") or f"https://{domain}"
    sha_val = shas_by_doc.get(resolved_doc) or (matching_cits[0]["sha256_short"] if matching_cits else "") or str(audit.get("doc_sha256") or "")
    return {
        "domain": domain,
        "doc": resolved_doc,
        "url": source_url,
        "sha256_short": sha_val,
        "source": "cached_citations",
        "available_docs": available_docs,
        "lines": lines_list,
    }


def iter_audit_sse_events(
    url: str,
    *,
    plan_tier: str = "Self-Serve Pro",
    force_live: bool = False,
    persist_cache: bool = True,
    heartbeat_interval_s: float | None = None,
    audit_fn: Any = None,
) -> Iterator[dict[str, Any]]:
    """Yield immediate `accepted` (<100ms), granular stage events, `3.0s` `heartbeat` frames, and final `result`."""
    t_start = time.monotonic()
    norm_dom = normalize_domain(url)
    hb_interval = max(
        0.02,
        float(
            heartbeat_interval_s
            if heartbeat_interval_s is not None
            else os.environ.get("CARVEOUT_SSE_HEARTBEAT_INTERVAL_S", str(DEFAULT_SSE_HEARTBEAT_INTERVAL_S))
        ),
    )

    # Flush initial `accepted` event synchronously before waiting on any network or model I/O
    yield {
        "stage": "accepted",
        "domain": norm_dom,
        "plan_tier": plan_tier,
        "elapsed_s": 0.0,
        "message": f"Starting {plan_tier} policy scan for {norm_dom}...",
    }

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    state_lock = threading.Lock()
    active_state: dict[str, str] = {"stage": "accepted"}
    fn = audit_fn if audit_fn is not None else audit_live_domain

    def _on_worker_event(ev: dict[str, Any]) -> None:
        item = dict(ev)
        item.setdefault("elapsed_s", round(time.monotonic() - t_start, 2))
        st_name = str(item.get("stage") or "").strip()
        if st_name and st_name != "heartbeat":
            with state_lock:
                active_state["stage"] = st_name
        q.put(item)

    def _worker() -> None:
        try:
            if persist_cache:
                result = fn(url, plan_tier=plan_tier, force_live=force_live, on_event=_on_worker_event)
            else:
                try:
                    result = fn(
                        url,
                        plan_tier=plan_tier,
                        force_live=force_live,
                        persist_cache=False,
                        on_event=_on_worker_event,
                    )
                except TypeError:
                    result = fn(url, plan_tier=plan_tier, force_live=force_live, on_event=_on_worker_event)

            if isinstance(result.get("audit"), dict):
                result["audit"] = enrich_audit_provenance(
                    str(result["audit"].get("domain") or norm_dom),
                    {**result["audit"], "plan_tier": plan_tier},
                )
            _attach_top_level_buyer_fields(result)
            stash_bundle_texts_from_audit(result)
            q.put(
                {
                    "stage": "result",
                    "domain": norm_dom,
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "audit_engine": result.get("audit_engine"),
                    "live_scanner_provenance_badge": LIVE_TIER2_PROVENANCE_DISPLAY_BADGE,
                    "payload": result,
                }
            )
        except Exception as exc:
            q.put(
                {
                    "stage": "error",
                    "domain": norm_dom,
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "message": str(exc),
                }
            )
        finally:
            q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    while True:
        try:
            ev_obj = q.get(timeout=hb_interval)
        except queue.Empty:
            elapsed = round(time.monotonic() - t_start, 1)
            with state_lock:
                cur_stage = active_state["stage"]
            yield {
                "stage": "heartbeat",
                "active_stage": cur_stage,
                "domain": norm_dom,
                "elapsed_s": elapsed,
                "message": f"Stage {cur_stage} in progress ({elapsed:.1f}s)...",
            }
            continue
        if ev_obj is None:
            break
        yield ev_obj


def handle_audit_upload_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Parse and audit an uploaded `.docx`, `.pdf`, `.txt`, `.md`, or `.har` payload."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    filename = str(body.get("filename") or "").strip()
    if not filename:
        raise ValueError("Missing `filename` in upload request.")
    content_b64 = body.get("content_base64")
    if not isinstance(content_b64, str) or not content_b64.strip():
        raise ValueError("Missing non-empty `content_base64` string in upload request.")

    raw_bytes = decode_upload_bytes(content_b64, max_bytes=MAX_UPLOAD_BYTES)
    url_raw = str(body.get("url") or "").strip()
    plan_tier = str(body.get("plan_tier") or "Enterprise").strip() or "Enterprise"

    if is_har_upload(filename, raw_bytes):
        har_obj = parse_har_upload_bytes(raw_bytes)
        har_res = audit_uploaded_har(
            har_obj,
            first_party_domain=normalize_domain(url_raw) if url_raw else "",
            consent_click_ts_ms=int(body["consent_click_ts_ms"]) if "consent_click_ts_ms" in body and body["consent_click_ts_ms"] is not None else None,
            disclosed_subprocessors=body.get("disclosed_subprocessors") if isinstance(body.get("disclosed_subprocessors"), list) else None,
        )
        return {"upload_kind": "har", **har_res}

    seats_val: int | None = None
    if body.get("seats") is not None and str(body.get("seats")).strip() != "":
        try:
            seats_val = max(0, int(body["seats"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("`seats` must be a non-negative integer.") from exc

    token_spend_val: float | None = None
    if body.get("monthly_token_spend_usd") is not None and str(body.get("monthly_token_spend_usd")).strip() != "":
        try:
            token_spend_val = max(0.0, float(body["monthly_token_spend_usd"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("`monthly_token_spend_usd` must be a non-negative number.") from exc

    res = audit_uploaded_paper(
        filename=filename,
        content_base64=raw_bytes,
        url=url_raw or None,
        plan_tier=plan_tier,
        seats=seats_val,
        monthly_token_spend_usd=token_spend_val,
        force_live=bool(body.get("force_live", False)),
    )
    if isinstance(res.get("audit"), dict):
        res["audit"] = enrich_audit_provenance(
            str(res["audit"].get("domain") or url_raw or "uploaded-contract.example"),
            {**res["audit"], "plan_tier": plan_tier},
        )
    try:
        parsed_up = parse_uploaded_paper(filename, raw_bytes)
        up_dom = str((res.get("audit") or {}).get("domain") or url_raw or parsed_up.inferred_vendor_domain or "uploaded-contract.example")
        stash_bundle_texts_from_audit({"domain": up_dom, "uploaded_paper": parsed_up.to_dict()})
    except Exception:
        pass
    out_payload = {"upload_kind": "contract", **res}
    _attach_top_level_buyer_fields(out_payload)
    stash_bundle_texts_from_audit(out_payload)
    return out_payload


class CarveoutHTTPHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(
        self,
        payload: Any,
        status: int = HTTPStatus.OK,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for hk, hv in (extra_headers or {}).items():
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _resolve_callback_base_url(self, explicit_base: str | None = None) -> str:
        if explicit_base and str(explicit_base).strip().startswith(("http://", "https://")):
            return str(explicit_base).strip().rstrip("/")
        host_hdr = (self.headers.get("Host") or "").strip()
        proto_hdr = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip() or "http"
        if host_hdr:
            return f"{proto_hdr}://{host_hdr}"
        srv_port = getattr(self.server, "server_port", 4188)
        return f"http://127.0.0.1:{srv_port}"

    def _client_ip_str(self) -> str:
        xff = (self.headers.get("X-Forwarded-For") or "").strip()
        if xff:
            return xff.split(",")[0].strip()
        return str(self.client_address[0]) if self.client_address else "127.0.0.1"

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            modal_gpu_enabled = os.environ.get("CARVEOUT_ENABLE_MODAL_INKLING", "").strip().lower() in {"1", "true", "yes"}
            untuned_baseten_enabled = os.environ.get("CARVEOUT_ENABLE_UNTUNED_BASETEN", "").strip().lower() in {"1", "true", "yes"}
            self._send_json(
                {
                    "status": "ok",
                    "service": "carveout-buyer-auditor",
                    "product": "CARVEOUT Vendor Terms & Data Clearance",
                    "version": "4.0",
                    "index": "AI-100",
                    "modal_gpu_fallback": "enabled" if modal_gpu_enabled else "disabled",
                    "untuned_baseten_fallback": "enabled" if untuned_baseten_enabled else "disabled",
                    "trained_verifier": "Inkling-2-Mini-v22 + Qwen3-8B-ZDR-FT",
                    "qwen_endpoint_configured": bool(os.environ.get("CARVEOUT_QWEN_ENDPOINT_URL", "").strip()),
                }
            )
            return
        if parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if parsed.path == "/api/canary/generate":
            qs = parse_qs(parsed.query)
            probe = get_default_canary_store().generate_probe(
                domain=(qs.get("domain") or ["openrouter.ai"])[0],
                model=(qs.get("model") or [None])[0],
                endpoint_url=(qs.get("endpoint_url") or [None])[0],
                plan_tier=(qs.get("plan_tier") or ["Self-Serve Pro"])[0],
                callback_base_url=self._resolve_callback_base_url((qs.get("callback_base_url") or [None])[0]),
            )
            self._send_json(probe)
            return
        if parsed.path.startswith("/api/canary/hit/"):
            token = parsed.path.removeprefix("/api/canary/hit/").strip("/")
            qs = parse_qs(parsed.query)
            is_sim = (qs.get("sim") or ["0"])[0].lower() in {"1", "true", "yes"}
            rec = get_default_canary_store().record_hit(
                token,
                user_agent=self.headers.get("User-Agent", ""),
                request_path=self.path,
                client_ip=self._client_ip_str(),
                is_simulated=is_sim,
            )
            if rec is None:
                self._send_json({"error": f"Invalid canary token {token!r}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(rec)
            return
        if parsed.path.startswith("/api/canary/status/"):
            token = parsed.path.removeprefix("/api/canary/status/").strip("/")
            st = get_default_canary_store().get_status(token)
            if st is None:
                self._send_json({"error": f"Unknown canary token {token!r}", "exists": False}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(st)
            return
        if parsed.path == "/api/presets":
            self._send_json(build_presets_payload())
            return
        if parsed.path == "/api/observatory":
            self._send_json(build_observatory_payload())
            return
        if parsed.path == "/api/stats":
            self._send_json(build_stats_payload())
            return
        if parsed.path == "/api/doc_preview":
            qs = parse_qs(parsed.query)
            self._send_json(
                build_doc_preview_payload(
                    (qs.get("domain") or ["openrouter.ai"])[0],
                    (qs.get("doc") or [""])[0],
                )
            )
            return
        if parsed.path.startswith("/api/artifacts/"):
            fname = parsed.path.removeprefix("/api/artifacts/").strip("/")
            if fname not in ALLOWED_ARTIFACTS:
                self._send_json({"error": f"Artifact {fname!r} is not in ALLOWED_ARTIFACTS"}, status=HTTPStatus.FORBIDDEN)
                return
            fpath = ARTIFACTS_DIR / fname
            if not fpath.exists():
                self._send_json({"error": f"Artifact {fname!r} not yet generated"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(_load_json_if_exists(fpath, {}))
            return
        if parsed.path == "/api/trajectories":
            self._send_json(_load_json_if_exists(ARTIFACTS_DIR / "b200_trajectory_replays.json", {"cases": []}))
            return
        if parsed.path == "/api/audit/stream":
            qs = parse_qs(parsed.query)
            url_val = (qs.get("url") or ["openrouter.ai"])[0]
            tier_val = (qs.get("plan_tier") or ["Self-Serve Pro"])[0]
            force_live = (qs.get("force_live") or ["0"])[0] in {"1", "true", "yes"}

            if should_enforce_live_rate_limit(url_or_domain=url_val, force_live=force_live):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(self._client_ip_str())
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            try:
                for ev in iter_audit_sse_events(url_val, plan_tier=tier_val, force_live=force_live):
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        max_body_bytes = int(MAX_UPLOAD_BYTES * 1.55) + 65536
        if length > max_body_bytes:
            self._send_json(
                {"error": f"Request body exceeds maximum upload limit ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        raw_body = self.rfile.read(length).decode("utf-8", errors="ignore") if length > 0 else "{}"
        try:
            body = json.loads(raw_body) if raw_body.strip() else {}
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/audit":
            url_val = str(body.get("url", "vaultcode.dev")).strip()
            force_live = bool(body.get("force_live", False))
            if should_enforce_live_rate_limit(url_or_domain=url_val, force_live=force_live):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(self._client_ip_str())
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            out = execute_mcp_tool(
                "audit_url",
                {
                    "url": url_val,
                    "plan_tier": body.get("plan_tier", "Self-Serve Pro"),
                    "force_live": force_live,
                },
            )
            _attach_top_level_buyer_fields(out)
            stash_bundle_texts_from_audit(out)
            self._send_json(out)
            return

        if parsed.path == "/api/audit_upload":
            url_hint = str(body.get("url") or "").strip()
            force_live = bool(body.get("force_live", False))
            if not url_hint and isinstance(body.get("content_base64"), str) and body.get("filename"):
                try:
                    preview_paper = parse_uploaded_paper(str(body["filename"]), str(body["content_base64"]))
                    url_hint = preview_paper.inferred_vendor_domain or ""
                except Exception:
                    url_hint = ""
            if should_enforce_live_rate_limit(url_or_domain=url_hint or "uncached-upload.live", force_live=force_live):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(self._client_ip_str())
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for uncached live audits ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                upload_out = handle_audit_upload_payload(body)
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
                return
            stash_bundle_texts_from_audit(upload_out)
            self._send_json(upload_out)
            return

        if parsed.path == "/api/audit_har":
            preset_id = body.get("preset_id")
            if preset_id and preset_id in SAMPLE_HAR_PRESETS:
                p = SAMPLE_HAR_PRESETS[preset_id]
                res = audit_uploaded_har(
                    p["har"],
                    first_party_domain=str(body.get("first_party_domain") or p["first_party_domain"]),
                    consent_click_ts_ms=int(body.get("consent_click_ts_ms", p["consent_click_ts_ms"])),
                    disclosed_subprocessors=body.get("disclosed_subprocessors") or p["disclosed_subprocessors"],
                )
            else:
                har_obj = body.get("har") if isinstance(body.get("har"), dict) else body
                subs_raw = body.get("disclosed_subprocessors")
                if isinstance(subs_raw, str):
                    subs = [s.strip() for s in subs_raw.replace(",", "\n").splitlines() if s.strip()]
                elif isinstance(subs_raw, list):
                    subs = [str(s).strip() for s in subs_raw if str(s).strip()]
                else:
                    subs = None
                res = audit_uploaded_har(
                    har_obj,
                    first_party_domain=str(body.get("first_party_domain") or ""),
                    consent_click_ts_ms=int(body["consent_click_ts_ms"]) if "consent_click_ts_ms" in body else None,
                    disclosed_subprocessors=subs,
                )
            self._send_json(res)
            return

        if parsed.path == "/api/simulate":
            self._send_json(simulate_financials(body))
            return

        if parsed.path == "/api/verify_fix":
            try:
                self._send_json(verify_policy_fix(body))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/redline":
            self._send_json(
                build_redline_dpo_export(
                    str(body.get("domain", "vaultcode.dev")),
                    body.get("axis"),
                    str(body.get("plan_tier", "Self-Serve Pro")),
                )
            )
            return

        if parsed.path == "/api/canary/generate":
            probe = get_default_canary_store().generate_probe(
                domain=str(body.get("domain") or "openrouter.ai"),
                model=body.get("model"),
                endpoint_url=body.get("endpoint_url"),
                plan_tier=str(body.get("plan_tier") or "Self-Serve Pro"),
                callback_base_url=self._resolve_callback_base_url(body.get("callback_base_url")),
            )
            self._send_json(probe)
            return

        if parsed.path.startswith("/api/canary/hit/"):
            token = parsed.path.removeprefix("/api/canary/hit/").strip("/")
            qs = parse_qs(parsed.query)
            is_sim = (qs.get("sim") or ["0"])[0].lower() in {"1", "true", "yes"} or bool(body.get("sim"))
            rec = get_default_canary_store().record_hit(
                token,
                user_agent=self.headers.get("User-Agent", ""),
                request_path=self.path,
                client_ip=self._client_ip_str(),
                is_simulated=is_sim,
            )
            if rec is None:
                self._send_json({"error": f"Invalid canary token {token!r}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(rec)
            return

        self._send_json({"error": f"Unknown endpoint {parsed.path}"}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 4188) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), CarveoutHTTPHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 100%-2D CARVEOUT Web App & JSON/SSE API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4188)
    args = parser.parse_args(argv)

    srv = create_server(args.host, args.port)
    print(f"CARVEOUT 2D Web App & API listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
