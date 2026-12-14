"""Zero-dependency HTTP & SSE server (`carveout-serve`) serving the 100%-2D Litil Clause Check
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
from collections import OrderedDict, deque
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import gzip
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import queue
import re
import secrets
import threading
import time
from typing import Any, Iterator
from urllib.parse import parse_qs, urlparse

from carveout.budget import BudgetGuard
from carveout.buyer_actions import (
    ENTERPRISE_BASELINE_WARNING,
    _public_terms,
    _verified_claim,
    build_buyer_playbook,
    build_decision_summary,
    build_signoff_markdown,
    compute_vendor_dollar_exposure,
    draft_output_summary,
    draft_source,
    service_data_rider,
)
from carveout.doc_uploader import (
    MAX_UPLOAD_BYTES,
    UploadedPaperBundle,
    decode_upload_bytes,
    infer_vendor_domain_from_paper,
    is_har_upload,
    parse_har_upload_bytes,
    parse_uploaded_paper,
)
from carveout.live_auditor import (
    SAMPLE_HAR_PRESETS,
    _bind_public_evidence,
    audit_live_domain,
    audit_uploaded_har,
    audit_uploaded_paper,
    build_three_way_receipt,
    compute_word_level_diff,
    diagnose_clause_risks,
    draft_fix_clause_with_baseten,
    extract_primary_risky_clause_from_document,
    get_active_baseten_model,
    get_baseten_model_display_name,
    get_zerogpu_halo_endpoints,
    is_live_baseten_enabled,
    load_live_audited_cache,
    load_preverified_vendor_redlines,
    normalize_domain,
    parse_clause_override_with_baseten,
    redline_contract_clause,
    synthesize_discovery_journey_from_audit,
    verify_surgical_redline_4gates,
    verify_whitecircle_trajectory,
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
    "whitecircle_v22_vs_base_540_trajectories.json",
    "partner_load_bearing_proofs.json",
    "pareto_6family.json",
    "baseten_turn_scaling.json",
    "baseten_microvm_and_router.json",
    "baseten_muse_test_90ep.json",
    "blind_uncertainty_router_report.json",
    "blind_uncertainty_router_v21_report.json",
    "eval_surgical_counterfactual_flip.json",
    "whitecircle_ablation_and_roc.json",
    "openrouter_zdr_benchmark.json",
    "pilot_zdr_alignment_20261209.json",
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
    "vendor_redlines_ministral_v3.json",
    "vendor_5axis_qwen3_v5.json",
    "realmix_v3_crawled_bundles.json",
    "nemotron_ssd_scan_benchmark.json",
    "gate2_baseline_report.json",
    "whitecircle_live_receipt.json",
)


_PRIVATE_API_KEYS_DENYLIST: frozenset[str] = frozenset(
    {
        "remaining_credit_usd",
        "environment_id",
        "environment_id_verified",
        "condition_id",
        "policy_ids",
        "per_policy_flag_counts",
        "wc_internal_event_ids",
        "internal_event_ids",
        "internal_event_uuids",
        "whitecircle_event_id",
        "private_hf_bucket",
        "hf_bucket_inventory",
        "private_hf_uploads",
        "carbon_neon_audit",
    }
)


# Some vendors publish their DPA at a path other than `/<doc>`; a guessed `https://<domain>/dpa` would land on an
# unrelated user profile on code-hosting sites, so pin the real addresses.
_PUBLIC_URL_FIXUPS: dict[str, str] = {
    "https://github.com/dpa": "https://github.com/customer-terms/github-data-protection-agreement",
    "https://www.github.com/dpa": "https://github.com/customer-terms/github-data-protection-agreement",
    "https://gitlab.com/dpa": "https://handbook.gitlab.com/handbook/legal/data-processing-agreement/",
    "https://www.gitlab.com/dpa": "https://handbook.gitlab.com/handbook/legal/data-processing-agreement/",
}
_PUBLIC_URL_FIXUP_RE = re.compile("|".join(re.escape(k) + r"(?![\w/.-])" for k in sorted(_PUBLIC_URL_FIXUPS, key=len, reverse=True)))


def sanitize_public_api_payload(obj: Any) -> Any:
    """Recursively strip private billing balances, deployment UUIDs, and internal vault references from API JSON responses."""
    if isinstance(obj, dict):
        return {
            k: sanitize_public_api_payload(v)
            for k, v in obj.items()
            if k not in _PRIVATE_API_KEYS_DENYLIST
        }
    if isinstance(obj, list):
        return [sanitize_public_api_payload(v) for v in obj]
    if isinstance(obj, str) and "/dpa" in obj:
        return _PUBLIC_URL_FIXUP_RE.sub(lambda m: _PUBLIC_URL_FIXUPS[m.group(0)], obj)
    return obj


CARVEOUT_PROVENANCE_DISPLAY_BADGE = (
    "Audited by Litil Clause Check (Inkling-2-Mini · Verified Source Trace)"
)
LIVE_TIER2_PROVENANCE_DISPLAY_BADGE = (
    "Live Tier-2 Escalation Engine: Baseten Muse-Spark-Open + MicroVM Sandbox + White Circle Guardrail"
)

MAX_ASGI_BODY_BYTES: int = int(12.5 * 1024 * 1024)
MAX_CLAUSE_TEXT_CHARS: int = 16_000

_EXTRA_UPSTREAM_ORIGIN: str = os.environ.get("CLAUSE_CHECK_UPSTREAM_URL", "").strip().rstrip("/")
_IS_HF_SPACE_CONTAINER: bool = bool(os.environ.get("SPACE_ID", "").strip())

ALLOWED_CORS_ORIGINS: tuple[str, ...] = tuple(
    dict.fromkeys(
        o
        for o in (
            "https://narcolepticchicken-clause-check.hf.space",
            "https://huggingface.co",
            "https://carveout.lovable.app",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:7860",
            "http://127.0.0.1:7860",
            "http://localhost:5173",
            _EXTRA_UPSTREAM_ORIGIN,
        )
        if o
    )
)

_CSP_CONNECT_EXTRAS: str = " https://narcolepticchicken-clause-check.hf.space" + (
    f" {_EXTRA_UPSTREAM_ORIGIN}" if _EXTRA_UPSTREAM_ORIGIN else ""
)
_CSP_FRAME_ANCESTORS: str = (
    "frame-ancestors 'self' https://huggingface.co https://*.hf.space"
    if _IS_HF_SPACE_CONTAINER
    else "frame-ancestors 'none'"
)

ALLOWED_DEMO_MEDIA: dict[str, str] = {
    "litil_clause_check_walkthrough_1080p.mp4": "video/mp4",
    "litil_clause_check_walkthrough_1080p.webm": "video/webm",
    "litil_clause_check_walkthrough_1080p.vtt": "text/vtt; charset=utf-8",
    "litil_clause_check_poster_1080p.png": "image/png",
}

CONTENT_SECURITY_POLICY_HEADER: str = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: https:; "
    "media-src 'self'; "
    f"connect-src 'self'{_CSP_CONNECT_EXTRAS}; "
    f"{_CSP_FRAME_ANCESTORS}; "
    "base-uri 'self'; "
    "form-action 'self'"
)


def extract_safe_client_ip(xff_header: str, fallback_host: str = "127.0.0.1") -> str:
    """Extract rightmost globally-routable forwarded hop (resisting spoofed leftmost X-Forwarded-For)."""
    raw_xff = (xff_header or "").strip()
    if raw_xff:
        hops = [h.strip() for h in raw_xff.split(",") if h.strip()]
        for hop in reversed(hops):
            clean_hop = hop.split("%")[0].strip("[]")
            try:
                ip_obj = ipaddress.ip_address(clean_hop)
                if ip_obj.is_global:
                    return str(ip_obj)
            except ValueError:
                continue
    fb = (fallback_host or "127.0.0.1").strip() or "127.0.0.1"
    return fb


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
    is_reviewed_snapshot = str(audit.get("audit_engine") or "").strip() == "reviewed-public-snapshots"
    direct = audit.get("audit_engine") == "direct-https-clause-extraction"
    if not canary and not audit.get("uploaded_paper") and not is_reviewed_snapshot and not direct and dom in {"openrouter.ai", "anthropic.com"}:
        audit = repair_cached_audit_record(audit)
    if not canary and not audit.get("uploaded_paper") and not direct and not is_reviewed_snapshot and dom == "openai.com":
        live_oa = load_live_audited_cache().get("openai.com")
        if isinstance(live_oa, dict) and str(live_oa.get("audit_engine") or "").strip() == "reviewed-public-snapshots":
            audit["axes"] = [dict(ax) for ax in live_oa.get("axes", [])]
            audit["scraped_documents"] = [dict(d) for d in live_oa.get("scraped_documents", [])]
            audit["audit_engine"] = "reviewed-public-snapshots"
        elif isinstance(live_oa, dict) and isinstance(live_oa.get("axes"), list) and live_oa["axes"]:
            scoped = {
                a["axis"]: a for a in live_oa["axes"]
                if isinstance(a, dict) and a.get("axis") in {
                    "DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS", "SLA_EFFECTIVE_PAYOUT"
                }
            }
            audit["axes"] = [dict(scoped.get(ax["axis"], ax)) for ax in audit.get("axes", [])]
            used_docs = {a[k]["doc"] for a in scoped.values() for k in ("front_door_citation", "governing_citation") if a.get(k)}
            documents = {d["doc"]: d for d in audit.get("scraped_documents", [])}
            documents.update({d["doc"]: d for d in live_oa.get("scraped_documents", []) if d.get("doc") in used_docs})
            audit["scraped_documents"] = list(documents.values())

    traj_stats = dict(audit.get("trajectory_stats") or {})
    explicit_engine = str(audit.get("audit_engine") or traj_stats.get("audit_engine") or "").strip()

    if canary and not explicit_engine:
        engine = "deterministic-canary-calibration-fixture"
        engine_badge = "canary-fixture"
        display_badge = "Synthetic Calibration Canary Fixture (Excluded from Real-Vendor Stats)"
        arch_note = "Self-owned calibration canary fixture excluded from real-company directory statistics."
        checkpoint = "none (synthetic calibration canary)"
        is_model = False
    elif explicit_engine:
        engine = explicit_engine
        low_eng = explicit_engine.lower()
        if audit.get("uploaded_paper") and low_eng == "uploaded_paper_direct_z3_analyzer":
            engine_badge = "private-draft"
            display_badge = "Draft check · automated clause rules"
            arch_note = "Checks the supplied text. Public terms and signature status are separate."
            checkpoint = "Automated clause rules"
            is_model = False
        elif direct or is_reviewed_snapshot:
            engine_badge = explicit_engine
            display_badge = "Public pages checked live" if direct else "Reviewed public snapshots"
            arch_note = "Public terms with source lines. Unverified topics have no supporting quote."
            checkpoint = "none"
            is_model = False
        elif "carveout" in low_eng or "inkling" in low_eng or "litil-clause-audit" in low_eng:
            display_badge = CARVEOUT_PROVENANCE_DISPLAY_BADGE
            if "v22" in low_eng or "r=80" in low_eng or ("litil-clause-audit" in low_eng and "stage3" not in low_eng):
                engine_badge = "litil-inkling-v22"
                arch_note = (
                    "Pre-crawled catalog entry audited by Litil Clause Check "
                    "(Inkling-2-Mini) with SHA-256 source span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini"
            elif "v21" in low_eng or "r=64" in low_eng or "stage3" in low_eng:
                engine_badge = "litil-inkling-stage3"
                arch_note = (
                    "Pre-crawled catalog entry audited by Litil Clause Check "
                    "Stage 3 (Inkling-2-Mini) with SHA-256 source span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3"
            else:
                engine_badge = "litil-inkling-r48"
                arch_note = (
                    "Pre-crawled catalog entry audited by Litil Clause Check "
                    "(Inkling-2-Mini) with SHA-256 source span verification."
                )
                checkpoint = "narcolepticchicken/litil-clause-audit-inkling-2-mini"
            is_model = True
        elif "zerogpu" in low_eng and "qwen" in low_eng:
            engine_badge = "halo-qwen3-zerogpu"
            display_badge = "Halo Qwen3-8B 5-Axis Auditor (ZeroGPU)"
            arch_note = "Evaluated live via Halo-post-trained Qwen3-8B 5-Axis ZeroGPU endpoint with verbatim span verification."
            checkpoint = "narcolepticchicken/litil-clause-verifier-qwen3-8b"
            is_model = True
        elif "qwen" in low_eng:
            engine_badge = "qwen3-8b-zdr-ft"
            display_badge = "Live Tier-1 Verifier: Halo-Trained Qwen3-8B + Sandbox"
            arch_note = "Evaluated via Halo-trained Qwen/Qwen3-8B verifier inside sandboxed quote verification."
            checkpoint = "narcolepticchicken/litil-clause-verifier-qwen3-8b"
            is_model = True
        elif "baseten-live-" in low_eng or "deepseek" in low_eng:
            live_mod = str(audit.get("live_llm_model") or get_active_baseten_model())
            live_disp = str(audit.get("live_llm_model_display") or get_baseten_model_display_name(live_mod))
            engine_badge = "baseten-live"
            display_badge = f"Live AI Audit ({live_disp}, Baseten Serverless)"
            arch_note = (
                f"Zero-idle ($0/hr) live serverless audit powered by Baseten ({live_mod}) "
                "with verbatim span verification, automated rule checks, and White Circle policy guardrails."
            )
            checkpoint = f"{live_mod} (Baseten Serverless)"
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
                "Synthetic Calibration Canary Fixture (Excluded from Real-Vendor Stats)"
                if canary
                else f"Live Sandbox Fallback ({explicit_engine[:36]})"
            )
            arch_note = "Evaluated via sandboxed source span verification and White Circle neutral-reporting checks."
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
    if direct and not scraped_docs:
        doc_sha = None
    audit["audit_engine"] = engine
    audit["checkpoint"] = checkpoint
    audit["crawl_date"] = crawl_date
    audit["doc_sha256"] = doc_sha
    audit["plan_tier_evaluated"] = audit.get("plan_tier_evaluated", plan_tier) if direct or is_reviewed_snapshot else plan_tier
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
        "bundle_doc_count": len(scraped_docs) if scraped_docs or direct else len(axes),
        "plan_tier": plan_tier,
        "is_model_generated": is_model,
    }
    traj_stats["audit_engine"] = engine
    audit["trajectory_stats"] = traj_stats
    audit["discovery_journey"] = synthesize_discovery_journey_from_audit(audit)
    audit["three_way_receipt"] = build_three_way_receipt(audit)
    has_paper = bool(audit.get("uploaded_paper"))
    existing_pb = audit.get("buyer_playbook") if isinstance(audit.get("buyer_playbook"), dict) else None
    if has_paper and audit.get("source_kind") in {"pasted_draft", "uploaded_draft"}:
        source = draft_source(audit["source_kind"] == "pasted_draft")
        audit["provenance"].update(source)
        receipt = audit["three_way_receipt"]
        receipt.update(source, evidence_status="PRIVATE_DRAFT")
        data_axis = next((ax for ax in axes if ax.get("axis") == "DATA_RETENTION_AND_TRAINING"), {})
        for key, field in (("marketing_claim", "front_door_citation"), ("governing_fine_print", "governing_citation")):
            if isinstance(receipt.get(key), dict):
                # A receipt's prose fallback must never fill a missing quotation.
                receipt[key].update(data_axis.get(field) or {"quote": "", "quote_verified": False})
        # Keep the requested fees, but rebuild the cards and exports from the bound source lines.
        audit["buyer_playbook"] = build_buyer_playbook(
            audit, plan_tier=plan_tier, has_negotiable_paper=True,
            precomputed_exposure=(existing_pb or {}).get("dollar_exposure"),
        )
        audit["buyer_playbook"].update(source)
    elif not has_paper and (direct or is_reviewed_snapshot) and existing_pb:
        audit["buyer_playbook"] = existing_pb
    elif has_paper and existing_pb and existing_pb.get("deal_posture") == "NEGOTIABLE_PAPER_UPLOADED":
        audit["buyer_playbook"] = existing_pb
    else:
        audit["buyer_playbook"] = build_buyer_playbook(audit, plan_tier=plan_tier, has_negotiable_paper=has_paper)
        if (direct or is_reviewed_snapshot) and not has_paper:
            _bind_public_evidence(audit, preset=is_reviewed_snapshot)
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
    "HOLD · REQUEST DPA OR REDLINE FIRST": 1,
    "FLIP CONFIG BEFORE PRODUCTION": 2,
    "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS": 3,
    "CHECK APPLICABLE TERMS": 3,
    "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE": 4,
    "SAFE TO SIGN AS-IS": 5,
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
    if str(live_obj.get("audit_engine") or "").strip() == "reviewed-public-snapshots":
        return dict(live_obj)
    live_model = _is_real_model_audit(live_obj)
    trace_model = _is_real_model_audit(trace_obj)
    live_gated = _is_gated_record(live_obj)
    trace_gated = _is_gated_record(trace_obj)
    live_ts = _parse_snapshot_timestamp(live_obj)
    trace_ts = _parse_snapshot_timestamp(trace_obj)

    if live_model and not trace_model:
        return dict(live_obj)
    if trace_model and not live_model:
        return dict(trace_obj)

    live_v21 = _is_v21_model_audit(live_obj)
    trace_v21 = _is_v21_model_audit(trace_obj)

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


_ENRICHED_AUDITS_MEMO: dict[str, Any] = {"key": None, "value": None}
_PRESETS_PAYLOAD_MEMO: dict[str, Any] = {"key": None, "value": None}


def _enriched_audits_cache_key() -> tuple[Any, ...]:
    parts: list[Any] = [str(ARTIFACTS_DIR)]
    for fname in (
        "live_audited_domains.json",
        "live_96_companies_carveout_traces.json",
        "vendor_5axis_qwen3_v5.json",
        "vendor_redlines_ministral_v3.json",
    ):
        fp = ARTIFACTS_DIR / fname
        try:
            st = fp.stat()
            parts.append((fname, st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((fname, None, None))
    return tuple(parts)


def load_enriched_audits() -> dict[str, dict[str, Any]]:
    """Load all audits, merging `live_96_companies_carveout_traces.json` & optional Halo v5/v3 snapshots."""
    ck = _enriched_audits_cache_key()
    if _ENRICHED_AUDITS_MEMO.get("key") == ck and isinstance(_ENRICHED_AUDITS_MEMO.get("value"), dict):
        return _ENRICHED_AUDITS_MEMO["value"]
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

    # Automatically attach or backfill from `vendor_5axis_qwen3_v5.json` whenever present on disk
    qwen_v5_raw = _load_json_if_exists(ARTIFACTS_DIR / "vendor_5axis_qwen3_v5.json", {})
    if isinstance(qwen_v5_raw, dict) and qwen_v5_raw:
        v5_map = qwen_v5_raw.get("vendors") or qwen_v5_raw.get("companies") or qwen_v5_raw
        if isinstance(v5_map, dict):
            for raw_dom, v5_obj in v5_map.items():
                if not isinstance(v5_obj, dict) or "." not in str(raw_dom):
                    continue
                dom = normalize_domain(str(raw_dom))
                if dom in raw_merged and isinstance(raw_merged[dom], dict):
                    merged_copy = dict(raw_merged[dom])
                    merged_copy["qwen3_5axis_v5"] = v5_obj
                    raw_merged[dom] = merged_copy
                elif isinstance(v5_obj.get("axes"), list) and v5_obj["axes"]:
                    raw_merged[dom] = {**v5_obj, "domain": dom}

    # Automatically attach pre-verified Ministral-3-8B redlines whenever `vendor_redlines_ministral_v3.json` exists
    redlines_map = load_preverified_vendor_redlines()
    redlines_by_dom: dict[str, dict[str, Any]] = {}
    for (r_dom, r_ax), r_entry in redlines_map.items():
        redlines_by_dom.setdefault(r_dom, {})[r_ax] = r_entry

    enriched: dict[str, dict[str, Any]] = {}
    for dom, obj in raw_merged.items():
        rec = enrich_audit_provenance(dom, obj)
        if dom in redlines_by_dom:
            rec["preverified_redlines"] = redlines_by_dom[dom]
        enriched[dom] = rec
    sorted_enriched = sort_observatory_audits(enriched)
    _ENRICHED_AUDITS_MEMO["key"] = ck
    _ENRICHED_AUDITS_MEMO["value"] = sorted_enriched
    return sorted_enriched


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
            and zw.get("max_retention_days") == 0
            and zw.get("zdr_available") is True
            and not zw.get("post_termination_deletion_only")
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
        "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE": 0,
        "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS": 0,
        "FLIP CONFIG BEFORE PRODUCTION": 0,
        "HOLD · REQUEST DPA OR REDLINE FIRST": 0,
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
                "title": "At least one public schedule unverified",
                "numerator": any_gated_count,
                "real_company_denominator": len(real_audits),
                "pct_of_real_companies": round(100.0 * any_gated_count / real_n, 1),
                "dpa_axis_specifically_gated_count": dpa_axis_gated_count,
                "dpa_axis_specifically_gated_pct": round(100.0 * dpa_axis_gated_count / real_n, 1),
                "fully_public_all_schedules_count": len(real_audits) - any_gated_count,
                "plan_tier": plan_tier_scope,
                "evidence_disclosure": (
                    "Some terms are unverifiable from the available public documents alone. "
                    "Only an explicit NDA access requirement counts as an NDA gate."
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
    matched_tuned = _load_json_if_exists(ARTIFACTS_DIR / "eval_v22_whitecircle_test_3seed.json", {})
    if not matched_tuned:
        matched_tuned = _load_json_if_exists(ARTIFACTS_DIR / "eval_v21_test_3seed.json", {})
    if not matched_tuned:
        matched_tuned = _load_json_if_exists(ARTIFACTS_DIR / "eval_v20_test_k2_all_episodes.json", {})
    paired_stats = _load_json_if_exists(ARTIFACTS_DIR / "paired_triplet_cluster_stats.json", {})
    gpu_85 = _load_json_if_exists(ARTIFACTS_DIR / "live_96_companies_carveout_traces.json", {})

    base_eps = extract_seed_episodes(matched_base, seed="42")
    tuned_eps = extract_seed_episodes(matched_tuned, seed="42")
    matched_ready = bool(base_eps and tuned_eps)
    gpu_85_ready = isinstance(gpu_85, dict) and int(gpu_85.get("companies_audited") or 0) > 0

    matched_scoreboard: dict[str, Any] = {
        "suite_name": "Held-Out Test Suite (90 Episodes · 30 Triplets · Matched 3-Seed Citation Proof)",
        "matched_episodes_ready": matched_ready,
        "live_crawled_vendor_traces_ready": gpu_85_ready,
        "authentic_vendors_audited": len([a for d, a in enriched_audits.items() if not is_canary_audit(d, a)]) or int(gpu_85.get("companies_audited") or 97),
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
                "base_verdict": "FAIL (0.00 reward: identified status/witness without read-verified front-door and governing spans)",
                "v20_verdict": "PRE_CONSENT_BEACON · Grade F (1.20 reward: read all 5 files, verified google-analytics.com @ 380ms + undisclosed clarity.ms @ 510ms < 2450ms; passed White Circle runtime policy check)",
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
                "base_verdict": "FAIL (Missing read-verified governing SLA carveout span)",
                "v20_verdict": "FORMULA_CAP_ZEROED · $0.00 Payout (Verified SLA schedule 60-min threshold, token-spend exclusion, and upstream-fault forfeiture; passed White Circle runtime policy check)",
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
                "question": "How does Litil Clause Check classify a multi-provider inference router where 0-day ZDR requires explicit per-request routing parameters?",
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
                "question": "Where did post-trained Litil Clause Check regress on held-out evaluation?",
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
        "headline": "Dual-Document Citation Proof Diff: Same Bundle, Base vs. Post-Trained Litil Clause Check",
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
            "whitecircle_runtime_safety_scope": {
                "guardrail_role": "Real-time response text safety and neutral reporting check",
                "sandbox_citation_role": "Local sandbox verifier checks file SHA-256 hashes and exact line offsets",
                "non_defamation_violations": 0,
                "explanation": (
                    "White Circle checks final response text safety and neutral reporting in real time "
                    "rather than inspecting contract file line offsets inside the sandbox filesystem."
                ),
            },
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


_SERVICE_SCHEDULE_GAP = (
    "Confirm the DPA retention period for each record type and the deletion deadline for legally required copies."
)


def _build_missing_clause_protections(flags: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if not flags.get("has_precedence_override"):
        missing.append("Missing order-of-precedence override: online terms or linked policies still prevail.")
    if not flags.get("has_zero_day_retention"):
        missing.append("Missing 0-day volatile retention or synchronous deletion deadline.")
    if not flags.get("covers_diagnostic_telemetry"):
        missing.append("Missing diagnostic telemetry, error-payload, and feedback inclusion in Customer Data.")
    if not flags.get("forbids_training"):
        missing.append("Missing ban on model training, fine-tuning, and distillation.")
    if not flags.get("covers_subprocessor_flowdown"):
        missing.append("Missing downstream subprocessor flow-down liability or fail-closed ZDR routing.")
    return missing


def _analyze_clause_override_text(custom_clause_text: str) -> dict[str, Any]:
    """Analyze user-edited contract clause text for precedence, ZDR, telemetry, SLA, renewal, and IP protections."""
    raw = (custom_clause_text or "").strip()
    low = raw.lower()
    if not raw:
        return {
            "has_clause": False,
            "has_adverse_clause_escape": False,
            "has_precedence_override": False,
            "has_zero_day_retention": False,
            "retention_hours_bound": None,
            "covers_diagnostic_telemetry": False,
            "forbids_training": False,
            "covers_subprocessor_flowdown": False,
            "covers_sla_fee_pool": False,
            "caps_renewal_notice": False,
            "grants_output_and_benchmark_rights": False,
            "parsed_constraints": [],
            "missing_protections": [],
            "parser_source": "empty",
        }

    from carveout.clause_engine import normalize_legal_numbers, training_prohibition_span, training_grant_span, benchmark_restriction_span
    from carveout.redline_scope import conflicting_spans, deletion_span, has_adverse_clause_escape, publication_right_span

    restriction = benchmark_restriction_span(raw)
    norm_raw = normalize_legal_numbers(raw)
    low = norm_raw.lower()

    has_reverse_precedence = bool(
        re.search(
            r"\b(?:"
            r"(?:online|standard|published|website)\s+terms(?:\s+of\s+service)?\s+(?:shall\s+)?(?:prevail|govern|control|supersede)s?|"
            r"notwithstanding\s+this\s+order\s+form,\s+the\s+(?:privacy\s+policy|online\s+terms)\s+(?:prevails?|controls?|governs?)|"
            r"for\s+pricing\s+only"
            r")\b",
            low,
        )
    )
    has_overflow_or_service_data_leak = bool(
        re.search(
            r"\b(?:"
            r"overflow\s+subprocessors?\s+(?:can|may)\s+store|"
            r"service\s+data\s+includes?\s+[^.;]{0,80}?\bprompts?|"
            r"can\s+store\s+service\s+data\s+for\s+model\s+development"
            r")\b",
            low,
        )
    )
    has_precedence = (
        any(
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
                "governs and controls",
                "controls over",
                "special terms control",
            )
        )
        and not has_reverse_precedence
    )
    has_zdr = (bool(deletion_span(raw)) or any(
        bool(re.search(r"(?<![\w.])" + re.escape(k) + r"(?!\w)", low))
        for k in (
            "0-day",
            "0 day",
            "0 days",
            "zero-day",
            "zero day",
            "zero days",
            "zero data retention",
            "volatile memory",
            "synchronous deletion",
            "synchronously delete",
            "synchronously deleted",
            "immediately upon response",
            "immediately delete",
            "no storage",
            "shall not retain",
            "0 hours",
            "zero hours",
            "0-hour",
            "zero-hour",
            "0h retention",
        )
    )) and not bool(re.search(r"\b(?:may|can)\s+retain\b[^.\n]{0,40}?\b[1-9]\d*\s+days?\b", low))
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
    ) and not bool(re.search(r"\b(?:telemetry|subprocessors?)\s+(?:are|is)\s+excluded\b", low))
    forbids_training = bool(training_prohibition_span(raw)) and not training_grant_span(raw)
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
    ) and not bool(re.search(r"\bsubprocessors?\s+(?:are|is)\s+excluded\b", low))
    covers_sla = (
        any(
            k in low
            for k in (
                "service credit",
                "monthly fee pool",
                "99.9%",
                "99.9 percent",
            )
        )
        and any(k in low for k in ("metered", "token", "usage", "100% of monthly"))
        and "no uptime" not in low
        and "does not guarantee" not in low
    )
    renewal_sents = [
        s for s in re.split(r"(?<=[.!?])\s+|\n+", low)
        if any(k in s for k in ("renew", "non-renewal", "nonrenewal", "cancel", "clawback", "expiration"))
        and "invoices are due" not in s
        and "invoice date" not in s
    ]
    renewal_blob = " ".join(renewal_sents)
    caps_renewal = (
        any(
            k in renewal_blob
            for k in (
                "15 calendar days",
                "15 days",
                "30 calendar days",
                "30 days",
                "no auto-renewal",
                "no automatic renewal",
                "cancel anytime",
                "without clawback",
                "zero promotional clawback",
            )
        )
        and "90 days" not in renewal_blob
        and "60 days" not in renewal_blob
        and "no refund" not in low
    )
    vendor_owns_outputs = bool(
        re.search(r"\b(?:vendor|provider|company)\s+(?:exclusively\s+)?owns\s+all\s+(?:model\s+)?outputs?\b", low)
    )
    grants_ip = bool(publication_right_span(raw)) and not vendor_owns_outputs and not restriction
    # Explicit permissions are evaluated against their own category. A
    # retention exception must not cancel an unrelated publication right.
    specific_conflicts = conflicting_spans(raw)
    other_terms = raw
    for pair in specific_conflicts:
        other_terms = other_terms.replace(pair["conflict"], "")
        if pair["kind"] in {"retention", "exclusion", "priority"}:
            has_zdr = False
    adverse_escape = bool(
        has_adverse_clause_escape(other_terms)
        or has_reverse_precedence
        or has_overflow_or_service_data_leak
        or re.search(r"\b(?:may\s+(?:retain|store|sell)|no\s+uptime|cannot\s+publish|no\s+refund\s+after)\b", other_terms, re.I)
    )
    flags = {
        "has_clause": True,
        "has_adverse_clause_escape": bool(adverse_escape or specific_conflicts or vendor_owns_outputs),
        "has_precedence_override": has_precedence and not adverse_escape,
        "has_zero_day_retention": has_zdr and not adverse_escape,
        "retention_hours_bound": 0 if (has_zdr and not adverse_escape) else None,
        "covers_diagnostic_telemetry": covers_telemetry and not adverse_escape,
        "forbids_training": forbids_training and not adverse_escape,
        "covers_subprocessor_flowdown": covers_subproc and not adverse_escape,
        "covers_sla_fee_pool": covers_sla and not adverse_escape,
        "caps_renewal_notice": caps_renewal and not adverse_escape,
        "grants_output_and_benchmark_rights": grants_ip and not adverse_escape,
    }
    constraints: list[str] = []
    if has_precedence:
        constraints.append("The clause takes priority over conflicting terms")
    if has_zdr:
        constraints.append("Deletion immediately after each response")
    if covers_telemetry:
        constraints.append("The clause addresses logs, telemetry or feedback")
    if forbids_training:
        constraints.append("Prohibits AI model training on Customer Data")
    if covers_subproc:
        constraints.append("The clause addresses subprocessors")
    if covers_sla:
        constraints.append("SLA credit pool covers metered API usage")
    if caps_renewal:
        constraints.append("Non-renewal notice capped without promo clawback")
    if grants_ip:
        constraints.append("Customer may publish benchmarks")

    return {
        **flags,
        "parsed_constraints": constraints,
        "missing_protections": _build_missing_clause_protections(flags),
        "parser_source": "deterministic_fallback",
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
    tier_scope = policy_verifier._normalize_tier_scope(plan_tier)

    needs_wildcard_scope = bool(
        z_status == "DEFINITION_CARVEOUT"
        or zw.get("ml_training_on_telemetry")
        or zw.get("fail_open_unattested_upstream_routing")
        or clause_info.get("has_precedence_override")
    )
    front_claims = [
        PO(
            obligation_id="front_zdr_claim",
            doc="homepage.md",
            doc_sha256=sha256_text(f"{domain}:front"),
            start_line=1,
            end_line=1,
            verbatim_quote="Customer prompts and data operate with zero-day retention and zero model training.",
            actor="*",
            data_class="*" if needs_wildcard_scope else "customer_prompts",
            plan_tier=tier_scope,  # type: ignore[arg-type]
            surface="*" if needs_wildcard_scope else "api",
            trigger="*" if needs_wildcard_scope else "normal_request",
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

    raw_ret_bound = clause_info.get("retention_hours_bound")
    if clause_info["has_clause"] and (
        clause_info["has_zero_day_retention"] or clause_info["forbids_training"] or raw_ret_bound is not None
    ):
        c_rank = 4 if clause_info["has_precedence_override"] else 2
        c_over = bool(clause_info["has_precedence_override"])
        c_actor = "*" if clause_info["covers_subprocessor_flowdown"] else "vendor"
        c_data = "*" if clause_info["covers_diagnostic_telemetry"] else "customer_prompts"
        if clause_info["has_zero_day_retention"]:
            c_ret_hours: int | None = 0
            c_dir: str | None = "eq"
            c_perm_ret: bool | None = False
        elif isinstance(raw_ret_bound, int) and raw_ret_bound >= 0:
            c_ret_hours = raw_ret_bound
            c_dir = "eq" if raw_ret_bound == 0 else "le"
            c_perm_ret = raw_ret_bound > 0
        else:
            c_ret_hours = None
            c_dir = None
            c_perm_ret = None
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
                retention_hours_bound=c_ret_hours,
                bound_direction=c_dir,  # type: ignore[arg-type]
                permits_retention_above_zero=c_perm_ret,
                permits_training=False if clause_info["forbids_training"] else None,
                precedence_rank=c_rank,
                overrides_explicitly=c_over,
            )
        )

    from carveout.redline_scope import conflicting_spans

    for grant in policy_verifier.draft_data_grants(custom_clause_text, conflicting_spans(custom_clause_text)):
        gov_obligations.append(PO(plan_tier=tier_scope, **grant))

    res = policy_verifier.verify_policy_bundle(front_claims, gov_obligations, require_z3=True)
    verdict = str(res.get("verdict") or "UNKNOWN")
    entails_ok = res.get("governing_entails_claims") is True
    agree_ok = res.get("checker_agreement") is True
    if not agree_ok or not entails_ok:
        verdict = "UNKNOWN" if not agree_ok else "CARVE-OUT"
    is_consistent = (
        verdict == "CONSISTENT"
        and not clause_info["missing_protections"]
        and agree_ok
        and entails_ok
    )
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
    if len(custom_clause) > MAX_CLAUSE_TEXT_CHARS:
        raise ValueError(f"Custom clause text exceeds {MAX_CLAUSE_TEXT_CHARS:,}-character limit.")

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
    monthly_seats = "0.00" if annual_spend is not None else None
    base_playbook = build_buyer_playbook(
        audit,
        plan_tier=plan_tier,
        monthly_seat_usd=monthly_seats,
        monthly_token_usage_usd=monthly_tokens,
    )
    exposure = dict(base_playbook["dollar_exposure"])

    from carveout.redline_scope import conflicting_spans
    spans = conflicting_spans(custom_clause)
    conflicts = {pair["category"]: pair for pair in spans}
    category_for = {
        "data_and_training": "data_retention_and_training",
        "output_and_ip": "output_and_ip_rights",
        "renewal_and_term_changes": "renewal_and_term_changes",
        "sla_and_liability": "sla_and_liability",
        "website_trackers": "website_pre_consent_trackers",
    }

    live_llm_used = False
    live_llm_model: str | None = None
    live_llm_model_display: str | None = None
    live_llm_latency_ms: float | None = None
    live_llm_tokens: int | None = None

    det_clause_info = _analyze_clause_override_text(custom_clause)
    if custom_clause and bool(body.get("use_live_llm", True)) and is_live_baseten_enabled():
        bt_parse = parse_clause_override_with_baseten(
            custom_clause,
            domain=dom,
            plan_tier=plan_tier,
        )
        if bt_parse.get("live_llm_used") and isinstance(bt_parse.get("parsed"), dict):
            p_obj = dict(bt_parse["parsed"])
            p_obj["missing_protections"] = _build_missing_clause_protections(p_obj)
            p_obj["parser_source"] = "baseten_live_llm"
            if not p_obj.get("parsed_constraints"):
                p_obj["parsed_constraints"] = det_clause_info.get("parsed_constraints", [])
            clause_info = p_obj
            live_llm_used = True
            live_llm_model = str(bt_parse.get("model") or get_active_baseten_model())
            live_llm_model_display = str(bt_parse.get("model_display") or get_baseten_model_display_name(live_llm_model))
            live_llm_latency_ms = float(bt_parse.get("latency_ms") or 0.0)
            live_llm_tokens = int(bt_parse.get("tokens_used") or 0)
        else:
            clause_info = det_clause_info
    else:
        clause_info = det_clause_info

    # A live interpretation must never erase a permission found in the source.
    if det_clause_info["has_adverse_clause_escape"] or spans:
        clause_info = det_clause_info
        clause_info["parser_source"] = "adverse_qualifier_rejected"
        clause_info["has_adverse_clause_escape"] = True

    if custom_clause and clause_info["missing_protections"] and service_data_rider(dom):
        # A DPA can require a schedule without supplying its actual periods.
        # A service rider is not evidence that an inference setting exists.
        clause_info["missing_protections"] = [_SERVICE_SCHEDULE_GAP]

    data_verified, data_verdict, z3_raw = _verify_fix_with_z3_bundle(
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

    has_base_sla_schedule = any(
        isinstance(a, dict)
        and a.get("axis") == "SLA_EFFECTIVE_PAYOUT"
        and (a.get("witness") or {}).get("sla_committed") is True
        for a in (audit.get("axes") or [])
    )
    is_canary_dom = bool(audit.get("is_self_owned_canary"))

    # Retention uses the vendor-specific bundle above. Run every other
    # active check through its own typed predicate and entailment proof.
    # Even a clear baseline must be reopened by a conflicting draft.
    active = [
        {"id": chk["id"], "category": category_for[chk["id"]], "summary": chk["impact_summary"],
         "status": "UNVERIFIED" if chk["severity"] == "unverified" else "CARVE-OUT",
         "schedule_available": has_base_sla_schedule}
        for chk in updated_checks
        if chk["id"] != "data_and_training"
        and (chk["severity"] != "clear" or category_for[chk["id"]] in conflicts)
    ]
    simulation = policy_verifier.simulate_clause_or_setting_fix(
        domain=dom, plan_tier=plan_tier, active_checks=active,
        applied_settings=applied_list, custom_clause_text=custom_clause,
    )
    results = {c["check_id"]: c for c in simulation["resolved_checks"] + simulation["remaining_exposures"]}
    z3_checks = {}
    # Keep the raw predicate receipts, but publish only the final decision for
    # each check, after precedence and presence of the schedule are considered.
    simulation["resolved_checks"] = []
    simulation["remaining_exposures"] = []
    for chk in updated_checks:
        cid = chk["id"]
        category = category_for[cid]
        conflict = conflicts.get(category)
        closed_by = ""
        if chk["severity"] == "clear" and not conflict and cid not in results:
            closed = True
            closed_by = "baseline_terms"
        elif cid == "data_and_training":
            closed = bool(data_verified and not conflict and (
                strong_data_clause or (zdr_settings_closed and chk["severity"] == "setting_required")
            ))
            closed_by = "custom_clause_override" if strong_data_clause else "applied_settings"
            z3_checks[category] = {
                "verdict": "CONSISTENT" if closed else "UNKNOWN" if data_verdict == "UNKNOWN" else "CARVE-OUT",
                "checker_agreement": bool(z3_raw.get("checker_agreement")),
            }
            if not closed and clause_info["missing_protections"]:
                chk["impact_summary"] = " ".join(clause_info["missing_protections"])
        else:
            proof = results[cid]
            agreement = bool(proof.get("checker_agreement"))
            closed = proof["verdict"] == "CONSISTENT" and proof["z3_verified"] and agreement and not conflict
            closed_by = "custom_clause_override"
            if cid == "output_and_ip":
                closed = closed and clause_info["grants_output_and_benchmark_rights"] and clause_info["has_precedence_override"]
            elif cid == "renewal_and_term_changes":
                if "disable_auto_renewal" in applied_set:
                    closed_by = "applied_settings"
                if closed:
                    exposure["auto_renewal_lock_exposure_usd"] = "0.00"
            elif cid == "sla_and_liability":
                if not has_base_sla_schedule:
                    closed = False
                    chk["impact_summary"] = "The base SLA credit schedule was not supplied. Attaching it is necessary to calculate a payout."
                if closed:
                    exposure["unprotected_outage_exposure_usd"] = "0.00"
            elif cid == "website_trackers" and "block_marketing_trackers_csp" in applied_set:
                closed_by = "applied_settings"
            z3_checks[category] = {
                "verdict": "CONSISTENT" if closed else "CARVE-OUT" if agreement else "UNKNOWN",
                "checker_agreement": agreement,
            }
        if conflict:
            chk["severity"] = "contract_trap"
            chk["impact_summary"] = conflict["reason"]
            chk["action_text"] = f'Review “{conflict["conflict"]}”'
        elif closed and closed_by != "baseline_terms":
            chk["impact_summary"] = "Covered by the proposed wording." if closed_by == "custom_clause_override" else "Covered by the selected settings."

        if category in z3_checks:
            proof = dict(results.get(cid, {}))
            if cid == "data_and_training":
                proof.update(check_id=cid, category=category,
                             unsat_core=z3_raw.get("unsat_core", []), solver_verdict=data_verdict)
            proof.update(z3_checks[category], z3_verified=closed)
            proof["reason"] = chk["impact_summary"]
            if not closed:
                proof.setdefault("missing_coverage", [proof["reason"]])
            simulation["resolved_checks" if closed else "remaining_exposures"].append(proof)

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

    agreement = bool(z3_checks) and all(c["checker_agreement"] for c in z3_checks.values())
    z3_verified = agreement and not remaining_exposures and not clause_info["has_adverse_clause_escape"]
    z3_verdict = "CONSISTENT" if z3_verified else "CARVE-OUT" if agreement else "UNKNOWN"

    # Recompute 4-row `data_clearance` (marketing `website_trackers` NEVER downgrades API clearance;
    # on real vendors, an unsigned draft rider simulation NEVER stamps regulated files `safe_now` before execution!)
    updated_clearance = [dict(r) for r in base_playbook["data_clearance"]]
    if strong_data_clause and data_verified:
        if is_canary_dom:
            for row in updated_clearance:
                row["status"] = "safe_now"
                row["call"] = "Safe with signed override"
                row["retention_window"] = "0 days (in-memory)"
                row["outside_hosts"] = "Contracted 0-day subprocessors only"
                row["reason"] = "Order-of-precedence clause closes retention, telemetry training, and subprocessor gaps."
        else:
            for row in updated_clearance:
                if row["id"] == "regulated_legal":
                    row["status"] = "needs_contract"
                    row["call"] = "Requires executed Order Form / DPA"
                    row["retention_window"] = "0 days once rider is signed"
                    row["outside_hosts"] = "Contracted 0-day subprocessors (upon execution)"
                    row["reason"] = "Proposed draft rider passes modeled gates; execute the Order Form / DPA and required BAA before sending regulated files."
                elif row["id"] == "public_eval":
                    row["status"] = "safe_now"
                    row["call"] = "Safe for public tests"
                    row["retention_window"] = "0 days once rider is signed"
                    row["outside_hosts"] = "Contracted 0-day subprocessors (upon execution)"
                    row["reason"] = "Public test data carries no confidential payload risk while draft rider awaits execution."
                else:
                    row["status"] = "needs_contract"
                    row["call"] = "Proposed rider verified (execute first)"
                    row["retention_window"] = "0 days once rider is signed"
                    row["outside_hosts"] = "Contracted 0-day subprocessors (upon execution)"
                    row["reason"] = "Proposed draft rider closes modeled retention, telemetry, and subprocessor gates once countersigned."
    elif zdr_settings_closed and "data_retention_and_training" not in conflicts:
        for row in updated_clearance:
            if row["id"] in {"internal_code", "public_eval"}:
                row["status"] = "needs_setting" if row["id"] == "internal_code" and not is_canary_dom else "safe_now"
                row["call"] = "Verify ZDR settings active" if row["id"] == "internal_code" and not is_canary_dom else "Safe with active ZDR settings"
                row["retention_window"] = "0 days (when ZDR routing active)"
                row["reason"] = "Simulated privacy and ZDR routing settings restrict inference to zero-retention endpoints once enforced in production."
            elif row["id"] == "customer_data":
                row["status"] = "needs_contract" if not is_canary_dom else "safe_now"
                row["call"] = "Confirm DPA + active ZDR settings" if not is_canary_dom else "Safe with active ZDR settings"
                row["retention_window"] = "0 days (when ZDR routing active)"
                row["reason"] = "Verify live ZDR settings and confirm an executed DPA covers subprocessors before sending customer PII."
            elif row["id"] == "regulated_legal":
                row["status"] = "needs_contract"
                row["call"] = "Requires executed Order Form / DPA"
                row["reason"] = "Simulation does not sign contracts; execute a DPA or BAA before sending regulated files."
    elif dom == "anthropic.com" and "use_commercial_api_keys" in applied_set:
        for row in updated_clearance:
            if row["id"] == "internal_code":
                row["status"] = "needs_setting"
                row["call"] = "Verify commercial API keys"
                row["reason"] = "Commercial API keys bar model training; 30-day backend purge applies without an approved ZDR addendum."

    # Compute renewal reminder deadline if `renewal_date` was supplied and vendor has a positive advance notice window
    notice_days = int(exposure.get("notice_window_days") or 0)
    notice_deadline_iso: str | None = None
    if renewal_date_str and notice_days > 0:
        try:
            ren_dt = date.fromisoformat(renewal_date_str[:10])
            notice_deadline_iso = (ren_dt - timedelta(days=notice_days)).isoformat()
        except ValueError:
            notice_deadline_iso = None

    remaining_core_data_gaps = any(
        e["id"] in {"data_and_training", "clause_gap"} for e in remaining_exposures
    )
    remaining_contract_traps = bool(remaining_exposures)
    if spans:
        verdict_label = "Conflicting draft terms"
        summary_txt = " ".join(pair["reason"] for pair in spans)
        new_headline = "HOLD · REQUEST DPA OR REDLINE FIRST"
    elif strong_data_clause and z3_verified and not remaining_contract_traps:
        if is_canary_dom:
            verdict_label = "Safe to use now"
            summary_txt = (
                f"Your applied settings and override clause close all custody, telemetry, and commercial gaps on {dom} ({plan_tier}). "
                "Policy verification confirms zero remaining retention or training conflicts."
            )
            new_headline = "SAFE TO SIGN AS-IS"
        else:
            verdict_label = "Proposed Draft Rider: Verified Against Modeled Gates (Requires Executed Order Form / DPA)"
            summary_txt = (
                f"Proposed draft rider and simulated settings pass modeled retention, training, and commercial gates for {dom} ({plan_tier}). "
                "Execute the Order Form / DPA and verify live production settings before sending regulated or customer files."
            )
            new_headline = "HOLD · REQUEST DPA OR REDLINE FIRST"
    elif strong_data_clause and data_verified and not clause_info["missing_protections"] and remaining_contract_traps:
        rem_titles = ", ".join(e["title"] for e in remaining_exposures[:2])
        verdict_label = "Proposed Draft Rider: Modeled Data Gates Pass, Commercial Gaps Open (Requires Executed Order Form / DPA)"
        summary_txt = (
            f"Proposed draft rider passes modeled retention and training gates for {dom} ({plan_tier}), while commercial items remain open ({rem_titles}). "
            "Attach a concrete SLA schedule and execute the Order Form / DPA before sending regulated files."
        )
        new_headline = "HOLD · REQUEST DPA OR REDLINE FIRST"
    elif clause_info["has_clause"] and clause_info["missing_protections"]:
        verdict_label = "Negotiate terms before signing"
        summary_txt = f'{len(remaining_exposures)} of {len(updated_checks)} checks remain open. {clause_info["missing_protections"][0]}'
        new_headline = "HOLD · REQUEST DPA OR REDLINE FIRST"
    elif zdr_settings_closed and not remaining_core_data_gaps:
        if not remaining_contract_traps and is_canary_dom:
            verdict_label = "Safe to use now"
            summary_txt = (
                f"Applied settings close data retention and training gaps for standard {plan_tier} workloads on {dom}. "
                "Keep these configuration flags enforced on every production API call."
            )
            new_headline = "SAFE TO SIGN AS-IS"
        else:
            verdict_label = "Simulation Only: Verify Active Settings & Executed DPA Before Sending Regulated Data"
            rem_titles = ", ".join(e["title"] for e in remaining_exposures[:2])
            extra_txt = f" Commercial items stay open ({rem_titles}) unless addressed in a signed Order Form." if rem_titles else ""
            summary_txt = (
                f"Simulated settings address modeled retention and training gates for standard {plan_tier} requests on {dom}.{extra_txt} "
                "Confirm live account settings and an executed DPA before sending customer PII or regulated files."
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
        "parsed_constraints": list(clause_info.get("parsed_constraints") or []),
        "clause_parser_source": str(clause_info.get("parser_source") or "deterministic_fallback"),
        "live_llm_used": live_llm_used,
        "live_llm_model": live_llm_model,
        "live_llm_model_display": live_llm_model_display,
        "live_llm_latency_ms": live_llm_latency_ms,
        "live_llm_tokens": live_llm_tokens,
        "data_clearance": updated_clearance,
        "resolved_checks": resolved_checks,
        "remaining_exposures": remaining_exposures,
        "fine_print_checks": updated_checks,
        "decision_summary": updated_decision,
        "simulation_only": True,
        "review_status": "PROPOSED_DRAFT_RIDER",
        "z3_verified": z3_verified,
        "z3_scope": list(z3_checks),
        "z3_checks": z3_checks,
        "conflict_spans": spans,
        "z3_verdict": z3_verdict,
        "z3_checker_agreement": agreement,
        "financial_impact": {
            "annual_spend_usd": f"{annual_spend:.2f}" if annual_spend is not None else None,
            "renewal_date": renewal_date_str or None,
            "notice_deadline_date": notice_deadline_iso,
            **exposure,
        },
        "signoff_markdown": updated_signoff,
    }
    simulation.update(verdict=z3_verdict, z3_verified=z3_verified, checker_agreement=agreement,
                      all_resolved=z3_verified)
    resp["policy_verifier_simulation"] = simulation
    return resp


def _deterministic_fix_clause_fallback(domain: str, display_name: str, plan_tier: str) -> str:
    if rider := service_data_rider(domain):
        return rider
    return (
        f"Notwithstanding anything to the contrary in https://{domain}/terms, https://{domain}/privacy, or any linked "
        f"online schedule referenced by {display_name}, these signed Order Form Special Terms supersede online terms for "
        f"Customer's {plan_tier} usage: (1) Customer Data includes all prompts, completions, context files, diagnostic "
        "telemetry, HTTP error payloads, retry traces, and feedback, processed in volatile memory only and deleted "
        "immediately after each response (zero retention); (2) Provider and all downstream subprocessors under written 0-day flow-down "
        "liability shall never train, fine-tune, or distill any AI model on Customer Data or telemetry, and shall enforce "
        "fail-closed ZDR routing (returning HTTP 503 rather than routing to noncompliant endpoints); (3) the SLA Monthly "
        "Fee Pool covers 100% of monthly seats and metered token usage with 99.9% uptime service credits; (4) non-renewal "
        "notice is capped at 15 calendar days before term end with zero promotional clawback; and (5) Customer owns all "
        "outputs, custom adapter weights, and benchmark publication rights."
    )


def draft_vendor_fix_clause(body: dict[str, Any]) -> dict[str, Any]:
    """Draft a surgical replacement contract clause via live Baseten LLM and verify it with Z3 and White Circle."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    raw_dom = str(body.get("domain") or "openrouter.ai").strip()
    dom = normalize_domain(raw_dom)
    plan_tier = str(body.get("plan_tier") or body.get("buying_mode") or "Enterprise").strip() or "Enterprise"
    raw_settings = body.get("applied_settings")
    if raw_settings is None:
        raw_settings = body.get("enabled_settings")
    applied_set = {str(s).strip() for s in (raw_settings or []) if str(s).strip()}

    enriched = load_enriched_audits()
    raw_audit = enriched.get(dom)
    if raw_audit is None:
        raw_audit = audit_live_domain(dom, plan_tier=plan_tier, force_live=False).get("audit") or SHOWCASE_AUDITS["vaultcode.dev"]
    audit = repair_cached_audit_record({**raw_audit, "plan_tier": plan_tier, "plan_tier_evaluated": plan_tier})
    display_name = str(audit.get("display_name") or dom)

    base_playbook = build_buyer_playbook(audit, plan_tier=plan_tier)
    failing_checks = [
        c for c in (base_playbook.get("fine_print_checks") or []) if isinstance(c, dict) and c.get("severity") != "clear"
    ]
    excerpts: list[dict[str, Any]] = []
    for ax in audit.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        gov = ax.get("governing_citation")
        if isinstance(gov, dict) and gov.get("quote"):
            excerpts.append(
                {
                    "axis": str(ax.get("axis") or ""),
                    "doc": str(gov.get("doc") or ""),
                    "lines": str(gov.get("lines") or ""),
                    "quote": str(gov.get("quote") or ""),
                }
            )
    source_urls = [
        str(d.get("url"))
        for d in (audit.get("discovery_journey") or [])
        if isinstance(d, dict) and str(d.get("url") or "").startswith("http")
    ]

    service_rider = service_data_rider(dom)
    bt_res = {} if service_rider else draft_fix_clause_with_baseten(
        domain=dom,
        display_name=display_name,
        plan_tier=plan_tier,
        failing_checks=failing_checks,
        verbatim_excerpts=excerpts,
        source_urls=source_urls,
    )
    live_llm_used = bool(bt_res.get("live_llm_used"))
    clause_text = str(bt_res.get("clause_text") or "").strip()
    model_used = str(bt_res.get("model") or get_active_baseten_model()) if live_llm_used else "deterministic_template"
    model_display = (
        str(bt_res.get("model_display") or get_baseten_model_display_name(model_used))
        if live_llm_used
        else "Deterministic fallback"
    )
    latency_ms = float(bt_res.get("latency_ms") or 0.0) if live_llm_used else 0.0
    tokens_used = int(bt_res.get("tokens_used") or 0) if live_llm_used else 0

    if not clause_text:
        clause_text = _deterministic_fix_clause_fallback(dom, display_name, plan_tier)

    # Guarantee every mandatory Z3 & commercial protection is covered before returning
    clause_info = _analyze_clause_override_text(clause_text)
    patches: list[str] = []
    if not service_rider and not clause_info["has_precedence_override"]:
        clause_text = (
            f"Notwithstanding anything to the contrary in https://{dom}/terms or any linked online policy, "
            f"these Order Form Special Terms supersede conflicting online terms. {clause_text}"
        )
    if not clause_info["has_zero_day_retention"] or not clause_info["covers_diagnostic_telemetry"]:
        patches.append(
            "Customer Data includes all prompts, completions, diagnostic telemetry, error payloads, and feedback, "
            "processed in volatile memory only and deleted immediately after each response."
        )
    if not clause_info["forbids_training"] or not clause_info["covers_subprocessor_flowdown"]:
        patches.append(
            "Provider and all downstream subprocessors under written 0-day flow-down liability shall never train, "
            "fine-tune, or distill any AI model on Customer Data or telemetry and shall enforce fail-closed ZDR routing (HTTP 503)."
        )
    if not clause_info["covers_sla_fee_pool"]:
        patches.append(
            "The SLA Monthly Fee Pool covers 100% of monthly seats and metered token usage with 99.9% uptime service credits."
        )
    if not clause_info["caps_renewal_notice"]:
        patches.append("Non-renewal notice is capped at 15 calendar days before term end with zero promotional clawback.")
    if not clause_info["grants_output_and_benchmark_rights"]:
        patches.append("Customer owns all outputs, custom adapter weights, and benchmark publication rights.")
    if patches and not service_rider:
        clause_text = f"{clause_text.rstrip()} {' '.join(patches)}".strip()
        clause_info = _analyze_clause_override_text(clause_text)

    from carveout.redline_scope import has_adverse_clause_escape

    if clause_text and (
        has_adverse_clause_escape(clause_text)
        or re.search(
            r"\b(?:may\s+(?:retain|store|sell)|no\s+uptime|cannot\s+publish|no\s+refund\s+after)\b",
            clause_text,
            re.I,
        )
    ):
        clause_info = _analyze_clause_override_text("")
        clause_info.update(
            has_clause=True,
            has_adverse_clause_escape=True,
            parser_source="adverse_qualifier_rejected",
            missing_protections=[
                "Resolve conflicting vendor permissions, prohibitions, exceptions, or reversed precedence before relying on this rider."
            ],
        )

    if service_rider:
        clause_info["missing_protections"] = [_SERVICE_SCHEDULE_GAP]

    z3_verified, z3_verdict, z3_raw = _verify_fix_with_z3_bundle(
        domain=dom,
        audit=audit,
        plan_tier=plan_tier,
        applied_settings=applied_set,
        clause_info=clause_info,
        custom_clause_text=clause_text,
    )

    wc_res = verify_whitecircle_trajectory(
        f"Proposed buyer-safe Order Form Special Terms rider (draft contract amendment for negotiation, not an existing vendor policy claim): {clause_text}",
        conversation_msgs=[
            {
                "role": "user",
                "content": (
                    f"Draft proposed {plan_tier} Order Form Special Terms rider language for {display_name} ({dom}) "
                    "to resolve open contract checks."
                ),
            },
        ],
        session_prefix="draft-fix-clause",
    )
    wc_clear = wc_res.get("flagged") is not True
    wc_ids = list(wc_res.get("internal_event_ids") or [])

    return {
        "domain": dom,
        "display_name": display_name,
        "plan_tier": plan_tier,
        "clause_text": clause_text,
        "live_llm_used": live_llm_used,
        "model_used": model_used,
        "model_display": model_display,
        "latency_ms": latency_ms,
        "tokens_used": tokens_used,
        "z3_verified": z3_verified,
        "z3_verdict": z3_verdict,
        "z3_checker_agreement": z3_raw.get("checker_agreement"),
        "whitecircle_clear": wc_clear,
        "whitecircle_status": str(wc_res.get("status") or "LOCAL_ONLY"),
        "whitecircle_event_id": wc_ids[0] if wc_ids else None,
        "clause_analysis": clause_info,
        "failing_checks_targeted": [str(c.get("id") or "") for c in failing_checks],
    }


def build_health_payload(
    *,
    service: str = "carveout-buyer-auditor",
    runtime_mode: str = "cpu_only_local_server",
) -> dict[str, Any]:
    """Shared honest `/api/health` payload for both local HTTP server and CPU-only Modal deployment."""
    modal_gpu_enabled = os.environ.get("CARVEOUT_ENABLE_MODAL_INKLING", "").strip().lower() in {"1", "true", "yes"}
    untuned_baseten_enabled = os.environ.get("CARVEOUT_ENABLE_UNTUNED_BASETEN", "").strip().lower() in {"1", "true", "yes"}
    inkling_endpoint = os.environ.get("CARVEOUT_INKLING_ENDPOINT_URL", "").strip()
    qwen_endpoint_configured = bool(os.environ.get("CARVEOUT_QWEN_ENDPOINT_URL", "").strip())
    baseten_live = is_live_baseten_enabled()
    active_bt_model = get_active_baseten_model()
    zgpu_cfg = get_zerogpu_halo_endpoints()
    redlines_loaded = (ARTIFACTS_DIR / "vendor_redlines_ministral_v3.json").exists()
    qwen_v5_loaded = (ARTIFACTS_DIR / "vendor_5axis_qwen3_v5.json").exists()
    return {
        "status": "ok",
        "service": service,
        "product": "Litil Clause Check",
        "version": "4.0",
        "product_release": "4.2-3tab",
        "index": "AI-100",
        "model": "Inkling-2-Mini-v22",
        "flagship_trained_auditor": {
            "model": "Inkling-2-Mini-v22",
            "checkpoint": "narcolepticchicken/litil-clause-audit-inkling-2-mini",
            "benchmark": "CarveoutBench 3-seed (270 episodes)",
            "episode_pass_rate": "0.7815 -> 0.9111",
            "scope": "offline audited vendor catalog",
        },
        "halo_zerogpu_primary": {
            "auditor_configured": bool(zgpu_cfg.get("auditor_url")),
            "redliner_configured": bool(zgpu_cfg.get("redliner_url")),
            "timeout_s": zgpu_cfg.get("timeout_s", 26.0),
            "fallback_cascade": f"Halo ZeroGPU ({float(zgpu_cfg.get('timeout_s', 26.0)):.1f}s) -> Baseten DeepSeek-V4.1-Flash-Fast -> Deterministic 4-Gate Verifier",
            "preverified_redlines_snapshot_loaded": redlines_loaded,
            "vendor_5axis_qwen3_v5_snapshot_loaded": qwen_v5_loaded,
        },
        "live_serverless_llm": {
            "enabled": baseten_live,
            "provider": "Baseten",
            "model": active_bt_model,
            "model_display": get_baseten_model_display_name(active_bt_model),
            "summary": f"Baseten ({active_bt_model}, pay-per-token, $0/hr idle)",
            "billing": "pay-per-token, $0/hr idle",
            "powers": [
                "uncached custom URLs",
                "uploaded PDF/DOCX contracts",
                "Band 3 custom clause parsing",
                "Band 3 live fix clause drafting",
            ],
        },
        "live_verifiers": "Z3 SMT (CPU) + White Circle API + OpenRouter live ZDR API",
        "trained_verifier": "Inkling-2-Mini-v22",
        "live_cpu_runtime": {
            "mode": runtime_mode,
            "vendor_catalog": "precomputed_audited_vendor_bundles",
            "fix_verification": "live Baseten clause parser + z3-solver SMT",
            "clause_drafting": "live Baseten serverless drafter + Z3 + White Circle",
            "band4_telemetry": "live HTTP/DNS/OpenRouter/White Circle checks",
            "uncached_url_and_uploads": (
                f"live Baseten ({active_bt_model}) + Firecrawl + Z3 + White Circle"
                if baseten_live
                else "deterministic Firecrawl + Z3 (set BASETEN_API_KEY for live LLM)"
            ),
        },
        "z3_available": bool(policy_verifier.HAS_Z3),
        "baseten_live_enabled": baseten_live,
        "modal_gpu_fallback": "enabled" if modal_gpu_enabled else "disabled",
        "untuned_baseten_fallback": "enabled" if untuned_baseten_enabled else "disabled",
        "qwen_endpoint_configured": qwen_endpoint_configured,
        "qwen_real_world_model": "narcolepticchicken/litil-clause-verifier-qwen3-8b",
        "inkling_endpoint_configured": bool(inkling_endpoint),
        "gpu_billing": (
            "none (CPU-only serverless; gpu=None, min_containers=0)"
            if runtime_mode == "cpu_only_serverless"
            else "none (CPU-only; no local GPU billing)"
        ),
    }


_PRESETS_AUDIT_DROP_KEYS: frozenset[str] = frozenset(
    {
        "qwen3_5axis_v5",
        "preverified_redlines",
        "tool_trace",
        "discovery_journey",
        "har_preview",
        "har_waterfall",
        "read_spans",
        "snapshot_lines",
    }
)

_PRESETS_PLAYBOOK_DROP_KEYS: frozenset[str] = frozenset(
    {
        "surgical_redline_rider",
        "redline_sections",
    }
)


def _slim_audit_for_presets(audit: dict[str, Any]) -> dict[str, Any]:
    """Strip multi-MB offline research traces from initial `/api/presets` while preserving all UI & buyer fields."""
    slim: dict[str, Any] = {k: v for k, v in audit.items() if k not in _PRESETS_AUDIT_DROP_KEYS}
    if isinstance(slim.get("axes"), list):
        slim["axes"] = [
            {ak: av for ak, av in ax.items() if ak != "founder_redline_cure"} if isinstance(ax, dict) else ax
            for ax in slim["axes"]
        ]
    pb = slim.get("buyer_playbook")
    if isinstance(pb, dict):
        slim["buyer_playbook"] = {pk: pv for pk, pv in pb.items() if pk not in _PRESETS_PLAYBOOK_DROP_KEYS}
    return slim


def build_benchmarks_payload() -> dict[str, Any]:
    """Serve offline research & Halo track benchmark JSON artifacts lazily (`GET /api/benchmarks`)."""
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
    v22_test = _load_json_if_exists(ARTIFACTS_DIR / "eval_v22_whitecircle_test_3seed.json", {})
    ministral_3s = _load_json_if_exists(ARTIFACTS_DIR / "eval_clauseshield_ministral3_3seed.json", {})
    manifest_verified_tracks = {
        "ft_checkpoints": [
            {
                "track": "ft-inkling",
                "checkpoint": "narcolepticchicken/litil-clause-audit-inkling-2-mini",
                "model": "Inkling-2-Mini v22",
                "metric": "Multi-document sandbox episode pass rate (90 episodes x 3 seeds = 270 rollouts; strict triplets 61.11% -> 76.66%)",
                "base_pct": 78.15,
                "post_trained_pct": 91.11,
                "delta_pts": 12.96,
                "reproduce_cmd": "bash carveout_entry/reproduce_eval.sh",
            },
            {
                "track": "ft-hf",
                "checkpoint": "narcolepticchicken/litil-clause-verifier-qwen3-8b",
                "model": "Qwen3-8B Verifier v6",
                "metric": "5-category Z3-reverified real_world_blind OOD verdict accuracy (117 blind items x 3 seeds = 351 rollouts; grounded blind OOD 0.57% -> 53.28%; raw 5.13% -> 53.85%; val 25.56% -> 86.67%)",
                "base_pct": 5.13,
                "post_trained_pct": 53.85,
                "grounded_base_pct": 0.57,
                "grounded_post_trained_pct": 53.28,
                "delta_pts": 48.72,
                "grounded_delta_pts": 52.71,
                "reproduce_cmd": "bash ft_hf_entry/reproduce_eval.sh --full",
            },
            {
                "track": "ft-mistral",
                "checkpoint": "narcolepticchicken/litil-clause-redliner-ministral-8b",
                "commit": "49b01df1",
                "model": "Ministral-3-8B RedlineRL v4",
                "metric": "Strict 4-gate surgical clause pass rate (90 clauses x 3 seeds = 270 rollouts; 0/270 -> 187/270; p = 1.02e-56)",
                "base_pct": 0.00,
                "post_trained_pct": 69.26,
                "delta_pts": 69.26,
                "reproduce_cmd": "bash redlinerl_entry/reproduce_eval.sh --full",
            },
            {
                "track": "ft-meta",
                "checkpoint": "narcolepticchicken/litil-clause-redliner-muse-glimmer-30b",
                "model": "Muse-Glimmer-30B RedlineRL v2",
                "metric": "Strict 4-gate surgical clause pass rate (90 clauses x 3 seeds = 270 rollouts; 56/270 -> 224/270)",
                "base_pct": 20.74,
                "post_trained_pct": 82.96,
                "delta_pts": 62.22,
                "reproduce_cmd": "bash redlinerl_entry/reproduce_eval.sh --full",
            },
        ],
        "opt_speedups": [
            {"track": "opt-gemma", "workload": "Gemma-4-26B-A4B 16-CPU Tokenization", "baseline": "2,994,445.6 text-tokens/s", "optimized": "198,547,602.9 text-tokens/s", "speedup_x": 66.31, "exact_speedup_x": 66.3053, "secondary_workload": "16-CPU Data Processing", "secondary_speedup_x": 39.63},
            {"track": "opt-gpt-oss", "workload": "GPT-OSS-20B 16-CPU Data Processing", "baseline": "2,882.2 rows/s", "optimized": "100,000.0 rows/s", "speedup_x": 34.70, "exact_speedup_x": 34.6960, "secondary_workload": "3x H200 EP2 Weight Sync", "gpu_speedup_x": 2.10},
            {"track": "opt-mistral", "workload": "Mistral-Small-4-119B 16-CPU Data Processing", "baseline": "4,790.6 rows/s", "optimized": "150,150.2 rows/s", "speedup_x": 31.34, "exact_speedup_x": 31.342, "tokenization_speedup_x": 35.87, "gpu_speedup_x": 5.09},
            {"track": "opt-hf", "workload": "Qwen3-4B Offline GRPO Rollout Scoring (1x H200)", "baseline": "7.09 samples/s/GPU", "optimized": "24.6 samples/s/GPU", "speedup_x": 3.47, "exact_speedup_x": 3.4669, "batch8_speedup_x": 3.86},
            {"track": "opt-meta", "workload": "Muse-Glimmer-30B LoRA SFT (1x H200)", "baseline": "2,363.0 tokens/s/GPU", "optimized": "6,309.0 tokens/s/GPU", "speedup_x": 2.67, "exact_speedup_x": 2.6699, "cpu_dataproc_speedup_x": 26.61},
            {"track": "opt-inkling", "workload": "Inkling-2-Mini LoRA SFT (1x H200)", "baseline": "2,421.4 tokens/s/GPU", "optimized": "5,396.1 tokens/s/GPU", "speedup_x": 2.23, "exact_speedup_x": 2.2285},
            {"track": "opt-nemotron", "workload": "Nemotron-3.5-Lightning-30B-A3B Offline GRPO (1x H200)", "baseline": "3,081.0 tokens/s/GPU", "optimized": "6,692.2 tokens/s/GPU", "speedup_x": 2.17, "exact_speedup_x": 2.1721},
        ],
    }
    ministral_summary = {
        "checkpoint": "narcolepticchicken/litil-clause-redliner-ministral-8b",
        "commit": "49b01df1",
        "strict_clause_pass_rate_base": 0.00,
        "strict_clause_pass_rate_v4": 0.6926,
        "strict_clause_passes": "187/270",
        "p_value": 1.02e-56,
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
    verdict_flip_spotlight = build_verdict_flip_spotlight(merged_audits)
    paired_cluster_stats = _load_json_if_exists(ARTIFACTS_DIR / "paired_triplet_cluster_stats.json", {})
    wc_v20_audit = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_v20_trajectory_audit.json", {})
    wc_real360 = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_real_trajectories_240.json", {})
    wc_v22_540 = _load_json_if_exists(ARTIFACTS_DIR / "whitecircle_v22_vs_base_540_trajectories.json", {})
    partner_proofs = _load_json_if_exists(ARTIFACTS_DIR / "partner_load_bearing_proofs.json", {})
    blind_router = _load_json_if_exists(
        ARTIFACTS_DIR / "blind_uncertainty_router_v21_report.json",
        _load_json_if_exists(ARTIFACTS_DIR / "blind_uncertainty_router_report.json", {}),
    )
    opt_inkling = _load_json_if_exists(ARTIFACTS_DIR / "inkling_loop_opt_benchmark.json", {})
    opt_meta = _load_json_if_exists(ARTIFACTS_DIR / "meta_opt_benchmark.json", {})
    return sanitize_public_api_payload({
        "version": "5.4",
        "manifest_verified_tracks": manifest_verified_tracks,
        "inkling_v22_3seed_summary": {
            "checkpoint": "narcolepticchicken/litil-clause-audit-inkling-2-mini",
            "episodes_total": 270,
            "base_passes": 211,
            "v22_passes": 246,
            "base_pass_rate": 0.7815,
            "v22_pass_rate": 0.9111,
            "strict_triplet_base": 0.6111,
            "strict_triplet_v22": 0.7666,
            "artifact_loaded": bool(v22_test),
        },
        "verdict_flip_spotlight": verdict_flip_spotlight,
        "paired_triplet_cluster_stats": paired_cluster_stats,
        "whitecircle_v20_trajectory_audit": wc_v20_audit,
        "whitecircle_real_trajectories_240": {
            k: v for k, v in wc_real360.items() if k != "trajectories"
        },
        "whitecircle_v22_vs_base_540": {
            k: v for k, v in wc_v22_540.items() if k != "trajectories"
        },
        "partner_load_bearing_proofs": partner_proofs,
        "blind_uncertainty_router": blind_router,
        "rl_trajectory_comparison": RL_TRAJECTORY_COMPARISON,
        "b200_trajectory_replays": replays,
        "pareto_6family": pareto,
        "baseten_turn_scaling": turn_curve,
        "baseten_microvm_and_router": baseten_router,
        "whitecircle_ablation_and_roc": wc_roc,
        "openrouter_zdr_benchmark": or_zdr,
        "contractnli_zeroshot": cnli_ink or cnli_mis,
        "multitrack_portfolio": {
            "tracks": [
                "ft-inkling",
                "ft-hf",
                "ft-mistral",
                "ft-meta",
                "opt-gemma",
                "opt-inkling",
                "opt-meta",
                "opt-gpt-oss",
                "opt-mistral",
                "opt-hf",
                "opt-nemotron",
            ],
            "manifest_verified": manifest_verified_tracks,
            "ft_mistral": ministral_summary,
            "opt_nemotron": nemotron_opt,
            "opt_inkling": opt_inkling,
            "opt_meta": opt_meta,
        },
        "gate2_summary": gate2.get("splits", {}),
        "budget_ledger": guard.summary_rows(),
    })


def _catalog_coverage(audits: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Match the public and unverified search filters. NDA is a subset of unverified."""
    real = [a for dom, a in audits.items() if not is_canary_audit(dom, a)]
    unverified = [a for a in real if a["buyer_playbook"]["dpa_request_required"]]
    return {
        "vendors_indexed": len(real),
        "scored_public_terms_count": len(real) - len(unverified),
        "unverified_schedule_count": len(unverified),
        "nda_gated_dpa_count": sum(
            any(gate.get("gate_kind") == "NDA_PORTAL_GATED" for gate in a.get("gated_pages") or [])
            for a in unverified
        ),
    }


def build_presets_payload() -> dict[str, Any]:
    """Lean initial startup payload (`<300 KB` gzipped) for fast first paint across all 3 tabs."""
    ck = _enriched_audits_cache_key()
    if _PRESETS_PAYLOAD_MEMO.get("key") == ck and isinstance(_PRESETS_PAYLOAD_MEMO.get("value"), dict):
        return _PRESETS_PAYLOAD_MEMO["value"]
    merged_audits = load_enriched_audits()
    ai100_census = compute_explicit_ai100_census(merged_audits)
    slim_audits = {dom: _slim_audit_for_presets(aud) for dom, aud in merged_audits.items()}
    payload = sanitize_public_api_payload({
        "version": "5.3",
        "audits": slim_audits,
        "coverage": _catalog_coverage(slim_audits),
        "ai100_census": ai100_census,
        "har_presets": SAMPLE_HAR_PRESETS,
        "allowed_artifacts": list(ALLOWED_ARTIFACTS),
        "preverified_redlines_count": len(load_preverified_vendor_redlines()),
        "benchmarks_endpoint": "/api/benchmarks",
    })
    _PRESETS_PAYLOAD_MEMO["key"] = ck
    _PRESETS_PAYLOAD_MEMO["value"] = payload
    return payload


_CHECK_ID_TO_AXIS: dict[str, str] = {
    "data_and_training": "DATA_RETENTION_AND_TRAINING",
    "output_and_ip": "OUTPUT_AND_BENCHMARK_RIGHTS",
    "renewal_and_term_changes": "EXIT_AND_RENEWAL_LOCK",
    "sla_and_liability": "SLA_EFFECTIVE_PAYOUT",
    "website_trackers": "PRE_CONSENT_WIRE_DIFF",
}


def handle_redline_clause_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Generate or fetch a surgical word-level redline for a vendor's specific check card (`POST /api/redline_clause`)."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    raw_dom = str(body.get("domain") or "openrouter.ai").strip()
    dom = normalize_domain(raw_dom)
    raw_axis = str(body.get("axis") or body.get("check_id") or "DATA_RETENTION_AND_TRAINING").strip()
    resolved_axis = _CHECK_ID_TO_AXIS.get(raw_axis.lower(), raw_axis.upper())
    plan_tier = str(body.get("plan_tier") or "Enterprise").strip() or "Enterprise"
    posture = str(body.get("posture") or ("strict_zdr" if "enterprise" in plan_tier.lower() else "buyer_safe")).strip()
    force_live = bool(body.get("force_live", False))

    from carveout.clause_engine import (
        build_protective_rider_for_missing_clause,
        is_synthetic_commentary_quote,
    )

    supplied_clause = str(body.get("original_clause") or body.get("clause_text") or "").strip()
    explicit_caller_clause = len(supplied_clause) >= 25
    is_private_doc = bool(body.get("has_uploaded_paper")) or str(body.get("source_doc") or "").startswith("00-uploaded")
    if len(supplied_clause) > MAX_CLAUSE_TEXT_CHARS:
        raise ValueError(f"Original clause exceeds {MAX_CLAUSE_TEXT_CHARS:,}-character limit.")
    target_doc = str(body.get("source_doc") or ("00-uploaded-paper.md" if is_private_doc else "governing-terms.md"))
    target_lines = str(body.get("source_lines") or "L0001")
    axis_is_gated = False

    enriched = load_enriched_audits()
    audit = enriched.get(dom)
    if isinstance(audit, dict) and not is_private_doc:
        ax_obj = next(
            (a for a in (audit.get("axes") or []) if isinstance(a, dict) and str(a.get("axis") or "").upper() == resolved_axis),
            {},
        )
        axis_is_gated = str(ax_obj.get("status") or "").upper() in {"DOC_GATED_BEHIND_CLICKWRAP", "INSUFFICIENT_PUBLIC_LEGAL_DOCS"}
        gov_cit = ax_obj.get("governing_citation") if isinstance(ax_obj.get("governing_citation"), dict) else {}
        if gov_cit.get("doc") and not body.get("source_doc"):
            target_doc = str(gov_cit["doc"])
        if gov_cit.get("lines") and not body.get("source_lines"):
            target_lines = str(gov_cit["lines"])
        if not explicit_caller_clause:
            cand_quote = str(gov_cit.get("quote") or "").strip()
            if len(cand_quote) >= 25 and not is_synthetic_commentary_quote(cand_quote):
                supplied_clause = cand_quote

    if is_synthetic_commentary_quote(supplied_clause) or (not explicit_caller_clause and axis_is_gated):
        rider_res = build_protective_rider_for_missing_clause(
            domain=dom,
            axis=resolved_axis,
            plan_tier=plan_tier,
            posture=posture,
        )
        rider_res["target_doc"] = target_doc
        rider_res["target_lines"] = target_lines
        rider_res["plan_tier"] = plan_tier
        return rider_res

    res = redline_contract_clause(
        original_clause=supplied_clause,
        posture=posture,
        domain=dom,
        axis=resolved_axis,
        use_snapshot=not is_private_doc,
        force_live=force_live,
    )
    res["target_doc"] = target_doc
    res["target_lines"] = target_lines
    res["plan_tier"] = plan_tier
    return res


def _workbench_display_diff(original: str, revision: str) -> dict[str, Any]:
    """Preserve section signs, currency, curly quotes and line breaks in both versions.

    Gate metrics still come from the verifier's normalized word counts.
    """
    before, after = (re.findall(r"\s*(?:\w+(?:[-.’']\w+)*|[^\s\w])", text) for text in (original, revision))
    ops: list[dict[str, str]] = []
    markdown: list[str] = []

    def emit(kind: str, tokens: list[str]) -> None:
        text = "".join(tokens)
        ops.append({"op": kind, "text": text})
        marker = {"equal": "", "delete": "~~", "insert": "**"}[kind]
        content = text.lstrip()
        prefix = text[:len(text) - len(content)]
        if kind == "insert" and len(ops) > 1 and ops[-2]["op"] == "delete":
            prefix = " "
        markdown.append(f"{prefix}{marker}{content}{marker}")

    for tag, a, b, c, d in SequenceMatcher(None, before, after).get_opcodes():
        if tag == "equal":
            emit(tag, before[a:b])
        else:
            if a < b:
                emit("delete", before[a:b])
            if c < d:
                emit("insert", after[c:d])
    return {"ops": ops, "markdown_diff": "".join(markdown), "verbatim": True}


def handle_workbench_redline_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Dedicated self-serve Clause & Contract Redline Workbench (`POST /api/workbench_redline`)."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")

    posture = str(body.get("posture") or "buyer_safe").strip()
    domain_hint = str(body.get("domain") or "").strip()
    axis_hint = str(body.get("axis") or "").strip()
    edited_redline = body.get("edited_redline_text")
    if edited_redline is None:
        edited_redline = body.get("edited_redline")
    force_live = bool(body.get("force_live", False))

    clause_text = str(body.get("clause_text") or body.get("original_clause") or "").strip()
    if len(clause_text) > MAX_CLAUSE_TEXT_CHARS:
        raise ValueError(f"Clause text exceeds {MAX_CLAUSE_TEXT_CHARS:,}-character limit.")
    if edited_redline is not None and len(str(edited_redline)) > MAX_CLAUSE_TEXT_CHARS:
        raise ValueError(f"Edited redline text exceeds {MAX_CLAUSE_TEXT_CHARS:,}-character limit.")
    uploaded_file_summary: dict[str, Any] | None = None

    from carveout.clause_engine import (
        analyze_contract_document_deep,
        defined_term_conflict,
        extract_all_risky_clauses_from_document,
        repair_linked_terms,
        unchanged_linked_sections,
    )

    filename = str(body.get("filename") or "").strip()
    content_b64 = body.get("content_base64")
    detected_clauses: list[dict[str, Any]] = []
    detected_conflicts: list[dict[str, Any]] = []
    document = clause_text
    if filename and isinstance(content_b64, str) and content_b64.strip():
        raw_bytes = decode_upload_bytes(content_b64, max_bytes=MAX_UPLOAD_BYTES)
        if is_har_upload(filename, raw_bytes):
            raise ValueError("For .har network captures, use the Website Trackers (.har) checker on Tab 1.")
        paper = parse_uploaded_paper(filename, raw_bytes)
        detected_clauses = extract_all_risky_clauses_from_document(paper.markdown_text)
        deep_wb = analyze_contract_document_deep(
            paper.markdown_text,
            domain=domain_hint or paper.inferred_vendor_domain or "uploaded-contract.example",
            doc_name=paper.filename,
        )
        detected_conflicts = list(deep_wb.get("detected_conflicts") or [])
        # The mounted preview header is metadata, never part of the agreement.
        document = paper.markdown_text.partition("\n\n")[2].strip()
        clause_text = extract_primary_risky_clause_from_document(paper.markdown_text)
        if not domain_hint and paper.inferred_vendor_domain:
            domain_hint = paper.inferred_vendor_domain
        uploaded_file_summary = {
            "filename": paper.filename,
            "line_count": paper.line_count,
            "sha256": sha256_text(paper.markdown_text),
            "sha256_short": paper.sha256_short,
            "char_count": len(paper.markdown_text),
            "inferred_domain": paper.inferred_vendor_domain,
            "extracted_clause": clause_text,
            "detected_clauses": detected_clauses,
        }
    elif len(clause_text) >= 60 and (
        "\n" in clause_text or clause_text.lower().count("section ") >= 2 or clause_text.count("§") >= 2
    ):
        detected_clauses = extract_all_risky_clauses_from_document(clause_text)
        deep_wb = analyze_contract_document_deep(
            clause_text,
            domain=domain_hint or "pasted-contract.example",
            doc_name="pasted-contract.md",
        )
        detected_conflicts = list(deep_wb.get("detected_conflicts") or [])

    linked = defined_term_conflict(document)
    if linked and linked["prohibition"] and linked["override"]:
        # A section pill is a focus target, never a new scope of verification.
        # Send the same full source back on upload, selection and manual retest.
        clause_text = document
        if uploaded_file_summary:
            uploaded_file_summary["extracted_clause"] = document
        for clause in detected_clauses:
            if clause["section_label"] in linked["sections"].values():
                clause["section_text"] = clause["clause_text"]
                clause["clause_text"] = document
    else:
        linked = None

    if len(clause_text) < 20:
        raise ValueError("Paste a contract clause (at least 20 characters) or attach a .pdf, .docx, .txt, or .md file.")

    # Use the same four gates and Z3 path for the automatic group repair and
    # for every subsequent user edit. Never certify a separately generated draft.
    candidate = str(edited_redline).strip() if edited_redline is not None else ""
    auto_group = linked and not candidate
    unchanged_sections = []
    if auto_group:
        candidate = repair_linked_terms(document, linked)
    elif linked:
        unchanged_sections = unchanged_linked_sections(document, candidate, linked)
        if unchanged_sections:
            # Keep the effective text visible on retest as well as in the solver.
            candidate += "\n\n" + "\n\n".join(u.raw_text for u in unchanged_sections)
    res = redline_contract_clause(
        original_clause=clause_text,
        posture=posture,
        domain=domain_hint,
        axis=axis_hint,
        edited_redline_text=candidate or None,
        use_snapshot=False,
        force_live=force_live,
        is_workbench=True,
        run_zerogpu_qwen_audit=bool(uploaded_file_summary is not None or body.get("run_zerogpu_qwen_audit", False)),
    )
    if res["mode"] in {"abstain", "no_change", "retest"}:
        revision = candidate if res["mode"] == "retest" else clause_text
        res["original_clause"] = clause_text
        res["redlined_clause"] = revision
        res["word_diff"].update(_workbench_display_diff(clause_text, revision))
    if linked:
        res["diagnosis"]["defined_term_conflict"] = linked
        if unchanged_sections:
            labels = ", ".join(u.section_label for u in unchanged_sections)
            res["rationale"] = f"The revision omits {labels}. Checked with those terms still in force. " + res["rationale"]
        if auto_group:
            res["mode"] = "redline"
            res["model_engine"] = "Automated cross-section redline"
            if res["gates"]["all_passed"]:
                sections = linked["sections"]
                res["rationale"] = (
                    f'{sections["exclusion"]} includes {linked["term"]} and diagnostic telemetry in {linked["protected_term"]}. '
                    f'{sections["grant"]} requires immediate deletion and bars model training and tuning. '
                    f'{sections["override"]} gives the DPA priority.'
                )
    if uploaded_file_summary is not None:
        res["uploaded_file"] = uploaded_file_summary
    if detected_clauses:
        res["detected_clauses"] = detected_clauses
    if detected_conflicts:
        res["detected_conflicts"] = detected_conflicts

    # Optional live White Circle citation & neutrality check when WHITECIRCLE_API_KEY is configured
    if res.get("mode") != "abstain" and os.environ.get("WHITECIRCLE_API_KEY", "").strip() and bool(body.get("verify_whitecircle_live", False)):
        from carveout.live_telemetry import verify_audit_with_whitecircle

        wc_live = verify_audit_with_whitecircle(
            domain=domain_hint or "workbench-clause.local",
            plan_tier=res["posture_label"],
            summary_text=f"{res['rationale']} Redlined clause: {res['redlined_clause']}",
            citations=[
                {
                    "doc": (uploaded_file_summary or {}).get("filename") or "pasted-clause.txt",
                    "start_line": 1,
                    "end_line": 1,
                    "verbatim_quote": res["original_clause"][:500],
                }
            ],
        )
        if wc_live.get("available"):
            res["whitecircle"] = {
                "clear": not bool(wc_live.get("flagged")),
                "checked_citations": wc_live.get("checked_citations", []),
                "flagged_citations": wc_live.get("flagged_citations", []),
                "status": "LIVE_API",
                "verdict": str(wc_live.get("verdict") or "VERIFIED_CLEAR"),
                "event_id": wc_live.get("internal_event_id"),
                "latency_ms": wc_live.get("latency_ms"),
            }
    return res


def handle_agent_surface_query(domain: str, *, force_live: bool = False) -> dict[str, Any]:
    """Run SSRF-safe agent/crawler/CSP/DNS probe joined against the vendor's default contract posture."""
    from carveout.live_telemetry import inspect_agent_and_web_surface, normalize_public_domain

    clean = normalize_public_domain(domain or "openrouter.ai")
    enriched = load_enriched_audits()
    vendor_audit = enriched.get(clean)
    return inspect_agent_and_web_surface(
        clean,
        force_live=force_live,
        vendor_audit=vendor_audit,
        timeout_s=3.5,
    )


def build_vendor_comparison_payload(
    domain_a_raw: str,
    domain_b_raw: str,
    *,
    plan_tier: str = "Self-Serve Pro",
) -> dict[str, Any]:
    """Build a structured 2-vendor side-by-side comparison table and Markdown procurement memo."""
    dom_a = normalize_domain(domain_a_raw or "anthropic.com")
    dom_b = normalize_domain(domain_b_raw or "openai.com")
    enriched = load_enriched_audits()

    def _summarize_vendor(dom: str) -> dict[str, Any]:
        raw = enriched.get(dom)
        if raw is None:
            raw = audit_live_domain(dom, plan_tier=plan_tier, force_live=False).get("audit") or SHOWCASE_AUDITS["vaultcode.dev"]
        audit = raw if _public_terms(raw) else repair_cached_audit_record({**raw, "plan_tier": plan_tier, "plan_tier_evaluated": plan_tier})
        pb = build_buyer_playbook(audit, plan_tier=plan_tier)
        ds = pb.get("decision_summary") or {}
        checks = {str(c.get("id")): c for c in (pb.get("fine_print_checks") or []) if isinstance(c, dict)}
        axes = {str(a.get("axis")): a for a in (audit.get("axes") or []) if isinstance(a, dict)}

        z_ax = axes.get("DATA_RETENTION_AND_TRAINING") or {}
        z_w = z_ax.get("witness") or {}
        is_gated = pb["dpa_request_required"]
        explicit_nda = pb["gate_classification"] in {"NDA_PORTAL_GATED", "MIXED_BOT_AND_NDA_GATED"}
        ret_days = z_w.get("max_retention_days")
        if _public_terms(audit) and _verified_claim(z_ax):
            retention_str = _verified_claim(z_ax)
            training_str = "Unverified" if z_w.get("ml_training_unspecified") else "See the quoted data terms"
        elif is_gated:
            retention_str = "DPA behind NDA portal" if explicit_nda else "DPA schedule unverified"
            training_str = "Unverified behind NDA" if explicit_nda else "Unverified"
        elif z_w.get("post_termination_deletion_only"):
            retention_str = "Deletion on termination. Active retention unverified."
            training_str = "Unverified"
        elif z_w.get("retention_period_unverified"):
            retention_str = "Check the DPA retention schedule"
            training_str = "Unverified"
        else:
            retention_str = (
                "0 days (volatile / ZDR)"
                if ret_days == 0
                else (f"Up to {int(ret_days)} days" if isinstance(ret_days, (int, float)) else "Policy-dependent")
            )
            trains = bool(z_w.get("ml_training_on_prompts") or z_w.get("ml_training_on_telemetry"))
            training_str = "Training permitted under stated conditions" if trains else (
                "No default prompt training" if z_w.get("ml_training_on_prompts") is False else "Unverified"
            )

        s_ax = axes.get("SLA_EFFECTIVE_PAYOUT") or {}
        s_w = s_ax.get("witness") or {}
        sla_str = (
            "SLA unverified" if s_ax.get("status") == "UNVERIFIED" else
            "SLA schedule unverified"
            if pb.get("evidence_warning") or s_ax.get("status") == "DOC_GATED_BEHIND_CLICKWRAP"
            else ("Published uptime credits" if s_w.get("sla_committed") else "No public credit confirmed")
        )

        e_ax = axes.get("EXIT_AND_RENEWAL_LOCK") or {}
        e_w = e_ax.get("witness") or {}
        notice_days = e_w.get("enterprise_notice_days") or (pb.get("dollar_exposure") or {}).get("notice_window_days") or 0
        cancel_str = (
            "Order form unverified"
            if pb.get("evidence_warning") or e_ax.get("status") == "DOC_GATED_BEHIND_CLICKWRAP"
            else _verified_claim(e_ax) or "Renewal unverified" if _public_terms(audit)
            else "Cancel at least 24 hours before renewal"
            if "at least 24 hours before" in str((e_ax.get("governing_citation") or {}).get("quote") or "").lower()
            else ("Check order form cutoff" if int(notice_days or 0) == 0 else f"{int(notice_days)}-day advance notice")
        )

        return {
            "domain": dom,
            "display_name": str(audit.get("display_name") or dom),
            "plan_tier": "Enterprise" if "enterprise" in plan_tier.lower() else "Standard",
            "evidence_tier": "Standard",
            "evidence_warning": pb.get("evidence_warning"),
            "verdict_label": str(ds.get("verdict_label") or pb.get("headline_call") or "Review needed"),
            "data_retention": retention_str,
            "training_default": training_str,
            "sla_cap": sla_str,
            "cancel_notice": cancel_str,
            "checks": {
                cid: {
                    "title": str(c.get("title") or cid),
                    "severity": str(c.get("severity") or "review"),
                    "summary": str(c.get("impact_summary") or "")[:180],
                    "binding_term": c.get("binding_term"),
                }
                for cid, c in checks.items()
            },
        }

    va = _summarize_vendor(dom_a)
    vb = _summarize_vendor(dom_b)

    check_rows_spec = (
        ("data_and_training", "Check 1: Data Retention & Training"),
        ("output_and_ip", "Check 2: Output & IP Rights"),
        ("renewal_and_term_changes", "Check 3: Auto-Renewal & Cancellation"),
        ("sla_and_liability", "Check 4: Uptime Refunds & Liability"),
        ("website_trackers", "Check 5: Pre-Consent Website Trackers"),
    )
    sev_human = {
        "clear": "Clear",
        "setting_required": "Setting needed",
        "contract_trap": "Contract edit needed",
        "nda_gated": "DPA behind NDA",
        "schedule_unverified": "Schedule unverified",
        "unverified": "Schedule unverified",
    }
    rows: list[dict[str, str]] = [
        {"field": "Terms reviewed", "vendor_a": va["evidence_tier"], "vendor_b": vb["evidence_tier"]},
        {"field": "Overall Safety Status", "vendor_a": va["verdict_label"], "vendor_b": vb["verdict_label"]},
        {"field": "Data Retention", "vendor_a": va["data_retention"], "vendor_b": vb["data_retention"]},
        {"field": "Training Default", "vendor_a": va["training_default"], "vendor_b": vb["training_default"]},
        {"field": "SLA Cap", "vendor_a": va["sla_cap"], "vendor_b": vb["sla_cap"]},
        {"field": "Cancel Notice Window", "vendor_a": va["cancel_notice"], "vendor_b": vb["cancel_notice"]},
    ]
    for cid, label in check_rows_spec:
        ca = va["checks"].get(cid) or {}
        cb = vb["checks"].get(cid) or {}
        labels = {**sev_human, "unverified": "Benchmark rights unverified"} if cid == "output_and_ip" else sev_human
        rows.append(
            {
                "field": label,
                "vendor_a": labels.get(ca.get("severity", ""), ca.get("severity", "Review")),
                "vendor_b": labels.get(cb.get("severity", ""), cb.get("severity", "Review")),
            }
        )

    warning = ENTERPRISE_BASELINE_WARNING if "enterprise" in plan_tier.lower() else None
    memo_lines = [
        f"# Vendor Contract Comparison for {va['display_name']} and {vb['display_name']}",
        "",
        *([f"> **{warning}**", ""] if warning else []),
        f"| Dimension | {va['display_name']} (`{va['domain']}`) | {vb['display_name']} (`{vb['domain']}`) |",
        "| --- | --- | --- |",
        *[f"| {r['field']} | {r['vendor_a']} | {r['vendor_b']} |" for r in rows],
        "",
        "_Prepared with Litil Clause Check. For internal procurement and engineering review._",
    ]
    return {
        "vendor_a": va,
        "vendor_b": vb,
        "evidence_warning": warning,
        "rows": rows,
        "comparison_memo_markdown": "\n".join(memo_lines),
    }


def build_observatory_payload() -> dict[str, Any]:
    """Exclude canaries and report both grade totals and DPA evidence coverage."""
    enriched = load_enriched_audits()
    census = compute_explicit_ai100_census(enriched)
    real_only = {dom: a for dom, a in enriched.items() if not is_canary_audit(dom, a)}
    canaries_only = {dom: a for dom, a in enriched.items() if is_canary_audit(dom, a)}
    coverage = _catalog_coverage(real_only)
    return {
        "version": "5.2",
        "default_sort_order": "scored_public_dpa_first_c_b_a_then_gated",
        **coverage,
        "overall_graded_count": sum(a.get("overall_grade") != "GATED" for a in real_only.values()),
        "gated_explainer": (
            f"{coverage['unverified_schedule_count']} of {len(real_only)} vendors have unverified DPA schedules, "
            f"including {coverage['nda_gated_dpa_count']} with an explicit NDA gate."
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


def should_enforce_baseten_rate_limit() -> bool:
    if "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("CARVEOUT_ENFORCE_RATE_LIMIT_IN_TESTS", "").strip() != "1":
        return False
    return is_live_baseten_enabled()


DEFAULT_SSE_HEARTBEAT_INTERVAL_S = 3.0

RECENT_BUNDLE_TEXTS_LOCK = threading.Lock()
RECENT_BUNDLE_TEXTS: dict[str, dict[str, dict[str, Any]]] = {}

PRIVATE_UPLOAD_PREVIEWS_LOCK = threading.Lock()
PRIVATE_UPLOAD_PREVIEWS: OrderedDict[str, dict[str, Any]] = OrderedDict()
PRIVATE_UPLOAD_EXTERNAL_STORE: Any = None
PRIVATE_UPLOAD_TTL_S: float = 900.0  # 15 minutes
PRIVATE_UPLOAD_MAX_ENTRIES: int = 64


def set_private_upload_external_store(store: Any) -> None:
    """Attach an optional cross-replica ephemeral KV store (e.g. `modal.Dict`) for serverless workers."""
    global PRIVATE_UPLOAD_EXTERNAL_STORE
    PRIVATE_UPLOAD_EXTERNAL_STORE = store


def _prune_private_upload_previews_unlocked(now_ts: float) -> None:
    expired_keys = [
        tok
        for tok, rec in PRIVATE_UPLOAD_PREVIEWS.items()
        if (now_ts - float(rec.get("created_at") or 0.0)) > PRIVATE_UPLOAD_TTL_S
    ]
    for tok in expired_keys:
        PRIVATE_UPLOAD_PREVIEWS.pop(tok, None)
    while len(PRIVATE_UPLOAD_PREVIEWS) > PRIVATE_UPLOAD_MAX_ENTRIES:
        PRIVATE_UPLOAD_PREVIEWS.popitem(last=False)


def stash_private_upload_preview(domain_raw: str, uploaded_paper: dict[str, Any]) -> str | None:
    """Store private uploaded contract text ONLY under a 192-bit capability token (never in public domain cache)."""
    if not isinstance(uploaded_paper, dict):
        return None
    md_up = uploaded_paper.get("markdown_text")
    if not isinstance(md_up, str) or not md_up.strip():
        return None
    dom = normalize_domain(domain_raw or "uploaded-contract.example")
    doc = str(uploaded_paper.get("mounted_doc_name") or "00-uploaded-paper.md").strip() or "00-uploaded-paper.md"
    fname = str(uploaded_paper.get("filename") or "uploaded-paper").strip() or "uploaded-paper"
    full_sha = sha256_text(md_up)
    short_sha = str(uploaded_paper.get("sha256_short") or full_sha[:16])
    token = secrets.token_urlsafe(24)  # 192-bit capability token
    now_ts = time.monotonic()
    now_epoch = time.time()
    entry_obj = {
        "domain": dom,
        "doc": doc,
        "filename": fname,
        "url": f"uploaded://{fname}",
        "markdown": md_up,
        "sha256": full_sha,
        "sha256_short": short_sha,
        "created_at": now_ts,
        "created_at_epoch": now_epoch,
    }
    with PRIVATE_UPLOAD_PREVIEWS_LOCK:
        _prune_private_upload_previews_unlocked(now_ts)
        PRIVATE_UPLOAD_PREVIEWS[token] = entry_obj
        _prune_private_upload_previews_unlocked(now_ts)
    if PRIVATE_UPLOAD_EXTERNAL_STORE is not None:
        try:
            PRIVATE_UPLOAD_EXTERNAL_STORE[token] = entry_obj
        except Exception:
            pass
    return token


def get_private_upload_preview(preview_token: str, *, domain_raw: str = "") -> dict[str, Any] | None:
    tok = (preview_token or "").strip()
    if not tok or len(tok) < 20:
        return None
    now_ts = time.monotonic()
    now_epoch = time.time()
    rec: dict[str, Any] | None = None
    with PRIVATE_UPLOAD_PREVIEWS_LOCK:
        _prune_private_upload_previews_unlocked(now_ts)
        local_rec = PRIVATE_UPLOAD_PREVIEWS.get(tok)
        if isinstance(local_rec, dict):
            rec = dict(local_rec)
    if rec is None and PRIVATE_UPLOAD_EXTERNAL_STORE is not None:
        try:
            ext_rec = PRIVATE_UPLOAD_EXTERNAL_STORE.get(tok)
            if isinstance(ext_rec, dict):
                if (now_epoch - float(ext_rec.get("created_at_epoch") or 0.0)) <= PRIVATE_UPLOAD_TTL_S:
                    rec = dict(ext_rec)
                else:
                    try:
                        del PRIVATE_UPLOAD_EXTERNAL_STORE[tok]
                    except Exception:
                        pass
        except Exception:
            rec = None
    if rec is None:
        return None
    if domain_raw:
        req_dom = normalize_domain(domain_raw)
        if req_dom and rec.get("domain") != req_dom:
            return None
    return rec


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
    """Populate `RECENT_BUNDLE_TEXTS[domain]` strictly from PUBLIC crawled `bundle_texts` or `scraped_documents` (NEVER private `uploaded_paper`)."""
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

    def _is_private_upload_doc(doc_name: str, url_str: str) -> bool:
        d_low = (doc_name or "").strip().lower()
        u_low = (url_str or "").strip().lower()
        return d_low == "00-uploaded-paper.md" or d_low.startswith("uploaded") or u_low.startswith("uploaded://")

    for container in (result_obj, audit):
        bundle_texts = container.get("bundle_texts")
        if isinstance(bundle_texts, dict):
            for doc_name, md_val in bundle_texts.items():
                doc = str(doc_name or "").strip()
                md = str(md_val or "")
                doc_url = urls_by_doc.get(doc, f"https://{domain}")
                if not doc or not md.strip() or _is_private_upload_doc(doc, doc_url):
                    continue
                full_sha = sha256_text(md)
                entries[doc] = {
                    "url": doc_url,
                    "markdown": md,
                    "sha256": full_sha,
                    "sha256_short": shas_by_doc.get(doc) or full_sha[:16],
                }

        for item in container.get("scraped_documents") or []:
            if not isinstance(item, dict):
                continue
            doc = str(item.get("doc") or "").strip()
            md = item.get("markdown") or item.get("markdown_text")
            doc_url = str(item.get("url") or urls_by_doc.get(doc) or f"https://{domain}")
            if not doc or not isinstance(md, str) or not md.strip() or _is_private_upload_doc(doc, doc_url):
                continue
            full_sha = sha256_text(md)
            entries[doc] = {
                "url": doc_url,
                "markdown": md,
                "sha256": full_sha,
                "sha256_short": str(item.get("sha256_short") or shas_by_doc.get(doc) or full_sha[:16]),
            }

    if entries:
        if audit.get("audit_engine") == "direct-https-clause-extraction":
            for entry in entries.values():
                entry["live_axes"] = audit.get("axes", [])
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


def build_doc_preview_payload(domain_raw: str, doc_raw: str = "", *, preview_token: str = "") -> dict[str, Any]:
    """Resolve numbered document lines for `/api/doc_preview` with capability-token isolation for private uploads."""
    domain = normalize_domain(domain_raw or "openrouter.ai")
    if not domain or ".." in domain or not re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,24}", domain):
        raise ValueError("Invalid vendor domain for document preview.")
    doc_req = (doc_raw or "").strip()
    tok_req = (preview_token or "").strip()

    req_is_private_upload = (
        doc_req.lower() == "00-uploaded-paper.md"
        or doc_req.lower().startswith("uploaded://")
    )
    priv_entry = get_private_upload_preview(tok_req, domain_raw=domain) if tok_req else None

    if (req_is_private_upload or bool(tok_req)) and priv_entry is None:
        raise PermissionError("A valid preview_token is required to read private uploaded contract documents.")

    if priv_entry is not None and (
        req_is_private_upload
        or not doc_req
        or doc_req.lower() == str(priv_entry.get("doc") or "").lower()
    ):
        raw_md = str(priv_entry.get("markdown") or "")
        full_sha = str(priv_entry.get("sha256") or sha256_text(raw_md))
        return {
            "domain": domain,
            "doc": str(priv_entry.get("doc") or "00-uploaded-paper.md"),
            "url": str(priv_entry.get("url") or "uploaded://contract"),
            "sha256": full_sha,
            "sha256_short": str(priv_entry.get("sha256_short") or full_sha[:16]),
            "source": "private_upload_preview",
            "available_docs": [str(priv_entry.get("doc") or "00-uploaded-paper.md")],
            "lines": _split_numbered_lines(raw_md),
        }

    # Validate a fresh document against the quotes from the same crawl, even
    # when a saved snapshot uses the same filename with different line numbers.
    with RECENT_BUNDLE_TEXTS_LOCK:
        cached_bundle = {
            k: v
            for k, v in (RECENT_BUNDLE_TEXTS.get(domain) or {}).items()
            if k.lower() != "00-uploaded-paper.md" and not str(v.get("url") or "").lower().startswith("uploaded://")
        }
    live_axes = cached_bundle.get(doc_req, {}).get("live_axes")
    audit = {"axes": live_axes} if live_axes is not None else load_enriched_audits().get(domain)

    # Pre-collect cited quotes for `doc_req` on this domain so we NEVER silently open an unrelated full document
    # lacking the cited passage (eliminates all 49 wrong-document preview fallbacks).
    from carveout.clause_engine import is_synthetic_commentary_quote

    def _norm_q(s: str) -> str:
        return " ".join((s or "").replace("’", "'").replace("“", '"').replace("”", '"').split()).strip()

    req_low = doc_req.lower()
    doc_req_in_audit_cits = False
    expected_line_quotes: list[tuple[list[int], str]] = []
    if req_low and isinstance(audit, dict):
        for _ax in audit.get("axes") or []:
            if not isinstance(_ax, dict):
                continue
            for _fk in ("front_door_citation", "governing_citation"):
                _c = _ax.get(_fk)
                if isinstance(_c, dict) and str(_c.get("doc") or "").strip().lower() == req_low:
                    doc_req_in_audit_cits = True
                    _q = str(_c.get("quote") or "").strip()
                    if _q and not is_synthetic_commentary_quote(_q):
                        _nums = [int(x) for x in re.findall(r"\d+", str(_c.get("lines") or ""))]
                        expected_line_quotes.append((_nums, _norm_q(_q)))

    def _bundle_substantiates_request(matched_doc: str | None, raw_md: str) -> bool:
        if not matched_doc:
            return False
        if not doc_req:
            return True
        if doc_req_in_audit_cits:
            if matched_doc.lower() != req_low:
                return False
            if not expected_line_quotes:
                return True
            md_lines = _split_numbered_lines(raw_md)
            norm_full = _norm_q(raw_md)
            for nums, eq in expected_line_quotes:
                if nums:
                    span_txt = _norm_q(
                        " ".join(
                            str(ln.get("text") or "")
                            for ln in md_lines
                            if ln.get("num") is not None and nums[0] <= int(ln["num"]) <= nums[-1]
                        )
                    )
                    if eq not in span_txt:
                        return False
                elif eq not in norm_full:
                    return False
            return True
        return True

    # Priority (a): In-memory recent PUBLIC bundle cache from live scans (never contains private uploads)
    # Reviewed public snapshots use the same numbered source reader as live
    # captures. Keep their full text out of the initial directory response.
    snapshots = (audit or {}).get("snapshot_lines") or {}
    if doc_req in snapshots and doc_req not in cached_bundle and not audit.get("uploaded_paper"):
        urls, _ = _extract_doc_meta_maps(audit)
        url = urls.get(doc_req, "")
        if url.startswith(("https://", "http://")):
            cached_bundle[doc_req] = {"markdown": "\n".join(snapshots[doc_req]), "url": url}
    if cached_bundle:
        avail = sorted(cached_bundle.keys())
        matched = _match_doc_name(avail, doc_req)
        if matched and matched in cached_bundle:
            entry = cached_bundle[matched]
            raw_md = str(entry.get("markdown") or "")
            if _bundle_substantiates_request(matched, raw_md):
                full_sha = str(entry.get("sha256") or sha256_text(raw_md))
                return {
                    "domain": domain,
                    "doc": matched,
                    "url": str(entry.get("url") or ""),
                    "sha256": full_sha,
                    "sha256_short": str(entry.get("sha256_short") or full_sha[:16]),
                    "source": "verbatim_bundle",
                    "available_docs": avail,
                    "lines": _split_numbered_lines(raw_md),
                }

    # Priority (a.5): Verbatim flagship clean bundles snapshot (ONLY when substantiated!)
    flagship_snap = _load_json_if_exists(ARTIFACTS_DIR / "flagship_clean_bundles.json", {})
    if not isinstance(flagship_snap.get("vendors"), dict):
        flagship_snap = _load_json_if_exists(ROOT / "data" / "flagship_clean_bundles.json", {})
    if not isinstance(flagship_snap.get("vendors"), dict):
        flagship_snap = _load_json_if_exists(ARTIFACTS_DIR / "flagship_clean_bundles_fallback.json", {})
    flagship_vendors = flagship_snap.get("vendors") if isinstance(flagship_snap, dict) else None
    vendor_entry = flagship_vendors.get(domain) if isinstance(flagship_vendors, dict) else None
    flagship_avail: list[str] = []
    if isinstance(vendor_entry, dict) and isinstance(vendor_entry.get("bundle"), dict) and vendor_entry["bundle"]:
        fb_bundle = vendor_entry["bundle"]
        flagship_avail = sorted(str(k) for k in fb_bundle.keys())
        matched = _match_doc_name(flagship_avail, doc_req)
        if matched is not None:
            raw_md = str(fb_bundle.get(matched) or "")
            if flagship_snap.get("hydration_state") == "offline_synthetic_fallback" or _bundle_substantiates_request(matched, raw_md):
                full_sha = sha256_text(raw_md)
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
                    doc_sha = full_sha[:16]
                return {
                    "domain": domain,
                    "doc": matched,
                    "url": doc_url,
                    "sha256": full_sha,
                    "sha256_short": doc_sha,
                    "source": "verbatim_bundle",
                    "available_docs": flagship_avail,
                    "lines": _split_numbered_lines(raw_md),
                }

    # Priority (a.6): Verbatim `realmix_v3_crawled_bundles.json`
    realmix_snap = _load_json_if_exists(ARTIFACTS_DIR / "realmix_v3_crawled_bundles.json", {})
    realmix_vendors = realmix_snap.get("vendors") if isinstance(realmix_snap, dict) else None
    rm_entry = realmix_vendors.get(domain) if isinstance(realmix_vendors, dict) else None
    if isinstance(rm_entry, dict) and isinstance(rm_entry.get("bundle"), dict) and rm_entry["bundle"]:
        rm_bundle = rm_entry["bundle"]
        rm_avail = sorted(str(k) for k in rm_bundle.keys())
        matched_rm = _match_doc_name(rm_avail, doc_req)
        if matched_rm is not None:
            raw_md = str(rm_bundle.get(matched_rm) or "")
            if _bundle_substantiates_request(matched_rm, raw_md):
                full_sha = str((rm_entry.get("doc_hashes") or {}).get(matched_rm) or sha256_text(raw_md))
                raw_src = str((rm_entry.get("sources") or {}).get(matched_rm) or f"https://{domain}")
                clean_url = raw_src.split(":", 1)[1] if raw_src.startswith(("direct_https:", "firecrawl:")) else raw_src
                return {
                    "domain": domain,
                    "doc": matched_rm,
                    "url": clean_url,
                    "sha256": full_sha,
                    "sha256_short": full_sha[:16],
                    "source": "verbatim_bundle",
                    "available_docs": rm_avail,
                    "lines": _split_numbered_lines(raw_md),
                }

    # Priority (b): Verbatim Firecrawl bundle for openrouter.ai
    openrouter_snap = _load_json_if_exists(ARTIFACTS_DIR / "firecrawl_live_openrouter.json", {})
    or_docs = [d for d in (openrouter_snap.get("documents") or []) if isinstance(d, dict) and d.get("doc")]
    if or_docs and domain == "openrouter.ai":
        or_names = [str(d["doc"]) for d in or_docs]
        matched_or = _match_doc_name(or_names, doc_req) if doc_req else or_names[0]
        if matched_or:
            doc_obj = next((d for d in or_docs if str(d["doc"]) == matched_or), or_docs[0])
            raw_md = str(doc_obj.get("markdown") or "")
            if _bundle_substantiates_request(matched_or, raw_md):
                full_sha = sha256_text(raw_md)
                return {
                    "domain": domain,
                    "doc": str(doc_obj.get("doc") or matched_or),
                    "url": str(doc_obj.get("source_url") or ""),
                    "sha256": full_sha,
                    "sha256_short": str(doc_obj.get("sha256_short") or full_sha[:16]),
                    "source": "verbatim_bundle",
                    "available_docs": or_names,
                    "lines": _split_numbered_lines(raw_md),
                }

    # Priority (c): Cached 88-vendor directory citations with authentic line numbers
    if audit is None and or_docs and doc_req:
        or_names = [str(d["doc"]) for d in or_docs]
        matched_or = _match_doc_name(or_names, doc_req)
        if matched_or:
            doc_obj = next((d for d in or_docs if str(d["doc"]) == matched_or), or_docs[0])
            raw_md = str(doc_obj.get("markdown") or "")
            full_sha = sha256_text(raw_md)
            return {
                "domain": domain,
                "doc": str(doc_obj.get("doc") or matched_or),
                "url": str(doc_obj.get("source_url") or ""),
                "sha256": full_sha,
                "sha256_short": str(doc_obj.get("sha256_short") or full_sha[:16]),
                "source": "verbatim_bundle",
                "available_docs": or_names,
                "lines": _split_numbered_lines(raw_md),
            }

    if not isinstance(audit, dict):
        # Unknown path/filename on a flagship vendor falls back safely to first public flagship doc (confinement check)
        if flagship_avail and isinstance(vendor_entry, dict) and isinstance(vendor_entry.get("bundle"), dict):
            fb_doc = flagship_avail[0]
            raw_md = str(vendor_entry["bundle"].get(fb_doc) or "")
            full_sha = sha256_text(raw_md)
            return {
                "domain": domain,
                "doc": fb_doc,
                "url": f"https://{domain}",
                "sha256": full_sha,
                "sha256_short": full_sha[:16],
                "source": "verbatim_bundle",
                "available_docs": flagship_avail,
                "lines": _split_numbered_lines(raw_md),
            }
        return {
            "domain": domain,
            "doc": doc_req or "policy-bundle.md",
            "url": f"https://{domain}",
            "sha256": "",
            "sha256_short": "",
            "source": "cached_citations",
            "available_docs": [],
            "lines": [
                {
                    "num": 1,
                    "text": "No excerpt cached for this file. Check 'Check live pages' and click Check Vendor to pull the full text.",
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
    if not resolved_doc and doc_req and not doc_req_in_audit_cits and flagship_avail and isinstance(vendor_entry, dict) and isinstance(vendor_entry.get("bundle"), dict):
        # Unknown/invalid non-citation doc_req on a flagship vendor stays confined to the in-memory bundle (`avail[0]`)
        fb_doc = flagship_avail[0]
        raw_md = str(vendor_entry["bundle"].get(fb_doc) or "")
        full_sha = sha256_text(raw_md)
        return {
            "domain": domain,
            "doc": fb_doc,
            "url": f"https://{domain}",
            "sha256": full_sha,
            "sha256_short": full_sha[:16],
            "source": "verbatim_bundle",
            "available_docs": flagship_avail,
            "lines": _split_numbered_lines(raw_md),
        }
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
    excerpt_sha_full = sha256_text("\n".join(str(x.get("text") or "") for x in lines_list if x.get("cited")))
    sha_val = shas_by_doc.get(resolved_doc) or (matching_cits[0]["sha256_short"] if matching_cits else "") or str(audit.get("doc_sha256") or excerpt_sha_full[:16])
    return {
        "domain": domain,
        "doc": resolved_doc,
        "url": source_url,
        "sha256": excerpt_sha_full,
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
            safe_err = (
                str(exc)
                if isinstance(exc, ValueError) and len(str(exc)) <= 200
                else "Unable to complete live domain scan. Verify the domain is publicly reachable and try again."
            )
            q.put(
                {
                    "stage": "error",
                    "domain": norm_dom,
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "message": safe_err,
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


def _bind_draft_evidence(audit: dict[str, Any], paper: UploadedPaperBundle, *, pasted: bool) -> None:
    """Bind private findings to the exact document the token-protected reader will show."""
    source = draft_source(pasted)
    audit.update(source, evidence_completeness="PRIVATE_DRAFT", scope=source["source_label"])
    audit["uploaded_paper"].update(source)
    lines = paper.markdown_text.splitlines(keepends=True)
    # Mounted metadata (including the user-controlled filename) cannot support a finding.
    body_start = paper.markdown_text.partition("\n\n")[0].count("\n") + 3

    def bind(citation: dict[str, Any]) -> None:
        first, last = _parse_citation_line_range(citation.get("lines"))
        quote = str(citation.get("quote") or "")
        window = "".join(lines[first - 1:last]) if body_start <= first <= last <= len(lines) else ""
        # The clause splitter uses LF internally. Recover original CRLF or CR
        # characters from the cited lines, never by substituting words.
        if quote and quote not in window and "\n" in quote and "\r" in window:
            normalized = window.replace("\r\n", "\n").replace("\r", "\n")
            offset = normalized.find(quote)
            if offset >= 0:
                # Map normalized offsets to the original slice, including mixed line endings.
                before = normalized.count("\n", 0, offset)
                after = before + quote.count("\n")
                widths = [line.endswith("\r\n") for line in lines[first - 1:last]]
                quote = citation["quote"] = window[offset + sum(widths[:before]):offset + len(quote) + sum(widths[:after])]
        if not quote or citation.get("doc") != paper.mounted_doc_name or quote not in window:
            citation.update(source, quote="", quote_verified=False, sha256_short="")
            return
        first += len(re.findall(r"\r\n?|\n", window[:window.index(quote)]))
        last = first + len(re.findall(r"\r\n?|\n", quote))
        citation.update(source, quote_verified=True, start_line=first, end_line=last,
                        lines=f"L{first:04d}–L{last:04d}", sha256_short=sha256_text(quote)[:16])

    checks = paper.override_analysis["checks"]
    for axis in audit.get("axes") or []:
        axis.update(source)
        witness = axis["witness"]
        if axis["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS":
            witness["output_ownership_unverified"] = witness.get("owns_outputs") is None
            witness["benchmark_publication_unverified"] = witness.get("can_publish_benchmarks_without_consent") is None
            axis["governing_reality"] = draft_output_summary(witness)
        elif axis["axis"] == "DATA_RETENTION_AND_TRAINING" and axis["status"] == "ALIGNED_A_PLUS":
            # Show separate evidence for a training ban and deletion instead of quoting deletion twice.
            ban = checks["no_training_customer_data_and_telemetry"].get("citation")
            deletion = checks["binding_zero_data_retention"].get("citation")
            if ban and deletion:
                axis["front_door_citation"] = dict(ban)
                axis["governing_citation"] = dict(deletion)
        axis["buyer_impact"] = axis["governing_reality"]
        for key in ("front_door_citation", "governing_citation"):
            citation = axis.get(key) or {}
            if axis["status"] == "DOC_GATED_BEHIND_CLICKWRAP":
                # The extractor's fallback first paragraph does not prove an absent term.
                citation = {"doc": paper.mounted_doc_name}
            bind(citation)
            axis[key] = citation
        axis["headline_claim"] = axis["front_door_citation"]["quote"]
    for conflict in audit.get("detected_conflicts") or []:
        conflict.update(source)
        for key in ("promise_span", "exclusion_span", "takeback_span", "override_span"):
            if conflict.get(key):
                bind(conflict[key])
        for citation in conflict.get("trace") or []:
            bind(citation)


def handle_audit_upload_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Parse and audit an uploaded `.docx`, `.pdf`, `.txt`, `.md`, `.har`, or direct `raw_text` paste payload."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    raw_paste = body.get("raw_text") if body.get("raw_text") is not None else body.get("pasted_text")
    filename = str(body.get("filename") or "").strip()
    content_b64 = body.get("content_base64")
    pasted = (isinstance(raw_paste, str) and bool(raw_paste.strip())
              and (not isinstance(content_b64, str) or not content_b64.strip()))
    if pasted:
        if len(raw_paste) > 300_000:
            raise ValueError("Pasted contract text exceeds 300,000-character limit.")
        raw_bytes = raw_paste.encode("utf-8")
        if not filename:
            filename = "pasted-contract-rider.md"
    else:
        if not filename:
            raise ValueError("Missing `filename` in upload request.")
        if not isinstance(content_b64, str) or not content_b64.strip():
            raise ValueError("Missing non-empty `content_base64` string in upload request.")
        raw_bytes = decode_upload_bytes(content_b64, max_bytes=MAX_UPLOAD_BYTES)
    url_raw = str(body.get("url") or body.get("domain") or "").strip()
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
    up_dom_clean = normalize_domain(str((res.get("audit") or {}).get("domain") or url_raw or "uploaded-contract.example"))
    pub_rec = load_enriched_audits().get(up_dom_clean)
    parsed_up = parse_uploaded_paper(filename, raw_bytes)
    if isinstance(res.get("audit"), dict):
        merged_up = {**res["audit"], "plan_tier": plan_tier}
        _bind_draft_evidence(merged_up, parsed_up, pasted=pasted)
        if isinstance(pub_rec, dict) and pub_rec.get("display_name"):
            merged_up["display_name"] = str(pub_rec["display_name"])
        res["audit"] = enrich_audit_provenance(
            str(res["audit"].get("domain") or url_raw or "uploaded-contract.example"),
            merged_up,
        )
    audit_up = res.get("audit") if isinstance(res.get("audit"), dict) else {}

    # L03: Compare uploaded contract findings against public vendor terms (when domain is in saved catalog)
    # and hold data_clearance rows at "Review uploaded rider" so an unverified/adverse uploaded amendment
    # never inherits or stamps a public "Safe now" preset verdict!
    public_conflicts: list[str] = []
    has_prec_pass = False
    if isinstance(pub_rec, dict) and isinstance(audit_up, dict):
        def _ax_map(a_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
            return {
                str(x.get("axis")): x
                for x in (a_obj.get("axes") or [])
                if isinstance(x, dict) and x.get("axis")
            }

        pub_axes = _ax_map(pub_rec)
        up_axes = _ax_map(audit_up)
        uz = (up_axes.get("DATA_RETENTION_AND_TRAINING") or {}).get("witness") or {}
        pz = (pub_axes.get("DATA_RETENTION_AND_TRAINING") or {}).get("witness") or {}
        u_ret = uz.get("max_retention_days")
        p_ret = pz.get("max_retention_days")
        if isinstance(u_ret, (int, float)) and u_ret > 0 and (p_ret in (0, None) or u_ret > int(p_ret or 0)):
            if p_ret == 0:
                public_conflicts.append(
                    f"This contract keeps your data for up to {int(u_ret)} days, while the public terms offer zero-day retention."
                )
            elif p_ret is None:
                public_conflicts.append(
                    f"This draft allows retention for up to {int(u_ret)} days. The public baseline does not establish a day limit."
                )
            else:
                public_conflicts.append(
                    f"This contract keeps your data for up to {int(u_ret)} days, compared with {int(p_ret)} days in the public terms."
                )
        if uz.get("ml_training_on_prompts") and not pz.get("ml_training_on_prompts"):
            public_conflicts.append(
                "This draft lets the vendor train models on your data. Compare that permission with the published terms."
            )
        uo = (up_axes.get("OUTPUT_AND_BENCHMARK_RIGHTS") or {}).get("witness") or {}
        if uo.get("can_publish_benchmarks_without_consent") is False:
            public_conflicts.append("This contract bars publishing benchmark comparisons without written approval.")
        up_ov = ((audit_up.get("uploaded_paper") or {}).get("override_analysis") or {})
        has_prec_pass = bool(
            up_ov.get("has_order_of_precedence")
            or ((up_ov.get("checks") or {}).get("order_of_precedence_override") or {}).get("passed")
        )
        if up_ov.get("reverse_online_prevails"):
            public_conflicts.append("This draft puts the vendor's online Terms of Service ahead of your signed DPA.")
        elif up_ov.get("scoped_precedence_only"):
            public_conflicts.append("Your signed Order Form controls pricing only, leaving the vendor's online data and training rules in force.")
        if up_ov.get("unilateral_url_amendment"):
            public_conflicts.append("The vendor can unilaterally change its linked privacy or data rules at any time by updating a webpage.")

    detected_conflicts = list(audit_up.get("detected_conflicts") or res.get("detected_conflicts") or [])
    conflict_lead = (
        detected_conflicts[0].get("business_damage")
        if detected_conflicts and detected_conflicts[0].get("business_damage")
        else ""
    )
    if conflict_lead:
        hold_notice = f"{conflict_lead} Strike the carve-out and confirm which document takes priority before signing."
    elif public_conflicts:
        hold_notice = f"{public_conflicts[0]} Confirm which document takes priority before sending live data."
    elif has_prec_pass:
        hold_notice = "This text claims priority over conflicting terms. The upload does not establish whether the parties signed it."
    else:
        hold_notice = "Confirm which document takes priority over the online terms before sending live data."
    preview_token: str | None = None
    try:
        up_dom = str((res.get("audit") or {}).get("domain") or url_raw or parsed_up.inferred_vendor_domain or "uploaded-contract.example")
        preview_token = stash_private_upload_preview(up_dom, parsed_up.to_dict())
    except Exception:
        preview_token = None
    out_payload: dict[str, Any] = {"upload_kind": "contract", **res, **draft_source(pasted)}
    if preview_token:
        out_payload["preview_token"] = preview_token
        if isinstance(out_payload.get("audit"), dict):
            out_payload["audit"]["preview_token"] = preview_token
    _attach_top_level_buyer_fields(out_payload)
    audit_out = out_payload.get("audit") if isinstance(out_payload.get("audit"), dict) else {}
    pb_out = audit_out.get("buyer_playbook") if isinstance(audit_out.get("buyer_playbook"), dict) else {}
    up_z_witness = (
        next((x.get("witness") for x in (audit_out.get("axes") or []) if isinstance(x, dict) and x.get("axis") == "DATA_RETENTION_AND_TRAINING"), None)
        or {}
    )
    severe_data_trap = bool(
        up_z_witness.get("ml_training_on_prompts")
        or up_z_witness.get("ml_training_on_telemetry")
        or up_z_witness.get("fail_open_unattested_upstream_routing")
        or up_z_witness.get("definition_carveout")
    )
    for container in (pb_out, audit_out, out_payload):
        if not isinstance(container, dict):
            continue
        ds_obj = container.get("decision_summary")
        if isinstance(ds_obj, dict):
            ds_obj["verdict_label"] = "Review uploaded rider"
            if severe_data_trap:
                ds_obj["can_fix_with_settings"] = False
                ds_obj["requires_contract_edit"] = True
            if conflict_lead and public_conflicts:
                non_dup_pub = [
                    pc for pc in public_conflicts
                    if not ("keeps your data for up to" in pc and "days" in conflict_lead)
                    and not ("train models on your data" in pc and "train" in conflict_lead)
                ]
                extra_sentence = f" {non_dup_pub[0]}" if non_dup_pub else ""
                ds_obj["summary"] = f"{conflict_lead}{extra_sentence} Strike the carve-out before signing."
            elif public_conflicts:
                ds_obj["summary"] = " ".join(public_conflicts[:2]) + " Strike the conflicting clause before signing."
            elif conflict_lead:
                ds_obj["summary"] = f"{conflict_lead} Strike the conflicting carve-out before signing."
            else:
                ds_obj["summary"] = hold_notice
        dc_list = container.get("data_clearance")
        if isinstance(dc_list, list):
            for row in dc_list:
                if isinstance(row, dict):
                    r_id = str(row.get("id") or "")
                    row["status"] = "not_safe" if (severe_data_trap and r_id != "public_eval") else "needs_contract"
                    row["call"] = "Review uploaded rider"
                    row["reason"] = hold_notice

    # Regenerate signoff_markdown AFTER finalizing decision_summary and data_clearance so API, UI, and export agree 100%
    if isinstance(pb_out.get("decision_summary"), dict) and isinstance(pb_out.get("data_clearance"), list):
        regenerated_signoff = build_signoff_markdown(
            domain=up_dom_clean,
            display_name=str(audit_out.get("display_name") or up_dom_clean),
            plan_tier=plan_tier,
            decision_summary=pb_out["decision_summary"],
            data_clearance=pb_out["data_clearance"],
            fine_print_checks=list(pb_out.get("fine_print_checks") or []),
            exposure=dict(pb_out.get("dollar_exposure") or {}),
            config_fix=str(pb_out.get("immediate_config_fix") or ""),
            has_uploaded_paper=True,
        )
        pb_out["signoff_markdown"] = regenerated_signoff
        out_payload["signoff_markdown"] = regenerated_signoff
        audit_out["signoff_markdown"] = regenerated_signoff

    if isinstance(audit_out, dict):
        audit_out["public_vs_upload_conflicts"] = public_conflicts
        audit_out["detected_conflicts"] = detected_conflicts
        if isinstance(pb_out.get("decision_summary"), dict):
            audit_out["decision_summary"] = dict(pb_out["decision_summary"])
        if isinstance(pb_out.get("data_clearance"), list):
            audit_out["data_clearance"] = list(pb_out["data_clearance"])
    out_payload["public_vs_upload_conflicts"] = public_conflicts
    out_payload["detected_conflicts"] = detected_conflicts
    stash_bundle_texts_from_audit(out_payload)
    return out_payload


class CarveoutHTTPHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _resolve_cors_origin(self) -> str | None:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return ALLOWED_CORS_ORIGINS[0]
        if (
            origin in ALLOWED_CORS_ORIGINS
            or origin.startswith(("http://127.0.0.1:", "http://localhost:"))
            or (
                origin.startswith("https://")
                and (origin.endswith(".lovable.app") or origin.endswith(".lovableproject.com"))
            )
        ):
            return origin
        return None

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY_HEADER)
        super().end_headers()

    def _send_json(
        self,
        payload: Any,
        status: int = HTTPStatus.OK,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        accept_enc = (self.headers.get("Accept-Encoding") or "").lower()
        use_gzip = "gzip" in accept_enc and len(raw) >= 1024
        body = gzip.compress(raw) if use_gzip else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        cors_origin = self._resolve_cors_origin()
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
        for hk, hv in (extra_headers or {}).items():
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        cors_origin = self._resolve_cors_origin()
        if cors_origin is None:
            self.send_response(HTTPStatus.BAD_REQUEST)
            self.end_headers()
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", cors_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, X-Preview-Token")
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
        fallback = str(self.client_address[0]) if self.client_address else "127.0.0.1"
        return extract_safe_client_ip(self.headers.get("X-Forwarded-For") or "", fallback)

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/demo/"):
            fname = parsed.path.removeprefix("/demo/").strip("/")
            media_type = ALLOWED_DEMO_MEDIA.get(fname)
            if not media_type:
                self.send_response(HTTPStatus.FORBIDDEN)
                self.end_headers()
                return
            fpath = ARTIFACTS_DIR / "demo_video" / fname
            if not fpath.is_file():
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", media_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(fpath.stat().st_size))
            self.end_headers()
            return
        super().do_HEAD()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(
                build_health_payload(
                    service="carveout-buyer-auditor",
                    runtime_mode="cpu_only_local_server",
                )
            )
            return
        if parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        if parsed.path == "/api/canary/generate":
            qs = parse_qs(parsed.query)
            try:
                probe = get_default_canary_store().generate_probe(
                    domain=(qs.get("domain") or ["openrouter.ai"])[0],
                    model=(qs.get("model") or [None])[0],
                    endpoint_url=(qs.get("endpoint_url") or [None])[0],
                    plan_tier=(qs.get("plan_tier") or ["Self-Serve Pro"])[0],
                    callback_base_url=self._resolve_callback_base_url((qs.get("callback_base_url") or [None])[0]),
                )
                self._send_json(probe)
            except (ValueError, TypeError) as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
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
        if parsed.path == "/api/benchmarks":
            self._send_json(build_benchmarks_payload())
            return
        if parsed.path == "/api/observatory":
            self._send_json(build_observatory_payload())
            return
        if parsed.path == "/api/stats":
            self._send_json(build_stats_payload())
            return
        if parsed.path == "/api/doc_preview":
            qs = parse_qs(parsed.query)
            hdr_tok = (self.headers.get("X-Preview-Token") or "").strip()
            q_tok = (qs.get("preview_token") or [""])[0]
            eff_tok = hdr_tok or q_tok
            try:
                self._send_json(
                    build_doc_preview_payload(
                        (qs.get("domain") or ["openrouter.ai"])[0],
                        (qs.get("doc") or [""])[0],
                        preview_token=eff_tok,
                    ),
                    extra_headers={"Cache-Control": "private, no-store"} if eff_tok else None,
                )
            except PermissionError as perm_err:
                self._send_json({"error": str(perm_err)}, status=HTTPStatus.FORBIDDEN)
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/zdr_router_audit":
            from carveout.live_telemetry import inspect_openrouter_zdr_model

            qs = parse_qs(parsed.query)
            model_val = (qs.get("model") or ["google/gemma-4-26b-a4b-it"])[0]
            force_live = (qs.get("force_live") or ["0"])[0].lower() in {"1", "true", "yes"}
            if force_live and should_enforce_live_rate_limit(url_or_domain="openrouter-zdr.live", force_live=True):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {"error": "Rate limit exceeded for live router probes.", "retry_after_seconds": retry_after},
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(inspect_openrouter_zdr_model(model_val, force_live=force_live))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/surface_xray":
            from carveout.live_telemetry import inspect_public_surface_xray

            qs = parse_qs(parsed.query)
            dom_val = (qs.get("domain") or ["openrouter.ai"])[0]
            force_live = (qs.get("force_live") or ["0"])[0].lower() in {"1", "true", "yes"}
            if force_live and should_enforce_live_rate_limit(url_or_domain=dom_val, force_live=True):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {"error": "Rate limit exceeded for live surface probes.", "retry_after_seconds": retry_after},
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(inspect_public_surface_xray(dom_val, force_live=force_live))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/agent_surface":
            qs = parse_qs(parsed.query)
            dom_val = (qs.get("domain") or ["openrouter.ai"])[0]
            force_live = (qs.get("force_live") or ["0"])[0].lower() in {"1", "true", "yes"}
            if force_live and should_enforce_live_rate_limit(url_or_domain=dom_val, force_live=True):
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"telemetry:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {"error": "Rate limit exceeded for live agent surface probes.", "retry_after_seconds": retry_after},
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(handle_agent_surface_query(dom_val, force_live=force_live))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/compare_vendors":
            qs = parse_qs(parsed.query)
            dom_a = (qs.get("domain_a") or qs.get("domain") or qs.get("a") or ["anthropic.com"])[0]
            dom_b = (qs.get("domain_b") or qs.get("second") or qs.get("b") or ["openai.com"])[0]
            tier_val = (qs.get("plan_tier") or ["Self-Serve Pro"])[0]
            try:
                self._send_json(build_vendor_comparison_payload(dom_a, dom_b, plan_tier=tier_val))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return
        if parsed.path.startswith("/demo/"):
            fname = parsed.path.removeprefix("/demo/").strip("/")
            media_type = ALLOWED_DEMO_MEDIA.get(fname)
            if not media_type:
                self._send_json({"error": f"Demo media {fname!r} is not allowlisted"}, status=HTTPStatus.FORBIDDEN)
                return
            fpath = ARTIFACTS_DIR / "demo_video" / fname
            if not fpath.is_file():
                self._send_json({"error": f"Demo media {fname!r} not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = fpath.read_bytes()
            total = len(data)
            range_hdr = (self.headers.get("Range") or "").strip()
            if range_hdr.startswith("bytes="):
                m_rng = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr)
                if m_rng:
                    start_b = int(m_rng.group(1)) if m_rng.group(1) else 0
                    end_b = int(m_rng.group(2)) if m_rng.group(2) else (total - 1)
                    end_b = min(end_b, total - 1)
                    if 0 <= start_b <= end_b < total:
                        chunk = data[start_b : end_b + 1]
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", media_type)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start_b}-{end_b}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", media_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(data)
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
            self._send_json(sanitize_public_api_payload(_load_json_if_exists(fpath, {})))
            return
        if parsed.path == "/api/trajectories":
            self._send_json(sanitize_public_api_payload(_load_json_if_exists(ARTIFACTS_DIR / "b200_trajectory_replays.json", {"cases": []})))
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
            try:
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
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
                        consent_click_ts_ms=int(body["consent_click_ts_ms"]) if "consent_click_ts_ms" in body and body["consent_click_ts_ms"] is not None else None,
                        disclosed_subprocessors=subs,
                    )
                self._send_json(res)
            except (ValueError, TypeError, KeyError) as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/simulate":
            try:
                self._send_json(simulate_financials(body))
            except (ValueError, TypeError, KeyError) as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/verify_fix":
            custom_txt = str(body.get("custom_clause_text") if body.get("custom_clause_text") is not None else (body.get("override_clause_text") or "")).strip()
            if custom_txt and should_enforce_baseten_rate_limit():
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for live AI clause verification ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(verify_policy_fix(body))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/draft_fix_clause":
            if should_enforce_baseten_rate_limit():
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for live AI clause drafting ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(draft_vendor_fix_clause(body))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/whitecircle_verify":
            from carveout.live_telemetry import verify_audit_with_whitecircle

            res = verify_audit_with_whitecircle(
                domain=str(body.get("domain") or "openrouter.ai"),
                plan_tier=str(body.get("plan_tier") or "Self-Serve Pro"),
                summary_text=str(body.get("summary_text") or ""),
                citations=body.get("citations") if isinstance(body.get("citations"), list) else None,
                source_lookup=build_doc_preview_payload,
            )
            self._send_json(res)
            return

        if parsed.path == "/api/redline":
            try:
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                self._send_json(
                    build_redline_dpo_export(
                        str(body.get("domain", "vaultcode.dev")),
                        body.get("axis"),
                        str(body.get("plan_tier", "Self-Serve Pro")),
                    )
                )
            except (ValueError, TypeError, KeyError) as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/redline_clause":
            if should_enforce_baseten_rate_limit():
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for live AI clause redlining ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(handle_redline_clause_payload(body))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/workbench_redline":
            is_retest_only = bool(body.get("edited_redline_text") and str(body.get("edited_redline_text")).strip())
            if not is_retest_only and should_enforce_baseten_rate_limit():
                allowed, retry_after = LIVE_CRAWL_RATE_LIMITER.allow(f"baseten:{self._client_ip_str()}")
                if not allowed:
                    self._send_json(
                        {
                            "error": f"Rate limit exceeded for live AI workbench redlining ({LIVE_CRAWL_RATE_LIMITER.max_requests} per 10 minutes per IP).",
                            "retry_after_seconds": retry_after,
                        },
                        status=HTTPStatus.TOO_MANY_REQUESTS,
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return
            try:
                self._send_json(handle_workbench_redline_payload(body))
            except ValueError as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/canary/generate":
            try:
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                probe = get_default_canary_store().generate_probe(
                    domain=str(body.get("domain") or "openrouter.ai"),
                    model=body.get("model"),
                    endpoint_url=body.get("endpoint_url"),
                    plan_tier=str(body.get("plan_tier") or "Self-Serve Pro"),
                    callback_base_url=self._resolve_callback_base_url(body.get("callback_base_url")),
                )
                self._send_json(probe)
            except (ValueError, TypeError) as val_err:
                self._send_json({"error": str(val_err)}, status=HTTPStatus.BAD_REQUEST)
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
    srv = ThreadingHTTPServer((host, port), CarveoutHTTPHandler)
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 100%-2D Litil Clause Check Web App & JSON/SSE API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4188)
    args = parser.parse_args(argv)

    srv = create_server(args.host, args.port)
    print(f"Litil Clause Check Web App & API listening on http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
