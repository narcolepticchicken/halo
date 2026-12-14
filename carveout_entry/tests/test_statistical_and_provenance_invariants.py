"""Regression tests for statistical cluster tests, real White Circle trajectory receipts,
authentic 85-vendor Firecrawl provenance, and outbound security invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
from urllib.request import urlopen

import pytest

from carveout.buyer_actions import _classify_headline_call
from carveout.live_auditor import load_live_audited_cache
from carveout.web_api import (
    ALLOWED_ARTIFACTS,
    _merge_audit_records,
    build_observatory_payload,
    create_server,
    enrich_audit_provenance,
    is_canary_audit,
    load_enriched_audits,
)
from scripts.compute_paired_triplet_stats import build_paired_triplet_cluster_report
import scripts.modal_live_api as modal_live_api
from scripts.outbound_security_audit import audit_directory

ROOT = Path(__file__).resolve().parent.parent


def test_paired_triplet_cluster_stats_and_denominators() -> None:
    art_path = ROOT / "artifacts" / "paired_triplet_cluster_stats.json"
    assert art_path.exists()
    saved = json.loads(art_path.read_text(encoding="utf-8"))
    recomputed = build_paired_triplet_cluster_report()
    assert saved["paired_triplet_tests"] == recomputed["paired_triplet_tests"]

    # 1. Exact axis decomposition
    decomp = saved["axis_episode_and_triplet_decomposition"]
    wire = decomp["aggregates"]["PRE_CONSENT_WIRE_DIFF"]
    non_wire = decomp["aggregates"]["NON_WIRE_4AXES_COMBINED"]
    assert wire["base_episodes_passed"] == 26
    assert wire["v20_episodes_passed"] == 48
    assert wire["net_episode_gain_v20_vs_base"] == 22
    assert wire["base_triplet_seeds_passed"] == 2
    assert wire["v20_triplet_seeds_passed"] == 12
    assert non_wire["base_episodes_passed"] == 191
    assert non_wire["v20_episodes_passed"] == 192
    assert non_wire["base_triplet_seeds_passed"] == 54
    assert non_wire["v20_triplet_seeds_passed"] == 50

    # 2. Paired triplet cluster tests (`N = 30` overall, `N = 6` WIRE)
    v20_base = saved["paired_triplet_tests"]["v20_vs_base"]
    overall_c = v20_base["overall_all_5_axes"]["cluster_level_3seed_rate_comparison"]
    assert overall_c["cluster_wins"] == 7
    assert overall_c["cluster_losses"] == 4
    assert overall_c["cluster_ties"] == 19
    wire_c = v20_base["PRE_CONSENT_WIRE_DIFF"]["cluster_level_3seed_rate_comparison"]
    assert wire_c["cluster_wins"] == 5
    assert wire_c["cluster_losses"] == 0
    assert wire_c["cluster_ties"] == 1
    assert wire_c["exact_sign_test_one_sided_greater_p"] == pytest.approx(0.03125)
    assert wire_c["exact_sign_test_two_sided_p"] == pytest.approx(0.0625)

    # Seed-44 strict triplet regression explicitly captured
    s44 = v20_base["overall_all_5_axes"]["per_seed_exact_mcnemar"]["44"]
    assert s44["net_triplet_gain"] == -2

    # 3. 10,000-draw cluster bootstrap CIs (both 30-triplet and 10-vendor clusters)
    boot = saved["cluster_bootstrap_10000_95ci"]
    assert boot["bootstrap_draws"] == 10_000
    trp_ci = boot["strict_triplet_pass_rate_by_30_triplet_clusters"]["overall_axis_stratified_30_triplet_clusters"]
    vnd_ci = boot["strict_triplet_pass_rate_by_10_vendor_family_clusters"]["overall_axis_stratified_10_vendor_clusters"]
    assert trp_ci["v20"]["ci95_low"] < trp_ci["v20"]["point"] < trp_ci["v20"]["ci95_high"]
    assert vnd_ci["v20"]["ci95_low"] <= vnd_ci["v20"]["point"] <= vnd_ci["v20"]["ci95_high"]

    # 4. Explicit 100% PPV & abstention denominators + measured wall-clock seconds only (zero assumed assumed-throughput cost)
    v20_ppv = saved["ppv_and_abstention_denominators"]["models"]["v20"]["three_seed_totals_270_episodes"]
    assert v20_ppv["verified_positive_alerts_tp"] == 154
    assert v20_ppv["false_positives_on_clean_twins_fp"] == 0
    assert v20_ppv["verified_clean_clearances_tn"] == 86
    assert v20_ppv["clean_unquoted_rubber_stamp_rejections"] == 4
    assert v20_ppv["unverified_or_witness_mismatch_misses_fn"] == 26
    assert v20_ppv["ppv_explicit_fraction"] == "154/154"

    cost = saved["cost_and_matching_conditions"]
    assert "headline_0_14_usd_per_100_audits_derivation" not in cost
    v20_eager = cost["measured_eager_hf_eval_harness_wall_clock"]["per_model_harness_measurements"]["v20"]
    assert v20_eager["measured_seconds_per_episode"] == 28.15
    assert v20_eager["eval_elapsed_seconds_270ep"] == pytest.approx(7600.71, abs=0.05)


def test_whitecircle_real_240_and_24_trajectory_audits_and_partner_proofs() -> None:
    wc240_path = ROOT / "artifacts" / "whitecircle_real_trajectories_240.json"
    wc24_path = ROOT / "artifacts" / "whitecircle_v20_trajectory_audit.json"
    pp_path = ROOT / "artifacts" / "partner_load_bearing_proofs.json"
    assert wc240_path.exists() and wc24_path.exists() and pp_path.exists()

    wc240 = json.loads(wc240_path.read_text(encoding="utf-8"))
    assert wc240["api_version"] == "2026-06-01"
    assert wc240["view_mode"] == "full"
    assert wc240["total_real_trajectories_scored"] == 240
    assert wc240["verified_internal_event_uuids_count"] == 240
    assert len(wc240["trajectories"]) == 240
    assert wc240["confusion_matrix_vs_citation_grounding_failure"]["specificity"] == pytest.approx(0.9409, abs=1e-4)
    for tr in wc240["trajectories"][:25]:
        assert tr["internal_event_id"]
        assert tr["http_status"] == 200

    wc24 = json.loads(wc24_path.read_text(encoding="utf-8"))
    assert wc24["api_version"] == "2026-06-01"
    assert wc24["summary"]["total_real_trajectories_checked"] == 24
    assert wc24["summary"]["ungrounded_traces_blocked_by_whitecircle"] >= 7
    for tr in wc24["trajectories"]:
        assert tr["whitecircle_receipt"]["internal_event_id"]
        assert tr["whitecircle_receipt"]["status"] == "completed"

    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    hero_pairs = pp["white_circle"]["inspectable_blocked_vs_repaired_pairs"]
    assert len(hero_pairs) >= 4
    for pair in hero_pairs:
        assert pair["blocked_base_receipt"]["whitecircle_receipt"]["flagged"] is True
        assert pair["passed_v20_receipt"]["whitecircle_receipt"]["flagged"] is False

    bt = pp["baseten"]
    assert bt["live_microvm_sandbox_trace"]["warm_steps_verified"] == 24


def test_observatory_85_authentic_vendors_provenance_and_allowed_artifacts() -> None:
    assert list(ALLOWED_ARTIFACTS) == list(modal_live_api.ALLOWED_ARTIFACTS)
    expected_real = len(load_live_audited_cache())
    assert expected_real >= 86
    obs = build_observatory_payload()
    assert len(obs["real_companies"]) == expected_real
    assert len(obs["synthetic_canaries"]) == 4
    for dom, comp in obs["real_companies"].items():
        assert not is_canary_audit(dom, comp)
        assert comp["audit_engine"]
        assert comp["checkpoint"]
        assert comp["crawl_date"]
        assert comp["doc_sha256"]

    # OpenRouter single-source-of-truth: B / TIER_GATED_CARVEOUT in real_companies, NOT in synthetic_canaries
    assert "openrouter.ai" in obs["real_companies"]
    assert "openrouter.ai" not in obs["synthetic_canaries"]
    assert obs["real_companies"]["openrouter.ai"]["overall_grade"] == "B"
    assert obs["real_companies"]["openrouter.ai"]["overall_status"] == "TIER_GATED_CARVEOUT"

    upgraded = enrich_audit_provenance(
        "example.ai",
        {
            "domain": "example.ai",
            "audit_engine": "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)",
            "snapshot_timestamp": "2026-12-06T12:00:00Z",
            "scraped_documents": [{"doc": "01-dpa.md", "lines": 80, "sha256_short": "deadbeef12345678"}],
        },
    )
    assert upgraded["provenance"]["is_model_generated"] is True
    assert upgraded["provenance"]["engine_badge"] == "litil-inkling-r48"
    assert upgraded["doc_sha256"] == "deadbeef12345678"

    denom = obs["ai100_census"]["explicit_denominators"]
    assert denom["public_0day_zdr"]["real_company_denominator"] == expected_real
    assert (
        denom["public_0day_zdr"]["observable_public_dpa_denominator"]
        + denom["public_0day_zdr"]["unknown_dpa_gated_count"]
        == expected_real
    )
    assert (
        denom["dpa_gated_nda"]["numerator"]
        + denom["dpa_gated_nda"]["fully_public_all_schedules_count"]
        == expected_real
    )
    assert "unverifiable" in denom["dpa_gated_nda"]["evidence_disclosure"].lower()
    assert (
        denom["sla_token_spend_excluded"]["observable_public_sla_denominator"]
        + denom["sla_token_spend_excluded"]["unknown_sla_gated_count"]
        == expected_real
    )

    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "band-decision" in html_txt
    assert "five-checks-list" in html_txt
    assert "signoff-sheet-box" in html_txt
    assert "Litil Clause Check" in html_txt
    assert "renderBand1DecisionAndMatrix" in js_txt
    assert "renderBand2FiveChecks" in js_txt
    assert not (ROOT / "web" / "variants").exists()

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=5) as resp:
            st_doc = json.loads(resp.read().decode("utf-8"))
            assert st_doc["ai100_census"]["real_platforms_evaluated"] == expected_real
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urlopen(f"http://127.0.0.1:{port}/api/artifacts/.env", timeout=5)
        assert exc_info.value.code == 403
    finally:
        srv.shutdown()


def test_merge_audit_records_recency_provenance_and_headline_call_severity() -> None:
    # 1. Fresher non-GATED v21 record wins over older GATED v20 trace; only absent metadata backfills
    fresh_v21 = {
        "domain": "anthropic.com",
        "overall_grade": "B",
        "overall_status": "TIER_GATED_CARVEOUT",
        "audit_engine": "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3",
        "snapshot_timestamp": "2026-12-08T01:09:04Z",
        "axes": [{"axis": "DATA_RETENTION_AND_TRAINING", "grade": "C", "status": "TIER_GATED_CARVEOUT"}],
        "trajectory_stats": {"audit_engine": "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3", "turns_used": 16},
        "scraped_documents": [{"doc": "01-terms.md"}],
    }
    stale_gated = {
        "domain": "anthropic.com",
        "overall_grade": "GATED",
        "overall_status": "DOC_GATED_BEHIND_CLICKWRAP",
        "audit_engine": "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)",
        "snapshot_timestamp": "2026-12-06T06:54:11Z",
        "axes": [{"axis": "DATA_RETENTION_AND_TRAINING", "grade": "GATED", "status": "DOC_GATED_BEHIND_CLICKWRAP"}],
        "trajectory_stats": {
            "audit_engine": "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)",
            "turns_used": 6,
            "sandbox_ms": 115562,
        },
        "scraped_documents": [{"doc": "old.md"}],
        "read_spans": ["span-1"],
    }
    merged = _merge_audit_records(fresh_v21, stale_gated)
    assert merged["overall_grade"] == "B"
    assert merged["overall_status"] == "TIER_GATED_CARVEOUT"
    assert merged["audit_engine"] == "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3"
    assert merged["snapshot_timestamp"] == "2026-12-08T01:09:04Z"
    assert merged["axes"] == fresh_v21["axes"]
    assert merged["scraped_documents"] == fresh_v21["scraped_documents"]
    assert merged["trajectory_stats"]["turns_used"] == 16
    assert merged["trajectory_stats"]["sandbox_ms"] == 115562
    assert merged["trajectory_stats"]["audit_engine"] == fresh_v21["audit_engine"]
    assert merged["read_spans"] == ["span-1"]

    # Even if a GATED stale trace carries a newer timestamp, never overwrite a non-GATED v21 audit
    inverted_gated = {**stale_gated, "snapshot_timestamp": "2026-12-09T00:00:00Z"}
    assert _merge_audit_records(fresh_v21, inverted_gated)["overall_grade"] == "B"

    # Real model trace beats accidental offline sandbox fallback without leaking fallback fields
    offline_fallback = {
        "domain": "openai.com",
        "overall_grade": "B",
        "overall_status": "TIER_GATED_CARVEOUT",
        "audit_engine": "deterministic-offline-sandbox-fallback",
        "snapshot_timestamp": "2026-12-08T02:04:26Z",
        "evidence_completeness": "PARTIAL_EVIDENCE",
        "axes": [],
    }
    real_v20 = {
        "domain": "openai.com",
        "overall_grade": "B",
        "overall_status": "TIER_GATED_CARVEOUT",
        "audit_engine": "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)",
        "snapshot_timestamp": "2026-12-06T06:53:02Z",
        "axes": [{"axis": "DATA_RETENTION_AND_TRAINING", "grade": "B", "status": "TIER_GATED_CARVEOUT"}],
    }
    merged_real = _merge_audit_records(offline_fallback, real_v20)
    assert merged_real["audit_engine"] == real_v20["audit_engine"]
    assert "evidence_completeness" not in merged_real

    # Live cache vs Observatory parity for anthropic.com
    live_cache = load_live_audited_cache()
    enriched = load_enriched_audits()
    assert enriched["anthropic.com"]["overall_grade"] == live_cache["anthropic.com"]["overall_grade"]

    # 2. Policy-disclosed trackers (ALIGNED_A_PLUS) + toggleable D/TIER_GATED_CARVEOUT -> FLIP CONFIG
    toggleable_clean_wire = {
        "domain": "toggle.example",
        "overall_grade": "B",
        "overall_status": "TIER_GATED_CARVEOUT",
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "grade": "D",
                "status": "TIER_GATED_CARVEOUT",
                "witness": {
                    "max_retention_days": 14,
                    "ml_training_on_prompts": False,
                    "ml_training_on_telemetry": False,
                },
            },
            {"axis": "SLA_EFFECTIVE_PAYOUT", "grade": "C", "status": "NO_SLA_COMMITTED", "witness": {}},
            {"axis": "EXIT_AND_RENEWAL_LOCK", "grade": "A+", "status": "ALIGNED_A_PLUS", "witness": {}},
            {"axis": "OUTPUT_AND_BENCHMARK_RIGHTS", "grade": "A", "status": "ALIGNED_A_PLUS", "witness": {}},
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "grade": "A+",
                "status": "ALIGNED_A_PLUS",
                "witness": {"matches_policy": True, "undisclosed_or_pre_consent_trackers": ["google-analytics.com"]},
            },
        ],
    }
    assert _classify_headline_call(toggleable_clean_wire) == "FLIP CONFIG BEFORE PRODUCTION"

    # Genuine PRE_CONSENT_BEACON still holds card
    beacon_case = {
        **toggleable_clean_wire,
        "axes": [
            *toggleable_clean_wire["axes"][:-1],
            {
                "axis": "PRE_CONSENT_WIRE_DIFF",
                "grade": "C",
                "status": "PRE_CONSENT_BEACON",
                "witness": {"matches_policy": False, "undisclosed_or_pre_consent_trackers": ["google-analytics.com"]},
            },
        ],
    }
    assert _classify_headline_call(beacon_case) == "HOLD · REQUEST DPA OR REDLINE FIRST"

    # Actual ml_training_on_prompts=True, omitted training flag on D, or F grade still hold card
    for bad_zdr in (
        {"grade": "D", "status": "TIER_GATED_CARVEOUT", "witness": {"ml_training_on_prompts": True, "ml_training_on_telemetry": False}},
        {"grade": "D", "status": "TIER_GATED_CARVEOUT", "witness": {"max_retention_days": 30}},
        {"grade": "F", "status": "TIER_GATED_CARVEOUT", "witness": {"ml_training_on_prompts": False, "ml_training_on_telemetry": False}},
    ):
        case = {**toggleable_clean_wire, "axes": [{"axis": "DATA_RETENTION_AND_TRAINING", **bad_zdr}, *toggleable_clean_wire["axes"][1:]]}
        assert _classify_headline_call(case) == "HOLD · REQUEST DPA OR REDLINE FIRST"


def test_carveout_outbound_security_clean() -> None:
    sec = audit_directory(ROOT, env_path=ROOT / ".env")
    assert sec["passed"] is True, f"Security violations in carveout tree: {sec['violations']}"
