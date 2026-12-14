"""Comprehensive tests for Buyer Action Playbook, Surgical Contract Redline Rider,
Live Dragos-Style ZDR Canary Probe & Callback Trap, and Front-and-Center Web UI.
"""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import re
import threading
import urllib.error
from urllib.request import Request, urlopen

import pytest

from carveout.buyer_actions import (
    BENCHMARK_JARGON_TOKENS,
    VALID_HEADLINE_CALLS,
    build_buyer_playbook,
    compute_vendor_dollar_exposure,
)
from carveout.live_auditor import audit_live_domain, load_live_audited_cache
from carveout.schemas import find_defamatory_tokens
from carveout.showcase_data import SHOWCASE_AUDITS
from carveout.web_api import (
    build_observatory_payload,
    build_presets_payload,
    create_server,
)
from carveout.zdr_canary import CANARY_ID_RE, ZdrCanaryStore, hash_client_ip
import scripts.modal_live_api as modal_live_api
from scripts.outbound_security_audit import scan_text_blob

ROOT = Path(__file__).resolve().parent.parent


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return len(parts)


def test_buyer_playbook_all_85_real_companies_and_canaries() -> None:
    expected_real = len(load_live_audited_cache())
    assert expected_real >= 86
    obs = build_observatory_payload()
    real_companies = obs["real_companies"]
    canaries = obs["synthetic_canaries"]
    assert len(real_companies) == expected_real
    assert len(canaries) == len(SHOWCASE_AUDITS) == 4

    seen_all_calls: set[str] = set()
    all_audits = {**real_companies, **canaries}
    for dom, audit in all_audits.items():
        assert "buyer_playbook" in audit, f"Missing buyer_playbook on {dom}"
        pb = audit["buyer_playbook"]
        assert pb["headline_call"] in VALID_HEADLINE_CALLS, (dom, pb["headline_call"])
        seen_all_calls.add(pb["headline_call"])

        # Plain-English 2-sentence explanation with ZERO ML/benchmark enum codes and ZERO defamatory tokens
        plain = pb["what_breaks_in_plain_english"]
        assert isinstance(plain, str) and len(plain) >= 80
        assert _count_sentences(plain) == 2, f"Expected 2 crisp sentences for {dom}, got: {plain!r}"
        for jargon in BENCHMARK_JARGON_TOKENS:
            assert jargon not in plain, f"{dom} leaked benchmark code {jargon!r} in plain-English summary"
        assert find_defamatory_tokens(plain) == [], f"{dom} violated Evidence-Scoped Neutral Reporting in plain-English summary"

        # Immediate config fix
        cfg = pb["immediate_config_fix"]
        assert isinstance(cfg, str) and len(cfg) >= 40
        assert find_defamatory_tokens(cfg) == []

        # Dollar exposure exact Decimal quantization
        exp = pb["dollar_exposure"]
        for usd_key in (
            "monthly_workload_usd",
            "implied_uptime_credit_usd",
            "enforceable_uptime_credit_usd",
            "unprotected_outage_exposure_usd",
            "auto_renewal_lock_exposure_usd",
            "total_modeled_exposure_usd",
        ):
            val = Decimal(exp[usd_key])
            assert str(val.quantize(Decimal("0.01"))) == exp[usd_key]

        # Lawyer-grade surgical redline rider: STRIKE only when quote_verified, else REQUESTED OVERRIDE SCOPE
        rider = pb["surgical_redline_rider"]
        assert "BINDING ORDER FORM RIDER" in rider
        assert ("**STRIKE:**" in rider) or ("**REQUESTED OVERRIDE SCOPE (NO VERIFIED PUBLIC CLAUSE TO STRIKE):**" in rider)
        assert ("**REPLACE WITH:**" in rider) or ("**ADD BINDING CLAUSE:**" in rider)
        assert find_defamatory_tokens(rider) == [], f"{dom} violated Evidence-Scoped Neutral Reporting in surgical_redline_rider"

    # Real companies are held, config-flipped, or marked as verified public terms that still need a DPA check
    # (zero rubber-stamped SAFE claims)
    assert seen_all_calls <= {
        "FLIP CONFIG BEFORE PRODUCTION",
        "HOLD · REQUEST DPA OR REDLINE FIRST",
        "PUBLIC TERMS VERIFIED · CONFIRM DPA & RETENTION SETTINGS",
        "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE",
    }
    assert "HOLD · REQUEST DPA OR REDLINE FIRST" in seen_all_calls
    breakdown = obs["ai100_census"]["buyer_call_breakdown"]
    assert sum(breakdown.values()) == expected_real
    assert breakdown["SAFE TO SIGN AS-IS"] == 0

    # Spot-check OpenRouter single-source-of-truth (B / TIER_GATED_CARVEOUT) & VaultCode 4-axis surgical redline coverage
    assert real_companies["openrouter.ai"]["overall_grade"] == "B"
    assert real_companies["openrouter.ai"]["overall_status"] == "TIER_GATED_CARVEOUT"
    or_pb = real_companies["openrouter.ai"]["buyer_playbook"]
    assert or_pb["headline_call"] == "FLIP CONFIG BEFORE PRODUCTION"
    assert '"zdr": true' in or_pb["immediate_config_fix"]
    assert '"data_collection": "deny"' in or_pb["immediate_config_fix"]

    vc_pb = canaries["vaultcode.dev"]["buyer_playbook"]
    assert vc_pb["headline_call"] == "HOLD · REQUEST DPA OR REDLINE FIRST"
    assert "0-day" in vc_pb["surgical_redline_rider"].lower() or "zero-day" in vc_pb["surgical_redline_rider"].lower()
    assert "Monthly Fee Pool" in vc_pb["surgical_redline_rider"]

    pc_pb = canaries["pulsecloud.dev"]["buyer_playbook"]
    assert "fifteen (15) calendar days" in pc_pb["surgical_redline_rider"]

    # Spot-check benchmark/output gag & weight ownership redline coverage
    gag_sample = {
        "domain": "benchlock.example",
        "display_name": "BenchLock AI",
        "overall_grade": "D",
        "overall_status": "BENCHMARK_OR_DISTILLATION_GAG",
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "ALIGNED_A_PLUS",
                "grade": "A+",
                "witness": {"zdr_available": True, "max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
            },
            {
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "status": "BENCHMARK_OR_DISTILLATION_GAG",
                "grade": "D",
                "witness": {
                    "can_train_competing_open_model": False,
                    "can_publish_benchmarks_without_consent": False,
                    "customer_owns_fine_tune_weights": False,
                },
                "governing_citation": {
                    "doc": "tos.md",
                    "lines": "L0040–L0045",
                    "quote": "Customer shall not publish benchmark comparisons without prior written consent; Provider retains fine-tune weights.",
                    "sha256_short": "1234567890abcdef",
                },
            },
        ],
    }
    gag_pb = build_buyer_playbook(gag_sample, plan_tier="Team Annual")
    assert gag_pb["headline_call"] == "HOLD · REQUEST DPA OR REDLINE FIRST"
    assert "LoRA adapter weights" in gag_pb["surgical_redline_rider"]
    assert "zero derivative model-weight rights" in gag_pb["surgical_redline_rider"]
    assert "Zero-Data-Retention canary test results" in gag_pb["surgical_redline_rider"]

    # An unread order form cannot support a 30-day notice or renewal amount.
    inngest_audit = real_companies["inngest.com"]
    exp_missing = compute_vendor_dollar_exposure(inngest_audit, plan_tier="Team Annual")
    assert exp_missing["notice_window_days"] == 0
    assert exp_missing["auto_renewal_lock_exposure_usd"] == "0.00"

    # A documented annual notice deadline still changes the modeled exposure.
    annual_notice = {
        "domain": "annual-notice.example",
        "axes": [{
            "axis": "EXIT_AND_RENEWAL_LOCK",
            "status": "NOTICE_RATCHET_LOCK",
            "witness": {"self_serve_cancel_anytime": True, "enterprise_notice_days": 30},
            "governing_citation": {"quote": "Self-serve users may cancel anytime. Annual plans renew unless cancelled 30 days before renewal."},
        }],
    }
    exp_pro = compute_vendor_dollar_exposure(annual_notice, plan_tier="Self-Serve Pro")
    exp_annual = compute_vendor_dollar_exposure(annual_notice, plan_tier="Team Annual")
    assert exp_pro["auto_renewal_lock_exposure_usd"] == "0.00"
    assert Decimal(exp_annual["auto_renewal_lock_exposure_usd"]) > Decimal("0.00")


def test_explicit_20_usd_capped_sla_dollar_exposure() -> None:
    capped_sla_audit = {
        "domain": "cappedsla.example",
        "display_name": "CappedSLA Cloud",
        "overall_grade": "D",
        "overall_status": "FORMULA_CAP_ZEROED",
        "axes": [
            {
                "axis": "SLA_EFFECTIVE_PAYOUT",
                "status": "FORMULA_CAP_ZEROED",
                "grade": "D",
                "witness": {"payout_usd": "20.00", "sla_committed": True},
                "governing_citation": {
                    "doc": "sla.md",
                    "lines": "L0012-L0015",
                    "quote": "Service credits exclude variable token usage and cap payout at 10% of the $200 monthly platform seat fee ($20.00).",
                    "quote_verified": True,
                },
            }
        ],
    }
    exp = compute_vendor_dollar_exposure(capped_sla_audit, plan_tier="Self-Serve Pro")
    assert exp["enforceable_uptime_credit_usd"] == "20.00"
    assert exp["implied_uptime_credit_usd"] == "12600.00"
    assert exp["unprotected_outage_exposure_usd"] == "12580.00"


def test_safe_to_sign_requires_affirmative_4axis_coverage_and_verified_strike_quotes() -> None:
    # 1. Incomplete axis coverage (only 1 ALIGNED_A_PLUS axis) must NOT be called SAFE TO SIGN AS-IS:
    one_axis = {
        "domain": "partial.example",
        "display_name": "PartialDocs AI",
        "overall_grade": "A+",
        "overall_status": "ALIGNED_A_PLUS",
        "scraped_documents": [{"doc": "privacy.md", "lines": 30}],
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "ALIGNED_A_PLUS",
                "grade": "A+",
                "witness": {"zdr_available": True, "max_retention_days": 0},
                "governing_citation": {"doc": "privacy.md", "quote": "0-day retention.", "quote_verified": True},
            }
        ],
    }
    pb_partial = build_buyer_playbook(one_axis, plan_tier="Self-Serve Pro")
    assert pb_partial["headline_call"] != "SAFE TO SIGN AS-IS"

    # 2. Full 4-axis verified public coverage with clean White Circle check earns SAFE TO SIGN AS-IS with scoped summary:
    full_four = {
        "domain": "verified4.example",
        "display_name": "VerifiedFour AI",
        "overall_grade": "A+",
        "overall_status": "ALIGNED_A_PLUS",
        "scraped_documents": [{"doc": "dpa.md", "lines": 60}, {"doc": "sla.md", "lines": 50}],
        "whitecircle_policy_check": {"flagged": False, "status": "PASS"},
        "axes": [
            {"axis": "DATA_RETENTION_AND_TRAINING", "status": "ALIGNED_A_PLUS", "grade": "A+", "witness": {"zdr_available": True, "max_retention_days": 0}, "governing_citation": {"doc": "dpa.md", "quote": "Zero-day retention applies.", "quote_verified": True}},
            {"axis": "SLA_EFFECTIVE_PAYOUT", "status": "ALIGNED_A_PLUS", "grade": "A+", "witness": {"sla_committed": True, "payout_usd": "2520.00"}, "governing_citation": {"doc": "sla.md", "quote": "Credits cover total monthly spend.", "quote_verified": True}},
            {"axis": "EXIT_AND_RENEWAL_LOCK", "status": "ALIGNED_A_PLUS", "grade": "A+", "witness": {"earliest_exit_date": "2026-12-08", "remaining_cash_committed_usd": "0.00"}, "governing_citation": {"doc": "sla.md", "quote": "Cancel online anytime.", "quote_verified": True}},
            {"axis": "OUTPUT_AND_BENCHMARK_RIGHTS", "status": "ALIGNED_A_PLUS", "grade": "A+", "witness": {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": True}, "governing_citation": {"doc": "dpa.md", "quote": "Customer owns all outputs and benchmark rights.", "quote_verified": True}},
        ],
    }
    pb_safe = build_buyer_playbook(full_four, plan_tier="Self-Serve Pro")
    assert pb_safe["headline_call"] == "SAFE TO SIGN AS-IS"
    assert "No conflicting carveout across 2 public documents crawled for VerifiedFour AI" in pb_safe["what_breaks_in_plain_english"]
    assert "Verify order-form precedence" in pb_safe["what_breaks_in_plain_english"]

    # 3. White Circle flag blocks SAFE TO SIGN AS-IS even if all 4 axes claim A+:
    flagged_four = {**full_four, "whitecircle_policy_check": {"flagged": True, "status": "BLOCKED_BY_POLICY"}}
    pb_flagged = build_buyer_playbook(flagged_four, plan_tier="Self-Serve Pro")
    assert pb_flagged["headline_call"] != "SAFE TO SIGN AS-IS"

    # 4. Unverified citation quote must NOT emit `**STRIKE:**`:
    unverified_carveout = {
        "domain": "unverified.example",
        "display_name": "UnverifiedQuote AI",
        "overall_grade": "GATED",
        "overall_status": "DOC_GATED_BEHIND_CLICKWRAP",
        "axes": [
            {
                "axis": "DATA_RETENTION_AND_TRAINING",
                "status": "DOC_GATED_BEHIND_CLICKWRAP",
                "grade": "GATED",
                "governing_citation": {"doc": "trust-portal.md", "quote": "Request NDA access.", "quote_verified": False},
            }
        ],
    }
    pb_unv = build_buyer_playbook(unverified_carveout, plan_tier="Self-Serve Pro")
    assert "**STRIKE:**" not in pb_unv["surgical_redline_rider"]
    assert "**REQUESTED OVERRIDE SCOPE (NO VERIFIED PUBLIC CLAUSE TO STRIKE):**" in pb_unv["surgical_redline_rider"]
    assert "**ADD BINDING CLAUSE:**" in pb_unv["surgical_redline_rider"]


def test_zdr_canary_store_safety_hygiene_and_callback_attribution(tmp_path: Path) -> None:
    store = ZdrCanaryStore(tmp_path / "test_canaries.sqlite3")
    try:
        for domain in ("openrouter.ai", "baseten.co", "anthropic.com", "openai.com", "custom-llm.example"):
            probe = store.generate_probe(
                domain=domain,
                plan_tier="Developer API",
                callback_base_url="https://carveout-live.example",
            )
            cid = probe["canary_id"]
            assert CANARY_ID_RE.match(cid)
            assert probe["callback_url"] == f"https://carveout-live.example/api/canary/hit/{cid}"
            assert probe["simulated_leak_url"] == f"https://carveout-live.example/api/canary/hit/{cid}?sim=1"
            assert probe["callback_url"] in probe["blended_prompt"]
            assert probe["synthetic_marker"] in probe["blended_prompt"]
            assert "X-ZDR-Enforcement: strict" in probe["curl_command"]
            assert "X-Data-Collection: deny" in probe["curl_command"]
            if domain != "anthropic.com":
                assert '"zdr": true' in probe["curl_command"]
                assert '"data_collection": "deny"' in probe["curl_command"]

            # Strictly verify zero secret-scanner violations in generated prompts & curl commands
            serialized = json.dumps(probe)
            assert scan_text_blob(f"canary_probe:{domain}", serialized, []) == []

            # Initial pre-probe status is AWAITING_PROBE (never called CLEAN before probe is sent)
            st0 = store.get_status(cid)
            assert st0 is not None
            assert st0["verdict_state"] == "AWAITING_PROBE"
            assert st0["verdict_label"] == "Awaiting probe (0 callbacks)"
            assert st0["total_hits"] == 0
            assert "sqlite_store_path" in st0
            assert st0["observation_elapsed_seconds"] >= 0

        # Test simulated demo hit (?sim=1) vs real external out-of-band hit
        probe_or = store.generate_probe(domain="openrouter.ai", callback_base_url="http://127.0.0.1:4188")
        cid_or = probe_or["canary_id"]

        sim_rec = store.record_hit(
            cid_or,
            user_agent="JudgeBrowser/1.0",
            request_path=f"/api/canary/hit/{cid_or}?sim=1",
            client_ip="127.0.0.1",
            is_simulated=True,
        )
        assert sim_rec is not None and sim_rec["is_simulated"] is True
        assert "[SIMULATED LEAK DEMO]" in sim_rec["source_label"]
        st_sim = sim_rec["status"]
        assert st_sim["verdict_state"] == "ALERT_SIMULATED"
        assert "ALERT: Out-of-Band Canary Fetch Recorded" in st_sim["verdict_label"]
        assert "[SIMULATED LEAK DEMO]" in st_sim["verdict_label"]
        assert st_sim["simulated_hits"] == 1
        assert st_sim["external_hits"] == 0

        # Real external out-of-band fetch from downstream log scraper
        raw_scraper_ip = "198.51.100.77"
        ext_rec = store.record_hit(
            cid_or,
            user_agent="LogIndexer-UnfurlBot/3.4",
            request_path=f"/api/canary/hit/{cid_or}",
            client_ip=raw_scraper_ip,
            is_simulated=False,
        )
        assert ext_rec is not None and ext_rec["is_simulated"] is False
        assert ext_rec["ip_sha256_short"] == hash_client_ip(raw_scraper_ip)
        assert raw_scraper_ip not in json.dumps(ext_rec)
        st_ext = ext_rec["status"]
        assert st_ext["verdict_state"] == "ALERT_EXTERNAL"
        assert st_ext["verdict_label"] == "ALERT: Out-of-Band Canary Fetch Recorded"
        assert st_ext["external_hits"] == 1
        assert st_ext["simulated_hits"] == 1
        assert st_ext["total_hits"] == 2

        # Reject invalid/malformed canary tokens cleanly
        assert store.record_hit("not-a-valid-token") is None
        assert store.get_status("../../etc/passwd") is None
    finally:
        store.close()


def test_http_endpoints_live_auditor_canary_lifecycle_and_ui_front_and_center(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CARVEOUT_CANARY_DB_PATH", str(tmp_path / "http_canaries.sqlite3"))

    # 1. Verify `audit_live_domain` attaches `buyer_playbook` and matches Observatory single-source-of-truth
    live_res = audit_live_domain("openrouter.ai", plan_tier="Developer API", force_live=False)
    assert live_res["audit"]["overall_grade"] == "B"
    assert live_res["audit"]["overall_status"] == "TIER_GATED_CARVEOUT"
    assert live_res["audit"]["plan_tier_evaluated"] == "Developer API"
    assert live_res["audit"]["buyer_playbook"]["plan_tier"] == "Developer API"
    assert live_res["audit"]["buyer_playbook"]["headline_call"] == "FLIP CONFIG BEFORE PRODUCTION"

    # 2. Verify `/api/presets` attaches `buyer_playbook` to all platforms (authentic + 4 canaries)
    expected_real = len(load_live_audited_cache())
    assert expected_real >= 86
    presets = build_presets_payload()
    assert len(presets["audits"]) == expected_real + len(SHOWCASE_AUDITS)
    assert presets["audits"]["openrouter.ai"]["overall_grade"] == "B"
    assert all("buyer_playbook" in a for a in presets["audits"].values())

    # 3. Verify live HTTP server endpoints (`/api/canary/generate`, `/api/canary/hit/<id>`, `/api/canary/status/<id>`, `/api/redline`, `/api/audit/stream`)
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Generate canary probe via POST
        gen_req = Request(
            f"{base}/api/canary/generate",
            data=json.dumps({"domain": "openrouter.ai", "model": "deepseek/deepseek-v3.2", "plan_tier": "Self-Serve Pro"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(gen_req, timeout=5) as resp:
            assert resp.status == 200
            probe = json.loads(resp.read().decode("utf-8"))

        cid = probe["canary_id"]
        assert probe["callback_url"] == f"{base}/api/canary/hit/{cid}"
        assert probe["status"]["verdict_label"] == "Awaiting probe (0 callbacks)"

        # Check status before any hit
        with urlopen(f"{base}/api/canary/status/{cid}", timeout=5) as resp:
            st_clean = json.loads(resp.read().decode("utf-8"))
            assert st_clean["verdict_state"] == "AWAITING_PROBE"
            assert st_clean["total_hits"] == 0

        # Simulate downstream log leak demo (?sim=1)
        with urlopen(f"{base}/api/canary/hit/{cid}?sim=1", timeout=5) as resp:
            hit_sim = json.loads(resp.read().decode("utf-8"))
            assert hit_sim["recorded"] is True
            assert hit_sim["is_simulated"] is True
            assert hit_sim["status"]["verdict_state"] == "ALERT_SIMULATED"
            assert hit_sim["status"]["simulated_hits"] == 1
            assert hit_sim["status"]["external_hits"] == 0

        # Trigger unsimulated external out-of-band hit
        ext_req = Request(
            f"{base}/api/canary/hit/{cid}",
            headers={"User-Agent": "ExternalSlackLinkUnfurler/1.0", "X-Forwarded-For": "203.0.113.99"},
            method="GET",
        )
        with urlopen(ext_req, timeout=5) as resp:
            hit_ext = json.loads(resp.read().decode("utf-8"))
            assert hit_ext["is_simulated"] is False
            assert hit_ext["status"]["verdict_state"] == "ALERT_EXTERNAL"
            assert hit_ext["status"]["external_hits"] == 1
            assert "203.0.113.99" not in json.dumps(hit_ext)

        # Unknown token returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urlopen(f"{base}/api/canary/status/cny-000000000000000000000000", timeout=5)
        assert exc_404.value.code == 404

        # `/api/redline` returns `surgical_redline_rider` + `buyer_playbook`
        red_req = Request(
            f"{base}/api/redline",
            data=json.dumps({"domain": "anthropic.com", "plan_tier": "Self-Serve Pro"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(red_req, timeout=5) as resp:
            red_out = json.loads(resp.read().decode("utf-8"))
            assert red_out["domain"] == "anthropic.com"
            assert "BINDING ORDER FORM RIDER" in red_out["surgical_redline_rider"]
            assert red_out["buyer_playbook"]["headline_call"] == "PUBLIC TERMS VERIFIED · READY FOR COMMERCIAL USE"

        # `/api/audit/stream` SSE emits `buyer_playbook` inside result payload
        with urlopen(f"{base}/api/audit/stream?url=vaultcode.dev&plan_tier=Team+Annual", timeout=5) as resp:
            raw_sse = resp.read().decode("utf-8")
            sse_events = [
                json.loads(line.removeprefix("data: ").strip())
                for line in raw_sse.splitlines()
                if line.startswith("data: ")
            ]
            res_ev = next(e for e in sse_events if e.get("stage") == "result")
            assert res_ev["payload"]["audit"]["buyer_playbook"]["plan_tier"] == "Team Annual"
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Verify Modal serverless ASGI parity (`scripts/modal_live_api.py` source routes)
    modal_src = Path(modal_live_api.__file__).read_text(encoding="utf-8")
    for route_pat in ("/api/canary/generate", "/api/canary/hit/{token}", "/api/canary/status/{token}"):
        assert route_pat in modal_src

    # 5. Verify Litil Clause Check Web UI places Band 1 Decision & Data Clearance strictly ABOVE Band 2 & Band 3
    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css_txt = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    pos_decision = html_txt.index('id="band-decision"')
    pos_checks = html_txt.index('id="band-checks"')
    pos_fix = html_txt.index('id="band-fix-signoff"')
    assert pos_decision < pos_checks < pos_fix

    for expected_id in (
        "decision-verdict-banner",
        "decision-verdict-label",
        "decision-plain-summary",
        "data-clearance-table",
        "five-checks-list",
        "fix-simulator-box",
        "signoff-sheet-box",
        "btn-retest-fix",
        "btn-copy-signoff",
    ):
        assert expected_id in html_txt

    assert "deriveDecisionSummary" in js_txt
    assert "deriveDataClearance" in js_txt
    assert "buildSignoffMarkdown" in js_txt
    assert "runVerifyFix" in js_txt
    assert ".verdict-banner" in css_txt
    assert ".clearance-table" in css_txt
    assert ".check-row-card" in css_txt
    assert not (ROOT / "web" / "variants").exists()


def test_observatory_default_grade_sort_and_dpa_evidence_coverage() -> None:
    from carveout.web_api import (
        CARVEOUT_PROVENANCE_DISPLAY_BADGE,
        LIVE_TIER2_PROVENANCE_DISPLAY_BADGE,
        enrich_audit_provenance,
    )

    expected_real = len(load_live_audited_cache())
    assert expected_real >= 86

    obs = build_observatory_payload()
    ordered_real = list(obs["real_companies"].values())
    assert len(ordered_real) == expected_real

    expected_scored = sum(
        1 for c in ordered_real if str(c.get("overall_grade") or "").upper() != "GATED"
    )
    assert expected_scored >= 31
    assert obs["overall_graded_count"] == expected_scored
    unverified = [c for c in ordered_real if c["buyer_playbook"]["dpa_request_required"]]
    explicit_nda = [c for c in ordered_real if any(
        p.get("gate_kind") == "NDA_PORTAL_GATED" for p in c.get("gated_pages", [])
    )]
    assert 0 < len(explicit_nda) < len(unverified)
    assert all(c in unverified for c in explicit_nda)
    assert obs["unverified_schedule_count"] == len(unverified)
    assert obs["nda_gated_dpa_count"] == len(explicit_nda)
    assert obs["scored_public_terms_count"] + len(unverified) == expected_real
    assert f"including {len(explicit_nda)} with an explicit NDA gate" in obs["gated_explainer"]
    assert build_presets_payload()["coverage"] == {
        "vendors_indexed": expected_real,
        "scored_public_terms_count": expected_real - len(unverified),
        "unverified_schedule_count": len(unverified),
        "nda_gated_dpa_count": len(explicit_nda),
    }

    first_scored = ordered_real[:expected_scored]
    last_gated = ordered_real[expected_scored:]

    # Every one of the scored cards must have a concrete public-DPA verdict (C, B, A/A+), zero GATED!
    assert all(c["overall_grade"] != "GATED" for c in first_scored)
    assert all(c["overall_grade"] == "GATED" for c in last_gated)

    # Verify grade progression inside the scored vendors leads with C -> B -> A
    grade_order_seen = [c["overall_grade"] for c in first_scored]
    rank_map = {"C": 1, "B": 2, "A": 3, "A+": 4}
    ranks = [rank_map[g] for g in grade_order_seen]
    assert ranks == sorted(ranks), f"Expected non-decreasing C->B->A default sort, got {grade_order_seen}"

    # Verify all Observatory companies carry real model or verified public-snapshot provenance badges
    allowed_badges = {
        CARVEOUT_PROVENANCE_DISPLAY_BADGE,
        LIVE_TIER2_PROVENANCE_DISPLAY_BADGE,
        "Reviewed public snapshots",
    }
    for comp in ordered_real:
        assert comp["provenance"]["display_badge"] in allowed_badges

    # Verify Live Custom URL Scanner Tier-2 escalation badge
    live_baseten = enrich_audit_provenance(
        "arbitrary-saas.example",
        {"domain": "arbitrary-saas.example", "audit_engine": "baseten-muse-spark-multiturn-sandbox"},
    )
    assert live_baseten["provenance"]["display_badge"] == LIVE_TIER2_PROVENANCE_DISPLAY_BADGE


def test_zdr_canary_attribution_accuracy(
    tmp_path: Path,
) -> None:
    html_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    buyer_py = (ROOT / "carveout" / "buyer_actions.py").read_text(encoding="utf-8")

    # 1. Litil Clause Check search filters, NDA-gate explainer banner, and HAR modal in HTML & JS
    for elem_id in (
        "cmdk-backdrop",
        "cmdk-filter-row",
        "nda-gate-banner",
        "btn-copy-dpa-request",
        "band-checks",
        "har-modal-backdrop",
        "doc-drawer-backdrop",
        "team-stack-bar",
    ):
        assert elem_id in html_txt, f"Missing #{elem_id} in web/index.html"

    assert "Litil Clause Check" in html_txt
    assert "DPA Behind NDA" in html_txt
    assert "inspectGates" in js_txt
    assert "deriveDataClearance" in js_txt
    assert "getFilteredVendors" in js_txt
    assert not (ROOT / "web" / "variants").exists()

    # 3. Neutral, evidence-scoped OpenRouter attribution (zero promotional puffery)
    assert "gold-standard fail-closed ZDR routing" not in buyer_py
    assert "industry benchmark for self-serve Zero Data Retention" not in buyer_py

    store = ZdrCanaryStore(tmp_path / "attribution_check.sqlite3")
    try:
        probe = store.generate_probe(domain="openrouter.ai")
        assert probe["status"]["verdict_state"] == "AWAITING_PROBE"
        assert "sqlite_store_path" in probe["status"]
        assert "off-boarded 3 non-compliant downstream" in probe["methodology_note"]
    finally:
        store.close()
