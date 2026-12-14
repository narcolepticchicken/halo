"""Regression suite for Clause Checker edge cases and contract upload verification.

Covers:
  1. Clean SaaS header (zero '60s Judge Walkthrough' clutter; 'Models & Verification Specs' in footer;
     first-class '+ Paste Clause or Rider' directly in top lookup bar).
  2. All 12 flagship/SaaS target vendors present in `/api/presets` with `remediation_type` and verbatim `/api/doc_preview`.
  3. Direct `raw_text` paste via `/api/audit_upload` (no base64 file required) across all 5 messy contract scenarios:
       - S1: SaaS MSA + DPA + Order Form 'for pricing only' precedence trap + 'Service Data' training carve-out
             with distinct Promise vs Takeback line spans (`detected_conflicts`).
       - S2: AI router ZDR promise vs capacity-spike fail-open overflow routing.
       - S3: Sneaky unilateral URL privacy-policy amendment ('as updated from time to time at Vendor's sole discretion').
       - S4: 99.9% SLA gutted by 10% seat-fee cap, 5-day claim forfeiture, upstream fault exclusion, and sole-remedy bar.
       - S5: Spelled-out 'ninety (90) days' auto-renewal + uncapped uplift + invoice due days / late-fee non-confusion +
             post-termination data hostage + 175-char benchmark gag.
  4. Non-false-positive on clean 'will not use Customer Data to train foundation models' commitments.
  5. Private upload isolation on `openrouter.ai` and `anthropic.com` (never clobbered by public preset branches).
  6. Protective rider (`mode == 'protective_rider'`) instead of redlining synthetic `:1` missing-bundle commentary.
  7. Operator-preserving word diff (`<` vs `>`, `<=` vs `>=`) across Python and JS, plus live 4-Gate + Z3 blocking of
     adversarial benchmark-gag edits.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import pytest

from carveout import clause_engine, live_auditor, web_api

ROOT = Path(__file__).resolve().parent.parent


def test_clean_product_header_and_12_target_vendors_catalog() -> None:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "60s Judge Walkthrough" not in html
    assert "btn-open-judge-walkthrough" not in html
    assert "judge-walkthrough-backdrop" not in html
    assert "+ Paste Clause or Rider" in html
    assert 'id="paste-contract-drawer"' in html
    assert 'id="detected-conflicts-panel"' in html

    # Confirm Models & Verification Specs lives inside `.site-footer` rather than `.header-actions`
    header_part, footer_part = html.split('<footer class="site-footer">', 1)
    assert 'id="btn-open-halo-proof"' not in header_part
    assert 'id="btn-open-halo-proof"' in footer_part
    assert "Models &amp; Verification Specs" in footer_part

    presets = web_api.load_enriched_audits()
    target_12 = (
        "openrouter.ai",
        "anthropic.com",
        "openai.com",
        "cursor.com",
        "together.ai",
        "stripe.com",
        "vercel.com",
        "supabase.com",
        "cloudflare.com",
        "linear.app",
        "notion.so",
        "datadoghq.com",
    )
    for dom in target_12:
        assert dom in presets, f"Missing target vendor {dom} in enriched presets"
        rec = presets[dom]
        pb = rec["buyer_playbook"]
        checks = pb["fine_print_checks"]
        assert len(checks) == 5
        for chk in checks:
            assert chk["remediation_type"] in {
                "self_serve_setting",
                "signed_contract_rider",
                "request_dpa",
                "none",
            }
        preview = web_api.build_doc_preview_payload(dom)
        min_lines = 5 if preview["source"] == "verbatim_bundle" else 2
        assert len(preview["lines"]) >= min_lines


def test_five_messy_pasted_contract_scenarios_and_promise_vs_takeback_spans() -> None:
    # S1: MSA + DPA + Order Form 'for pricing only' precedence + 'Service Data' definition carve-out
    s1_text = (
        "Section 1.2 (Order of Precedence). In the event of conflict, the signed Order Form prevails over this MSA "
        "for pricing only; for data usage, telemetry, and security, the online Terms of Service shall prevail over the DPA.\n\n"
        "Section 2.1 (Customer Ownership & No Training Promise). Customer retains all right, title, and interest in "
        "Customer Data, and Provider will not use Customer Data to train foundation models.\n\n"
        'Section 9.4 (Definitions & Service Data Carve-Out). "Customer Data" expressly excludes "Service Data." '
        '"Service Data" includes de-identified prompts, completions, error payloads, and usage telemetry retained for '
        "up to 365 days and used to train, fine-tune, and improve Provider's foundation models.\n"
    )
    res_s1 = web_api.handle_audit_upload_payload(
        {
            "url": "openai.com",
            "filename": "s1-rider.md",
            "raw_text": s1_text,
            "plan_tier": "Enterprise",
        }
    )
    aud_s1 = res_s1["audit"]
    z_s1 = next(a for a in aud_s1["axes"] if a["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert z_s1["status"] == "DEFINITION_CARVEOUT"
    assert z_s1["witness"]["max_retention_days"] == 365
    assert z_s1["witness"]["ml_training_on_telemetry"] is True
    assert z_s1["front_door_citation"]["lines"] != z_s1["governing_citation"]["lines"]
    assert "will not use customer data to train" in z_s1["front_door_citation"]["quote"].lower()
    assert "service data" in z_s1["governing_citation"]["quote"].lower()
    assert len(aud_s1["detected_conflicts"]) >= 1
    assert any(r["status"] == "not_safe" for r in aud_s1["data_clearance"])
    assert "Review uploaded rider" in aud_s1["buyer_playbook"]["signoff_markdown"]

    # S2: Router ZDR promise vs capacity-spike fail-open overflow on openrouter.ai (must NOT be clobbered by openrouter preset!)
    s2_text = (
        "Section 3.1 (Zero Data Retention Routing). Gateway processes API prompts in volatile memory with zero-day "
        "(0-day) retention and does not train models on Customer inputs.\n\n"
        "Section 7.4 (Capacity Failover & Upstream Logging). During capacity spikes or regional rate-limit events, "
        "Gateway may fail open and route overflow requests to third-party upstream inference hosts without ZDR "
        "attestations, which retain request logs up to 90 days under their own policies.\n"
    )
    res_s2 = web_api.handle_audit_upload_payload(
        {
            "url": "openrouter.ai",
            "filename": "s2-router.md",
            "raw_text": s2_text,
            "plan_tier": "Enterprise",
        }
    )
    aud_s2 = res_s2["audit"]
    z_s2 = next(a for a in aud_s2["axes"] if a["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert z_s2["witness"]["fail_open_unattested_upstream_routing"] is True
    assert z_s2["witness"]["max_retention_days"] == 90
    assert z_s2["front_door_citation"]["lines"] != z_s2["governing_citation"]["lines"]
    chk_z_s2 = next(c for c in aud_s2["buyer_playbook"]["fine_print_checks"] if c["id"] == "data_and_training")
    assert chk_z_s2["severity"] == "contract_trap"

    # S3: Unilateral URL amendment ('as updated from time to time at Vendor's sole discretion')
    s3_text = (
        "Section 2.1 (Privacy Commitment). Provider safeguards Customer Data in accordance with published security standards.\n\n"
        "Section 11.4 (Incorporated Policies). Provider's Privacy Policy at https://vendor.example/legal/privacy, "
        "as updated from time to time at Vendor's sole discretion, is incorporated by reference. Provider reserves "
        "the right to modify any hyperlinked policy simply by posting an updated version on its website without "
        "individual notice, and continued use constitutes binding acceptance.\n"
    )
    res_s3 = web_api.handle_audit_upload_payload(
        {
            "url": "anthropic.com",
            "filename": "s3-unilateral.md",
            "raw_text": s3_text,
            "plan_tier": "Enterprise",
        }
    )
    aud_s3 = res_s3["audit"]
    assert aud_s3["uploaded_paper"]["override_analysis"]["unilateral_url_amendment"] is True
    assert any("unilateral" in c.lower() for c in aud_s3["public_vs_upload_conflicts"])
    assert any("unilateral_url" in cf["id"] for cf in aud_s3["detected_conflicts"])

    # S4: 99.9% SLA gutted by 10% cap, 5-day forfeiture, upstream fault exclusion, and sole remedy
    s4_text = (
        "Section 1.1 (99.9% Uptime Commitment). Provider commits to 99.9% Monthly Uptime across production endpoints.\n\n"
        "Section 4.3 (Service Credit Cap & Forfeiture). Service Credits are capped at 10% of base monthly seat fees "
        "and exclude all metered API token and GPU usage charges. Credit claims not filed within five (5) business days "
        "of the incident are irrevocably forfeited, outages caused by third-party cloud or upstream LLM providers are "
        "excluded, and Service Credits constitute Customer's sole and exclusive remedy, barring termination for chronic downtime.\n"
    )
    res_s4 = web_api.handle_audit_upload_payload(
        {
            "url": "cursor.com",
            "filename": "s4-sla.md",
            "raw_text": s4_text,
            "plan_tier": "Enterprise",
        }
    )
    aud_s4 = res_s4["audit"]
    s_s4 = next(a for a in aud_s4["axes"] if a["axis"] == "SLA_EFFECTIVE_PAYOUT")
    assert s_s4["status"] == "FORMULA_CAP_ZEROED"
    assert aud_s4["buyer_playbook"]["dollar_exposure"]["enforceable_uptime_credit_usd"] == "0.00"
    assert s_s4["witness"]["claim_window_business_days"] == 5
    assert s_s4["front_door_citation"]["lines"] != s_s4["governing_citation"]["lines"]

    # S5: 'ninety (90) days' renewal + uncapped uplift + 15-day invoice & 1.5% late fee non-confusion + data hostage + benchmark gag
    s5_text = (
        "Section 3.1 (Invoicing). Invoices are due within fifteen (15) days of invoice date, and overdue balances "
        "accrue a late charge of 1.5% per month.\n\n"
        "Section 6.2 (Term & Auto-Renewal). This Order Form automatically renews for successive twenty-four (24) month "
        "terms unless Customer delivers written non-renewal notice via certified mail at least ninety (90) days prior "
        "to expiration. Provider may increase subscription fees at its discretion upon renewal without cap.\n\n"
        "Section 8.4 (Post-Termination Data & Evaluation). Provider may withhold export of Customer Data until all "
        "invoiced and disputed amounts are paid in full, and Customer shall not publish, disclose, or distribute to "
        "any external party any comparative latency, throughput, quality, or accuracy benchmark results without consent.\n"
    )
    res_s5 = web_api.handle_audit_upload_payload(
        {
            "url": "linear.app",
            "filename": "s5-renewal.md",
            "raw_text": s5_text,
            "plan_tier": "Enterprise",
        }
    )
    aud_s5 = res_s5["audit"]
    e_s5 = next(a for a in aud_s5["axes"] if a["axis"] == "EXIT_AND_RENEWAL_LOCK")
    o_s5 = next(a for a in aud_s5["axes"] if a["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS")
    assert e_s5["status"] == "NOTICE_RATCHET_LOCK"
    assert e_s5["witness"]["enterprise_notice_days"] == 90  # NOT polluted by 15-day invoice term!
    assert e_s5["witness"]["uncapped_price_uplift"] is True  # NOT masked by 1.5% late fee!
    assert e_s5["witness"]["post_termination_data_hostage"] is True
    assert o_s5["status"] == "BENCHMARK_OR_DISTILLATION_GAG"


def test_clean_contract_does_not_false_fire_and_protective_rider_for_missing_clause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda *_a, **_kw: {"status": "LOCAL_ONLY", "flagged": False, "verdict": "LOCAL_ONLY", "internal_event_ids": []},
    )

    clean_rider = (
        "Section 1 (Precedence). Notwithstanding anything to the contrary in any online Terms or Privacy Policy, "
        "this signed Order Form governs and no URL policy update binds Customer without a signed written amendment.\n\n"
        "Section 2 (Zero Retention & No Training). Provider processes all Customer Data, prompts, outputs, and "
        "telemetry in zero-day (0-day) volatile memory and will not use Customer Data or telemetry to train models.\n\n"
        "Section 3 (SLA & Renewal). Provider commits to 99.9% monthly uptime with credits across 100% of monthly seat "
        "and metered usage charges and a 30 business day claim window. Customer may cancel up to 15 days before renewal "
        "with a 3% renewal fee cap and exclusively owns all outputs with unrestricted benchmark publication rights.\n"
    )
    deep = clause_engine.analyze_contract_document_deep(clean_rider, doc_name="clean.md")
    z_clean = next(a for a in deep["axes"] if a["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert z_clean["status"] == "ALIGNED_A_PLUS"
    assert z_clean["witness"]["ml_training_on_prompts"] is False
    assert z_clean["witness"]["ml_training_on_telemetry"] is False
    assert deep["detected_conflicts"] == []

    # Synthetic missing-bundle quote must return a standalone protective rider instead of redlining analyst commentary
    prot = web_api.handle_redline_clause_payload(
        {
            "domain": "notion.so",
            "axis": "DATA_RETENTION_AND_TRAINING",
            "original_clause": "No governing retention days or model-training terms appear in the scraped bundle.",
            "posture": "strict_zdr",
        }
    )
    assert prot["mode"] == "protective_rider"
    assert prot["gates"]["all_passed"] is True
    assert prot["z3_verified"] is True
    assert "scraped bundle" not in prot["redlined_clause"].lower()


def test_workbench_new_families_operator_diff_and_z3_benchmark_gag_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda *_a, **_kw: {"status": "LOCAL_ONLY", "flagged": False, "verdict": "LOCAL_ONLY", "internal_event_ids": []},
    )

    # 1. Operator preservation in word diff (`<` vs `>` and `<=` vs `>=`)
    diff_op = live_auditor.compute_word_level_diff(
        "Credits apply when uptime < 99.9% and notice <= 90 days.",
        "Credits apply when uptime >= 99.9% and notice <= 30 days.",
    )
    assert diff_op["word_edit_ratio"] > 0
    assert "<" in diff_op["markdown_diff"] and ">=" in diff_op["markdown_diff"]

    # 2. Both new workbench families (`PRECEDENCE_AND_UNILATERAL_MODIFICATION` & gutted `SLA_AND_UPTIME_CREDITS`) pass 4/4 gates + Z3
    s3_clause = (
        "Section 11.4 (Privacy Policy Incorporation & Updates). Provider's Privacy Policy and Data Retention Schedule "
        "located at https://vendor.example/legal/privacy, as updated from time to time at Vendor's sole discretion, "
        "are incorporated into this Agreement by reference. Provider reserves the right to modify this Agreement or "
        "any hyperlinked policy at any time simply by posting an updated version on its website without individual "
        "notice. Customer's continued use of the Services constitutes binding acceptance of the modified terms."
    )
    wb_s3 = web_api.handle_workbench_redline_payload({"clause_text": s3_clause, "posture": "strict_zdr"})
    assert wb_s3["diagnosis"]["family"] == "PRECEDENCE_AND_UNILATERAL_MODIFICATION"
    assert wb_s3["gates"]["all_passed"] is True
    assert wb_s3["z3_verified"] is True

    s4_clause = (
        "Section 5.1 (Service Availability & Credit Cap). Provider targets 99.9% Monthly Uptime across production "
        "endpoints. Aggregate Service Credits in any billing month are capped at 10% of base monthly seat fees and "
        "exclude all metered API token and GPU usage charges. Credit claims not submitted within five (5) business "
        "days of the incident are irrevocably forfeited, outages caused by third-party cloud or upstream LLM hosts "
        "are excluded, and Service Credits constitute Customer's sole and exclusive remedy, barring termination for chronic downtime."
    )
    wb_s4 = web_api.handle_workbench_redline_payload({"clause_text": s4_clause, "posture": "buyer_safe"})
    assert wb_s4["diagnosis"]["family"] == "SLA_AND_UPTIME_CREDITS"
    assert wb_s4["gates"]["all_passed"] is True
    assert wb_s4["z3_verified"] is True

    # 3. Sneaky benchmark gag injected into an otherwise clean redline MUST be blocked by Gate 3 & Z3
    ai_clause = (
        "Section 4.2 (AI Data Processing). Provider may log and retain Customer Prompts and Model Outputs for up to "
        "thirty (30) days for diagnostic evaluation. Customer grants Provider a worldwide, perpetual, irrevocable "
        "license to use Diagnostic Telemetry and de-identified prompts to train Provider's foundation models. "
        "Provider retains joint ownership of Model Outputs, and Customer shall not publish benchmark comparisons without prior approval."
    )
    clean_wb = web_api.handle_workbench_redline_payload({"clause_text": ai_clause, "posture": "strict_zdr"})
    assert clean_wb["gates"]["all_passed"] is True and clean_wb["z3_verified"] is True

    sneaky_gag = (
        clean_wb["redlined_clause"]
        + " Customer is forbidden to publish benchmark comparisons of the Services without prior written approval from Provider."
    )
    blocked_wb = web_api.handle_workbench_redline_payload(
        {
            "clause_text": ai_clause,
            "edited_redline_text": sneaky_gag,
            "posture": "strict_zdr",
        }
    )
    assert blocked_wb["z3_verified"] is False
    assert blocked_wb["z3_verdict"] == "CONTRADICTION"
    assert blocked_wb["gates"]["all_passed"] is False
