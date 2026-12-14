"""Regression & security hardening suite for 2026-12-11 three-auditor remediation."""

from __future__ import annotations

import base64
import gzip
import json
import threading
import urllib.error
from urllib.request import Request, urlopen

import pytest

from carveout import doc_uploader, live_auditor, live_telemetry, web_api


def test_private_upload_preview_token_isolation_and_fast_upload() -> None:
    """Private contract uploads must never leak into public `/api/doc_preview` without `preview_token`."""
    secret_marker = "CONFIDENTIAL_ACME_RIDER_TOKEN_994821"
    raw_md = (
        f"# Confidential Enterprise Rider ({secret_marker})\n\n"
        "Section 4.2 (Data Retention). Vendor retains API logs for 30 days for abuse review.\n"
        "Section 9.1 (Auto-Renewal). Agreement renews automatically for 12 months unless 60 days notice is sent.\n"
    ).encode("utf-8")

    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = Request(
            f"{base}/api/audit_upload",
            data=json.dumps(
                {
                    "filename": "private_rider.md",
                    "content_base64": base64.b64encode(raw_md).decode("ascii"),
                    "domain": "openrouter.ai",
                    "plan_tier": "Self-Serve Pro",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=8) as resp:
            assert resp.status == 200
            up_res = json.loads(resp.read().decode("utf-8"))

        preview_tok = up_res.get("preview_token")
        assert isinstance(preview_tok, str) and len(preview_tok) >= 24

        # 1. Public `/api/doc_preview?domain=openrouter.ai` without token returns public doc ONLY (no secret!)
        with urlopen(f"{base}/api/doc_preview?domain=openrouter.ai", timeout=5) as pub_resp:
            pub_data = json.loads(pub_resp.read().decode("utf-8"))
            joined_pub = "\n".join(str(x.get("text") or "") for x in pub_data.get("lines") or [])
            assert secret_marker not in joined_pub
            assert "00-uploaded-paper.md" not in (pub_data.get("available_docs") or [])

        # 2. Requesting `doc=00-uploaded-paper.md` WITHOUT `preview_token` returns HTTP 403
        with pytest.raises(urllib.error.HTTPError) as exc_no_tok:
            urlopen(f"{base}/api/doc_preview?domain=openrouter.ai&doc=00-uploaded-paper.md", timeout=5)
        assert exc_no_tok.value.code == 403

        # 3. Requesting WITH valid `preview_token` returns the private uploaded document + 64-char sha256
        with urlopen(
            f"{base}/api/doc_preview?domain=openrouter.ai&doc=00-uploaded-paper.md&preview_token={preview_tok}",
            timeout=5,
        ) as priv_resp:
            priv_data = json.loads(priv_resp.read().decode("utf-8"))
            assert priv_data["source"] == "private_upload_preview"
            assert len(priv_data["sha256"]) == 64
            joined_priv = "\n".join(str(x.get("text") or "") for x in priv_data.get("lines") or [])
            assert secret_marker in joined_priv
    finally:
        srv.shutdown()


def test_presets_gzip_size_health_redaction_and_cors_headers() -> None:
    """`/api/presets` must be <300 KB gzipped, `/api/health` redacted, and security headers enforced."""
    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = Request(f"{base}/api/presets", headers={"Accept-Encoding": "gzip"})
        with urlopen(req, timeout=8) as resp:
            assert resp.headers.get("Content-Encoding") == "gzip"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert "default-src 'self'" in (resp.headers.get("Content-Security-Policy") or "")
            compressed = resp.read()
            assert len(compressed) < 300 * 1024
            presets = json.loads(gzip.decompress(compressed).decode("utf-8"))
            assert "pareto_6family" not in presets
            assert presets["benchmarks_endpoint"] == "/api/benchmarks"

        with urlopen(f"{base}/api/health", timeout=5) as h_resp:
            health = json.loads(h_resp.read().decode("utf-8"))
            assert "inkling_endpoint" not in health
            assert isinstance(health["inkling_endpoint_configured"], bool)
            assert health["qwen_real_world_model"] == "narcolepticchicken/litil-clause-verifier-qwen3-8b"

        # Untrusted Origin gets no Access-Control-Allow-Origin (note test server allows localhost:* only)
        evil_req = Request(f"{base}/api/health", headers={"Origin": "https://evil.example.com"})
        with urlopen(evil_req, timeout=5) as evil_resp:
            assert evil_resp.headers.get("Access-Control-Allow-Origin") is None
    finally:
        srv.shutdown()


def test_family_specific_z3_models_and_affirmative_playbook_rules() -> None:
    """Verify genuine family-specific Z3 SMT checks, negated metered SLA trap, and affirmative rules."""
    # 1. Strict ZDR vs buyer_safe 30-day isolated abuse log distinction via 4-gate Z3 verifier
    orig_zdr = (
        "Section 4.2 (API Data). Vendor may train foundation models on Customer Data and retains "
        "API logs for 30 days for abuse review."
    )
    clause_30d = (
        "Section 4.2 (API Data). Vendor shall not train any models on Customer Data and applies "
        "zero data retention for general logging, except isolated abuse-monitoring logs retained up to 30 days."
    )
    g_strict = live_auditor.verify_surgical_redline_4gates(
        original_clause=orig_zdr,
        redlined_clause=clause_30d,
        posture="strict_zdr",
    )
    assert g_strict["z3_verdict"] != "CONSISTENT"
    assert "retention_hours" in g_strict["z3_proposition"]

    g_buyer = live_auditor.verify_surgical_redline_4gates(
        original_clause=orig_zdr,
        redlined_clause=clause_30d,
        posture="buyer_safe",
    )
    assert g_buyer["z3_verdict"] == "CONSISTENT"

    # 2. SLA negated metered tokens ("Metered token charges are excluded") MUST fail Gate 3 & Z3
    bad_sla = (
        "Section 7 (SLA). Provider commits to 99.9% monthly uptime with a 10% service credit. "
        "Metered token charges are excluded from any service credit calculation."
    )
    gates_sla = live_auditor.verify_surgical_redline_4gates(
        original_clause=bad_sla,
        redlined_clause=bad_sla,
        posture="strict_zdr",
    )
    assert gates_sla["gate3_trap_elimination"]["passed"] is False
    assert gates_sla["z3_verdict"] != "CONSISTENT"

    # 3. Affirmative playbook rules prescribe buyer protections
    diag = live_auditor.diagnose_clause_risks(
        "Section 5.1 (Subprocessors & Incident Response). Vendor may engage new subprocessors by updating "
        "its website without prior notice and may notify Customer of a data breach within a commercially "
        "reasonable timeframe."
    )
    assert diag["family"] == "DPA_SUBPROCESSOR_AND_BREACH"
    rules = live_auditor.build_affirmative_playbook_rules(diag, "strict_zdr")
    assert len(rules) >= 2
    assert any("30" in r and ("notice" in r.lower() or "subprocessor" in r.lower()) for r in rules)
    assert any("48" in r and ("breach" in r.lower() or "notify" in r.lower()) for r in rules)


def test_snapshot_clause_identity_binding_for_openrouter_and_cursor() -> None:
    """OpenRouter L0052 and Cursor L0074 must never be overwritten by mismatched snapshot clauses."""
    or_clause = (
        "OpenRouter records model metadata, latency, and token counts; individual LLM providers "
        "may retain prompts up to 30 days for abuse monitoring unless routed exclusively to ZDR endpoints."
    )
    res_or = live_auditor.redline_contract_clause(
        original_clause=or_clause,
        domain="openrouter.ai",
        axis="DATA_RETENTION_AND_TRAINING",
        use_snapshot=True,
        force_live=False,
    )
    assert res_or["original_clause"] == or_clause
    assert "security awareness training" not in res_or["redlined_clause"].lower()
    assert res_or["gates"]["all_passed"] is True

    cur_clause = (
        "Team & Enterprise Privacy Mode enforces zero data retention across model providers, "
        "whereas Free/Pro accounts without Privacy Mode enabled permit code telemetry collection to improve Cursor models."
    )
    res_cur = live_auditor.redline_contract_clause(
        original_clause=cur_clause,
        domain="cursor.com",
        axis="DATA_RETENTION_AND_TRAINING",
        use_snapshot=True,
        force_live=False,
    )
    assert res_cur["original_clause"] == cur_clause
    assert "grok" not in res_cur["redlined_clause"].lower()
    assert res_cur["gates"]["all_passed"] is True


def test_word_levenshtein_dos_guard_and_pdf_page_limit() -> None:
    """Large word sequences use linear-time chunked edit distance without O(N*M) stall."""
    big_a = ["alpha" if i % 2 == 0 else "beta" for i in range(1500)]
    big_b = ["alpha" if i % 3 == 0 else "gamma" for i in range(1500)]
    dist = live_auditor.word_levenshtein_distance(big_a, big_b)
    assert dist > 0
    assert doc_uploader.MAX_PDF_PAGES == 80


def test_router_strict_zdr_requires_explicit_false_abuse_retention() -> None:
    """Unknown abuse retention must never qualify for `Strict ZDR` or `recommended_provider_config`."""
    res = live_telemetry.inspect_openrouter_zdr_model("anthropic/claude-sonnet-4.6", force_live=False)
    for ep in res["endpoints"]:
        if ep.get("safety_retention") is not False:
            assert ep["tier"] != "Strict ZDR"
    if (res.get("counts") or {}).get("strict_zdr", 0) == 0:
        assert res["strict_zdr_available"] is False
        assert res["recommended_provider_config"] is None


def test_remediation_l02_l04_prohibition_polarity_and_escape_hatches() -> None:
    """L02/L04: Expanded prohibition verbs, escape hatches, and illusory remedies fail Gate 3 & Z3."""
    orig_output = (
        "Section 4. Output Ownership and Evaluation. Provider retains joint ownership of Model Outputs, "
        "and Customer shall not publish benchmark comparisons of the Services without prior approval from Provider."
    )
    adverse_edits = [
        (
            orig_output,
            "Section 4. Output Ownership and Evaluation. Customer exclusively owns all Model Outputs, "
            "and Customer is forbidden to publish benchmark comparisons of the Services without prior approval from Provider.",
        ),
        (
            orig_output,
            "Section 4. Output Ownership and Evaluation. Customer exclusively owns all Model Outputs, "
            "and Customer may publish benchmark comparisons effective in 2099 subject to Provider's prior approval.",
        ),
        (
            "Section 4.2 (AI Data Processing). Provider may retain Customer Prompts up to 30 days and train foundation models on telemetry.",
            "Section 4.2 (AI Data Processing). Provider shall delete Customer Prompts in 0 days and shall not train foundation models, "
            "except as set forth in Provider's Privacy Policy or to fine-tune classifiers and routers.",
        ),
        (
            "Section 6.3 (Auto-Renewal). Order Form renews for 24 months unless 90 days notice is given; prepaid fees are non-refundable.",
            "Section 6.3 (Auto-Renewal). Order Form renews for 12 months unless 30 days notice is given; upon uncured material breach "
            "Customer receives a pro-rata refund in credits expiring upon termination minus an early termination fee.",
        ),
        (
            "Section 8.1 (Liability). Provider aggregate liability shall not exceed fees paid in the 1 month preceding the claim.",
            "Section 8.1 (Liability). Each party aggregate liability shall not exceed 12 months of fees paid in the 30 days preceding the claim.",
        ),
    ]
    for orig, edited in adverse_edits:
        res = web_api.handle_workbench_redline_payload(
            {
                "clause_text": orig,
                "posture": "strict_zdr",
                "edited_redline_text": edited,
            }
        )
        assert res["review_status"] == "PROPOSED_DRAFT_RIDER"
        assert res["gates"]["all_passed"] is False, f"Adverse edit leaked through 4 gates: {edited}"
        assert res["z3_verified"] is False or res["z3_verdict"] != "CONSISTENT", f"Adverse edit leaked through Z3: {edited}"


def test_remediation_l03_uploaded_contract_overrides_stripe_preset() -> None:
    """L03: Uploading a superseding 730-day amendment on stripe.com evaluates uploaded text directly and flags conflicts."""
    bad_rider = (
        "Signed Order Amendment 12 (Superseding All Online Terms and DPAs).\n"
        "Notwithstanding anything to the contrary in stripe.com/privacy or the Stripe DPA, "
        "Vendor may retain all Customer Data and Personal Data for 730 days, sell all Customer Data "
        "to third-party data brokers, and use Customer Data to train its foundation AI models.\n"
        "Order auto-renews for 24 months unless cancelled 90 days in advance with a 15% uplift.\n"
    ).encode("utf-8")

    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = Request(
            f"{base}/api/audit_upload",
            data=json.dumps(
                {
                    "url": "stripe.com",
                    "filename": "synthetic-rider.txt",
                    "content_base64": base64.b64encode(bad_rider).decode("ascii"),
                    "plan_tier": "Enterprise",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=8) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        aud = payload["audit"]
        assert payload["source"] == "uploaded_paper_direct_analysis"
        assert aud["audit_engine"] == "uploaded_paper_direct_z3_analyzer"
        assert aud["decision_summary"]["verdict_label"] == "Review uploaded rider"
        assert len(aud.get("public_vs_upload_conflicts") or []) >= 1
        for row in aud["data_clearance"]:
            assert row["call"] == "Review uploaded rider"
            assert row["status"] != "safe_now"
        z_ax = next(x for x in aud["axes"] if x["axis"] == "DATA_RETENTION_AND_TRAINING")
        assert z_ax["witness"]["max_retention_days"] == 730
        assert z_ax["witness"]["ml_training_on_prompts"] is True

        # Verify X-Preview-Token header grants preview access without leaking token in URL
        preview_token = aud["preview_token"]
        prev_req = Request(
            f"{base}/api/doc_preview?domain=stripe.com&doc=00-uploaded-paper.md",
            headers={"X-Preview-Token": preview_token},
        )
        with urlopen(prev_req, timeout=5) as prev_resp:
            assert prev_resp.status == 200
            prev_json = json.loads(prev_resp.read().decode("utf-8"))
            assert "730 days" in json.dumps(prev_json["lines"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_remediation_f01_f06_j02_verify_fix_hardening() -> None:
    """F01-F06 & J02: '30-day' never matches '0-day', adverse riders fail, SLA stays open without base credit schedule, and draft framing holds regulated data."""
    # 1. '30-day' must not falsely trigger 0-day retention override
    res_30d = web_api.verify_policy_fix(
        {
            "domain": "openrouter.ai",
            "plan_tier": "Enterprise",
            "applied_settings": [],
            "custom_clause_text": (
                "Notwithstanding online terms, this Order Form governs: Provider retains Customer Data "
                "and HTTP error telemetry for 30-day diagnostic review and never trains any model."
            ),
        },
    )
    assert res_30d["clause_analysis"]["has_zero_day_retention"] is False

    # 2. Adverse escape hatch in simulator custom clause fails Z3 & clause analysis
    res_adv = web_api.verify_policy_fix(
        {
            "domain": "openrouter.ai",
            "plan_tier": "Enterprise",
            "applied_settings": ["enforce_zdr_routing", "disable_prompt_logging"],
            "custom_clause_text": (
                "Notwithstanding online terms, this signed Order Form governs: Customer Data and error logs are "
                "deleted in 0-day volatile memory and never used to train models, except as set forth in Provider's Privacy Policy."
            ),
        },
    )
    assert res_adv["clause_analysis"]["has_adverse_clause_escape"] is True
    assert res_adv["z3_verified"] is False

    # 3. Clean draft rider on OpenRouter: SLA stays open (no base SLA credit schedule, J02) and regulated_legal stays needs_contract (L04)
    res_clean = web_api.verify_policy_fix(
        {
            "domain": "openrouter.ai",
            "plan_tier": "Enterprise",
            "applied_settings": ["enforce_zdr_routing", "disable_prompt_logging"],
            "custom_clause_text": (
                "Special Terms: Notwithstanding anything to the contrary in https://openrouter.ai/terms, this signed Order Form governs: "
                "Customer Data includes prompts, outputs, and error telemetry processed in 0-day volatile memory; Provider and subprocessors "
                "shall never train, fine-tune, or evaluate any model; 0-day flow-down binds all subprocessors; Customer owns outputs and may "
                "publish benchmark comparisons without consent; and published SLA credits apply across 100% of metered API usage."
            ),
        },
    )
    resolved_ids = {c["id"] for c in res_clean["resolved_checks"]}
    assert "data_and_training" in resolved_ids
    assert "sla_and_liability" not in resolved_ids
    reg_row = next(r for r in res_clean["data_clearance"] if r["id"] == "regulated_legal")
    assert reg_row["status"] != "safe_now"


def test_remediation_j01_to_j11_vendor_claims_and_manifest_benchmarks() -> None:
    """J01-J11 & L01: Verify vendor evidence fixes, spend_ledger exclusion, manifest-exact benchmark figures, and L01/Walkthrough UI hooks."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert "spend_ledger.json" not in web_api.ALLOWED_ARTIFACTS
    assert "budget_ledger.json" not in web_api.ALLOWED_ARTIFACTS

    presets = web_api.load_enriched_audits()

    # Stripe (J01, J04): post-termination deletion only, not 0-day live retention; output rights unverified in public DPA
    stripe = presets["stripe.com"]
    st_z = next(x for x in stripe["axes"] if x["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert st_z["witness"]["max_retention_days"] is None
    assert st_z["governing_citation"]["doc"] == "01-legal-dpa.md"
    assert all("0 days" not in str(r.get("retention_window", "")).lower() for r in stripe["buyer_playbook"]["data_clearance"])
    st_o = next(x for x in stripe["axes"] if x["axis"] == "OUTPUT_AND_BENCHMARK_RIGHTS")
    assert st_o["status"] == "UNVERIFIED"

    # Cursor (J03): 24-hour cancellation notice preserved; no fabricated 60-day notice
    cursor = presets["cursor.com"]
    assert "60-day" not in cursor["buyer_playbook"]["what_breaks_in_plain_english"]
    assert "24 hours" in cursor["buyer_playbook"]["what_breaks_in_plain_english"]

    # OpenRouter (J04, J06): upstream model providers and Safety Retention noted; unverified wire check stays unverified
    openrouter = presets["openrouter.ai"]
    assert "upstream model providers" in openrouter["buyer_playbook"]["what_breaks_in_plain_english"].lower()
    or_w_chk = next(c for c in openrouter["buyer_playbook"]["fine_print_checks"] if c["id"] == "website_trackers")
    assert or_w_chk["severity"] in {"clear", "unverified"}

    # Benchmarks payload (J08-J11)
    bench = web_api.build_benchmarks_payload()
    mvt = bench["manifest_verified_tracks"]
    ft_tracks = {t["track"]: t for t in mvt["ft_checkpoints"]}
    opt_tracks = {t["track"]: t for t in mvt["opt_speedups"]}
    assert ft_tracks["ft-inkling"]["post_trained_pct"] == pytest.approx(91.11)
    assert ft_tracks["ft-hf"]["grounded_post_trained_pct"] == pytest.approx(53.28)
    assert ft_tracks["ft-mistral"]["post_trained_pct"] == pytest.approx(69.26)
    assert ft_tracks["ft-meta"]["post_trained_pct"] == pytest.approx(82.96)
    assert opt_tracks["opt-gemma"]["speedup_x"] == pytest.approx(66.31)
    assert opt_tracks["opt-hf"]["speedup_x"] == pytest.approx(3.47)
    assert opt_tracks["opt-nemotron"]["speedup_x"] == pytest.approx(2.17)

    # HTML & JS checks (L01, J07, J08-J10, clean product header + footer specs link + top-bar Paste Rider)
    html_txt = (root / "web" / "index.html").read_text(encoding="utf-8")
    js_txt = (root / "web" / "app.js").read_text(encoding="utf-8")
    for removed_clutter in (
        "btn-open-judge-walkthrough",
        "judge-walkthrough-backdrop",
        "test_0010_helioquery_A",
        "test_0026_kestrelvoice_A",
    ):
        assert removed_clutter not in html_txt, f"Removed hackathon modal token still in index.html: {removed_clutter}"
        assert removed_clutter not in js_txt, f"Removed hackathon modal token still in app.js: {removed_clutter}"
    for expected in (
        "Models &amp; Verification Specs",
        "btn-toggle-paste-rider",
        "paste-contract-drawer",
        "DPA / Schedule Unverified",
        "91.11% pass",
        "53.28% blind OOD",
        "Ministral-3-8B RedlineRL v4",
        "69.26% pass",
        "187 / 270",
        "82.96% pass",
        "66.31x",
        "34.70x",
        "31.34x",
        "3.47x",
        "2.67x",
        "2.23x",
        "2.17x",
        "bash carveout_entry/reproduce_eval.sh",
        "bash ft_hf_entry/reproduce_eval.sh --full",
        "bash redlinerl_entry/reproduce_eval.sh --full",
        "MODEL_TRACK=muse bash redlinerl_entry/reproduce_eval.sh --full",
    ):
        assert expected in html_txt, f"Missing {expected!r} in web/index.html"
    for seq_counter in ("fixVerifySeq", "wbRunSeq", "routerLookupSeq", "wcVerifySeq", "vendorAuditSeq", "computeFixInputDigest"):
        assert seq_counter in js_txt, f"Missing L01 guard {seq_counter!r} in web/app.js"

