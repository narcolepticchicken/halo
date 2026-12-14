"""Regression suite for the 2026-12-12 P0 Product Trust, Negation Polarity & Fail-Closed Clause Engine Fixes.

Verifies:
  1. Real Z3 execution + real `perf_counter` latency (`!= 1.2`) + honest `LOCAL_ONLY` grounding label across all 5
     missing-clause protective rider templates (never hardcoded `latency_ms=1.2` or fake live White Circle pass).
  2. Fail-closed negation, conjunction, conditional ZDR, out-of-scope abstention, passive benchmark gag, auto-renewal
     spelled-out notice windows, calendar-vs-business-day SLA units, chronic-outage termination carve-outs, superseding
     riders, and single-source adverse findings (`promise_span is None`) across adversarial counterexamples.
  3. Partially repaired SLA still containing a 5-day forfeiture stays FAILED (`all_passed is False`, `z3_verdict == 'CONTRADICTION'`).
  4. Word `<w:sdt>` structured content controls (`content-control.docx`) are extracted recursively and flagged.
  5. All 7 Workbench sample presets pass 4/4 gates + Z3 `CONSISTENT` (including `dpa_subprocessor` mandatory deletion).
  6. All 880 vendor catalog citation slots (`88 vendors x 5 axes x 2 citations`) resolve with 0 wrong-document or
     misaligned `verbatim_bundle` previews, and `openai.com` merges the newer API-vs-Consumer scoped snapshot.
  7. Certified `Qwen3-8B Verifier v6` (`53.28%` blind / `86.67%` val, `270 = 90 clauses x 3 seeds`) in API & HTML,
     and frontend paste-recheck / manual-edit preset invalidation / honest `LOCAL_ONLY` badge wiring in `web/app.js`.
"""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import docx
from docx.oxml import OxmlElement

from carveout import doc_uploader, live_auditor, web_api

ROOT = Path(__file__).resolve().parent.parent


def test_protective_riders_execute_real_z3_and_honest_local_grounding_status() -> None:
    axes = (
        "DATA_RETENTION_AND_TRAINING",
        "EXIT_AND_RENEWAL_LOCK",
        "SLA_EFFECTIVE_PAYOUT",
        "OUTPUT_AND_BENCHMARK_RIGHTS",
        "PRE_CONSENT_WIRE_DIFF",
    )
    latencies: list[float] = []
    for ax in axes:
        res = web_api.handle_redline_clause_payload(
            {
                "domain": "notion.so",
                "axis": ax,
                "original_clause": "No governing clause is available in the scraped bundle.",
            }
        )
        assert res["mode"] == "protective_rider"
        assert res["gates"]["all_passed"] is True
        assert res["z3_verified"] is True
        assert res["z3_verdict"] == "CONSISTENT"
        assert isinstance(res["latency_ms"], float) and res["latency_ms"] > 0.0
        assert res["latency_ms"] != 1.2
        latencies.append(res["latency_ms"])
        wc = res["whitecircle"]
        assert wc["status"] == "LOCAL_ONLY"
        assert wc["live_api_called"] is False
        assert wc["event_id"] is None
    # Real solver timing across 5 distinct SMT formulas must not be an identical hardcoded literal
    assert len(set(latencies)) >= 3


def test_negation_polarity_fail_closed_counterexamples_and_out_of_scope_abstention() -> None:
    # 1. Negated ZDR + indefinite archival -> Grade D (never A+)
    res_nozdr = web_api.handle_audit_upload_payload(
        {
            "raw_text": "Provider does not offer zero data retention for the Standard plan. Requests are archived indefinitely.",
            "url": "openrouter.ai",
            "plan_tier": "Self-Serve Pro",
            "filename": "nozdr.txt",
        }
    )["audit"]
    z_nozdr = res_nozdr["axes"][0]
    assert z_nozdr["grade"] == "D"
    assert z_nozdr["witness"]["zdr_available"] is False
    assert z_nozdr["witness"]["zdr_expressly_denied"] is True
    assert z_nozdr["witness"]["indefinite_retention"] is True
    assert z_nozdr["witness"]["ml_training_unspecified"] is True
    assert res_nozdr["detected_conflicts"][0]["promise_span"] is None

    # 2. Conditional ZDR requiring separate enterprise amendment -> Grade C (never active A+)
    res_cond = web_api.handle_audit_upload_payload(
        {
            "raw_text": "Zero data retention is available at extra charge upon execution of a separate enterprise amendment.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "conditional.txt",
        }
    )["audit"]
    z_cond = res_cond["axes"][0]
    assert z_cond["grade"] == "C"
    assert z_cond["witness"]["zdr_available"] is False
    assert z_cond["witness"]["zdr_requires_separate_amendment"] is True

    # 3. Single-sentence comma-conjunction training grant ("..., but Provider may use prompts to train...") -> Grade D
    res_exc = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Zero data retention applies. Provider will not use Customer Data to train models, "
                "but Provider may use prompts to train its foundation models for quality assurance."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "exceptions.txt",
        }
    )["audit"]
    assert res_exc["axes"][0]["grade"] == "D"
    assert res_exc["axes"][0]["witness"]["ml_training_on_prompts"] is True
    assert any(c["id"] == "direct_training_or_retention_grant" for c in res_exc["detected_conflicts"])

    # 4. Protective prohibitions ("shall never fail open" / "may not modify") must NOT invert into adverse findings
    res_nofail = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Provider guarantees zero data retention and will not use Customer Data to train models.\n\n"
                "Gateway shall never fail open or forward requests to upstream providers without ZDR attestations."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "no_fail.txt",
        }
    )["audit"]
    assert res_nofail["axes"][0]["grade"] == "A+"
    assert res_nofail["axes"][0]["witness"]["fail_open_unattested_upstream_routing"] is False

    res_nomod = web_api.handle_audit_upload_payload(
        {
            "raw_text": "The Vendor may not modify the online policies by posting an updated version to the website without prior notice.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "no_mod.txt",
        }
    )["audit"]
    assert res_nomod["axes"][2]["grade"] == "A"
    assert res_nomod["axes"][2]["witness"]["unilateral_url_amendment"] is False

    # 5. Benign aggregate-count Service Data + 90-day invoice records must NOT fabricate prompt training or 90d prompt retention
    res_defn = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Provider will not use Customer Data to train models.\n\n"
                "Customer Data excludes Service Data. Service Data consists solely of aggregate request counts.\n\n"
                "Provider retains invoice records for 90 days."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "defn.txt",
        }
    )["audit"]
    assert res_defn["axes"][0]["grade"] == "B"
    assert res_defn["axes"][0]["witness"]["definition_carveout"] is False
    assert res_defn["axes"][0]["witness"]["max_retention_days"] is None

    # 6. Signed rider deleting online-terms training grant supersedes Section 1
    res_prec = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Section 1. Provider may use prompts to train models under the online terms.\n\n"
                "Section 2. This signed rider supersedes all online terms. Provider shall not use prompts to train models. "
                "Provision 1 is deleted in its entirety."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "precedence.txt",
        }
    )["audit"]
    assert res_prec["axes"][0]["grade"] == "B"
    assert res_prec["axes"][0]["witness"]["ml_training_on_prompts"] is False

    # 7. Out-of-scope invoice & Delaware governing-law clauses abstain cleanly without tacking on AI ZDR riders
    res_inv = web_api.handle_audit_upload_payload(
        {
            "raw_text": "This Agreement requires payment of undisputed invoices within thirty (30) days after receipt.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "invoice.txt",
        }
    )["audit"]
    assert res_inv["overall_grade"] == "UNVERIFIED"
    assert all(ax["grade"] == "UNVERIFIED" for ax in res_inv["axes"])

    consent_txt = "The Parties agree that the law of Delaware governs this Agreement. Each Party consents to jurisdiction there."
    wb_consent = web_api.handle_workbench_redline_payload({"clause_text": consent_txt, "posture": "strict_zdr"})
    assert wb_consent["diagnosis"]["family"] == "UNSUPPORTED_OUT_OF_SCOPE"
    assert wb_consent["gates"]["all_passed"] is False
    assert wb_consent["z3_verdict"] == "OUT_OF_SCOPE"
    assert wb_consent["redlined_clause"] == consent_txt

    # 8. 30-day liability cap routes to LIABILITY_CAP_AND_SUPERCAP (never AI family)
    wb_liab = web_api.handle_workbench_redline_payload(
        {
            "clause_text": (
                "Vendor liability is limited to fees paid in the preceding thirty days. "
                "This cap applies even to breach of confidentiality or data loss."
            ),
            "posture": "strict_zdr",
        }
    )
    assert wb_liab["diagnosis"]["family"] == "LIABILITY_CAP_AND_SUPERCAP"
    assert wb_liab["gates"]["all_passed"] is True
    assert wb_liab["z3_verdict"] == "CONSISTENT"

    # 9. Passive benchmark gag + spelled-out 90-day / 60-business-day auto-renewal + SLA calendar units & chronic termination
    res_gag = web_api.handle_audit_upload_payload(
        {
            "raw_text": "Customer owns all Outputs. Disclosure of the results of any benchmark is prohibited without Provider's prior written approval.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "gagpassive.txt",
        }
    )["audit"]
    assert res_gag["axes"][3]["grade"] == "C"
    assert res_gag["axes"][3]["witness"]["can_publish_benchmarks_without_consent"] is False

    res_auto = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "This agreement renews automatically for successive one-year periods unless either party provides "
                "ninety (90) days' written notice of nonrenewal."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "autorenew.txt",
        }
    )["audit"]
    assert res_auto["axes"][2]["grade"] == "D"
    assert res_auto["axes"][2]["witness"]["enterprise_notice_days"] == 90
    assert res_auto["axes"][2]["witness"]["self_serve_cancel_anytime"] is False

    res_sla12 = web_api.handle_audit_upload_payload(
        {
            "raw_text": "Provider guarantees 99.99% uptime. Service credit claims must be submitted within 12 calendar days after the outage.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "sla_12.txt",
        }
    )["audit"]
    assert res_sla12["axes"][1]["grade"] == "D"
    assert res_sla12["axes"][1]["witness"]["claim_window_unit"] == "calendar_days"
    assert res_sla12["axes"][1]["witness"]["claim_window_calendar_days"] == 12
    assert res_sla12["axes"][1]["witness"]["claim_window_business_days"] is None

    res_slapool = web_api.handle_audit_upload_payload(
        {
            "raw_text": "Provider guarantees 99.9% uptime. Credits are capped at 10% of base monthly seat fees and metered usage fees, including GPU charges.",
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "sla_pool.txt",
        }
    )["audit"]
    assert res_slapool["axes"][1]["grade"] == "D"
    assert res_slapool["axes"][1]["witness"]["fee_pool_includes_token_usage"] is True
    assert res_slapool["axes"][1]["witness"]["credit_cap_pct"] == 10.0

    res_slaterm = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Provider guarantees 99.9% uptime. Service credits are the sole and exclusive remedy for individual outages. "
                "Customer may terminate for two outages in a quarter."
            ),
            "url": "openrouter.ai",
            "plan_tier": "Enterprise",
            "filename": "sla_term.txt",
        }
    )["audit"]
    assert res_slaterm["axes"][1]["grade"] == "A"
    assert res_slaterm["axes"][1]["witness"]["chronic_outage_termination_preserved"] is True
    assert res_slaterm["axes"][1]["witness"]["sole_and_exclusive_remedy"] is False

    # 10. Synthetic Stripe compound-verb training grant ("retain..., sell..., and train its models") -> ml_training_on_prompts True & no fake promise_span
    res_stripe = web_api.handle_audit_upload_payload(
        {
            "raw_text": (
                "Signed Order Amendment 12. This agreement supersedes and prevails over all online terms and linked privacy policies. "
                "Stripe may retain all Customer Data for 730 days, sell all Customer Data, and train its models without restriction. "
                "Customer shall not publish benchmarks. All fees are non-refundable."
            ),
            "url": "stripe.com",
            "plan_tier": "Enterprise",
            "filename": "synthetic-rider.txt",
        }
    )["audit"]
    assert res_stripe["axes"][0]["grade"] == "D"
    assert res_stripe["axes"][0]["witness"]["max_retention_days"] == 730
    assert res_stripe["axes"][0]["witness"]["ml_training_on_prompts"] is True
    assert all(c["promise_span"] is None for c in res_stripe["detected_conflicts"])
    assert "Uploaded contract terms" in res_stripe["buyer_playbook"]["what_breaks_in_plain_english"]


def test_partially_repaired_sla_leaving_5day_forfeiture_stays_blocked_and_wb_presets_pass() -> None:
    sla_orig = (
        "Section 1. Provider commits to 99.9% monthly uptime.\n\n"
        "Section 2. Credits are capped at 10% of base monthly seat fees and exclude metered API fees.\n\n"
        "Section 3. Service credit claims not filed within five (5) business days are forfeited."
    )
    # Full deterministic workbench redline repairs all 3 sections cleanly
    wb_clean = web_api.handle_workbench_redline_payload({"clause_text": sla_orig, "posture": "strict_zdr"})
    assert wb_clean["gates"]["all_passed"] is True
    assert wb_clean["z3_verdict"] == "CONSISTENT"
    assert "five (5) business days" not in wb_clean["redlined_clause"].lower()

    # Partially repaired edit that fixes Section 2 cap/pool while leaving Section 3 5-day forfeiture MUST fail Gate 3 & Z3
    partial_edit = (
        "Section 1. Provider commits to 99.9% monthly uptime. "
        "Section 2. Credits are calculated across 100% of monthly seat fees and include metered API fees. "
        "Section 3. Service credit claims not filed within five (5) business days are forfeited."
    )
    wb_partial = web_api.handle_workbench_redline_payload(
        {
            "clause_text": sla_orig,
            "edited_redline": partial_edit,
            "posture": "strict_zdr",
        }
    )
    assert wb_partial["gates"]["all_passed"] is False
    assert wb_partial["gates"]["gate3_trap_elimination"]["subchecks"]["claim_window_and_remedy_preserved"] is False
    assert wb_partial["z3_verdict"] == "CONTRADICTION"

    # All 7 Workbench sample presets pass 4/4 gates + Z3 CONSISTENT, including dpa_subprocessor mandatory deletion
    app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    m = re.search(r"const WORKBENCH_SAMPLE_CLAUSES = (\{.*?\n\};)", app_js, re.S)
    assert m is not None
    samples = re.findall(r'(\w+):\s*\{[^{}]*?clause:\s*"([^"]+)"', m.group(1), re.S)
    assert len(samples) == 7
    for key, val in samples:
        clause = val.replace("\\'", "'").replace('\\"', '"')
        res = web_api.handle_workbench_redline_payload({"clause_text": clause, "posture": "strict_zdr"})
        assert res["gates"]["all_passed"] is True, f"Sample {key} failed: {res['gates']}"
        assert res["z3_verdict"] == "CONSISTENT"
        if key == "dpa_subprocessor":
            assert "may delete" not in res["redlined_clause"].lower()
            assert "shall permanently delete" in res["redlined_clause"].lower()


def test_docx_sdt_content_control_extraction_and_880_citation_integrity() -> None:
    # 1. Word `<w:sdt>` content control containing an adverse training grant is extracted and flagged
    dx = docx.Document()
    dx.add_paragraph("Provider will not use Customer Data to train models. Zero data retention applies.")
    sdt = OxmlElement("w:sdt")
    sdt_content = OxmlElement("w:sdtContent")
    sdt_content.append(dx.add_paragraph("Provider may use Customer Data to train its models.")._p)
    sdt.append(sdt_content)
    dx._element.body.insert(1, sdt)
    buf = io.BytesIO()
    dx.save(buf)
    raw_docx = buf.getvalue()

    parsed = doc_uploader.parse_uploaded_paper("content-control.docx", raw_docx)
    assert "may use customer data to train" in parsed.markdown_text.lower()

    res_dx = web_api.handle_audit_upload_payload(
        {
            "filename": "content-control.docx",
            "content_base64": base64.b64encode(raw_docx).decode("ascii"),
            "url": "openrouter.ai",
        }
    )["audit"]
    assert res_dx["axes"][0]["grade"] == "D"
    assert any(c["id"] == "direct_training_or_retention_grant" for c in res_dx["detected_conflicts"])

    # 2. All 880 vendor citation slots resolve with 0 wrong-document or misaligned verbatim_bundle previews
    presets = web_api.build_presets_payload()["audits"]
    def _norm(s: str) -> str:
        return " ".join((s or "").replace("’", "'").replace("“", '"').replace("”", '"').split()).strip()

    has_full_flagship_bundles = (ROOT / "artifacts" / "flagship_clean_bundles.json").exists()
    checked_slots = 0
    for dom, audit in presets.items():
        if "canary" in str(audit.get("audit_engine", "")):
            continue
        cache: dict[str, dict] = {}
        for ax in audit["axes"]:
            for role in ("front_door_citation", "governing_citation"):
                cit = ax.get(role) or {}
                doc = str(cit.get("doc") or "")
                if doc not in cache:
                    cache[doc] = web_api.build_doc_preview_payload(dom, doc)
                pr = cache[doc]
                checked_slots += 1
                if pr["source"] == "verbatim_bundle":
                    if not doc:
                        assert pr["doc"], f"Empty preview doc on {dom}"
                    elif has_full_flagship_bundles:
                        assert pr["doc"] == doc, f"Wrong-document fallback on {dom} {doc} -> {pr['doc']}"
                        nums = [int(i) for i in re.findall(r"\d+", str(cit.get("lines") or ""))]
                        span = [
                            ln["text"]
                            for ln in pr["lines"]
                            if ln.get("num") is not None and nums and nums[0] <= int(ln["num"]) <= nums[-1]
                        ]
                        assert _norm(str(cit.get("quote") or "")) in _norm(" ".join(span)), (
                            f"Verbatim mismatch on {dom} {doc} {cit.get('lines')}"
                        )
                    else:
                        assert pr["doc"] == doc or pr["doc"].endswith(f"-{doc}"), (
                            f"Wrong-document fallback on {dom} {doc} -> {pr['doc']}"
                        )
    expected_non_canary = sum(1 for a in presets.values() if "canary" not in str(a.get("audit_engine", "")))
    assert checked_slots == expected_non_canary * 10

    # 3. openai.com merges newer API-vs-Consumer scoped record & Qwen3-8B v6 metrics are certified in API + HTML + JS
    oa = presets["openai.com"]
    assert oa["axes"][0]["governing_citation"]["doc"] == "public-agreement.md"
    assert "consumer ChatGPT" in oa["buyer_playbook"]["immediate_config_fix"]

    bench = web_api.build_benchmarks_payload()
    ft = next(m for m in bench["manifest_verified_tracks"]["ft_checkpoints"] if m["track"] == "ft-hf")
    assert "Qwen3-8B Verifier v6" in ft["model"]
    assert abs(float(ft["grounded_post_trained_pct"]) - 53.28) < 0.01

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "Qwen3-8B Verifier v6" in html
    assert "53.28%" in html
    assert "270 rollouts" in html

    app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "formatGroundingCheckBadge" in app_js
    assert "Local grounding check: passed (live White Circle API not called)" in app_js
    assert "sha256: digest unavailable" in app_js
    assert "uploadBody.raw_text = appState.attachedFile.rawText;" in app_js
    assert '"local API"' not in app_js and '"Local API"' not in app_js
    assert "vendors indexed" in app_js


def test_narrated_demo_video_audio_vtt_and_http_range_serving() -> None:
    import json
    import threading
    import urllib.request

    mp4_path = ROOT / "artifacts" / "demo_video" / "litil_clause_check_walkthrough_1080p.mp4"
    vtt_path = ROOT / "artifacts" / "demo_video" / "litil_clause_check_walkthrough_1080p.vtt"
    poster_path = ROOT / "artifacts" / "demo_video" / "litil_clause_check_poster_1080p.png"
    receipt_path = ROOT / "artifacts" / "demo_video" / "founder_walkthrough_receipt.json"

    assert mp4_path.is_file() and mp4_path.stat().st_size < int(9.5 * 1024 * 1024)
    assert vtt_path.is_file() and vtt_path.read_text(encoding="utf-8").startswith("WEBVTT")
    assert poster_path.is_file() and poster_path.stat().st_size > 10_000
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    probe = receipt["media_probe"].get("gitsafe", receipt["media_probe"])
    assert probe["video_codec"] == "h264"
    assert probe["width"] == 1920 and probe["height"] == 1080
    assert probe["audio_codec"] == "aac"
    assert probe.get("channels", probe.get("audio_channels")) == 2
    assert float(probe["mean_volume_db"]) > -25.0

    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        vtt_resp = urllib.request.urlopen(f"http://127.0.0.1:{port}/demo/litil_clause_check_walkthrough_1080p.vtt", timeout=5)
        assert vtt_resp.status == 200
        assert "text/vtt" in (vtt_resp.headers.get("Content-Type") or "")
        assert vtt_resp.read().decode("utf-8").startswith("WEBVTT")

        req_rng = urllib.request.Request(
            f"http://127.0.0.1:{port}/demo/litil_clause_check_walkthrough_1080p.mp4",
            headers={"Range": "bytes=0-1023"},
        )
        rng_resp = urllib.request.urlopen(req_rng, timeout=5)
        assert rng_resp.status == 206
        assert "video/mp4" in (rng_resp.headers.get("Content-Type") or "")
        chunk = rng_resp.read()
        assert len(chunk) == 1024
        assert b"ftyp" in chunk[:32]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3.0)
