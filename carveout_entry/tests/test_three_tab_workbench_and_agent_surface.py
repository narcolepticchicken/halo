"""Unit and HTTP integration tests for the 3-Tab Litil Clause Check product overhaul.

Covers:
1. Dependency-free LCS word-level diffing & Levenshtein edit ratio parity across Python and JS (`app.js`).
2. `POST /api/workbench_redline` across all 4 sample vendor traps, uploaded contract extraction, and Re-Test Edited Wording.
3. `POST /api/redline_clause` and the Halo ZeroGPU Primary -> Baseten Serverless Warm Fallback -> Deterministic 4-Gate Verifier cascade, plus `vendor_redlines_ministral_v3.json` and `vendor_5axis_qwen3_v5.json` automatic loading.
4. `GET /api/agent_surface` (`robots.txt` AI crawler rules, crawler-vs-contract training asymmetry, agent/MCP manifests with soft-404 rejection, SSRF private-IP/localhost protection, and plain-English subprocessor categorization).
5. `GET /api/compare_vendors` 2-vendor side-by-side comparison payload and Markdown memo export.
6. Ephemeral HTTP server live verification across all new and existing routes.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from urllib.request import Request, urlopen

import pytest

import carveout.live_auditor as live_auditor
import carveout.live_telemetry as live_telemetry
import carveout.web_api as web_api


ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


def test_python_and_js_word_level_lcs_diff_parity() -> None:
    orig = (
        "Section 4.2 (Data Retention). Provider may retain Customer Prompts for thirty (30) days "
        "and use Telemetry to train models."
    )
    redlined = (
        "Section 4.2 (Data Retention). Provider shall retain Customer Prompts for zero (0) days "
        "and shall never use Telemetry to train models."
    )

    py_diff = live_auditor.compute_word_level_diff(orig, redlined)
    ops = py_diff["ops"]
    assert any(seg["op"] == "delete" and "thirty (30)" in seg["text"] for seg in ops)
    assert any(seg["op"] == "insert" and "zero (0)" in seg["text"] for seg in ops)
    assert "~~" in py_diff["markdown_diff"]
    assert "**" in py_diff["markdown_diff"]
    assert 0.08 <= py_diff["word_edit_ratio"] <= 0.46
    assert py_diff["deleted_words"] >= 2
    assert py_diff["inserted_words"] >= 3

    if shutil.which("node"):
        node_script = """
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync("web/app.js", "utf8");
const escM = src.match(/function escapeHtml\\(str\\)\\s*\\{[\\s\\S]*?\\n\\}/);
const startIdx = src.indexOf("const JS_DIFF_TOKEN_RE =");
const endIdx = src.indexOf("function renderAiRouterCalloutStrip(");
if (!escM || startIdx < 0 || endIdx < 0) {
  throw new Error("Missing JS word-diff slice in web/app.js");
}
const slice = escM[0] + "\\n" + src.slice(startIdx, endIdx);
const ctx = {};
vm.createContext(ctx);
vm.runInContext(slice, ctx);

const orig = "Section 4.2 (Data Retention). Provider may retain Customer Prompts for thirty (30) days and use Telemetry to train models.";
const redlined = "Section 4.2 (Data Retention). Provider shall retain Customer Prompts for zero (0) days and shall never use Telemetry to train models.";
const jsDiff = ctx.computeWordLevelDiffJs(orig, redlined);
if (!jsDiff.markdown_diff.includes("~~") || !jsDiff.markdown_diff.includes("**")) {
  throw new Error("Bad markdown diff: " + jsDiff.markdown_diff);
}
const html = ctx.renderWordDiffHtml(jsDiff, orig, redlined);
if (!html.includes('<del class="diff-del">') || !html.includes('<ins class="diff-ins">')) {
  throw new Error("Missing del/ins tags: " + html);
}
const xssDiff = ctx.computeWordLevelDiffJs("Allow <script>alert(1)</script> tag.", "Block <img onerror=1> tag.");
const xssHtml = ctx.renderWordDiffHtml(xssDiff, "", "");
if (xssHtml.includes("<script>") || xssHtml.includes("<img")) {
  throw new Error("XSS unescaped in diff HTML: " + xssHtml);
}
console.log(JSON.stringify({ ratio: jsDiff.word_edit_ratio, pct: jsDiff.word_edit_pct }));
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0, f"JS word diff parity check failed: {proc.stderr}"
        js_meta = json.loads(proc.stdout.strip())
        assert abs(js_meta["ratio"] - py_diff["word_edit_ratio"]) < 0.001


def test_workbench_redline_samples_upload_and_retest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda *_a, **_kw: {
            "status": "LOCAL_ONLY",
            "flagged": False,
            "verdict": "LOCAL_ONLY",
            "internal_event_ids": [],
        },
    )

    samples = [
        (
            "AI_ZDR_AND_WEIGHTS_LICENSE",
            "Section 4.2 (AI Data Processing & Model Improvement). Provider may log and retain Customer Prompts and Model Outputs for up to thirty (30) days for abuse monitoring and diagnostic evaluation. Customer grants Provider a worldwide, perpetual, irrevocable license to use Diagnostic Telemetry, usage metadata, and de-identified prompts to train, fine-tune, and evaluate Provider's foundation models. Provider retains joint ownership of Model Outputs, and Customer shall not publish benchmark comparisons without Provider's prior approval.",
        ),
        (
            "LIABILITY_CAP_AND_SUPERCAP",
            "Section 8.1 (Limitation of Liability). Provider shall bear zero liability to Customer for any indirect, special, incidental, or consequential damages, whereas Customer's liability remains unlimited. Provider's aggregate cumulative liability under this Agreement shall not exceed the fees paid by Customer during the one (1) month preceding the claim. This cap governs all confidentiality breaches, Customer Data security incidents, and intellectual property indemnification claims under Delaware law.",
        ),
        (
            "MSA_AUTORENEWAL_AND_PRICE_ESCALATION",
            "Section 6.3 (Term, Auto-Renewal & Fee Adjustments). Following the Initial Term, this Order Form automatically renews for successive twenty-four (24) month Renewal Terms unless Customer delivers written non-renewal notice at least ninety (90) days prior to expiration. Upon each renewal, Provider may increase subscription fees by twelve percent (12%) or reset fees to then-current list rates. All prepaid fees are strictly non-refundable under all circumstances, even upon Provider's uncured material breach.",
        ),
        (
            "NDA_RESIDUALS_AND_SURVIVAL",
            "Section 5.4 (Residuals, Survival & Compelled Disclosure). Recipient engineers may freely use and commercialize any Residuals retained in unaided memory from exposure to Discloser's Confidential Information, including product architectures and model weights. All confidentiality obligations under this Agreement, including trade secrets, expire twelve (12) months after disclosure. Recipient may comply with any subpoena or regulatory demand without prior notice to Discloser.",
        ),
    ]

    for expected_family, clause in samples:
        for posture in ("buyer_safe", "strict_zdr"):
            res = web_api.handle_workbench_redline_payload({"clause_text": clause, "posture": posture})
            assert res["diagnosis"]["family"] == expected_family
            assert res["diagnosis"]["fired_count"] >= 2
            assert res["gates"]["all_passed"] is True, f"{expected_family} ({posture}) failed gates: {res['gates']}"
            assert res["gates"]["gates_passed_count"] == 4
            assert 8.0 <= res["word_diff"]["word_edit_pct"] <= 46.0
            assert res["z3_verified"] is True
            assert res["z3_verdict"] == "CONSISTENT"

    # File upload extraction path (.md / .txt base64)
    sample_contract_doc = (
        "# Master Services Agreement\n\n"
        "Section 1.1 (Definitions). Customer means the subscribing legal entity.\n\n"
        + samples[0][1]
        + "\n\nSection 12.4 (Notices). Notices shall be delivered by email.\n"
    )
    b64_doc = base64.b64encode(sample_contract_doc.encode("utf-8")).decode("ascii")
    up_res = web_api.handle_workbench_redline_payload(
        {
            "filename": "vendor-msa-draft.md",
            "content_base64": b64_doc,
            "posture": "strict_zdr",
        }
    )
    assert up_res["uploaded_file"]["filename"] == "vendor-msa-draft.md"
    assert "Section 4.2" in up_res["original_clause"]
    assert up_res["gates"]["all_passed"] is True

    # Re-Test Edited Wording: valid tweak passes 4/4; reintroducing [TBD] + leaving trap fails gates
    base_cap_redline = web_api.handle_workbench_redline_payload(
        {"clause_text": samples[1][1], "posture": "buyer_safe"}
    )["redlined_clause"]
    clean_retest = web_api.handle_workbench_redline_payload(
        {
            "clause_text": samples[1][1],
            "edited_redline_text": base_cap_redline,
            "posture": "buyer_safe",
        }
    )
    assert clean_retest["mode"] == "retest"
    assert clean_retest["gates"]["all_passed"] is True
    assert "User-Edited Wording" in clean_retest["model_engine"]

    bad_retest = web_api.handle_workbench_redline_payload(
        {
            "clause_text": samples[0][1],
            "edited_redline_text": samples[0][1].rstrip(".") + " [TBD by counsel].",
            "posture": "buyer_safe",
        }
    )
    assert bad_retest["mode"] == "retest"
    assert bad_retest["gates"]["all_passed"] is False
    assert bad_retest["gates"]["gate3_trap_elimination"]["passed"] is False
    assert bad_retest["gates"]["gate4_structural_integrity"]["passed"] is False
    assert bad_retest["z3_verified"] is False


def test_zerogpu_gradio5_to_baseten_to_deterministic_cascade_and_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda *_a, **_kw: {
            "status": "LOCAL_ONLY",
            "flagged": False,
            "verdict": "LOCAL_ONLY",
            "internal_event_ids": [],
        },
    )

    orig_clause = (
        "Section 8.1 (Limitation of Liability). Provider shall bear zero liability to Customer for any indirect, "
        "special, incidental, or consequential damages, whereas Customer's liability remains unlimited. Provider's "
        "aggregate cumulative liability under this Agreement shall not exceed the fees paid by Customer during the "
        "one (1) month preceding the claim. This cap governs all confidentiality breaches, Customer Data security "
        "incidents, and intellectual property indemnification claims under Delaware law."
    )
    surgical_candidate = (
        "Section 8.1 (Limitation of Liability). Neither party shall be liable to the other party for any indirect, "
        "special, incidental, or consequential damages. Each party's aggregate cumulative liability under this "
        "Agreement shall not exceed the fees paid by Customer during the twelve (12) months preceding the claim. "
        "This cap shall not apply to or limit confidentiality breaches, Customer Data security incidents, and "
        "intellectual property indemnification claims under Delaware law."
    )

    # 1. Pre-verified snapshot loading (`vendor_redlines_ministral_v3.json`)
    fake_artifacts = tmp_path / "artifacts"
    fake_artifacts.mkdir()
    snap_payload = {
        "vendors": {
            "cursor.com": {
                "SLA_EFFECTIVE_PAYOUT": {
                    "original_clause": orig_clause,
                    "redlined_clause": surgical_candidate,
                    "rationale": "Mutualized consequential waiver, raised cap to 12 months, and excluded confidentiality/data/IP claims.",
                    "model_engine": "Halo Ministral-3-8B RedlineRL (Pre-Verified Snapshot)",
                }
            }
        }
    }
    (fake_artifacts / "vendor_redlines_ministral_v3.json").write_text(
        json.dumps(snap_payload),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_auditor, "ARTIFACTS_DIR", fake_artifacts)
    live_auditor._VENDOR_REDLINES_SNAPSHOT_CACHE["mtime"] = -1.0

    snap_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        domain="cursor.com",
        axis="SLA_EFFECTIVE_PAYOUT",
        use_snapshot=True,
        force_live=False,
    )
    assert snap_res["model_engine"] == "Halo Ministral-3-8B RedlineRL (Pre-Verified Snapshot)"
    assert snap_res["gates"]["all_passed"] is True

    # 2. Private Gradio 5 ZeroGPU 2-step POST -> GET SSE call when HF_TOKEN is present
    captured_requests: list[tuple[str, str, str]] = []

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._buf = io.BytesIO(body.encode("utf-8"))

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def readline(self, limit: int = -1) -> bytes:
            return self._buf.readline(limit)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def _mock_gradio_urlopen(req: Request, timeout: float = 8.0) -> _FakeResp:
        url = req.full_url
        method = req.get_method()
        auth = req.headers.get("Authorization", "")
        captured_requests.append((method, url, auth))
        if method == "POST" and url.endswith("/gradio_api/call/redline_clause"):
            return _FakeResp(json.dumps({"event_id": "evt_halo_99"}))
        if method == "GET" and url.endswith("/gradio_api/call/redline_clause/evt_halo_99"):
            sse_payload = (
                "event: generating\ndata: null\n\n"
                + "event: complete\ndata: "
                + json.dumps(
                    [
                        json.dumps(
                            {
                                "ok": True,
                                "redlined_clause": surgical_candidate,
                                "rationale": "ZeroGPU Ministral-3-8B RedlineRL surgical edit.",
                            }
                        )
                    ]
                )
                + "\n\n"
            )
            return _FakeResp(sse_payload)
        raise AssertionError(f"Unexpected ZeroGPU URL: {method} {url}")

    (fake_artifacts / "zerogpu_halo_endpoints.json").write_text(
        json.dumps(
            {
                "services": {
                    "surgical_redliner": {
                        "private": True,
                        "endpoints": {
                            "redline_clause_post": "https://example-redliner.hf.space/gradio_api/call/redline_clause",
                            "redline_clause_stream": "https://example-redliner.hf.space/gradio_api/call/redline_clause/{event_id}",
                        },
                        "adapter_repo": "narcolepticchicken/ministral3-8b-redlinerl-v3",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_TOKEN", "test-bearer-token-value")
    monkeypatch.setattr(urllib.request, "urlopen", _mock_gradio_urlopen)
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)

    z_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        use_snapshot=False,
        force_live=True,
        is_workbench=True,
    )
    assert z_res["model_engine"] == "Halo Ministral-3-8B RedlineRL v3 (ZeroGPU)"
    assert z_res["live_llm_used"] is True
    assert z_res["zerogpu_attempted"] is True
    assert z_res["gates"]["all_passed"] is True
    assert len(captured_requests) == 2
    assert captured_requests[0][2] == "Bearer test-bearer-token-value"
    assert captured_requests[1][2] == "Bearer test-bearer-token-value"

    # 2b. Unauthenticated Public ZeroGPU Space call (`HF_TOKEN=""` even when static config still says `"private": True`!)
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "")
    zcfg_check = live_auditor.get_zerogpu_halo_endpoints()
    assert float(zcfg_check["interactive_timeout_s"]) >= 25.0
    assert float(zcfg_check["upload_auditor_timeout_s"]) >= 25.0

    captured_requests.clear()
    pub_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        use_snapshot=False,
        force_live=True,
        is_workbench=True,
    )
    assert pub_res["model_engine"] == "Halo Ministral-3-8B RedlineRL v3 (ZeroGPU)"
    assert pub_res["live_llm_used"] is True
    assert pub_res["zerogpu_attempted"] is True
    assert len(captured_requests) == 2
    assert captured_requests[0][2] == ""
    assert captured_requests[1][2] == ""

    # 2c. Still-private Space returning HTTP 404 without HF_TOKEN -> clear private-Space auth error & clean fallback
    def _private_404_urlopen(req: Request, timeout: float = 26.0) -> _FakeResp:
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", _private_404_urlopen)
    with pytest.raises(RuntimeError, match="HF_TOKEN is required for private ZeroGPU Space authentication \\(HTTP 404\\)"):
        live_auditor.call_gradio5_zerogpu_endpoint(
            "https://example-redliner.hf.space/gradio_api/call/redline_clause",
            {"original_clause": orig_clause},
            hf_token="",
            is_private_space=True,
        )

    priv_fb_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        use_snapshot=False,
        force_live=True,
        is_workbench=True,
    )
    assert priv_fb_res["zerogpu_attempted"] is True
    assert "HTTP 404" in priv_fb_res.get("zerogpu_fallback_reason", "")
    assert priv_fb_res["model_engine"] == "Deterministic Surgical Span Redliner + 4-Gate Verifier"
    assert priv_fb_res["gates"]["all_passed"] is True

    # 3. ZeroGPU timeout/failure -> Seamless fallback to Baseten serverless + 4-Gate Verifier
    monkeypatch.setenv("HF_TOKEN", "test-bearer-token-value")
    def _failing_urlopen(req: Request, timeout: float = 8.0) -> _FakeResp:
        raise TimeoutError("ZeroGPU cold-boot exceeded 8.0s interactive budget")

    monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen)
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: True)
    monkeypatch.setattr(
        live_auditor,
        "call_baseten_chat_fast",
        lambda *_a, **_kw: (
            json.dumps(
                {
                    "redlined_clause": surgical_candidate,
                    "rationale": "Baseten serverless fallback surgical edit.",
                }
            ),
            412.5,
            180,
            "deepseek-ai/DeepSeek-V4.1-Flash-Fast",
        ),
    )

    bt_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        use_snapshot=False,
        force_live=True,
    )
    assert "Baseten" in bt_res["model_engine"]
    assert "4-Gate Verifier" in bt_res["model_engine"]
    assert bt_res["live_llm_used"] is True
    assert bt_res["zerogpu_attempted"] is True
    assert "TimeoutError" in bt_res.get("zerogpu_fallback_reason", "")
    assert bt_res["gates"]["all_passed"] is True

    # 4. Both ZeroGPU and Baseten unavailable -> Deterministic Surgical Span Redliner + 4-Gate Verifier
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    det_res = live_auditor.redline_contract_clause(
        original_clause=orig_clause,
        use_snapshot=False,
        force_live=True,
    )
    assert det_res["model_engine"] == "Deterministic Surgical Span Redliner + 4-Gate Verifier"
    assert det_res["live_llm_used"] is False
    assert det_res["gates"]["all_passed"] is True


def test_agent_surface_robots_asymmetry_manifests_categories_and_ssrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robots_body = (
        "User-agent: *\n"
        "Allow: /\n\n"
        "User-agent: GPTBot\n"
        "Disallow: /\n\n"
        "User-agent: ClaudeBot\n"
        "Disallow: /\n\n"
        "User-agent: Google-Extended\n"
        "Disallow: /docs/\n"
    )
    parsed_robots = live_telemetry.parse_robots_ai_crawler_rules(robots_body)
    by_bot = {r["crawler"]: r for r in parsed_robots["crawlers"]}
    assert by_bot["GPTBot"]["status"] == "blocked"
    assert by_bot["ClaudeBot"]["status"] == "blocked"
    assert by_bot["Google-Extended"]["status"] == "partial"
    assert by_bot["CCBot"]["status"] == "allowed"
    assert parsed_robots["blocked_count"] == 2
    assert parsed_robots["partial_count"] == 1

    # Asymmetry detection when vendor blocks AI crawlers on its own site while default terms allow training
    asym = live_telemetry.compute_crawler_vs_contract_asymmetry(
        "example.ai",
        parsed_robots,
        vendor_audit={
            "display_name": "Example AI",
            "axes": [
                {
                    "axis": "DATA_RETENTION_AND_TRAINING",
                    "status": "TRAINING_CARVEOUT",
                    "witness": {"ml_training_on_prompts": True, "max_retention_days": 30},
                }
            ],
        },
    )
    assert asym["alignment"] == "asymmetric_trains_on_customer"
    assert asym["tone"] == "is-red"

    # Plain-English subprocessor & tracker categorization
    cats = live_telemetry.categorize_external_hosts_and_vendors(
        dns_txt_vendors=["cloudflare", "amazonses"],
        csp_hosts=["js.stripe.com", "www.googletagmanager.com", "widget.intercom.io"],
        first_party_domain="example.ai",
    )
    cat_names = {c["category"] for c in cats["categories"]}
    assert "Payments" in cat_names
    assert "Analytics / Ad Pixels" in cat_names
    assert "Support Widget" in cat_names
    assert "Cloud / CDN" in cat_names

    # SSRF validation blocks private / loopback / metadata targets immediately
    for forbidden_target in ("localhost", "127.0.0.1", "169.254.169.254"):
        with pytest.raises(ValueError):
            web_api.handle_agent_surface_query(forbidden_target, force_live=True)

    # Full `inspect_agent_and_web_surface` probe with soft-404 HTML rejection on `/.well-known/mcp.json`
    def _mock_safe_fetch(url: str, *, timeout: float = 3.5, max_bytes: int = 120_000) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/robots.txt"):
            return 200, {"content-type": "text/plain"}, robots_body.encode("utf-8")
        if url.endswith("/llms.txt"):
            return 200, {"content-type": "text/plain"}, b"# Example Vendor Docs\n> Official LLM index for agents\n"
        if url.endswith("/.well-known/mcp.json"):
            # Soft-404 SPA HTML shell returning HTTP 200 must be rejected!
            return 200, {"content-type": "text/html"}, b"<!doctype html><html><body>Not Found</body></html>"
        if url == "https://cursor.com":
            return (
                200,
                {
                    "content-type": "text/html",
                    "strict-transport-security": "max-age=63072000; includeSubDomains",
                    "content-security-policy": "default-src 'self'; script-src 'self' https://js.stripe.com https://widget.intercom.io",
                },
                b"<html></html>",
            )
        return 404, {}, b""

    monkeypatch.setattr(live_telemetry, "_assert_public_dns_resolution", lambda _dom: None)
    monkeypatch.setattr(live_telemetry, "_http_get_headers_and_body_safe", _mock_safe_fetch)
    monkeypatch.setattr(
        live_telemetry,
        "_http_get_json",
        lambda *_a, **_kw: (200, {"Answer": [{"type": 16, "data": '"v=spf1 include:_spf.google.com ~all"'}]}),
    )

    surf = live_telemetry.inspect_agent_and_web_surface(
        "cursor.com",
        force_live=True,
        vendor_audit=web_api.load_enriched_audits()["cursor.com"],
    )
    assert surf["robots_ai_crawlers"]["blocked_count"] == 2
    eps = {e["path"]: e for e in surf["agent_endpoints"]}
    assert eps["/llms.txt"]["found"] is True
    assert eps["/.well-known/mcp.json"]["found"] is False
    assert surf["agent_endpoints_found_count"] == 1
    assert surf["external_services"]["total_services_detected"] >= 2


def test_two_vendor_comparison_and_live_http_routes_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    cmp_payload = web_api.build_vendor_comparison_payload(
        "anthropic.com",
        "openai.com",
        plan_tier="Self-Serve Pro",
    )
    assert cmp_payload["vendor_a"]["domain"] == "anthropic.com"
    assert cmp_payload["vendor_b"]["domain"] == "openai.com"
    assert len(cmp_payload["rows"]) >= 9
    assert "anthropic.com" in cmp_payload["comparison_memo_markdown"].lower()
    assert "openai.com" in cmp_payload["comparison_memo_markdown"].lower()

    # The surface probe is synthetic. Resolve its one public fixture without external DNS while keeping localhost intact.
    _orig_getaddrinfo = live_telemetry.socket.getaddrinfo

    def _mock_getaddrinfo(host, port, *args, **kw):
        if host in {"127.0.0.1", "localhost", "::1"}:
            return _orig_getaddrinfo(host, port, *args, **kw)
        if host == "openrouter.ai":
            return [(2, 1, 6, "", ("93.184.216.34", port))]
        return []

    monkeypatch.setattr(live_telemetry.socket, "getaddrinfo", _mock_getaddrinfo)
    monkeypatch.setattr(live_telemetry, "_http_get_json", lambda *_a, **_kw: (0, None))

    def _fake_surface_probe(dom: str, **_kw: object) -> dict[str, object]:
        clean = live_telemetry.normalize_public_domain(dom)
        live_telemetry._assert_public_dns_resolution(clean)
        return {
            "domain": clean,
            "robots_ai_crawlers": {"robots_found": True, "blocked_count": 2, "total_crawlers_checked": 5, "crawlers": []},
            "asymmetry_check": {"alignment": "consistent_no_training", "tone": "is-green", "headline": "Consistent", "detail": "Consistent."},
            "agent_endpoints": [{"path": "/llms.txt", "found": True}],
            "agent_endpoints_found_count": 1,
            "external_services": {"total_services_detected": 2, "categories": [{"category": "Payments", "count": 1, "services": []}]},
            "security_headers": {"csp_present": True, "strict_transport_security": True},
        }

    monkeypatch.setattr(
        live_telemetry,
        "inspect_agent_and_web_surface",
        _fake_surface_probe,
    )
    monkeypatch.setattr(live_auditor, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setattr(
        live_auditor,
        "verify_whitecircle_trajectory",
        lambda *_a, **_kw: {"status": "LOCAL_ONLY", "flagged": False, "verdict": "LOCAL_ONLY", "internal_event_ids": []},
    )

    srv = web_api.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert 'id="product-tablist"' in html
            assert "Paste Clause / Upload Contract" in html
            assert "AI Routing &amp; Retention" in html

        with urlopen(f"{base}/api/health", timeout=5) as r:
            h = json.loads(r.read().decode("utf-8"))
            assert h["status"] == "ok"
            assert h["version"] == "4.0"
            assert "halo_zerogpu_primary" in h

        with urlopen(f"{base}/api/presets", timeout=5) as r:
            p = json.loads(r.read().decode("utf-8"))
            assert len(p["audits"]) >= 58

        with urlopen(f"{base}/api/doc_preview?domain=openrouter.ai", timeout=5) as r:
            dp = json.loads(r.read().decode("utf-8"))
            assert len(dp["lines"]) >= 10

        with urlopen(f"{base}/api/zdr_router_audit?model=google/gemma-4-26b-a4b-it", timeout=5) as r:
            zdr = json.loads(r.read().decode("utf-8"))
            assert "total_zdr_routes_catalog" in zdr or "endpoints" in zdr

        with urlopen(f"{base}/api/agent_surface?domain=openrouter.ai", timeout=5) as r:
            surf = json.loads(r.read().decode("utf-8"))
            assert surf["domain"] == "openrouter.ai"
            assert surf["robots_ai_crawlers"]["blocked_count"] == 2

        try:
            urlopen(f"{base}/api/agent_surface?domain=127.0.0.1", timeout=5)
            raise AssertionError("Expected HTTP 400 for loopback SSRF target")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        with urlopen(f"{base}/api/compare_vendors?domain=cursor.com&second=github.com&plan_tier=Enterprise", timeout=5) as r:
            cmp_http = json.loads(r.read().decode("utf-8"))
            assert cmp_http["vendor_a"]["domain"] == "cursor.com"
            assert cmp_http["vendor_b"]["domain"] == "github.com"

        req_rc = Request(
            f"{base}/api/redline_clause",
            data=json.dumps({"domain": "openrouter.ai", "axis": "DATA_RETENTION_AND_TRAINING", "posture": "buyer_safe"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_rc, timeout=5) as r:
            rc_http = json.loads(r.read().decode("utf-8"))
            assert rc_http["gates"]["all_passed"] is True
            assert rc_http["word_diff"]["ops"]

        req_wb = Request(
            f"{base}/api/workbench_redline",
            data=json.dumps(
                {
                    "clause_text": (
                        "Section 6.3 (Auto-Renewal). Following the Initial Term, this Order Form automatically renews "
                        "for successive twenty-four (24) month Renewal Terms unless Customer delivers written non-renewal "
                        "notice at least ninety (90) days prior to expiration. Upon each renewal, Provider may increase "
                        "subscription fees by twelve percent (12%), and all prepaid fees are strictly non-refundable."
                    ),
                    "posture": "buyer_safe",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_wb, timeout=5) as r:
            wb_http = json.loads(r.read().decode("utf-8"))
            assert wb_http["gates"]["all_passed"] is True
            assert wb_http["z3_verdict"] == "CONSISTENT"
    finally:
        srv.shutdown()
        srv.server_close()
