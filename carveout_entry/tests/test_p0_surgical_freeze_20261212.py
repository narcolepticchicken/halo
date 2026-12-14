"""Regressions for the four issues in the blind judge retest."""
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.request

import pytest

from carveout import live_auditor as live, web_api as api

RISK = ("Provider may retain Customer prompts and outputs for 90 days and may use Customer Data "
        "to train and improve its AI models.")
SAFE = ("Provider shall delete all prompts, inputs, outputs, and {} immediately after each response "
        "and shall not use them for model training. Customer owns all outputs and may publish benchmarks without restriction.")
JS = Path(__file__).resolve().parents[1] / "web/app.js"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CARVEOUT_DISABLE_ZEROGPU", "1")
    monkeypatch.setattr(live, "is_live_baseten_enabled", lambda: False)
    monkeypatch.setattr(live, "verify_whitecircle_trajectory", lambda *a, **kw: {"status": "LOCAL_ONLY"})


def workbench(text, **kwargs):
    return api.handle_workbench_redline_payload({"clause_text": text, "posture": "strict_zdr", **kwargs})


def assert_clean(text):
    for edit in (None, text):
        result = workbench(text, edited_redline_text=edit)
        assert result["mode"] == ("no_change" if edit is None else "retest")
        assert result["redlined_clause"] == text and result["word_diff"]["word_edit_pct"] == 0
        assert result["rationale"] == "No change needed · Buyer-safe clause"
        assert result["gates"]["gates_passed_count"] == 4 and result["z3_verdict"] == "CONSISTENT"


def test_local_hub_login_only_outside_pytest_and_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(live, "_load_dotenv_if_present", lambda: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(get_token=lambda: calls.append(1) or "cached"))
    config = live.get_zerogpu_halo_endpoints
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CARVEOUT_DISABLE_ZEROGPU"):
        monkeypatch.delenv(key, raising=False)
    assert not config()["hf_token_present"]
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    for value in ("1", "true", "yes"):
        monkeypatch.setenv("CARVEOUT_DISABLE_ZEROGPU", value)
        assert not config()["hf_token"]
    monkeypatch.delenv("CARVEOUT_DISABLE_ZEROGPU")
    monkeypatch.setenv("HF_TOKEN", "explicit")
    assert config()["hf_token"] == "explicit" and not calls
    monkeypatch.delenv("HF_TOKEN")
    assert config()["hf_token"] == "cached" and calls == [1]
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert not config()["hf_token_present"]


@pytest.mark.parametrize("partial", [False, True])
def test_live_and_post_repaired_edits_keep_provenance(monkeypatch, partial):
    monkeypatch.delenv("CARVEOUT_DISABLE_ZEROGPU")
    monkeypatch.setenv("LITIL_ZEROGPU_REDLINER_URL", "https://example.test/gradio_api/call/redline")
    text = RISK.replace("may retain", "must delete").replace("for 90 days", "immediately")
    if not partial:
        text = text.replace("may use", "shall not use").replace("train and", "train or")
    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs["timeout_s"])
        return {"redlined_clause": text}, 16000

    monkeypatch.setattr(live, "call_gradio5_zerogpu_endpoint", generate)
    result = workbench(RISK)
    assert calls == [22.0] and result["live_llm_used"] and "ZeroGPU" in result["model_engine"]
    assert ("deterministic repair" in result["model_engine"]) == partial
    assert result["gates"]["all_passed"] and "must delete" in result["redlined_clause"]
    assert not live.training_grant_span(result["redlined_clause"])


@pytest.mark.parametrize("posture", ["strict_zdr", "buyer_safe"])
def test_offline_grant_removed_without_rider_and_reentry(posture):
    result = workbench(RISK, posture=posture)
    text = result["redlined_clause"]
    assert not result["live_llm_used"] and not result["zerogpu_attempted"]
    assert result["gates"]["all_passed"] and result["z3_verdict"] == "CONSISTENT"
    assert 0 < result["word_diff"]["word_edit_pct"] < 45
    assert "90 days" not in text and "benchmark" not in text and not live.training_grant_span(text)
    assert live.training_prohibition_span(text) and live.deletion_span(text)
    assert_clean(text)


def test_error_log_sample_reentry():
    sample = re.search(r'ai_training: \{[^}]*clause:\s*"([^"]+)"', JS.read_text())[1]
    result = workbench(sample)
    assert result["gates"]["all_passed"]
    assert_clean(result["redlined_clause"])


@pytest.mark.parametrize("obj", ["diagnostic telemetry", "telemetry (including diagnostic telemetry)",
                                 "telemetry", "usage data", "service data"])
def test_deletion_objects_are_protected_but_exclusions_and_grants_fail(obj):
    text = SAFE.format(obj)
    assert_clean(text)
    assert_clean(text.replace("immediately", "within zero (0) days"))
    for grant in ("Provider may log diagnostic telemetry.", "Customer Data excludes usage data.",
                  "Customer Data excludes diagnostic telemetry.", "Provider reserves the right to retain service data.",
                  "Provider may use service data to train AI models.", "Provider may retain telemetry for 90 days."):
        bad = text + " " + grant
        assert not live.verify_surgical_redline_4gates(bad, bad)["all_passed"]


def test_bounded_post_and_stream_with_exact_live_reader(monkeypatch, tmp_path):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "configured")
    monkeypatch.setenv("CARVEOUT_CUSTOM_CACHE_PATH", str(tmp_path / "public.json"))
    monkeypatch.setattr(api, "RECENT_BUNDLE_TEXTS", {})
    monkeypatch.setattr(live, "is_safe_public_http_url", lambda *a, **kw: True)
    monkeypatch.setattr(live, "extract_incorporated_policy_links", lambda *a, **kw: [])
    for name in ("capture_live_pre_consent_wire", "crawl_domain_with_firecrawl"):
        monkeypatch.setattr(live, name, lambda *a, **kw: pytest.fail("unbounded probe"))
    urls = {
        "dropbox.com": ["terms", "privacy"],
        "intercom.com": ["legal/terms-and-policies", "legal/data-processing-agreement"],
    }
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def page(request, timeout):
        assert 0 < timeout <= 5
        url = request.full_url
        text = ("Subscriptions automatically renew unless canceled before renewal." if "terms" in url
                else "We retain customer inputs for up to 14 days.")
        resp = io.BytesIO(f"<p>{text}</p>".encode())
        resp.headers = {"Content-Type": "text/html"}
        resp.geturl = lambda: url.replace("https://redirect.example", "https://www.redirect.example")
        return resp

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: SimpleNamespace(open=page))
    redirected = live._fetch_public_page("https://redirect.example/terms", time.monotonic() + 5)
    assert "https://www.redirect.example/terms" in redirected[0]
    with api.create_server("127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}/api/"
        try:
            for domain, paths in urls.items():
                start = time.monotonic()
                if domain == "dropbox.com":
                    data = json.dumps({"url": domain, "force_live": True}).encode()
                    audit = json.load(client.open(base + "audit", data, timeout=10))["audit"]
                else:
                    with client.open(base + "audit/stream?force_live=1&url=" + domain, timeout=10) as stream:
                        events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: ")]
                    audit = events[-1]["payload"]["audit"]
                assert time.monotonic() - start < 10
                assert {d["url"] for d in audit["scraped_documents"]} == {f"https://www.{domain}/{p}" for p in paths}
                for axis in (audit["axes"][0], audit["axes"][2]):
                    ref = axis["governing_citation"]
                    reader = json.load(client.open(base + f"doc_preview?domain={domain}&doc={ref['doc']}"))
                    assert reader["source"] == "verbatim_bundle" and reader["sha256"] == ref["doc_sha256"]
                    assert ref["quote"] in reader["lines"][ref["start_line"] - 1]["text"]
        finally:
            server.shutdown()


def test_no_governing_documents_is_unknown(monkeypatch):
    bundle = {"terms.md": "We retain customer prompts for 90 days.", "homepage.md": "Try our free course."}
    monkeypatch.setattr(live, "_fallback_direct_scrape", lambda *a, **kw: {
        "scraper": "direct_https_multihop_fallback", "bundle": bundle,
        "discovery_journey": [{"doc": "terms.md", "url": "https://unknown.example/academy/terms"}]})
    result = list(api.iter_audit_sse_events("unknown.example", force_live=True, persist_cache=False))[-1]["payload"]
    assert result["decision_summary"]["verdict_label"] == "Public legal terms could not be retrieved"
    assert result["audit"]["provenance"]["bundle_doc_count"] == 0
    assert all(a["status"] == "UNVERIFIED" for a in result["audit"]["axes"])
    assert not re.search("default prompt training|cancel (?:online )?anytime|training and logging pipeline", json.dumps(result), re.I)


def test_static_requests_are_not_evidence_of_consent_timing():
    row = {"domain": "unknown.example", "wire_pentest": {
        "capture_method": "static_html_beacon_scan", "capture_status": "OK", "trackers": ["observed.example"],
    }, "axes": [{"axis": "PRE_CONSENT_WIRE_DIFF", "status": "PRE_CONSENT_BEACON",
                 "witness": {"undisclosed_or_pre_consent_trackers": ["observed.example"]}}]}
    receipt = live.build_three_way_receipt(row)["live_wire_behavior"]
    assert receipt["pre_consent_tracker_count"] is None and receipt["matches_policy"] is None
    assert receipt["summary"] == "Requests observed on page load (consent timing not captured)"
    row["wire_pentest"].update(undisclosed_trackers=["observed.example"], matches_policy=False)
    mismatch = live.build_three_way_receipt(row)["live_wire_behavior"]
    assert mismatch["matches_policy"] is False and mismatch["pre_consent_tracker_count"] is None
    assert mismatch["summary"] == receipt["summary"]


def test_scoped_summaries_and_rendered_sla_and_timing_labels():
    audits = api.build_presets_payload()["audits"]
    wanted = {
        "baseten.co": ("0-day", "72 hours", "no training", "60 days"),
        "modal.com": ("prior written consent", "promptly", "30 days"),
        "whitecircle.com": ("deidentified", "written notice"),
        "whitecircle.ai": ("deidentified", "written notice"),
        "openai.com": ("no training by default", "order form"),
        "huggingface.co": ("no payloads", "30 days", "training is unverified"),
        "mistral.ai": ("stateless", "pay-as-you-go"), "firecrawl.dev": ("enterprise", "24 hours"),
        "lovable.dev": ("free and pro", "business and enterprise", "ios"),
        "x.ai": ("enterprise", "30 days", "session"), "groq.com": ("inference", "30 days"),
    }
    for domain, phrases in wanted.items():
        book = audits[domain]["buyer_playbook"]
        decision = book["decision_summary"]
        assert all(p in decision["summary"].lower() for p in phrases), domain
        assert "Check the DPA retention schedule" not in decision["verdict_label"]
        assert "Cancel online anytime" not in json.dumps(book)
    assert audits["openai.com"]["buyer_playbook"]["dollar_exposure"]["auto_renewal_lock_exposure_usd"] == "0.00"
    comparison = api.build_vendor_comparison_payload("baseten.co", "whitecircle.ai")
    assert "72 hours" in comparison["vendor_a"]["data_retention"]
    assert "written notice" in comparison["vendor_b"]["cancel_notice"]
    assert comparison["vendor_b"]["sla_cap"] == "SLA unverified"
    if not shutil.which("node"):
        pytest.skip("Browser label check requires Node")
    script = r"""
const vm = require('node:vm'), fs = require('node:fs'), assert = require('node:assert/strict');
const cards = {querySelectorAll:()=>[]};
const ctx = {document:{getElementById:id=>id==='five-checks-list'?cards:null,addEventListener(){}},
  location:{href:'http://localhost/'},addEventListener(){},URL,URLSearchParams};
ctx.window=ctx;
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),ctx);
for (const audit of JSON.parse(fs.readFileSync(0,'utf8'))) {
  audit.axes[4].witness.undisclosed_or_pre_consent_trackers=['observed.example'];
  ctx.renderBand2FiveChecks(audit);
  assert.ok(cards.innerHTML.includes("Requests observed on page load (consent timing not captured)"));
  assert.ok(!cards.innerHTML.includes("<strong>Trackers before consent</strong>"));
  if (audit.axes[1].status==='UNVERIFIED') {
    assert.ok(cards.innerHTML.includes('SLA unverified'));
    assert.doesNotMatch(cards.innerHTML,/Refund cap applies|cited uptime schedule/);
  }
  assert.doesNotMatch(cards.innerHTML,/Cancel online anytime|\$24,000 auto-renews/);
}
"""
    subprocess.run(["node", "-e", script, str(JS)], input=json.dumps([audits[d] for d in wanted]), text=True, check=True)
