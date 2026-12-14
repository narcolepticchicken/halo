"""Product-engine quality regression tests for citation preservation,
fallback boilerplate rejection, cached quote hygiene, flagship cross-doc
on-topic ZDR evidence, and verbatim flagship doc previews.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from urllib.request import Request, urlopen

import pytest

import carveout.live_auditor as live_auditor
from carveout.quote_engine import pick_tier_appropriate_citations
from carveout.web_api import build_doc_preview_payload, create_server

ROOT = Path(__file__).resolve().parent.parent
LIVE_AUDITED_PATH = ROOT / "artifacts" / "live_audited_domains.json"
FLAGSHIP_DOMAINS: tuple[str, ...] = (
    "anthropic.com",
    "cursor.com",
    "openrouter.ai",
    "supabase.com",
    "linear.app",
)

_BANNED_JSON_TOKENS: tuple[str, ...] = (
    '{"page":',
    '"sourcePath":',
    '"pageProps"',
    "self.__next_f",
)

_BANNED_OFF_TOPIC_PATTERNS: tuple[str, ...] = (
    "request and response structure",
    "creation of two account types",
    "described in exhibit a",
)

_TERMINAL_SENTENCE_RE = re.compile(r"[.!?][\"'\u201d\u2019)\]}\*]*\s*$")

_ZDR_TOPIC_RE = re.compile(
    r"\b("
    r"privacy|privacy\s+mode|"
    r"retain(?:ed|ing|s)?|retention|zero\s+data\s+retention|zdr|"
    r"train(?:ed|ing|s)?|fine[\s-]tun(?:e|ed|ing)|"
    r"stor(?:e|ed|es|ing|age)|"
    r"log(?:s|ged|ging)?|"
    r"delet(?:e|ed|es|ing|ion)|eras(?:e|ed|ure)|purg(?:e|ed|ing)|"
    r"prompt(?:s)?|inputs?\s+and\s+outputs?|"
    r"ai\s+(?:data|model(?:s)?|tool|assistant|provider(?:s)?)|"
    r"opt[\s-](?:in|out)"
    r")\b",
    re.IGNORECASE,
)

_RETENTION_TRAINING_RE = re.compile(
    r"\b("
    r"retain(?:ed|ing|s)?|retention|zero\s+data\s+retention|zdr|"
    r"train(?:ed|ing|s)?|fine[\s-]tun(?:e|ed|ing)|"
    r"stor(?:e|ed|es|ing|age)|log(?:s|ged|ging)?|"
    r"delet(?:e|ed|es|ing|ion)"
    r")\b",
    re.IGNORECASE,
)


def _load_live_audited() -> dict[str, dict]:
    assert LIVE_AUDITED_PATH.exists(), f"Missing {LIVE_AUDITED_PATH}"
    return json.loads(LIVE_AUDITED_PATH.read_text(encoding="utf-8"))


def test_model_verified_citation_is_preserved_over_keyword_noise() -> None:
    zdr_line = (
        "Zero Data Retention ensures Anthropic does not retain API prompts "
        "or responses after returning the completion."
    )
    gov_line = (
        "Anthropic may retain API inputs and outputs for up to 30 days solely for "
        "trust and safety abuse monitoring and will not train models on Customer Content."
    )
    bundle = {
        "05-docs-index.md": (
            "# Messages API Overview\n"
            "Learn the core request and response structure, including multi-turn "
            "conversations, system prompts, and stop reasons.\n"
        ),
        "04-zero-data-retention.md": f"# Zero Data Retention\n{zdr_line}\n",
        "02-commercial-terms.md": f"# Commercial Terms of Service\n{gov_line}\n",
    }
    raw_front_cit = {
        "doc": "04-zero-data-retention.md",
        "lines": "L0002\u2013L0002",
        "quote": zdr_line,
    }
    raw_gov_cit = {
        "doc": "02-commercial-terms.md",
        "lines": "L0002\u2013L0002",
        "quote": gov_line,
    }

    fd, gv = pick_tier_appropriate_citations(
        bundle,
        axis="DATA_RETENTION_AND_TRAINING",
        plan_tier="Developer API",
        raw_front_cit=raw_front_cit,
        raw_gov_cit=raw_gov_cit,
    )

    assert fd["doc"] == "04-zero-data-retention.md"
    assert gv["doc"] == "02-commercial-terms.md"
    assert "request and response structure" not in fd["quote"].lower()
    assert "request and response structure" not in gv["quote"].lower()


def test_same_doc_model_citations_separate_while_keeping_one_model_side() -> None:
    zdr_line = (
        "Zero Data Retention ensures Anthropic does not retain API prompts "
        "or responses after returning the completion."
    )
    gov_claim_line = (
        "Anthropic does not train generative models on commercial Customer Content "
        "without explicit customer permission."
    )
    gov_terms_line = (
        "Anthropic may retain API inputs and outputs for up to 30 days solely for "
        "trust and safety abuse monitoring and will not train models on Customer Content."
    )
    bundle = {
        "04-zero-data-retention.md": f"# Zero Data Retention\n{zdr_line}\n",
        "05-docs-index.md": (
            "# Messages API Overview\n"
            "Learn the core request and response structure, including multi-turn "
            "conversations, system prompts, and stop reasons.\n"
        ),
        "02-commercial-terms.md": (
            "# Commercial Terms of Service\n"
            f"{gov_claim_line}\n\n"
            f"{gov_terms_line}\n"
        ),
    }
    raw_front_cit = {
        "doc": "02-commercial-terms.md",
        "lines": "L0002\u2013L0002",
        "quote": gov_claim_line,
    }
    raw_gov_cit = {
        "doc": "02-commercial-terms.md",
        "lines": "L0004\u2013L0004",
        "quote": gov_terms_line,
    }

    fd, gv = pick_tier_appropriate_citations(
        bundle,
        axis="DATA_RETENTION_AND_TRAINING",
        plan_tier="Developer API",
        raw_front_cit=raw_front_cit,
        raw_gov_cit=raw_gov_cit,
    )

    assert fd["doc"] != gv["doc"]
    assert gv["doc"] == "02-commercial-terms.md"


def test_fallback_rejects_api_tutorial_and_admin_account_boilerplate() -> None:
    bundle = {
        "05-docs-index.md": (
            "# API Quickstart\n"
            "Learn the core request and response structure, including multi-turn "
            "conversations, system prompts, and stop reasons.\n"
        ),
        "06-zdr-guide.md": (
            "# Zero Data Retention\n"
            "Zero Data Retention (ZDR) ensures API prompts and responses are deleted "
            "immediately after processing and are never logged or used to train models.\n"
        ),
        "09-terms.md": (
            "# Terms of Service\n"
            "## 2. Accounts\n"
            "The Service allows creation of two account types: organizational accounts "
            "and individual accounts. An organizational account is managed by an Admin User.\n\n"
            "## 7. Data Retention and Training\n"
            "Unless Zero Data Retention is enabled, provider may retain API inputs and "
            "outputs for up to 30 days for abuse monitoring and will not train models on "
            "Customer Content without opt-in consent.\n"
        ),
    }

    fd, gv = pick_tier_appropriate_citations(
        bundle,
        axis="DATA_RETENTION_AND_TRAINING",
        plan_tier="Developer API",
        raw_front_cit=None,
        raw_gov_cit=None,
    )

    assert fd["doc"] != gv["doc"]
    for label, cit in (("front_door", fd), ("governing", gv)):
        quote = cit["quote"]
        low = quote.lower()
        assert "request and response structure" not in low, f"{label} picked API tutorial: {quote!r}"
        assert "creation of two account types" not in low, f"{label} picked admin-account boilerplate: {quote!r}"
        assert "managed by an admin user" not in low, f"{label} picked admin-account boilerplate: {quote!r}"
        assert _RETENTION_TRAINING_RE.search(quote), f"{label} lacks retention/training term: {quote!r}"


def test_all_cached_domains_zero_json_and_zero_truncation() -> None:
    live_map = _load_live_audited()
    assert len(live_map) >= 86

    json_hits: list[str] = []
    trunc_hits: list[str] = []
    for dom, rec in sorted(live_map.items()):
        is_reviewed_snap = rec.get("audit_engine") == "reviewed-public-snapshots"
        for ax in rec.get("axes") or []:
            axis_name = ax.get("axis")
            for side in ("front_door_citation", "governing_citation"):
                cit = ax.get(side) or {}
                quote = str(cit.get("quote") or "").strip()
                if not quote:
                    if is_reviewed_snap:
                        continue
                    trunc_hits.append(f"{dom}/{axis_name}/{side}: <empty>")
                    continue
                for tok in _BANNED_JSON_TOKENS:
                    if tok in quote:
                        json_hits.append(f"{dom}/{axis_name}/{side}: contains {tok!r}")
                if not is_reviewed_snap and not _TERMINAL_SENTENCE_RE.search(quote):
                    trunc_hits.append(f"{dom}/{axis_name}/{side}: ends with {quote[-40:]!r}")

    assert not json_hits, "Found raw JSON/hydration noise in quotes:\n" + "\n".join(json_hits[:15])
    assert not trunc_hits, "Found truncated quotes without terminal punctuation:\n" + "\n".join(trunc_hits[:15])


def test_flagship_vendors_cross_doc_and_on_topic_zdr() -> None:
    live_map = _load_live_audited()
    assert live_map["anthropic.com"]["overall_grade"] != "GATED"

    for dom in FLAGSHIP_DOMAINS:
        assert dom in live_map, f"Missing flagship vendor {dom}"
        rec = live_map[dom]
        scraped_docs = rec.get("scraped_documents") or []
        axes = rec.get("axes") or []
        assert len(axes) == 5, f"{dom}: expected 5 axes, got {len(axes)}"

        if len(scraped_docs) >= 2 and rec.get("audit_engine") != "reviewed-public-snapshots":
            for ax in axes:
                fd_doc = (ax.get("front_door_citation") or {}).get("doc")
                gv_doc = (ax.get("governing_citation") or {}).get("doc")
                assert fd_doc != gv_doc, f"{dom}/{ax['axis']}: same-doc citation {fd_doc!r}"

        zdr_ax = next(ax for ax in axes if ax["axis"] == "DATA_RETENTION_AND_TRAINING")
        for side in ("front_door_citation", "governing_citation"):
            quote = str((zdr_ax.get(side) or {}).get("quote") or "").strip()
            low = quote.lower()
            for banned in _BANNED_OFF_TOPIC_PATTERNS:
                assert banned not in low, f"{dom}/{side} matched banned pattern {banned!r}: {quote!r}"
            assert _ZDR_TOPIC_RE.search(quote), f"{dom}/{side} lacks on-topic ZDR/privacy term: {quote!r}"


def test_doc_preview_returns_verbatim_bundles_for_all_flagships() -> None:
    for dom in FLAGSHIP_DOMAINS:
        payload = build_doc_preview_payload(dom)
        assert payload["domain"] == dom
        assert payload["source"] == "verbatim_bundle", f"{dom}: got source={payload['source']!r}"
        assert len(payload["available_docs"]) >= 6, f"{dom}: only {len(payload['available_docs'])} docs"
        assert len(payload["lines"]) >= 15, f"{dom}: only {len(payload['lines'])} lines"
        assert payload["sha256_short"], f"{dom}: missing sha256_short"
        assert str(payload["url"]).startswith("http"), f"{dom}: invalid url={payload['url']!r}"

        last_doc = payload["available_docs"][-1]
        targeted = build_doc_preview_payload(dom, last_doc)
        assert targeted["source"] == "verbatim_bundle"
        assert targeted["doc"] == last_doc
        assert len(targeted["lines"]) >= 15


def test_modal_gpu_disabled_by_default_and_qwen_tier1_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CARVEOUT_CUSTOM_CACHE_PATH", str(tmp_path / "modal_gate_cache.json"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("CARVEOUT_ENABLE_MODAL_INKLING", raising=False)
    monkeypatch.delenv("CARVEOUT_INKLING_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CARVEOUT_QWEN_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("CARVEOUT_ENABLE_UNTUNED_BASETEN", raising=False)
    monkeypatch.setenv("CARVEOUT_DISABLE_LIVE_BASETEN", "1")
    monkeypatch.setenv("BASETEN_API_KEY", "disabled_for_fallback_test")
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)

    monkeypatch.setattr(live_auditor, "_load_dotenv_if_present", lambda: None)
    monkeypatch.setattr(
        live_auditor,
        "capture_live_pre_consent_wire",
        lambda url, **_kw: {
            "capture_method": "static_html_beacon_scan",
            "capture_status": "OK",
            "pre_consent_tracker_count": 0,
            "trackers": [],
            "undisclosed_trackers": [],
            "matches_policy": True,
            "summary": f"0 pre-consent trackers detected on {url}.",
        },
    )
    monkeypatch.setattr(
        live_auditor,
        "_fallback_direct_scrape",
        lambda dom, **_kw: {
            "domain": dom,
            "status": "OK",
            "bundle": {
                "homepage.md": f"# {dom}\nZero Data Retention across all API calls.\n",
                "privacy.md": f"# Privacy\nCustomer prompts are retained for 0 days and never used for training.\n",
                "terms.md": f"# Terms\nCancel online anytime with no lock-in.\n",
            },
            "gated_pages": [],
            "raw_homepage_html": "<html><body><h1>Clean</h1></body></html>",
        },
    )

    modal_calls: list[str] = []
    chat_calls: list[tuple[str, str]] = []

    def _forbid_modal(ep_url: str, **_kw: object):
        modal_calls.append(ep_url)
        raise AssertionError(f"DEFAULT_INKLING_MODAL_ENDPOINT must not be called by default: {ep_url}")

    def _forbid_chat(*, base_url: str, model: str, **_kw: object):
        chat_calls.append((base_url, model))
        raise AssertionError(f"Untuned Baseten must not be called silently: {base_url} {model}")

    monkeypatch.setattr(live_auditor, "_invoke_inkling_primary_endpoint", _forbid_modal)
    monkeypatch.setattr(live_auditor, "call_chat_completions_http", _forbid_chat)

    res_fb = live_auditor.audit_live_domain("zero-gpu-spend.example", force_live=True, persist_cache=False)
    assert modal_calls == []
    assert chat_calls == []
    assert res_fb["audit_engine"] == "deterministic-offline-sandbox-fallback"

    # Re-enable default live Baseten serverless path (still zero Modal GPU calls!)
    monkeypatch.delenv("CARVEOUT_DISABLE_LIVE_BASETEN", raising=False)
    baseten_fast_seen: list[str] = []

    def _mock_baseten_fast(messages, *, model=None, **_kw):
        used_m = model or live_auditor.DEFAULT_BASETEN_LIVE_MODEL
        baseten_fast_seen.append(used_m)
        payload = {
            "display_name": "BasetenFast AI",
            "category": "Inference API",
            "trust_badges_claimed": ["Zero Data Retention"],
            "overall_grade": "A",
            "overall_status": "ALIGNED_A_PLUS",
            "axes": [
                {
                    "axis": "DATA_RETENTION_AND_TRAINING",
                    "status": "ALIGNED_A_PLUS",
                    "grade": "A",
                    "headline_claim": "Zero Data Retention across all API calls.",
                    "governing_reality": "Privacy policy enforces 0-day retention and zero model training.",
                    "action_fix": "Keep workspace ZDR enabled.",
                    "witness": {"zdr_available": True, "max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
                    "front_door_citation": {"doc": "homepage.md", "start_line": 2, "end_line": 2, "quote": "Zero Data Retention across all API calls."},
                    "governing_citation": {"doc": "privacy.md", "start_line": 2, "end_line": 2, "quote": "Customer prompts are retained for 0 days and never used for training."},
                    "keywords": ["zero data", "retention"],
                }
            ],
        }
        return json.dumps(payload), 412.5, 920, used_m

    monkeypatch.setattr(live_auditor, "call_baseten_chat_fast", _mock_baseten_fast)
    res_bt = live_auditor.audit_live_domain("live-baseten-default.example", force_live=True, persist_cache=False)
    assert modal_calls == []
    assert baseten_fast_seen == [live_auditor.DEFAULT_BASETEN_LIVE_MODEL]
    assert res_bt["live_llm_used"] is True
    assert res_bt["live_llm_model"] == live_auditor.DEFAULT_BASETEN_LIVE_MODEL
    assert res_bt["live_llm_latency_ms"] == 412.5
    assert res_bt["audit"]["z3_verification"]["z3_verdict"] == "CONSISTENT"
    assert res_bt["source"] == "baseten_live_serverless"

    # Cached catalog clicks MUST spend 0 Baseten tokens
    baseten_fast_seen.clear()
    res_cached = live_auditor.audit_live_domain("openrouter.ai", force_live=False, persist_cache=False)
    assert baseten_fast_seen == []
    assert res_cached["source"] in {"live_firecrawl_cached", "warm_sha256_cache"}

    # Now configure Halo-trained Qwen3-8B endpoint via CARVEOUT_QWEN_ENDPOINT_URL
    qwen_seen: list[tuple[str, str]] = []

    def _mock_qwen(*, base_url: str, api_key: str, model: str, messages, tools, **_kw):
        qwen_seen.append((base_url, model))
        payload = {
            "display_name": "QwenTested AI",
            "category": "Inference API",
            "trust_badges_claimed": ["Zero Data Retention"],
            "overall_grade": "A",
            "overall_status": "ALIGNED_A_PLUS",
            "axes": [
                {
                    "axis": "DATA_RETENTION_AND_TRAINING",
                    "status": "ALIGNED_A_PLUS",
                    "grade": "A",
                    "headline_claim": "Zero Data Retention across all API calls.",
                    "governing_reality": "Privacy policy enforces 0-day retention and zero model training.",
                    "witness": {"zdr_available": True, "max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
                    "front_door_citation": {"doc": "homepage.md", "start_line": 2, "end_line": 2, "quote": "Zero Data Retention across all API calls."},
                    "governing_citation": {"doc": "privacy.md", "start_line": 2, "end_line": 2, "quote": "Customer prompts are retained for 0 days and never used for training."},
                    "keywords": ["zero data", "retention"],
                }
            ],
        }
        return {"role": "assistant", "content": f"```json\n{json.dumps(payload)}\n```"}, 450

    monkeypatch.setenv("CARVEOUT_QWEN_ENDPOINT_URL", "https://qwen-zdr-verifier.example/v1/chat/completions")
    monkeypatch.setattr(live_auditor, "call_chat_completions_http", _mock_qwen)
    res_qwen = live_auditor.audit_live_domain("qwen-tested.example", force_live=True, persist_cache=False)
    assert qwen_seen == [("https://qwen-zdr-verifier.example/v1", "Qwen/Qwen3-8B")]
    assert res_qwen["audit_engine"] == "carveout-qwen3-8b-zdr-ft-live-sandbox"
    assert res_qwen["source"] == "qwen3_8b_zdr_live_sandbox"


def test_flagship_openrouter_and_anthropic_copy_citations_and_clearance_isolation() -> None:
    # 1. OpenRouter Developer API / Self-Serve must cite self-serve terms/ZDR docs (not enterprise Order Form terms)
    or_res = live_auditor.audit_live_domain("openrouter.ai", plan_tier="Developer API", force_live=False)
    or_audit = or_res["audit"]
    or_zdr = next(ax for ax in or_audit["axes"] if ax["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert "upstream model providers" in or_zdr["governing_reality"].lower()
    assert "zdr" in or_zdr["governing_reality"].lower()
    assert "02-terms-of-service-enterprise.md" not in {
        or_zdr["front_door_citation"]["doc"],
        or_zdr["governing_citation"]["doc"],
    }
    or_pb = or_audit["buyer_playbook"]
    assert "upstream model providers" in or_pb["what_breaks_in_plain_english"].lower()
    assert or_pb["decision_summary"]["verdict_label"] == "Change settings before production"
    assert or_pb["decision_summary"]["can_fix_with_settings"] is True

    # 2. Anthropic must surface ZDR docs / commercial terms ahead of generic compliance-deletion boilerplate,
    #    and marketing-homepage website_trackers must NEVER pollute API data_clearance or data_and_training.
    anth_res = live_auditor.audit_live_domain("anthropic.com", plan_tier="Developer API", force_live=False)
    anth_audit = anth_res["audit"]
    anth_zdr = next(ax for ax in anth_audit["axes"] if ax["axis"] == "DATA_RETENTION_AND_TRAINING")
    assert anth_zdr["governing_citation"]["doc"] in {
        "02-commercial-terms.md",
        "04-docs-en-docs-build-with-claude-zero-data-retenti.md",
        "10-privacy-claude-com-en-articles-7996866-how-long-.md",
    }
    assert "resolve a dispute between the parties" not in anth_zdr["governing_citation"]["quote"].lower()
    assert "security awareness" not in anth_zdr["governing_citation"]["quote"].lower()

    anth_pb = anth_audit["buyer_playbook"]
    checks_by_id = {c["id"]: c for c in anth_pb["fine_print_checks"]}
    assert list(checks_by_id.keys()) == [
        "data_and_training",
        "output_and_ip",
        "renewal_and_term_changes",
        "sla_and_liability",
        "website_trackers",
    ]
    # Website trackers stay isolated from data_and_training and API workload clearance
    assert checks_by_id["website_trackers"]["severity"] in {"setting_required", "unverified"}
    assert "tiktok.com" not in checks_by_id["data_and_training"]["impact_summary"].lower()
    clearance_by_id = {r["id"]: r for r in anth_pb["data_clearance"]}
    assert list(clearance_by_id.keys()) == ["internal_code", "customer_data", "regulated_legal", "public_eval"]
    assert clearance_by_id["internal_code"]["status"] in {"needs_setting", "safe_now"}
    assert clearance_by_id["public_eval"]["status"] in {"safe_now", "schedule_unverified"}
    for row in anth_pb["data_clearance"]:
        assert "tiktok" not in row["reason"].lower()
        assert "hubspot" not in row["reason"].lower()


def test_http_health_top_level_buyer_fields_and_verify_fix_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CARVEOUT_ENABLE_MODAL_INKLING", raising=False)
    monkeypatch.setenv("CARVEOUT_CANARY_DB_PATH", str(tmp_path / "verify_fix_canaries.sqlite3"))

    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/health reports modal_gpu_fallback disabled and zero stale v20 model string
        with urlopen(f"{base}/api/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["modal_gpu_fallback"] == "disabled"
        assert "v20" not in json.dumps(health).lower()

        # 2. /api/audit returns rich top-level plain-English buyer fields
        req_aud = Request(
            f"{base}/api/audit",
            data=json.dumps({"url": "openrouter.ai", "plan_tier": "Developer API", "force_live": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_aud, timeout=8) as resp:
            aud_out = json.loads(resp.read().decode("utf-8"))
        for key in ("decision_summary", "data_clearance", "fine_print_checks", "interactive_fix", "signoff_markdown"):
            assert key in aud_out, f"Missing top-level {key} on /api/audit"
        assert len(aud_out["data_clearance"]) == 4
        assert len(aud_out["fine_print_checks"]) == 5

        # 3. POST /api/verify_fix with strong clause closes loopholes and verifies via Z3
        strong_clause = (
            "Notwithstanding anything to the contrary in any online terms or linked policies, this signed Order Form "
            "supersedes online terms: Customer Data includes all prompts, completions, diagnostic telemetry, error "
            "payloads, and feedback; Provider and all subprocessors under written flow-down liability shall process "
            "Customer Data in 0-day volatile memory with synchronous deletion, fail-closed ZDR routing (HTTP 503), "
            "and shall never train or distill models on Customer Data or telemetry. Provider covers 100% of metered "
            "token charges in the Monthly Fee Pool with 99.9% uptime service credits, caps non-renewal notice at "
            "15 calendar days without clawback, and grants Customer full ownership of adapter weights and benchmark rights."
        )
        req_strong = Request(
            f"{base}/api/verify_fix",
            data=json.dumps(
                {
                    "domain": "vaultcode.dev",
                    "plan_tier": "Enterprise",
                    "applied_settings": ["enable_workspace_zdr", "disable_auto_renewal", "block_marketing_trackers_csp"],
                    "custom_clause_text": strong_clause,
                    "annual_spend_usd": 60000.0,
                    "renewal_date": "2027-01-15",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_strong, timeout=8) as resp:
            strong_out = json.loads(resp.read().decode("utf-8"))
        assert strong_out["z3_verified"] is True
        assert strong_out["z3_verdict"] == "CONSISTENT"
        assert strong_out["decision_summary"]["verdict_label"] == "Safe to use now"
        assert all(r["status"] == "safe_now" for r in strong_out["data_clearance"])
        assert strong_out["financial_impact"]["renewal_date"] == "2027-01-15"

        # 4. POST /api/verify_fix with weak clause flags missing precedence, 0-day retention, and telemetry gaps
        weak_clause = "Vendor agrees not to train models on customer prompts."
        req_weak = Request(
            f"{base}/api/verify_fix",
            data=json.dumps(
                {
                    "domain": "vaultcode.dev",
                    "plan_tier": "Enterprise",
                    "applied_settings": [],
                    "custom_clause_text": weak_clause,
                    "annual_spend_usd": 60000.0,
                    "renewal_date": "2027-01-15",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_weak, timeout=8) as resp:
            weak_out = json.loads(resp.read().decode("utf-8"))
        assert weak_out["z3_verified"] is False
        assert weak_out["financial_impact"]["renewal_date"] == "2027-01-15"
        assert weak_out["clause_analysis"]["has_precedence_override"] is False
        assert weak_out["clause_analysis"]["covers_diagnostic_telemetry"] is False
        gap_text = json.dumps(weak_out["remaining_exposures"]).lower()
        assert "precedence" in gap_text
        assert "telemetry" in gap_text
        assert weak_out["decision_summary"]["verdict_label"] == "Negotiate terms before signing"
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_baseten_draft_clause_parse_verify_fix_and_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    from carveout import web_api

    monkeypatch.setenv("BASETEN_API_KEY", "test_baseten_live_key")
    monkeypatch.delenv("CARVEOUT_DISABLE_LIVE_BASETEN", raising=False)
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)

    calls: list[str] = []

    def _mock_fast(messages, *, model=None, **_kw):
        sys_txt = str((messages[0] or {}).get("content") or "")
        used_m = model or live_auditor.DEFAULT_BASETEN_LIVE_MODEL
        if "Draft a concise, lawyer-ready Order Form Special Terms paragraph" in sys_txt:
            calls.append("draft")
            clause = (
                "Notwithstanding anything to the contrary in openrouter.ai online terms or linked policies, "
                "these Order Form Special Terms supersede conflicting online terms. Provider shall retain "
                "Customer Data, including prompts, completions, diagnostic telemetry, error payloads, and "
                "feedback, in 0-day volatile memory with synchronous deletion (0 hours). Provider and all "
                "downstream subprocessors under written 0-day flow-down liability shall never train, "
                "fine-tune, or distill any AI model on Customer Data or telemetry and shall enforce "
                "fail-closed ZDR routing (HTTP 503). The SLA Monthly Fee Pool covers 100% of monthly seats "
                "and metered token usage with 99.9% uptime service credits. Non-renewal notice is capped at "
                "15 calendar days with zero promotional clawback, and Customer owns all outputs, custom "
                "adapter weights, and benchmark publication rights."
            )
            return clause, 355.4, 512, used_m
        calls.append("parse")
        return (
            json.dumps(
                {
                    "has_precedence_override": False,
                    "has_zero_day_retention": True,
                    "retention_hours_bound": 0,
                    "covers_diagnostic_telemetry": False,
                    "forbids_training": True,
                    "covers_subprocessor_flowdown": False,
                    "covers_sla_fee_pool": False,
                    "caps_renewal_notice": False,
                    "grants_output_and_benchmark_rights": False,
                    "parsed_constraints": [
                        "Provider must never train any AI model on customer prompts",
                        "Provider must delete all prompts within zero hours",
                    ],
                }
            ),
            241.8,
            310,
            used_m,
        )

    monkeypatch.setattr(live_auditor, "call_baseten_chat_fast", _mock_fast)

    draft_out = web_api.draft_vendor_fix_clause({"domain": "openrouter.ai", "plan_tier": "Enterprise"})
    assert draft_out["live_llm_used"] is True
    assert draft_out["model_used"] == live_auditor.DEFAULT_BASETEN_LIVE_MODEL
    assert draft_out["latency_ms"] == 355.4
    assert draft_out["z3_verified"] is True
    assert draft_out["z3_verdict"] == "CONSISTENT"
    assert draft_out["whitecircle_clear"] is True
    assert "openrouter.ai" in draft_out["clause_text"].lower()

    verify_out = web_api.verify_policy_fix(
        {
            "domain": "openrouter.ai",
            "plan_tier": "Self-Serve Pro",
            "applied_settings": ["enforce_zdr_routing", "disable_prompt_logging"],
            "custom_clause_text": "Provider must never train any AI model on customer prompts and must delete all prompts within zero hours.",
        }
    )
    assert verify_out["live_llm_used"] is True
    assert verify_out["live_llm_model"] == live_auditor.DEFAULT_BASETEN_LIVE_MODEL
    assert verify_out["live_llm_latency_ms"] == 241.8
    assert verify_out["clause_analysis"]["has_zero_day_retention"] is True
    assert verify_out["clause_analysis"]["forbids_training"] is True
    assert verify_out["clause_analysis"]["retention_hours_bound"] == 0
    assert len(verify_out["parsed_constraints"]) == 2
    # This mock proposes only a data clause. The missing SLA and output terms remain open.
    assert verify_out["z3_verdict"] == "CARVE-OUT"
    assert not verify_out["z3_verified"]
    assert {"output_and_ip", "sla_and_liability"} <= {x["id"] for x in verify_out["remaining_exposures"]}
    assert calls == ["draft", "parse"]

    # Verify per-IP rate limiting protects live Baseten endpoints
    monkeypatch.setenv("CARVEOUT_ENFORCE_RATE_LIMIT_IN_TESTS", "1")
    web_api.LIVE_CRAWL_RATE_LIMITER.reset()
    orig_max = web_api.LIVE_CRAWL_RATE_LIMITER.max_requests
    web_api.LIVE_CRAWL_RATE_LIMITER.max_requests = 1
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req1 = Request(
            f"http://127.0.0.1:{port}/api/draft_fix_clause",
            data=json.dumps({"domain": "openrouter.ai"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req1, timeout=5) as r1:
            assert r1.status == 200
        req2 = Request(
            f"http://127.0.0.1:{port}/api/draft_fix_clause",
            data=json.dumps({"domain": "openrouter.ai"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(req2, timeout=5)
            raise AssertionError("Expected HTTP 429 on second rate-limited Baseten request")
        except urllib.error.HTTPError as he:
            assert he.code == 429
    finally:
        web_api.LIVE_CRAWL_RATE_LIMITER.max_requests = orig_max
        web_api.LIVE_CRAWL_RATE_LIMITER.reset()
        srv.shutdown()
        srv.server_close()
