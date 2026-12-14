"""Offline regression checks for exact source custody, scoped interpretation and the no-key deadline."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import threading
import time
from urllib.parse import urlparse

import pytest

from carveout import live_auditor as audit
from carveout.schemas import AUDIT_AXES, find_defamatory_tokens
from scripts import verify_and_expand_vendor_catalog_20261212 as catalog
from scripts.outbound_security_audit import scan_text_blob

DATA, SLA, RENEWAL, BENCHMARK, WIRE = AUDIT_AXES
VENDORS = (*catalog.SPONSORS, *catalog.NONSPONSORS, "whitecircle.ai")


@pytest.fixture(scope="module")
def saved():
    return json.loads(catalog.CATALOG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sources(saved):
    for archive_name in ("flagship_clean_bundles.json", "realmix_v3_crawled_bundles.json"):
        if not (catalog.ART / archive_name).is_file():
            pytest.skip(f"{archive_name} omitted from public git under FAQ #95 pointer policy")
    return catalog.Sources(saved, catalog.CAPTURE if catalog.CAPTURE.exists() else None)


def test_saved_catalog_integrity_and_security_without_raw_archives(saved):
    assert len(catalog.SPONSORS) == 11 and len(catalog.NONSPONSORS) == 15
    assert len(set(VENDORS)) == 27
    for dom in VENDORS:
        assert dom in saved and len(saved[dom]["axes"]) == 5
    assert catalog.CATALOG.stat().st_size < 5 * 1024**2
    assert scan_text_blob("artifacts/live_audited_domains.json", catalog.CATALOG.read_text(encoding="utf-8"), []) == []


def axis(row, topic):
    return next(a for a in row["axes"] if a["axis"] == topic)


def quotes(row, topic=DATA):
    return "\n".join(q["quote"] for q in catalog.citations(axis(row, topic)))


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_original_capture_and_offline_rebuild(saved, sources):
    if sources.pages:
        bodies = [body for pages in sources.pages.values() for body in pages.values()]
        assert len(bodies) == 49
        assert len({sha(body) for body in bodies}) == 47
    assert len(catalog.SPONSORS) == 11 and len(catalog.NONSPONSORS) == 15
    assert len(set(VENDORS)) == 27
    expected = {key: saved[key] for key in VENDORS}
    assert catalog.build(sources) == expected == catalog.build(catalog.Sources(saved, None))
    assert catalog.verify(saved, sources) == sum(
        len(catalog.citations(a)) for d in catalog.DOMAINS for a in saved[d]["axes"]
    )
    assert catalog.CATALOG.stat().st_size < 5 * 1024**2
    assert scan_text_blob("artifacts/live_audited_domains.json", catalog.CATALOG.read_text(), []) == []


@pytest.mark.parametrize("domain", VENDORS)
def test_every_document_and_literal_span(saved, sources, domain):
    row = saved[domain]
    assert row["domain"] == domain
    assert row["overall_grade"] in {"A", "B", "C"} and row["scored_axis_count"] >= 1
    assert tuple(a["axis"] for a in row["axes"]) == AUDIT_AXES
    assert not row["gated_pages"] and row["wire_pentest"]["capture_status"] == "NOT_CAPTURED"
    canonical = row.get("alias_of", domain)
    docs = {}
    for meta in row["scraped_documents"]:
        name = meta["doc"]
        if name in row["snapshot_lines"]:
            text = "\n".join(row["snapshot_lines"][name])
        else:
            text = sources.archives[canonical][2][name]
        if meta["source"] == "manifest.json" and sources.pages:
            assert meta["manifest_sha256"] == sha(sources.pages[canonical][meta["url"]])
        assert meta["sha256"] == sha(text)
        assert meta["sha256_short"] == sha(text)[:16]
        assert meta["lines"] == len(text.splitlines())
        docs[name] = (meta, text)
    assert row["doc_sha256"] == sha("\n".join(docs[n][1] for n in sorted(docs)))
    assert quotes(row)
    for a in row["axes"]:
        assert find_defamatory_tokens(a["governing_reality"] + " " + a["headline_claim"]) == []
        if a["grade"] == "UNVERIFIED":
            assert not catalog.citations(a)
            assert a["status"] == "UNVERIFIED"
            assert a["headline_claim"] == "Unverified in public pages"
            assert all(v is None or k.endswith("unverified") for k, v in a["witness"].items())
            continue
        assert a["axis"] != WIRE
        assert a["governing_citation"]["quote"]
        for ref in catalog.citations(a):
            meta, text = docs[ref["doc"]]
            quote = ref["quote"]
            assert ref["url"] == meta["url"] and ref["url"].startswith("https://")
            first, last = map(int, re.fullmatch(r"L(\d+)-L(\d+)", ref["lines"]).groups())
            assert (first, last) == (ref["start_line"], ref["end_line"])
            assert quote in "\n".join(text.splitlines()[first - 1:last])
            assert quote in text and sha(quote) == ref["sha256"] and sha(quote)[:16] == ref["sha256_short"]
            assert ref["doc_sha256"] == meta["sha256"]
            if sources.pages and meta["source"] == "manifest.json":
                assert quote in sources.pages[canonical][ref["url"]]
            assert not re.search(r"Live Policy Snapshot|All rights reserved|^Source:|^#|^©", quote, re.I)
        if a["axis"] == RENEWAL:
            assert re.search(r"renew|cancel|terminate these Terms", quotes(row, RENEWAL), re.I)
        if a["axis"] == SLA:
            assert re.search(r"credit", quotes(row, SLA), re.I)
            assert re.search(r"availability|uptime|downtime", quotes(row, SLA), re.I)
        if a["axis"] == BENCHMARK:
            assert "benchmark" in quotes(row, BENCHMARK).lower()


@pytest.mark.parametrize("field", ("quote", "lines", "url", "sha256", "doc_sha256"))
def test_tampering_fails_closed(saved, sources, field):
    row = copy.deepcopy(saved["whitecircle.com"])
    axis(row, DATA)["governing_citation"][field] += "x"
    with pytest.raises(ValueError):
        catalog.verify({**saved, "whitecircle.com": row}, sources)


def test_sponsor_scope_and_qualifications(saved):
    white = saved["whitecircle.com"]
    assert {d["url"] for d in white["scraped_documents"]} == {
        "https://whitecircle.com/terms", "https://whitecircle.com/privacy", "https://whitecircle.com/dpa",
    }
    assert saved["whitecircle.ai"]["axes"] == white["axes"]
    assert "Deidentified Data" in quotes(white) and "shall not use Customer Personal Data" in quotes(white)
    assert "Customer will not" in quotes(white, BENCHMARK)
    assert axis(white, DATA)["witness"]["max_retention_days"] is None
    assert "prior written consent" in quotes(saved["modal.com"])
    assert "72 hours" in quotes(saved["baseten.co"])
    assert "twenty four hours" in quotes(saved["baseten.co"], SLA)
    assert "24 hours" in quotes(saved["firecrawl.dev"])
    assert "Labs or Preview Models" in quotes(saved["mistral.ai"])
    assert "opted out of training by default" in quotes(saved["mistral.ai"])
    assert "logs for 30 days" in quotes(saved["huggingface.co"])
    assert "Business and Enterprise workspace data is excluded" in quotes(saved["lovable.dev"])
    assert "Free and Pro" in quotes(saved["lovable.dev"])
    assert "certain models" in quotes(saved["aws.amazon.com"])
    assert "prior written permission" in quotes(saved["nvidia.com"], BENCHMARK)
    assert "Safety Retention" in quotes(saved["openrouter.ai"])
    assert "Some Model Providers" in quotes(saved["openrouter.ai"])
    assert "OpenRouter does not use" in quotes(saved["openrouter.ai"])


def test_commercial_data_vs_consumer_and_unrelated_topics(saved):
    oa, stripe = saved["openai.com"], saved["stripe.com"]
    assert "Customer explicitly agrees" in quotes(oa)
    assert "retain API inputs and outputs" in quotes(oa)
    assert "terms-of-use" not in json.dumps(axis(oa, DATA))
    assert axis(oa, DATA)["witness"]["ml_training_on_prompts"] is False
    assert axis(oa, DATA)["witness"]["max_retention_days"] is None
    assert "whether the Services auto renew" in quotes(oa, RENEWAL)
    assert axis(oa, RENEWAL)["witness"]["auto_renews"] is None
    assert "following termination" in quotes(stripe)
    assert not quotes(stripe, RENEWAL)
    for row in (oa, stripe):
        for topic in (SLA, BENCHMARK, WIRE):
            assert axis(row, topic)["status"] == "UNVERIFIED"
            assert not quotes(row, topic)
        assert axis(row, BENCHMARK)["witness"]["can_publish_benchmarks_without_consent"] is None
        assert axis(row, SLA)["witness"]["sla_committed"] is None


def test_non_sponsor_scope(saved):
    assert "Open Platform" in quotes(saved["deepseek.com"])
    assert "subject to disclosures" in quotes(saved["x.ai"])
    assert "not permitted to use Inputs or Outputs for training" in quotes(saved["groq.com"])
    assert "generally 30 days" in quotes(saved["cohere.com"])
    assert "no obligation to" in quotes(saved["elevenlabs.io"])
    assert "Enterprise customers" in quotes(saved["notion.so"])
    assert "Zoom Workplace" in quotes(saved["zoom.us"])
    assert "Anthropic may not train" in quotes(saved["anthropic.com"])
    assert "Privacy Mode" in quotes(saved["cursor.com"])
    assert "explicit opt-in" in quotes(saved["together.ai"])
    assert "after an hour" in quotes(saved["replicate.com"])
    assert "Business Customers" in quotes(saved["cloudflare.com"], SLA)
    assert "paid Pro plan" in quotes(saved["vercel.com"])
    assert "prior written consent" in quotes(saved["supabase.com"])


def test_warm_response_preserves_evidence_for_every_domain(saved, monkeypatch):
    monkeypatch.setattr(audit, "load_live_audited_cache", lambda: saved)
    monkeypatch.setattr(audit, "_fallback_direct_scrape", lambda *a, **kw: pytest.fail("unexpected live crawl"))
    assert audit.normalize_domain("https://WWW.WhiteCircle.AI/terms") == "whitecircle.com"
    assert audit.normalize_domain("whitecircle.ai.example") == "whitecircle.ai.example"
    for dom in VENDORS:
        row = audit.audit_live_domain(dom, plan_tier="Enterprise", persist_cache=False)["audit"]
        assert row["axes"] == saved[dom]["axes"]
        assert row["plan_tier_evaluated"] == saved[dom]["plan_tier_evaluated"]
        assert row["three_way_receipt"]["live_wire_behavior"]["matches_policy"] is None
        book = row["buyer_playbook"]
        if not axis(row, DATA)["witness"].get("configuration"):
            assert book["headline_call"] == "CHECK APPLICABLE TERMS"
            assert not book["interactive_fix"]["settings"]
            assert "FLIP CONFIG" not in book["surgical_redline_rider"]
        checks = {c["id"]: c for c in row["buyer_playbook"]["fine_print_checks"]}
        for name, key in zip(AUDIT_AXES, ("data_and_training", "sla_and_liability", "renewal_and_term_changes",
                                         "output_and_ip", "website_trackers")):
            a = axis(row, name)
            if a["status"] == "UNVERIFIED":
                assert checks[key]["severity"] == "unverified", (dom, name)
                for slot in ("site_claim", "binding_term"):
                    assert not checks[key][slot].get("quote_verified")
                    assert not checks[key][slot].get("start_line")
            else:
                assert checks[key]["binding_term"]["quote"] == a["governing_citation"]["quote"]


class Response(io.BytesIO):
    status = 200
    headers = {"Content-Type": "text/html"}


def test_no_key_concurrency_end_to_end(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setattr(audit, "is_safe_public_http_url", lambda url, *, require_dns: require_dns)
    monkeypatch.setattr(audit, "extract_incorporated_policy_links", lambda *args, **kw: [])
    monkeypatch.setattr(audit, "capture_live_pre_consent_wire", lambda *a, **kw: pytest.fail("extra network fetch"))
    paths = {"/terms", "/terms-of-service", "/legal/terms", "/privacy", "/privacy-policy", "/dpa", "/sla", "/security"}
    barrier = threading.Barrier(len(paths), timeout=2)
    calls = {}

    class Opener:
        def open(self, request, timeout):
            path = urlparse(request.full_url).path
            assert 0 < timeout <= 5
            if path not in paths:
                raise TimeoutError
            calls[path] = threading.get_ident()
            barrier.wait()
            if path == "/terms":
                return Response(b"<p>Subscriptions automatically renew unless cancelled 30 days before renewal.</p>")
            if path == "/dpa":
                return Response(b"<p>We retain API inputs for up to 14 days. We do not train models on customer prompts.</p>")
            return Response(b"<p>We accept prepaid credits. Customer owns all outputs. We disclose cookie use.</p>")

    monkeypatch.setattr(audit.urllib.request, "build_opener", lambda *_: Opener())
    start = time.monotonic()
    row = audit.audit_live_domain("fresh.example", force_live=True, persist_cache=False)["audit"]
    assert time.monotonic() - start < 8
    assert set(calls) == paths and len(set(calls.values())) == len(paths)
    assert row["doc_sha256"] == sha("\n".join(row["bundle_texts"][k] for k in sorted(row["bundle_texts"])))
    assert axis(row, DATA)["witness"]["max_retention_days"] == 14
    assert axis(row, DATA)["witness"]["ml_training_on_prompts"] is False
    assert axis(row, RENEWAL)["witness"]["auto_renews"] is True
    for a in row["axes"]:
        for c in catalog.citations(a):
            body = row["bundle_texts"][c["doc"]]
            assert c["quote"] in body and c["doc_sha256"] == sha(body)
            assert c["sha256"] == sha(c["quote"])
    for topic in (SLA, BENCHMARK, WIRE):
        assert axis(row, topic)["status"] == "UNVERIFIED"
        assert not quotes(row, topic)


def test_slow_dns_and_second_hop_cannot_extend_global_deadline(monkeypatch):
    # Event stays held beyond the budget. A context-managed pool would wait for it on exit.
    release = threading.Event()
    seen = []
    monkeypatch.setattr(audit, "_DIRECT_URL_SECONDS", .25)
    monkeypatch.setattr(audit, "_DIRECT_CRAWL_SECONDS", .35)

    def check(url, *, require_dns):
        seen.append(url)
        if url.endswith(("/terms", "/linked")):
            release.wait(3)
        return require_dns

    class Opener:
        def open(self, request, timeout):
            return Response(b"<p>We retain customer data for up to 7 days.</p>")

    monkeypatch.setattr(audit.urllib.request, "build_opener", lambda *_: Opener())
    monkeypatch.setattr(audit, "is_safe_public_http_url", check)
    monkeypatch.setattr(audit, "extract_incorporated_policy_links", lambda *a, **kw: [])
    start = time.monotonic()
    try:
        result = audit._fallback_direct_scrape("fresh.example", seed_urls=["https://fresh.example/linked"])
        assert time.monotonic() - start < 1.2
        assert "https://fresh.example/linked" in seen
        assert "https://fresh.example/linked" in result["timed_out_urls"]
        assert "terms.md" not in result["bundle"] and "privacy.md" in result["bundle"]
    finally:
        release.set()


def test_extraction_deadline_does_not_authorize_a_guess():
    row = audit._public_clause_analysis(
        "vendor.example", {"terms.md": "We retain customer prompts for up to 15 days."}, {},
        deadline=time.monotonic() - 1,
    )
    assert row["extraction_timed_out"] and row["overall_grade"] == "UNVERIFIED"
    assert all(not catalog.citations(a) for a in row["axes"])


def test_headers_and_unrelated_language_never_become_proof():
    body = """# Live Policy Snapshot (https://public.example/terms)
Source: https://public.example/terms
# Renewal and Service Level Agreement
We retain ownership of all customer inputs and outputs.
We offer prepaid service credits. Customer owns the output.
We benchmark our own performance and share results internally.
We publish a privacy policy and use analytics cookies.
© 2026 All rights reserved."""
    row = audit._deterministic_bundle_fallback_analysis("public.example", {"terms.md": body}, [])
    assert all(not catalog.citations(a) and a["status"] == "UNVERIFIED" for a in row["axes"])


@pytest.mark.parametrize("line", [
    "We retain ownership of your content after termination.",
    "Customers should not store personal data in project notes.",
    "We keep your content safe for as long as you use the service.",
    "Staff receive AI training to protect your personal data.",
    "We may train our models on prompts from free users.",
])
def test_unrelated_data_language_cannot_decide_commercial_defaults(line):
    row = audit._public_clause_analysis("vendor.example", {"terms.md": line}, {})
    assert axis(row, DATA)["headline_claim"] == "Unverified in public pages"
    assert not quotes(row)


def test_public_clauses_are_specific_to_subject_and_trigger():
    body = """We delete customer data within 30 days after termination.
Service credits of 10% will be issued for uptime below 99.9%.
Customer may publish benchmark results without our approval."""
    row = audit._deterministic_bundle_fallback_analysis("vendor.example", {"terms.md": body}, [])
    assert axis(row, DATA)["witness"]["max_retention_days"] is None
    assert not quotes(row, RENEWAL)
    assert "10%" in quotes(row, SLA)
    assert "publish benchmark results" in quotes(row, BENCHMARK)
    assert axis(row, BENCHMARK)["witness"]["can_publish_benchmarks_without_consent"] is True


def test_direct_crawler_does_not_contact_private_or_plain_http_targets(monkeypatch):
    monkeypatch.setattr(audit.urllib.request, "build_opener", lambda *_: pytest.fail("unexpected request"))
    result = audit._fallback_direct_scrape("localhost", seed_urls=["http://example.org", "https://127.0.0.1/dpa"])
    assert not result["bundle"] and not result["gated_pages"]
