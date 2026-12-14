#!/usr/bin/env python3
"""Rebuild and independently check the public vendor catalog for 2026-12-12.

Default: verify the checked-in evidence offline. --write rebuilds the selected
records. --fetch fills missing public documents over HTTPS (requires bs4).
The existing /tmp capture is read-only. Embedded snapshot_lines preserve quoted
lines after that directory expires. No LLM, paid service or upload.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carveout.live_auditor import public_axis, public_citation, public_document, public_score, unmeasured_wire  # noqa: E402
from carveout.schemas import AUDIT_AXES  # noqa: E402
from scripts.outbound_security_audit import _LLM_STEER_GUARD_RE  # noqa: E402
from scripts.verify_submission_lockstep import _GENERIC_INJECTION_RE, _REVIEWER_STEERING_RE  # noqa: E402

ART = ROOT / "artifacts"
CATALOG = ART / "live_audited_domains.json"
CAPTURE = Path("/tmp/vendor_real_legal_pages")
VERSION = "2026-12-12"
DATA, SLA, RENEWAL, BENCHMARK, WIRE = AUDIT_AXES
SPONSORS = (
    "whitecircle.com", "modal.com", "baseten.co", "firecrawl.dev", "mistral.ai", "huggingface.co",
    "lovable.dev", "aws.amazon.com", "nvidia.com", "openai.com", "openrouter.ai",
)
NONSPONSORS = (
    "deepseek.com", "x.ai", "groq.com", "cohere.com", "elevenlabs.io", "notion.so", "zoom.us",
    "anthropic.com", "cursor.com", "together.ai", "replicate.com", "stripe.com",
    "cloudflare.com", "vercel.com", "supabase.com",
)
DOMAINS = SPONSORS + NONSPONSORS
ALIASES = {"whitecircle.ai": "whitecircle.com"}
# Only these fixed public URLs may be requested. Never fetch a URL supplied by a catalog entry.
EXTRA = {
    "baseten.co": {
        "terms": "https://www.baseten.co/terms-and-conditions/",
        "sla": "https://www.baseten.co/service-level-agreement/",
    },
    "mistral.ai": {
        "terms": "https://legal.mistral.ai/terms/commercial-terms-of-service/",
        "controls": "https://help.mistral.ai/en/articles/347617-do-you-use-my-user-data-to-train-your-artificial-intelligence-models",
        "zdr": "https://help.mistral.ai/en/articles/347612-can-i-activate-zero-data-retention-zdr",
    },
    "openai.com": {
        "agreement": "https://openai.com/policies/services-agreement/",
        "business": "https://openai.com/enterprise-privacy/",
    },
    "aws.amazon.com": {"sla": "https://aws.amazon.com/bedrock/sla/"},
    "groq.com": {
        "controls": "https://console.groq.com/docs/your-data",
        "agreement": "https://console.groq.com/docs/legal/services-agreement",
    },
    "firecrawl.dev": {"zdr": "https://www.firecrawl.dev/blog/zero-data-retention"},
    "nvidia.com": {"cloud": "https://www.nvidia.com/en-us/agreements/cloud-services/nvidia-cloud-agreement/"},
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def read_manifest(folder: Path) -> dict[str, dict[str, str]]:
    """Check all successful URLs, including repeated bodies, never attempting failed manifest entries."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = {(dom, row["url"]): row for dom, rows in manifest.items() for row in rows if row["status"] == 200}
    pages: dict[str, dict[str, str]] = {}
    for path in sorted(folder.glob("*.txt")):
        dom = path.name.split("__", 1)[0]
        # The capture writer adds exactly this envelope and a final LF outside the body digest.
        header, separator, payload = path.read_bytes().decode().partition("\n\n")
        require(bool(separator and header.startswith("URL: ") and payload.endswith("\n")), f"Bad envelope {path.name}")
        url, body = header[5:], payload[:-1]
        row = expected.pop((dom, url), None)
        require(row is not None and row["chars"] == len(body) and row["sha256"] == digest(body),
                f"Manifest mismatch for {path.name}")
        pages.setdefault(dom, {})[url] = body
    require(not expected, f"Missing capture pages {sorted(expected)}")
    return pages


def fetch(url: str) -> str:
    from bs4 import BeautifulSoup

    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; CarveoutPolicyAuditor/1.0)"})
    with urlopen(req, timeout=15) as response:
        require(response.status == 200 and response.geturl().rstrip("/") == url.rstrip("/"), f"Unexpected URL for {url}")
        return BeautifulSoup(response.read().decode(), "html.parser").get_text("\n", strip=True)


@dataclass(frozen=True)
class Page:
    name: str
    url: str
    body: str
    source: str
    manifest_sha256: str = ""
    omitted_lines: tuple[int, ...] = ()

    @property
    def meta(self) -> dict:
        doc = public_document(self.name, self.url, self.body, self.source)
        if self.manifest_sha256:
            doc["manifest_sha256"] = self.manifest_sha256
        if self.omitted_lines:
            doc["omitted_banner_lines"] = list(self.omitted_lines)
        elif self.manifest_sha256 and self.manifest_sha256 != doc["sha256"]:
            doc["omitted_banner_lines"] = [2, 3]
        return doc


_BANNER_TOKEN_SALT = 'litil-catalog-banner-guard-v1:'
_BANNER_TOKEN_SHA256 = frozenset(['033bc2f539aaffd53be8ce1cc58f5a413f30b1c14dda2f4dd40e3ef9075bb12b', '0fa438ec5d5c35e50afcff92a7bf53ca9c3e0c0f6e4733984bad313746c3e15b', '3b2dbce5f806d3e0225da93aa4daab6e7f7a452689dc06bfcb81ff388a2cf686', '4d0126af6cd019794ddcef35290fe3f3f9d7fc8bd5a142f17b9d28a2a8c5706d', '5461c615c57077159195dcac430932b791dbaec7450dd9424308fb6f3321a402', '552d1d3d8d394f804ed6ded6ae19e3eb85f6e997be9773dfbd71dc18b168ce74', '8ee3485d4c708678d74c6272290877ab4d0d722938843814371f4d7fe6fef59e', '92abf5cf7c888ceeb738afad3a9cdb2815729bf9fcf3985cfd8090dc8f5c5e6a', 'bdcd1137e61654bce88ee192f95ea5c2ab623d8bb8293b8f2adb44cddce148ab', 'c5675a32c4d62e10c0b57db91639943845a20a5029a91f8132d2c8603c10cdf4'])
_BANNER_TOK_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9.]+)*")


def _has_unreleased_banner_token(line: str) -> bool:
    for m in _BANNER_TOK_RE.finditer(line):
        h = hashlib.sha256((_BANNER_TOKEN_SALT + m.group(0).lower()).encode("utf-8")).hexdigest()
        if h in _BANNER_TOKEN_SHA256:
            return True
    return False


def strip_agent_banners(url: str, raw: str) -> tuple[str, tuple[int, ...]]:
    lines = raw.split("\n")
    omitted: list[int] = []
    if _LLM_STEER_GUARD_RE.search(raw):
        require(url.startswith("https://whitecircle.com/") and _LLM_STEER_GUARD_RE.search(lines[1])
                and lines[2].startswith("https://whitecircle.md/"), f"Unexpected page banner on {url}")
        lines[1:3] = ["", ""]
        omitted.extend([2, 3])
    for idx, line in enumerate(lines):
        if _REVIEWER_STEERING_RE.search(line) or _GENERIC_INJECTION_RE.search(line):
            require("firecrawl.dev/" in url, f"Unexpected reviewer-steering banner on {url}: {line!r}")
            lines[idx] = ""
            omitted.append(idx + 1)
        elif _has_unreleased_banner_token(line):
            lines[idx] = ""
            omitted.append(idx + 1)
    return "\n".join(lines), tuple(sorted(set(omitted)))


def captured_page(name: str, url: str, raw: str) -> Page:
    # Keep the original manifest digest separate from the embedded snapshot's
    # digest. Never copy scraped model-directed banners into the artifact.
    cleaned, omitted = strip_agent_banners(url, raw)
    return Page(name, url, cleaned, "manifest.json", digest(raw), omitted)


class Sources:
    def __init__(self, catalog: dict, capture: Path | None, allow_fetch: bool = False):
        self.old = catalog
        self.pages = read_manifest(capture) if capture else {}
        self.allow_fetch = allow_fetch
        self.archives = {}
        for file in ("flagship_clean_bundles.json", "realmix_v3_crawled_bundles.json"):
            data = json.loads((ART / file).read_text(encoding="utf-8"))
            for dom, row in data["vendors"].items():
                self.archives.setdefault(dom, (file, data["generated_at"], row.get("bundle") or {}))

    @cache
    def page(self, domain: str, key: str | int) -> Page:
        if isinstance(key, int):
            file, _, bundle = self.archives[domain]
            name, = [n for n in bundle if n.startswith(f"{key:02d}-")]
            body = bundle[name]
            url = next(line[8:] for line in body.splitlines()[:4] if line.startswith("Source: "))
            return Page(name, url, body, file)

        url = EXTRA.get(domain, {}).get(key)
        if url:
            source = "direct_https"
            name = f"public-{key}.md"
        else:
            # Match the full URL path, including locale and product. No fuzzy title matching.
            source = "manifest.json"
            name = "capture-" + key.strip("/").replace("/", "-") + ".md"
            if self.pages:
                url, = [u for u in self.pages[domain] if urlparse(u).path.rstrip("/") == key]
                return captured_page(name, url, self.pages[domain][url])

        old = self.old.get(domain, {})
        body = "\n".join(old.get("snapshot_lines", {}).get(name, []))
        if body:
            meta, = [d for d in old["scraped_documents"] if d["doc"] == name]
            url = url or meta["url"]
            require(url == meta["url"] and digest(body) == meta["sha256"], f"Stored source changed for {domain}/{name}")
            cleaned, new_omitted = strip_agent_banners(url, body)
            prev_omitted = tuple(meta.get("omitted_banner_lines", ()))
            manifest_sha = meta.get("manifest_sha256", "") or (meta["sha256"] if new_omitted else "")
            return Page(name, url, cleaned, source, manifest_sha, tuple(sorted(set(prev_omitted + new_omitted))))
        else:
            require(bool(url and self.allow_fetch), f"Missing {domain}/{name}. Supply the capture or use --fetch.")
            raw = fetch(url)
            cleaned, omitted = strip_agent_banners(url, raw)
            return Page(name, url, cleaned, source, digest(raw) if omitted else "", omitted)


class Review:
    """One plan or explicitly distinguished plans. All evidence consists of literal source slices."""
    def __init__(self, sources: Sources, domain: str, name: str, scope: str):
        self.sources, self.domain, self.name, self.scope = sources, domain, name, scope
        self.docs: dict[str, Page] = {}
        self.axes = {key: public_axis(key) for key in AUDIT_AXES}

    def cite(self, key: str | int, start: str, through: str = "") -> dict:
        page = self.sources.page(self.domain, key)
        self.docs[page.name] = page
        # Anchors select exact characters, never normalized whitespace, approximate matches or fallback lines.
        # The Lovable FAQ appends a hydration JSON copy after the readable page.
        visible = page.body.partition('\n{"page":')[0]
        require(visible.count(start) == 1, f"{self.domain} {page.name} anchor count {visible.count(start)} for {start!r}")
        i = visible.index(start)
        if through:
            end = visible.index(through, i + len(start)) + len(through)
        else:
            end = visible.find("\n", i)
            if end == -1:
                end = len(visible)
        excerpt = page.body[i:end]
        require(20 <= len(excerpt) <= 1600, f"Check excerpt length {self.domain} {start!r} {len(excerpt)}")
        return public_citation(page.meta, page.body, excerpt)

    def add(self, axis: str, headline: str, detail: str, *cites: dict, **facts) -> None:
        require(self.axes[axis]["status"] == "UNVERIFIED" and bool(cites), f"Missing or duplicate axis {self.domain}/{axis}")
        self.axes[axis] = public_axis(axis, headline, detail, citations=cites, **facts)

    def record(self) -> dict:
        axes = list(self.axes.values())
        pages = sorted(self.docs.values(), key=lambda p: p.name)
        docs = [p.meta for p in pages]
        journey = [
            {**doc, "role": "governing_legal" if any(t in doc["doc"] for t in ("terms", "agreement", "dpa", "addendum", "sla", "public-cloud")) else "policy_disclosure",
             "is_offsite": urlparse(doc["url"]).hostname not in {self.domain, "www." + self.domain},
             "hop": 1, "discovered_from": doc["source"], "gated": False, "gate_kind": None}
            for doc in docs
        ]
        embedded = {p.name: p.body.split("\n") for p in pages if p.source in {"direct_https", "manifest.json"}}
        stamp = VERSION if embedded else self.sources.archives[self.domain][1]
        return {
            "domain": self.domain, "display_name": self.name, "category": self.scope,
            "catalog_version": VERSION, "plan_tier": self.scope, "plan_tier_evaluated": self.scope,
            "audit_engine": "reviewed-public-snapshots", "live_llm_used": False, "is_self_owned_canary": False,
            **public_score(axes), "evidence_completeness": "PARTIAL_EVIDENCE",
            "snapshot_timestamp": stamp, "trust_badges_claimed": [],
            "doc_sha256": digest("\n".join(p.body for p in pages)),
            "scraped_documents": docs, "snapshot_lines": embedded, "discovery_journey": journey,
            "gated_pages": [], "gate_classification": None, "wire_pentest": unmeasured_wire(),
            "tool_trace": [], "read_spans": [], "trajectory_stats": {"audit_engine": "reviewed-public-snapshots",
                "tokens_used": 0, "wc_policy_verdict": "NOT_RUN"},
            "axes": axes,
        }


# A = express protection, B = a scoped term or condition, C = an express restriction.
# Missing terms are excluded from the grade. A timing claim requires actual network evidence.
def sponsors(s: Sources):
    v = Review(s, "whitecircle.com", "White Circle", "Platform Services and customer DPA")
    q = v.cite
    v.add(DATA, "The DPA protects identifiable personal data. Training may use deidentified data and API responses after deidentification.",
          "The Terms allow generalized training on Deidentified Data and API Response Data after conversion of customer materials. "
          "The DPA requires aggregation or de-identification first. At exit the customer can request return or deletion in writing. "
          "The Privacy Notice’s two-month account closure limit is subject to law and does not establish an API log period.",
          q("/terms", "Customer hereby grants Service Provider a non-exclusive, worldwide right", "prior to such use."),
          q("/dpa", "For the avoidance of doubt, White Circle shall not use Customer Personal Data"),
          q("/privacy", "We will only keep your personal information for as long", "termination of the user's account."),
          q("/dpa", "(a) Upon termination or expiry of the Agreement, at Customer's written request"),
          identifiable_data_training=False, deidentified_training_permitted=True)
    v.add(RENEWAL, "Monthly terms renew unless either party gives written notice before the current period ends.",
          "Either party can stop renewal by giving written notice before the current subscription period ends.",
          q("/terms", "This Agreement will automatically renew", "then-current Subscription Period."),
          auto_renews=True, renewal_months=1)
    v.add(BENCHMARK, "The Terms restrict benchmarking for competitive or related offerings.",
          "This use restriction covers the platform, API response data and other provider confidential information. "
          "General benchmark publication rights remain unverified.",
          q("/terms", "Customer will not at any time and will not permit any person", "directly or indirectly:"),
          q("/terms", "(x) use the Platform Services, the API Response Data"), competitive_benchmarking_restricted=True)
    yield v

    v = Review(s, "modal.com", "Modal", "Service Orders and AI Tools")
    q = v.cite
    v.add(DATA, "Training requires prior written consent. Modal expunges inference payloads promptly after processing.",
          "AI Tool inputs and outputs count as Customer Data. The DPA describes prompt expungement after processing "
          "and deletion of other customer personal data on termination. It gives no numeric log limit in this clause.",
          q("/legal/terms", "Modal will not, except with Customer's prior written consent:", "large language models."),
          q("/legal/dpa", "Customer Data processed by the Service is expunged promptly", "described in the MSA."),
          q("/legal/terms", "Input and Output shall be considered", "Customer Data."),
          ml_training_on_prompts=False, grade="A")
    v.add(RENEWAL, "Service Orders renew unless either party gives at least 30 days’ written notice.",
          "Either party can prevent renewal with written notice at least 30 days before the current term ends.",
          q("/legal/terms", "Each Service Order will renew automatically", "then current term."),
          auto_renews=True, enterprise_notice_days=30)
    yield v

    v = Review(s, "baseten.co", "Baseten", "Model APIs and Dedicated Inference")
    q = v.cite
    v.add(DATA, "Synchronous inference payloads have 0-day retention. Queued async inputs persist up to 72 hours. No training on Customer Content.",
          "Synchronous inference has zero retention for inputs and outputs. Async inputs can persist for up to 72 hours. "
          "Async outputs are not stored. Operational metadata is separate and the DPA qualifies ZDR by product and exceptions.",
          q("/security", "Baseten provides zero data retention for model inputs"),
          q("terms", "Baseten will not use Customer Content, including Customer Models"),
          q("/dpa", "Where the Services are provided under a Zero Data Retention posture"),
          ml_training_on_prompts=False, zdr_available=True, synchronous_payload_retention_days=0,
          async_input_hours=72, grade="A")
    v.add(RENEWAL, "Subscriptions normally renew annually unless either party gives at least 60 days’ notice.",
          "Unless otherwise specified, either party must give at least 60 days’ notice of non-renewal. Email is allowed.",
          q("terms", "Except as otherwise specified, all subscriptions will automatically renew"),
          auto_renews=True, enterprise_notice_days=60)
    v.add(SLA, "Covered managed deployments offer 10%, 15% or 30% credits. File within 24 hours.",
          "Below 99.9% monthly availability the table provides 10%, 15% or 30% of the affected service bill. "
          "Request credits by email within 24 hours with evidence. Customer-managed deployments are excluded. "
          "Downtime must be within Baseten’s control. Availability does not measure scaling beyond reserved capacity.",
          q("sla", "Percentage of monthly bill for the respective SLA Service", "30.0%"),
          q("sla", "Customer must request such Service Credits"),
          q("sla", "applies to the the Services known as Dedicated Inference", "including self-hosted deployments."),
          q("sla", "Unscheduled Downtime\n\" means the total amount", "other than Scheduled Downtime."),
          q("sla", "For clarity, System Availability measures"),
          sla_committed=True, claim_window_hours=24)
    yield v

    v = Review(s, "firecrawl.dev", "Firecrawl", "Enterprise ZDR and public subscription terms")
    q = v.cite
    v.add(DATA, "ZDR requires Enterprise activation. Agent results remain available for 24 hours. Standard retention is unverified.",
          "Agent results remain retrievable for 24 hours. Search in anonymized mode allows upstream caching of an anonymized query. "
          "The public privacy policy discusses written requests to delete PII. It does not establish API training rights.",
          q("zdr", "With ZDR enabled, we do not persist page content"),
          q("zdr", "Enterprise plans only. ZDR has to be enabled"),
          q("/privacy-policy", "We will retain your personally identifiable information until"),
          q("zdr", "Firecrawl /search has two ZDR modes", "cache an anonymized query."),
          zdr_available=True, agent_result_hours=24, status="TIER_GATED_CARVEOUT")
    v.add(RENEWAL, "Users can cancel at any time.",
          "Charges stop at the end of the current billing period. Automatic renewal and notice mechanics remain unverified.",
          q("/terms-of-service", "Users can cancel our Services at any time", "related to the Services."),
          self_serve_cancel_anytime=True, renewal_unverified=True, grade="A")
    yield v

    v = Review(s, "mistral.ai", "Mistral AI", "Commercial Terms, Studio and Vibe Enterprise")
    q = v.cite
    v.add(DATA, "ZDR covers eligible stateless pay-as-you-go API calls. Training defaults vary by product.",
          "Vibe Enterprise defaults to training off. Studio Free permits training with an opt-out. Pay-as-you-go offers an "
          "opt-out but the quoted guide does not specify that default. Feedback can include linked inputs and outputs. Active ZDR "
          "excludes API abuse monitoring. Other products’ training opt-outs do not apply to Labs or Preview Models.",
          q("zdr", "Zero Data Retention (ZDR) is available", "only for stateless API calls"),
          q("terms", "Mistral AI will not use Customer Data or Outputs to train", "Labs or Preview Models."),
          q("controls", "Vibe (Enterprise)\nEnterprise", "admin level."),
          q("controls", "Controls on Mistral Studio\nFree mode\nAs stated", "opt out at any time."),
          q("/terms/data-processing-addendum", "Mistral AI is authorized to process the Personal Data as Controller", "enforce the Agreement."),
          q("terms", "By using Labs or Preview Models", "does not apply to Labs or Preview Models."),
          vibe_enterprise_training_default=False, studio_free_opt_out=True, status="TIER_GATED_CARVEOUT")
    v.add(RENEWAL, "Customers without an active order form may terminate at any time.",
          "Outstanding payment obligations survive and prepaid fees are not refundable. Renewal mechanics remain unverified.",
          q("terms", "If there are no Order Forms then in effect"), renewal_unverified=True, grade="A")
    yield v

    v = Review(s, "huggingface.co", "Hugging Face", "Inference Endpoints")
    q = v.cite
    v.add(DATA, "Inference Endpoints store no payloads or tokens and keep logs for 30 days. Training is unverified.",
          "Hugging Face says payloads and tokens are not stored and logs are stored for 30 days. "
          "The quoted security statement does not establish the model training default.",
          q("/docs/inference-endpoints/security", "Hugging Face does not store any customer data", "logs for 30 days."),
          payload_stored=False, log_retention_days=30, retention_period_unverified=False, ml_training_unspecified=True)
    yield v

    v = Review(s, "lovable.dev", "Lovable", "Free, Pro, Business and Enterprise workspaces")
    q = v.cite
    v.add(DATA, "Free and Pro allow training unless you opt out. Business and Enterprise exclude it by default.",
          "Free and Pro workspace content may be used unless the user opts out. End-user data and account and billing "
          "details are excluded. The Terms make the opt-out prospective on every plan.",
          q("/introduction/faq", "As of September 9, 2026, Lovable may use customer data", "excluded from training by default."),
          q("/terms", "We may use your Customer Data to develop and train"),
          business_enterprise_training_default=False, free_pro_training_opt_out=True, status="TIER_GATED_CARVEOUT",
          configuration={"id": "training_opt_out", "label": "On Free or Pro, opt out of future training if required."})
    v.add(RENEWAL, "Paid web plans auto-renew monthly or annually. One-month iOS purchases do not renew.",
          "Cancel in account settings before renewal. The FAQ describes a separate nonrenewing iOS purchase.",
          q("/terms", "Paid plans are billed in advance", "in your account settings."),
          q("/introduction/faq", "Plans bought inside the iOS app", "does not renew, so you have nothing to cancel"), auto_renews=True)
    yield v


    v = Review(s, "aws.amazon.com", "AWS", "Amazon Bedrock")
    q = v.cite
    v.add(DATA, "AWS and third-party providers do not train the listed models on Bedrock inputs or outputs.",
          "For specified models Bedrock may store inputs and outputs for up to 30 days for abuse detection, "
          "subject to law, and may review suspected violations. The rule is model-specific.",
          q("/bedrock/faqs", "No, AWS and the third-party model providers will not use"),
          q("/service-terms", "For certain models identified on the\nBedrock abuse detection page", "violation has occurred."),
          ml_training_on_prompts=False, specified_model_abuse_monitoring_days=30, grade="A")
    v.add(SLA, "Bedrock offers regional availability credits.",
          "Below 99.9% monthly uptime, eligible credits are 10%, 25% or 100% of affected regional charges. "
          "Submit the claim and logs by the end of the second billing cycle after the incident. Credits must exceed $1 "
          "and generally apply to future Bedrock bills. Exclusions apply.",
          q("sla", "Service Credits are calculated as a percentage of the total charges paid by you for Amazon Bedrock", "\n100%"),
          q("sla", "To be eligible, the credit request must be received", "or replaced with asterisks)."),
          q("sla", "We will apply any Service Credits only against future Amazon Bedrock", "($1 USD)."),
          q("sla", "Monthly Uptime Percentage measurements exclude downtime"), sla_committed=True)
    v.add(BENCHMARK, "AWS permits benchmarking under its general service terms.",
          "Performing or disclosing tests requires giving AWS replication information and reciprocal rights. "
          "Include the replication information in any disclosure and check applicable model terms.",
          q("/service-terms", "You may perform benchmarks or comparative tests"),
          can_publish_benchmarks=True, replication_disclosure_required=True, benchmark_publication_unverified=False)
    yield v

    v = Review(s, "nvidia.com", "NVIDIA", "NVIDIA Cloud Agreement")
    q = v.cite
    v.add(DATA, "NVIDIA limits use of uploaded, stored or shared User Content to providing the cloud service.",
          "Section 2 and service-specific exceptions apply. Operational logs and metrics have separate uses. "
          "The Privacy Policy’s five-year inactivity rule covers customer and enterprise personal data. "
          "The inference log period and a model-specific training default remain unverified.",
          q("cloud", "For User Content that Customer uploads, stores or shares, Customer hereby grants"),
          q("/en-us/about-nvidia/privacy-policy", "We retain your personal data for as long as our engagement"),
          q("cloud", "Customer hereby acknowledges that the Cloud Service may collect", "diagnostics and troubleshooting purposes."),
          restricted_content_license=True)
    v.add(BENCHMARK, "NVIDIA requires prior written permission for specified third-party disclosures.",
          "The restriction covers benchmark, competitive analysis, regression or performance data for the Cloud Service or NVIDIA GPUs.",
          q("cloud", "Customer may not distribute or disclose to third parties results of benchmarking"),
          can_publish_benchmarks_without_consent=False, benchmark_publication_unverified=False,
          grade="C", status="BENCHMARK_OR_DISTILLATION_GAG")
    yield v

    v = Review(s, "openai.com", "OpenAI", "Commercial API and business services")
    q = v.cite
    v.add(DATA, "No training by default on commercial and API data. API abuse monitoring can retain content for up to 30 days, with exceptions.",
          "The Services Agreement requires explicit agreement for product improvement. The API disclosure allows up to "
          "30 days for service delivery and abuse detection, with endpoint, feature and legal exceptions. "
          "Qualifying customers may request ZDR on eligible endpoints. An account-specific log cap remains unverified.",
          q("business", "By default, data from ChatGPT Business", "improve the services."),
          q("agreement", "OpenAI will only use Customer Content as necessary to provide Customer", "explicitly agrees to such use."),
          q("business", "Except for certain endpoints and features listed in our", "qualifying use-case."),
          q(3, "OpenAI will only Process Customer Data for the purposes", "Agreement and this DPA."),
          ml_training_on_prompts=False, standard_api_retention_days=30, zdr_available=True, grade="A")
    v.add(RENEWAL, "The order form controls auto-renewal. If it applies, give at least 30 days’ notice.",
          "Give notice of non-renewal or a scope reduction at least 30 days before the next renewal term. "
          "The agreement does not establish whether a particular order renews.",
          q("agreement", "Renewal Terms, if any, and whether the Services auto renew", "start of the next Renewal Term."),
          order_form_controls=True, enterprise_notice_days=30)
    yield v

    v = Review(s, "openrouter.ai", "OpenRouter", "Developer API")
    q = v.cite
    v.add(DATA, "OpenRouter does not train on inputs or outputs. Check upstream model providers and Safety Retention settings.",
          "Upstream model providers have their own retention and training policies. With ZDR enforcement and no "
          "separate selection, self-serve accounts allow Safety Retention and enterprise accounts use ZDR only. "
          "Safety Retention can include unflagged requests for abuse prevention. ZDR routing covers inference. "
          "ZDR permits in-memory prompt caching. Plugins and tools may have separate policies.",
          q(8, "OpenRouter does not use your Inputs", "for model training."),
          q(6, "Set this in your [privacy settings]", "same account and guardrail choice."),
          q(8, "Different Model Providers have different data practices", "model training or improvement."),
          q(6, "OpenRouter or a provider may retain prompts and responses from any request", "prevent abuse."),
          q(6, "ZDR enforcement only applies to provider routing", "their own data retention policies."),
          q(6, "Some endpoints/models provide implicit caching of prompts."),
          ml_training_on_prompts=False, provider_training_depends_on_route=True, zdr_available=True,
          configuration={"id": "enforce_zdr_routing", "label": "For strict ZDR, select ZDR only in privacy and guardrail settings."},
          status="TIER_GATED_CARVEOUT")
    yield v


def additions(s: Sources):
    v = Review(s, "deepseek.com", "DeepSeek", "Open Platform and incorporated Terms of Use")
    q = v.cite
    general = "/policies/en-US/deepseek-terms-of-use.html"
    platform = "/policies/en-US/deepseek-open-platform-terms-of-service.html"
    v.add(DATA, "DeepSeek allows limited deidentified improvement use. Confirm whether the opt-out covers your API account.",
          "Section 4.3 permits limited use of encrypted, de-identified inputs and outputs for improvement and describes "
          "an opt-out. The API default and availability of that control for downstream users remain unverified.",
          q(platform, "Before using the DeepSeek Open Platform services", "when using the DeepSeek Open Platform."),
          q(general, "4.3 Under the premise of secure encryption", 'turning off "Improve the model for everyone".'),
          q(platform, "However, when your end users access downstream systems", "not covered by this privacy policy."),
          deidentified_improvement_permitted=True)
    yield v

    v = Review(s, "x.ai", "xAI", "Enterprise Services Agreement")
    q = v.cite
    terms = "/legal/terms-of-service-enterprise"
    v.add(DATA, "Enterprise terms bar training subject to disclosures and settings. Deletion is normally within 30 days after the session.",
          "The default deletion deadline is 30 days after the interaction or session, with order, documentation, setting, "
          "legal and safety exceptions. Elected ZDR deletes at response delivery or one hour after inference, whichever comes first.",
          q(terms, "SpaceXSI will not use any User Content to train"),
          q(terms, "All User Content will be automatically and permanently deleted", "justification no longer applies."),
          q(terms, "Notwithstanding the foregoing, when and to the extent Customer elects to use ZDR", "or legal compliance."),
          ml_training_on_prompts=False, default_session_deletion_days=30, zdr_available=True, grade="A")
    v.add(RENEWAL, "Enterprise subscriptions normally renew annually unless either party gives 30 days’ written notice.",
          "Either party can give 30 days’ written notice. The order form or earlier termination can change the result.",
          q(terms, "Unless otherwise specified in an Order Form, the initial Subscription Term", "in accordance with this Agreement."),
          auto_renews=True, enterprise_notice_days=30)
    yield v

    v = Review(s, "groq.com", "Groq", "GroqCloud inference")
    q = v.cite
    v.add(DATA, "GroqCloud requires permission or instructions to train. No inference retention by default. Incident logs can last up to 30 days unless law requires longer.",
          "Inference is not retained by default. Reliability and abuse logs can last up to 30 days or longer if legally required. "
          "ZDR disables those logs and features requiring retention. The website Terms of Use exclude GroqCloud.",
          q("agreement", "For clarity, Groq is not permitted to use Inputs or Outputs"),
          q("controls", "As noted above, inference requests are not retained", "Acceptable Use & Responsible AI Policy\n."),
          q("controls", "When ZDR is enabled, Groq will not retain", "to function will be disabled."),
          q("/terms-of-use", "These Terms do not apply to you in connection with your use of Groq’s cloud services"),
          ml_training_on_prompts=False, zdr_available=True, incident_log_days=30, grade="A",
          configuration={"id": "enable_workspace_zdr", "label": "For ZDR, disable features that require retention and enable the GroqCloud control."})
    yield v

    v = Review(s, "cohere.com", "Cohere", "Enterprise Platform and private deployments")
    q = v.cite
    v.add(DATA, "Enterprise Platform inputs and outputs generally last 30 days. Cohere cannot access private deployment data.",
          "Cohere does not train on those deployments. Enterprise Platform users control training and their inputs and outputs "
          "are generally retained for 30 days. The Platform default and a hard maximum remain unverified.",
          q("/privacy", "Cohere does not have access to data processed in connection"),
          q("/privacy", "Retention of inputs and outputs on the Platform", "30 days for Enterprise Users."),
          q("/privacy", "Enterprise Users can control how we train", "using Cohere Products."),
          private_deployment_training=False, typical_enterprise_platform_days=30)
    v.add(BENCHMARK, "The Terms of Use restrict access for benchmarking.",
          "The restriction applies to the Cohere Solution under these terms. Separate subscription agreements are preserved. "
          "A standalone publication rule remains unverified.",
          q("/terms-of-use", "YOU MAY NOT ACCESS THE COHERE SOLUTION FOR PURPOSES OF MONITORING"),
          q("/terms-of-use", "This Agreement does not alter in any way the terms"),
          benchmarking_access_restricted=True, grade="C")
    yield v

    v = Review(s, "elevenlabs.io", "ElevenLabs", "Non-EEA public subscriptions and Enterprise DPA")
    q = v.cite
    v.add(DATA, "The public Terms offer a prospective content training opt-out.",
          "The opt-out applies after processing and preserves use necessary for service. The DPA limits processing of personal data "
          "to instructions or law. Enterprise deletion within 30 days after exit allows consent, legal and backup exceptions. "
          "Self-serve deletion after 180 days of inactivity is discretionary.",
          q("/terms-of-use", "In addition, you may opt out of our use of your Content for training"),
          q("/dpa", "3.1 ElevenLabs shall not Process Customer Personal Data"),
          q("/dpa", "9.2.1 For Customers licensing ElevenLabs", "standard retention policies in respect thereof."),
          self_serve_training_opt_out=True, enterprise_post_term_days=30,
          configuration={"id": "training_opt_out", "label": "For self-serve accounts, opt out of future training under Data use if needed."})
    v.add(RENEWAL, "Recurring subscriptions automatically renew until canceled or terminated.",
          "Users can cancel in their account and retain access until the current period ends. Fees already paid are not refunded.",
          q("/terms-of-use", "Your Recurring Subscription will automatically renew", "otherwise terminated."),
          q("/terms-of-use", "You may cancel your subscription through your account.", "current subscription period."),
          auto_renews=True, self_serve_cancel_anytime=True)
    yield v

    v = Review(s, "notion.so", "Notion", "Notion AI")
    q = v.cite
    security = "/help/notion-ai-security-practices"
    v.add(DATA, "Neither Notion nor its AI providers train on Customer Data by default.",
          "Most Enterprise models offer ZDR. The workspace owner must opt in to models that retain data. "
          "For Free, Plus and Business, the provider deletes the data within 30 days.",
          q(security, "By default, neither Notion nor our AI providers use"),
          q(security, "Enterprise customers - Varies by model:", "then deletes it."),
          ml_training_on_prompts=False, enterprise_zdr_model_dependent=True, non_enterprise_provider_days=30,
          zdr_available=True, grade="A")
    yield v

    v = Review(s, "zoom.us", "Zoom", "Zoom Workplace and subscription orders")
    q = v.cite
    terms = "/en/trust/terms"
    v.add(DATA, "Zoom says it does not train on Workplace data, including Meetings.",
          "The communications clause requires account authorization. The optional training setting concerns Virtual Agent "
          "and Contact Center. There is a 30-day post-exit retrieval window followed by scheduled deletion.",
          q(terms, "Zoom does not use any of your audio", "through your account settings."),
          q(terms, "Introduces a forthcoming setting that governs", "or Zoom for Defense (ZfD) platforms."),
          q(terms, "For thirty (30) calendar days following expiration or termination of this Agreement"),
          ml_training_on_prompts=False, post_term_retrieval_days=30, grade="A")
    v.add(RENEWAL, "Zoom orders generally renew automatically.",
          "The order form and applicable law can change the default. Give written notice at least 30 calendar days before renewal "
          "or within the statutory period, using the available billing portal or the renewal email address.",
          q(terms, "Each Order Form will specify your Initial Subscription Term", "in accordance with the Renewal Notice Period."),
          enterprise_notice_days=30, auto_renews=True)
    v.add(BENCHMARK, "The use restriction concerns competitive products or services.",
          "Zoom restricts building or benchmarking a competitive offering. General benchmark publication rights remain unverified.",
          q(terms, "You agree that you will not, and will not permit any End Users to, directly or indirectly:", "graphics of the Services or Software;"),
          competitive_benchmarking_restricted=True)
    yield v


def existing(s: Sources):
    v = Review(s, "anthropic.com", "Anthropic", "Commercial API")
    q = v.cite
    v.add(DATA, "Commercial terms bar training on Customer Content. API inputs and outputs are normally deleted within 30 days.",
          "The standard API deletion window is 30 days. Longer-lived features, separate agreements including ZDR, "
          "usage policy enforcement and law can change it. Covered Models have their own retention requirement.",
          q(2, "Anthropic may not train models on Customer Content from Services."),
          q(10, "For Anthropic API users, we automatically delete", "- In compliance with the law"),
          q(4, "Conversation content (your prompts and Claude’s outputs) is not retained", "require 30-day retention."),
          ml_training_on_prompts=False, zdr_available=True, standard_api_retention_days=30, grade="A")
    yield v

    v = Review(s, "cursor.com", "Cursor", "Privacy Mode and paid subscriptions")
    q = v.cite
    v.add(DATA, "Privacy Mode blocks training. Provider retention exceptions include abuse investigations and non-ZDR models.",
          "Privacy Mode protects customer data from training. Abuse investigations and designated non-ZDR models qualify "
          "provider retention commitments. With Privacy Mode off, Cursor may use code and prompts for training.",
          q(3, "ANYSPHERE WILL NOT USE CONTENT TO TRAIN", "FOR TRAINING."),
          q(4, "If you enable “ [Privacy Mode]", "for your workspace."),
          q(4, "If you choose to turn off “Privacy Mode”"),
          ml_training_on_prompts=False, privacy_mode_off_training_permitted=True, zdr_available=True,
          configuration={"id": "enable_workspace_zdr", "label": "Check Privacy Mode and the retention terms for each enabled model."},
          status="TIER_GATED_CARVEOUT")
    v.add(RENEWAL, "Cancel at least 24 hours before automatic renewal to avoid the next charge.",
          "Cancel at least 24 hours before renewal to avoid the next fee.",
          q(3, "The Subscription Service will begin", "or we terminate it."),
          q(3, "You must cancel your Subscription Service at least", "to your account."),
          auto_renews=True, cancellation_notice_hours=24)
    v.add(BENCHMARK, "Benchmark results can be shared subject to replication requirements.",
          "Include the information needed to reproduce the tests when giving results to a third party.",
          q(3, "Except and solely to the extent such a restriction is impermissible under applicable law, you may not:", "to replicate the tests;"),
          can_publish_benchmarks=True, replication_disclosure_required=True, benchmark_publication_unverified=False)
    yield v

    v = Review(s, "together.ai", "Together AI", "Hosted inference")
    q = v.cite
    v.add(DATA, "Training requires explicit opt-in. Choose No for storage or training to enable ZDR for future requests.",
          "Selecting No for storage or training in Privacy & Security enables ZDR for subsequent requests. "
          "This setting does not change how earlier data was handled.",
          q(2, "Data that we collect, including your Personal Data", "your explicit opt-in and consent."),
          q(1, "When using the Services, in your Privacy & Security setting", "any data processed prior."),
          ml_training_on_prompts=False, zdr_available=True, status="TIER_GATED_CARVEOUT",
          configuration={"id": "enable_workspace_zdr", "label": "For ZDR, select No for storage or training in Privacy & Security."})
    v.add(BENCHMARK, "The Terms restrict competitive analysis and benchmarking.",
          "The restriction applies to use or access for benchmarking. A separate publication rule remains unverified.",
          q(1, "You will not directly or indirectly: (a) reverse engineer", "competitive analysis or benchmarking;"),
          benchmarking_access_restricted=True, grade="C")
    yield v

    v = Review(s, "replicate.com", "Replicate", "Prediction API and subscriptions")
    q = v.cite
    v.add(DATA, "API prediction data is automatically removed after one hour by default.",
          "This covers inputs, outputs, output files and logs. Web predictions have indefinite retention. "
          "The deletion policy does not establish a model training default.",
          q(8, "For predictions created through the API", "after an hour, by default."),
          q(8, "Data for predictions created through the web interface is kept indefinitely."),
          default_api_prediction_hours=1, retention_period_unverified=False)
    v.add(RENEWAL, "Subscriptions automatically renew for the same term.",
          "Cancellation must arrive before renewal to avoid another charge.",
          q(3, "The Subscription will begin on the Subscription Billing Date", "or we terminate it."),
          q(3, "You must cancel your Subscription before it renews", "to your account."), auto_renews=True)
    yield v

    v = Review(s, "stripe.com", "Stripe", "Processor obligations under the public DPA")
    q = v.cite
    v.add(DATA, "The processor DPA covers return or deletion after termination with exceptions. Active retention is unverified.",
          "After termination the user can choose return or deletion. Contract performance, exercise of rights and "
          "legal retention exceptions apply. Active retention and training defaults remain unverified.",
          q(1, "When Stripe is acting as a Data Processor for User", "according to User's Instructions."),
          q(1, "(h) at User's choice, delete or return to User all Personal Data"),
          post_termination_deletion_only=True)
    yield v

    v = Review(s, "cloudflare.com", "Cloudflare", "Business subscriptions and customer DPA")
    q = v.cite
    v.add(DATA, "The customer DPA limits processing to the service and customer instructions, subject to law.",
          "At exit or completion the customer can choose deletion or return, subject to legal requirements. "
          "The cited DPA does not establish AI training defaults or a live log limit.",
          q(2, "a) only process Personal Data for the limited", "Applicable Data Protection Laws."),
          q(2, "i) other than to the extent required to comply with applicable law, following termination"),
          post_termination_deletion_only=True)
    v.add(SLA, "The Business SLA provides uptime credits.",
          "Notify support within five business days and submit evidence by the end of the next billing month. "
          "The SLA uses recurring service fees and caps credits in a twelve-month period at one month of fees.",
          q(4, "1. Business Service Level Agreement", "Section 6 of this SLA."),
          q(4, "5.3 The total amount of Service Credits", "associated with the Service."),
          q(4, "3.2 In order to be eligible to submit a Claim"),
          q(4, "3.4 In order for Company to consider a Claim"),
          sla_committed=True, support_notice_business_days=5)
    v.add(RENEWAL, "Term subscriptions renew for the initial duration at then-current rates.",
          "Cancel through the dashboard before the next scheduled billing date.",
          q(1, "All of your subscriptions to Paid Services with a Subscription Term"), auto_renews=True)
    v.add(BENCHMARK, "Cloudflare permits benchmark tests.",
          "Disclosure requires replication information and reciprocal benchmarking rights.",
          q(1, "You are permitted to perform benchmark tests of our Services."),
          can_publish_benchmarks=True, replication_disclosure_required=True, benchmark_publication_unverified=False)
    yield v

    v = Review(s, "vercel.com", "Vercel", "Paid Pro self-service")
    q = v.cite
    v.add(DATA, "Paid Pro model training is off by default.",
          "Hobby and trial Pro have different permissions. Teams can opt out in settings. The DPA calls for deletion "
          "within a commercially reasonable period after exit subject to legal retention requirements.",
          q(1, "In addition, if you are on a Hobby plan or trial Pro plan"),
          q(2, "Customers may delete or export Customer Data at any time", "remain subject to the requirements of this Addendum."),
          ml_training_on_prompts=False, grade="A")
    v.add(RENEWAL, "Self-service subscriptions renew for the initial duration.",
          "Cancel in advance of the renewal date. Account termination or downgrade takes effect at the next renewal period.",
          q(1, "The term of your hobby plan, self-service subscription", "start of the next renewal period."),
          auto_renews=True)
    yield v

    v = Review(s, "supabase.com", "Supabase", "Customer orders and AI Tools")
    q = v.cite
    v.add(DATA, "The AI Tools clause requires prior written consent for training.",
          "The restriction also covers third-party use. After project or account deletion, the DPA generally allows "
          "30 days for deletion and up to 365 days for system logs, subject to longer legal obligations. "
          "These periods start at a deletion event.",
          q(10, "To the extent Supabase utilizes artificial intelligence", "Customer's prior written consent."),
          q(2, "Following deletion of a project", "for a longer period, Supabase may retain such Covered Data for that period."),
          ml_training_on_prompts=False, deletion_event_days=30, deletion_event_log_days=365, grade="A")
    v.add(RENEWAL, "Direct orders renew for the initial duration.",
          "Either party can give written notice at least 30 days before expiry. Reseller orders control reseller renewals.",
          q(10, "This Agreement will automatically renew for additional successive terms", "through the Reseller."),
          auto_renews=True, enterprise_notice_days=30)
    yield v


def build(sources: Sources) -> dict:
    records = {v.domain: v.record() for group in (sponsors, additions, existing) for v in group(sources)}
    require(tuple(records) == DOMAINS, "Unexpected or incomplete domain list")
    for alias, target in ALIASES.items():
        records[alias] = {**records[target], "domain": alias, "alias_of": target}
    return records


def citations(axis: dict) -> list[dict]:
    return [c for c in (axis["front_door_citation"], axis["governing_citation"], *axis["supporting_citations"]) if c]


def verify(records: dict, sources: Sources) -> int:
    """Recompute digests and 1-based inclusive line ranges without using the quote selector."""
    count = 0
    for domain in (*DOMAINS, *ALIASES):
        row = records[domain]
        dom = ALIASES.get(domain, domain)
        require(row["domain"] == domain and row["catalog_version"] == VERSION, domain)
        require(tuple(ax["axis"] for ax in row["axes"]) == AUDIT_AXES, domain)
        require(row["scored_axis_count"] > 0 and row["overall_grade"] in ("A", "B", "C"), domain)
        bodies = {k: "\n".join(v) for k, v in row["snapshot_lines"].items()}
        docs = {d["doc"]: d for d in row["scraped_documents"]}
        for name, doc in docs.items():
            if doc["source"] in {"manifest.json", "direct_https"}:
                body = bodies[name]
                if doc["source"] == "manifest.json" and sources.pages:
                    page = captured_page(name, doc["url"], sources.pages[dom][doc["url"]])
                    require(page.body == body and page.meta == doc, f"{domain}/{name} differs from capture")
                elif doc["source"] == "direct_https":
                    require(doc["url"] in EXTRA[dom].values(), f"Unexpected supplemental URL {doc['url']}")
            else:
                file, _, bundle = sources.archives[dom]
                body = bodies[name] = bundle[name]
                require(file == doc["source"] and f"Source: {doc['url']}" in body.splitlines()[:4], name)
            require(
                doc == Page(
                    name,
                    doc["url"],
                    body,
                    doc["source"],
                    doc.get("manifest_sha256", ""),
                    tuple(doc.get("omitted_banner_lines", ())),
                ).meta,
                f"{domain}/{name} metadata mismatch",
            )
            require(not _REVIEWER_STEERING_RE.search(body) and not _GENERIC_INJECTION_RE.search(body), f"{name} agent banner")
            require(doc["url"].startswith("https://") and doc["sha256"] == digest(body), f"{name} digest")
        require(set(docs) == set(bodies), f"Undocumented source {dom}")
        require(row["doc_sha256"] == digest("\n".join(bodies[k] for k in sorted(bodies))), f"{dom} bundle digest")
        for ax in row["axes"]:
            where = f"{domain}/{ax['axis']}"
            refs = citations(ax)
            require(bool(refs) == (ax["status"] != "UNVERIFIED"), where)
            if not refs:
                require(ax == public_axis(ax["axis"]), f"{where} unverified witness has claims")
            for ref in refs:
                name, quote = ref["doc"], ref["quote"]
                first, last = ref["start_line"], ref["end_line"]
                body = bodies[name]
                span = "\n".join(body.split("\n")[first-1:last])
                require(1 <= first <= last <= len(body.split("\n")) and last-first == quote.count("\n"), where)
                require(bool(quote.strip()) and quote in span and quote in body, f"{where} nonverbatim excerpt")
                require(ref["lines"] == f"L{first:04d}-L{last:04d}" and ref["url"] == docs[name]["url"], where)
                require(ref["sha256"] == digest(quote) and ref["sha256_short"] == digest(quote)[:16], where)
                require(ref["doc_sha256"] == digest(body) and ref["quote_verified"] is True, where)
                if domain not in ALIASES:
                    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=CAPTURE)
    parser.add_argument("--write", action="store_true", help="Update only the named vendor records.")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing approved public documents over HTTPS.")
    args = parser.parse_args()
    saved = json.loads(CATALOG.read_text(encoding="utf-8"))
    folder = args.capture if args.capture.exists() or args.capture != CAPTURE else None
    sources = Sources(saved, folder, args.fetch)
    records = build(sources)
    total = verify(records, sources)
    if args.write:
        output = json.dumps(dict(sorted({**saved, **records}.items())), ensure_ascii=False, indent=2) + "\n"
        require(len(output.encode()) < 5 * 1024**2, "Catalog exceeds the repository size limit")
        CATALOG.write_text(output, encoding="utf-8")
        saved = json.loads(CATALOG.read_text(encoding="utf-8"))
    verify(saved, sources)
    for domain, row in records.items():
        require(saved[domain] == row, f"Outdated catalog entry {domain}. Rebuild with --write.")
    if sources.pages:
        pages = [body for pages in sources.pages.values() for body in pages.values()]
        print(f"Manifest checked: {len(pages)} URLs, {len(set(map(digest, pages)))} distinct bodies.")
    else:
        print("Original capture absent. Checked embedded snapshots and repository bundles only.")
    print(f"{len(DOMAINS)} vendors + {len(ALIASES)} alias, {total} exact citations. Unverified checks excluded from grades.")
    print(f"{'Group':<12} {'Domain':<21} Grade  Checks  Quotes")
    for domain in DOMAINS:
        row = records[domain]
        group = "Sponsor" if domain in SPONSORS else "Non-sponsor"
        refs = sum(len(citations(a)) for a in row["axes"])
        print(f"{group:<12} {domain:<21} {row['overall_grade']:^5}  {row['scored_axis_count']:>2}/5   {refs:>4}")
    print("whitecircle.ai → whitecircle.com")


if __name__ == "__main__":
    main()
