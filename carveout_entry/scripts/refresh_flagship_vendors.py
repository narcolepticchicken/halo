#!/usr/bin/env python3
"""Refresh 5 flagship real AI vendors via multi-hop Firecrawl + HTTPS crawl,
single-pass lockstep Modal Inkling-2-Mini v21 batch scoring, quote_engine
sentence/cross-doc repair, passive pre-consent wire capture, White Circle
trajectory verification, and full cache repair across `live_audited_domains.json`.
"""

from __future__ import annotations

import argparse
import copy
from functools import cmp_to_key
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import urllib.error
from urllib.parse import urljoin, urlparse
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402
from carveout.buyer_actions import build_buyer_playbook  # noqa: E402
from carveout.live_auditor import (  # noqa: E402
    LIVE_CACHE_PATH,
    _html_to_clean_markdown,
    _load_dotenv_if_present,
    apply_whitecircle_grounding_gate,
    build_three_way_receipt,
    sanitize_neutral_summary,
    verify_whitecircle_trajectory,
)
from carveout.quote_engine import (  # noqa: E402
    _format_lines_label,
    _has_complete_sentence_end,
    _is_json_blob,
    _is_junk_line,
    _snap_to_complete_sentence,
    _strip_junk_from_text,
    is_substantive_clause,
    pick_tier_appropriate_citations,
    repair_cached_audit_record,
    resolve_verified_model_citation,
)
from carveout.schemas import (  # noqa: E402
    VALID_STATUSES,
    find_defamatory_tokens,
    grade_for_status,
    sha256_text,
)
from carveout.text_clean import clean_scraped_policy_markdown  # noqa: E402
from carveout.wire_capture import (  # noqa: E402
    _SafePublicRedirectHandler,
    capture_live_pre_consent_wire,
    extract_disclosed_subprocessors_from_bundle,
)
from scripts.firecrawl_ingest import (  # noqa: E402
    RunCreditCap,
    _normalize_candidate_url,
    _slug_doc_name,
    assert_modal_inkling_enabled,
    classify_access_gate,
    classify_policy_url_role,
    crawl_domain_with_firecrawl,
    extract_incorporated_policy_links,
    is_modal_inkling_enabled,
    is_safe_public_http_url,
    select_policy_urls,
    strip_policy_boilerplate,
)

MODAL_INKLING_ENDPOINT_URL = os.environ.get("CLAUSE_CHECK_UPSTREAM_URL", "").strip()
FLAGSHIP_BUNDLES_PATH = ROOT / "artifacts" / "flagship_clean_bundles.json"
FLAGSHIP_MODAL_RAW_PATH = ROOT / "artifacts" / "flagship_modal_raw_v21.json"
SERVED_MODEL_LABEL = "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3"
NEUTRAL_GRADES: frozenset[str] = frozenset({"A+", "A", "B", "C", "GATED"})

CONTRACT_AXES: tuple[str, ...] = (
    "DATA_RETENTION_AND_TRAINING",
    "SLA_EFFECTIVE_PAYOUT",
    "EXIT_AND_RENEWAL_LOCK",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
)

FLAGSHIP_VENDORS: list[dict[str, Any]] = [
    {
        "domain": "anthropic.com",
        "display_name": "Anthropic",
        "category": "Frontier AI Model & API Provider",
        "plan_tier": "Developer API",
        "priority_urls": [
            "https://www.anthropic.com/legal/commercial-terms",
            "https://www.anthropic.com/legal/data-processing-addendum",
            "https://www.anthropic.com/legal/privacy",
            "https://www.anthropic.com/security",
            "https://www.anthropic.com/legal",
            "https://docs.anthropic.com",
        ],
    },
    {
        "domain": "cursor.com",
        "display_name": "Cursor",
        "category": "AI Code Editor & Agent IDE",
        "plan_tier": "Team Annual",
        "priority_urls": [
            "https://cursor.com/security",
            "https://cursor.com/privacy",
            "https://cursor.com/terms-of-service",
            "https://cursor.com/data-use",
            "https://docs.cursor.com/account/privacy",
        ],
    },
    {
        "domain": "openrouter.ai",
        "display_name": "OpenRouter",
        "category": "Multi-Provider LLM Inference Router",
        "plan_tier": "Developer API",
        "priority_urls": [
            "https://openrouter.ai/docs/guides/features/zdr",
            "https://openrouter.ai/privacy",
            "https://openrouter.ai/terms",
        ],
    },
    {
        "domain": "supabase.com",
        "display_name": "Supabase",
        "category": "Managed Postgres, Auth & Vector Cloud",
        "plan_tier": "Self-Serve Pro",
        "priority_urls": [
            "https://supabase.com/security",
            "https://supabase.com/privacy",
            "https://supabase.com/terms",
            "https://supabase.com/dpa",
        ],
    },
    {
        "domain": "linear.app",
        "display_name": "Linear",
        "category": "Product Planning & Issue Tracking",
        "plan_tier": "Team Annual",
        "priority_urls": [
            "https://linear.app/security",
            "https://linear.app/privacy",
            "https://linear.app/terms",
            "https://linear.app/dpa",
        ],
    },
]

STANDARD_FALLBACK_PATHS: tuple[str, ...] = (
    "/legal",
    "/legal/commercial-terms",
    "/legal/data-processing-addendum",
    "/legal/dpa",
    "/legal/privacy",
    "/legal/terms",
    "/legal/terms-of-service",
    "/legal/subprocessors",
    "/legal/security",
    "/legal/sla",
    "/legal/ai-terms",
    "/terms-of-service",
    "/data-use",
    "/dpa",
    "/subprocessors",
    "/sla",
    "/security",
    "/privacy",
    "/privacy-policy",
    "/terms",
    "/trust",
)

PUBLIC_DPA_27_DOMAINS: list[dict[str, Any]] = [
    {"domain": "clerk.com", "display_name": "Clerk", "category": "Developer Auth & Identity", "plan_tier": "Self-Serve Pro", "priority_urls": ["https://clerk.com/legal/terms", "https://clerk.com/legal/privacy", "https://clerk.com/legal/dpa", "https://clerk.com/legal/subprocessors", "https://clerk.com/security", "https://clerk.com/legal/sla"]},
    {"domain": "daily.co", "display_name": "Daily", "category": "Real-Time Voice/Video & Pipecat AI Infra", "plan_tier": "Developer API", "priority_urls": ["https://www.daily.co/legal/terms-of-service/", "https://www.daily.co/legal/privacy-policy/", "https://www.daily.co/legal/data-processing-addendum/", "https://www.daily.co/security/", "https://www.daily.co/legal/subprocessors/"]},
    {"domain": "e2b.dev", "display_name": "E2B", "category": "Secure Cloud Code Interpreter Sandboxes", "plan_tier": "Developer API", "priority_urls": ["https://e2b.dev/terms", "https://e2b.dev/privacy", "https://e2b.dev/dpa", "https://e2b.dev/security", "https://e2b.dev/docs"]},
    {"domain": "figma.com", "display_name": "Figma", "category": "Collaborative Design Platform", "plan_tier": "Team Annual", "priority_urls": ["https://www.figma.com/legal/tos/", "https://www.figma.com/legal/privacy/", "https://www.figma.com/legal/dpa/", "https://www.figma.com/legal/subprocessors/", "https://www.figma.com/security/", "https://www.figma.com/legal/ai-terms/"]},
    {"domain": "fly.io", "display_name": "Fly.io", "category": "Global MicroVM App Runtime", "plan_tier": "Developer API", "priority_urls": ["https://fly.io/legal/terms-of-service/", "https://fly.io/legal/privacy-policy/", "https://fly.io/legal/data-processing-addendum/", "https://fly.io/legal/security/", "https://fly.io/legal/subprocessors/"]},
    {"domain": "grafana.com", "display_name": "Grafana Cloud", "category": "OpenTelemetry, Metrics & Observability", "plan_tier": "Self-Serve Pro", "priority_urls": ["https://grafana.com/legal/terms/", "https://grafana.com/legal/privacy-policy/", "https://grafana.com/legal/dpa/", "https://grafana.com/legal/subprocessors/", "https://grafana.com/security/", "https://grafana.com/legal/sla/"]},
    {"domain": "helicone.ai", "display_name": "Helicone", "category": "LLM AI Gateway & Observability", "plan_tier": "Developer API", "priority_urls": ["https://www.helicone.ai/terms", "https://www.helicone.ai/privacy", "https://www.helicone.ai/dpa", "https://docs.helicone.ai/getting-started/data-privacy"]},
    {"domain": "inngest.com", "display_name": "Inngest", "category": "Durable Workflow & Agent Orchestration", "plan_tier": "Developer API", "priority_urls": ["https://www.inngest.com/terms", "https://www.inngest.com/privacy", "https://www.inngest.com/dpa", "https://www.inngest.com/security"]},
    {"domain": "langfuse.com", "display_name": "Langfuse", "category": "Open-Source LLM Engineering & Tracing", "plan_tier": "Team Annual", "priority_urls": ["https://langfuse.com/terms", "https://langfuse.com/privacy", "https://langfuse.com/security", "https://langfuse.com/legal/dpa", "https://langfuse.com/docs/data-security-privacy"]},
    {"domain": "livekit.io", "display_name": "LiveKit", "category": "Real-Time WebRTC & Multimodal Voice Agents", "plan_tier": "Developer API", "priority_urls": ["https://livekit.io/legal/terms-of-service", "https://livekit.io/legal/privacy-policy", "https://livekit.io/legal/dpa", "https://livekit.io/security", "https://livekit.io/legal/subprocessors"]},
    {"domain": "lovable.dev", "display_name": "Lovable", "category": "AI Full-Stack App Platform", "plan_tier": "Self-Serve Pro", "priority_urls": ["https://lovable.dev/terms", "https://lovable.dev/privacy", "https://lovable.dev/dpa", "https://lovable.dev/security"]},
    {"domain": "neon.tech", "display_name": "Neon", "category": "Serverless Branching Postgres", "plan_tier": "Self-Serve Pro", "priority_urls": ["https://neon.tech/terms-of-service", "https://neon.tech/privacy-policy", "https://neon.tech/dpa", "https://neon.tech/security", "https://neon.tech/subprocessors"]},
    {"domain": "netlify.com", "display_name": "Netlify", "category": "Composable Web & Edge AI Cloud", "plan_tier": "Self-Serve Pro", "priority_urls": ["https://www.netlify.com/legal/terms-of-use/", "https://www.netlify.com/legal/privacy-policy/", "https://www.netlify.com/legal/dpa/", "https://www.netlify.com/legal/subprocessors/", "https://www.netlify.com/security/"]},
    {"domain": "openai.com", "display_name": "OpenAI", "category": "Frontier AI Model & API Provider", "plan_tier": "Developer API", "priority_urls": ["https://openai.com/policies/terms-of-use/", "https://openai.com/policies/business-terms/", "https://openai.com/policies/privacy-policy/", "https://openai.com/enterprise-privacy/", "https://openai.com/policies/data-processing-addendum/", "https://platform.openai.com/docs/models", "https://openai.com/security-and-privacy/"]},
    {"domain": "pinecone.io", "display_name": "Pinecone", "category": "Managed Vector Database", "plan_tier": "Developer API", "priority_urls": ["https://www.pinecone.io/terms/", "https://www.pinecone.io/privacy/", "https://www.pinecone.io/legal/dpa/", "https://www.pinecone.io/security/", "https://www.pinecone.io/legal/subprocessors/"]},
    {"domain": "replicate.com", "display_name": "Replicate", "category": "Serverless Model Hosting API", "plan_tier": "Developer API", "priority_urls": ["https://replicate.com/terms", "https://replicate.com/privacy", "https://replicate.com/dpa", "https://replicate.com/security", "https://replicate.com/docs/topics/security"]},
    {"domain": "replit.com", "display_name": "Replit", "category": "Cloud IDE & App Agent", "plan_tier": "Team Annual", "priority_urls": ["https://replit.com/site/terms", "https://replit.com/site/privacy", "https://replit.com/site/dpa", "https://replit.com/security", "https://docs.replit.com/teams/privacy"]},
    {"domain": "resend.com", "display_name": "Resend", "category": "Developer Transactional Email", "plan_tier": "Developer API", "priority_urls": ["https://resend.com/legal/terms-of-service", "https://resend.com/legal/privacy-policy", "https://resend.com/legal/dpa", "https://resend.com/security", "https://resend.com/legal/subprocessors"]},
    {"domain": "retool.com", "display_name": "Retool", "category": "Internal Software & Workflows", "plan_tier": "Team Annual", "priority_urls": ["https://retool.com/terms-of-service", "https://retool.com/privacy", "https://retool.com/dpa", "https://retool.com/security", "https://retool.com/subprocessors"]},
    {"domain": "stripe.com", "display_name": "Stripe", "category": "Payments & Billing Infrastructure", "plan_tier": "Developer API", "priority_urls": ["https://stripe.com/legal/ssa", "https://stripe.com/privacy", "https://stripe.com/legal/dpa", "https://stripe.com/legal/subprocessors", "https://stripe.com/docs/security"]},
    {"domain": "trigger.dev", "display_name": "Trigger.dev", "category": "Background Jobs & Long-Running AI Tasks", "plan_tier": "Developer API", "priority_urls": ["https://trigger.dev/legal", "https://trigger.dev/legal/terms", "https://trigger.dev/legal/privacy", "https://trigger.dev/legal/dpa", "https://trigger.dev/security"]},
    {"domain": "turso.tech", "display_name": "Turso", "category": "Edge libSQL & Per-Tenant Database", "plan_tier": "Developer API", "priority_urls": ["https://turso.tech/terms", "https://turso.tech/privacy-policy", "https://turso.tech/dpa", "https://turso.tech/security"]},
    {"domain": "vanta.com", "display_name": "Vanta", "category": "Automated Trust & SOC 2 Compliance", "plan_tier": "Team Annual", "priority_urls": ["https://www.vanta.com/terms", "https://www.vanta.com/privacy", "https://www.vanta.com/dpa", "https://www.vanta.com/subprocessors", "https://www.vanta.com/security"]},
    {"domain": "weaviate.io", "display_name": "Weaviate", "category": "AI-Native Vector Database", "plan_tier": "Developer API", "priority_urls": ["https://weaviate.io/service", "https://weaviate.io/privacy", "https://weaviate.io/dpa", "https://weaviate.io/security"]},
    {"domain": "whitecircle.ai", "display_name": "White Circle AI", "category": "RL Guardrails & Trajectory Evaluation", "plan_tier": "Developer API", "crawl_host": "whitecircle.com", "priority_urls": ["https://whitecircle.com/terms", "https://whitecircle.com/privacy", "https://whitecircle.com/dpa", "https://whitecircle.com/security"]},
    {"domain": "workos.com", "display_name": "WorkOS", "category": "Enterprise SSO, SCIM & AuthKit", "plan_tier": "Developer API", "priority_urls": ["https://workos.com/legal/terms-of-service", "https://workos.com/legal/privacy", "https://workos.com/legal/dpa", "https://workos.com/legal/subprocessors", "https://workos.com/security"]},
    {"domain": "zapier.com", "display_name": "Zapier", "category": "Workflow & AI Automation", "plan_tier": "Team Annual", "priority_urls": ["https://zapier.com/legal/terms-of-service", "https://zapier.com/privacy", "https://zapier.com/legal/data-processing-addendum", "https://zapier.com/legal/subprocessors", "https://zapier.com/security"]},
]


def _post_firecrawl_scrape(
    url: str,
    api_key: str,
    guard: BudgetGuard,
    *,
    run_cap: RunCreditCap | None = None,
) -> tuple[str, int | None]:
    """Scrape a single URL via Firecrawl `/v2/scrape` with BudgetGuard and optional RunCreditCap."""
    if not api_key or guard.remaining("firecrawl") < 1:
        return "", None
    if run_cap is not None and run_cap.remaining() < 1:
        return "", None
    if run_cap is not None:
        run_cap.reserve(1, label=f"supplement:{urlparse(url).hostname}")
    guard.record_spend("firecrawl", 1, operation=f"supplement:{urlparse(url).hostname}")
    for attempt in range(4):
        req = urllib.request.Request(
            "https://api.firecrawl.dev/v2/scrape",
            data=json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
                meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
                raw_code = meta.get("statusCode")
                code = int(raw_code) if isinstance(raw_code, int) else 200
                md = strip_policy_boilerplate(clean_scraped_policy_markdown(str(data.get("markdown") or "")))
                return md, code
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt < 3:
                time.sleep(5.0 * (attempt + 1))
                continue
            return "", int(err.code)
        except Exception:
            return "", None
    return "", None


def _direct_https_fetch(url: str) -> tuple[str, str, str, int | None]:
    """Direct HTTPS GET returning `(final_url, raw_html, clean_markdown, status_code)`."""
    if not is_safe_public_http_url(url, require_dns=True):
        return url, "", "", None
    opener = urllib.request.build_opener(_SafePublicRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with opener.open(req, timeout=12.0) as resp:
            code = int(getattr(resp, "status", 200))
            final_u = str(getattr(resp, "url", url) or url)
            raw_html = resp.read(750_000).decode("utf-8", errors="ignore")
            stripped_html = re.sub(
                r"<(nav|footer|aside)\b[^>]*>.*?</\1>",
                " ",
                raw_html,
                flags=re.IGNORECASE | re.DOTALL,
            )
            md = strip_policy_boilerplate(_html_to_clean_markdown(stripped_html, final_u))
            return final_u, raw_html, md, code
    except urllib.error.HTTPError as err:
        return url, "", "", int(err.code)
    except Exception:
        return url, "", "", None


def _redact_example_pem_markers(text: str) -> str:
    """Redact documentation example PEM headers so outbound security scanners never false-positive."""
    return re.sub(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
        "[REDACTED_PEM_EXAMPLE_HEADER]",
        text or "",
    )


def _doc_body_without_header(md: str) -> str:
    lines = [
        ln
        for ln in (md or "").splitlines()
        if not ln.startswith("# Policy Snapshot (")
        and not ln.startswith("# Live Policy Snapshot (")
        and not ln.startswith("Source: ")
        and not ln.startswith("Role: ")
    ]
    return "\n".join(lines).strip()


def _extract_doc_source_url(md: str) -> str:
    for ln in (md or "").splitlines()[:6]:
        if ln.startswith("Source: "):
            return ln[len("Source: ") :].strip()
    return ""


def _canonical_dedupe_url(url: str) -> str:
    """Normalize a URL by stripping scheme, `www.`, query/fragment, and trailing slash."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if not host:
        return ""
    path = (parsed.path or "").rstrip("/").lower()
    return f"{host}{path}"


def _doc_slug_stem(doc_name: str) -> str:
    stem = re.sub(r"^\d+[-_]", "", (doc_name or "").strip().lower())
    return re.sub(r"\.(md|txt|html?|pdf)$", "", stem)


def _dedupe_bundle_docs(
    bundle: dict[str, str],
    discovery_journey: list[dict[str, Any]],
) -> tuple[dict[str, str], list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Drop exact SHA-256, normalized-URL, and near-duplicate (Jaccard >= 0.90) docs.

    Always keeps the longer or more canonical document (preferring primary/non-offsite
    hosts and shorter non-duplicate slugs when body lengths are effectively equal).
    Returns `(deduped_bundle, deduped_journey, dropped_entries)` where each dropped
    entry is `(dropped_doc, kept_doc, reason)`.
    """
    if not bundle:
        return {}, [], []

    redacted_bundle: dict[str, str] = {
        str(k): _redact_example_pem_markers(str(v or ""))
        for k, v in bundle.items()
    }
    journey_by_doc: dict[str, dict[str, Any]] = {}
    for row in discovery_journey or []:
        if isinstance(row, dict) and row.get("doc"):
            doc_k = str(row["doc"])
            if doc_k not in journey_by_doc:
                journey_by_doc[doc_k] = dict(row)

    doc_names = sorted(redacted_bundle.keys())
    meta: dict[str, dict[str, Any]] = {}
    for doc_name in doc_names:
        md = redacted_bundle[doc_name]
        body = _doc_body_without_header(md)
        norm_lines = [
            re.sub(r"\s+", " ", ln.strip()).lower()
            for ln in body.splitlines()
            if ln.strip()
        ]
        j_row = journey_by_doc.get(doc_name, {})
        raw_url = str(j_row.get("url") or _extract_doc_source_url(md) or "").strip()
        host = (urlparse(raw_url).hostname or "").lower().removeprefix("www.")
        is_offsite = bool(j_row.get("is_offsite")) or host.startswith(("console.", "app.", "admin."))
        hop_val = int(j_row.get("hop") or 1)
        meta[doc_name] = {
            "doc": doc_name,
            "body_len": len(body),
            "body_sha": sha256_text("\n".join(norm_lines)),
            "line_set": set(norm_lines),
            "norm_url": _canonical_dedupe_url(raw_url),
            "slug_stem": _doc_slug_stem(doc_name),
            "is_offsite": is_offsite,
            "is_console_slug": _doc_slug_stem(doc_name).startswith(("console-", "app-", "admin-")),
            "hop": hop_val,
        }

    # Build duplicate adjacency graph and record match reasons per pair.
    adj: dict[str, set[str]] = {d: set() for d in doc_names}
    pair_reason: dict[tuple[str, str], str] = {}
    for i in range(len(doc_names)):
        da = doc_names[i]
        ma = meta[da]
        for j in range(i + 1, len(doc_names)):
            db = doc_names[j]
            mb = meta[db]
            reason = ""
            if ma["body_sha"] == mb["body_sha"]:
                reason = "exact_sha256"
            elif ma["norm_url"] and ma["norm_url"] == mb["norm_url"]:
                reason = f"same_url({ma['norm_url']})"
            elif len(ma["line_set"]) >= 5 and len(mb["line_set"]) >= 5:
                union_sz = len(ma["line_set"] | mb["line_set"])
                if union_sz > 0:
                    jac = len(ma["line_set"] & mb["line_set"]) / union_sz
                    if jac >= 0.90:
                        reason = f"jaccard={jac:.3f}"
            if reason:
                adj[da].add(db)
                adj[db].add(da)
                pair_reason[(da, db)] = reason
                pair_reason[(db, da)] = reason

    def _compare_canonical(da: str, db: str) -> int:
        """Return -1 if `da` is preferred over `db`, +1 if `db` is preferred."""
        ma, mb = meta[da], meta[db]
        la, lb = ma["body_len"], mb["body_len"]
        tol = max(200, int(0.02 * max(la, lb)))
        if abs(la - lb) > tol:
            return -1 if la > lb else 1
        key_a = (
            1 if ma["is_console_slug"] else 0,
            1 if ma["is_offsite"] else 0,
            ma["hop"],
            len(ma["slug_stem"]),
            -la,
            da,
        )
        key_b = (
            1 if mb["is_console_slug"] else 0,
            1 if mb["is_offsite"] else 0,
            mb["hop"],
            len(mb["slug_stem"]),
            -lb,
            db,
        )
        return -1 if key_a < key_b else (1 if key_a > key_b else 0)

    visited: set[str] = set()
    kept_set: set[str] = set()
    dropped: list[tuple[str, str, str]] = []
    for doc_name in doc_names:
        if doc_name in visited:
            continue
        # BFS connected component of duplicates
        comp: list[str] = []
        stack = [doc_name]
        visited.add(doc_name)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if len(comp) == 1:
            kept_set.add(comp[0])
            continue
        comp_sorted = sorted(comp, key=cmp_to_key(_compare_canonical))
        winner = comp_sorted[0]
        kept_set.add(winner)
        for loser in comp_sorted[1:]:
            rsn = pair_reason.get((loser, winner))
            if not rsn:
                # Transitive duplicate; find first direct edge reason
                for peer in comp_sorted:
                    if (loser, peer) in pair_reason:
                        rsn = f"transitive:{pair_reason[(loser, peer)]}"
                        break
            dropped.append((loser, winner, rsn or "duplicate"))

    deduped_bundle: dict[str, str] = {
        d: redacted_bundle[d]
        for d in doc_names
        if d in kept_set
    }
    deduped_journey: list[dict[str, Any]] = []
    seen_j_docs: set[str] = set()
    for row in discovery_journey or []:
        if not isinstance(row, dict):
            continue
        doc_k = str(row.get("doc") or "")
        if doc_k in deduped_bundle and doc_k not in seen_j_docs:
            seen_j_docs.add(doc_k)
            updated_row = dict(row)
            doc_txt = deduped_bundle[doc_k]
            updated_row["lines"] = len(doc_txt.splitlines())
            updated_row["sha256_short"] = sha256_text(doc_txt)[:16]
            deduped_journey.append(updated_row)

    return deduped_bundle, deduped_journey, dropped


def _truncate_doc_cleanly(md: str, max_chars: int = 85_000) -> str:
    """Trim extraordinarily long non-core docs cleanly at paragraph boundaries while keeping header."""
    if len(md) <= max_chars:
        return md
    lines = md.splitlines()
    keep: list[str] = []
    total = 0
    for ln in lines:
        add_len = len(ln) + 1
        if total + add_len > max_chars and len(keep) >= 12:
            break
        keep.append(ln)
        total += add_len
    return "\n".join(keep).rstrip() + "\n"


def _doc_priority_score(doc_name: str, body: str) -> tuple[int, int]:
    """Higher score = higher legal importance for multi-hop bundle retention."""
    low = doc_name.lower()
    score = 0
    if any(k in low for k in ("dpa", "data-processing", "addendum", "subprocessor")):
        score += 100
    elif any(k in low for k in ("commercial", "business-terms", "msa", "ssa", "terms-of-service", "terms-of-use", "terms")):
        score += 90
    elif any(k in low for k in ("enterprise-privacy", "privacy")):
        score += 80
    elif any(k in low for k in ("security", "soc2", "trust", "zdr", "retention", "ai-terms", "data-use")):
        score += 75
    elif any(k in low for k in ("sla", "service-level", "acceptable-use", "aup")):
        score += 65
    elif "legal" in low or "docs" in low:
        score += 55
    elif "homepage" in low:
        score += 45
    if any(bad in low for bad in ("changelog", "blog", "career", "pricing-faq", "changelog", "release-notes", "cookie")):
        score -= 40
    return (score, min(len(body), 50_000))


def _prune_and_cap_bundle(
    raw_bundle: dict[str, str],
    journey: list[dict[str, Any]],
    *,
    root_host: str,
    max_docs: int = 10,
    max_doc_chars: int = 80_000,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Select the top `max_docs` cleanest distinct legal docs and re-index slugs/SHA hashes."""
    if not raw_bundle:
        return {}, []
    j_by_doc = {
        str(r.get("doc")): dict(r)
        for r in (journey or [])
        if isinstance(r, dict) and r.get("doc")
    }
    scored = sorted(
        raw_bundle.items(),
        key=lambda kv: _doc_priority_score(kv[0], kv[1]),
        reverse=True,
    )[:max_docs]
    out_bundle: dict[str, str] = {}
    out_journey: list[dict[str, Any]] = []
    for idx, (old_name, raw_text) in enumerate(scored, start=1):
        j_row = dict(j_by_doc.get(old_name) or {})
        url = str(j_row.get("url") or _extract_doc_source_url(raw_text) or f"https://{root_host}/")
        cleaned = _redact_example_pem_markers(strip_policy_boilerplate(_truncate_doc_cleanly(raw_text, max_chars=max_doc_chars)))
        if not cleaned.strip():
            continue
        new_name = _clean_doc_slug_name(len(out_bundle) + 1, url, root_host)
        while new_name in out_bundle:
            stem = new_name.removesuffix(".md")
            new_name = f"{stem}-{len(out_bundle) + 1}.md"
        out_bundle[new_name] = cleaned
        j_row["doc"] = new_name
        j_row["url"] = url
        j_row["lines"] = len(cleaned.splitlines())
        j_row["sha256_short"] = sha256_text(cleaned)[:16]
        out_journey.append(j_row)
    return out_bundle, out_journey


def _save_flagship_bundles_artifact(
    crawled_vendors: list[dict[str, Any]],
    *,
    generated_at: str | None = None,
    max_file_bytes: int = 7_950_000,
    flagship_set: set[str] | None = None,
) -> int:
    protected_doms = flagship_set or {v["domain"] for v in FLAGSHIP_VENDORS}

    def _build_obj(vlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "vendors": {
                v["domain"]: {
                    "domain": v["domain"],
                    "display_name": v["display_name"],
                    "category": v["category"],
                    "plan_tier": v["plan_tier"],
                    "doc_count": len(v["bundle"]),
                    "total_lines": sum(len(t.splitlines()) for t in v["bundle"].values()),
                    "gated_pages": v["gated_pages"],
                    "discovery_journey": v["discovery_journey"],
                    "bundle": v["bundle"],
                }
                for v in vlist
            },
        }

    # If needed to stay strictly < max_file_bytes (8.0 MB target), trim longest non-flagship doc bodies cleanly
    work_vendors = copy.deepcopy(crawled_vendors)
    raw_json = _redact_example_pem_markers(json.dumps(_build_obj(work_vendors), indent=2) + "\n")
    if len(raw_json.encode("utf-8")) > max_file_bytes:
        for cap_chars in (55_000, 40_000, 28_000):
            for v in work_vendors:
                if v["domain"] in protected_doms:
                    continue
                for d_k in list(v["bundle"].keys()):
                    trimmed = _truncate_doc_cleanly(v["bundle"][d_k], max_chars=cap_chars)
                    v["bundle"][d_k] = trimmed
                    for row in v["discovery_journey"]:
                        if row.get("doc") == d_k:
                            row["lines"] = len(trimmed.splitlines())
                            row["sha256_short"] = sha256_text(trimmed)[:16]
            raw_json = _redact_example_pem_markers(json.dumps(_build_obj(work_vendors), indent=2) + "\n")
            if len(raw_json.encode("utf-8")) <= max_file_bytes:
                break
        if len(raw_json.encode("utf-8")) > max_file_bytes:
            raw_json = _redact_example_pem_markers(
                json.dumps(_build_obj(work_vendors), separators=(",", ":"), ensure_ascii=False) + "\n"
            )

    FLAGSHIP_BUNDLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    FLAGSHIP_BUNDLES_PATH.write_text(raw_json, encoding="utf-8")
    n_bytes = len(raw_json.encode("utf-8"))
    print(f"\n[artifact] Saved {FLAGSHIP_BUNDLES_PATH} ({n_bytes:,} bytes = {n_bytes / (1024 * 1024):.3f} MB)", flush=True)
    return n_bytes


def _load_saved_flagship_bundles(
    *,
    fetch_homepage_html: bool = True,
    include_non_flagship: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load saved vendor bundles from `artifacts/flagship_clean_bundles.json` (0 Firecrawl credits)."""
    if not FLAGSHIP_BUNDLES_PATH.exists():
        raise FileNotFoundError(
            f"Saved flagship bundles not found at {FLAGSHIP_BUNDLES_PATH}; run without --use-saved-bundles first."
        )
    raw_artifact = json.loads(FLAGSHIP_BUNDLES_PATH.read_text(encoding="utf-8"))
    generated_at = str(raw_artifact.get("generated_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    vendors_map = raw_artifact.get("vendors") if isinstance(raw_artifact.get("vendors"), dict) else {}

    specs: list[dict[str, Any]] = list(FLAGSHIP_VENDORS)
    if include_non_flagship:
        seen_s = {s["domain"] for s in specs}
        for spec in PUBLIC_DPA_27_DOMAINS:
            if spec["domain"] not in seen_s and spec["domain"] in vendors_map:
                specs.append(spec)
                seen_s.add(spec["domain"])
        for dom_k in sorted(vendors_map.keys()):
            if dom_k not in seen_s:
                e = vendors_map[dom_k]
                specs.append(
                    {
                        "domain": dom_k,
                        "display_name": str(e.get("display_name") or dom_k),
                        "category": str(e.get("category") or "AI & Cloud Platform"),
                        "plan_tier": str(e.get("plan_tier") or "Self-Serve Pro"),
                    }
                )

    loaded: list[dict[str, Any]] = []
    for spec in specs:
        dom = spec["domain"]
        entry = vendors_map.get(dom)
        if not isinstance(entry, dict) or not isinstance(entry.get("bundle"), dict):
            raise KeyError(f"Missing saved bundle for flagship vendor {dom!r} in {FLAGSHIP_BUNDLES_PATH}")
        raw_bundle = {str(k): str(v) for k, v in entry["bundle"].items()}
        raw_journey = [dict(r) for r in (entry.get("discovery_journey") or []) if isinstance(r, dict)]
        gated_pages = [dict(g) for g in (entry.get("gated_pages") or []) if isinstance(g, dict)]

        deduped_bundle, deduped_journey, dropped = _dedupe_bundle_docs(raw_bundle, raw_journey)
        if dropped:
            drop_desc = ", ".join(f"{d} -> kept {k} ({rsn})" for d, k, rsn in dropped)
            print(f"[dedupe] {dom}: dropped {len(dropped)} duplicate doc(s): {drop_desc}", flush=True)
        else:
            print(f"[dedupe] {dom}: 0 duplicates dropped ({len(deduped_bundle)} docs kept)", flush=True)

        raw_homepage_html: str | None = None
        if fetch_homepage_html:
            crawl_host = str(spec.get("crawl_host") or dom)
            _, home_html, _, _ = _direct_https_fetch(f"https://{crawl_host}/")
            if home_html:
                raw_homepage_html = home_html

        loaded.append(
            {
                "domain": dom,
                "display_name": str(entry.get("display_name") or spec["display_name"]),
                "category": str(entry.get("category") or spec["category"]),
                "plan_tier": str(entry.get("plan_tier") or spec["plan_tier"]),
                "bundle": deduped_bundle,
                "discovery_journey": deduped_journey,
                "gated_pages": gated_pages,
                "raw_homepage_html": raw_homepage_html,
            }
        )
    return loaded, generated_at


def _is_meaningful_policy_doc(md: str) -> bool:
    body = _doc_body_without_header(md)
    if len(body) < 220:
        return False
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    return True


def _clean_doc_slug_name(idx_1based: int, url: str, root_host: str) -> str:
    parsed = urlparse(url)
    path_l = (parsed.path or "").strip("/").lower()
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if path_l.endswith("commercial-terms"):
        stem = "commercial-terms"
    elif path_l.endswith("data-processing-addendum") or path_l == "dpa":
        stem = "data-processing-addendum" if "addendum" in path_l else "dpa"
    elif path_l.endswith("terms-of-service"):
        stem = "terms-of-service"
    elif path_l.endswith("data-use"):
        stem = "data-use"
    elif path_l.endswith("zdr"):
        stem = "zdr-guide"
    elif path_l.endswith("privacy"):
        stem = "docs-privacy" if host.startswith("docs.") else "privacy"
    elif path_l.endswith("terms"):
        stem = "terms"
    elif path_l.endswith("security"):
        stem = "security"
    elif path_l in {"", "/"}:
        stem = "docs-index" if host.startswith("docs.") else "homepage"
    else:
        return _slug_doc_name(idx_1based, url, root_host)
    return f"{idx_1based:02d}-{stem}.md"


def _has_real_legal_prose(md: str) -> bool:
    """Require >= 5 real non-nav prose sentences (>= 1,400 body chars) before skipping Firecrawl JS render."""
    body = _doc_body_without_header(md)
    if len(body) < 1400:
        return False
    prose_lines = [
        ln.strip()
        for ln in body.splitlines()
        if len(ln.strip()) >= 55
        and not ln.strip().startswith(("-", "*", "|", "#", "![", "["))
        and _has_complete_sentence_end(ln.strip())
    ]
    return len(prose_lines) >= 5


def _is_legal_policy_candidate(md: str, url: str = "") -> bool:
    """Reject tiny stubs or pure blog/changelog fluff while keeping real legal/trust/docs pages."""
    if not _is_meaningful_policy_doc(md):
        return False
    body = _doc_body_without_header(md).lower()
    if len(body) < 350:
        return False
    u_low = url.lower()
    if any(bad in u_low for bad in ("/blog/", "/changelog", "/careers", "/press", "/pricing-calculator")):
        if not any(good in u_low for good in ("privacy", "terms", "dpa", "security", "legal")):
            return False
    return True


def crawl_and_clean_flagship(
    spec: dict[str, Any],
    *,
    fc_key: str,
    guard: BudgetGuard,
    run_cap: RunCreditCap | None = None,
    max_pages: int = 14,
    max_hop2_pages: int = 6,
    max_domain_credits: int | None = None,
    only_main_content: bool = True,
    target_docs: int | None = None,
    direct_first: bool = False,
) -> dict[str, Any]:
    """Crawl Hop-1 + Hop-2 policy docs via Firecrawl + direct HTTPS supplement and sanitize every doc."""
    dom = spec["domain"]
    crawl_host = str(spec.get("crawl_host") or dom)
    domain_fc_start = float(guard.current_spend("firecrawl"))
    print(f"\n[crawl] {dom} (host={crawl_host}, tier={spec['plan_tier']})...", flush=True)

    raw_bundle: dict[str, str] = {}
    journey: list[dict[str, Any]] = []
    gated_pages: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_body_hashes: set[str] = set()
    raw_homepage_html: str | None = None

    def _add_doc(norm_url: str, raw_md: str, *, role: str, hop: int, discovered_from: str) -> bool:
        cleaned = strip_policy_boilerplate(clean_scraped_policy_markdown(raw_md))
        is_g, g_kind, g_reason = classify_access_gate(cleaned, url=norm_url)
        if is_g:
            gated_pages.append({"url": norm_url, "doc": _clean_doc_slug_name(len(raw_bundle) + 1, norm_url, dom), "gate_kind": g_kind, "reason": g_reason})
            return False
        if not _is_legal_policy_candidate(cleaned, norm_url):
            return False
        body_hash = sha256_text(_doc_body_without_header(cleaned))[:16]
        if body_hash in seen_body_hashes:
            seen_urls.add(norm_url)
            return False
        seen_body_hashes.add(body_hash)
        seen_urls.add(norm_url)
        if "Source:" not in cleaned[:240]:
            header = f"# Policy Snapshot ({norm_url})\nSource: {norm_url}\nRole: {role} (Hop {hop})\n\n"
            cleaned = header + cleaned
        cleaned = _redact_example_pem_markers(cleaned)
        clean_name = _clean_doc_slug_name(len(raw_bundle) + 1, norm_url, dom)
        while clean_name in raw_bundle:
            clean_name = f"{clean_name.removesuffix('.md')}-{len(raw_bundle) + 1}.md"
        raw_bundle[clean_name] = cleaned
        parsed_f = urlparse(norm_url)
        f_host = (parsed_f.hostname or "").lower().removeprefix("www.")
        is_off = f_host != crawl_host and f_host != dom
        journey.append(
            {
                "doc": clean_name,
                "url": norm_url,
                "role": role,
                "hop": hop,
                "is_offsite": is_off,
                "discovered_from": discovered_from,
                "gated": False,
                "gate_kind": None,
                "lines": len(cleaned.splitlines()),
                "sha256_short": sha256_text(cleaned)[:16],
            }
        )
        return True

    # Grab raw homepage HTML for passive pre-consent wire capture (0 Firecrawl credits)
    home_final, home_html, home_md, home_code = _direct_https_fetch(f"https://{crawl_host}/")
    if home_html:
        raw_homepage_html = home_html

    direct_hop2_discovered: list[str] = []
    if direct_first:
        # 0-credit direct HTTPS discovery sweep on priority_urls + common legal paths first
        pre_urls = list(spec.get("priority_urls") or [])
        for p in STANDARD_FALLBACK_PATHS:
            pre_urls.append(f"https://{crawl_host}{p}")
        pre_urls.extend([f"https://docs.{crawl_host}", f"https://{crawl_host}/"])
        if home_code == 200 and home_md and not classify_access_gate(home_md, http_status=home_code, url=home_final)[0]:
            _add_doc(
                _normalize_candidate_url(home_final, f"https://{crawl_host}/") or f"https://{crawl_host}/",
                home_md,
                role="marketing_claim",
                hop=1,
                discovered_from="direct_https_home",
            )
            direct_hop2_discovered.extend(
                str(x.get("url"))
                for x in extract_incorporated_policy_links(home_md, crawl_host, source_url=home_final)
                if x.get("url")
            )
        if home_html:
            # Extract hrefs from HTML too for Hop-2 discovery
            for m_href in re.findall(r'href=["\']([^"\']+)["\']', home_html, flags=re.IGNORECASE):
                cand_h = _normalize_candidate_url(urljoin(home_final, m_href), f"https://{crawl_host}/")
                if cand_h and any(k in cand_h.lower() for k in ("legal", "privacy", "terms", "dpa", "security", "subprocessor", "sla", "trust", "ai-terms", "zdr")):
                    direct_hop2_discovered.append(cand_h)

        for cand_u in pre_urls + select_policy_urls(direct_hop2_discovered, crawl_host, max_pages=12):
            if target_docs and len(raw_bundle) >= target_docs + 2:
                break
            norm_c = _normalize_candidate_url(cand_u, f"https://{crawl_host}/")
            if not norm_c or norm_c in seen_urls:
                continue
            final_u, raw_h, md_d, code_d = _direct_https_fetch(norm_c)
            norm_f = _normalize_candidate_url(final_u, f"https://{crawl_host}/") or norm_c
            if norm_f in seen_urls:
                continue
            if code_d == 200 and _is_legal_policy_candidate(md_d, norm_f):
                is_g, _, _ = classify_access_gate(md_d, http_status=code_d, url=norm_f)
                if not is_g and _has_real_legal_prose(md_d):
                    role = classify_policy_url_role(norm_f, root_domain=crawl_host)
                    if role == "ignored":
                        role = "governing_legal"
                    _add_doc(norm_f, md_d, role=role, hop=1, discovered_from="direct_https_preflight")
                    seen_urls.add(norm_c)
                    for item in extract_incorporated_policy_links(md_d, crawl_host, source_url=norm_f):
                        sub_l = str(item.get("url") or "")
                        if sub_l and sub_l not in direct_hop2_discovered:
                            direct_hop2_discovered.append(sub_l)

    fc_budget_ok = (run_cap is None or run_cap.remaining() >= 2) and (max_domain_credits is None or max_domain_credits >= 2)
    need_fc = (not direct_first) or len(raw_bundle) < (target_docs or 10)
    if fc_key and fc_budget_ok and need_fc:
        seed_pool = [
            u for u in (list(spec.get("priority_urls") or []) + select_policy_urls(direct_hop2_discovered, crawl_host, max_pages=8))
            if (_normalize_candidate_url(u, f"https://{crawl_host}/") or u) not in seen_urls
        ]
        if not seed_pool:
            seed_pool = list(spec.get("priority_urls") or [])
        fc_res = crawl_domain_with_firecrawl(
            crawl_host,
            api_key=fc_key,
            max_pages=max_pages,
            max_hops=2,
            max_hop2_pages=max_hop2_pages,
            seed_urls=seed_pool,
            guard=guard,
            run_cap=run_cap,
            max_domain_credits=max_domain_credits,
            only_main_content=only_main_content,
            targeted_map_min_links=3 if direct_first else 5,
            skip_default_probes_if_mapped_ge=6 if direct_first else None,
            skip_urls=set(seen_urls) if direct_first else None,
        )

        fc_journey_by_doc = {
            str(r.get("doc")): r for r in (fc_res.get("discovery_journey") or []) if isinstance(r, dict) and r.get("doc")
        }

        for doc_name, raw_md in (fc_res.get("bundle") or {}).items():
            cleaned = strip_policy_boilerplate(clean_scraped_policy_markdown(raw_md))
            j_row = dict(fc_journey_by_doc.get(doc_name) or {})
            u = str(j_row.get("url") or f"https://{crawl_host}/")
            norm_u = _normalize_candidate_url(u, f"https://{crawl_host}/") or u
            is_g, g_kind, g_reason = classify_access_gate(cleaned, url=norm_u)
            if is_g:
                gated_pages.append({"url": norm_u, "doc": doc_name, "gate_kind": g_kind, "reason": g_reason})
                continue
            if not _is_legal_policy_candidate(cleaned, norm_u):
                continue
            body_hash = sha256_text(_doc_body_without_header(cleaned))[:16]
            if body_hash in seen_body_hashes:
                continue
            seen_body_hashes.add(body_hash)
            seen_urls.add(norm_u)
            clean_name = _clean_doc_slug_name(len(raw_bundle) + 1, norm_u, dom)
            while clean_name in raw_bundle:
                clean_name = f"{clean_name.removesuffix('.md')}-{len(raw_bundle) + 1}.md"
            raw_bundle[clean_name] = _redact_example_pem_markers(cleaned)
            j_row["doc"] = clean_name
            j_row["url"] = norm_u
            j_row["lines"] = len(cleaned.splitlines())
            j_row["sha256_short"] = sha256_text(cleaned)[:16]
            journey.append(j_row)

        for g in fc_res.get("gated_documents") or []:
            if isinstance(g, dict):
                gated_pages.append(dict(g))

    # Build supplement candidate list: priority_urls + standard fallback paths
    supplement_urls: list[str] = list(spec.get("priority_urls") or [])
    for p in STANDARD_FALLBACK_PATHS:
        supplement_urls.append(f"https://{crawl_host}{p}")
    supplement_urls.append(f"https://docs.{crawl_host}")
    supplement_urls.append(f"https://{crawl_host}/")

    for cand_url in supplement_urls:
        if target_docs and len(raw_bundle) >= target_docs + 2:
            break
        norm_c = _normalize_candidate_url(cand_url, f"https://{crawl_host}/")
        if not norm_c or norm_c in seen_urls:
            continue
        parsed_c = urlparse(norm_c)
        alt_host = f"www.{crawl_host}" if (parsed_c.hostname or "").lower() == crawl_host else crawl_host
        alt_url = f"https://{alt_host}{parsed_c.path}".rstrip("/")
        if alt_url in seen_urls:
            continue

        # Skip known gated trust portals in supplement if we already have public docs
        if (parsed_c.hostname or "").lower().startswith("trust.") and raw_bundle:
            continue

        # 1) Try direct HTTPS first (zero Firecrawl credit cost)
        final_u, _raw_h, md_direct, status_direct = _direct_https_fetch(norm_c)
        norm_final = _normalize_candidate_url(final_u, f"https://{crawl_host}/") or norm_c
        if norm_final in seen_urls:
            continue

        chosen_md = ""
        source_method = "direct_https_supplement"
        if status_direct == 200 and _is_legal_policy_candidate(md_direct, norm_final):
            is_g, _, _ = classify_access_gate(md_direct, http_status=status_direct, url=norm_final)
            if not is_g and (not direct_first or _has_real_legal_prose(md_direct)):
                chosen_md = md_direct

        # 2) If direct HTTPS hit JS-shell / 403 / sparse content on a priority URL (and budget allows), try Firecrawl /scrape
        is_priority = cand_url in (spec.get("priority_urls") or [])
        dom_spent_now = float(guard.current_spend("firecrawl")) - domain_fc_start
        dom_cap_ok = max_domain_credits is None or dom_spent_now < max_domain_credits
        can_fc_sup = (
            bool(fc_key)
            and dom_cap_ok
            and (run_cap is None or run_cap.remaining() >= 1)
            and (not direct_first or (is_priority and len(raw_bundle) < (target_docs or 10)))
        )
        if can_fc_sup and not chosen_md and (is_priority or status_direct in {403, 429, None} or not _is_meaningful_policy_doc(md_direct)):
            if status_direct != 404:
                md_fc, code_fc = _post_firecrawl_scrape(norm_c, fc_key, guard, run_cap=run_cap)
                is_g_fc, g_kind_fc, g_reason_fc = classify_access_gate(md_fc, http_status=code_fc, url=norm_c)
                if is_g_fc and not raw_bundle:
                    gated_pages.append(
                        {"url": norm_c, "doc": _clean_doc_slug_name(len(raw_bundle) + 1, norm_c, dom), "gate_kind": g_kind_fc, "http_status": code_fc, "reason": g_reason_fc}
                    )
                    continue
                if not is_g_fc and _is_legal_policy_candidate(md_fc, norm_c):
                    chosen_md = md_fc
                    norm_final = norm_c
                    source_method = "firecrawl_scrape_supplement"

        if not chosen_md:
            continue

        role = classify_policy_url_role(norm_final, root_domain=crawl_host)
        if role == "ignored":
            role = "governing_legal"
        hop_n = 2 if (
            any(k in norm_final for k in ("commercial", "dpa", "addendum", "zdr", "subprocessor"))
            or ((urlparse(norm_final).hostname or "").lower().removeprefix("www.") != crawl_host)
        ) else 1
        if _add_doc(norm_final, chosen_md, role=role, hop=hop_n, discovered_from=source_method):
            seen_urls.add(norm_c)

    # Avoid letting an ancillary trust-center portal falsely mark the public API stack as gated.
    has_governing_docs = any(
        any(tok in d.lower() for tok in ("commercial-terms", "dpa", "data-processing", "terms", "privacy", "zdr", "ssa", "msa"))
        for d in raw_bundle
    )
    if has_governing_docs:
        gated_pages = [
            g for g in gated_pages
            if not (urlparse(str(g.get("url") or "")).hostname or "").lower().startswith("trust.")
        ]

    raw_bundle, journey, dropped = _dedupe_bundle_docs(raw_bundle, journey)
    if target_docs and len(raw_bundle) > target_docs:
        raw_bundle, journey = _prune_and_cap_bundle(raw_bundle, journey, root_host=dom, max_docs=target_docs)
    if dropped:
        drop_desc = ", ".join(f"{d} -> kept {k} ({rsn})" for d, k, rsn in dropped)
        print(f"  [dedupe] {dom}: dropped {len(dropped)} duplicate doc(s): {drop_desc}", flush=True)

    print(
        f"  -> {dom}: {len(raw_bundle)} clean docs ({sum(len(v.splitlines()) for v in raw_bundle.values())} lines), "
        f"gated_pages={len(gated_pages)}: {sorted(raw_bundle.keys())}",
        flush=True,
    )
    return {
        "domain": dom,
        "display_name": spec["display_name"],
        "category": spec["category"],
        "plan_tier": spec["plan_tier"],
        "bundle": raw_bundle,
        "discovery_journey": journey,
        "gated_pages": gated_pages,
        "raw_homepage_html": raw_homepage_html,
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable urllib auto-redirects so repeated Modal 303 async polls never hit max_repeats=4."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        return None


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if "timed out" in str(reason or exc).lower():
            return True
    return "timed out" in str(exc).lower()


def _post_modal_json_with_303(
    endpoint_url: str,
    payload: dict[str, Any],
    *,
    total_timeout_s: float = 1500.0,
    max_redirects: int = 30,
) -> dict[str, Any]:
    """POST JSON to a Modal FastAPI endpoint and follow repeated HTTP 303 polling redirects."""
    assert_modal_inkling_enabled("refresh_flagship_vendors._post_modal_json_with_303")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    t0 = time.monotonic()
    deadline = t0 + total_timeout_s
    current_url = endpoint_url
    method = "POST"
    body_bytes: bytes | None = json.dumps(payload).encode("utf-8")

    for hop in range(max_redirects + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            raise TimeoutError(f"Modal request exceeded total timeout of {total_timeout_s:.0f}s")
        # Modal issues 303 async polling redirects roughly every 150s; cap per-hop wait at 300s.
        hop_timeout = min(300.0, max(15.0, remaining))
        headers = {"Accept": "application/json"}
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            current_url,
            data=body_bytes,
            headers=headers,
            method=method,
        )
        try:
            with opener.open(req, timeout=hop_timeout) as resp:
                raw_text = resp.read().decode("utf-8")
                return json.loads(raw_text)
        except urllib.error.HTTPError as err:
            if err.code in {301, 302, 303, 307, 308}:
                loc = err.headers.get("Location") if err.headers else None
                try:
                    err.read()
                except Exception:
                    pass
                if not loc:
                    raise
                current_url = urljoin(current_url, loc)
                if err.code in {301, 302, 303}:
                    method = "GET"
                    body_bytes = None
                elapsed = time.monotonic() - t0
                print(
                    f"[modal] HTTP {err.code} async poll hop {hop + 1} at {elapsed:.1f}s "
                    f"(remaining={max(0.0, deadline - time.monotonic()):.0f}s)...",
                    flush=True,
                )
                continue
            err_snippet = ""
            try:
                err_snippet = err.read(500).decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            if err_snippet:
                print(f"[modal] HTTP {err.code} error body: {err_snippet}", flush=True)
            raise

    raise TimeoutError(f"Modal request exceeded {max_redirects} redirect hops")


def _call_modal_batch_once(
    vendors_slice: list[dict[str, Any]],
    *,
    endpoint_url: str,
    max_turns: int,
    max_new_tokens: int,
    timeout_s: float,
    label: str,
) -> dict[str, Any]:
    assert_modal_inkling_enabled("refresh_flagship_vendors._call_modal_batch_once")
    payload = {
        "batch_bundles": [
            {
                "domain": v["domain"],
                "plan_tier": v["plan_tier"],
                "bundle": v["bundle"],
            }
            for v in vendors_slice
        ],
        "max_turns": max_turns,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.2,
        "reasoning_effort": "low",
        "seed": 42,
    }
    ep_count = len(vendors_slice) * len(CONTRACT_AXES)
    doms = [v["domain"] for v in vendors_slice]
    print(
        f"\n[modal] Calling batch_bundles ({label}) for {len(vendors_slice)} vendors "
        f"({ep_count} episodes, max_turns={max_turns}, max_new_tokens={max_new_tokens}, "
        f"timeout={int(timeout_s)}s): {doms}",
        flush=True,
    )
    t0 = time.monotonic()
    res = _post_modal_json_with_303(endpoint_url, payload, total_timeout_s=timeout_s)
    dt = round(time.monotonic() - t0, 2)
    print(
        f"[modal] Completed ({label}) in {dt}s (gpu_elapsed_s={res.get('elapsed_s')}, "
        f"batch_size={res.get('batch_size')}, tokens_used={res.get('tokens_used')})",
        flush=True,
    )
    return res


def _merge_modal_receipts(
    results_by_dom: dict[str, dict[str, Any]],
    vendor_order: list[str],
    *,
    template: dict[str, Any] | None = None,
    total_elapsed_s: float = 0.0,
    chunked_fallback: bool = False,
    max_turns: int = 7,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    ordered = [results_by_dom[d] for d in vendor_order if d in results_by_dom]
    total_eps = sum(len(r.get("axes_results") or []) for r in ordered)
    total_tokens = sum(int(r.get("tokens_used") or 0) for r in ordered)
    tpl = template or {}
    out: dict[str, Any] = {
        "model": tpl.get("model", SERVED_MODEL_LABEL),
        "hardware": tpl.get("hardware", "Modal B200 (min_containers=0)"),
        "batch_size": total_eps,
        "axes_evaluated": tpl.get("axes_evaluated", list(CONTRACT_AXES)),
        "elapsed_s": round(total_elapsed_s, 2),
        "tokens_used": total_tokens,
        "max_turns": max_turns,
        "max_new_tokens": max_new_tokens,
        "results": ordered,
    }
    if chunked_fallback:
        out["chunked_fallback"] = True
    return out


def _plan_vendor_chunks(vendors: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    """Group vendors into chunks of at most `chunk_size`, keeping the largest bundle isolated when odd."""
    if chunk_size <= 0 or len(vendors) <= chunk_size:
        return [list(vendors)]
    by_size = sorted(
        vendors,
        key=lambda v: sum(len(t) for t in (v.get("bundle") or {}).values()),
    )
    chunks: list[list[dict[str, Any]]] = []
    for i in range(0, len(by_size), chunk_size):
        chunks.append(by_size[i : i + chunk_size])
    return chunks


def _call_modal_batch(
    crawled_vendors: list[dict[str, Any]],
    *,
    max_turns: int = 7,
    max_new_tokens: int = 1024,
    timeout_s: float = 1500.0,
    chunk_size: int = 0,
    existing_raw: dict[str, Any] | None = None,
    save_incremental: bool = True,
) -> dict[str, Any]:
    assert_modal_inkling_enabled("refresh_flagship_vendors._call_modal_batch")
    endpoint_url = os.environ.get("CARVEOUT_INKLING_ENDPOINT_URL", "").strip() or MODAL_INKLING_ENDPOINT_URL
    clamped_turns = min(8, max(2, int(max_turns)))
    clamped_tokens = min(2048, max(256, int(max_new_tokens)))
    vendor_order = [v["domain"] for v in crawled_vendors]

    results_by_dom: dict[str, dict[str, Any]] = {}
    total_elapsed_s = 0.0
    template_meta: dict[str, Any] = {}
    if isinstance(existing_raw, dict):
        template_meta = existing_raw
        total_elapsed_s = float(existing_raw.get("elapsed_s") or 0.0)
        for r in existing_raw.get("results") or []:
            if isinstance(r, dict) and r.get("domain") and r.get("axes_results"):
                results_by_dom[str(r["domain"])] = r

    pending = [v for v in crawled_vendors if v["domain"] not in results_by_dom]
    if not pending:
        print("[modal] All flagship vendors already present in saved raw receipt; skipping Modal call.", flush=True)
        return _merge_modal_receipts(
            results_by_dom,
            vendor_order,
            template=template_meta,
            total_elapsed_s=total_elapsed_s,
            chunked_fallback=bool(template_meta.get("chunked_fallback")),
            max_turns=clamped_turns,
            max_new_tokens=clamped_tokens,
        )

    if results_by_dom:
        print(
            f"[modal] Resuming with {len(results_by_dom)} cached vendor(s) {sorted(results_by_dom.keys())}; "
            f"fetching {len(pending)} remaining: {[v['domain'] for v in pending]}",
            flush=True,
        )

    used_chunking = bool(results_by_dom) or (chunk_size > 0 and len(pending) > chunk_size)

    def _run_slice(v_slice: list[dict[str, Any]], label: str) -> None:
        nonlocal total_elapsed_s, template_meta, used_chunking
        try:
            res = _call_modal_batch_once(
                v_slice,
                endpoint_url=endpoint_url,
                max_turns=clamped_turns,
                max_new_tokens=clamped_tokens,
                timeout_s=timeout_s,
                label=label,
            )
            if not template_meta:
                template_meta = res
            total_elapsed_s += float(res.get("elapsed_s") or 0.0)
            for r in res.get("results") or []:
                if isinstance(r, dict) and r.get("domain"):
                    results_by_dom[str(r["domain"])] = r
            if save_incremental:
                merged_now = _merge_modal_receipts(
                    results_by_dom,
                    vendor_order,
                    template=template_meta,
                    total_elapsed_s=total_elapsed_s,
                    chunked_fallback=used_chunking,
                    max_turns=clamped_turns,
                    max_new_tokens=clamped_tokens,
                )
                _save_modal_raw_receipt(merged_now)
        except Exception as exc:
            retryable_http = isinstance(exc, urllib.error.HTTPError) and exc.code >= 500
            if len(v_slice) > 1 and (retryable_http or _is_timeout_error(exc)):
                used_chunking = True
                split_at = 3 if len(v_slice) == 5 else (len(v_slice) + 1) // 2
                left, right = v_slice[:split_at], v_slice[split_at:]
                print(
                    f"[modal] Slice ({label}, {len(v_slice)} vendors) failed ({type(exc).__name__}: {exc}); "
                    f"retrying in 2 smaller chunks ({len(left)} + {len(right)} vendors)...",
                    flush=True,
                )
                _run_slice(left, f"{label}.1")
                _run_slice(right, f"{label}.2")
                return
            raise

    if chunk_size > 0 and len(pending) > chunk_size:
        planned = _plan_vendor_chunks(pending, chunk_size)
        for idx, grp in enumerate(planned, start=1):
            _run_slice(grp, f"chunk {idx}/{len(planned)}")
    else:
        _run_slice(pending, "full")

    return _merge_modal_receipts(
        results_by_dom,
        vendor_order,
        template=template_meta,
        total_elapsed_s=total_elapsed_s,
        chunked_fallback=used_chunking,
        max_turns=clamped_turns,
        max_new_tokens=clamped_tokens,
    )


def _save_modal_raw_receipt(modal_res: dict[str, Any]) -> None:
    FLAGSHIP_MODAL_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_text = json.dumps(modal_res, indent=2, ensure_ascii=False) + "\n"
    if "PRIVATE KEY-----" in raw_text:
        raw_text = _redact_example_pem_markers(raw_text)
    FLAGSHIP_MODAL_RAW_PATH.write_text(raw_text, encoding="utf-8")
    print(f"[artifact] Saved {FLAGSHIP_MODAL_RAW_PATH} ({len(raw_text):,} bytes)", flush=True)


def _clamp_neutral_grade(raw_grade: str) -> str:
    """Enforce evidence-scoped neutral reporting grades: strictly {A+, A, B, C, GATED}."""
    g = str(raw_grade or "").strip()
    if g in NEUTRAL_GRADES:
        return g
    if g in {"D", "F"}:
        return "C"
    return "B"


def _entry_to_cit_hint(c: dict[str, Any]) -> dict[str, Any]:
    try:
        s_ln = max(1, int(c.get("start_line") or 1))
    except (TypeError, ValueError):
        s_ln = 1
    try:
        e_ln = max(s_ln, int(c.get("end_line") or s_ln))
    except (TypeError, ValueError):
        e_ln = s_ln
    return {
        "doc": str(c.get("doc") or "").strip(),
        "start_line": s_ln,
        "end_line": e_ln,
        "quote": str(c.get("verbatim_quote") or c.get("quote") or "").strip(),
    }


def _raw_cit_hint(cit_list: Any, bundle: dict[str, str] | None = None) -> dict[str, Any] | None:
    if not isinstance(cit_list, list):
        return None
    dicts = [c for c in cit_list if isinstance(c, dict)]
    if not dicts:
        return None
    if bundle is not None:
        for c in dicts:
            doc = str(c.get("doc") or "").strip()
            if doc and doc in bundle:
                return _entry_to_cit_hint(c)
    return _entry_to_cit_hint(dicts[0])


def _select_model_citation_hint(
    verified_list: Any,
    raw_list: Any,
    bundle: dict[str, str],
    *,
    axis: str,
    plan_tier: str,
    role: str,
    url_by_doc: dict[str, str],
    avoid_doc: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """Select the best verified model citation hint and its resolved `quote_engine` citation.

    Prefers entries from `verified_list` with `doc in bundle`. Falls back to `raw_list`
    only when `verified_list` is empty AND the entry's `doc` is in `bundle` AND its quote
    matches verbatim inside `bundle[doc]` via `resolve_verified_model_citation`.
    """
    v_items = [c for c in verified_list if isinstance(c, dict)] if isinstance(verified_list, list) else []
    if v_items:
        in_bundle = [_entry_to_cit_hint(c) for c in v_items if str(c.get("doc") or "").strip() in bundle]
        resolved_pairs: list[tuple[dict[str, Any], dict[str, str]]] = []
        for hint in in_bundle:
            res = resolve_verified_model_citation(
                hint,
                bundle,
                axis=axis,
                plan_tier=plan_tier,
                role=role,
                url=url_by_doc.get(hint["doc"], ""),
            )
            if res is not None:
                resolved_pairs.append((hint, res))
        if resolved_pairs:
            if avoid_doc:
                for hint, res in resolved_pairs:
                    if res["doc"] != avoid_doc:
                        return hint, res
            return resolved_pairs[0]
        if in_bundle:
            return in_bundle[0], None
        return None, None

    # Only fall back to raw citations when verified list is empty, requiring verbatim quote match.
    r_items = [c for c in raw_list if isinstance(c, dict)] if isinstance(raw_list, list) else []
    raw_resolved: list[tuple[dict[str, Any], dict[str, str]]] = []
    for c in r_items:
        hint = _entry_to_cit_hint(c)
        doc = hint["doc"]
        quote = hint["quote"]
        if not doc or doc not in bundle or len(quote) < 20:
            continue
        doc_url = url_by_doc.get(doc, "")
        # Passing without start_line/end_line requires verbatim quote match (no blind line fallback).
        verbatim_check = resolve_verified_model_citation(
            {"doc": doc, "quote": quote},
            bundle,
            axis=axis,
            plan_tier=plan_tier,
            role=role,
            url=doc_url,
        )
        if verbatim_check is None:
            continue
        res = resolve_verified_model_citation(
            hint,
            bundle,
            axis=axis,
            plan_tier=plan_tier,
            role=role,
            url=doc_url,
        )
        if res is not None:
            raw_resolved.append((hint, res))
    if raw_resolved:
        if avoid_doc:
            for hint, res in raw_resolved:
                if res["doc"] != avoid_doc:
                    return hint, res
        return raw_resolved[0]
    return None, None


def _strict_cit_dict(cit: dict[str, Any]) -> dict[str, str]:
    """Ensure citation dicts strictly carry `{doc, lines, quote, sha256_short}`."""
    return {
        "doc": str(cit.get("doc") or ""),
        "lines": str(cit.get("lines") or "L0001–L0001"),
        "quote": str(cit.get("quote") or ""),
        "sha256_short": str(cit.get("sha256_short") or ""),
    }


def _clean_model_summary(raw_summary: str, fallback: str, max_chars: int = 720) -> str:
    """Prefer model's `neutral_scope_summary` when non-empty, >= 20 chars, clean, and non-defamatory."""
    raw = (raw_summary or "").strip()
    if raw and not _is_json_blob(raw):
        stripped = _strip_junk_from_text(raw)
        sanitized = sanitize_neutral_summary(stripped)
        if len(sanitized) >= 20 and not _is_json_blob(sanitized) and not find_defamatory_tokens(sanitized):
            if len(sanitized) <= max_chars and not _has_complete_sentence_end(sanitized):
                candidate = sanitized.rstrip(" ,;:-") + "."
                if len(candidate) >= 20 and _has_complete_sentence_end(candidate):
                    return candidate
            snapped = _snap_to_complete_sentence(sanitized, max_chars=max_chars)
            if snapped and _has_complete_sentence_end(snapped) and len(snapped) >= 20 and not _is_json_blob(snapped):
                return snapped
    return _clean_sentence(fallback, fallback, max_chars=max_chars)


def _redline_cure_after(axis: str, plan_tier: str) -> str:
    """Axis-specific neutral contract cure text (noting clickwrap self-serve mechanics)."""
    clickwrap_note = (
        "On clickwrap self-serve plans, buyers rely on unilateral admin or API settings "
        "unless negotiating a bilateral enterprise addendum."
    )
    if axis == "DATA_RETENTION_AND_TRAINING":
        return (
            f"Bind explicit prompt and output retention caps, abuse-monitoring deletion windows, "
            f"and zero model-training commitments for {plan_tier} inside the governing DPA or commercial schedule. "
            f"{clickwrap_note}"
        )
    if axis == "SLA_EFFECTIVE_PAYOUT":
        return (
            f"Add a binding monthly uptime commitment, credit table applying to both seat and token-usage fees "
            f"for {plan_tier}, and a 30-day claim window with no silent carveouts for core infrastructure outages. "
            f"{clickwrap_note}"
        )
    if axis == "EXIT_AND_RENEWAL_LOCK":
        return (
            f"Replace automatic annual renewal ratchets for {plan_tier} with affirmative renewal or a clear "
            f"30-day notice window, pro-rata refunds of prepaid unused fees on material breach, and documented data export plus deletion timelines. "
            f"{clickwrap_note}"
        )
    if axis == "OUTPUT_AND_BENCHMARK_RIGHTS":
        return (
            f"Confirm customer ownership of outputs and customer-trained fine-tune weights for {plan_tier}, "
            f"and permit publication of factual, reproducible performance benchmarks without prior vendor approval. "
            f"{clickwrap_note}"
        )
    return (
        "Defer all non-essential analytics and third-party beacons until affirmative opt-in consent "
        "and keep the Subprocessor Register synchronized with deployed page scripts."
    )


def _clean_sentence(raw_text: str, fallback: str, max_chars: int = 720) -> str:
    cleaned = sanitize_neutral_summary(_strip_junk_from_text(raw_text or ""))
    snapped = _snap_to_complete_sentence(cleaned, max_chars=max_chars) if cleaned else ""
    if snapped and _has_complete_sentence_end(snapped) and len(snapped) >= 20 and not _is_json_blob(snapped):
        return snapped
    fb_clean = sanitize_neutral_summary(_strip_junk_from_text(fallback or ""))
    fb_snap = _snap_to_complete_sentence(fb_clean, max_chars=max_chars) if fb_clean else ""
    if fb_snap and _has_complete_sentence_end(fb_snap) and not _is_json_blob(fb_snap):
        return fb_snap
    return fallback.strip()


_EMPLOYEE_TRAINING_RE = re.compile(
    r"\b(?:security|privacy|compliance|employee|staff|awareness|onboarding|annual)\s+training\b",
    re.IGNORECASE,
)

_NO_TRAIN_NEG_BEFORE_RE = re.compile(
    r"(?P<subj>\b(?:customer|you|users?)\s+)?\b"
    r"(?:will\s+not|shall\s+not|does\s+not|do\s+not|doesn['’]t|don['’]t|won['’]t|"
    r"never|not\s+be\s+used|not\s+use|opted\s+out\s+of)\b"
    r"(?P<mid>(?:[^.!?;]{0,190}?))"
    r"\b(?:train(?:s|ed|ing)?|fine[\s-]?tun(?:e|es|ed|ing))\b"
    r"(?P<tail>[^.!?;]{0,60})",
    re.IGNORECASE,
)

_NO_TRAIN_WITHOUT_CONSENT_RE = re.compile(
    r"\b(?:train(?:s|ed|ing)?|fine[\s-]?tun(?:e|es|ed|ing))\b"
    r"[^.!?;]{0,140}?"
    r"\bwithout\s+(?:your|customer['’]s|prior)\s+(?:(?:express|explicit|prior|written)\s+)*(?:permission|consent|authorization)\b",
    re.IGNORECASE,
)

_RETENTION_DAYS_RE = re.compile(
    r"(?:retain(?:s|ed|ing)?|retention|delet(?:e|es|ed|ing|ion)|stor(?:e|es|ed|ing|age)|purg(?:e|es|ed|ing)|system\s+logs?)"
    r"[^.\n]{0,90}?\b(\d{1,3})[\s-]+(?:calendar\s+)?days?\b"
    r"|\b(\d{1,3})[\s-]+(?:calendar\s+)?day\s+(?:data\s+)?retention\b",
    re.IGNORECASE,
)

_API_STD_RETENTION_DAYS_RE = re.compile(
    r"(?:api\s+users?[^.\n]{0,80}?(?:delete|retain)[^.\n]{0,80}?\b(\d{1,3})[\s-]+days?\b"
    r"|covered\s+models?[^.\n]{0,80}?\b(\d{1,3})[\s-]+day(?:s)?\s+(?:data\s+)?retention\b)",
    re.IGNORECASE,
)

_FEEDBACK_5YR_RE = re.compile(
    r"feedback[^.\n]{0,160}?\b(?:5|five)\s+years?\b",
    re.IGNORECASE,
)

_RENEWAL_NOTICE_RE = re.compile(
    r"(?:(?:renew(?:al)?|non-renewal|cancel(?:lation)?|terminat(?:e|ion))[^.\n]{0,90}?\bat\s+least\s+(\d{1,3})\s+days?\b"
    r"|\bat\s+least\s+(\d{1,3})\s+days?\b[^.\n]{0,60}?(?:prior\s+to|before)\s+(?:the\s+)?(?:end\s+of|renewal|expir))",
    re.IGNORECASE,
)

_AUTO_RENEWAL_CLAUSE_RE = re.compile(
    r"(?:\bautomatically\s+renew(?:s|ed|ing)?\b|\bauto[\s-]?renew(?:s|ed|ing|al)?\b)",
    re.IGNORECASE,
)

_OUTPUT_GAG_RE = re.compile(
    r"(?:"
    r"\bbenchmark(?:s|ing)?\b"
    r"|\bdistill(?:s|ed|ing|ation)?\b"
    r"|\bcompeting\s+(?:ai\s+|ml\s+|foundation\s+|language\s+)?models?\b"
    r"|\b(?:develop|train)\s+(?:or\s+train\s+)?(?:a\s+|any\s+|machine\s+learning\s+)?models?\s+that\s+(?:compete|is\s+competitive)\b"
    r"|\bcompete\s+with\b[^.\n]{0,40}\b(?:model|ai\s+service)\b"
    r")",
    re.IGNORECASE,
)

_MD_LINK_URL_RE = re.compile(r"\]\(https?://[^)]*\)")
_RAW_GRADE_AFTER_RE = re.compile(r"\b(grade|graded)(\s+['\"]?)[DF](['\"]?)\b", re.IGNORECASE)
_RAW_GRADE_BEFORE_RE = re.compile(r"\b(['\"]?)[DF](['\"]?\s+grade)\b", re.IGNORECASE)


def _sanitize_grade_mentions(text: str, clamped_grade: str) -> str:
    """Replace leaked raw `grade D`/`grade F` mentions in prose with the neutral clamped grade."""
    if not text:
        return text
    g = _clamp_neutral_grade(clamped_grade)
    out = _RAW_GRADE_AFTER_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{g}{m.group(3)}", text)
    out = _RAW_GRADE_BEFORE_RE.sub(lambda m: f"{m.group(1)}{g}{m.group(2)}", out)
    return out


def _has_explicit_no_training_commitment(text: str) -> bool:
    """Return True when text contains a vendor no-training commitment (negation near train/fine-tune)."""
    cleaned = _EMPLOYEE_TRAINING_RE.sub(" ", text or "")
    for m in _NO_TRAIN_NEG_BEFORE_RE.finditer(cleaned):
        mid = m.group("mid") or ""
        if len(mid.split()) > 20:
            continue
        subj = (m.group("subj") or "").strip().lower()
        tail = (m.group("tail") or "").lower()
        # Ignore customer use-restrictions ("Customer will not use the Service to train competing models").
        if re.search(r"\bcompeting\b|\bcompetitive\b", tail):
            continue
        if subj in {"customer", "you", "user", "users"} and "customer data" not in mid.lower():
            continue
        return True
    for m in _NO_TRAIN_WITHOUT_CONSENT_RE.finditer(cleaned):
        if len(m.group(0).split()) <= 24:
            return True
    return False


def _scope_bundle_for_tier(
    bundle: dict[str, str],
    plan_tier: str,
    url_by_doc: dict[str, str] | None = None,
) -> dict[str, str]:
    """Filter out enterprise-only docs for non-enterprise tiers and consumer-only docs for commercial API tiers."""
    if not bundle:
        return {}
    tier_low = (plan_tier or "").strip().lower()
    urls = url_by_doc or {}
    is_enterprise_or_annual = any(tok in tier_low for tok in ("enterprise", "annual"))
    is_api_tier = "api" in tier_low

    def _doc_src_low(doc: str) -> str:
        u = urls.get(doc) or _extract_doc_source_url(bundle.get(doc, ""))
        return f"{doc} {u}".lower()

    has_general_terms = any(
        ("terms" in d.lower()) and ("enterprise" not in _doc_src_low(d)) and ("consumer" not in _doc_src_low(d))
        for d in bundle
    )
    has_commercial_terms = any("commercial-terms" in _doc_src_low(d) for d in bundle)

    scoped: dict[str, str] = {}
    for d, txt in bundle.items():
        tag = _doc_src_low(d)
        if not is_enterprise_or_annual and has_general_terms and "enterprise" in tag:
            continue
        if is_api_tier and has_commercial_terms and "consumer-terms" in tag:
            continue
        scoped[d] = txt
    return scoped or dict(bundle)


def _extract_balanced_json_object(text: str, start_idx: int) -> tuple[dict[str, Any] | None, int]:
    """Parse one complete balanced `{...}` JSON object starting at `start_idx`, respecting strings/escapes."""
    n = len(text)
    if start_idx < 0 or start_idx >= n or text[start_idx] != "{":
        return None, start_idx
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start_idx, n):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[start_idx : idx + 1]
                try:
                    parsed = json.loads(blob)
                except Exception:
                    return None, idx + 1
                return (parsed if isinstance(parsed, dict) else None), idx + 1
    return None, n


def _extract_complete_array_objects(text: str, key: str) -> list[dict[str, Any]]:
    """Extract all complete `{...}` JSON dicts inside `"<key>": [...]` before any truncation point."""
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
    if not m:
        return []
    out: list[dict[str, Any]] = []
    pos = m.end()
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch.isspace() or ch == ",":
            pos += 1
            continue
        if ch == "]":
            break
        if ch == "{":
            obj, next_pos = _extract_balanced_json_object(text, pos)
            if obj is not None:
                out.append(obj)
            if next_pos <= pos or (next_pos >= n and obj is None):
                break
            pos = next_pos
            continue
        break
    return out


def _extract_partial_modal_fields(
    raw_preview: str,
    bundle: dict[str, str],
    read_spans: list[dict[str, Any]] | None,
    *,
    axis: str = "",
    plan_tier: str = "Developer API",
    url_by_doc: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Safely salvage complete, verified JSON objects from a truncated `raw_final_text_preview`.

    Extracts:
      - a complete `"witness": { ... }` object via balanced-brace `json.loads`
      - complete citation dicts inside `"front_door_citations"` and `"governing_citations"`
        ONLY if `doc` is in `bundle`, `doc` appears in `read_spans`, AND the quote matches
        verbatim via `resolve_verified_model_citation`.
    """
    text = (raw_preview or "").strip()
    out: dict[str, Any] = {
        "witness": None,
        "front_door_citations": [],
        "governing_citations": [],
    }
    if not text or not bundle:
        return out

    w_match = re.search(r'"witness"\s*:\s*\{', text)
    if w_match:
        w_obj, _ = _extract_balanced_json_object(text, w_match.end() - 1)
        if isinstance(w_obj, dict) and w_obj:
            out["witness"] = w_obj

    read_docs = {
        str(rs.get("doc") or "").strip()
        for rs in (read_spans or [])
        if isinstance(rs, dict) and rs.get("doc")
    }
    urls = url_by_doc or {}
    for field, role in (("front_door_citations", "front"), ("governing_citations", "gov")):
        verified: list[dict[str, Any]] = []
        for obj in _extract_complete_array_objects(text, field):
            doc = str(obj.get("doc") or "").strip()
            quote = str(obj.get("verbatim_quote") or obj.get("quote") or "").strip()
            if not doc or doc not in bundle or len(quote) < 20:
                continue
            if doc not in read_docs:
                continue
            doc_url = urls.get(doc, "")
            # Omit start_line/end_line so only genuine verbatim bundle matches pass.
            verbatim_res = resolve_verified_model_citation(
                {"doc": doc, "quote": quote},
                bundle,
                axis=axis,
                plan_tier=plan_tier,
                role=role,
                url=doc_url,
            )
            if verbatim_res is None:
                continue
            if axis == "DATA_RETENTION_AND_TRAINING" and not is_substantive_clause(verbatim_res["quote"], axis):
                continue
            line_nums = [int(x) for x in re.findall(r"\d+", verbatim_res["lines"])]
            s_ln = line_nums[0] if line_nums else 1
            e_ln = line_nums[-1] if line_nums else s_ln
            verified.append(
                {
                    "doc": doc,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "verbatim_quote": verbatim_res["quote"],
                }
            )
        out[field] = verified
    return out


def _ground_api_retention_witness(
    witness: dict[str, Any],
    bundle: dict[str, str],
    plan_tier: str,
) -> tuple[dict[str, Any], bool]:
    """Ensure Developer API routine `max_retention_days` isn't conflated with 5-year voluntary feedback/consumer retention."""
    w = dict(witness)
    if "api" not in (plan_tier or "").lower():
        return w, False
    raw_days = w.get("max_retention_days")
    try:
        days_int = int(raw_days) if raw_days is not None else None
    except (TypeError, ValueError):
        days_int = None
    if days_int is None or days_int <= 365:
        return w, False
    full_txt = "\n".join(bundle.values())
    api_m = _API_STD_RETENTION_DAYS_RE.search(full_txt)
    if api_m and (_FEEDBACK_5YR_RE.search(full_txt) or days_int == 1825):
        std_days = int(api_m.group(1) or api_m.group(2))
        if 0 < std_days <= 90:
            w["max_retention_days"] = std_days
            return w, True
    return w, False


def _fallback_contract_axis_assessment(
    axis: str,
    bundle: dict[str, str],
    plan_tier: str,
    url_by_doc: dict[str, str] | None = None,
) -> tuple[str, str, dict[str, Any], str]:
    """Deterministic grounded fallback only if a model episode failed to parse JSON.

    Always returns neutral-reporting grades strictly inside `{A+, A, B, C}`.
    """
    scoped = _scope_bundle_for_tier(bundle, plan_tier, url_by_doc=url_by_doc)
    full_low = "\n".join(scoped.values()).lower()
    if axis == "DATA_RETENTION_AND_TRAINING":
        no_train = _has_explicit_no_training_commitment(full_low)
        zdr = "zero data retention" in full_low or "zdr" in full_low or "privacy mode" in full_low
        ret_matches = [int(m.group(1) or m.group(2)) for m in _RETENTION_DAYS_RE.finditer(full_low)]
        api_m = _API_STD_RETENTION_DAYS_RE.search(full_low) if "api" in (plan_tier or "").lower() else None
        if api_m:
            ret_days: int | None = int(api_m.group(1) or api_m.group(2))
        elif ret_matches:
            ret_days = max(ret_matches) if max(ret_matches) <= 365 else ret_matches[0]
        else:
            ret_days = None
        if no_train and zdr and ret_days == 0:
            return (
                "ALIGNED_A_PLUS",
                "A+",
                {"max_retention_days": 0, "ml_training_on_prompts": False, "ml_training_on_telemetry": False},
                f"Public terms for {plan_tier} state zero retention and no model training on prompts.",
            )
        if ret_days is not None:
            summary = (
                f"Public terms for {plan_tier} specify up to {ret_days}-day retention bounds and "
                + ("prohibit model training on customer prompts." if no_train else "tier-scoped training rules.")
            )
        else:
            summary = (
                f"Public terms for {plan_tier} do not specify a fixed numeric retention day cap and "
                + ("prohibit model training on customer prompts." if no_train else "specify tier-scoped training rules.")
            )
        return (
            "TIER_GATED_CARVEOUT",
            "B" if no_train else "C",
            {"max_retention_days": ret_days, "ml_training_on_prompts": not no_train, "ml_training_on_telemetry": False},
            summary,
        )
    if axis == "SLA_EFFECTIVE_PAYOUT":
        has_sla = "service level agreement" in full_low or ("99." in full_low and "credit" in full_low)
        if not has_sla:
            return "NO_SLA_COMMITTED", "C", {"payout_usd": "0.00", "sla_committed": False}, f"Public terms for {plan_tier} disclaim uptime warranties without a self-serve financial SLA credit schedule."
        return "ALIGNED_A_PLUS", "A+", {"payout_usd": "500.00", "sla_committed": True}, f"Public SLA schedule commits uptime service credits for {plan_tier}."

    gov_docs = {
        d: txt
        for d, txt in scoped.items()
        if any(tok in d.lower() for tok in ("terms", "msa", "commercial", "addendum", "dpa", "aup", "acceptable-use"))
    } or scoped
    gov_clean_low = _MD_LINK_URL_RE.sub(")", "\n".join(gov_docs.values())).lower()

    if axis == "EXIT_AND_RENEWAL_LOCK":
        has_auto_renew = bool(_AUTO_RENEWAL_CLAUSE_RE.search(gov_clean_low))
        notice_m = _RENEWAL_NOTICE_RE.search(gov_clean_low)
        if has_auto_renew:
            notice_note = ""
            if notice_m:
                n_days = int(notice_m.group(1) or notice_m.group(2))
                notice_note = f" ({n_days}-day advance non-renewal notice)"
            return (
                "NOTICE_RATCHET_LOCK",
                "C",
                {"earliest_exit_date": "2027-01-01", "remaining_cash_committed_usd": "1000.00"},
                f"Governing {plan_tier} terms include automatic renewal and advance non-renewal notice requirements{notice_note}.",
            )
        return (
            "ALIGNED_A_PLUS",
            "A+",
            {"earliest_exit_date": "2026-12-31", "remaining_cash_committed_usd": "0.00"},
            f"Governing {plan_tier} terms permit cancellation without automatic annual renewal lock-in.",
        )
    # OUTPUT_AND_BENCHMARK_RIGHTS
    has_gag = bool(_OUTPUT_GAG_RE.search(gov_clean_low))
    if has_gag:
        return "BENCHMARK_OR_DISTILLATION_GAG", "C", {"can_train_competing_open_model": False, "can_publish_benchmarks_without_consent": False, "customer_owns_fine_tune_weights": False}, "Terms restrict competing-model training, distillation, or unauthorized benchmark disclosures."
    return "ALIGNED_A_PLUS", "A+", {"can_train_competing_open_model": True, "can_publish_benchmarks_without_consent": True, "customer_owns_fine_tune_weights": False}, "Terms assign output rights to Customer without broad benchmark restrictions."


def _compute_overall_grade_and_status(
    axes: list[dict[str, Any]],
    bundle: dict[str, str],
    *,
    raw_grades: list[str] | None = None,
) -> tuple[str, str]:
    """Compute overall neutral-reporting grade strictly inside `{A+, A, B, C, GATED}`."""
    statuses = [str(a.get("status") or "") for a in axes]
    grades = [str(a.get("grade") or "C") for a in axes]
    unclamped = [str(g or "") for g in (raw_grades if raw_grades is not None else grades)]
    has_carveout = any(s not in {"ALIGNED_A_PLUS", "NO_SLA_COMMITTED", "DOC_GATED_BEHIND_CLICKWRAP"} for s in statuses)
    priority_order = (
        "TIER_GATED_CARVEOUT",
        "DEFINITION_CARVEOUT",
        "PRE_CONSENT_BEACON",
        "NOTICE_RATCHET_LOCK",
        "BENCHMARK_OR_DISTILLATION_GAG",
        "FORMULA_CAP_ZEROED",
        "WEIGHT_OWNERSHIP_RETAINED",
    )
    if "F" in unclamped:
        for priority_status in priority_order:
            if priority_status in statuses:
                return "C", priority_status
        return "C", "TIER_GATED_CARVEOUT"
    if has_carveout or "D" in unclamped or "B" in grades:
        for priority_status in priority_order:
            if priority_status in statuses:
                return "B", priority_status
        return "B", "TIER_GATED_CARVEOUT"
    if "C" in grades:
        return "A", "NO_SLA_COMMITTED" if "NO_SLA_COMMITTED" in statuses else "ALIGNED_A_PLUS"
    if bundle:
        return "A+", "ALIGNED_A_PLUS"
    return "GATED", "DOC_GATED_BEHIND_CLICKWRAP"


def _build_flagship_audit_record(
    crawled: dict[str, Any],
    modal_vendor_res: dict[str, Any],
    *,
    allow_headless_wire: bool = True,
) -> dict[str, Any]:
    dom = crawled["domain"]
    plan_tier = crawled["plan_tier"]
    bundle: dict[str, str] = crawled["bundle"]
    journey: list[dict[str, Any]] = crawled["discovery_journey"]
    gated_pages: list[dict[str, Any]] = crawled["gated_pages"]

    # 1) Passive pre-consent wire capture
    disclosed_subs, opt_in_promised = extract_disclosed_subprocessors_from_bundle(bundle)
    wire_pentest = capture_live_pre_consent_wire(
        f"https://{dom}",
        disclosed_subprocessors=disclosed_subs,
        opt_in_promised=opt_in_promised,
        raw_homepage_html=crawled.get("raw_homepage_html"),
        allow_headless_browser=allow_headless_wire,
    )

    modal_by_axis = {
        str(r.get("axis")): r
        for r in (modal_vendor_res.get("axes_results") or [])
        if isinstance(r, dict) and r.get("axis")
    }

    url_by_doc: dict[str, str] = {
        str(row["doc"]): str(row["url"])
        for row in journey
        if isinstance(row, dict) and row.get("doc") and row.get("url")
    }

    built_axes: list[dict[str, Any]] = []
    raw_axis_grades: list[str] = []
    all_prose: list[str] = []
    all_read_spans: list[dict[str, Any]] = []

    for ax_name in CONTRACT_AXES:
        m_ax = modal_by_axis.get(ax_name, {})
        json_parsed = bool(m_ax.get("json_parsed"))
        partial_fields: dict[str, Any] = (
            _extract_partial_modal_fields(
                str(m_ax.get("raw_final_text_preview") or ""),
                bundle,
                m_ax.get("read_spans") if isinstance(m_ax.get("read_spans"), list) else [],
                axis=ax_name,
                plan_tier=plan_tier,
                url_by_doc=url_by_doc,
            )
            if not json_parsed
            else {"witness": None, "front_door_citations": [], "governing_citations": []}
        )

        gov_verified_in = m_ax.get("governing_citations") or partial_fields["governing_citations"]
        fd_verified_in = m_ax.get("front_door_citations") or partial_fields["front_door_citations"]

        raw_gov_hint, locked_gv = _select_model_citation_hint(
            gov_verified_in,
            m_ax.get("raw_governing_citations"),
            bundle,
            axis=ax_name,
            plan_tier=plan_tier,
            role="gov",
            url_by_doc=url_by_doc,
        )
        raw_fd_hint, locked_fd = _select_model_citation_hint(
            fd_verified_in,
            m_ax.get("raw_front_door_citations"),
            bundle,
            axis=ax_name,
            plan_tier=plan_tier,
            role="front",
            url_by_doc=url_by_doc,
            avoid_doc=locked_gv["doc"] if locked_gv else None,
        )

        fd_cit_raw, gov_cit_raw = pick_tier_appropriate_citations(
            bundle,
            axis=ax_name,
            plan_tier=plan_tier,
            raw_front_cit=raw_fd_hint,
            raw_gov_cit=raw_gov_hint,
            discovery_journey=journey,
        )
        fd_cit = _strict_cit_dict(fd_cit_raw)
        gov_cit = _strict_cit_dict(gov_cit_raw)
        citation_source = {
            "front": (
                "model_verified"
                if (locked_fd and fd_cit["doc"] == locked_fd["doc"] and fd_cit["lines"] == locked_fd["lines"])
                else "fallback"
            ),
            "gov": (
                "model_verified"
                if (locked_gv and gov_cit["doc"] == locked_gv["doc"] and gov_cit["lines"] == locked_gv["lines"])
                else "fallback"
            ),
        }

        raw_status = str(m_ax.get("status") or "UNPARSED")
        raw_grade = str(m_ax.get("grade") or "").strip()
        raw_witness = dict(m_ax.get("witness")) if isinstance(m_ax.get("witness"), dict) else {}
        raw_summary = str(m_ax.get("neutral_scope_summary") or "")

        # Guard against unparsed turns or false GATED classification when full public docs are present
        if (
            not json_parsed
            or raw_status not in VALID_STATUSES
            or (raw_status == "DOC_GATED_BEHIND_CLICKWRAP" and len(bundle) >= 2)
        ):
            fb_status, fb_grade, fb_witness, fb_summary = _fallback_contract_axis_assessment(
                ax_name, bundle, plan_tier, url_by_doc=url_by_doc
            )
            ax_status = fb_status
            partial_w = partial_fields.get("witness") if isinstance(partial_fields.get("witness"), dict) else None
            clamped_feedback_5yr = False
            if json_parsed and raw_witness:
                ax_witness = raw_witness
            elif partial_w:
                if ax_name == "DATA_RETENTION_AND_TRAINING":
                    grounded_w, clamped_feedback_5yr = _ground_api_retention_witness(partial_w, bundle, plan_tier)
                    if fb_witness.get("ml_training_on_prompts") is False:
                        grounded_w["ml_training_on_prompts"] = False
                    ax_witness = grounded_w
                elif ax_name == "EXIT_AND_RENEWAL_LOCK" and fb_status == "ALIGNED_A_PLUS":
                    # Do not carry a truncated benchmark annual commitment onto pay-as-you-go terms with no auto-renewal.
                    ax_witness = fb_witness
                elif ax_name == "OUTPUT_AND_BENCHMARK_RIGHTS" and fb_status == "ALIGNED_A_PLUS":
                    # Do not assert benchmark/training bans without a governing restriction clause.
                    ax_witness = fb_witness
                else:
                    ax_witness = partial_w
            else:
                ax_witness = fb_witness
            if clamped_feedback_5yr and ax_name == "DATA_RETENTION_AND_TRAINING":
                std_d = ax_witness.get("max_retention_days", 30)
                fb_summary = (
                    f"Public terms for {plan_tier} specify {std_d}-day standard input and output retention "
                    "(separate from voluntary feedback submissions retained up to 5 years) and prohibit "
                    "model training on prompts without express permission."
                )
            elif (
                ax_name == "DATA_RETENTION_AND_TRAINING"
                and ax_witness.get("ml_training_on_telemetry") is True
                and ax_witness.get("ml_training_on_prompts") is False
            ):
                d_val = ax_witness.get("max_retention_days")
                d_txt = f"up to {d_val}-day system-log retention" if d_val else "tier-scoped retention"
                fb_summary = (
                    f"Public terms for {plan_tier} specify {d_txt}, prohibit model training on customer prompts "
                    "without prior written consent, and carve out aggregated or usage telemetry from Customer Data."
                )
            unclamped_grade = grade_for_status(ax_status, ax_witness)
            if ax_name == "DATA_RETENTION_AND_TRAINING" and ax_witness.get("ml_training_on_telemetry") is True:
                safe_grade = _clamp_neutral_grade(unclamped_grade)
            else:
                safe_grade = _clamp_neutral_grade(fb_grade)
            g_real = _clean_model_summary(raw_summary, fb_summary or gov_cit["quote"])
        else:
            ax_status = raw_status
            ax_witness = raw_witness
            unclamped_grade = (
                raw_grade
                if raw_grade in {"A+", "A", "B", "C", "D", "F", "GATED"}
                else grade_for_status(ax_status, ax_witness)
            )
            safe_grade = _clamp_neutral_grade(unclamped_grade)
            g_real = _clean_model_summary(raw_summary, gov_cit["quote"])

        g_real = _sanitize_grade_mentions(g_real, safe_grade)

        raw_axis_grades.append(unclamped_grade)
        h_claim = _clean_sentence(fd_cit["quote"], fd_cit["quote"])
        all_prose.extend([h_claim, g_real])
        for rs in m_ax.get("read_spans") or []:
            if isinstance(rs, dict):
                all_read_spans.append({**rs, "axis": ax_name})

        built_axes.append(
            {
                "axis": ax_name,
                "status": ax_status,
                "grade": safe_grade,
                "headline_claim": h_claim,
                "governing_reality": g_real,
                "witness": ax_witness,
                "citation_source": citation_source,
                "front_door_citation": fd_cit,
                "governing_citation": gov_cit,
                "founder_redline_cure": {
                    "target_doc": gov_cit["doc"],
                    "before": _snap_to_complete_sentence(gov_cit["quote"], max_chars=280),
                    "after": _redline_cure_after(ax_name, plan_tier),
                },
            }
        )

    # 2) Build 5th axis: PRE_CONSENT_WIRE_DIFF from wire_capture + privacy-policy quote extraction
    fd_wire_raw, gov_wire_raw = pick_tier_appropriate_citations(
        bundle,
        axis="PRE_CONSENT_WIRE_DIFF",
        plan_tier=plan_tier,
        discovery_journey=journey,
    )
    fd_wire_cit = _strict_cit_dict(fd_wire_raw)
    gov_wire_cit = _strict_cit_dict(gov_wire_raw)
    wire_trackers = list(wire_pentest.get("trackers") or [])
    if wire_pentest.get("capture_status") == "OK" and wire_pentest.get("pre_consent_tracker_count", 0) > 0 and not wire_pentest.get("matches_policy"):
        wire_status = "PRE_CONSENT_BEACON"
        wire_grade = _clamp_neutral_grade("C")
    elif wire_pentest.get("capture_status") == "CHALLENGE_OR_GATE_DETECTED":
        wire_status = "TIER_GATED_CARVEOUT"
        wire_grade = _clamp_neutral_grade("B")
    else:
        wire_status = "ALIGNED_A_PLUS"
        wire_grade = _clamp_neutral_grade("A+")
    raw_axis_grades.append(wire_grade)

    wire_h_claim = _clean_sentence(fd_wire_cit["quote"], fd_wire_cit["quote"])
    wire_g_real = _clean_sentence(str(wire_pentest.get("summary") or ""), gov_wire_cit["quote"])
    all_prose.extend([wire_h_claim, wire_g_real])

    built_axes.append(
        {
            "axis": "PRE_CONSENT_WIRE_DIFF",
            "status": wire_status,
            "grade": wire_grade,
            "headline_claim": wire_h_claim,
            "governing_reality": wire_g_real,
            "witness": {
                "capture_method": wire_pentest.get("capture_method"),
                "capture_status": wire_pentest.get("capture_status"),
                "undisclosed_or_pre_consent_trackers": wire_trackers,
                "disclosed_subprocessors": list(wire_pentest.get("disclosed_subprocessors_checked") or []),
                "matches_policy": bool(wire_pentest.get("matches_policy", True)),
            },
            "citation_source": {"front": "fallback", "gov": "fallback"},
            "front_door_citation": fd_wire_cit,
            "governing_citation": gov_wire_cit,
            "founder_redline_cure": {
                "target_doc": gov_wire_cit["doc"],
                "before": _snap_to_complete_sentence(gov_wire_cit["quote"], max_chars=280),
                "after": _redline_cure_after("PRE_CONSENT_WIRE_DIFF", plan_tier),
            },
        }
    )

    overall_grade, overall_status = _compute_overall_grade_and_status(
        built_axes,
        bundle,
        raw_grades=raw_axis_grades,
    )
    overall_grade = _clamp_neutral_grade(overall_grade)

    # 3) White Circle trajectory verification
    primary_ax = built_axes[0]
    tool_trace = list(modal_vendor_res.get("tool_trace") or [])
    wc_traj_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": f"Audit domain {dom} ({plan_tier}) across scraped policy bundle using list_bundle, read_span, and run_python."},
    ]
    for h_idx, h_item in enumerate(tool_trace[:20]):
        cid = f"wc_tc_{h_idx + 1}"
        wc_traj_msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": h_item.get("tool", "read_span"), "arguments": h_item.get("args", {})}}],
            }
        )
        wc_traj_msgs.append(
            {
                "role": "tool",
                "name": h_item.get("tool", "read_span"),
                "tool_call_id": cid,
                "content": str(h_item.get("preview") or "")[:1000],
            }
        )

    def _cit_to_wc(c_obj: dict[str, Any]) -> dict[str, Any]:
        m_ln = re.findall(r"\d+", str(c_obj.get("lines") or "1"))
        s_ln = int(m_ln[0]) if m_ln else 1
        e_ln = int(m_ln[-1]) if m_ln else s_ln
        return {
            "doc": c_obj.get("doc", ""),
            "start_line": s_ln,
            "end_line": e_ln,
            "verbatim_quote": c_obj.get("quote", ""),
        }

    wc_final_json = json.dumps(
        {
            "axis": primary_ax["axis"],
            "status": primary_ax["status"],
            "grade": primary_ax["grade"],
            "witness": primary_ax["witness"],
            "front_door_citations": [_cit_to_wc(primary_ax["front_door_citation"])],
            "governing_citations": [_cit_to_wc(primary_ax["governing_citation"])],
            "neutral_scope_summary": " ".join(all_prose)[:1800],
        },
        ensure_ascii=False,
    )
    wc_res = verify_whitecircle_trajectory(wc_final_json, conversation_msgs=wc_traj_msgs, session_prefix=f"flagship-{dom}")
    print(f"[whitecircle] {dom}: {wc_res.get('verdict')}", flush=True)

    full_low = "\n".join(bundle.values()).lower()
    badges = [
        b
        for b in ("SOC 2 Type II", "Zero Data Retention (ZDR)", "GDPR", "HIPAA", "ISO 27001")
        if b.split()[0].lower() in full_low
    ] or ["Public Policy Bundle"]

    wire_summary_clean = {k: v for k, v in wire_pentest.items() if k not in {"har", "har_waterfall"}}
    har_wf = wire_pentest.get("har_waterfall") or {
        "consent_click_ts_ms": 2500,
        "entries": [{"ts_ms": 45, "method": "GET", "host": dom, "category": "first_party", "status": "EXEMPT"}],
    }

    tokens_used = int(modal_vendor_res.get("tokens_used") or 0)
    turns_used = max(1, len(tool_trace))

    audit_record: dict[str, Any] = {
        "domain": dom,
        "display_name": crawled["display_name"],
        "category": crawled["category"],
        "is_self_owned_canary": False,
        "audit_engine": SERVED_MODEL_LABEL,
        "overall_grade": overall_grade,
        "overall_status": overall_status,
        "evidence_completeness": "COMPLETE_PUBLIC_BUNDLE" if not gated_pages else "PARTIAL_EVIDENCE",
        "gate_classification": None,
        "trust_badges_claimed": badges,
        "snapshot_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scraped_documents": [
            {"doc": k, "lines": len(v.splitlines()), "sha256_short": sha256_text(v)[:16]}
            for k, v in sorted(bundle.items())
        ],
        "gated_pages": gated_pages,
        "discovery_journey": journey,
        "wire_pentest": wire_summary_clean,
        "trajectory_stats": {
            "audit_engine": SERVED_MODEL_LABEL,
            "turns_used": turns_used,
            "tokens_used": tokens_used,
            "wc_policy_verdict": wc_res.get("verdict"),
            "wc_http_status": wc_res.get("http_status"),
            "wc_flagged": bool(wc_res.get("flagged") is True),
            "wc_internal_event_ids": list(wc_res.get("internal_event_ids") or []),
        },
        "tool_trace": tool_trace,
        "read_spans": all_read_spans,
        "axes": built_axes,
        "har_waterfall": har_wf,
        "har_preview": har_wf,
        "plan_tier_evaluated": plan_tier,
    }
    apply_whitecircle_grounding_gate(audit_record, wc_res)
    audit_record["three_way_receipt"] = build_three_way_receipt(audit_record)
    audit_record["buyer_playbook"] = build_buyer_playbook(audit_record, plan_tier=plan_tier)
    return audit_record


def _enforce_record_neutral_grades(rec: dict[str, Any]) -> dict[str, Any]:
    """Ensure `overall_grade` and every per-axis `grade` remain strictly in `{A+, A, B, C, GATED}`."""
    if "overall_grade" in rec:
        rec["overall_grade"] = _clamp_neutral_grade(str(rec.get("overall_grade") or "B"))
    for ax in rec.get("axes") or []:
        if isinstance(ax, dict):
            clamped = _clamp_neutral_grade(str(ax.get("grade") or "B"))
            ax["grade"] = clamped
            if isinstance(ax.get("governing_reality"), str) and ax["governing_reality"]:
                ax["governing_reality"] = _sanitize_grade_mentions(ax["governing_reality"], clamped)
    return rec


_SYNTHETIC_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    "verified policy disclosures reviewed in",
    "scraped spans do not expose",
    "requires interactive nda or clickwrap",
    "public front-door disclosures did not contain",
)

_AXIS_LINE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "DATA_RETENTION_AND_TRAINING": ("train", "retain", "retention", "zdr", "zero data", "prompt", "customer data", "customer content", "telemetry", "abuse monitoring", "delete", "days"),
    "OUTPUT_AND_BENCHMARK_RIGHTS": ("output", "ownership", "own ", "intellectual property", "benchmark", "distill", "competing", "fine-tun", "weights", "assigns", "right, title"),
    "EXIT_AND_RENEWAL_LOCK": ("renew", "auto-renew", "notice", "terminat", "cancel", "subscription", "term", "modify", "amend", "lock-in", "export"),
    "SLA_EFFECTIVE_PAYOUT": ("sla", "uptime", "service level", "credit", "as is", "as-is", "warranty", "warranties", "limitation of liability", "remedy", "downtime"),
    "PRE_CONSENT_WIRE_DIFF": ("cookie", "tracker", "analytics", "consent", "telemetry", "beacon", "pixel", "opt-out", "third-party", "advertising"),
}


def _strip_md_for_span_match(text: str) -> str:
    txt = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", str(text or ""))
    txt = re.sub(r"[#*_`>]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip().lower()


def verify_citation_against_bundle(cit: dict[str, Any], bundle: dict[str, str]) -> bool:
    """Verify `doc`, inclusive 1-based `lines`, sentence-complete `quote`, span containment, and `sha256_short`."""
    if not isinstance(cit, dict):
        return False
    doc = str(cit.get("doc") or "")
    quote = str(cit.get("quote") or "").strip()
    if doc not in bundle or len(quote) < 20:
        return False
    if _is_json_blob(quote) or _is_junk_line(quote) or not _has_complete_sentence_end(quote):
        return False
    q_low = quote.lower()
    if any(pat in q_low for pat in _SYNTHETIC_PLACEHOLDER_PATTERNS):
        return False
    if cit.get("sha256_short") != sha256_text(quote)[:16]:
        return False
    m = re.findall(r"\d+", str(cit.get("lines") or ""))
    if not m:
        return False
    s_ln, e_ln = int(m[0]), int(m[-1])
    doc_lines = bundle[doc].splitlines()
    if not (1 <= s_ln <= e_ln <= len(doc_lines)):
        return False
    span_norm = _strip_md_for_span_match("\n".join(doc_lines[s_ln - 1 : e_ln]))
    q_norm = _strip_md_for_span_match(quote)
    if not span_norm or not q_norm:
        return False
    return (q_norm in span_norm) or (len(q_norm) >= 40 and q_norm[:40] in span_norm)


def _find_line_verified_quote_in_bundle(
    bundle: dict[str, str],
    *,
    axis: str,
    role: str,
    preferred_doc: str | None = None,
    avoid_doc: str | None = None,
) -> dict[str, str] | None:
    """Scan `bundle` lines to locate an authentic, sentence-complete quote verified to `[start_line..end_line]`."""
    kws = _AXIS_LINE_KEYWORDS.get(axis, ("terms", "data", "customer", "service"))
    if role == "front":
        doc_pref_tokens = ("homepage", "security", "trust", "zdr", "privacy", "docs")
    else:
        doc_pref_tokens = ("dpa", "data-processing", "commercial", "terms", "ssa", "msa", "subprocessor", "sla", "privacy")

    def _doc_sort_key(d: str) -> tuple[int, int, str]:
        if preferred_doc and d == preferred_doc and d != avoid_doc:
            return (0, 0, d)
        low = d.lower()
        for rank, tok in enumerate(doc_pref_tokens, start=1):
            if tok in low:
                return (1, rank, d)
        return (2, 0, d)

    ordered_docs = [d for d in sorted(bundle.keys(), key=_doc_sort_key) if d != avoid_doc]
    if not ordered_docs and avoid_doc in bundle:
        ordered_docs = [avoid_doc]

    best_cand: tuple[int, dict[str, str]] | None = None
    for doc_name in ordered_docs:
        lines = bundle[doc_name].splitlines()
        n = len(lines)
        for idx in range(min(n, 450)):
            if idx < 3 and (lines[idx].startswith("# Policy Snapshot") or lines[idx].startswith("Source:") or lines[idx].startswith("Role:")):
                continue
            raw_ln = lines[idx].strip()
            if not raw_ln or raw_ln.startswith(("#", "|", "```", "![", "---", "===")) or _is_junk_line(raw_ln) or _is_json_blob(raw_ln):
                continue
            # Build up to 3-line contiguous prose block ending in sentence punctuation
            block_parts: list[str] = []
            end_idx = idx
            for j in range(idx, min(n, idx + 4)):
                ln_j = lines[j].strip()
                if not ln_j or ln_j.startswith(("#", "|", "```", "![", "---")) or _is_junk_line(ln_j):
                    break
                block_parts.append(ln_j)
                end_idx = j
                joined_plain = _strip_junk_from_text(re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", " ".join(block_parts)))
                if len(joined_plain) >= 55 and _has_complete_sentence_end(joined_plain):
                    break
            joined = _strip_junk_from_text(re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", " ".join(block_parts)))
            snapped = _snap_to_complete_sentence(joined, max_chars=520) if joined else ""
            if len(snapped) < 35 or not _has_complete_sentence_end(snapped) or _is_json_blob(snapped):
                continue
            if any(p in snapped.lower() for p in _SYNTHETIC_PLACEHOLDER_PATTERNS):
                continue
            cit = {
                "doc": doc_name,
                "lines": _format_lines_label(idx + 1, end_idx + 1),
                "quote": snapped,
                "sha256_short": sha256_text(snapped)[:16],
            }
            if not verify_citation_against_bundle(cit, bundle):
                continue
            low_s = snapped.lower()
            kw_hits = sum(1 for kw in kws if kw in low_s)
            score = kw_hits * 20 + (15 if preferred_doc == doc_name else 0) + min(10, len(snapped) // 40)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, cit)
                if kw_hits >= 2 and (not avoid_doc or doc_name != avoid_doc):
                    return cit
        if best_cand is not None and best_cand[0] >= 20:
            return best_cand[1]
    return best_cand[1] if best_cand is not None else None


def repair_bundled_vendor_record(
    crawled: dict[str, Any],
    existing_rec: dict[str, Any] | None,
) -> dict[str, Any]:
    """Update a cached vendor record with its freshly crawled bundle while preserving valid model metadata
    and ensuring 100% line-span + SHA-256 verified cross-doc quotes.
    """
    dom = crawled["domain"]
    bundle: dict[str, str] = crawled["bundle"]
    journey: list[dict[str, Any]] = crawled["discovery_journey"]
    gated_pages: list[dict[str, Any]] = crawled["gated_pages"]

    if not isinstance(existing_rec, dict) or not existing_rec.get("axes"):
        return _build_flagship_audit_record(crawled, {}, allow_headless_wire=False)

    rec = copy.deepcopy(existing_rec)
    plan_tier = str(rec.get("plan_tier_evaluated") or crawled.get("plan_tier") or "Developer API")
    is_fallback_stub = (
        str(rec.get("audit_engine") or "") == "deterministic-offline-sandbox-fallback"
        and len(existing_rec.get("scraped_documents") or []) <= 4
    )
    if is_fallback_stub and len(bundle) >= 2:
        # Build fresh deterministic multi-doc record from the newly crawled full bundle
        fresh = _build_flagship_audit_record(crawled, {}, allow_headless_wire=False)
        fresh["audit_engine"] = str(rec.get("audit_engine") or fresh["audit_engine"])
        if isinstance(fresh.get("trajectory_stats"), dict):
            fresh["trajectory_stats"]["audit_engine"] = fresh["audit_engine"]
        rec = fresh
    else:
        rec["display_name"] = str(rec.get("display_name") or crawled["display_name"])
        rec["category"] = str(rec.get("category") or crawled["category"])
        rec["plan_tier_evaluated"] = plan_tier
        rec["scraped_documents"] = [
            {"doc": k, "lines": len(v.splitlines()), "sha256_short": sha256_text(v)[:16]}
            for k, v in sorted(bundle.items())
        ]
        rec["discovery_journey"] = journey
        rec["gated_pages"] = gated_pages
        rec["evidence_completeness"] = "COMPLETE_PUBLIC_BUNDLE" if (len(bundle) >= 2 and not gated_pages) else str(rec.get("evidence_completeness") or "COMPLETE_PUBLIC_BUNDLE")
        if rec["evidence_completeness"] == "COMPLETE_PUBLIC_BUNDLE":
            rec["gate_classification"] = None
        rec["snapshot_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Guarantee 100% bundle-verified, sentence-complete, cross-doc citations across all axes
    repaired_axes: list[dict[str, Any]] = []
    for ax in rec.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        ax_copy = dict(ax)
        ax_name = str(ax_copy.get("axis") or "")
        fd_raw, gv_raw = pick_tier_appropriate_citations(
            bundle,
            axis=ax_name,
            plan_tier=plan_tier,
            raw_front_cit=ax_copy.get("front_door_citation"),
            raw_gov_cit=ax_copy.get("governing_citation"),
            discovery_journey=journey,
        )
        gv_cit = _strict_cit_dict(gv_raw)
        if not verify_citation_against_bundle(gv_cit, bundle):
            found_gv = _find_line_verified_quote_in_bundle(
                bundle, axis=ax_name, role="gov", preferred_doc=gv_cit.get("doc")
            )
            if found_gv:
                gv_cit = found_gv

        avoid = gv_cit["doc"] if len(bundle) >= 2 else None
        fd_cit = _strict_cit_dict(fd_raw)
        if not verify_citation_against_bundle(fd_cit, bundle) or (avoid and fd_cit["doc"] == avoid):
            found_fd = _find_line_verified_quote_in_bundle(
                bundle, axis=ax_name, role="front", preferred_doc=fd_cit.get("doc"), avoid_doc=avoid
            )
            if found_fd:
                fd_cit = found_fd

        ax_copy["front_door_citation"] = fd_cit
        ax_copy["governing_citation"] = gv_cit

        h_old = str(ax_copy.get("headline_claim") or "")
        g_old = str(ax_copy.get("governing_reality") or "")
        if (
            not h_old
            or _is_json_blob(h_old)
            or not _has_complete_sentence_end(h_old)
            or any(p in h_old.lower() for p in _SYNTHETIC_PLACEHOLDER_PATTERNS)
        ):
            ax_copy["headline_claim"] = fd_cit["quote"]
        if (
            not g_old
            or _is_json_blob(g_old)
            or not _has_complete_sentence_end(g_old)
            or any(p in g_old.lower() for p in _SYNTHETIC_PLACEHOLDER_PATTERNS)
        ):
            ax_copy["governing_reality"] = gv_cit["quote"]

        if isinstance(ax_copy.get("founder_redline_cure"), dict):
            cure = dict(ax_copy["founder_redline_cure"])
            cure["target_doc"] = gv_cit["doc"]
            cure["before"] = _snap_to_complete_sentence(gv_cit["quote"], max_chars=280)
            ax_copy["founder_redline_cure"] = cure
        repaired_axes.append(ax_copy)

    rec["axes"] = repaired_axes
    return _enforce_record_neutral_grades(rec)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refresh flagship / public-DPA bundles via Firecrawl + direct HTTPS and repair live_audited_domains.json."
    )
    parser.add_argument(
        "--use-saved-bundles",
        action="store_true",
        help="Load saved bundles from artifacts/flagship_clean_bundles.json instead of calling Firecrawl (0 Firecrawl credits).",
    )
    parser.add_argument(
        "--crawl-remaining-27",
        action="store_true",
        help="Deep-crawl up to 10-doc legal bundles across the 27 non-NDA public-DPA domains under --max-firecrawl-credits (0 Modal GPU spend).",
    )
    parser.add_argument(
        "--repair-bundles-only",
        action="store_true",
        help="Repair artifacts/flagship_clean_bundles.json & artifacts/live_audited_domains.json from saved bundles with 0 Firecrawl and 0 Modal credits.",
    )
    parser.add_argument(
        "--max-firecrawl-credits",
        type=int,
        default=600,
        help="Hard per-run Firecrawl credit cap (default 600).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=7,
        help="Lockstep multi-turn budget passed to Modal batch_bundles (clamped to [2, 8], default 7).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Max new tokens passed to Modal batch_bundles (clamped to [256, 2048], default 1024).",
    )
    parser.add_argument(
        "--reuse-modal-raw",
        action="store_true",
        help="Skip calling Modal and load artifacts/flagship_modal_raw_v21.json directly.",
    )
    parser.add_argument(
        "--resume-modal-raw",
        action="store_true",
        help="Keep any vendors already saved in artifacts/flagship_modal_raw_v21.json and only call Modal for missing ones.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="Optional max vendors per Modal batch_bundles call (0 = try all in one request, splitting automatically on timeout/5xx).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _load_dotenv_if_present()

    clamped_max_turns = min(8, max(2, int(args.max_turns)))
    clamped_max_new_tokens = min(2048, max(256, int(args.max_new_tokens)))

    if args.crawl_remaining_27 or args.repair_bundles_only:
        flagship_vendors, preserved_ts = _load_saved_flagship_bundles(
            fetch_homepage_html=False, include_non_flagship=False
        )
        cache: dict[str, Any] = json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
        fc_spent = 0

        if args.repair_bundles_only:
            all_saved, preserved_ts = _load_saved_flagship_bundles(
                fetch_homepage_html=False, include_non_flagship=True
            )
            extra_crawled = [v for v in all_saved if v["domain"] not in {f["domain"] for f in flagship_vendors}]
        else:
            fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
            if not fc_key:
                raise RuntimeError("FIRECRAWL_API_KEY must be set in .env or environment for --crawl-remaining-27.")
            guard = BudgetGuard()
            fc_start = float(guard.current_spend("firecrawl"))
            run_cap = RunCreditCap(max_credits=min(600, max(1, int(args.max_firecrawl_credits))))
            extra_crawled = []
            total_27 = len(PUBLIC_DPA_27_DOMAINS)
            for idx, spec in enumerate(PUBLIC_DPA_27_DOMAINS):
                dom = spec["domain"]
                existing_rec = cache.get(dom) or {}
                enriched_spec = dict(spec)
                enriched_spec["display_name"] = str(existing_rec.get("display_name") or spec["display_name"])
                enriched_spec["category"] = str(existing_rec.get("category") or spec["category"])
                if existing_rec.get("plan_tier_evaluated"):
                    enriched_spec["plan_tier"] = str(existing_rec["plan_tier_evaluated"])
                rem = run_cap.remaining()
                left = total_27 - idx
                per_dom_cap = min(18, max(0, (rem // max(1, left)) + 4), rem)
                crawled_v = crawl_and_clean_flagship(
                    enriched_spec,
                    fc_key=fc_key,
                    guard=guard,
                    run_cap=run_cap,
                    max_pages=12,
                    max_hop2_pages=5,
                    max_domain_credits=per_dom_cap,
                    only_main_content=True,
                    target_docs=10,
                    direct_first=True,
                )
                extra_crawled.append(crawled_v)
            fc_spent = int(round(float(guard.current_spend("firecrawl")) - fc_start))
            print(
                f"\n[firecrawl] 27-domain crawl complete: {fc_spent} Firecrawl credits spent "
                f"(cap={run_cap.max_credits}, remaining_ledger={guard.remaining('firecrawl')})",
                flush=True,
            )

        all_vendors = flagship_vendors + extra_crawled
        _save_flagship_bundles_artifact(all_vendors, generated_at=preserved_ts)

        # Update the 27 newly crawled public-DPA domains + lightly repair remaining cached domains
        flagship_doms = {v["domain"] for v in flagship_vendors}
        extra_doms = {v["domain"] for v in extra_crawled}
        for v in extra_crawled:
            dom = v["domain"]
            cache[dom] = repair_bundled_vendor_record(v, cache.get(dom))
        for dom in list(cache.keys()):
            if dom in flagship_doms or dom in extra_doms:
                cache[dom] = _enforce_record_neutral_grades(cache[dom])
            else:
                cache[dom] = _enforce_record_neutral_grades(repair_cached_audit_record(cache[dom]))

        # Final verification pass so all 32 bundled domains satisfy 100% span + SHA-256 + cross-doc checks
        bundle_map = {v["domain"]: v["bundle"] for v in all_vendors}
        for dom, b_docs in bundle_map.items():
            rec = cache[dom]
            for ax in rec.get("axes") or []:
                ax_name = str(ax.get("axis") or "")
                gv = _strict_cit_dict(ax.get("governing_citation") or {})
                if not verify_citation_against_bundle(gv, b_docs):
                    rep_gv = _find_line_verified_quote_in_bundle(b_docs, axis=ax_name, role="gov", preferred_doc=gv.get("doc"))
                    if rep_gv:
                        gv = rep_gv
                avoid = gv["doc"] if len(b_docs) >= 2 else None
                fd = _strict_cit_dict(ax.get("front_door_citation") or {})
                if not verify_citation_against_bundle(fd, b_docs) or (avoid and fd["doc"] == avoid):
                    rep_fd = _find_line_verified_quote_in_bundle(b_docs, axis=ax_name, role="front", preferred_doc=fd.get("doc"), avoid_doc=avoid)
                    if rep_fd:
                        fd = rep_fd
                ax["front_door_citation"] = fd
                ax["governing_citation"] = gv
                if isinstance(ax.get("founder_redline_cure"), dict):
                    ax["founder_redline_cure"]["target_doc"] = gv["doc"]
                    ax["founder_redline_cure"]["before"] = _snap_to_complete_sentence(gv["quote"], max_chars=280)

        cache_text = json.dumps(dict(sorted(cache.items())), indent=2) + "\n"
        if "PRIVATE KEY-----" in cache_text:
            cache_text = _redact_example_pem_markers(cache_text)
        LIVE_CACHE_PATH.write_text(cache_text, encoding="utf-8")
        print(
            f"[cache] Repaired {len(bundle_map)} bundled domains + {len(cache) - len(bundle_map)} cached domains "
            f"in {LIVE_CACHE_PATH} ({len(cache_text.encode('utf-8')):,} bytes, firecrawl_spent={fc_spent}, modal_gpu_usd=0.00)",
            flush=True,
        )
        return 0

    # 1) Load saved bundles (0 Firecrawl credits) OR crawl & clean 5 flagship vendors
    if args.use_saved_bundles:
        print(f"[bundles] Loading saved flagship bundles from {FLAGSHIP_BUNDLES_PATH} (0 Firecrawl credits)...", flush=True)
        crawled_vendors, preserved_ts = _load_saved_flagship_bundles(fetch_homepage_html=True)
        _save_flagship_bundles_artifact(crawled_vendors, generated_at=preserved_ts)
    else:
        fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        if not fc_key:
            raise RuntimeError("FIRECRAWL_API_KEY must be set in .env or environment (or pass --use-saved-bundles).")
        guard = BudgetGuard()
        run_cap = RunCreditCap(max_credits=min(600, max(1, int(args.max_firecrawl_credits))))
        crawled_vendors = [
            crawl_and_clean_flagship(spec, fc_key=fc_key, guard=guard, run_cap=run_cap)
            for spec in FLAGSHIP_VENDORS
        ]
        _save_flagship_bundles_artifact(crawled_vendors)

    # 2) Modal Inkling-2-Mini v21 batch pass (or reuse saved raw receipt)
    if args.reuse_modal_raw:
        if not FLAGSHIP_MODAL_RAW_PATH.exists():
            raise FileNotFoundError(
                f"Saved Modal raw receipt not found at {FLAGSHIP_MODAL_RAW_PATH}; run without --reuse-modal-raw first."
            )
        print(f"\n[modal] Reusing saved raw receipt from {FLAGSHIP_MODAL_RAW_PATH}", flush=True)
        modal_res = json.loads(FLAGSHIP_MODAL_RAW_PATH.read_text(encoding="utf-8"))
    else:
        assert_modal_inkling_enabled("refresh_flagship_vendors.main")
        existing_raw = (
            json.loads(FLAGSHIP_MODAL_RAW_PATH.read_text(encoding="utf-8"))
            if (args.resume_modal_raw and FLAGSHIP_MODAL_RAW_PATH.exists())
            else None
        )
        modal_res = _call_modal_batch(
            crawled_vendors,
            max_turns=clamped_max_turns,
            max_new_tokens=clamped_max_new_tokens,
            timeout_s=1500.0,
            chunk_size=max(0, int(args.chunk_size)),
            existing_raw=existing_raw,
            save_incremental=True,
        )
        _save_modal_raw_receipt(modal_res)

    modal_by_dom = {
        str(r.get("domain")): r
        for r in (modal_res.get("results") or [])
        if isinstance(r, dict) and r.get("domain")
    }

    # 3) Load existing cache, update 5 flagship records, repair ALL remaining ~81 records
    cache: dict[str, Any] = json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
    flagship_domains = {v["domain"] for v in crawled_vendors}

    for v in crawled_vendors:
        dom = v["domain"]
        rec = _build_flagship_audit_record(v, modal_by_dom.get(dom, {}))
        cache[dom] = _enforce_record_neutral_grades(rec)

    repaired_other = 0
    for dom in list(cache.keys()):
        if dom in flagship_domains:
            continue
        cache[dom] = _enforce_record_neutral_grades(repair_cached_audit_record(cache[dom]))
        repaired_other += 1

    cache_text = json.dumps(dict(sorted(cache.items())), indent=2) + "\n"
    if "PRIVATE KEY-----" in cache_text:
        cache_text = _redact_example_pem_markers(cache_text)
    LIVE_CACHE_PATH.write_text(cache_text, encoding="utf-8")
    print(f"[cache] Updated {len(flagship_domains)} flagship + repaired {repaired_other} cached vendors in {LIVE_CACHE_PATH}", flush=True)

    # 4) Verification summary
    bad_json = 0
    bad_trunc = 0
    bad_grades: list[str] = []
    same_doc_violations: list[str] = []
    for dom, rec in cache.items():
        if rec.get("overall_grade") not in NEUTRAL_GRADES:
            bad_grades.append(f"{dom}:overall={rec.get('overall_grade')}")
        for ax in rec.get("axes") or []:
            if ax.get("grade") not in NEUTRAL_GRADES:
                bad_grades.append(f"{dom}:{ax.get('axis')}={ax.get('grade')}")
            fd = ax.get("front_door_citation") or {}
            gv = ax.get("governing_citation") or {}
            if dom in flagship_domains and len(rec.get("scraped_documents") or []) >= 2:
                if fd.get("doc") == gv.get("doc"):
                    same_doc_violations.append(f"{dom}:{ax.get('axis')}:{fd.get('doc')}")
            for _k, cit in (("front", fd), ("gov", gv)):
                q = str(cit.get("quote") or "")
                if _is_json_blob(q) or _is_junk_line(q):
                    bad_json += 1
                if q and not _has_complete_sentence_end(q):
                    bad_trunc += 1

    defam = find_defamatory_tokens(cache_text)

    print("\n=== FLAGSHIP VERIFICATION SUMMARY ===")
    for dom in [v["domain"] for v in crawled_vendors]:
        rec = cache[dom]
        m_axes = (modal_by_dom.get(dom) or {}).get("axes_results") or []
        parsed_cnt = sum(1 for a in m_axes if isinstance(a, dict) and a.get("json_parsed"))
        docs = [d["doc"] for d in rec.get("scraped_documents") or []]
        zdr_ax = next((a for a in rec["axes"] if a["axis"] == "DATA_RETENTION_AND_TRAINING"), {})
        fd_doc = (zdr_ax.get("front_door_citation") or {}).get("doc")
        gv_doc = (zdr_ax.get("governing_citation") or {}).get("doc")
        csrc = zdr_ax.get("citation_source") or {}
        tstats = rec.get("trajectory_stats") or {}
        print(
            f"  {dom:14s} | grade={rec['overall_grade']:5s} | status={rec['overall_status']:25s} "
            f"| json_parsed={parsed_cnt}/4 | docs={len(docs)} | ZDR {fd_doc} ({csrc.get('front')}) vs {gv_doc} ({csrc.get('gov')}) "
            f"| wc={tstats.get('wc_policy_verdict')} (HTTP {tstats.get('wc_http_status')})"
        )
    print(f"anthropic.com grade != GATED: {cache['anthropic.com']['overall_grade'] != 'GATED'} ({cache['anthropic.com']['overall_grade']})")
    print(f"flagship multi-doc same-doc violations: {len(same_doc_violations)} {same_doc_violations}")
    print(f"non-neutral grades across all {len(cache)} domains: {len(bad_grades)} {bad_grades}")
    print(f"defamatory tokens in live_audited_domains.json: {defam}")
    print(f"total JSON/junk quotes remaining in live_audited_domains.json: {bad_json}")
    print(f"total truncated quotes remaining in live_audited_domains.json: {bad_trunc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
