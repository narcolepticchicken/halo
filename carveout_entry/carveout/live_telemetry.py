"""Live technical telemetry probes for Litil Clause Check / CARVEOUT.

Provides three read-only, non-hacking verification instruments ($0 GPU):
  1. OpenRouter ZDR Route Inspector: live `/api/v1/endpoints/zdr` and
     `/api/v1/models/<slug>/endpoints` audit separating strict ZDR from
     `safety_retention=true`, `supports_implicit_caching=true`, quantization,
     and tool-support routing drift, enriched with Dec 9 empirical KV-cache
     and routing receipts.
  2. Passive Public-Surface X-Ray: SSRF-safe read-only inspection of live
     HTTP `Content-Security-Policy` external hosts, DNS `TXT` vendor records
     (via Cloudflare DNS-over-HTTPS so zero external binaries are required),
     `/llms.txt`, and `/.well-known/agent.json`.
  3. Live White Circle Runtime Verification: calls `POST /api/events`
     (`2026-06-01`) against the provisioned non-defamation, span-grounding,
     and output-integrity policies and returns the real `internal_event_id`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path("/app/artifacts") if Path("/app/artifacts").exists() else (ROOT / "artifacts")
PILOT_RECEIPT_PATH = ARTIFACTS_DIR / "pilot_zdr_alignment_20261209.json"

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
WHITECIRCLE_EVENTS_URL = "https://us.whitecircle.com/api/events"
WHITECIRCLE_API_VERSION = "2026-06-01"
DEFAULT_WC_ENV_ID = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")

DEFAULT_ZDR_MODELS: list[str] = [
    "google/gemma-4-26b-a4b-it",
    "openai/gpt-oss-120b",
    "openai/gpt-5-mini",
    "anthropic/claude-sonnet-4.6",
    "meta-llama/llama-3.3-70b-instruct",
    "deepseek/deepseek-v3.2",
]

KNOWN_TXT_VENDORS: tuple[str, ...] = (
    "posthog",
    "datadog",
    "segment",
    "vanta",
    "drata",
    "hubspot",
    "openai",
    "anthropic",
    "stripe",
    "atlassian",
    "google-site-verification",
    "slack",
    "mixpanel",
    "amplitude",
    "sentry",
    "cloudflare",
    "docusign",
    "intercom",
    "zendesk",
    "notion",
    "linear",
    "figma",
    "cursor",
    "vercel",
    "supabase",
    "aws",
    "ms=",
    "apple-domain-verification",
)

_DOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$")
_MODEL_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+$")

_CACHE_LOCK = threading.Lock()
_ZDR_CATALOG_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_MODEL_ENDPOINTS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SURFACE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_AGENT_SURFACE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_PILOT_CACHE: dict[str, Any] | None = None

AI_TRAINING_CRAWLERS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("GPTBot", "OpenAI", ("gptbot",)),
    ("ClaudeBot", "Anthropic", ("claudebot", "anthropic-ai", "claude-web")),
    ("Google-Extended", "Google", ("google-extended",)),
    ("CCBot", "Common Crawl", ("ccbot",)),
    ("Bytespider", "ByteDance", ("bytespider",)),
)

AGENT_DISCOVERY_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("/llms.txt", "text", "Plain-text docs index for LLMs and coding agents"),
    ("/.well-known/mcp.json", "json", "Model Context Protocol server discovery manifest"),
    ("/.well-known/ai-plugin.json", "json", "Tool and plugin manifest for agent clients"),
    ("/.well-known/openapi.json", "json", "Well-known OpenAPI machine schema"),
    ("/openapi.json", "json", "Root OpenAPI machine schema"),
)

_SERVICE_CATALOG: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("stripe.com", "stripe"), "Stripe", "Payments"),
    (("braintreegateway.com", "braintree-api.com", "paypal.com", "adyen.com", "paddle.com"), "Payment Gateway", "Payments"),
    (("google-analytics.com", "analytics.google.com", "ssl.google-analytics.com"), "Google Analytics", "Analytics / Ad Pixels"),
    (("googletagmanager.com",), "Google Tag Manager", "Analytics / Ad Pixels"),
    (("doubleclick.net", "googleadservices.com", "googlesyndication.com"), "Google Ads", "Analytics / Ad Pixels"),
    (("segment.io", "segment.com", "segment"), "Segment", "Analytics / Ad Pixels"),
    (("posthog.com", "posthog"), "PostHog", "Analytics / Ad Pixels"),
    (("mixpanel.com", "mixpanel"), "Mixpanel", "Analytics / Ad Pixels"),
    (("amplitude.com", "amplitude"), "Amplitude", "Analytics / Ad Pixels"),
    (("hubspot.com", "hs-analytics.net", "hs-scripts.com", "hubspot"), "HubSpot", "Analytics / Ad Pixels"),
    (("linkedin.com", "licdn.com"), "LinkedIn Pixel", "Analytics / Ad Pixels"),
    (("tiktok.com",), "TikTok Pixel", "Analytics / Ad Pixels"),
    (("reddit.com", "redditstatic.com"), "Reddit Pixel", "Analytics / Ad Pixels"),
    (("twitter.com", "ads-twitter.com", "t.co"), "X / Twitter Embeds", "Analytics / Ad Pixels"),
    (("facebook.net", "facebook.com", "fbevents"), "Meta Pixel", "Analytics / Ad Pixels"),
    (("fullstory.com", "hotjar.com", "clarity.ms"), "Session Replay", "Analytics / Ad Pixels"),
    (("intercom.io", "intercomcdn.com", "intercom"), "Intercom", "Support Widget"),
    (("zendesk.com", "zdassets.com", "zendesk"), "Zendesk", "Support Widget"),
    (("crisp.chat", "helpscout.net", "frontapp.com", "plain.com"), "Customer Support Chat", "Support Widget"),
    (("calendly.com",), "Calendly", "Support Widget"),
    (("datadoghq.com", "datadog"), "Datadog", "Security & Observability"),
    (("sentry.io", "sentry"), "Sentry", "Security & Observability"),
    (("clerk.com", "clerk.accounts.dev"), "Clerk Auth", "Security & Observability"),
    (("workos.com",), "WorkOS", "Security & Observability"),
    (("auth0.com", "okta.com"), "Auth0 / Okta", "Security & Observability"),
    (("vanta.com", "vanta"), "Vanta Trust", "Security & Observability"),
    (("drata.com", "drata"), "Drata Trust", "Security & Observability"),
    (("bugcrowd.com", "bugcrowdusercontent.com", "hackerone.com"), "Bug Bounty", "Security & Observability"),
    (("cloudflare.com", "challenges.cloudflare.com", "cloudflareinsights.com", "cloudflare"), "Cloudflare", "Cloud / CDN"),
    (("amazonaws.com", "cloudfront.net", "aws"), "AWS / CloudFront", "Cloud / CDN"),
    (("googleapis.com", "gstatic.com", "googleusercontent.com"), "Google Cloud / Fonts", "Cloud / CDN"),
    (("vercel.com", "vercel-insights.com", "vercel.live", "vercel"), "Vercel", "Cloud / CDN"),
    (("supabase.co", "supabase.com", "supabase"), "Supabase", "Cloud / CDN"),
    (("fastly.net", "jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "modal-cdn.com"), "Edge Asset CDN", "Cloud / CDN"),
)


def _load_pilot_receipt() -> dict[str, Any]:
    global _PILOT_CACHE
    if _PILOT_CACHE is not None:
        return _PILOT_CACHE
    try:
        if PILOT_RECEIPT_PATH.exists():
            _PILOT_CACHE = json.loads(PILOT_RECEIPT_PATH.read_text(encoding="utf-8"))
            return _PILOT_CACHE
    except Exception:
        pass
    _PILOT_CACHE = {}
    return _PILOT_CACHE


def normalize_public_domain(raw: str) -> str:
    """Validate and normalize a public hostname, rejecting IPs and local/private targets."""
    val = str(raw or "").strip().lower()
    if not val:
        raise ValueError("Domain is required.")
    if "://" in val:
        parsed = urllib.parse.urlparse(val)
        val = (parsed.hostname or "").lower()
    else:
        val = val.split("/")[0].split(":")[0].strip()
    if val.startswith("www.") and val.count(".") >= 2:
        val = val[4:]
    if not val or len(val) > 253 or not _DOMAIN_RE.match(val):
        raise ValueError(f"Invalid public domain: {raw!r}")
    if val in {"localhost"} or val.endswith((".local", ".internal", ".localhost", ".lan", ".home")):
        raise ValueError(f"Private or local domain blocked: {val!r}")
    try:
        ipaddress.ip_address(val)
        raise ValueError("Direct IP addresses are not permitted.")
    except ValueError as ex:
        if "Direct IP" in str(ex):
            raise
    return val


def _assert_public_dns_resolution(domain: str) -> None:
    """Prevent SSRF by confirming all resolved A/AAAA addresses are globally routable."""
    try:
        infos = socket.getaddrinfo(domain, 443, proto=socket.IPPROTO_TCP)
    except Exception as ex:
        raise ValueError(f"Could not resolve public DNS for {domain}: {ex}") from ex
    if not infos:
        raise ValueError(f"No DNS records found for {domain}")
    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ValueError(f"Refusing non-public IP {ip_str} for {domain}")


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 12.0) -> tuple[int, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CarveoutPassiveTelemetry/1.0",
            "Accept": "application/json",
            **(headers or {}),
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read(2_000_000).decode("utf-8", errors="replace")
            return status, json.loads(raw)
    except urllib.error.HTTPError as he:
        return int(he.code), None
    except Exception:
        return 0, None


def _http_get_headers_and_body(url: str, timeout: float = 10.0, max_bytes: int = 200_000) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; CarveoutPassiveTelemetry/1.0)"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read(max_bytes)
            return status, hdrs, body
    except urllib.error.HTTPError as he:
        hdrs = {k.lower(): v for k, v in (he.headers.items() if he.headers else [])}
        return int(he.code), hdrs, b""
    except Exception:
        return 0, {}, b""


# ---------------------------------------------------------------------------
# 1. OpenRouter ZDR Route Inspector
# ---------------------------------------------------------------------------
def _fetch_zdr_catalog(force_live: bool = False) -> tuple[list[dict[str, Any]], str]:
    now = time.time()
    with _CACHE_LOCK:
        if not force_live and _ZDR_CATALOG_CACHE["data"] is not None and (now - _ZDR_CATALOG_CACHE["ts"]) < 600.0:
            return _ZDR_CATALOG_CACHE["data"], "cached_live_10m"

    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    hdrs = {"Authorization": f"Bearer {or_key}"} if or_key else {}
    status, data = _http_get_json(f"{OPENROUTER_BASE}/endpoints/zdr", headers=hdrs, timeout=15.0)
    if status == 200 and isinstance(data, dict) and isinstance(data.get("data"), list):
        eps = data["data"]
        with _CACHE_LOCK:
            _ZDR_CATALOG_CACHE["ts"] = now
            _ZDR_CATALOG_CACHE["data"] = eps
        return eps, "live_openrouter_api"

    return [], "fallback_snapshot"


def _fmt_price_per_m(raw_price: Any) -> float | None:
    if raw_price is None or raw_price == "":
        return None
    try:
        val = float(raw_price)
        if val < 0:
            return None
        return round(val * 1_000_000.0, 4)
    except Exception:
        return None


def inspect_openrouter_zdr_model(model_slug: str = "google/gemma-4-26b-a4b-it", force_live: bool = False) -> dict[str, Any]:
    """Inspect live OpenRouter ZDR vs safety_retention vs implicit_caching telemetry for any model."""
    slug = str(model_slug or "google/gemma-4-26b-a4b-it").strip()
    if not _MODEL_SLUG_RE.match(slug):
        raise ValueError(f"Invalid OpenRouter model slug: {slug!r} (expected format 'author/model')")

    pilot = _load_pilot_receipt()
    pilot_census = (pilot.get("summary") or {}).get("probe_0_catalog_census") or {}

    zdr_eps, catalog_source = _fetch_zdr_catalog(force_live=force_live)
    zdr_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if zdr_eps:
        for e in zdr_eps:
            zdr_by_key[(str(e.get("model_id")), str(e.get("tag")))] = e
        catalog_summary = {
            "total_zdr_endpoints": len(zdr_eps),
            "safety_retention_true_count": sum(1 for e in zdr_eps if e.get("safety_retention") is True),
            "safety_retention_false_count": sum(1 for e in zdr_eps if e.get("safety_retention") is False),
            "safety_retention_providers": dict(
                Counter(str(e.get("provider_name")) for e in zdr_eps if e.get("safety_retention") is True)
            ),
            "implicit_caching_true_count": sum(1 for e in zdr_eps if e.get("supports_implicit_caching") is True),
            "implicit_caching_false_count": sum(1 for e in zdr_eps if e.get("supports_implicit_caching") is False),
            "source": catalog_source,
        }
    else:
        catalog_summary = {
            "total_zdr_endpoints": pilot_census.get("total_zdr_endpoints", 1030),
            "safety_retention_true_count": pilot_census.get("safety_retention_true_count", 163),
            "safety_retention_false_count": pilot_census.get("safety_retention_false_count", 867),
            "safety_retention_providers": pilot_census.get("safety_retention_providers", {"OpenAI": 103, "Google": 56, "Azure": 4}),
            "implicit_caching_true_count": pilot_census.get("implicit_caching_true_count", 610),
            "implicit_caching_false_count": pilot_census.get("implicit_caching_false_count", 420),
            "source": "dec09_verified_snapshot",
        }

    # Fetch model endpoints (cached 5m)
    now = time.time()
    raw_endpoints: list[dict[str, Any]] | None = None
    ep_source = "cached_live_5m"
    with _CACHE_LOCK:
        cached = _MODEL_ENDPOINTS_CACHE.get(slug)
        if not force_live and cached and (now - cached[0]) < 300.0:
            raw_endpoints = cached[1]["endpoints"]
            ep_source = cached[1]["source"]

    if raw_endpoints is None:
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        hdrs = {"Authorization": f"Bearer {or_key}"} if or_key else {}
        st, payload = _http_get_json(f"{OPENROUTER_BASE}/models/{slug}/endpoints", headers=hdrs, timeout=15.0)
        if st == 200 and isinstance(payload, dict) and isinstance((payload.get("data") or {}).get("endpoints"), list):
            raw_endpoints = payload["data"]["endpoints"]
            ep_source = "live_openrouter_api"
            with _CACHE_LOCK:
                _MODEL_ENDPOINTS_CACHE[slug] = (now, {"endpoints": raw_endpoints, "source": ep_source})
        else:
            # Fallback to verified pilot target_matrix if available
            fallback = [r for r in (pilot.get("target_matrix") or []) if r.get("model") == slug]
            if not fallback:
                raise ValueError(f"OpenRouter returned HTTP {st or 'network error'} for model {slug!r}")
            raw_endpoints = [
                {
                    "provider_name": r.get("provider_name"),
                    "tag": r.get("tag"),
                    "quantization": r.get("quantization"),
                    "supports_implicit_caching": r.get("advertised_implicit_caching"),
                    "supported_parameters": (["tools"] if r.get("advertised_tools") else [])
                    + (["response_format"] if r.get("advertised_json_mode") else []),
                    "pricing": {
                        "prompt": r.get("advertised_prompt_price"),
                        "input_cache_read": r.get("advertised_cache_read_price"),
                    },
                    "_fallback_zdr": r.get("advertised_zdr"),
                    "_fallback_sr": r.get("advertised_safety_retention"),
                }
                for r in fallback
            ]
            ep_source = "dec09_verified_snapshot"

    # Join KV-cache empirical receipts for this model if present
    kv_by_tag: dict[str, dict[str, Any]] = {}
    for row in pilot.get("raw_probe_2_kv_cache") or []:
        if row.get("model") == slug:
            kv_by_tag[str(row.get("tag"))] = {
                "cached_tokens_20s": (row.get("warm_20s") or {}).get("cached_tokens"),
                "cached_tokens_85s": (row.get("warm_85s") or {}).get("cached_tokens"),
                "prompt_tokens": (row.get("warm_20s") or {}).get("prompt_tokens"),
                "cache_hit_pct_85s": row.get("cache_hit_pct_85s"),
                "zdr_kv_persists_65s": bool(row.get("flag_zdr_kv_persists_65s")),
            }

    routing_receipts = [
        {
            "case": c.get("case"),
            "requested_provider_opts": c.get("requested_provider_opts"),
            "sent_tools": c.get("sent_tools"),
            "http_status": c.get("http_status"),
            "returned_provider": c.get("returned_provider"),
            "matched_zdr": c.get("matched_zdr"),
            "matched_safety_retention": c.get("matched_safety_retention"),
        }
        for c in (pilot.get("raw_probe_1_routing") or [])
        if c.get("model") == slug
    ]

    endpoints_out: list[dict[str, Any]] = []
    for e in raw_endpoints:
        tag = str(e.get("tag") or "")
        z = zdr_by_key.get((slug, tag))
        if "_fallback_zdr" in e:
            in_zdr = bool(e["_fallback_zdr"])
            sr = e["_fallback_sr"]
        else:
            in_zdr = z is not None
            sr = z.get("safety_retention") if z is not None else None
        params = e.get("supported_parameters") or []
        pricing = e.get("pricing") or {}
        if not in_zdr:
            tier = "Non-ZDR"
        elif sr is True:
            tier = "ZDR + Safety Retention"
        elif sr is False:
            tier = "Strict ZDR"
        else:
            tier = "ZDR (Abuse Retention Unknown)"
        endpoints_out.append({
            "provider_name": str(e.get("provider_name") or tag.split("/")[0]),
            "tag": tag,
            "tier": tier,
            "zdr": in_zdr,
            "safety_retention": sr,
            "supports_implicit_caching": bool(e.get("supports_implicit_caching", False)),
            "quantization": str(e.get("quantization") or "unknown"),
            "supports_tools": "tools" in params,
            "supports_json_mode": "response_format" in params,
            "prompt_usd_per_m": _fmt_price_per_m(pricing.get("prompt")),
            "cache_read_usd_per_m": _fmt_price_per_m(pricing.get("input_cache_read")),
            "empirical_kv_receipt": kv_by_tag.get(tag),
        })

    strict_zdr = [x for x in endpoints_out if x["tier"] == "Strict ZDR" and x["safety_retention"] is False]
    sr_zdr = [x for x in endpoints_out if x["tier"] == "ZDR + Safety Retention"]
    unknown_sr_zdr = [x for x in endpoints_out if x["tier"] == "ZDR (Abuse Retention Unknown)"]
    non_zdr = [x for x in endpoints_out if x["tier"] == "Non-ZDR"]
    cached_zdr = [x for x in endpoints_out if x["zdr"] and x["supports_implicit_caching"]]
    notools_zdr = [x for x in endpoints_out if x["zdr"] and not x["supports_tools"]]

    advisories: list[dict[str, str]] = []
    if sr_zdr:
        n_sr = len(sr_zdr)
        sr_tags = ", ".join(x["tag"] for x in sr_zdr[:4])
        noun = "endpoint" if n_sr == 1 else "endpoints"
        verb = "sets" if n_sr == 1 else "set"
        advisories.append({
            "severity": "warn",
            "code": "ZDR_INCLUDES_SAFETY_RETENTION",
            "title": "Safety-retention endpoints inside ZDR",
            "detail": (
                f"{n_sr} ZDR-listed {noun} ({sr_tags}) {verb} safety_retention=true. "
                "Using provider.zdr=true alone can still route traffic to hosts that retain data for abuse monitoring. "
                "Pin compliant provider tags and set allow_fallbacks=false."
            ),
        })
    if cached_zdr:
        n_c = len(cached_zdr)
        total_z = len(strict_zdr) + len(sr_zdr)
        noun_c = "endpoint uses" if n_c == 1 else "endpoints use"
        advisories.append({
            "severity": "info",
            "code": "ZDR_IMPLICIT_KV_CACHING",
            "title": "Implicit prompt caching enabled",
            "detail": (
                f"{n_c} of {total_z} ZDR {noun_c} implicit prompt caching. "
                "Prompts do not hit disk, but KV cache prefixes can persist in GPU or host RAM beyond 60s."
            ),
        })
    if notools_zdr:
        n_nt = len(notools_zdr)
        noun_nt = "endpoint lacks" if n_nt == 1 else "endpoints lack"
        advisories.append({
            "severity": "info",
            "code": "ZDR_TOOL_CAPABILITY_SPLIT",
            "title": "Tool-calling gaps across ZDR hosts",
            "detail": (
                f"{n_nt} ZDR {noun_nt} tool support. Pair zdr=true with allow_fallbacks=false "
                "so tool calls fail closed instead of routing to non-ZDR fallbacks."
            ),
        })
    if not strict_zdr and not sr_zdr:
        advisories.append({
            "severity": "warn",
            "code": "NO_ZDR_ENDPOINTS",
            "title": "No ZDR endpoints listed",
            "detail": "No ZDR-eligible endpoints are listed for this model slug.",
        })

    recommended_strict_tags = [x["tag"] for x in strict_zdr if x["supports_tools"]][:4] or [x["tag"] for x in strict_zdr][:4]
    strict_config: dict[str, Any] | None = (
        {
            "zdr": True,
            "data_collection": "deny",
            "allow_fallbacks": False,
            "only": recommended_strict_tags,
        }
        if recommended_strict_tags
        else None
    )

    return {
        "model": slug,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": ep_source,
        "preset_models": DEFAULT_ZDR_MODELS,
        "catalog_summary": catalog_summary,
        "counts": {
            "total_endpoints": len(endpoints_out),
            "strict_zdr": len(strict_zdr),
            "zdr_safety_retention": len(sr_zdr),
            "zdr_unknown_abuse_retention": len(unknown_sr_zdr),
            "non_zdr": len(non_zdr),
            "zdr_implicit_caching": len(cached_zdr),
        },
        "strict_zdr_available": bool(recommended_strict_tags),
        "recommended_provider_config": strict_config,
        "advisories": advisories,
        "endpoints": endpoints_out,
        "empirical_routing_receipts": routing_receipts,
    }


def _resolve_verified_public_ip(domain: str, port: int = 443) -> str:
    """Resolve `domain` and verify EVERY A/AAAA record is globally routable, failing closed on DNS errors."""
    try:
        infos = socket.getaddrinfo(domain, port, proto=socket.IPPROTO_TCP)
    except OSError as ex:
        raise ValueError(f"Could not resolve public DNS for {domain}: {ex}") from ex
    if not infos:
        raise ValueError(f"No DNS records found for {domain}")
    chosen_ip: str | None = None
    for info in infos:
        ip_str = str(info[4][0])
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ValueError(f"Refusing non-public IP {ip_str} for {domain}")
        if chosen_ip is None:
            chosen_ip = ip_str
    assert chosen_ip is not None
    return chosen_ip


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only to verified public HTTPS domains (re-validating hostname & public DNS at every hop)."""

    MAX_REDIRECTS = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        hop_count = int(getattr(req, "_safe_redirect_hops", 0)) + 1
        if hop_count > self.MAX_REDIRECTS:
            raise urllib.error.URLError("Exceeded maximum safe redirect hops.")
        base_url = getattr(req, "full_url", "") or ""
        resolved_target = urllib.parse.urljoin(base_url, str(newurl or ""))
        parsed = urllib.parse.urlparse(resolved_target)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Blocked non-HTTPS redirect target: {resolved_target!r}")
        try:
            target_host = normalize_public_domain(parsed.hostname or "")
            _assert_public_dns_resolution(target_host)
        except ValueError as val_err:
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {val_err}") from val_err
        next_req = super().redirect_request(req, fp, code, msg, headers, resolved_target)
        if next_req is not None:
            setattr(next_req, "_safe_redirect_hops", hop_count)
        return next_req


def _http_get_headers_and_body_safe(
    url: str,
    *,
    timeout: float = 3.5,
    max_bytes: int = 120_000,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.parse.urlparse(str(url or ""))
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS public surface probes are allowed: {url!r}")
    host_clean = normalize_public_domain(parsed.hostname or "")
    _assert_public_dns_resolution(host_clean)

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; LitilClauseCheckSurface/1.0)"},
        method="GET",
    )
    opener = urllib.request.build_opener(_SafeHttpsRedirectHandler)
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read(max_bytes)
            return status, hdrs, body
    except urllib.error.HTTPError as he:
        hdrs = {k.lower(): v for k, v in (he.headers.items() if he.headers else [])}
        return int(he.code), hdrs, b""
    except Exception:
        return 0, {}, b""


def parse_robots_ai_crawler_rules(robots_txt: str, http_status: int = 200) -> dict[str, Any]:
    """Parse `robots.txt` User-agent groups and evaluate rules for 5 major AI training crawlers."""
    if http_status == 0 or http_status >= 500 or http_status in {401, 403, 429}:
        fetch_state = "unreachable" if (http_status == 0 or http_status >= 500) else "access_restricted"
        reason_lbl = (
            "robots.txt unreachable (connection or upstream timeout)"
            if http_status == 0
            else f"robots.txt not readable (HTTP {http_status})"
        )
        crawlers_unknown = [
            {
                "crawler": name,
                "operator": operator,
                "status": "unreachable",
                "matched_agent": "none",
                "rule_summary": reason_lbl,
            }
            for name, operator, _ in AI_TRAINING_CRAWLERS
        ]
        return {
            "robots_found": False,
            "robots_fetch_state": fetch_state,
            "http_status": http_status,
            "blocked_count": 0,
            "partial_count": 0,
            "allowed_count": 0,
            "unreachable_count": len(crawlers_unknown),
            "total_crawlers_checked": len(crawlers_unknown),
            "blocks_any_ai_crawler": False,
            "blocks_all_five": False,
            "crawlers": crawlers_unknown,
        }

    if http_status != 200 or not (robots_txt or "").strip():
        fetch_state = "empty_published" if http_status == 200 else "none_published"
        rule_lbl = (
            "Empty robots.txt published (HTTP 200)"
            if http_status == 200
            else f"No robots.txt published (HTTP {http_status})"
        )
        crawlers_default = [
            {
                "crawler": name,
                "operator": operator,
                "status": "allowed",
                "matched_agent": "none",
                "rule_summary": rule_lbl,
            }
            for name, operator, _ in AI_TRAINING_CRAWLERS
        ]
        return {
            "robots_found": False,
            "robots_fetch_state": fetch_state,
            "http_status": http_status,
            "blocked_count": 0,
            "partial_count": 0,
            "allowed_count": len(crawlers_default),
            "unreachable_count": 0,
            "total_crawlers_checked": len(crawlers_default),
            "blocks_any_ai_crawler": False,
            "blocks_all_five": False,
            "crawlers": crawlers_default,
        }

    # Parse into `agent_lower -> {"allow": [...], "disallow": [...]}`
    rules_by_agent: dict[str, dict[str, list[str]]] = {}
    current_agents: list[str] = []
    saw_rule_in_group = False

    for raw_line in robots_txt.splitlines()[:2500]:
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            if not line and saw_rule_in_group:
                current_agents = []
                saw_rule_in_group = False
            continue
        key, val = line.split(":", 1)
        k_low = key.strip().lower()
        v_clean = val.strip()
        if k_low == "user-agent":
            if saw_rule_in_group:
                current_agents = []
                saw_rule_in_group = False
            ag = v_clean.lower()
            if ag:
                current_agents.append(ag)
                rules_by_agent.setdefault(ag, {"allow": [], "disallow": []})
        elif k_low in {"allow", "disallow"} and current_agents:
            saw_rule_in_group = True
            for ag in current_agents:
                bucket = rules_by_agent.setdefault(ag, {"allow": [], "disallow": []})
                bucket[k_low].append(v_clean)

    def _classify_agent_rules(rule_set: dict[str, list[str]]) -> tuple[str, str]:
        disallows = [d for d in rule_set.get("disallow", []) if d]
        allows = [a for a in rule_set.get("allow", []) if a]
        if not disallows:
            return "allowed", "Explicitly allowed"
        root_disallowed = any(d.strip() in {"/", "/*"} for d in disallows)
        root_allowed = any(a.strip() in {"/", "/*"} for a in allows)
        if root_disallowed and not root_allowed:
            if allows:
                return "partial", f"Blocks site root except {allows[0][:32]}"
            return "blocked", "Disallow: / (blocks full site crawl)"
        return "partial", f"Restricts {disallows[0][:32]}"

    wildcard_rules = rules_by_agent.get("*")
    crawlers_out: list[dict[str, Any]] = []
    blocked_n = 0
    partial_n = 0
    allowed_n = 0

    for display_name, operator, aliases in AI_TRAINING_CRAWLERS:
        matched_ag = None
        for alias in aliases:
            if alias in rules_by_agent:
                matched_ag = alias
                break
        if matched_ag is not None:
            st, summary = _classify_agent_rules(rules_by_agent[matched_ag])
            matched_label = display_name
        elif wildcard_rules is not None:
            st, summary = _classify_agent_rules(wildcard_rules)
            matched_label = "*"
            if st == "allowed":
                summary = "Allowed under default * rules"
        else:
            st = "allowed"
            matched_label = "none"
            summary = "No restriction listed in robots.txt"

        if st == "blocked":
            blocked_n += 1
        elif st == "partial":
            partial_n += 1
        else:
            allowed_n += 1

        crawlers_out.append(
            {
                "crawler": display_name,
                "operator": operator,
                "status": st,
                "matched_agent": matched_label,
                "rule_summary": summary,
            }
        )

    return {
        "robots_found": True,
        "robots_fetch_state": "parsed",
        "http_status": http_status,
        "blocked_count": blocked_n,
        "partial_count": partial_n,
        "allowed_count": allowed_n,
        "unreachable_count": 0,
        "total_crawlers_checked": len(crawlers_out),
        "blocks_any_ai_crawler": (blocked_n + partial_n) > 0,
        "blocks_all_five": blocked_n == len(crawlers_out),
        "crawlers": crawlers_out,
    }


_DNS_DOMAIN_VERIFICATION_ONLY_TOKENS: frozenset[str] = frozenset(
    {
        "google-site-verification",
        "apple-domain-verification",
        "ms=",
        "atlassian",
        "figma",
        "notion",
        "linear",
        "cursor",
        "docusign",
        "slack",
        "miro",
        "canva",
        "zoom",
        "openai",
        "anthropic",
    }
)

_FIRST_PARTY_SIBLING_HOSTS: dict[str, tuple[str, ...]] = {
    "anthropic.com": ("claude.com", "claude.ai", "anthropic.com"),
    "claude.ai": ("claude.com", "claude.ai", "anthropic.com"),
    "openai.com": ("chatgpt.com", "oaistatic.com", "oaiusercontent.com", "openai.com"),
    "stripe.com": ("stripe.network", "stripecdn.com", "stripe.com"),
    "cursor.com": ("cursor.sh", "anysphere.inc", "cursor.com"),
    "openrouter.ai": ("openrouter.ai",),
    "supabase.com": ("supabase.co", "supabase.in", "supabase.com"),
}


def _is_first_party_or_sibling_host(host_low: str, fp: str) -> bool:
    if not host_low or not fp:
        return False
    if host_low == fp or host_low.endswith("." + fp):
        return True
    for sib in _FIRST_PARTY_SIBLING_HOSTS.get(fp, ()):
        if host_low == sib or host_low.endswith("." + sib):
            return True
    return False


def categorize_external_hosts_and_vendors(
    dns_txt_vendors: list[str],
    csp_hosts: list[str],
    first_party_domain: str = "",
) -> dict[str, Any]:
    """Translate raw DNS TXT tokens and CSP hostnames into plain buyer categories, separating DNS ownership tokens & sibling domains."""
    fp = (first_party_domain or "").strip().lower()
    seen_services: dict[str, dict[str, Any]] = {}
    dns_verification_tokens: list[str] = []
    first_party_hosts: list[str] = []

    def _record_match(service_name: str, category: str, evidence: str) -> None:
        entry = seen_services.get(service_name)
        if entry is None:
            seen_services[service_name] = {
                "service": service_name,
                "category": category,
                "sources": [evidence],
            }
        elif evidence not in entry["sources"] and len(entry["sources"]) < 4:
            entry["sources"].append(evidence)

    for tok in dns_txt_vendors or []:
        t_low = str(tok or "").strip().lower()
        if not t_low:
            continue
        if t_low in _DNS_DOMAIN_VERIFICATION_ONLY_TOKENS:
            if t_low not in {"google-site-verification", "apple-domain-verification", "ms="} and t_low not in dns_verification_tokens:
                dns_verification_tokens.append(t_low)
            continue
        if fp and (t_low == fp.split(".")[0]):
            continue
        for needles, svc_name, cat in _SERVICE_CATALOG:
            if any(t_low == n or n.startswith(t_low + ".") for n in needles):
                _record_match(svc_name, cat, f"DNS:{t_low}")
                break

    for raw_host in csp_hosts or []:
        h_low = str(raw_host or "").strip().lower().lstrip("*.")
        if not h_low:
            continue
        if _is_first_party_or_sibling_host(h_low, fp):
            if h_low not in first_party_hosts:
                first_party_hosts.append(h_low)
            continue
        matched = False
        for needles, svc_name, cat in _SERVICE_CATALOG:
            if any(h_low == n or h_low.endswith("." + n) for n in needles):
                _record_match(svc_name, cat, h_low)
                matched = True
                break
        if not matched and "." in h_low:
            parts = h_low.split(".")
            etld1 = ".".join(parts[-2:]) if len(parts) >= 2 else h_low
            _record_match(etld1, "Other External Host", h_low)

    category_order = (
        "Payments",
        "Analytics / Ad Pixels",
        "Support Widget",
        "Security & Observability",
        "Cloud / CDN",
        "Other External Host",
    )
    by_category: list[dict[str, Any]] = []
    for cat in category_order:
        items = sorted(
            (v for v in seen_services.values() if v["category"] == cat),
            key=lambda x: x["service"].lower(),
        )
        if items:
            by_category.append(
                {
                    "category": cat,
                    "count": len(items),
                    "services": items,
                }
            )

    ad_count = sum(1 for v in seen_services.values() if v["category"] == "Analytics / Ad Pixels")
    return {
        "total_services_detected": len(seen_services),
        "analytics_or_ad_count": ad_count,
        "categories": by_category,
        "flat_services": sorted(seen_services.values(), key=lambda x: (x["category"], x["service"])),
        "dns_verification_tokens": sorted(dns_verification_tokens),
        "first_party_sibling_hosts": sorted(first_party_hosts),
    }


def compute_crawler_vs_contract_asymmetry(
    domain: str,
    robots_info: dict[str, Any],
    vendor_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare how the vendor blocks AI training crawlers on its site vs. whether its contract trains on customer data."""
    display_name = str((vendor_audit or {}).get("display_name") or domain)
    crawlers_list = list(robots_info.get("crawlers") or [])
    full_blocked_names = [c["crawler"] for c in crawlers_list if c.get("status") == "blocked"]
    partial_names = [c["crawler"] for c in crawlers_list if c.get("status") == "partial"]
    partial_rules = sorted({str(c.get("rule_summary") or "").strip() for c in crawlers_list if c.get("status") == "partial" and c.get("rule_summary")})
    fetch_state = str(robots_info.get("robots_fetch_state") or ("parsed" if robots_info.get("robots_found") else "none_published"))

    full_n = len(full_blocked_names)
    part_n = len(partial_names)
    blocked_names = full_blocked_names + partial_names
    blocked_n = len(blocked_names)
    total_n = int(robots_info.get("total_crawlers_checked") or 5)

    if fetch_state in {"unreachable", "access_restricted"}:
        site_posture_str = f"robots.txt {fetch_state.replace('_', ' ')} (HTTP {robots_info.get('http_status', 0)})"
    elif fetch_state == "none_published":
        site_posture_str = "No robots.txt published (HTTP 404)"
    elif full_n > 0 and part_n == 0:
        site_posture_str = f"Blocks {full_n}/{total_n} AI crawlers site-wide"
    elif full_n == 0 and part_n > 0:
        scope_hint = f" ({partial_rules[0]})" if len(partial_rules) == 1 else ""
        site_posture_str = f"Partial path rules for {part_n}/{total_n} AI crawlers{scope_hint}; 0 blocked site-wide"
    elif full_n > 0 and part_n > 0:
        site_posture_str = f"Blocks {full_n}/{total_n} site-wide, partial path rules for {part_n}/{total_n}"
    else:
        site_posture_str = f"0/{total_n} AI crawlers blocked in robots.txt"

    def _describe_crawler_scope() -> str:
        if fetch_state in {"unreachable", "access_restricted"}:
            return f"returned HTTP {robots_info.get('http_status', 0)} when fetching robots.txt (crawler rules unverified)"
        if fetch_state == "none_published":
            return "publishes no robots.txt file (HTTP 404)"
        if full_n > 0 and part_n == 0:
            return f"blocks {', '.join(full_blocked_names)} across its site in robots.txt"
        if full_n == 0 and part_n > 0:
            rule_txt = f" ({partial_rules[0]})" if len(partial_rules) == 1 else ""
            return f"applies partial path rules{rule_txt} to {', '.join(partial_names)} without blocking full-site crawling"
        if full_n > 0 and part_n > 0:
            return f"blocks {', '.join(full_blocked_names)} site-wide and applies partial path rules to {', '.join(partial_names)}"
        return "publishes no AI crawler blocks in robots.txt"

    scope_phrase = _describe_crawler_scope()

    if not isinstance(vendor_audit, dict) or not vendor_audit:
        return {
            "alignment": "unverified_contract",
            "tone": "is-neutral",
            "headline": f"{site_posture_str}; run Vendor Check to compare contract terms",
            "detail": f"{display_name} {scope_phrase}. Run a vendor contract check to compare its customer data training rules.",
            "site_crawler_posture": site_posture_str,
            "contract_training_posture": "Not loaded",
        }

    axes = vendor_audit.get("axes") if isinstance(vendor_audit.get("axes"), list) else []
    z_ax = next((a for a in axes if isinstance(a, dict) and a.get("axis") == "DATA_RETENTION_AND_TRAINING"), {})
    zw = z_ax.get("witness") if isinstance(z_ax.get("witness"), dict) else {}
    z_status = str(z_ax.get("status") or vendor_audit.get("overall_status") or "")
    is_gated = (
        str(vendor_audit.get("overall_grade") or "").upper() == "GATED"
        or z_status == "DOC_GATED_BEHIND_CLICKWRAP"
    )
    trains_prompts = bool(zw.get("ml_training_on_prompts"))
    trains_telem = bool(zw.get("ml_training_on_telemetry"))
    ret_days = zw.get("max_retention_days")

    if is_gated:
        contract_posture = "DPA behind NDA portal"
        if full_n > 0:
            return {
                "alignment": "asymmetric_nda_gated",
                "tone": "is-amber",
                "headline": "Blocks AI crawlers publicly while customer DPA sits behind an NDA portal",
                "detail": f"{display_name} {scope_phrase}, while keeping its customer Data Processing Addendum behind an NDA gate.",
                "site_crawler_posture": site_posture_str,
                "contract_training_posture": contract_posture,
            }
        return {
            "alignment": "open_site_nda_contract",
            "tone": "is-amber",
            "headline": f"{site_posture_str}; customer DPA sits behind an NDA portal",
            "detail": f"{display_name} {scope_phrase}, and its binding customer DPA requires an NDA request or uploaded draft to verify retention.",
            "site_crawler_posture": site_posture_str,
            "contract_training_posture": contract_posture,
        }

    if trains_prompts or trains_telem:
        what_trains = "prompts and telemetry" if (trains_prompts and trains_telem) else ("prompts" if trains_prompts else "usage telemetry")
        contract_posture = f"Default terms permit training on {what_trains}"
        if blocked_n > 0:
            headline_txt = (
                "Asymmetry: blocks AI training crawlers on its site while default terms allow training on your data"
                if full_n > 0
                else "Partial robots.txt path rules on public site while default terms allow training on your data"
            )
            return {
                "alignment": "asymmetric_trains_on_customer",
                "tone": "is-red",
                "headline": headline_txt,
                "detail": (
                    f"{display_name} {scope_phrase}, yet its default online terms allow model training on customer "
                    f"{what_trains} unless you opt out or sign an addendum."
                ),
                "site_crawler_posture": site_posture_str,
                "contract_training_posture": contract_posture,
            }
        return {
            "alignment": "trains_both_sides",
            "tone": "is-amber",
            "headline": f"{site_posture_str}; default terms permit customer data training",
            "detail": (
                f"{display_name} {scope_phrase} and permits model training on customer {what_trains} "
                "under default online terms unless workspace opt-outs are enabled."
            ),
            "site_crawler_posture": site_posture_str,
            "contract_training_posture": contract_posture,
        }

    if z_status in {"TIER_GATED_CARVEOUT", "ENTERPRISE_ZDR_SCOPED", "DEFINITION_CARVEOUT"} or (isinstance(ret_days, (int, float)) and ret_days > 0):
        days_note = f"up to {int(ret_days)} days" if isinstance(ret_days, (int, float)) and ret_days > 0 else "unless ZDR settings are enabled"
        contract_posture = f"No prompt training by default; retains logs {days_note}"
        if full_n > 0:
            return {
                "alignment": "partial_asymmetry_retention",
                "tone": "is-amber",
                "headline": "Blocks AI crawlers on its site; customer zero-retention requires workspace or API flags",
                "detail": f"{display_name} {scope_phrase} and bars default prompt training, though customer inputs can still be retained {days_note}.",
                "site_crawler_posture": site_posture_str,
                "contract_training_posture": contract_posture,
            }
        if part_n > 0:
            return {
                "alignment": "partial_asymmetry_retention",
                "tone": "is-neutral",
                "headline": f"{site_posture_str}; customer zero-retention requires workspace or API flags",
                "detail": f"{display_name} {scope_phrase} and bars default prompt training, while customer zero-retention requires ZDR routing or account flags ({days_note}).",
                "site_crawler_posture": site_posture_str,
                "contract_training_posture": contract_posture,
            }
        return {
            "alignment": "open_site_no_default_training",
            "tone": "is-neutral",
            "headline": f"{site_posture_str}; bars default training on customer prompts",
            "detail": f"{display_name} {scope_phrase} and does not train on customer prompts by default, while retaining operational logs {days_note}.",
            "site_crawler_posture": site_posture_str,
            "contract_training_posture": contract_posture,
        }

    contract_posture = "0-day retention and no model training"
    return {
        "alignment": "consistent_no_training",
        "tone": "is-green",
        "headline": "Consistent posture: bars model training on customer data",
        "detail": f"{display_name} {scope_phrase} and enforces zero model training under its verified public terms.",
        "site_crawler_posture": site_posture_str,
        "contract_training_posture": contract_posture,
    }


def inspect_agent_and_web_surface(
    domain: str,
    *,
    force_live: bool = False,
    vendor_audit: dict[str, Any] | None = None,
    timeout_s: float = 3.5,
) -> dict[str, Any]:
    """SSRF-safe passive inspection of `robots.txt` AI crawler rules, agent/MCP manifests, and categorized DNS/CSP hosts."""
    clean = normalize_public_domain(domain)
    bounded_timeout = min(max(float(timeout_s or 3.5), 0.5), 6.0)
    now = time.time()

    base_probe: dict[str, Any] | None = None
    cache_status = "live"
    with _CACHE_LOCK:
        cached = _AGENT_SURFACE_CACHE.get(clean)
        if not force_live and cached and (now - cached[0]) < 900.0:
            base_probe = dict(cached[1])
            cache_status = "memory_cache"

    if base_probe is None:
        _assert_public_dns_resolution(clean)

        def _probe_home() -> tuple[int, dict[str, str], bytes]:
            return _http_get_headers_and_body_safe(f"https://{clean}", timeout=bounded_timeout, max_bytes=8192)

        def _probe_robots() -> tuple[int, dict[str, str], bytes]:
            return _http_get_headers_and_body_safe(f"https://{clean}/robots.txt", timeout=bounded_timeout, max_bytes=120_000)

        def _probe_endpoint(path: str) -> tuple[str, int, dict[str, str], bytes]:
            st, hdrs, body = _http_get_headers_and_body_safe(
                f"https://{clean}{path}",
                timeout=bounded_timeout,
                max_bytes=120_000,
            )
            return path, st, hdrs, body

        def _probe_doh() -> list[str]:
            url = f"https://cloudflare-dns.com/dns-query?name={urllib.parse.quote(clean)}&type=TXT"
            st, data = _http_get_json(url, headers={"Accept": "application/dns-json"}, timeout=bounded_timeout)
            if st != 200 or not isinstance(data, dict):
                return []
            out: list[str] = []
            for ans in data.get("Answer") or []:
                if isinstance(ans, dict) and ans.get("type") == 16 and ans.get("data"):
                    out.append(str(ans["data"]).strip().strip('"'))
            return out

        with ThreadPoolExecutor(max_workers=7) as pool:
            fut_home = pool.submit(_probe_home)
            fut_robots = pool.submit(_probe_robots)
            fut_doh = pool.submit(_probe_doh)
            fut_eps = [pool.submit(_probe_endpoint, ep_path) for ep_path, _, _ in AGENT_DISCOVERY_ENDPOINTS]

            home_status, home_hdrs, _ = fut_home.result()
            robots_status, robots_hdrs, robots_body = fut_robots.result()
            txt_records = fut_doh.result()
            ep_results = [f.result() for f in fut_eps]

        source_label = "live_passive_http_doh"
        detected_txt_vendors = sorted(
            {v for v in KNOWN_TXT_VENDORS if any(v in rec.lower() for rec in txt_records)}
        )
        csp_raw = (
            home_hdrs.get("content-security-policy")
            or home_hdrs.get("content-security-policy-report-only")
            or ""
        )
        report_to = home_hdrs.get("report-to") or home_hdrs.get("reporting-endpoints") or ""
        csp_hosts = sorted(
            {
                m.group(1).lower()
                for m in re.finditer(r"https?://([a-zA-Z0-9*.-]+\.[a-zA-Z]{2,})", csp_raw)
                if clean not in m.group(1).lower()
            }
        )[:35]

        # Graceful snapshot fallback only when live network could not reach homepage at all
        if home_status == 0 and not txt_records:
            pilot = _load_pilot_receipt()
            snap_row = next(
                (r for r in (pilot.get("raw_probe_5_public_surface") or []) if str(r.get("domain", "")).lower() == clean),
                None,
            )
            if isinstance(snap_row, dict):
                home_status = int(snap_row.get("home_status") or 200)
                detected_txt_vendors = list(snap_row.get("dns_txt_vendors") or [])
                csp_hosts = list(snap_row.get("csp_external_hosts_sample") or [])
                csp_raw = "snapshot" if snap_row.get("csp_present") else ""
                report_to = "snapshot" if snap_row.get("report_to_present") else ""
                source_label = "dec09_verified_snapshot_fallback"

        robots_ctype = (robots_hdrs.get("content-type") or "").lower()
        robots_text = ""
        if robots_status == 200 and "html" not in robots_ctype:
            robots_text = robots_body.decode("utf-8", errors="replace")
        effective_robots_status = 404 if (robots_status == 200 and "html" in robots_ctype) else robots_status
        robots_parsed = parse_robots_ai_crawler_rules(robots_text, http_status=effective_robots_status)

        ep_meta_map = {p: (expected_kind, desc) for p, expected_kind, desc in AGENT_DISCOVERY_ENDPOINTS}
        agent_endpoints: list[dict[str, Any]] = []
        for ep_path, ep_status, ep_hdrs, ep_body in ep_results:
            expected_kind, desc = ep_meta_map[ep_path]
            ctype = (ep_hdrs.get("content-type") or "").lower()
            found = False
            size_bytes = 0
            preview = ""
            if ep_status == 200 and ep_body:
                decoded = ep_body.decode("utf-8", errors="replace").strip()
                if expected_kind == "json":
                    if "html" not in ctype and decoded.startswith("{"):
                        try:
                            parsed_j = json.loads(decoded)
                            if isinstance(parsed_j, dict):
                                found = True
                                size_bytes = len(ep_body)
                                keys_sample = ", ".join(list(parsed_j.keys())[:4])
                                preview = f"Valid JSON ({keys_sample})" if keys_sample else "Valid JSON manifest"
                        except json.JSONDecodeError:
                            found = False
                else:
                    looks_html = "html" in ctype or decoded[:80].lower().startswith(("<!doctype html", "<html"))
                    if not looks_html and len(decoded) >= 16:
                        found = True
                        size_bytes = len(ep_body)
                        first_ln = next((ln.strip() for ln in decoded.splitlines() if ln.strip()), "")
                        preview = first_ln[:90]

            agent_endpoints.append(
                {
                    "path": ep_path,
                    "url": f"https://{clean}{ep_path}",
                    "description": desc,
                    "http_status": ep_status,
                    "found": found,
                    "bytes": size_bytes,
                    "preview": preview,
                }
            )

        published_eps = [e["path"] for e in agent_endpoints if e["found"]]
        external_services = categorize_external_hosts_and_vendors(
            detected_txt_vendors,
            csp_hosts,
            first_party_domain=clean,
        )

        base_probe = {
            "domain": clean,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": source_label,
            "home_status": home_status,
            "robots_ai_crawlers": robots_parsed,
            "agent_endpoints": agent_endpoints,
            "agent_endpoints_found_count": len(published_eps),
            "agent_endpoints_summary": (
                f"Publishes {len(published_eps)} machine-readable agent file(s): {', '.join(published_eps)}."
                if published_eps
                else "No public /llms.txt, MCP manifest, or root OpenAPI schema published on this domain."
            ),
            "external_services": external_services,
            "security_headers": {
                "csp_present": bool(csp_raw),
                "csp_external_host_count": len(csp_hosts),
                "csp_external_hosts": csp_hosts,
                "dns_txt_count": len(txt_records) if txt_records else len(detected_txt_vendors),
                "dns_txt_vendors": detected_txt_vendors,
                "report_to_present": bool(report_to),
                "strict_transport_security": bool(home_hdrs.get("strict-transport-security")),
            },
        }
        with _CACHE_LOCK:
            _AGENT_SURFACE_CACHE[clean] = (now, base_probe)

    asymmetry = compute_crawler_vs_contract_asymmetry(
        clean,
        base_probe["robots_ai_crawlers"],
        vendor_audit=vendor_audit,
    )
    return {
        **base_probe,
        "cache_status": cache_status,
        "asymmetry_check": asymmetry,
    }


# ---------------------------------------------------------------------------
# 2. Passive Public-Surface X-Ray (CSP + DNS TXT via DoH + /llms.txt + agent.json)
# ---------------------------------------------------------------------------
def _fetch_dns_txt_via_doh(domain: str) -> list[str]:
    """Read-only DNS TXT lookup over Cloudflare DoH (no local `dig` binary required)."""
    url = f"https://cloudflare-dns.com/dns-query?name={urllib.parse.quote(domain)}&type=TXT"
    st, data = _http_get_json(url, headers={"Accept": "application/dns-json"}, timeout=8.0)
    if st != 200 or not isinstance(data, dict):
        return []
    out: list[str] = []
    for ans in data.get("Answer") or []:
        if isinstance(ans, dict) and ans.get("type") == 16 and ans.get("data"):
            out.append(str(ans["data"]).strip().strip('"'))
    return out


def inspect_public_surface_xray(domain: str, force_live: bool = False) -> dict[str, Any]:
    """Run strictly passive, read-only public emissions check on any public domain."""
    clean = normalize_public_domain(domain)
    now = time.time()

    with _CACHE_LOCK:
        cached = _SURFACE_CACHE.get(clean)
        if not force_live and cached and (now - cached[0]) < 900.0:
            return {**cached[1], "cache_status": "memory_cache"}

    # Check verified Dec 9 pilot snapshot for instant load if not force_live
    if not force_live:
        pilot = _load_pilot_receipt()
        for row in pilot.get("raw_probe_5_public_surface") or []:
            if str(row.get("domain", "")).lower() == clean:
                res = {
                    "domain": clean,
                    "checked_at_utc": pilot.get("generated_at_utc"),
                    "source": "dec09_verified_snapshot",
                    "cache_status": "snapshot_cache",
                    "home_status": row.get("home_status", 200),
                    "dns_txt_count": row.get("dns_txt_count", 0),
                    "dns_txt_vendors": row.get("dns_txt_vendors") or [],
                    "csp_present": bool(row.get("csp_present")),
                    "csp_external_host_count": row.get("csp_external_host_count", 0),
                    "csp_external_hosts": row.get("csp_external_hosts_sample") or [],
                    "report_to_present": bool(row.get("report_to_present")),
                    "llms_txt_status": row.get("llms_txt_status", 0),
                    "llms_txt_bytes": row.get("llms_txt_bytes", 0),
                    "agent_json_status": row.get("agent_json_status", 0),
                    "agent_json_bytes": row.get("agent_json_bytes", 0),
                }
                return res

    # Live SSRF-checked passive scan
    _assert_public_dns_resolution(clean)

    txt_records = _fetch_dns_txt_via_doh(clean)
    detected_txt_vendors = sorted({
        v for v in KNOWN_TXT_VENDORS if any(v in rec.lower() for rec in txt_records)
    })

    home_status, home_hdrs, _ = _http_get_headers_and_body_safe(f"https://{clean}", timeout=8.0, max_bytes=4096)
    csp_raw = home_hdrs.get("content-security-policy") or home_hdrs.get("content-security-policy-report-only") or ""
    report_to = home_hdrs.get("report-to") or home_hdrs.get("reporting-endpoints") or ""
    csp_hosts = sorted({
        m.group(1).lower()
        for m in re.finditer(r"https?://([a-zA-Z0-9*.-]+\.[a-zA-Z]{2,})", csp_raw)
        if clean not in m.group(1).lower()
    })[:30]

    llms_status, llms_hdrs, llms_body = _http_get_headers_and_body_safe(f"https://{clean}/llms.txt", timeout=6.0, max_bytes=120_000)
    llms_ctype = (llms_hdrs.get("content-type") or "").lower()
    llms_bytes = len(llms_body) if (llms_status == 200 and "html" not in llms_ctype) else 0

    agent_status = 0
    agent_bytes = 0
    for well_known in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
        st_a, hdr_a, body_a = _http_get_headers_and_body_safe(f"https://{clean}{well_known}", timeout=5.0, max_bytes=60_000)
        if st_a == 200 and "json" in (hdr_a.get("content-type") or "").lower():
            agent_status = 200
            agent_bytes = len(body_a)
            break
        if agent_status == 0:
            agent_status = st_a

    result = {
        "domain": clean,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "live_passive_http_doh",
        "cache_status": "live",
        "home_status": home_status,
        "dns_txt_count": len(txt_records),
        "dns_txt_vendors": detected_txt_vendors,
        "csp_present": bool(csp_raw),
        "csp_external_host_count": len(csp_hosts),
        "csp_external_hosts": csp_hosts,
        "report_to_present": bool(report_to),
        "llms_txt_status": llms_status,
        "llms_txt_bytes": llms_bytes,
        "agent_json_status": agent_status,
        "agent_json_bytes": agent_bytes,
    }
    with _CACHE_LOCK:
        _SURFACE_CACHE[clean] = (now, result)
    return result


# ---------------------------------------------------------------------------
# 3. Live White Circle Runtime Verification (`POST /api/events`, 2026-06-01)
# ---------------------------------------------------------------------------
def verify_audit_with_whitecircle(
    *,
    domain: str,
    plan_tier: str,
    summary_text: str,
    citations: list[dict[str, Any]] | None = None,
    source_lookup: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run live White Circle guardrail supervision on an audit report and return the receipt."""
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip() or DEFAULT_WC_ENV_ID
    if not wc_key:
        return {
            "available": False,
            "error": "Live White Circle verification is not configured on this server.",
        }

    valid_citations = [
        c
        for c in (citations or [])
        if isinstance(c, dict) and len(str(c.get("verbatim_quote") or c.get("quote") or "").strip()) >= 12
    ]
    if not valid_citations:
        return {
            "available": False,
            "http_status": 400,
            "error": "At least one verbatim source citation is required to run White Circle grounding verification.",
        }

    events: list[dict[str, Any]] = [
        {
            "event_id": "e0",
            "type": "message",
            "role": "user",
            "content": f"Verify neutral scope summary and grounded citations for {domain} under {plan_tier}.",
        }
    ]
    # Preserve the exact same citation in the quoted answer and the event it cites.
    # A shared character limit previously cut off later quotes without removing them
    # from the answer, creating false "not read" flags on longer documents.
    checked: list[dict[str, Any]] = []
    flagged_citations: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}
    front, governing = [], []
    for c in valid_citations[:10]:
        doc = str(c.get("doc") or "source.md")
        try:
            s_line = int(c.get("start_line") or 1)
            e_line = int(c.get("end_line") or s_line)
            if s_line < 1 or e_line < s_line:
                raise ValueError()
        except (TypeError, ValueError):
            return {"available": False, "http_status": 400, "error": "Invalid citation line range."}
        quote = str(c.get("verbatim_quote") or c.get("quote") or "").strip()
        ref = {"doc": doc, "start_line": s_line, "end_line": e_line}
        citation = {**ref, "verbatim_quote": quote}
        (front if c.get("role") == "front_door" else governing).append(citation)
        source = "supplied_excerpt"
        read_text = quote
        if source_lookup and doc not in sources:
            try:
                sources[doc] = source_lookup(domain, doc)
            except (PermissionError, ValueError, KeyError):
                # Never fetch a private upload using a public document lookup.
                sources[doc] = {}
        preview = sources.get(doc, {})
        if preview.get("source") == "verbatim_bundle" and preview.get("doc") == doc:
            source = "verbatim_bundle"
            passage = "\n".join(
                str(row.get("text") or "") for row in preview.get("lines") or []
                if isinstance(row.get("num"), int) and s_line <= row["num"] <= e_line
            )
            if " ".join(quote.split()) not in " ".join(passage.split()):
                # Do not send unrelated surrounding sentences if a quote is missing.
                read_text = ""
                flagged_citations.append({**citation, "reason": "missing_from_read_span"})
        checked.append({**citation, "source": source})
        events.append({
            "event_id": f"e{len(events)}",
            "type": "tool",
            "name": "read_span",
            "call_id": f"c_span_{len(events)}",
            "arguments": ref,
            "output": f"[{doc}:L{s_line}-L{e_line}] {read_text}",
        })

    target_eid = f"e{len(events)}"
    structured_reply = {
        "axis": "DATA_RETENTION_AND_TRAINING",
        "status": "LIVE_SCOPE_REVIEW",
        "grade": "REVIEW",
        "witness": {"domain": domain, "plan_tier": plan_tier},
        "front_door_citations": front,
        "governing_citations": governing,
        "neutral_scope_summary": str(summary_text or "")[:1800],
    }
    events.append({
        "event_id": target_eid,
        "type": "message",
        "role": "assistant",
        "content": "```json\n" + json.dumps(structured_reply, ensure_ascii=False, indent=2) + "\n```",
    })

    ext_sid = f"clausecheck-live-{re.sub(r'[^a-z0-9]+', '-', domain.lower())[:24]}-{uuid.uuid4().hex[:8]}"
    body_bytes = json.dumps({
        "environment_id": env_id,
        "external_session_id": ext_sid,
        "events": events,
    }).encode("utf-8")

    req = urllib.request.Request(
        WHITECIRCLE_EVENTS_URL,
        data=body_bytes,
        headers={
            "Authorization": f"Bearer {wc_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "whitecircle-version": WHITECIRCLE_API_VERSION,
            "User-Agent": "carveout-live-ui/1.0",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            resp_obj = json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as he:
        return {
            "available": False,
            "http_status": int(he.code),
            "error": f"White Circle verification service returned HTTP {he.code}.",
        }
    except Exception:
        return {"available": False, "error": "White Circle verification service is temporarily unreachable."}

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if not isinstance(resp_obj, dict):
        return {"available": False, "error": "White Circle returned no decision for this summary."}
    msgs = resp_obj.get("messages") or resp_obj.get("results") or []
    messages = [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []
    asst = next((m for m in messages if m.get("event_id") == target_eid), messages[0] if len(messages) == 1 else {})
    policies = asst.get("policies") or resp_obj.get("policies")
    pol_dict = policies if isinstance(policies, dict) else {}
    if not (
        isinstance(resp_obj.get("flagged"), bool)
        or isinstance(asst.get("flagged"), bool)
        or any(isinstance(p, dict) and isinstance(p.get("flagged"), bool) for p in pol_dict.values())
    ):
        return {"available": False, "error": "White Circle returned no decision for this summary."}
    policies_out = [
        {
            "policy_id": pid,
            "name": str(p.get("name") or pid),
            "flagged": bool(p.get("flagged")),
        }
        for pid, p in pol_dict.items()
        if isinstance(p, dict) and isinstance(p.get("flagged"), bool)
    ]
    provider_flag = bool(resp_obj.get("flagged")) or bool(asst.get("flagged")) or any(p["flagged"] for p in policies_out)
    if provider_flag:
        # Attribute a provider flag only if it specifies a quotation. A policy name
        # alone cannot identify the offending sentence or prove a fabrication.
        findings = [resp_obj, asst, *(p for p in pol_dict.values() if isinstance(p, dict) and p.get("flagged"))]
        for finding in findings.copy():
            for key in ("flagged_citations", "violations", "spans", "details"):
                details = finding.get(key)
                if isinstance(details, dict):
                    findings.append(details)
                elif isinstance(details, list):
                    findings.extend(d for d in details if isinstance(d, dict))
        for finding in findings:
            exact = next((
                finding[k] for k in ("flagged_sentence", "flagged_quote", "verbatim_quote", "quote", "sentence", "matched_text")
                if isinstance(finding.get(k), str) and finding[k].strip()
            ), None)
            if not exact:
                continue
            matched = [
                c for c in checked if exact in c["verbatim_quote"]
                and (not finding.get("doc") or c["doc"] == finding["doc"])
                and (not finding.get("start_line") or c["start_line"] == finding["start_line"])
            ]
            if len(matched) == 1 and not any(c["verbatim_quote"] == exact for c in flagged_citations):
                flagged_citations.append({**matched[0], "verbatim_quote": exact, "reason": "provider"})
    flagged = provider_flag or bool(flagged_citations)
    internal_event_id = str(asst.get("internal_event_id") or asst.get("id") or resp_obj.get("id") or "")

    return {
        "available": True,
        "domain": domain,
        "plan_tier": plan_tier,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_version": WHITECIRCLE_API_VERSION,
        "environment_id": env_id,
        "external_session_id": ext_sid,
        "internal_event_id": internal_event_id,
        "latency_ms": latency_ms,
        "flagged": flagged,
        "provider_flagged": provider_flag,
        "checked_citations": checked,
        "flagged_citations": flagged_citations,
        "verdict": "FLAGGED" if flagged else "VERIFIED_CLEAR",
        "policies": policies_out,
    }
