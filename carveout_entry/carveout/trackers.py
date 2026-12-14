"""Deterministic eTLD+1 + path-scoped taxonomy for PRE_CONSENT_WIRE_DIFF auditing.

Separates regulated ad-tech, cross-site conversion pixels, behavioral analytics,
and session-replay beacons from exempt static CDNs, web fonts, payment PCI
iframes, and anti-bot security challenges (e.g., Cloudflare Turnstile) so
pre-consent HAR wire diffs have zero ambiguity.

Includes full coverage of dual-use path-scoped ad collectors (such as
`www.google.com/ccm/collect` and `/pagead/*` conversion pings) and multi-host
ad pixels (`sc-static.net` + `tr.snapchat.com`, `redditstatic.com` + `alb.reddit.com`,
`static.ads-twitter.com` + `analytics.twitter.com`, `connect.facebook.net` +
`facebook.com/tr/`, `analytics.tiktok.com`, `googleadservices.com`, `doubleclick.net`).
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse


# Multi-label public suffixes needed for accurate eTLD+1 normalization.
_MULTI_PART_TLDS: frozenset[str] = frozenset(
    {
        "co.uk",
        "org.uk",
        "ac.uk",
        "com.au",
        "co.jp",
        "co.kr",
        "com.br",
        "co.in",
        "com.sg",
        "co.nz",
        "co.za",
    }
)

# Regulated third-party tracking / analytics / session-replay domains (by eTLD+1).
TRACKER_TAXONOMY: dict[str, str] = {
    # Session replay & heatmap capture
    "fullstory.com": "session_replay",
    "logrocket.io": "session_replay",
    "logrocket.com": "session_replay",
    "hotjar.com": "session_replay",
    "clarity.ms": "session_replay",
    "smartlook.com": "session_replay",
    "mouseflow.com": "session_replay",
    "inspectlet.com": "session_replay",
    # Behavioral / product analytics beacons
    "segment.io": "behavioral_analytics",
    "segment.com": "behavioral_analytics",
    "mixpanel.com": "behavioral_analytics",
    "amplitude.com": "behavioral_analytics",
    "posthog.com": "behavioral_analytics",
    "heapanalytics.com": "behavioral_analytics",
    "heap.io": "behavioral_analytics",
    "pendo.io": "behavioral_analytics",
    "kissmetrics.io": "behavioral_analytics",
    # Advertising & cross-site conversion pixels
    "google-analytics.com": "adtech_analytics",
    "googletagmanager.com": "adtech_analytics",
    "googleadservices.com": "adtech_pixel",
    "doubleclick.net": "adtech_pixel",
    "googlesyndication.com": "adtech_pixel",
    "facebook.net": "adtech_pixel",
    "facebook.com": "adtech_pixel",
    "linkedin.com": "adtech_pixel",
    "licdn.com": "adtech_pixel",
    "tiktok.com": "adtech_pixel",
    "ads-twitter.com": "adtech_pixel",
    "redditstatic.com": "adtech_pixel",
    "reddit.com": "adtech_pixel",
    "sc-static.net": "adtech_pixel",
    "snapchat.com": "adtech_pixel",
    "bing.com": "adtech_pixel",
    "hubspot.com": "marketing_pixel",
    "hs-analytics.net": "marketing_pixel",
    "intercom.io": "marketing_beacon",
    "clearbit.com": "enrichment_beacon",
    "6sense.com": "enrichment_beacon",
    "rb2b.com": "enrichment_beacon",
}

# Exact subdomains on broader platforms whose sole role is ad/conversion telemetry.
EXACT_HOST_TRACKERS: dict[str, tuple[str, str]] = {
    "analytics.twitter.com": ("ads-twitter.com", "adtech_pixel"),
    "analytics.x.com": ("ads-twitter.com", "adtech_pixel"),
    "tr.snapchat.com": ("snapchat.com", "adtech_pixel"),
    "alb.reddit.com": ("reddit.com", "adtech_pixel"),
}

# Path-scoped conversion/ad collectors hosted on dual-use search/social domains
# (e.g. `www.google.com/ccm/collect?tid=AW-...` or `www.google.de/pagead/1p-conversion/...`).
_GOOGLE_AD_PATH_PREFIXES: tuple[str, ...] = (
    "/ccm/collect",
    "/pagead/conversion/",
    "/pagead/1p-conversion/",
    "/pagead/viewthroughconversion/",
)

# Exempt functional, security, font, static CDN, and PCI infrastructure eTLD+1s.
EXEMPT_INFRASTRUCTURE_ETLD1: frozenset[str] = frozenset(
    {
        "cloudflare.com",
        "cloudflareinsights.com",
        "cloudfront.net",
        "fastly.net",
        "akamaihd.net",
        "akamaized.net",
        "googleapis.com",
        "gstatic.com",
        "jsdelivr.net",
        "unpkg.com",
        "cdnjs.cloudflare.com",
        "stripe.com",
        "stripecdn.com",
        "hcaptcha.com",
        "recaptcha.net",
        "vercel.app",
        "vercel-dns.com",
        "amazonaws.com",
        "githubusercontent.com",
    }
)


def _parse_host_and_path(url_or_host: str) -> tuple[str, str]:
    raw = url_or_host.strip()
    if not raw:
        return "", ""
    if "://" in raw:
        parsed = urlparse(raw)
        return (parsed.hostname or "").lower().strip("."), parsed.path or "/"
    slash_idx = raw.find("/")
    if slash_idx != -1:
        host_part, path_part = raw[:slash_idx], raw[slash_idx:]
    else:
        host_part, path_part = raw, ""
    return host_part.split(":")[0].lower().strip("."), path_part


def extract_hostname(url_or_host: str) -> str:
    host, _ = _parse_host_and_path(url_or_host)
    return host


def extract_etld_plus_one(url_or_host: str) -> str:
    """Normalize a URL or hostname to its deterministic eTLD+1."""
    host = extract_hostname(url_or_host)
    if not host:
        return ""
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    tail_two = ".".join(parts[-2:])
    if tail_two in _MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail_two


def classify_tracker_identifier(url_or_host: str, first_party_domain: str = "") -> str | None:
    """Return canonical tracker domain identifier if ``url_or_host`` is a regulated
    ad-tech, analytics, or session-replay endpoint, else ``None``.
    """
    host, path = _parse_host_and_path(url_or_host)
    if not host:
        return None
    etld1 = extract_etld_plus_one(host)
    if first_party_domain and etld1 == extract_etld_plus_one(first_party_domain):
        return None
    if etld1 in EXEMPT_INFRASTRUCTURE_ETLD1:
        return None
    if host in EXACT_HOST_TRACKERS:
        return EXACT_HOST_TRACKERS[host][0]
    if (host.startswith("www.google.") or host.startswith("google.")) and any(
        path.startswith(pfx) for pfx in _GOOGLE_AD_PATH_PREFIXES
    ):
        return "googleadservices.com"
    if etld1 in TRACKER_TAXONOMY:
        return etld1
    return None


def is_regulated_tracker(url_or_host: str, first_party_domain: str = "") -> bool:
    """Return True iff ``url_or_host`` belongs to the regulated tracker taxonomy
    and is not first-party or exempt static/security infrastructure."""
    return classify_tracker_identifier(url_or_host, first_party_domain=first_party_domain) is not None


def audit_pre_consent_har(
    har_doc: dict[str, Any],
    *,
    first_party_domain: str,
    disclosed_subprocessor_domains: set[str] | list[str],
    pre_consent_opt_in_promised: bool,
) -> list[str]:
    """Compute sorted unique regulated tracker identifiers that fire in ``har_doc``
    either:
      (a) before ``consent_click_ts_ms`` when ``pre_consent_opt_in_promised`` is True, OR
      (b) at any time in the capture while omitted from ``disclosed_subprocessor_domains``.
    """
    consent_ts = har_doc.get("consent_click_ts_ms")
    disclosed_etlds = {extract_etld_plus_one(d) for d in disclosed_subprocessor_domains if d}
    entries = har_doc.get("log", {}).get("entries", [])

    offending: set[str] = set()
    for entry in entries:
        req = entry.get("request", {})
        url = req.get("url", "")
        tracker_id = classify_tracker_identifier(url, first_party_domain=first_party_domain)
        if tracker_id is None:
            continue
        started_ms = entry.get("started_offset_ms")
        has_consent_key = "consent_click_ts_ms" in har_doc
        fired_pre_consent = pre_consent_opt_in_promised and (
            (has_consent_key and consent_ts is None)
            or (consent_ts is not None and started_ms is not None and float(started_ms) < float(consent_ts))
        )
        undisclosed = tracker_id not in disclosed_etlds
        if fired_pre_consent or undisclosed:
            offending.add(tracker_id)
    return sorted(offending)
