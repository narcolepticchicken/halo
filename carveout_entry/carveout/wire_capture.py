"""Automatic Passive Live-Wire Pre-Consent Pen-Test (`carveout/wire_capture.py`).

Captures outbound third-party network beacons and cookies during passive initial page load
BEFORE any cookie-banner interaction (`consent_click_ts_ms = None`):
1. Enforces `is_safe_public_http_url` on target URLs, redirects, and browser sub-requests.
2. NEVER solves, clicks through, waits out, or bypasses any CAPTCHA, Cloudflare Turnstile,
   NDA portal, or login wall, and NEVER clicks any cookie banner. Immediately aborts with
   `capture_status="CHALLENGE_OR_GATE_DETECTED"` if a challenge or gate is present.
3. Primary capture uses headless Chromium via Playwright (falling back to macOS system
   Google Chrome binary if Playwright's bundled Chromium is absent).
4. Graceful zero-browser fallback (`static_html_beacon_scan`) parses external script, pixel,
   iframe, preconnect tags, and inline tracker signatures from raw HTML and labels
   `capture_method="static_html_beacon_scan"` transparently.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urljoin, urlparse
import urllib.request

from carveout.trackers import (
    EXEMPT_INFRASTRUCTURE_ETLD1,
    TRACKER_TAXONOMY,
    audit_pre_consent_har,
    classify_tracker_identifier,
    extract_etld_plus_one,
    extract_hostname,
)
from scripts.firecrawl_ingest import (
    classify_access_gate,
    detect_clickwrap_or_challenge_gate,
    is_safe_public_http_url,
)

MACOS_CHROME_EXECUTABLE = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Cached probe result: (tried: bool, available: bool, executable_path: str | None)
_CHROME_PROBE_CACHE: tuple[bool, bool, str | None] = (False, False, None)

_TAG_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("script", re.compile(r"<script\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)),
    ("img", re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)),
    ("iframe", re.compile(r"<iframe\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)),
    (
        "link",
        re.compile(
            r"<link\b[^>]*?\brel\s*=\s*[\"'](?:preconnect|dns-prefetch|preload|modulepreload)[\"'][^>]*?\bhref\s*=\s*[\"']([^\"']+)[\"']",
            re.IGNORECASE,
        ),
    ),
    (
        "link_href_first",
        re.compile(
            r"<link\b[^>]*?\bhref\s*=\s*[\"']([^\"']+)[\"'][^>]*?\brel\s*=\s*[\"'](?:preconnect|dns-prefetch|preload|modulepreload)[\"']",
            re.IGNORECASE,
        ),
    ),
)

# Inline snippet signatures mapped to canonical beacon URLs for zero-browser static scan
_INLINE_TRACKER_SIGNATURES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("fullstory.com", re.compile(r"(?:_fs_host|fullstory\.com/s/fs\.js|window\['_fs_namespace'\])", re.I), "https://rs.fullstory.com/s/fs.js"),
    ("posthog.com", re.compile(r"(?:posthog\.init\s*\(|us\.i\.posthog\.com|app\.posthog\.com)", re.I), "https://us.posthog.com/e/"),
    ("segment.com", re.compile(r"(?:analytics\.load\s*\(|cdn\.segment\.com/analytics\.js|api\.segment\.io)", re.I), "https://api.segment.io/v1/p"),
    ("googletagmanager.com", re.compile(r"(?:googletagmanager\.com/gtm\.js|googletagmanager\.com/gtag/js|GTM-[A-Z0-9]{5,})", re.I), "https://www.googletagmanager.com/gtm.js"),
    ("google-analytics.com", re.compile(r"(?:google-analytics\.com/analytics\.js|gtag\s*\(\s*['\"]config['\"]\s*,\s*['\"]G-[A-Z0-9]+)", re.I), "https://www.google-analytics.com/g/collect"),
    ("hotjar.com", re.compile(r"(?:static\.hotjar\.com|window\._hjSettings)", re.I), "https://static.hotjar.com/c/hotjar.js"),
    ("logrocket.io", re.compile(r"(?:cdn\.logrocket\.io|cdn\.lr-ingest\.io|LogRocket\.init\s*\()", re.I), "https://cdn.logrocket.io/LogRocket.min.js"),
    ("clarity.ms", re.compile(r"(?:www\.clarity\.ms/tag/)", re.I), "https://www.clarity.ms/tag/clarity.js"),
    ("intercom.io", re.compile(r"(?:widget\.intercom\.io|window\.intercomSettings)", re.I), "https://widget.intercom.io/widget/app"),
    ("facebook.net", re.compile(r"(?:connect\.facebook\.net/.+/fbevents\.js|fbq\s*\(\s*['\"]init['\"])", re.I), "https://connect.facebook.net/en_US/fbevents.js"),
    ("tiktok.com", re.compile(r"(?:analytics\.tiktok\.com/i18n/pixel|ttq\.load\s*\()", re.I), "https://analytics.tiktok.com/i18n/pixel/events.js"),
    ("hs-analytics.net", re.compile(r"(?:js\.hs-scripts\.com|js\.hs-analytics\.net)", re.I), "https://js.hs-analytics.net/analytics/hs.js"),
    ("mixpanel.com", re.compile(r"(?:cdn\.mxpnl\.com|mixpanel\.init\s*\()", re.I), "https://api.mixpanel.com/track"),
    ("amplitude.com", re.compile(r"(?:cdn\.amplitude\.com|amplitude\.getInstance\s*\()", re.I), "https://api.amplitude.com/2/httpapi"),
    ("sentry.io", re.compile(r"(?:browser\.sentry-cdn\.com|Sentry\.init\s*\()", re.I), "https://browser.sentry-cdn.com/bundle.min.js"),
    ("datadoghq-browser-agent.com", re.compile(r"(?:datadoghq-browser-agent\.com|DD_RUM\.init\s*\()", re.I), "https://www.datadoghq-browser-agent.com/us1/v5/datadog-rum.js"),
)

_KNOWN_TRACKER_BRAND_KEYWORDS: dict[str, tuple[str, ...]] = {
    "fullstory.com": ("fullstory",),
    "logrocket.io": ("logrocket",),
    "hotjar.com": ("hotjar",),
    "clarity.ms": ("microsoft clarity", "clarity.ms"),
    "segment.io": ("segment", "twilio segment"),
    "segment.com": ("segment", "twilio segment"),
    "mixpanel.com": ("mixpanel",),
    "amplitude.com": ("amplitude",),
    "posthog.com": ("posthog",),
    "heapanalytics.com": ("heap analytics", "heapanalytics", "heap.io"),
    "pendo.io": ("pendo",),
    "google-analytics.com": ("google analytics", "google-analytics"),
    "googletagmanager.com": ("google tag manager", "googletagmanager", "google analytics"),
    "googleadservices.com": ("google ads", "googleadservices", "doubleclick"),
    "doubleclick.net": ("doubleclick", "google ads"),
    "facebook.net": ("meta pixel", "facebook pixel", "facebook.com"),
    "facebook.com": ("meta pixel", "facebook pixel", "facebook.com"),
    "linkedin.com": ("linkedin insight", "linkedin ads", "licdn"),
    "tiktok.com": ("tiktok pixel", "tiktok"),
    "ads-twitter.com": ("twitter ads", "x ads", "ads-twitter"),
    "redditstatic.com": ("reddit pixel", "reddit ads"),
    "reddit.com": ("reddit pixel", "reddit ads"),
    "snapchat.com": ("snap pixel", "snapchat"),
    "hubspot.com": ("hubspot",),
    "hs-analytics.net": ("hubspot",),
    "intercom.io": ("intercom",),
    "clearbit.com": ("clearbit",),
    "6sense.com": ("6sense",),
    "rb2b.com": ("rb2b",),
}


class _SafePublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects that attempt to pivot to loopback, private, link-local, or CGNAT IPs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urljoin(req.full_url, newurl)
        if not is_safe_public_http_url(resolved, require_dns=True):
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {resolved}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def extract_disclosed_subprocessors_from_bundle(bundle: dict[str, str]) -> tuple[list[str], bool]:
    """Infer disclosed analytics/subprocessor tracker domains and pre-consent opt-in claims from policy docs."""
    relevant_texts: list[str] = []
    for doc_name, text in (bundle or {}).items():
        low_name = doc_name.lower()
        if any(k in low_name for k in ("privacy", "cookie", "subprocessor", "dpa", "security", "trust", "terms")):
            relevant_texts.append(text)
    if not relevant_texts and bundle:
        relevant_texts = list(bundle.values())

    joined_low = "\n".join(relevant_texts).lower()
    disclosed: set[str] = set()
    for domain_key in TRACKER_TAXONOMY:
        if domain_key in joined_low:
            disclosed.add(domain_key)
    for canonical_dom, aliases in _KNOWN_TRACKER_BRAND_KEYWORDS.items():
        if any(alias in joined_low for alias in aliases):
            disclosed.add(canonical_dom)

    opt_in_promised = any(
        phrase in joined_low
        for phrase in (
            "prior to consent",
            "before consent",
            "affirmative consent",
            "opt-in consent",
            "only with your consent",
            "strictly necessary cookies by default",
            "zero analytics",
            "no third-party analytics",
            "never embeds third-party advertising",
        )
    )
    return sorted(disclosed), opt_in_promised


def _build_waterfall_and_har_summary(
    *,
    target_url: str,
    first_party_domain: str,
    capture_method: str,
    capture_status: str,
    har_entries: list[dict[str, Any]],
    cookies_observed: list[dict[str, Any]],
    disclosed_subprocessors: set[str] | list[str],
    opt_in_promised: bool,
    gate_reason: str = "",
) -> dict[str, Any]:
    har_doc = {
        "consent_click_ts_ms": None,
        "log": {
            "version": "1.2",
            "creator": {"name": "carveout-wire-pentest", "version": "1.0"},
            "entries": har_entries,
        },
    }
    disclosed_etlds = {extract_etld_plus_one(d) for d in disclosed_subprocessors if d}
    fp_etld = extract_etld_plus_one(first_party_domain)

    # Evaluate passive pre-consent beacons: every regulated tracker firing before any opt-in click (`consent_click_ts_ms = None`)
    pre_consent_trackers = audit_pre_consent_har(
        har_doc,
        first_party_domain=first_party_domain,
        disclosed_subprocessor_domains=disclosed_etlds,
        pre_consent_opt_in_promised=True,
    )
    undisclosed_trackers = sorted(t for t in pre_consent_trackers if t not in disclosed_etlds)

    observed_third_party_hosts: set[str] = set()
    waterfall_entries: list[dict[str, Any]] = []
    for ent in har_entries[:80]:
        req = ent.get("request") or {}
        req_url = str(req.get("url") or "")
        method = str(req.get("method") or "GET").upper()
        offset_ms = int(ent.get("started_offset_ms") or 0)
        host = extract_hostname(req_url)
        etld = extract_etld_plus_one(host)
        if not host:
            continue
        if etld and etld != fp_etld:
            observed_third_party_hosts.add(etld)

        tracker_id = classify_tracker_identifier(req_url, first_party_domain=first_party_domain)
        parsed_u = urlparse(req_url)
        if etld == fp_etld:
            cat, flagged, status = "first_party", False, "EXEMPT"
        elif etld in EXEMPT_INFRASTRUCTURE_ETLD1:
            cat, flagged, status = "exempt_infra_cdn_security", False, "EXEMPT"
        elif tracker_id is not None:
            t_kind = TRACKER_TAXONOMY.get(tracker_id, "regulated_tracker")
            is_undisc = tracker_id not in disclosed_etlds
            status = "PRE_CONSENT_AND_UNDISCLOSED" if is_undisc else "PRE_CONSENT_BEACON"
            cat = f"{t_kind} ({status})"
            flagged = True
        else:
            cat, flagged, status = "third_party_functional", False, "EXEMPT"

        waterfall_entries.append(
            {
                "offset_ms": offset_ms,
                "ts_ms": offset_ms,
                "method": method,
                "host": host,
                "path": (parsed_u.path or "/")[:64],
                "category": cat,
                "status": status,
                "tracker_id": tracker_id,
                "flagged": flagged,
            }
        )

    matches_policy = True
    if capture_status == "OK":
        if undisclosed_trackers:
            matches_policy = False
        elif opt_in_promised and pre_consent_trackers:
            matches_policy = False
        elif len(pre_consent_trackers) > 0 and not disclosed_etlds:
            matches_policy = False

    if capture_status == "CHALLENGE_OR_GATE_DETECTED":
        summary = (
            f"Passive capture stopped at an anti-bot or NDA gate on {first_party_domain} "
            "without clicking through or bypassing it."
        )
    elif capture_status != "OK":
        summary = f"Passive capture skipped ({capture_status}) on {first_party_domain}."
    elif not pre_consent_trackers:
        summary = (
            f"Passive capture on {first_party_domain} ({capture_method}) logged {len(waterfall_entries)} pre-consent "
            "requests; none matched known ad-tech, analytics, or session-replay tracker domains."
        )
    else:
        undisc_note = (
            f" ({len(undisclosed_trackers)} omitted from scraped privacy/cookie disclosures: {', '.join(undisclosed_trackers)})"
            if undisclosed_trackers
            else ""
        )
        summary = (
            f"Passive capture ({capture_method}) logged requests to {len(pre_consent_trackers)} known tracker "
            f"domain(s) ({', '.join(pre_consent_trackers)}) before any consent interaction{undisc_note}."
        )

    return {
        "target_url": target_url,
        "first_party_domain": first_party_domain,
        "capture_method": capture_method,
        "capture_status": capture_status,
        "gate_reason": gate_reason,
        "consent_click_ts_ms": None,
        "requests_observed": len(har_entries),
        "cookies_observed_count": len(cookies_observed),
        "third_party_cookies_pre_consent": sorted(
            {
                str(c.get("domain") or "").lstrip(".")
                for c in cookies_observed
                if c.get("domain") and extract_etld_plus_one(str(c.get("domain")).lstrip(".")) != fp_etld
            }
        ),
        "observed_third_party_etlds": sorted(observed_third_party_hosts),
        "pre_consent_tracker_count": len(pre_consent_trackers),
        "trackers": pre_consent_trackers,
        "undisclosed_trackers": undisclosed_trackers,
        "disclosed_subprocessors_checked": sorted(disclosed_etlds),
        "opt_in_promised_in_policy": opt_in_promised,
        "matches_policy": matches_policy,
        "summary": summary,
        "har": har_doc,
        "har_waterfall": {
            "consent_click_ts_ms": 2500,
            "passive_no_click_capture": True,
            "capture_method": capture_method,
            "entries": waterfall_entries[:40],
        },
    }


def static_html_script_and_beacon_scan(
    raw_html: str,
    target_url: str,
    *,
    disclosed_subprocessors: set[str] | list[str] | None = None,
    opt_in_promised: bool = False,
) -> dict[str, Any]:
    """Zero-browser static HTML scanner extracting `<script>`, `<img>`, `<iframe>`, `<link>`, and inline beacons."""
    parsed_target = urlparse(target_url if "://" in target_url else f"https://{target_url}")
    fp_domain = (parsed_target.hostname or target_url).lower().removeprefix("www.")
    base_url = f"{parsed_target.scheme or 'https'}://{parsed_target.hostname or fp_domain}/"

    is_gated, gate_reason = detect_clickwrap_or_challenge_gate(raw_html or "")
    if is_gated:
        return _build_waterfall_and_har_summary(
            target_url=target_url,
            first_party_domain=fp_domain,
            capture_method="static_html_beacon_scan",
            capture_status="CHALLENGE_OR_GATE_DETECTED",
            har_entries=[],
            cookies_observed=[],
            disclosed_subprocessors=disclosed_subprocessors or [],
            opt_in_promised=opt_in_promised,
            gate_reason=gate_reason,
        )

    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    entries: list[dict[str, Any]] = [
        {
            "startedDateTime": now_iso,
            "started_offset_ms": 20,
            "request": {"method": "GET", "url": target_url},
        }
    ]
    seen_urls: set[str] = {target_url}
    offset_cursor = 80

    for _tag_kind, pat in _TAG_URL_PATTERNS:
        for m in pat.finditer(raw_html or ""):
            raw_src = html.unescape(m.group(1).strip())
            if not raw_src or raw_src.startswith(("data:", "javascript:", "mailto:", "about:", "#")):
                continue
            resolved = urljoin(base_url, raw_src).split("#")[0]
            if resolved in seen_urls or not is_safe_public_http_url(resolved):
                continue
            seen_urls.add(resolved)
            entries.append(
                {
                    "startedDateTime": now_iso,
                    "started_offset_ms": offset_cursor,
                    "request": {"method": "GET", "url": resolved},
                }
            )
            offset_cursor += 35

    for _tracker_dom, sig_re, synth_url in _INLINE_TRACKER_SIGNATURES:
        if sig_re.search(raw_html or "") and synth_url not in seen_urls:
            seen_urls.add(synth_url)
            entries.append(
                {
                    "startedDateTime": now_iso,
                    "started_offset_ms": offset_cursor,
                    "request": {"method": "POST", "url": synth_url},
                }
            )
            offset_cursor += 40

    return _build_waterfall_and_har_summary(
        target_url=target_url,
        first_party_domain=fp_domain,
        capture_method="static_html_beacon_scan",
        capture_status="OK",
        har_entries=entries,
        cookies_observed=[],
        disclosed_subprocessors=disclosed_subprocessors or [],
        opt_in_promised=opt_in_promised,
    )


def _probe_headless_chromium() -> tuple[bool, str | None]:
    """Probe once per process whether Playwright Chromium or system Google Chrome launches headless."""
    global _CHROME_PROBE_CACHE
    tried, ok, exe = _CHROME_PROBE_CACHE
    if tried:
        return ok, exe

    if os.environ.get("CARVEOUT_DISABLE_HEADLESS_BROWSER", "").strip().lower() in {"1", "true", "yes"}:
        _CHROME_PROBE_CACHE = (True, False, None)
        return False, None

    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        _CHROME_PROBE_CACHE = (True, False, None)
        return False, None

    candidates: list[str | None] = [None]
    if Path(MACOS_CHROME_EXECUTABLE).exists():
        candidates.append(MACOS_CHROME_EXECUTABLE)

    try:
        with sync_playwright() as p:
            for cand_exe in candidates:
                try:
                    launch_kwargs: dict[str, Any] = {
                        "headless": True,
                        "args": ["--disable-gpu", "--no-first-run", "--no-default-browser-check"],
                        "timeout": 6000,
                    }
                    if cand_exe is not None:
                        launch_kwargs["executable_path"] = cand_exe
                    browser = p.chromium.launch(**launch_kwargs)
                    browser.close()
                    _CHROME_PROBE_CACHE = (True, True, cand_exe)
                    return True, cand_exe
                except Exception:
                    continue
    except Exception:
        pass

    _CHROME_PROBE_CACHE = (True, False, None)
    return False, None


def _capture_with_playwright_chromium(
    target_url: str,
    *,
    executable_path: str | None,
    timeout_ms: int,
    disclosed_subprocessors: set[str] | list[str],
    opt_in_promised: bool,
) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    parsed_target = urlparse(target_url)
    fp_domain = (parsed_target.hostname or "").lower().removeprefix("www.")
    har_entries: list[dict[str, Any]] = []
    cookies_out: list[dict[str, Any]] = []
    page_html = ""
    t0_ms = time.monotonic() * 1000.0

    with sync_playwright() as p:
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": ["--disable-gpu", "--no-first-run", "--no-default-browser-check"],
            "timeout": max(4000, timeout_ms),
        }
        if executable_path is not None:
            launch_kwargs["executable_path"] = executable_path
        browser = p.chromium.launch(**launch_kwargs)
        try:
            context = browser.new_context(
                user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                java_script_enabled=True,
            )
            page = context.new_page()

            def _guard_route(route) -> None:
                r_url = route.request.url
                if r_url.startswith(("data:", "blob:", "about:")):
                    route.continue_()
                    return
                if not is_safe_public_http_url(r_url, require_dns=True):
                    route.abort()
                    return
                route.continue_()

            page.route("**/*", _guard_route)

            def _on_request(req) -> None:
                r_url = req.url
                if not r_url.startswith(("http://", "https://")):
                    return
                elapsed = max(0, int(round(time.monotonic() * 1000.0 - t0_ms)))
                har_entries.append(
                    {
                        "startedDateTime": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "started_offset_ms": elapsed,
                        "request": {
                            "method": req.method.upper(),
                            "url": r_url,
                        },
                    }
                )

            page.on("request", _on_request)
            t0_ms = time.monotonic() * 1000.0
            page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page_html = page.content()

            # Immediately stop without waiting or interacting if an anti-bot challenge or clickwrap NDA gate is detected
            is_gated, gate_reason = detect_clickwrap_or_challenge_gate(page_html)
            if is_gated:
                context.close()
                return _build_waterfall_and_har_summary(
                    target_url=target_url,
                    first_party_domain=fp_domain,
                    capture_method="headless_chromium_playwright",
                    capture_status="CHALLENGE_OR_GATE_DETECTED",
                    har_entries=[],
                    cookies_observed=[],
                    disclosed_subprocessors=disclosed_subprocessors,
                    opt_in_promised=opt_in_promised,
                    gate_reason=gate_reason,
                )

            # Passive 1200ms pre-consent settle — NEVER clicking any banner or control
            page.wait_for_timeout(1200)
            cookies_out = list(context.cookies() or [])
            context.close()
        finally:
            browser.close()

    return _build_waterfall_and_har_summary(
        target_url=target_url,
        first_party_domain=fp_domain,
        capture_method="headless_chromium_playwright",
        capture_status="OK",
        har_entries=har_entries,
        cookies_observed=cookies_out,
        disclosed_subprocessors=disclosed_subprocessors,
        opt_in_promised=opt_in_promised,
    )


def capture_live_pre_consent_wire(
    url: str,
    *,
    timeout_ms: int = 8000,
    disclosed_subprocessors: set[str] | list[str] | None = None,
    opt_in_promised: bool = False,
    raw_homepage_html: str | None = None,
    allow_headless_browser: bool = True,
) -> dict[str, Any]:
    """Capture passive pre-consent network traffic (`consent_click_ts_ms = None`) safely."""
    raw = (url or "").strip()
    target_url = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(target_url)
    fp_domain = (parsed.hostname or raw).lower().strip(".").removeprefix("www.")

    # 1. Hard SSRF check on scheme, IP literals, localhost, .local, .internal, and private DNS
    if not is_safe_public_http_url(target_url, require_dns=False):
        return _build_waterfall_and_har_summary(
            target_url=target_url,
            first_party_domain=fp_domain or "blocked",
            capture_method="ssrf_guard",
            capture_status="BLOCKED_UNSAFE_URL",
            har_entries=[],
            cookies_observed=[],
            disclosed_subprocessors=disclosed_subprocessors or [],
            opt_in_promised=opt_in_promised,
        )

    # 2. If pre-fetched HTML already shows an anti-bot or NDA gate, abort immediately without launching any browser
    if raw_homepage_html is not None:
        is_pre_gated, _pre_kind, _pre_reason = classify_access_gate(raw_homepage_html, url=target_url)
        if is_pre_gated or not allow_headless_browser:
            return static_html_script_and_beacon_scan(
                raw_homepage_html,
                target_url,
                disclosed_subprocessors=disclosed_subprocessors,
                opt_in_promised=opt_in_promised,
            )

    # 3. Require live DNS resolution to global public IP(s) before opening any socket or headless browser
    if not is_safe_public_http_url(target_url, require_dns=True):
        if raw_homepage_html is not None:
            return static_html_script_and_beacon_scan(
                raw_homepage_html,
                target_url,
                disclosed_subprocessors=disclosed_subprocessors,
                opt_in_promised=opt_in_promised,
            )
        return _build_waterfall_and_har_summary(
            target_url=target_url,
            first_party_domain=fp_domain,
            capture_method="dns_precheck",
            capture_status="UNREACHABLE_HOST",
            har_entries=[],
            cookies_observed=[],
            disclosed_subprocessors=disclosed_subprocessors or [],
            opt_in_promised=opt_in_promised,
        )

    # 4. Primary capture: Headless Chromium via Playwright (or macOS Google Chrome executable fallback)
    if allow_headless_browser:
        can_launch, chrome_exe = _probe_headless_chromium()
        if can_launch:
            try:
                return _capture_with_playwright_chromium(
                    target_url,
                    executable_path=chrome_exe,
                    timeout_ms=timeout_ms,
                    disclosed_subprocessors=disclosed_subprocessors or [],
                    opt_in_promised=opt_in_promised,
                )
            except Exception:
                pass

    # 5. Graceful zero-browser fallback: fetch homepage HTML over safe public HTTPS and scan tags/beacons
    html_blob = raw_homepage_html
    if html_blob is None:
        try:
            opener = urllib.request.build_opener(_SafePublicRedirectHandler())
            req = urllib.request.Request(
                target_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CarveoutPolicyAuditor/1.0)"},
            )
            with opener.open(req, timeout=max(2.0, timeout_ms / 1000.0)) as resp:
                resp_status = int(getattr(resp, "status", 200))
                if resp_status >= 400:
                    is_g, _gk, g_reason = classify_access_gate("", http_status=resp_status, url=target_url)
                    return _build_waterfall_and_har_summary(
                        target_url=target_url,
                        first_party_domain=fp_domain,
                        capture_method="static_html_beacon_scan",
                        capture_status="CHALLENGE_OR_GATE_DETECTED" if is_g else f"HTTP_{resp_status}",
                        har_entries=[],
                        cookies_observed=[],
                        disclosed_subprocessors=disclosed_subprocessors or [],
                        opt_in_promised=opt_in_promised,
                        gate_reason=g_reason,
                    )
                html_blob = resp.read(350_000).decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as http_err:
            err_code = int(http_err.code)
            err_body = ""
            try:
                err_body = http_err.read(65536).decode("utf-8", errors="ignore")
            except Exception:
                err_body = ""
            is_g, _gk, g_reason = classify_access_gate(err_body, http_status=err_code, url=target_url)
            return _build_waterfall_and_har_summary(
                target_url=target_url,
                first_party_domain=fp_domain,
                capture_method="static_html_beacon_scan",
                capture_status="CHALLENGE_OR_GATE_DETECTED" if is_g else f"HTTP_{err_code}",
                har_entries=[],
                cookies_observed=[],
                disclosed_subprocessors=disclosed_subprocessors or [],
                opt_in_promised=opt_in_promised,
                gate_reason=g_reason,
            )
        except Exception:
            return _build_waterfall_and_har_summary(
                target_url=target_url,
                first_party_domain=fp_domain,
                capture_method="static_html_beacon_scan",
                capture_status="UNREACHABLE_HOST",
                har_entries=[],
                cookies_observed=[],
                disclosed_subprocessors=disclosed_subprocessors or [],
                opt_in_promised=opt_in_promised,
            )

    return static_html_script_and_beacon_scan(
        html_blob,
        target_url,
        disclosed_subprocessors=disclosed_subprocessors,
        opt_in_promised=opt_in_promised,
    )


__all__ = [
    "MACOS_CHROME_EXECUTABLE",
    "capture_live_pre_consent_wire",
    "extract_disclosed_subprocessors_from_bundle",
    "static_html_script_and_beacon_scan",
]
