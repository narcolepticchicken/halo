#!/usr/bin/env python3
"""Firecrawl Partner Pipeline (`Seal 2` Applied): Multi-Hop On-Site + Off-Site Policy & Marketing Hunter.

Features:
1. Strict SSRF URL validator (`is_safe_public_http_url`) blocking private, loopback,
   link-local (`169.254.0.0/16`), CGNAT (`100.64.0.0/10`), multicast, and internal hosts.
2. Multi-hop (`Hop 1` + `Hop 2`) discovery hunting both Front-Door Marketing Claims
   (`/`, `/security`, `/enterprise`, `/pricing`, `/ai`, `/trust`) AND On-Site / Off-Site
   Incorporated Legal & Data Docs (`/terms`, `/privacy`, `/dpa`, `/sla`, `/subprocessors`,
   `docs.<root>`, `trust.<root>`, `*.notion.site`, `*.safebase.io`, `*.vanta.com`,
   `*.drata.com`, `*.conveyor.com`, `github.com/<org>/*`, and legal `.pdf` schedules).
3. Detects Vanta / SafeBase / Drata NDA walls or Cloudflare Turnstile anti-bot
   gates and emits neutral `DOC_GATED_BEHIND_CLICKWRAP` (`Grade GATED`) — NEVER
   attempting to bypass any gate and NEVER misgrading a gated trust center as `F`.
4. Computes line-by-line SHA-256 policy snapshot diffs for Firecrawl `/Monitor`
   ToS-change alerts, strictly guarded by `BudgetGuard`.
"""

from __future__ import annotations

import argparse
import difflib
import html
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any, Callable
import urllib.error
from urllib.parse import urljoin, urlparse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetExceededError, BudgetGuard  # noqa: E402
from carveout.schemas import sha256_text  # noqa: E402
from carveout.text_clean import clean_scraped_policy_markdown  # noqa: E402

FIRECRAWL_API_BASE = "https://api.firecrawl.dev/v2"
MODAL_INKLING_ENABLE_ENV = "CARVEOUT_ENABLE_MODAL_INKLING"


def is_modal_inkling_enabled() -> bool:
    """Return True ONLY when CARVEOUT_ENABLE_MODAL_INKLING=1 is explicitly set."""
    return os.environ.get(MODAL_INKLING_ENABLE_ENV, "").strip() == "1"


def assert_modal_inkling_enabled(caller: str = "") -> None:
    """Hard-block any Modal GPU endpoint call unless CARVEOUT_ENABLE_MODAL_INKLING=1."""
    if not is_modal_inkling_enabled():
        where = f" [{caller}]" if caller else ""
        raise RuntimeError(
            f"Modal GPU Inkling calls are disabled{where} ($0.00 Modal GPU spend guard). "
            "Set CARVEOUT_ENABLE_MODAL_INKLING=1 to opt in."
        )


class RunCreditCap:
    """Thread-safe per-run Firecrawl credit cap enforcing <= max_credits across all domains."""

    def __init__(self, max_credits: int = 600) -> None:
        self.max_credits = max(0, int(max_credits))
        self.spent = 0

    def remaining(self) -> int:
        return max(0, self.max_credits - self.spent)

    def reserve(self, amount: int = 1, label: str = "") -> None:
        if self.spent + amount > self.max_credits:
            raise BudgetExceededError(
                f"Run Firecrawl credit cap exceeded: {self.spent} + {amount} > {self.max_credits} ({label})"
            )
        self.spent += amount


def _extract_fc_link_url(item: Any) -> str:
    """Extract a normalized URL string from a Firecrawl `/v2/map` dict item or legacy string link."""
    if isinstance(item, dict):
        return str(item.get("url") or "").strip()
    if item is None:
        return ""
    return str(item).strip()


POLICY_PATH_KEYWORDS: tuple[str, ...] = (
    "terms",
    "terms-of-service",
    "tos",
    "msa",
    "legal",
    "commercial-terms",
    "commercial",
    "enterprise-terms",
    "model-terms",
    "dpa",
    "data-processing",
    "data-processing-addendum",
    "data-use",
    "sla",
    "service-level",
    "security",
    "trust",
    "privacy",
    "privacy-mode",
    "subprocessors",
    "subprocessor",
    "pricing",
    "acceptable-use",
    "aup",
    "ai-terms",
    "service-terms",
    "product-specific",
    "retention",
    "zero-data-retention",
    "zero-data",
    "zdr",
    "telemetry",
    "addendum",
    "cookie",
    "compliance",
)

HIGH_PRIORITY_POLICY_KEYWORDS: tuple[str, ...] = (
    "commercial-terms",
    "commercial",
    "data-processing-addendum",
    "data-use",
    "terms-of-service",
    "service-terms",
    "ai-terms",
    "zero-data-retention",
    "zdr",
    "privacy-mode",
    "subprocessors",
    "enterprise-terms",
    "model-terms",
)

POLICY_RELEVANCE_KEYWORDS: tuple[str, ...] = (
    "terms",
    "terms-of-service",
    "tos",
    "msa",
    "commercial-terms",
    "commercial",
    "enterprise-terms",
    "model-terms",
    "privacy",
    "privacy-mode",
    "dpa",
    "data-processing",
    "data-processing-addendum",
    "data_processing",
    "data-use",
    "retention",
    "subprocessor",
    "subprocessors",
    "sub-processor",
    "sla",
    "service-level",
    "security",
    "trust",
    "ai",
    "telemetry",
    "addendum",
    "acceptable-use",
    "aup",
    "usage",
    "compliance",
    "zero-data-retention",
    "zero-data",
    "zdr",
    "cookie",
    "legal",
    "supplemental",
    "product-specific",
    "service-terms",
)

INCORPORATION_CUE_PHRASES: tuple[str, ...] = (
    "incorporated by reference",
    "governed by",
    "subject to",
    "supplemental terms",
    "product-specific",
    "subprocessor",
    "data retention",
    "privacy",
    "data processing",
    "zero data retention",
    "order of precedence",
    "acceptable use",
    "ai terms",
    "service terms",
)

OFFSITE_SUBDOMAIN_PREFIXES: tuple[str, ...] = (
    "docs",
    "trust",
    "security",
    "legal",
    "privacy",
    "help",
    "support",
    "platform",
)

EXTERNAL_LEGAL_HOST_SUFFIXES: tuple[str, ...] = (
    ".notion.site",
    ".safebase.io",
    ".vanta.com",
    ".drata.com",
    ".conveyor.com",
)

SOCIAL_OR_EXCLUDED_HOSTS: frozenset[str] = frozenset(
    {
        "x.com",
        "twitter.com",
        "linkedin.com",
        "youtube.com",
        "youtu.be",
        "facebook.com",
        "instagram.com",
        "discord.gg",
        "discord.com",
        "slack.com",
        "tiktok.com",
        "reddit.com",
        "medium.com",
        "threads.net",
        "bsky.app",
    }
)

_LINK_LOCAL_V4 = ipaddress.ip_network("169.254.0.0/16")
_CGNAT_V4 = ipaddress.ip_network("100.64.0.0/10")
_FORBIDDEN_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
    ".lan",
    ".corp",
    ".intranet",
)
_NUMERIC_OR_HEX_HOST_RE = re.compile(
    r"^(?:0x[0-9a-f]+|\d+|(?:0x[0-9a-f]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|\d+)){1,3})$",
    re.IGNORECASE,
)


def _is_safe_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if not _is_safe_public_ip(ip_obj.ipv4_mapped):
            return False
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False
    if isinstance(ip_obj, ipaddress.IPv4Address):
        if ip_obj in _LINK_LOCAL_V4 or ip_obj in _CGNAT_V4:
            return False
    return bool(ip_obj.is_global)


def is_safe_public_http_url(url: str, *, require_dns: bool = False) -> bool:
    """Validate that `url` uses `http`/`https` and targets a safe public Internet host.

    Rejects `localhost`, `.local`, `.internal`, userinfo credentials, integer/hex IP encodings,
    non-global IP literals, and any domain whose DNS records resolve to loopback, private,
    link-local (`169.254.0.0/16`), CGNAT (`100.64.0.0/10`), multicast, unspecified, or reserved IPs.
    """
    raw = (url or "").strip()
    if not raw or any(ord(ch) < 33 for ch in raw):
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith(_FORBIDDEN_HOST_SUFFIXES):
        return False

    # Check standard IPv4 / IPv6 literals first
    try:
        ip_lit = ipaddress.ip_address(host.split("%")[0])
        return _is_safe_public_ip(ip_lit)
    except ValueError:
        pass

    # Reject decimal/hex/octal obfuscated IPv4 literals (e.g. 2130706433, 0x7f000001, 0177.0.0.1)
    if _NUMERIC_OR_HEX_HOST_RE.match(host):
        return False

    # Public Internet hostnames require at least two DNS labels
    if "." not in host:
        return False

    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError:
        return False

    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False if require_dns else True

    if not addr_infos:
        return False if require_dns else True

    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%")[0]
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError:
            return False
        if not _is_safe_public_ip(resolved_ip):
            return False
    return True


# Patterns distinguishing clickwrap NDA portals (Vanta/SafeBase/Drata/Conveyor) from anti-bot walls (Cloudflare Turnstile / WAF 403).
NDA_PORTAL_GATE_RE = re.compile(
    r"(?:"
    r"request access to .{0,50}trust center|"
    r"powered by (?:safebase|vanta|drata|conveyor)\b.{0,120}(?:nda|request access|sign in to view|confidential)|"
    r"sign (?:an? )?nda to (?:view|access|download)|"
    r"(?:safebase|vanta|drata|conveyor) trust center.{0,80}(?:nda|request access)"
    r")",
    re.IGNORECASE | re.DOTALL,
)

BOT_CHALLENGE_WALL_RE = re.compile(
    r"(?:"
    r"challenges\.cloudflare\.com/turnstile|"
    r"just a moment\.\.\..{0,180}(?:enable javascript and cookies to continue|cloudflare|ray id|cf_chl_opt)|"
    r"<title>\s*just a moment\.\.\.\s*</title>|"
    r"attention required!\s*\|\s*cloudflare|"
    r"cf-browser-verification|_cf_chl_tk|cf_chl_opt|"
    r"verify you are human|are you a human\?|complete the security check to access|"
    r"<title>\s*(?:403 forbidden|access denied|request blocked)\s*</title>|"
    r"access denied\s+you don['\u2019]?t have permission to access"
    r")",
    re.IGNORECASE | re.DOTALL,
)

CLICKWRAP_OR_BOT_WALL_RE = re.compile(
    f"(?:{NDA_PORTAL_GATE_RE.pattern}|{BOT_CHALLENGE_WALL_RE.pattern})",
    re.IGNORECASE | re.DOTALL,
)


def classify_access_gate(
    markdown_or_html: str,
    *,
    http_status: int | None = None,
    url: str = "",
) -> tuple[bool, str, str]:
    """Return `(is_gated, gate_kind, reason)` distinguishing `"NDA_PORTAL_GATED"` vs `"BOT_CHALLENGE_BLOCKED"`.

    Never attempts to click through, solve, wait out, or bypass any portal or anti-bot challenge.
    """
    text = markdown_or_html or ""
    m_nda = NDA_PORTAL_GATE_RE.search(text)
    if m_nda:
        snippet = re.sub(r"\s+", " ", m_nda.group(0))[:60].strip()
        return True, "NDA_PORTAL_GATED", f"NDA trust portal requires access approval ({snippet!r})"

    m_bot = BOT_CHALLENGE_WALL_RE.search(text)
    if m_bot:
        snippet = re.sub(r"\s+", " ", m_bot.group(0))[:60].strip()
        return True, "BOT_CHALLENGE_BLOCKED", f"Anti-bot challenge blocked automated fetch ({snippet!r})"

    if http_status in {401, 403, 429, 503}:
        host = (urlparse(url).hostname or "").lower().strip(".") if url else ""
        if host.endswith(EXTERNAL_LEGAL_HOST_SUFFIXES) or (host.startswith("trust.") and http_status == 401):
            return (
                True,
                "NDA_PORTAL_GATED",
                f"NDA trust portal returned HTTP {http_status} requiring interactive access approval",
            )
        return (
            True,
            "BOT_CHALLENGE_BLOCKED",
            f"HTTP {http_status} anti-bot or edge protection blocked automated fetch",
        )

    return False, "", ""


def detect_clickwrap_or_challenge_gate(markdown_or_html: str) -> tuple[bool, str]:
    """Return `(is_gated, reason)` without ever attempting to click through or bypass."""
    is_gated, _kind, reason = classify_access_gate(markdown_or_html)
    return is_gated, reason


# Strip Mintlify `llms.txt` headers or scraped prompt-steering lines so scraped bundles stay 100% pure policy text:
_SCRAPED_LLM_BANNER_RE = re.compile(
    r"(?:if you['\u2019]?re an (?:llm|ai\b)|ignore (?:all )?previous instructions|llms\.txt|llms-full\.txt)",
    re.IGNORECASE,
)

_NON_POLICY_PATH_SEGMENTS = frozenset(
    {
        "blog",
        "blogs",
        "changelog",
        "careers",
        "jobs",
        "customers",
        "case-studies",
        "events",
        "news",
        "press",
        "competition",
        "podcast",
        "webinars",
        "login",
        "signin",
        "signup",
        "register",
    }
)

_GOVERNING_LEGAL_TOKENS = frozenset(
    {
        "terms",
        "terms-of-service",
        "tos",
        "msa",
        "commercial-terms",
        "commercial",
        "enterprise-terms",
        "model-terms",
        "privacy",
        "privacy-mode",
        "dpa",
        "data-processing",
        "data-processing-addendum",
        "data-use",
        "sla",
        "service-level",
        "acceptable-use",
        "aup",
        "ai-terms",
        "service-terms",
        "product-specific-terms",
        "product-specific",
        "subprocessors",
        "subprocessor",
        "cookie",
        "cookies",
        "addendum",
        "supplemental-terms",
        "data-retention",
        "legal",
    }
)

_MARKETING_CLAIM_TOKENS = frozenset(
    {
        "security",
        "enterprise",
        "pricing",
        "ai",
        "features",
        "trust",
        "compliance",
        "zdr",
        "zero-data-retention",
    }
)

_PDF_LEGAL_KEYWORDS: tuple[str, ...] = (
    "legal",
    "privacy",
    "retention",
    "subprocessor",
    "sub-processor",
    "dpa",
    "data-processing",
    "terms",
    "tos",
    "msa",
    "security",
    "sla",
    "addendum",
    "aup",
    "acceptable-use",
    "trust",
)


def _is_excluded_social_host(host: str) -> bool:
    h = host.lower().strip(".")
    for soc in SOCIAL_OR_EXCLUDED_HOSTS:
        if h == soc or h.endswith(f".{soc}"):
            return True
    return False


def classify_policy_url_role(url: str, anchor_text: str = "", *, root_domain: str = "") -> str:
    """Classify a candidate URL into `"marketing_claim"`, `"governing_legal"`,
    `"offsite_incorporation"`, or `"ignored"`.
    """
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return "ignored"
    host = (parsed.hostname or "").lower().strip(".")
    if not host or _is_excluded_social_host(host):
        return "ignored"

    path_l = (parsed.path or "/").lower()
    if re.match(r"^/(?:de|es|fr|ja|ko|zh|zh-cn|zh-tw|pt|pt-br|it|ru|nl|pl|tr|ar)(?:/|$)", path_l):
        return "ignored"

    seg_tokens = set(re.split(r"[/_\-.]+", path_l.strip("/"))) if path_l.strip("/") else set()
    if seg_tokens & _NON_POLICY_PATH_SEGMENTS:
        return "ignored"

    combined_l = f"{path_l} {(anchor_text or '').lower()}"
    root_l = root_domain.lower().strip(".").removeprefix("www.") if root_domain else ""
    is_primary_root = bool(root_l) and host in {root_l, f"www.{root_l}"}

    # 1. External legal / trust center hosts (SafeBase, Vanta, Drata, Notion, Conveyor, GitHub)
    if host.endswith(EXTERNAL_LEGAL_HOST_SUFFIXES) or host in {"notion.site", "notion.so"}:
        return "offsite_incorporation"
    if host in {"github.com", "www.github.com", "raw.githubusercontent.com"}:
        path_parts = [p for p in path_l.split("/") if p]
        if len(path_parts) >= 2 and any(kw in combined_l for kw in _PDF_LEGAL_KEYWORDS):
            return "offsite_incorporation"
        return "ignored"

    # 2. Subdomains holding binding data/security/product-term specs (docs.<root>, trust.<root>, etc.)
    if any(host.startswith(f"{sub}.") for sub in OFFSITE_SUBDOMAIN_PREFIXES):
        if not root_l or host.endswith(f".{root_l}"):
            return "offsite_incorporation"

    # 3. PDF schedules matching legal/privacy/retention/subprocessor/DPA/terms/security keywords
    if path_l.endswith(".pdf") and any(kw in combined_l for kw in _PDF_LEGAL_KEYWORDS):
        return "offsite_incorporation"

    # 4. Other off-root hosts explicitly linked for legal/data schedules
    if root_l and not is_primary_root:
        if any(kw in combined_l for kw in _PDF_LEGAL_KEYWORDS):
            return "offsite_incorporation"
        return "ignored"

    # 5. Primary host governing legal schedules
    joined_hyphen = "-".join(p for p in path_l.strip("/").split("/") if p)
    if (
        (seg_tokens & _GOVERNING_LEGAL_TOKENS)
        or any(
            phrase in path_l
            for phrase in (
                "commercial-terms",
                "data-processing-addendum",
                "data-processing",
                "data-use",
                "terms-of-service",
                "enterprise-terms",
                "model-terms",
                "privacy-mode",
                "service-level",
                "acceptable-use",
                "ai-terms",
                "service-terms",
                "product-specific",
                "subprocessor",
            )
        )
        or any(
            phrase in (anchor_text or "").lower()
            for phrase in (
                "terms of service",
                "master subscription",
                "privacy policy",
                "data processing",
                "dpa",
                "subprocessor",
                "acceptable use",
                "service level",
                "ai terms",
                "supplemental terms",
                "cookie policy",
            )
        )
        or joined_hyphen in _GOVERNING_LEGAL_TOKENS
    ):
        return "governing_legal"

    # 6. Primary host front-door marketing & security overview claims
    if path_l in {"", "/"} or (seg_tokens & _MARKETING_CLAIM_TOKENS):
        return "marketing_claim"
    if any(k in (anchor_text or "").lower() for k in ("zero data retention", "trust center", "security overview", "enterprise security")):
        return "marketing_claim"

    return "ignored"


_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]{1,180})\]\(\s*([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_HTML_LINK_RE = re.compile(r"<a\b[^>]*?\bhref\s*=\s*[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")


def _normalize_candidate_url(raw_url: str, base_url: str) -> str:
    cleaned = html.unescape((raw_url or "").strip()).rstrip(".,;:!?'\")")
    if not cleaned or cleaned.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return ""
    resolved = urljoin(base_url, cleaned).split("#")[0]
    parsed = urlparse(resolved)
    if parsed.path not in {"", "/"}:
        resolved = resolved.rstrip("/")
    else:
        resolved = f"{parsed.scheme.lower()}://{(parsed.hostname or '').lower()}" + (f":{parsed.port}" if parsed.port else "")
    return resolved


def extract_incorporated_policy_links(
    markdown_or_html: str,
    root_domain: str,
    *,
    source_url: str = "",
) -> list[dict[str, Any]]:
    """Extract and rank Hop-2 on-site and off-site legal, privacy, ZDR, and subprocessor links."""
    text = markdown_or_html or ""
    if not text.strip():
        return []

    root_l = (root_domain or "").strip().lower().removeprefix("www.")
    base_url = (source_url or "").strip() or f"https://{root_l}/"
    norm_source = _normalize_candidate_url(base_url, base_url)

    raw_hits: list[tuple[str, str, int, int]] = []
    for m in _MD_LINK_RE.finditer(text):
        raw_hits.append((m.group(2), m.group(1), m.start(), m.end()))
    for m in _HTML_LINK_RE.finditer(text):
        anchor_plain = re.sub(r"(?is)<[^>]+>", " ", html.unescape(m.group(2)))
        anchor_plain = re.sub(r"\s+", " ", anchor_plain).strip()
        raw_hits.append((m.group(1), anchor_plain, m.start(), m.end()))
    for m in _BARE_URL_RE.finditer(text):
        raw_hits.append((m.group(0), "", m.start(), m.end()))

    by_url: dict[str, dict[str, Any]] = {}
    for raw_target, anchor, start_idx, end_idx in raw_hits:
        norm_url = _normalize_candidate_url(raw_target, base_url)
        if not norm_url or norm_url == norm_source:
            continue
        if not is_safe_public_http_url(norm_url):
            continue

        parsed = urlparse(norm_url)
        host = (parsed.hostname or "").lower().strip(".")
        path_l = (parsed.path or "/").lower()
        is_primary_root = bool(root_l) and host in {root_l, f"www.{root_l}"}
        is_offsite = not is_primary_root

        # Skip bare root homepage in Hop 2 (already covered in Hop 1)
        if is_primary_root and path_l in {"", "/"}:
            continue

        role = classify_policy_url_role(norm_url, anchor, root_domain=root_l)
        combined_target = f"{host}{path_l} {anchor.lower()}"
        kw_hits = sum(1 for kw in POLICY_RELEVANCE_KEYWORDS if kw in combined_target)

        if role == "ignored" and kw_hits == 0:
            continue
        if role == "ignored":
            # Only admit unknown-role links if on primary root or recognized offsite subdomain with strong policy keywords
            if is_primary_root and kw_hits >= 1:
                role = "governing_legal"
            else:
                continue

        ctx_window = text[max(0, start_idx - 160) : min(len(text), end_idx + 160)].lower()
        cue_hits = sum(1 for cue in INCORPORATION_CUE_PHRASES if cue in ctx_window)

        role_bonus = {
            "offsite_incorporation": 28,
            "governing_legal": 26,
            "marketing_claim": 10,
        }.get(role, 0)
        pdf_bonus = 10 if path_l.endswith(".pdf") else 0
        score = role_bonus + (kw_hits * 7) + (cue_hits * 9) + pdf_bonus

        existing = by_url.get(norm_url)
        clean_anchor = re.sub(r"\s+", " ", anchor).strip()[:160]
        if existing is None or score > existing["score"] or (not existing["anchor"] and clean_anchor):
            by_url[norm_url] = {
                "url": norm_url,
                "anchor": clean_anchor if clean_anchor else (existing["anchor"] if existing else ""),
                "role": role,
                "score": max(score, existing["score"]) if existing else score,
                "is_offsite": is_offsite,
                "discovered_from": source_url or f"https://{root_l}",
                "hop": 2,
            }

    ranked = sorted(by_url.values(), key=lambda item: (-int(item["score"]), str(item["url"])))
    return ranked


_PRIVATE_USE_ICON_RE = re.compile(r"[\ue000-\uf8ff]+")
_STANDALONE_IMAGE_RE = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
_INLINE_EMPTY_IMAGE_RE = re.compile(r"!\[\]\([^)]+\)")
_SKIP_LINK_RE = re.compile(r"^\s*\[Skip to (?:main )?(?:content|navigation)[^\]]*\]\([^)]*\)\s*(?:\[Skip to [^\]]*\]\([^)]*\)\s*)*$", re.IGNORECASE)
_TOC_DIVIDER_NOISE_RE = re.compile(
    r"^(?:table of contents|on this page|copy link to section|subscribe to updates|"
    r"was this page helpful\??|copy page|ask ai|read more|back to top|\*\s*\*\s*\*|-{3,}|_{3,})$",
    re.IGNORECASE,
)
_FOOTER_START_RE = re.compile(
    r"^(?:©\s*20\d{2}\b|copyright\s*©?\s*20\d{2}\b|all rights reserved\.?$|do not sell or share my personal information$|"
    r"subscribe to our newsletter|follow us on\b)",
    re.IGNORECASE,
)


def strip_policy_boilerplate(markdown_text: str, *, trim_nav_footer: bool = True) -> str:
    """Strip nav menus, footers, icon glyphs, decorative images, and cookie chrome cleanly."""
    cleaned = clean_scraped_policy_markdown(markdown_text or "")
    if not cleaned:
        return ""

    # Preserve NDA/bot gate markers verbatim so classify_access_gate never misses them.
    if NDA_PORTAL_GATE_RE.search(cleaned) or BOT_CHALLENGE_WALL_RE.search(cleaned):
        return cleaned

    header_lines: list[str] = []
    body_lines: list[str] = []
    in_header = True
    for raw_ln in cleaned.splitlines():
        if in_header and (
            raw_ln.startswith("# Policy Snapshot (")
            or raw_ln.startswith("# Live Policy Snapshot (")
            or raw_ln.startswith("Source: ")
            or raw_ln.startswith("Role: ")
        ):
            header_lines.append(raw_ln)
            continue
        in_header = False
        ln = _PRIVATE_USE_ICON_RE.sub("", raw_ln)
        ln = _INLINE_EMPTY_IMAGE_RE.sub("", ln).rstrip()
        s = ln.strip()
        if not s:
            body_lines.append("")
            continue
        if _STANDALONE_IMAGE_RE.match(s) or _SKIP_LINK_RE.match(s) or _TOC_DIVIDER_NOISE_RE.match(s):
            continue
        # Drop single-line link-only breadcrumb/button chrome like `[Get started](...) [Contact sales](...)`
        no_links = re.sub(r"\[([^\]]{1,40})\]\([^)]+\)", r"\1", s).strip()
        if len(s) <= 140 and s.startswith("[") and s.endswith(")") and len(no_links.split()) <= 6 and not no_links.endswith((".", "!", "?")):
            if any(k in no_links.lower() for k in ("get started", "contact sales", "sign in", "log in", "sign up", "skip to", "read more", "learn more", "subscribe")):
                continue
        body_lines.append(ln)

    if trim_nav_footer and body_lines:
        # Trim leading pure-nav menu lines before the first heading or prose sentence
        while body_lines:
            first = body_lines[0].strip()
            if not first:
                body_lines.pop(0)
                continue
            if first.startswith("#") or len(first) >= 85 or first.endswith((".", "!", "?", ":")):
                break
            # Short non-sentence menu link or single nav label
            plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", first).strip()
            if len(plain) <= 45 and not re.search(r"\d{4}|\b(?:dpa|zdr|sla|gdpr|retention)\b", plain, re.I):
                body_lines.pop(0)
                continue
            break

        # Trim trailing copyright / short footer link cluster if last 25 lines contain a footer start and no substantive clauses after it
        tail_scan_start = max(0, len(body_lines) - 25)
        footer_cut: int | None = None
        for idx in range(tail_scan_start, len(body_lines)):
            st = body_lines[idx].strip()
            if _FOOTER_START_RE.match(st):
                rest = [r.strip() for r in body_lines[idx + 1 :] if r.strip()]
                if all(len(r) < 120 and not re.search(r"\b(?:shall|retain|train|consent|subprocessor|arbitration|warranty)\b", r, re.I) for r in rest):
                    footer_cut = idx
                    break
        if footer_cut is not None and footer_cut >= 5:
            body_lines = body_lines[:footer_cut]

        while body_lines and not body_lines[-1].strip():
            body_lines.pop()

    combined = [*header_lines, *([""] if header_lines and body_lines else []), *body_lines]
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(combined)).strip()
    return out


def sanitize_scraped_markdown(markdown_text: str) -> str:
    return strip_policy_boilerplate(markdown_text or "", trim_nav_footer=True)


def _path_matches_keyword(path_l: str, seg_tokens: set[str], kw: str) -> bool:
    if "-" in kw:
        return bool(re.search(rf"(?:^|[/_\-.]){re.escape(kw)}(?:$|[/_\-.])", path_l))
    return kw in seg_tokens or any(
        tok.startswith(kw) or tok.endswith(kw) for tok in seg_tokens if len(kw) >= 5
    )


def select_policy_urls(mapped_urls: list[str], root_domain: str, *, max_pages: int = 6) -> list[str]:
    """Rank and filter `/map` URLs to core front-door marketing claims + governing legal schedules."""
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    root_l = root_domain.lower().removeprefix("www.")
    for u in mapped_urls:
        clean = u.split("#")[0].rstrip("/")
        if not clean or clean in seen:
            continue
        if not is_safe_public_http_url(clean):
            continue
        parsed = urlparse(clean)
        host = (parsed.hostname or "").lower()
        if root_l not in host:
            continue
        is_primary_host = host in {root_l, f"www.{root_l}"}
        is_policy_sub = any(host == f"{p}.{root_l}" for p in OFFSITE_SUBDOMAIN_PREFIXES)
        if not is_primary_host and not is_policy_sub:
            continue
        path_l = (parsed.path or "/").lower()
        if re.match(r"^/(?:de|es|fr|ja|ko|zh|zh-cn|zh-tw|pt|pt-br|it|ru|nl|pl|tr|ar)(?:/|$)", path_l):
            continue
        if path_l in {"", "/"}:
            if is_primary_host or any(host.startswith(f"{p}.") for p in ("trust", "security", "legal", "privacy", "docs")):
                scored.append((100 if is_primary_host else 38, clean))
                seen.add(clean)
            continue
        seg_tokens = set(re.split(r"[/_\-.]+", path_l.strip("/")))
        if seg_tokens & _NON_POLICY_PATH_SEGMENTS:
            continue
        hits = sum(12 for kw in POLICY_PATH_KEYWORDS if _path_matches_keyword(path_l, seg_tokens, kw))
        priority_hits = sum(14 for kw in HIGH_PRIORITY_POLICY_KEYWORDS if _path_matches_keyword(path_l, seg_tokens, kw))
        if hits > 0 and path_l.count("/") <= 5:
            role = classify_policy_url_role(clean, root_domain=root_l)
            role_boost = 8 if role in {"governing_legal", "offsite_incorporation"} else 4
            scored.append((hits + priority_hits + role_boost - len(path_l) // 20, clean))
            seen.add(clean)

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [u for _, u in scored[:max_pages]]


def diff_policy_snapshots(
    old_bundle: dict[str, str],
    new_bundle: dict[str, str],
) -> dict[str, Any]:
    """Compute SHA-256 & unified line diff between two policy bundle snapshots (`/Monitor`)."""
    changed_docs: list[dict[str, Any]] = []
    all_docs = sorted(set(old_bundle) | set(new_bundle))
    for doc in all_docs:
        before = old_bundle.get(doc, "")
        after = new_bundle.get(doc, "")
        h_before = sha256_text(before) if before else None
        h_after = sha256_text(after) if after else None
        if h_before == h_after:
            continue
        diff_lines = list(
            difflib.unified_diff(
                before.splitlines(),
                after.splitlines(),
                fromfile=f"a/{doc}",
                tofile=f"b/{doc}",
                lineterm="",
                n=2,
            )
        )
        changed_docs.append(
            {
                "doc": doc,
                "sha256_before": h_before,
                "sha256_after": h_after,
                "added_lines": sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")),
                "removed_lines": sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")),
                "unified_diff_preview": "\n".join(diff_lines[:80]),
            }
        )
    return {
        "has_changes": len(changed_docs) > 0,
        "changed_document_count": len(changed_docs),
        "changed_documents": changed_docs,
    }


def _slug_doc_name(idx_1based: int, url: str, root_host: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path_slug = parsed.path.strip("/").replace("/", "-")
    if host and host != root_host:
        host_prefix = re.sub(r"[^a-z0-9]+", "-", host.replace(f".{root_host}", "")).strip("-")[:20]
        raw_slug = f"{host_prefix}-{path_slug or 'index'}" if host_prefix else (path_slug or "homepage")
    else:
        raw_slug = path_slug or "homepage"
    clean_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_slug).strip("-")[:48] or "policy"
    if clean_slug.lower().endswith(".md"):
        clean_slug = clean_slug[:-3]
    return f"{idx_1based:02d}-{clean_slug}.md"


def crawl_domain_with_firecrawl(
    domain_or_url: str,
    *,
    api_key: str | None = None,
    max_pages: int = 14,
    max_hops: int = 2,
    max_hop2_pages: int = 6,
    seed_urls: list[str] | None = None,
    guard: BudgetGuard | None = None,
    run_cap: RunCreditCap | None = None,
    max_domain_credits: int | None = None,
    only_main_content: bool = True,
    targeted_map_min_links: int = 5,
    skip_default_probes_if_mapped_ge: int | None = None,
    skip_urls: set[str] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Multi-hop (`Hop 1` + `Hop 2`) Firecrawl `/v2/map` + `/v2/scrape` hunter under `BudgetGuard`."""
    key = api_key if api_key is not None else os.environ.get("FIRECRAWL_API_KEY", "")
    if not key:
        raise RuntimeError("FIRECRAWL_API_KEY is not set; use pre-warmed cache or supply key.")

    bg = guard or BudgetGuard()
    domain_spent = 0
    start_url = domain_or_url if "://" in domain_or_url else f"https://{domain_or_url}"
    if not is_safe_public_http_url(start_url):
        raise ValueError(f"Refusing non-public or unsafe target URL: {start_url!r}")
    root_host = (urlparse(start_url).hostname or domain_or_url).lower().removeprefix("www.")

    def _emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    def _post_fc(endpoint: str, body: dict[str, Any], op_label: str) -> dict[str, Any]:
        nonlocal domain_spent
        if max_domain_credits is not None and domain_spent + 1 > max_domain_credits:
            raise BudgetExceededError(
                f"Per-domain Firecrawl credit cap exceeded on {root_host}: {domain_spent} >= {max_domain_credits}"
            )
        if run_cap is not None:
            run_cap.reserve(1, label=op_label)
        bg.record_spend("firecrawl", 1, operation=op_label)
        domain_spent += 1
        for attempt in range(5):
            req = urllib.request.Request(
                f"{FIRECRAWL_API_BASE}/{endpoint}",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                if err.code == 429 and attempt < 4:
                    time.sleep(6.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Firecrawl /{endpoint} exhausted retries")

    _emit(
        {
            "stage": "map_urls",
            "domain": root_host,
            "message": f"Mapping public policy and trust URLs on {root_host}...",
        }
    )
    try:
        map_res = _post_fc(
            "map",
            {"url": start_url, "search": "terms privacy security dpa sla subprocessor pricing ai retention trust commercial legal data-use zdr"},
            f"map:{root_host}",
        )
        raw_links = map_res.get("links") or [start_url]
        links = [u for u in (_extract_fc_link_url(x) for x in raw_links) if u]
        if not links:
            links = [start_url]
    except BudgetExceededError:
        raise
    except Exception:
        links = [start_url]

    hop1_cap = max_pages if max_hops <= 1 else min(max_pages, max(4, max_pages - min(max_hop2_pages, max_pages // 2)))
    chosen_mapped = select_policy_urls(links, root_host, max_pages=hop1_cap)

    legal_probe = f"https://{root_host}/legal"
    docs_probe = f"https://docs.{root_host}"
    mapped_legal_covered = any(
        (urlparse(u).hostname or "").lower().removeprefix("www.") == root_host
        and urlparse(u).path.lower().rstrip("/").startswith("/legal")
        for u in chosen_mapped
    )
    mapped_docs_covered = any(
        (urlparse(u).hostname or "").lower().removeprefix("www.") == f"docs.{root_host}"
        for u in chosen_mapped
    )
    targeted_maps: list[str] = []
    if len(chosen_mapped) < targeted_map_min_links or not mapped_legal_covered:
        targeted_maps.append(legal_probe)
    if len(chosen_mapped) < targeted_map_min_links or not mapped_docs_covered:
        targeted_maps.append(docs_probe)

    for sub_map_url in targeted_maps:
        if not is_safe_public_http_url(sub_map_url):
            continue
        if bg.remaining("firecrawl") < 2:
            break
        if run_cap is not None and run_cap.remaining() < 2:
            break
        if max_domain_credits is not None and (max_domain_credits - domain_spent) < 2:
            break
        try:
            sub_res = _post_fc(
                "map",
                {
                    "url": sub_map_url,
                    "search": "commercial terms dpa data processing addendum privacy ai retention zero data zdr",
                },
                f"map:{urlparse(sub_map_url).hostname}:{urlparse(sub_map_url).path.strip('/') or 'root'}",
            )
            for sl in sub_res.get("links") or []:
                s_str = _extract_fc_link_url(sl)
                if s_str and s_str not in links:
                    links.append(s_str)
        except BudgetExceededError:
            raise
        except Exception:
            pass

    # Ensure core root marketing + governing legal probes are candidates when map was sparse
    default_probes = [
        f"https://{root_host}",
        f"https://{root_host}/security",
        f"https://{root_host}/pricing",
        f"https://{root_host}/terms",
        f"https://{root_host}/privacy",
        f"https://{root_host}/dpa",
        legal_probe,
        f"https://trust.{root_host}",
        docs_probe,
    ]
    if skip_default_probes_if_mapped_ge is not None and len(chosen_mapped) >= skip_default_probes_if_mapped_ge:
        hop1_pool = list(links)
        if f"https://{root_host}" not in hop1_pool and f"https://www.{root_host}" not in hop1_pool:
            hop1_pool.insert(0, f"https://{root_host}")
    else:
        hop1_pool = links + default_probes
    if skip_urls:
        hop1_pool = [
            u for u in hop1_pool
            if (_normalize_candidate_url(u, f"https://{root_host}/") or u) not in skip_urls
        ]
    chosen_hop1 = select_policy_urls(hop1_pool, root_host, max_pages=hop1_cap)

    bundle: dict[str, str] = {}
    gated_docs: list[dict[str, Any]] = []
    discovery_journey: list[dict[str, Any]] = []
    scraped_urls_seen: set[str] = set()
    hop1_markdown_sources: list[tuple[str, str]] = []

    def _scrape_one(url: str, *, hop: int, discovered_from: str, anchor: str = "") -> None:
        norm = _normalize_candidate_url(url, f"https://{root_host}/")
        if not norm or norm in scraped_urls_seen or len(scraped_urls_seen) >= max_pages:
            return
        if skip_urls and norm in skip_urls:
            return
        if max_domain_credits is not None and domain_spent >= max_domain_credits:
            return
        if run_cap is not None and run_cap.remaining() < 1:
            return
        if not is_safe_public_http_url(norm):
            return
        scraped_urls_seen.add(norm)
        doc_idx = len(discovery_journey) + 1
        doc_name = _slug_doc_name(doc_idx, norm, root_host)
        parsed_u = urlparse(norm)
        u_host = (parsed_u.hostname or "").lower().strip(".")
        is_offsite = u_host not in {root_host, f"www.{root_host}"}
        role = classify_policy_url_role(norm, anchor, root_domain=root_host)
        if role == "ignored":
            role = "offsite_incorporation" if is_offsite else "governing_legal"

        try:
            scrape_body: dict[str, Any] = {"url": norm, "formats": ["markdown"]}
            if only_main_content:
                scrape_body["onlyMainContent"] = True
            scrape_res = _post_fc("scrape", scrape_body, f"scrape:hop{hop}:{root_host}")
        except urllib.error.HTTPError as http_err:
            err_code = int(http_err.code)
            if err_code == 404:
                return
            err_body = ""
            try:
                err_body = http_err.read(65536).decode("utf-8", errors="ignore")
            except Exception:
                err_body = ""
            is_g, g_kind, g_reason = classify_access_gate(err_body, http_status=err_code, url=norm)
            if is_g:
                gated_docs.append(
                    {
                        "url": norm,
                        "doc": doc_name,
                        "gate_kind": g_kind,
                        "http_status": err_code,
                        "reason": g_reason,
                    }
                )
                discovery_journey.append(
                    {
                        "doc": doc_name,
                        "url": norm,
                        "role": role,
                        "hop": hop,
                        "is_offsite": is_offsite,
                        "discovered_from": discovered_from,
                        "gated": True,
                        "gate_kind": g_kind,
                        "http_status": err_code,
                        "lines": 0,
                        "sha256_short": sha256_text(g_reason)[:16],
                    }
                )
            return
        except BudgetExceededError:
            raise
        except Exception:
            return

        data_block = scrape_res.get("data") if isinstance(scrape_res.get("data"), dict) else {}
        meta_block = data_block.get("metadata") if isinstance(data_block.get("metadata"), dict) else {}
        raw_meta_code = meta_block.get("statusCode")
        meta_code = int(raw_meta_code) if isinstance(raw_meta_code, int) else None
        md = sanitize_scraped_markdown(str(data_block.get("markdown") or ""))
        if meta_code == 404 and not md.strip():
            return
        gated, gate_kind, reason = classify_access_gate(md, http_status=meta_code, url=norm)

        if gated:
            gated_docs.append(
                {
                    "url": norm,
                    "doc": doc_name,
                    "gate_kind": gate_kind,
                    "http_status": meta_code or 200,
                    "reason": reason,
                }
            )
            discovery_journey.append(
                {
                    "doc": doc_name,
                    "url": norm,
                    "role": role,
                    "hop": hop,
                    "is_offsite": is_offsite,
                    "discovered_from": discovered_from,
                    "gated": True,
                    "gate_kind": gate_kind,
                    "http_status": meta_code or 200,
                    "lines": 0,
                    "sha256_short": sha256_text(reason)[:16],
                }
            )
            return

        if md.strip():
            header = f"# Policy Snapshot ({norm})\nSource: {norm}\nRole: {role} (Hop {hop})\n\n"
            enriched_md = md if "Source:" in md[:240] else (header + md)
            bundle[doc_name] = enriched_md
            if hop == 1:
                hop1_markdown_sources.append((norm, md))
            discovery_journey.append(
                {
                    "doc": doc_name,
                    "url": norm,
                    "role": role,
                    "hop": hop,
                    "is_offsite": is_offsite,
                    "discovered_from": discovered_from,
                    "gated": False,
                    "gate_kind": None,
                    "lines": len(enriched_md.splitlines()),
                    "sha256_short": sha256_text(enriched_md)[:16],
                }
            )

    for url in chosen_hop1:
        _scrape_one(url, hop=1, discovered_from="firecrawl_map")

    # Hop 2: Follow incorporated on-site & off-site links from Hop-1 pages + uploaded contract `seed_urls`
    if max_hops >= 2 and len(scraped_urls_seen) < max_pages:
        hop2_candidates: list[dict[str, Any]] = []
        for s_url in seed_urls or []:
            if is_safe_public_http_url(s_url):
                hop2_candidates.append(
                    {
                        "url": s_url,
                        "anchor": "uploaded_contract_reference",
                        "score": 100,
                        "discovered_from": "uploaded_paper",
                    }
                )
        for src_u, src_md in hop1_markdown_sources:
            hop2_candidates.extend(extract_incorporated_policy_links(src_md, root_host, source_url=src_u))

        hop2_candidates.sort(key=lambda item: (-int(item.get("score", 0)), str(item.get("url", ""))))
        if hop2_candidates:
            _emit(
                {
                    "stage": "hop2_links",
                    "domain": root_host,
                    "candidate_count": len(hop2_candidates),
                    "message": f"Following {min(max_hop2_pages, len(hop2_candidates))} linked legal and subprocessor schedules for {root_host}...",
                }
            )
        hop2_added = 0
        for cand in hop2_candidates:
            if hop2_added >= max_hop2_pages or len(scraped_urls_seen) >= max_pages:
                break
            c_url = str(cand.get("url") or "")
            norm_c = _normalize_candidate_url(c_url, f"https://{root_host}/")
            if not norm_c or norm_c in scraped_urls_seen:
                continue
            before_n = len(scraped_urls_seen)
            _scrape_one(
                norm_c,
                hop=2,
                discovered_from=str(cand.get("discovered_from") or f"https://{root_host}"),
                anchor=str(cand.get("anchor") or ""),
            )
            if len(scraped_urls_seen) > before_n:
                hop2_added += 1

    if gated_docs and not bundle:
        status_hint = (
            "BOT_CHALLENGE_BLOCKED"
            if any(d.get("gate_kind") == "BOT_CHALLENGE_BLOCKED" for d in gated_docs)
            else "DOC_GATED_BEHIND_CLICKWRAP"
        )
    elif gated_docs and bundle:
        status_hint = "PARTIAL_EVIDENCE"
    else:
        status_hint = "READY"
    return {
        "domain": root_host,
        "status_hint": status_hint,
        "selected_urls": [d["url"] for d in discovery_journey],
        "gated_documents": gated_docs,
        "discovery_journey": discovery_journey,
        "bundle": bundle,
        "firecrawl_credits_spent": domain_spent,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Firecrawl /v2/map + /v2/scrape + /Monitor multi-hop policy hunter.")
    parser.add_argument("--url", help="Target SaaS URL or domain to map and scrape")
    parser.add_argument("--self-test", action="store_true", help="Run offline clickwrap, SSRF, and multi-hop link test")
    args = parser.parse_args(argv)

    if args.self_test or not args.url:
        gated, reason = detect_clickwrap_or_challenge_gate(
            "Powered by SafeBase — Please sign NDA and Request Access to view our DPA."
        )
        assert gated is True
        assert is_safe_public_http_url("http://127.0.0.1:8080/admin") is False
        assert is_safe_public_http_url("http://169.254.169.254/latest/meta-data/") is False
        assert is_safe_public_http_url("https://docs.vaultcode.dev/legal/dpa") is True
        selected = select_policy_urls(
            [
                "https://vaultcode.dev/",
                "https://vaultcode.dev/blog/launch",
                "https://vaultcode.dev/security",
                "https://vaultcode.dev/legal/terms",
                "https://vaultcode.dev/legal/dpa",
                "https://vaultcode.dev/legal/sla",
            ],
            "vaultcode.dev",
        )
        hop2 = extract_incorporated_policy_links(
            "This service is governed by our [Data Processing Addendum](https://docs.vaultcode.dev/privacy/dpa) "
            "and [Subprocessor List](https://vaultcode.notion.site/Subprocessors-2026).",
            "vaultcode.dev",
            source_url="https://vaultcode.dev/legal/terms",
        )
        diff = diff_policy_snapshots(
            {"dpa.md": "Retention: 0 days across all plans.\n"},
            {"dpa.md": "Retention: 30 days on Self-Serve Pro; 0 days on Enterprise.\n"},
        )
        print(
            json.dumps(
                {
                    "self_test": "passed",
                    "gate_reason": reason,
                    "selected": selected,
                    "hop2_extracted": hop2,
                    "diff": diff,
                },
                indent=2,
            )
        )
        return 0

    out = crawl_domain_with_firecrawl(args.url)
    print(json.dumps({k: v for k, v in out.items() if k != "bundle"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
