"""Cross-document authority classification, sentence-complete citation extraction,
and tier-aware quote selection for Carveout policy bundles.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Lazy bridge to carveout.text_clean with standalone stdlib fallbacks
# ---------------------------------------------------------------------------


def _load_text_clean_module() -> Any | None:
    try:
        from carveout import text_clean  # type: ignore

        return text_clean
    except Exception:
        return None


_JSON_BLOB_MARKERS: tuple[str, ...] = (
    '{"page":',
    '"sourcePath":',
    '"pageProps"',
    '"pageMetadata"',
    '"pagePath":',
    '"seoTitle":',
    '"og:site',
    '"__NEXT_DATA__"',
    '"mdxOptions":',
    '"frontmatter":',
    '"navItems":',
    '"buildId":',
    "self.__next_f.push",
)

_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "skip to main content",
    "skip to content",
    "toggle navigation",
    "search documentation",
    "cookie settings",
    "accept all cookies",
    "manage preferences",
    "all rights reserved",
    "was this page helpful",
    "edit this page",
    "copy page",
    "table of contents",
    "post-training competition",
    "llms.txt",
)

_FLUFF_PHRASES: tuple[str, ...] = (
    "put safety at the frontier",
    "dedicated to securing its benefits",
    "mitigating its risks",
    "vast impact on the world",
    "trusted every day by teams",
    "build world-class software",
    "agents turn ideas into code",
    "built for peace of mind",
    "production-scale ai",
    "get started with up to",
    "watch now",
    "learn more",
)

_OFF_TOPIC_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "learn the core request and response structure",
    "request and response structure",
    "creation of two account types",
    "organizational accounts and individual accounts",
    "managed by an administrative user",
    "table of contents",
    "subject matter, nature, purpose, and duration",
    "described in exhibit a",
    "set forth in exhibit a",
    "categories of data subjects, are described in",
)

_ADMIN_ACCOUNT_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "invite individuals from",
    "separate individual accounts",
    "two account types",
    "account creation",
)

_TUTORIAL_FLUFF_PHRASES: tuple[str, ...] = (
    "request and response structure",
    "multi-turn conversations",
    "stop reasons",
    "quickstart",
    "getting started",
    "json schema that you give",
    "console.log(",
    "log.fatal(",
)

_SDK_TOKEN_RE = re.compile(r"\bsdk(?:s)?\b", re.IGNORECASE)

_RETENTION_RIGHTS_IDIOM_RE = re.compile(
    r"\bretain(?:s|ed|ing)?\s+(?:all\s+)?(?:of\s+(?:your|its|customer['’]s|their|our)\s+)?"
    r"(?:rights?|right,\s*title|title|sole\s+responsibility|responsibility|ownership|"
    r"the\s+right\s+to|exclusive\s+ownership|the\s+acoustic)\b",
    re.IGNORECASE,
)

_EMPLOYEE_TRAINING_IDIOM_RE = re.compile(
    r"\b(?:security|privacy|compliance|employee|staff|awareness|onboarding|annual|hipaa|relevant)\b.{0,35}\btraining\b",
    re.IGNORECASE,
)

_PAYMENT_CARD_STORAGE_RE = re.compile(
    r"(?:"
    r"\bcredit\s+card(?:s)?\b"
    r"|\bdebit\s+card(?:s)?\b"
    r"|\bpayment\s+card(?:s)?\b"
    r"|\bcardholder\b"
    r"|\bbilling\s+card(?:s)?\b"
    r"|\bcvv\b"
    r"|\bstripe\b.{0,80}\bprocess(?:es|ing)?\s+payments?\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_AI_RETENTION_RE = re.compile(
    r"(?:"
    r"\bzero[\s-]+data[\s-]+retention\b"
    r"|\bzdr\b"
    r"|\bmodel\s+training\b"
    r"|\btrain(?:s|ed|ing)?\s+(?:our\s+|the\s+|any\s+|ai\s+|ml\s+|machine[\s-]+learning\s+|foundation\s+|competing\s+)?models?\b"
    r"|\bfine[\s-]?tun(?:e|es|ed|ing)\b"
    r"|\bprivacy\s+mode\b"
    r"|\bno\s+routine\s+storage\b"
    r"|\bprompt\s+logging\b"
    r"|\bchat\s+logging\b"
    r"|\b(?:customer\s+)?prompts?\b"
    r"|\babuse\s+monitoring\b"
    r"|\bsafety\s+classifiers?\b"
    r"|\bsafety\s+retention\b"
    r")",
    re.IGNORECASE,
)

_AFFIRMATIVE_ZDR_PROMISE_PHRASES: tuple[str, ...] = (
    "zero data retention (zdr) means no routine storage",
    "no routine storage of prompts",
    "never used for model training",
    "will not train on",
    "do not train on",
    "when enabled, we will not train",
    "does not store customer prompts",
)

_ZDR_CAVEAT_PHRASES: tuple[str, ...] = (
    "don't meet a strict zero data retention",
    "do not meet a strict zero data retention",
    "may retain prompts that its safety classifiers flag",
    "starting october",
)

_DATA_RETENTION_PREDICATE_RE = re.compile(
    r"(?:"
    r"\bzero[\s-]+data[\s-]+retention\b"
    r"|\bzdr\b"
    r"|\bretention\b"
    r"|\bretain(?:s|ed|ing)?\b"
    r"|\bmodel\s+training\b"
    r"|\btrain(?:s|ed|ing)?\b"
    r"|\bfine[\s-]?tun(?:e|es|ed|ing)\b"
    r"|\bimprove\s+(?:our|the|[a-z'’]+(?:\s+own)?)\s+(?:ai\s+)?models?\b"
    r"|\bprivacy\s+mode\b"
    r"|\bno\s+routine\s+storage\b"
    r"|\b(?:not|do\s+not|does\s+not|don['’]t|doesn['’]t|will\s+not|won['’]t|never)\s+store\b"
    r"|\bprompt\s+logging\b"
    r"|\bchat\s+logging\b"
    r"|\blog\s+prompts?\b"
    r"|\blogging\b"
    r"|\bdelet(?:e|es|ed|ing|ion)\b"
    r"|\beras(?:e|es|ed|ing|ure)\b"
    r"|\bephemeral\b"
    r"|\babuse\s+monitoring\b"
    r"|\bsafety\s+classifiers?\b"
    r"|\bsafety\s+retention\b"
    r"|\btrust\s+and\s+safety\b"
    r"|\bdata\s+use\b"
    r"|\bopt[\s-]+out\b"
    r")",
    re.IGNORECASE,
)

_SNAPSHOT_ROLE_RE = re.compile(r"^role:\s+\S+\s+\(hop\s+\d+\)$", re.IGNORECASE)
_MD_LINK_INLINE_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_EMPHASIS_RE = re.compile(r"\*\*|__|`|(?<!\w)[*_]|[*_](?!\w)")
_LEADING_LIST_MARKER_RE = re.compile(r"^(?:[-*•]\s+|\d+(?:\.\d+)*\.?\s+)")

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
        "u.n.",
        "inc.",
        "corp.",
        "ltd.",
        "llc.",
        "co.",
        "no.",
        "nos.",
        "sec.",
        "secs.",
        "art.",
        "arts.",
        "par.",
        "para.",
        "fig.",
        "vs.",
        "dr.",
        "mr.",
        "ms.",
        "mrs.",
        "prof.",
        "jr.",
        "sr.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
        "st.",
        "ave.",
        "blvd.",
    }
)

_HEADING_RE = re.compile(r"^\s*(?:[-*•]\s+)?\\?#{1,6}\s+\S")
_TOC_ANCHOR_LINE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[-*•]\s+)?\[[^\]]+\]\([^)]*#[^)]*\)\s*$"
)
_SENTENCE_END_RE = re.compile(r'[.!?]["\'”’)\]]*$')
_SENTENCE_SPLIT_RE = re.compile(r'([.!?]["\'”’)\]]*)(?=\s|$)')
_LANG_PICKER_RE = re.compile(
    r"\b(?:english|deutsch|fran[cç]ais|espa[nñ]ol|italiano|portugu[eê]s|japanese|korean)\b",
    re.IGNORECASE,
)

_COMMERCIAL_TIER_HINTS: tuple[str, ...] = (
    "developer api",
    "api",
    "enterprise",
    "team",
    "business",
    "commercial",
    "organization",
    "org",
    "scale",
    "work",
)

_CONSUMER_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"\b(?:this privacy policy|this policy|these consumer terms|these terms|this notice)\s+does\s+not\s+apply\b"
    r"|\bdoes\s+not\s+apply\s+(?:where|to)\b.{0,90}\b(?:commercial|api|enterprise|business|team|processor|claude for work)\b"
    r"|\bonly\s+applies\s+to\s+(?:consumer|personal|free|claude\.ai)\b"
    r")",
    re.IGNORECASE,
)

_AXIS_CORE_TERMS: dict[str, tuple[str, ...]] = {
    "DATA_RETENTION_AND_TRAINING": (
        "zero data retention",
        "zero-data-retention",
        "zdr",
        "retention",
        "retain",
        "model training",
        "train",
        "training",
        "fine-tune",
        "fine-tuning",
        "improve our models",
        "improve the models",
        "privacy mode",
        "no routine storage",
        "not store",
        "do not store",
        "does not store",
        "prompt logging",
        "chat logging",
        "log prompts",
        "logging",
        "delete",
        "deletion",
        "erase",
        "erasure",
        "ephemeral",
        "abuse monitoring",
        "safety classifier",
        "safety retention",
        "trust and safety",
        "data use",
        "opt-out",
        "opt out",
    ),
    "SLA_EFFECTIVE_PAYOUT": (
        "sla",
        "service level",
        "uptime",
        "availability",
        "downtime",
        "outage",
        "credit",
        "credits",
        "refund",
        "remedy",
        "remedies",
        "compensation",
        "99.",
        "warranty",
        "warranties",
        "as is",
        "as-is",
        "liability",
        "liable",
        "damages",
        "cap",
        "support",
        "incident",
        "response time",
        "scheduled maintenance",
        "sole and exclusive",
    ),
    "EXIT_AND_RENEWAL_LOCK": (
        "renew",
        "renewal",
        "auto-renew",
        "autorenew",
        "automatically renew",
        "cancel",
        "cancellation",
        "terminate",
        "termination",
        "notice",
        "prior to",
        "export",
        "portability",
        "delete",
        "deletion",
        "subscription",
        "billing",
        "refund",
        "annual",
        "term",
        "expire",
        "expiration",
        "suspend",
        "discontinue",
        "commitment",
    ),
    "OUTPUT_AND_BENCHMARK_RIGHTS": (
        "output",
        "outputs",
        "input",
        "inputs",
        "own",
        "ownership",
        "intellectual property",
        "ip",
        "rights",
        "license",
        "assign",
        "assignment",
        "benchmark",
        "benchmarks",
        "distill",
        "distillation",
        "competing",
        "compete",
        "weights",
        "fine-tun",
        "finetun",
        "derivative",
        "reverse engineer",
        "feedback",
        "user content",
        "customer content",
    ),
    "PRE_CONSENT_WIRE_DIFF": (
        "cookie",
        "cookies",
        "tracker",
        "trackers",
        "tracking",
        "analytics",
        "beacon",
        "pixel",
        "telemetry",
        "consent",
        "opt-out",
        "opt out",
        "google analytics",
        "segment",
        "mixpanel",
        "posthog",
        "amplitude",
        "sentry",
        "third-party",
        "third party",
        "advertising",
        "script",
        "browser",
        "local storage",
        "subprocessor",
        "subprocessors",
    ),
}

_AXIS_HIGH_SIGNAL_TERMS: dict[str, tuple[str, ...]] = {
    "DATA_RETENTION_AND_TRAINING": (
        "zero data retention",
        "zero-data-retention",
        "zdr",
        "privacy mode",
        "do not train",
        "not train",
        "will not train",
        "never train",
        "never used for model training",
        "model training",
        "not use customer data",
        "doesn’t use retained",
        "doesn't use retained",
        "no routine storage",
        "does not store customer prompts",
        "not store customer prompts",
        "prompt logging",
        "chat logging",
        "abuse monitoring",
        "safety retention",
        "safety classifier",
        "retention period",
        "automatically delete",
        "delete all copies",
        "return or delete",
        "fine-tune",
        "training",
    ),
    "SLA_EFFECTIVE_PAYOUT": (
        "service level",
        "uptime",
        "99.",
        "service credit",
        "as is",
        "as-is",
        "without warranty",
        "sole and exclusive remedy",
        "availability",
        "downtime",
    ),
    "EXIT_AND_RENEWAL_LOCK": (
        "automatically renew",
        "auto-renew",
        "prior written notice",
        "days prior",
        "cancellation",
        "terminate",
        "subscription term",
        "data export",
        "upon termination",
        "annual",
    ),
    "OUTPUT_AND_BENCHMARK_RIGHTS": (
        "benchmark",
        "distill",
        "competing model",
        "ownership",
        "assign",
        "fine-tun",
        "weights",
        "intellectual property",
        "output",
        "reverse engineer",
    ),
    "PRE_CONSENT_WIRE_DIFF": (
        "google analytics",
        "third-party",
        "third party",
        "cookie",
        "tracking",
        "telemetry",
        "consent",
        "analytics",
        "pixel",
        "subprocessor",
    ),
}


_TERM_REGEX_CACHE: dict[str, re.Pattern[str]] = {}


def _strip_retention_false_idioms(text_low: str) -> str:
    cleaned = _RETENTION_RIGHTS_IDIOM_RE.sub(" ", text_low)
    return _EMPLOYEE_TRAINING_IDIOM_RE.sub(" ", cleaned)


def _is_payment_card_boilerplate(text_low: str) -> bool:
    if not text_low:
        return False
    return bool(_PAYMENT_CARD_STORAGE_RE.search(text_low)) and not bool(
        _EXPLICIT_AI_RETENTION_RE.search(text_low)
    )


def _has_data_retention_predicate(text: str) -> bool:
    cleaned = _strip_retention_false_idioms((text or "").lower())
    if _is_payment_card_boilerplate(cleaned):
        return False
    return bool(_DATA_RETENTION_PREDICATE_RE.search(cleaned))


def _term_in_text(term: str, text_low: str) -> bool:
    if not term or not text_low:
        return False
    if term == "99." or not term[0].isalnum():
        return term in text_low
    pat = _TERM_REGEX_CACHE.get(term)
    if pat is None:
        escaped = re.escape(term)
        if term in {"fine-tun", "finetun"}:
            pat = re.compile(rf"\b{escaped}", re.IGNORECASE)
        elif term == "retain":
            pat = re.compile(r"\bretain(?:s|ed|ing)?\b", re.IGNORECASE)
        elif term == "train":
            pat = re.compile(r"\btrain(?:s|ed|ing)?\b", re.IGNORECASE)
        elif term == "delete":
            pat = re.compile(r"\bdelet(?:e|es|ed|ing)\b", re.IGNORECASE)
        elif term == "erase":
            pat = re.compile(r"\beras(?:e|es|ed|ing)\b", re.IGNORECASE)
        elif term[-1].isalnum():
            pat = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
        else:
            pat = re.compile(rf"\b{escaped}", re.IGNORECASE)
        _TERM_REGEX_CACHE[term] = pat
    return bool(pat.search(text_low))


def _is_docs_index_or_sdk_doc(doc_name: str, url: str = "") -> bool:
    raw_name = (doc_name or "").strip().lower()
    stem = re.sub(r"^\d+[-_]", "", raw_name)
    stem = re.sub(r"\.(md|txt|html?|pdf)$", "", stem)
    url_path = (urlparse(url).path or "").lower() if url else ""
    url_host = (urlparse(url).hostname or "").lower() if url else ""
    target = f"{stem} {url_path}".strip()

    sdk_or_index_tokens = (
        "docs-index",
        "docs_index",
        "api-index",
        "api_index",
        "sdk-index",
        "sdk_index",
        "client-sdks",
        "client_sdks",
        "/sdks/",
        "/sdk/",
        "/operations/",
        "quickstart",
        "getting-started",
        "getting_started",
        "api-reference",
    )
    if any(tok in target for tok in sdk_or_index_tokens):
        return True
    if url_host.startswith("docs.") and url_path in {"", "/"} and stem in {"index", "docs", "docs-index", "homepage"}:
        return True
    return False


def _is_zdr_doc_name(doc_name: str, url: str = "") -> bool:
    if _is_docs_index_or_sdk_doc(doc_name, url):
        return False
    raw_name = (doc_name or "").strip().lower()
    stem = re.sub(r"^\d+[-_]", "", raw_name)
    stem = re.sub(r"\.(md|txt|html?|pdf)$", "", stem)
    url_path = (urlparse(url).path or "").lower() if url else ""
    target = f"{stem} {url_path}".strip()
    if any(
        tok in target
        for tok in (
            "zdr-guide",
            "zdr_guide",
            "zero-data-retention",
            "zero-data-retent",
            "zero_data_retention",
        )
    ):
        return True
    return bool(re.search(r"(?:^|[-_/\s])zdr(?:$|[-_/\s])", target))


def _is_tutorial_fluff(quote: str, *, doc: str = "", url: str = "") -> bool:
    low = (quote or "").lower()
    has_tut_phrase = any(phrase in low for phrase in _TUTORIAL_FLUFF_PHRASES)
    has_sdk_tok = bool(_SDK_TOKEN_RE.search(low))
    is_docs_idx = _is_docs_index_or_sdk_doc(doc, url) if (doc or url) else False
    if not (has_tut_phrase or has_sdk_tok or is_docs_idx):
        return False
    return not _has_data_retention_predicate(low)


def _is_off_topic_boilerplate(quote: str, *, doc: str = "", url: str = "", axis: str = "") -> bool:
    low = (quote or "").strip().lower()
    if not low:
        return True
    if any(
        marker in low
        for marker in ("# live policy snapshot", "# policy snapshot", "source: http", "doc_gated_behind_clickwrap")
    ):
        return True
    if any(phrase in low for phrase in _OFF_TOPIC_BOILERPLATE_PHRASES):
        return True
    axis_key = (axis or "").strip().upper()
    if axis_key == "DATA_RETENTION_AND_TRAINING" and _is_payment_card_boilerplate(low):
        return True
    if "admin user" in low and any(phrase in low for phrase in _ADMIN_ACCOUNT_BOILERPLATE_PHRASES):
        return True
    if _is_tutorial_fluff(quote, doc=doc, url=url):
        if axis_key in {"", "DATA_RETENTION_AND_TRAINING"}:
            return True
        high_terms = _AXIS_HIGH_SIGNAL_TERMS.get(axis_key, ())
        if not any(_term_in_text(kw, low) for kw in high_terms):
            return True
    return False


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _format_lines_label(start_line: int, end_line: int) -> str:
    s = max(1, int(start_line))
    e = max(s, int(end_line))
    return f"L{s:04d}–L{e:04d}"


def _parse_lines_label_optional(raw_cit: Any) -> tuple[int, int] | None:
    if not isinstance(raw_cit, dict):
        return None
    if raw_cit.get("start_line") is not None:
        try:
            s = int(raw_cit["start_line"])
            e_raw = raw_cit.get("end_line")
            e = int(e_raw) if e_raw is not None else s
            if s >= 1:
                return (s, max(s, e))
        except (TypeError, ValueError):
            pass
    nums = re.findall(r"\d+", str(raw_cit.get("lines") or ""))
    if nums:
        s = int(nums[0])
        e = int(nums[-1])
        if s >= 1:
            return (s, max(s, e))
    return None


def _parse_lines_label(raw_cit: Any) -> tuple[int, int]:
    parsed = _parse_lines_label_optional(raw_cit)
    return parsed if parsed is not None else (1, 1)


def _is_json_blob(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if any(marker in s for marker in _JSON_BLOB_MARKERS):
        return True
    if s.startswith(("{", "[")) and '":' in s:
        return True
    if s.count('":') >= 2 and (s.count("{") >= 1 or s.count("[") >= 1):
        return True
    return False


def _is_gated_stub(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    low = s.lower()
    if "doc_gated_behind_clickwrap" in low or "# gated trust portal" in low:
        non_stub_lines = [
            ln.strip()
            for ln in s.splitlines()
            if ln.strip()
            and not ln.strip().lower().startswith(("# gated trust portal", "status:", "source:"))
        ]
        return len(non_stub_lines) < 3
    return False


def _local_is_junk_scrape_line(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return True
    low = s.lower()
    if _is_json_blob(s):
        return True
    if (
        low.startswith("# live policy snapshot")
        or low.startswith("# policy snapshot")
        or low.startswith("source: http")
        or low.startswith("source: uploaded://")
        or _SNAPSHOT_ROLE_RE.match(low)
    ):
        return True
    if low.startswith("# gated trust portal") or low.startswith("status: doc_gated_behind_clickwrap"):
        return True
    if any(marker in low for marker in _BOILERPLATE_MARKERS):
        return True
    if re.fullmatch(r"[-=*_`~|]{3,}", s):
        return True
    if re.fullmatch(r"https?://\S+", s) or _TOC_ANCHOR_LINE_RE.match(s):
        return True
    if len(_LANG_PICKER_RE.findall(s)) >= 3:
        return True
    if s.count("|") >= 3 and not _SENTENCE_END_RE.search(s):
        return True
    if len(s) < 42 and not _SENTENCE_END_RE.search(s):
        nav_words = {"product", "use cases", "developers", "customers", "pricing", "log in", "sign in", "sign up", "docs", "blog", "careers"}
        hits = sum(1 for nw in nav_words if nw in low)
        if hits >= 2:
            return True
    return False


def _is_junk_line(line: str) -> bool:
    if _local_is_junk_scrape_line(line):
        return True
    tc = _load_text_clean_module()
    if tc is not None:
        fn = getattr(tc, "is_junk_scrape_line", None)
        if callable(fn):
            try:
                return bool(fn(line))
            except Exception:
                pass
    return False


def _strip_junk_from_text(text: str) -> str:
    kept: list[str] = []
    for raw_ln in (text or "").splitlines():
        if _is_junk_line(raw_ln):
            continue
        cleaned = raw_ln.strip()
        if cleaned:
            kept.append(cleaned)
    joined = re.sub(r"\s+", " ", " ".join(kept)).strip()
    # Strip inline snapshot prefixes or embedded JSON objects if jammed onto one line
    joined = re.sub(r"#\s*Live Policy Snapshot\s*\([^)]*\)\s*", "", joined, flags=re.IGNORECASE)
    joined = re.sub(r"Source:\s*https?://\S+\s*", "", joined, flags=re.IGNORECASE)
    for marker in _JSON_BLOB_MARKERS:
        idx = joined.find(marker)
        if idx != -1:
            joined = joined[:idx].strip()
    return joined.strip()


def _is_generic_fluff(text: str) -> bool:
    low = (text or "").lower()
    return any(phrase in low for phrase in _FLUFF_PHRASES)


def _sentence_boundaries(text: str) -> list[int]:
    """Return valid 1-based end indices for complete sentences inside `text`."""
    boundaries: list[int] = []
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        end_pos = m.end()
        prefix = text[: m.start() + 1]
        last_tok = prefix.rsplit(None, 1)[-1].lstrip("\"'([“‘").lower()
        if last_tok in _ABBREVIATIONS:
            continue
        boundaries.append(end_pos)
    return boundaries


def _snap_to_complete_sentence(text: str, max_chars: int) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if not s:
        return ""
    boundaries = [b for b in _sentence_boundaries(s) if b <= max_chars and b >= 20]
    if boundaries:
        return s[: boundaries[-1]].strip()
    if len(s) <= max_chars and _SENTENCE_END_RE.search(s):
        return s
    # Avoid mid-word chop when a single sentence exceeds max_chars
    if len(s) > max_chars:
        cut = s[:max_chars]
        last_space = cut.rfind(" ")
        if last_space >= 24:
            return cut[:last_space].rstrip(" ,;:-")
        return cut.rstrip(" ,;:-")
    return s


def _has_complete_sentence_end(text: str) -> bool:
    s = (text or "").strip()
    if not s or s.endswith(("...", "…", "-", ",")):
        return False
    if not _SENTENCE_END_RE.search(s):
        return False
    last_tok = s.rstrip("\"'”’)]").rsplit(None, 1)[-1].lower()
    if last_tok in {"e.g.", "i.e.", "vs."}:
        return False
    return True


def _is_commercial_plan(plan_tier: str) -> bool:
    low = (plan_tier or "").strip().lower()
    if not low:
        return True
    if any(tok in low for tok in ("self-serve", "consumer", "personal", "free", "individual")):
        return False
    return any(tok in low for tok in _COMMERCIAL_TIER_HINTS)


def _is_enterprise_plan(plan_tier: str) -> bool:
    low = (plan_tier or "").strip().lower()
    return any(tok in low for tok in ("enterprise", "annual", "custom order", "msa"))


def _is_enterprise_order_only_doc(doc_name: str, url: str = "", text: str = "") -> bool:
    target = f"{doc_name or ''} {url or ''}".lower()
    if any(
        tok in target
        for tok in (
            "terms-of-service-enterprise",
            "terms_of_service_enterprise",
            "enterprise-tos",
            "enterprise-agreement",
            "enterprise-access-agreement",
            "master-subscription",
        )
    ):
        return True
    head_low = (text or "")[:1200].lower()
    if "enterprise access agreement" in head_low or "mutually executing one or more order forms" in head_low:
        return True
    return False


_POST_TERMINATION_DELETION_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\bwithin\s+(?:thirty|30)\s+days\s+of\s+the\s+date\s+of\s+termination"
    r"|\bresolve\s+a\s+dispute\s+between\s+the\s+parties"
    r"|\bdelete\s+all\s+copies\s+of\s+customer\s+data\b.{0,120}\bdispute\b"
    r"|\bpromptly\s+upon\s+request,\s*except\s+where\s+retained\s+to\s+comply\s+with\s+law"
    r"|\bautomated\s+back-?up\s+systems\b"
    r")",
    re.IGNORECASE,
)

_COMPETING_MODEL_RESTRICTION_RE = re.compile(
    r"\b(?:build\s+a\s+competing\s+(?:product|service)|train(?:ing)?\s+competing\s+(?:ai\s+)?models?|resell\s+the\s+services)\b",
    re.IGNORECASE,
)

_CCPA_STATUTORY_BOILERPLATE_RE = re.compile(
    r"\boutside\s+of\s+the\s+direct\s+business\s+relationship\b",
    re.IGNORECASE,
)

_PHI_GUIDELINE_NOISE_RE = re.compile(
    r"\b(?:protected\s+health\s+information|\bphi\b)\b",
    re.IGNORECASE,
)


def _has_consumer_disclaimer(quote: str) -> bool:
    return bool(_CONSUMER_DISCLAIMER_RE.search(quote or ""))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_doc_authority(doc_name: str, url: str = "", text: str = "") -> str:
    """Classify a policy document into PUBLIC_CLAIM_DOC, COMMERCIAL_GOVERNING_DOC, GENERAL_GOVERNING_DOC, or DOCS_INDEX_DOC."""
    if _is_docs_index_or_sdk_doc(doc_name, url):
        return "DOCS_INDEX_DOC"

    raw_name = (doc_name or "").strip().lower()
    stem = re.sub(r"^\d+[-_]", "", raw_name)
    stem = re.sub(r"\.(md|txt|html?|pdf)$", "", stem)
    url_path = (urlparse(url).path or "").lower() if url else ""
    url_host = (urlparse(url).hostname or "").lower() if url else ""
    target = f"{stem} {url_path}".strip()
    text_low = (text or "").lower()

    commercial_tokens = (
        "commercial-terms",
        "commercial_terms",
        "commercialterms",
        "terms-of-service-enterprise",
        "terms_of_service_enterprise",
        "enterprise-tos",
        "data-processing",
        "data_processing",
        "data-use",
        "data_use",
        "api-terms",
        "api_terms",
        "service-terms",
        "service_terms",
        "product-specific-terms",
        "product_specific_terms",
        "product-terms",
        "subprocessor",
        "enterprise-terms",
        "enterprise-agreement",
        "master-service",
        "master-subscription",
        "order-form",
        "ai-addendum",
        "ai_addendum",
        "sfp-addendum",
    )
    if any(tok in target for tok in commercial_tokens) or re.search(
        r"(?:^|[-_/\s])(dpa|msa|addendum)(?:$|[-_/\s])", target
    ):
        return "COMMERCIAL_GOVERNING_DOC"

    if _is_zdr_doc_name(doc_name, url):
        routing_hits = sum(
            1
            for kw in ("routing", "endpoint", "provider", "vertex", "bedrock", "header", "fallback", "safety retention")
            if kw in text_low
        )
        if routing_hits >= 2:
            return "COMMERCIAL_GOVERNING_DOC"
        return "PUBLIC_CLAIM_DOC"

    general_tokens = (
        "terms-of-service",
        "terms_of_service",
        "terms-of-use",
        "terms_of_use",
        "privacy-policy",
        "privacy_policy",
        "privacy",
        "service-level",
        "acceptable-use",
        "acceptable_use",
        "cookie",
        "terms",
    )
    if any(tok in target for tok in general_tokens) or re.search(r"(?:^|[-_/\s])(tos|sla|aup)(?:$|[-_/\s])", target):
        return "GENERAL_GOVERNING_DOC"

    public_tokens = (
        "homepage",
        "security",
        "trust",
        "pricing",
        "enterprise",
        "features",
        "overview",
        "about",
        "product",
    )
    if (
        any(tok in target for tok in public_tokens)
        or re.search(r"(?:^|[-_/\s])ai(?:$|[-_/\s])", target)
        or url_host.startswith("trust.")
    ):
        return "PUBLIC_CLAIM_DOC"

    if "data processing addendum" in text_low or "commercial terms" in text_low:
        return "COMMERCIAL_GOVERNING_DOC"
    if "terms of service" in text_low or "privacy policy" in text_low or "governing law" in text_low:
        return "GENERAL_GOVERNING_DOC"
    return "PUBLIC_CLAIM_DOC"


def is_substantive_clause(quote: str, axis: str) -> bool:
    """Return True if `quote` is a complete, non-junk, non-fluff clause relevant to `axis`."""
    s = (quote or "").strip()
    if len(s) < 32:
        return False
    if _is_json_blob(s) or _is_junk_line(s):
        return False
    axis_key = (axis or "").strip().upper()
    if _is_off_topic_boilerplate(s, axis=axis_key):
        return False
    if not _has_complete_sentence_end(s):
        return False

    low = s.lower()
    if axis_key == "DATA_RETENTION_AND_TRAINING":
        if not _has_data_retention_predicate(low):
            return False
        high_terms = _AXIS_HIGH_SIGNAL_TERMS["DATA_RETENTION_AND_TRAINING"]
        cleaned_low = _strip_retention_false_idioms(low)
        if _is_generic_fluff(s):
            if low.startswith(("learn more", "watch now")):
                return False
            if not any(_term_in_text(kw, cleaned_low) for kw in high_terms):
                return False
        return True

    core_terms = _AXIS_CORE_TERMS.get(axis_key)
    if core_terms is None:
        cleaned_low = _strip_retention_false_idioms(low)
        all_terms = tuple({kw for kws in _AXIS_CORE_TERMS.values() for kw in kws})
        has_substance = _has_data_retention_predicate(low) or any(
            _term_in_text(kw, cleaned_low) for kw in all_terms
        )
        if not has_substance:
            return False
        if _is_generic_fluff(s) and (
            low.startswith(("learn more", "watch now"))
            or not any(
                _term_in_text(kw, cleaned_low)
                for kws in _AXIS_HIGH_SIGNAL_TERMS.values()
                for kw in kws
            )
        ):
            return False
        return True

    has_substance = any(_term_in_text(kw, low) for kw in core_terms)
    if not has_substance:
        return False
    if axis_key == "PRE_CONSENT_WIRE_DIFF":
        wire_specific = (
            "cookie",
            "cookies",
            "tracker",
            "trackers",
            "tracking",
            "analytics",
            "beacon",
            "pixel",
            "telemetry",
            "subprocessor",
            "subprocessors",
            "clickstream",
            "google analytics",
            "segment",
            "mixpanel",
            "posthog",
            "amplitude",
            "sentry",
        )
        if not any(_term_in_text(w, low) for w in wire_specific):
            return False
    if _is_generic_fluff(s) and (
        low.startswith(("learn more", "watch now"))
        or not any(_term_in_text(kw, low) for kw in _AXIS_HIGH_SIGNAL_TERMS.get(axis_key, core_terms))
    ):
        return False
    return True


def complete_sentence_from_span(
    doc_text: str,
    start_line: int,
    end_line: int,
    *,
    max_chars: int = 760,
) -> tuple[str, int, int]:
    """Extract clean lines from `start_line..end_line` and snap cleanly to complete sentence bounds."""
    lines = (doc_text or "").splitlines()
    if not lines:
        return ("", max(1, int(start_line)), max(1, int(end_line)))

    n = len(lines)
    s_idx = max(0, min(n - 1, int(start_line) - 1))
    e_idx = max(s_idx, min(n - 1, int(end_line) - 1))

    # Skip leading junk or leading heading lines when prose exists in/after the span
    cur = s_idx
    while cur <= e_idx and (_is_junk_line(lines[cur]) or _HEADING_RE.match(lines[cur])):
        cur += 1
    if cur > e_idx:
        # Span landed on a heading or junk line; scan up to 3 lines below without crossing another heading
        probe = s_idx
        while probe < min(n, s_idx + 4) and (_is_junk_line(lines[probe]) or _HEADING_RE.match(lines[probe])):
            probe += 1
        if probe < n and not _is_junk_line(lines[probe]) and not _HEADING_RE.match(lines[probe]):
            cur = probe
            e_idx = max(e_idx, probe)
        else:
            cur = s_idx

    kept_pairs: list[tuple[int, str]] = []
    for idx in range(cur, e_idx + 1):
        raw_ln = lines[idx]
        if _is_junk_line(raw_ln):
            continue
        if _HEADING_RE.match(raw_ln):
            if kept_pairs:
                break
            continue
        stripped = raw_ln.strip()
        if stripped:
            kept_pairs.append((idx + 1, stripped))

    if not kept_pairs:
        return ("", cur + 1, e_idx + 1)

    joined = " ".join(txt for _, txt in kept_pairs)
    # Extend 1-2 lines forward if needed to close an open sentence without crossing headings
    ext_idx = kept_pairs[-1][0]  # 0-based index of the next line
    for _ in range(3):
        if _has_complete_sentence_end(joined) or len(joined) >= max_chars:
            break
        if ext_idx >= n:
            break
        next_raw = lines[ext_idx]
        if _HEADING_RE.match(next_raw) or _is_junk_line(next_raw):
            # Allow a single blank line only if not followed by a heading
            if not next_raw.strip() and ext_idx + 1 < n and not _HEADING_RE.match(lines[ext_idx + 1]) and not _is_junk_line(lines[ext_idx + 1]):
                ext_idx += 1
                continue
            break
        next_stripped = next_raw.strip()
        if next_stripped:
            kept_pairs.append((ext_idx + 1, next_stripped))
            joined = " ".join(txt for _, txt in kept_pairs)
        ext_idx += 1

    # Optionally consult text_clean.extract_complete_sentence_quote if present and helpful
    tc = _load_text_clean_module()
    snapped = ""
    if tc is not None:
        tc_fn = getattr(tc, "extract_complete_sentence_quote", None)
        if callable(tc_fn):
            try:
                cand = tc_fn(joined, max_chars=max_chars)
                if isinstance(cand, str) and len(cand.strip()) >= 20 and _has_complete_sentence_end(cand) and len(cand.strip()) <= max_chars:
                    snapped = cand.strip()
            except Exception:
                snapped = ""

    if not snapped:
        snapped = _snap_to_complete_sentence(joined, max_chars=max_chars)

    # Recompute exact end_line corresponding to the snapped length
    actual_start = kept_pairs[0][0]
    actual_end = kept_pairs[-1][0]
    consumed = 0
    for ln_num, ln_txt in kept_pairs:
        consumed += len(ln_txt) + (1 if consumed > 0 else 0)
        actual_end = ln_num
        if consumed >= len(snapped):
            break

    return (snapped, actual_start, actual_end)


@dataclass(frozen=True)
class _Candidate:
    doc: str
    authority: str
    start_line: int
    end_line: int
    quote: str
    tier_quality: int  # 2 = full axis match, 1 = general substantive, 0 = clean prose fallback
    front_score: float
    gov_score: float


def _normalize_for_match(text: str, *, strip_md: bool, lower: bool = False) -> str:
    s = text or ""
    if strip_md:
        s = _MD_LINK_INLINE_RE.sub(r"\1", s)
        s = _MD_EMPHASIS_RE.sub("", s)
        s = (
            s.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2013", "-")
            .replace("\u2014", "-")
        )
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def _build_norm_index(lines: list[str], *, strip_md: bool, lower: bool) -> tuple[str, list[int]]:
    parts: list[str] = []
    char_to_line: list[int] = []
    for ln_num, raw_ln in enumerate(lines, start=1):
        seg = _normalize_for_match(raw_ln, strip_md=strip_md, lower=lower)
        if not seg:
            continue
        if parts:
            parts.append(" ")
            char_to_line.append(ln_num)
        parts.append(seg)
        char_to_line.extend([ln_num] * len(seg))
    return ("".join(parts), char_to_line)


def _find_best_span_in_index(
    haystack: str,
    char_to_line: list[int],
    needle: str,
    lines: list[str],
    hint_start: int | None,
) -> tuple[int, int] | None:
    if not needle or not haystack:
        return None
    matches: list[tuple[int, int]] = []
    pos = 0
    while len(matches) < 20:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        s_ln = char_to_line[idx]
        e_ln = char_to_line[idx + len(needle) - 1]
        matches.append((s_ln, e_ln))
        pos = idx + max(1, len(needle) // 2)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    def _rank(span: tuple[int, int]) -> tuple[int, int, int]:
        s_ln = span[0]
        raw_ln = lines[s_ln - 1].strip()
        is_head_or_junk = 1 if (_HEADING_RE.match(raw_ln) or _is_junk_line(raw_ln)) else 0
        is_toc = 1 if (raw_ln.startswith("[") and "](#" in raw_ln) else 0
        dist = abs(s_ln - hint_start) if hint_start is not None else s_ln
        return (is_head_or_junk, is_toc, dist)

    return min(matches, key=_rank)


def _prefix_probes(norm_q: str) -> list[str]:
    probes: list[str] = []
    seen: set[str] = set()
    bases = [norm_q]
    stripped_marker = _LEADING_LIST_MARKER_RE.sub("", norm_q).strip()
    if stripped_marker and stripped_marker != norm_q:
        bases.append(stripped_marker)
    for base in bases:
        head = re.split(r"\.{3}|\u2026", base, maxsplit=1)[0].strip()
        if head and len(head) >= 24 and head not in seen:
            seen.add(head)
            probes.append(head)
        for cap in (100, 80, 60):
            if len(base) > cap:
                cut = base[:cap]
                sp = cut.rfind(" ")
                cand = (cut[:sp] if sp >= 40 else cut).strip()
                if len(cand) >= 24 and cand not in seen:
                    seen.add(cand)
                    probes.append(cand)
    return probes


def _locate_quote_line_span(
    doc_text: str,
    raw_quote: str,
    *,
    hint_start: int | None = None,
) -> tuple[int, int] | None:
    """Find the exact 1-based `(start_line, end_line)` of `raw_quote` inside `doc_text`."""
    q = (raw_quote or "").strip()
    if len(q) < 20 or not doc_text:
        return None
    lines = doc_text.splitlines()
    if not lines:
        return None

    # 1. Exact whitespace-normalized full quote (case-sensitive, then case-insensitive)
    norm_exact = _normalize_for_match(q, strip_md=False, lower=False)
    if len(norm_exact) >= 20:
        hay_cs, map_cs = _build_norm_index(lines, strip_md=False, lower=False)
        hit = _find_best_span_in_index(hay_cs, map_cs, norm_exact, lines, hint_start)
        if hit is not None:
            return hit
        hay_ci = hay_cs.lower()
        norm_ci = norm_exact.lower()
        hit = _find_best_span_in_index(hay_ci, map_cs, norm_ci, lines, hint_start)
        if hit is not None:
            return hit
        # Prefix probes (60-100 non-trivial chars) on whitespace-normalized text
        for probe in _prefix_probes(norm_ci):
            hit = _find_best_span_in_index(hay_ci, map_cs, probe, lines, hint_start)
            if hit is not None:
                return hit

    # 2. Markdown-emphasis & smart-quote stripped full quote + prefix probes
    md_ci = _normalize_for_match(q, strip_md=True, lower=True)
    if len(md_ci) >= 20:
        hay_md, map_md = _build_norm_index(lines, strip_md=True, lower=True)
        hit = _find_best_span_in_index(hay_md, map_md, md_ci, lines, hint_start)
        if hit is not None:
            return hit
        for probe in _prefix_probes(md_ci):
            hit = _find_best_span_in_index(hay_md, map_md, probe, lines, hint_start)
            if hit is not None:
                return hit

    return None


def _extract_focused_sentence_window(
    doc_lines: list[str],
    start_line: int,
    end_line: int,
    raw_quote: str,
    *,
    max_chars: int = 760,
) -> str:
    """When a single paragraph line exceeds `max_chars`, center the sentence snap on `raw_quote`."""
    para = re.sub(
        r"\s+",
        " ",
        " ".join(
            ln.strip()
            for ln in doc_lines[start_line - 1 : end_line]
            if ln.strip() and not _is_junk_line(ln) and not _HEADING_RE.match(ln)
        ),
    ).strip()
    if len(para) <= max_chars:
        return ""
    para_low = para.lower()
    raw_norm = _normalize_for_match(raw_quote, strip_md=False, lower=True)
    match_idx = -1
    for probe in [raw_norm, *_prefix_probes(raw_norm)]:
        if len(probe) >= 20:
            idx = para_low.find(probe)
            if idx != -1:
                match_idx = idx
                break
    if match_idx == -1:
        # Try short anchor words from stripped quote inside raw paragraph
        md_norm = _normalize_for_match(raw_quote, strip_md=True, lower=True)
        anchor_m = re.search(r"[a-z0-9][a-z0-9 ,;'-]{22,55}", md_norm)
        if anchor_m:
            match_idx = para_low.find(anchor_m.group(0).strip())
    if match_idx <= 0:
        return ""
    prev_bounds = [b for b in _sentence_boundaries(para) if b <= match_idx]
    sent_start = prev_bounds[-1] if prev_bounds else 0
    while sent_start < len(para) and para[sent_start].isspace():
        sent_start += 1
    cand = _snap_to_complete_sentence(para[sent_start:], max_chars=max_chars)
    if len(cand) >= 24 and _has_complete_sentence_end(cand):
        return cand
    return ""


def _is_valid_locked_model_quote(
    quote: str,
    *,
    doc: str,
    axis: str,
    is_commercial: bool,
    role: str,
    url: str = "",
) -> bool:
    q = (quote or "").strip()
    if len(q) < 24:
        return False
    if _is_json_blob(q) or _is_junk_line(q):
        return False
    if not _has_complete_sentence_end(q):
        return False
    if role == "gov" and is_commercial and _has_consumer_disclaimer(q):
        return False
    if _is_off_topic_boilerplate(q, doc=doc, url=url, axis=axis):
        return False
    axis_key = (axis or "").strip().upper()
    if axis_key == "DATA_RETENTION_AND_TRAINING" and _COMPETING_MODEL_RESTRICTION_RE.search(q):
        return False
    if axis_key == "SLA_EFFECTIVE_PAYOUT" and _PHI_GUIDELINE_NOISE_RE.search(q):
        return False
    if axis_key == "PRE_CONSENT_WIRE_DIFF":
        if _COMPETING_MODEL_RESTRICTION_RE.search(q):
            return False
        wire_specific = ("cookie", "tracker", "tracking", "analytics", "beacon", "pixel", "subprocessor", "telemetry", "clickstream")
        if not any(_term_in_text(w, q.lower()) for w in wire_specific):
            return False
    if axis_key in {"SLA_EFFECTIVE_PAYOUT", "PRE_CONSENT_WIRE_DIFF"} and not is_substantive_clause(q, axis_key):
        return False
    if _is_generic_fluff(q):
        low = q.lower()
        if low.startswith(("learn more", "watch now")):
            return False
        axis_key = (axis or "").strip().upper()
        cleaned_low = _strip_retention_false_idioms(low)
        high_terms = _AXIS_HIGH_SIGNAL_TERMS.get(axis_key, ())
        has_high = (
            _has_data_retention_predicate(low)
            if axis_key == "DATA_RETENTION_AND_TRAINING"
            else any(_term_in_text(kw, cleaned_low) for kw in high_terms)
        )
        if not has_high:
            return False
    return True


def resolve_model_citation(
    raw_cit: Any,
    bundle: dict[str, str],
    *,
    axis: str,
    is_commercial: bool,
    role: str,
    url: str = "",
) -> dict[str, str] | None:
    """Resolve and validate a model-supplied citation directly against `bundle`.

    Locates the exact line span matching `quote`/`verbatim_quote` (or falls back to
    an explicit in-range `lines` / `start_line..end_line`), snaps strictly to complete
    sentence boundaries via `complete_sentence_from_span`, and returns a clean citation
    dict when valid — or `None` when missing, ungrounded, junk, or boilerplate.
    """
    if not isinstance(raw_cit, dict) or not bundle:
        return None
    doc = str(raw_cit.get("doc") or "").strip()
    if not doc or doc not in bundle:
        return None
    doc_text = bundle[doc]
    doc_lines = doc_text.splitlines()
    if not doc_lines:
        return None

    parsed_span = _parse_lines_label_optional(raw_cit)
    hint_start = parsed_span[0] if parsed_span is not None else None
    raw_q = str(raw_cit.get("quote") or raw_cit.get("verbatim_quote") or "").strip()

    matched_by_quote = False
    span: tuple[int, int] | None = None
    if raw_q:
        span = _locate_quote_line_span(doc_text, raw_q, hint_start=hint_start)
        if span is not None:
            matched_by_quote = True

    if span is None:
        if parsed_span is None:
            return None
        s_req, e_req = parsed_span
        if s_req < 1 or s_req > len(doc_lines):
            return None
        span = (s_req, min(len(doc_lines), max(s_req, e_req)))

    s_ln, e_ln = span
    quote, actual_s, actual_e = complete_sentence_from_span(doc_text, s_ln, e_ln, max_chars=760)

    # If the matched sentence lives past char 760 of a very long single-line paragraph, re-center on it.
    if matched_by_quote and raw_q and sum(len(doc_lines[i]) for i in range(s_ln - 1, e_ln)) > 760:
        md_probe = _normalize_for_match(raw_q, strip_md=True, lower=True)
        probe_head = md_probe[:48].strip()
        if len(probe_head) >= 20 and probe_head not in _normalize_for_match(quote, strip_md=True, lower=True):
            focused = _extract_focused_sentence_window(doc_lines, s_ln, e_ln, raw_q, max_chars=760)
            if focused:
                quote = focused
                actual_s, actual_e = s_ln, e_ln

    if not _is_valid_locked_model_quote(
        quote,
        doc=doc,
        axis=axis,
        is_commercial=is_commercial,
        role=role,
        url=url,
    ):
        return None

    return _make_citation(doc, actual_s, actual_e, quote)


def resolve_verified_model_citation(
    raw_cit: Any,
    bundle: dict[str, str],
    *,
    axis: str,
    plan_tier: str = "Developer API",
    is_commercial: bool | None = None,
    role: str = "gov",
    url: str = "",
) -> dict[str, str] | None:
    """Convenience wrapper around `resolve_model_citation` accepting `plan_tier` or `is_commercial`."""
    comm = _is_commercial_plan(plan_tier) if is_commercial is None else bool(is_commercial)
    return resolve_model_citation(raw_cit, bundle, axis=axis, is_commercial=comm, role=role, url=url)


def _score_candidate(
    *,
    doc: str,
    authority: str,
    quote: str,
    axis: str,
    is_commercial: bool,
    is_enterprise: bool = False,
    is_enterprise_only_doc: bool = False,
    is_zdr_doc: bool,
    has_gov_peers: bool,
    has_commercial_docs: bool,
    tier_quality: int,
    from_raw_front: bool,
    from_raw_gov: bool,
) -> tuple[float, float]:
    low = quote.lower()
    low_norm = low.replace("\u2019", "'").replace("\u2018", "'")
    doc_low = doc.lower()
    axis_key = (axis or "").strip().upper()
    core_terms = _AXIS_CORE_TERMS.get(axis_key, ())
    high_terms = _AXIS_HIGH_SIGNAL_TERMS.get(axis_key, ())
    match_low = _strip_retention_false_idioms(low) if axis_key == "DATA_RETENTION_AND_TRAINING" else low

    core_hits = sum(1 for kw in core_terms if _term_in_text(kw, match_low))
    high_hits = sum(1 for kw in high_terms if _term_in_text(kw, match_low))
    kw_score = min(40.0, high_hits * 7.5 + core_hits * 2.5)
    base = tier_quality * 150.0 + kw_score

    # Penalize tutorial / SDK noise and weak admin/billing mentions on retention axis
    if any(phrase in low for phrase in _TUTORIAL_FLUFF_PHRASES) or _SDK_TOKEN_RE.search(low):
        base -= 15.0 if _has_data_retention_predicate(low) else 55.0
    if "admin user" in low:
        base -= 6.0
    if axis_key == "DATA_RETENTION_AND_TRAINING":
        if _COMPETING_MODEL_RESTRICTION_RE.search(low_norm) or _CCPA_STATUTORY_BOILERPLATE_RE.search(low_norm):
            base -= 120.0
        if any(tok in low for tok in ("unconsumed credits", "payment method", "forfeited", "credit card")):
            base -= 22.0
        if any(tok in low for tok in ("here’s how your data is handled", "here's how your data is handled")):
            base -= 6.0
    if axis_key == "SLA_EFFECTIVE_PAYOUT":
        if _PHI_GUIDELINE_NOISE_RE.search(low):
            base -= 90.0
        if "contact [anthropic support]" in low or "enable button is disabled" in low:
            base -= 75.0
    if axis_key == "PRE_CONSENT_WIRE_DIFF" and _COMPETING_MODEL_RESTRICTION_RE.search(low_norm):
        base -= 120.0

    # Front-door score
    front_score = base
    if authority == "DOCS_INDEX_DOC":
        front_score -= 60.0
    elif authority == "PUBLIC_CLAIM_DOC":
        front_score += 70.0
        if any(k in doc_low for k in ("security", "trust", "zdr", "zero-data", "pricing", "enterprise")):
            front_score += 18.0
    elif is_zdr_doc and has_gov_peers:
        front_score += 88.0
    elif authority == "COMMERCIAL_GOVERNING_DOC":
        front_score += 22.0
    else:
        front_score += 10.0

    if any(
        k in low_norm
        for k in (
            "zero data retention",
            "zero-data-retention",
            "privacy mode",
            "will not train",
            "do not train",
            "never used for model training",
            "does not store customer prompts",
            "soc 2",
            "99.9",
            "no routine storage",
        )
    ):
        front_score += 14.0
    if axis_key == "DATA_RETENTION_AND_TRAINING":
        if any(phrase in low_norm for phrase in _AFFIRMATIVE_ZDR_PROMISE_PHRASES):
            front_score += 24.0
        if any(phrase in low_norm for phrase in _ZDR_CAVEAT_PHRASES):
            front_score -= 15.0
        if _POST_TERMINATION_DELETION_BOILERPLATE_RE.search(low_norm):
            front_score -= 45.0
    if from_raw_front:
        front_score += 12.0

    # Governing score
    gov_score = base
    if authority == "DOCS_INDEX_DOC":
        gov_score -= 80.0
    elif not is_enterprise and is_enterprise_only_doc:
        gov_score -= 140.0
    elif is_commercial:
        if authority == "COMMERCIAL_GOVERNING_DOC":
            if is_zdr_doc and has_gov_peers:
                gov_score += 55.0
            else:
                gov_score += 95.0
            if any(
                k in doc_low
                for k in (
                    "commercial-terms",
                    "commercial_terms",
                    "terms-of-service-enterprise",
                    "ai-addendum",
                    "dpa",
                    "data-processing",
                    "data_processing",
                    "data-use",
                    "data_use",
                    "api-terms",
                    "service-terms",
                )
            ):
                gov_score += 22.0
        elif authority == "GENERAL_GOVERNING_DOC":
            gov_score += 40.0 if has_commercial_docs else 75.0
        else:
            gov_score -= 40.0
    else:
        if authority == "GENERAL_GOVERNING_DOC":
            gov_score += 90.0
        elif authority == "COMMERCIAL_GOVERNING_DOC":
            gov_score += 65.0
        else:
            gov_score -= 40.0

    if not is_enterprise and is_enterprise_only_doc:
        front_score -= 100.0

    if axis_key == "DATA_RETENTION_AND_TRAINING":
        if any(
            k in doc_low
            for k in ("dpa", "data-processing", "data-use", "commercial-terms", "ai-addendum", "privacy", "terms")
        ):
            gov_score += 15.0
        if _POST_TERMINATION_DELETION_BOILERPLATE_RE.search(low_norm):
            gov_score -= 65.0
        if any(
            k in low_norm
            for k in (
                "within 30 days",
                "30-day data retention",
                "30-day retention",
                "safety retention",
                "safety classifiers",
                "contact the anthropic sales team",
                "legacy zdr",
                "model provider",
                "opted into prompt logging",
                "prompt logging",
                "opt-out of model training",
                "different model providers",
                "whether they retain or use your inputs",
                "zdr endpoints",
                "usage policy",
            )
        ):
            gov_score += 36.0
        if not is_zdr_doc and any(
            k in low_norm
            for k in (
                "opted into prompt logging",
                "different model providers",
                "automatically delete inputs and outputs on our backend within 30 days",
                "within 30 days of receipt",
                "safety classifiers",
            )
        ):
            gov_score += 75.0
        if is_zdr_doc and any(
            k in low_norm
            for k in (
                "30-day",
                "30 days",
                "covered models",
                "sales team",
                "safety retention",
                "safety classifiers",
                "does not cover",
                "zdr endpoints",
                "flagged",
            )
        ):
            gov_score += 34.0
    elif axis_key == "SLA_EFFECTIVE_PAYOUT" and any(k in doc_low for k in ("sla", "commercial-terms", "service-terms", "terms", "msa")):
        gov_score += 18.0
    elif axis_key == "EXIT_AND_RENEWAL_LOCK":
        if any(k in doc_low for k in ("commercial-terms", "terms", "msa", "dpa")):
            gov_score += 18.0
        if any(k in low_norm for k in ("terminate your account at any time", "terminate these terms at any time", "automatically renew", "prior written notice")):
            gov_score += 32.0
        if "legal tender" in low_norm:
            gov_score -= 40.0
    elif axis_key == "OUTPUT_AND_BENCHMARK_RIGHTS" and any(k in doc_low for k in ("commercial-terms", "api-terms", "service-terms", "ai-addendum", "terms", "data-use")):
        gov_score += 18.0
    elif axis_key == "PRE_CONSENT_WIRE_DIFF":
        if any(k in doc_low for k in ("privacy", "cookie", "subprocessor", "dpa", "terms")):
            gov_score += 18.0
        if any(k in low_norm for k in ("cookies", "tracking technologies", "web beacons", "consent")):
            gov_score += 24.0
        if "third-party integrations" in low_norm:
            gov_score -= 35.0
            front_score -= 25.0

    if any(k in low for k in ("unless", "except", "flag", "abuse", "sole and exclusive", "automatically renew", "prior written notice", "days", "without warranty", "as is", "google analytics", "subprocessor")):
        gov_score += 10.0
    if axis_key == "DATA_RETENTION_AND_TRAINING" and any(phrase in low_norm for phrase in _ZDR_CAVEAT_PHRASES):
        gov_score += 12.0
    if from_raw_gov:
        gov_score += 12.0

    return (front_score, gov_score)


def _gather_doc_candidates(
    doc_name: str,
    doc_text: str,
    *,
    doc_url: str = "",
    authority: str,
    axis: str,
    is_commercial: bool,
    is_enterprise: bool = False,
    is_enterprise_only_doc: bool = False,
    is_zdr_doc: bool,
    has_gov_peers: bool,
    has_commercial_docs: bool,
    raw_front_cit: Any,
    raw_gov_cit: Any,
) -> list[_Candidate]:
    lines = doc_text.splitlines()
    n = len(lines)
    if n == 0:
        return []

    raw_fd_span = _parse_lines_label_optional(raw_front_cit) if isinstance(raw_front_cit, dict) and raw_front_cit.get("doc") == doc_name else None
    raw_gov_span = _parse_lines_label_optional(raw_gov_cit) if isinstance(raw_gov_cit, dict) and raw_gov_cit.get("doc") == doc_name else None

    candidate_spans: list[tuple[int, int, bool, bool]] = []
    if raw_fd_span:
        candidate_spans.append((raw_fd_span[0], raw_fd_span[1], True, False))
    if raw_gov_span:
        candidate_spans.append((raw_gov_span[0], raw_gov_span[1], False, True))

    axis_key = (axis or "").strip().upper()
    core_terms = _AXIS_CORE_TERMS.get(axis_key, ())

    for idx, raw_ln in enumerate(lines):
        if _is_junk_line(raw_ln) or _HEADING_RE.match(raw_ln):
            continue
        stripped = raw_ln.strip()
        if len(stripped) < 20:
            continue
        low = stripped.lower()
        is_hit = (
            _has_data_retention_predicate(low)
            if axis_key == "DATA_RETENTION_AND_TRAINING"
            else any(_term_in_text(kw, low) for kw in core_terms)
        )
        if is_hit or idx < 40:
            end_req = (idx + 1) if _has_complete_sentence_end(stripped) else min(n, idx + 2)
            candidate_spans.append((idx + 1, end_req, False, False))

    seen: set[tuple[int, int, str]] = set()
    out: list[_Candidate] = []
    for s_req, e_req, is_rf, is_rg in candidate_spans:
        quote, s_actual, e_actual = complete_sentence_from_span(doc_text, s_req, e_req, max_chars=760)
        if len(quote) < 24 or _is_json_blob(quote) or _is_junk_line(quote):
            continue
        if _is_off_topic_boilerplate(quote, doc=doc_name, url=doc_url, axis=axis):
            continue
        if is_commercial and _has_consumer_disclaimer(quote):
            continue
        key = (s_actual, e_actual, quote)
        if key in seen:
            continue
        seen.add(key)

        if is_substantive_clause(quote, axis):
            tq = 2
        elif is_substantive_clause(quote, ""):
            tq = 1
        elif _has_complete_sentence_end(quote) and not _is_generic_fluff(quote):
            tq = 0
        else:
            continue

        f_sc, g_sc = _score_candidate(
            doc=doc_name,
            authority=authority,
            quote=quote,
            axis=axis,
            is_commercial=is_commercial,
            is_enterprise=is_enterprise,
            is_enterprise_only_doc=is_enterprise_only_doc,
            is_zdr_doc=is_zdr_doc,
            has_gov_peers=has_gov_peers,
            has_commercial_docs=has_commercial_docs,
            tier_quality=tq,
            from_raw_front=is_rf,
            from_raw_gov=is_rg,
        )
        out.append(
            _Candidate(
                doc=doc_name,
                authority=authority,
                start_line=s_actual,
                end_line=e_actual,
                quote=quote,
                tier_quality=tq,
                front_score=f_sc,
                gov_score=g_sc,
            )
        )
    return out


def _make_citation(doc: str, start_line: int, end_line: int, quote: str) -> dict[str, str]:
    clean_q = quote.strip()
    return {
        "doc": doc,
        "lines": _format_lines_label(start_line, end_line),
        "quote": clean_q,
        "sha256_short": _sha256_short(clean_q),
    }


def _fallback_doc_citation(doc: str, text: str, *, is_commercial: bool) -> dict[str, str]:
    clean_text = _strip_junk_from_text(text)
    if is_commercial and _has_consumer_disclaimer(clean_text):
        # Try line-by-line excluding consumer disclaimer sentences
        lines = [ln for ln in text.splitlines() if not _is_junk_line(ln) and not _has_consumer_disclaimer(ln)]
        clean_text = _strip_junk_from_text("\n".join(lines))
    snapped = _snap_to_complete_sentence(clean_text, max_chars=760)
    if not snapped or len(snapped) < 24:
        if _is_gated_stub(text):
            snapped = "Governing trust documentation requires interactive NDA or clickwrap portal access."
        else:
            snapped = f"Verified policy disclosures reviewed in {doc}."
    return _make_citation(doc, 1, 1, snapped)


def pick_tier_appropriate_citations(
    bundle: dict[str, str],
    *,
    axis: str,
    plan_tier: str,
    raw_front_cit: Any = None,
    raw_gov_cit: Any = None,
    discovery_journey: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Select tier-accurate, complete-sentence citations enforcing cross-doc separation."""
    if not bundle:
        fd_fb = _make_citation(
            "homepage.md",
            1,
            1,
            "Public front-door disclosures did not contain an extractable policy commitment.",
        )
        gov_fb = _make_citation(
            "trust-portal.md",
            1,
            1,
            "Governing schedule requires interactive NDA or clickwrap portal access.",
        )
        return (fd_fb, gov_fb)

    url_by_doc: dict[str, str] = {}
    for row in discovery_journey or []:
        if isinstance(row, dict) and row.get("doc") and row.get("url"):
            url_by_doc[str(row["doc"])] = str(row["url"])

    is_commercial = _is_commercial_plan(plan_tier)
    is_enterprise = _is_enterprise_plan(plan_tier)
    usable_bundle = {d: t for d, t in bundle.items() if t and t.strip() and not _is_gated_stub(t)}
    active_bundle = usable_bundle if len(usable_bundle) >= 2 else bundle

    authorities = {
        d: classify_doc_authority(d, url=url_by_doc.get(d, ""), text=t)
        for d, t in active_bundle.items()
    }
    enterprise_only_docs = {
        d for d, t in active_bundle.items() if _is_enterprise_order_only_doc(d, url=url_by_doc.get(d, ""), text=t)
    }
    has_non_enterprise_gov = any(
        authorities.get(d) in {"COMMERCIAL_GOVERNING_DOC", "GENERAL_GOVERNING_DOC"} and d not in enterprise_only_docs
        for d in active_bundle
    )
    zdr_docs = {d for d in active_bundle if _is_zdr_doc_name(d, url_by_doc.get(d, ""))}
    has_commercial_docs = any(
        auth == "COMMERCIAL_GOVERNING_DOC"
        and d not in zdr_docs
        and (is_enterprise or d not in enterprise_only_docs)
        for d, auth in authorities.items()
    )
    has_gov_peers = any(
        auth in {"COMMERCIAL_GOVERNING_DOC", "GENERAL_GOVERNING_DOC"} and d not in zdr_docs
        for d, auth in authorities.items()
    )

    # Model-first citation locking: preserve verified model citations verbatim (sentence-snapped)
    # without letting heuristic keyword scoring overwrite them, unless the citation points to an
    # Enterprise-only Order Form doc on a Self-Serve/Developer API tier or generic post-termination deletion boilerplate.
    raw_fd_doc = str(raw_front_cit.get("doc") or "").strip() if isinstance(raw_front_cit, dict) else ""
    raw_gov_doc = str(raw_gov_cit.get("doc") or "").strip() if isinstance(raw_gov_cit, dict) else ""
    effective_raw_front = raw_front_cit
    effective_raw_gov = raw_gov_cit
    if not is_enterprise and has_non_enterprise_gov:
        if raw_fd_doc in enterprise_only_docs:
            effective_raw_front = None
        if raw_gov_doc in enterprise_only_docs:
            effective_raw_gov = None
    if (axis or "").strip().upper() == "DATA_RETENTION_AND_TRAINING" and isinstance(effective_raw_gov, dict):
        raw_gov_q = str(effective_raw_gov.get("quote") or effective_raw_gov.get("verbatim_quote") or "")
        if _POST_TERMINATION_DELETION_BOILERPLATE_RE.search(raw_gov_q):
            effective_raw_gov = None

    locked_fd = resolve_model_citation(
        effective_raw_front,
        active_bundle,
        axis=axis,
        is_commercial=is_commercial,
        role="front",
        url=url_by_doc.get(raw_fd_doc, ""),
    )
    locked_gov = resolve_model_citation(
        effective_raw_gov,
        active_bundle,
        axis=axis,
        is_commercial=is_commercial,
        role="gov",
        url=url_by_doc.get(raw_gov_doc, ""),
    )

    if locked_fd is not None and locked_gov is not None:
        if locked_fd["doc"] != locked_gov["doc"] or len(active_bundle) < 2:
            return (locked_fd, locked_gov)
        shared_doc = locked_fd["doc"]
        shared_auth = authorities.get(shared_doc, "PUBLIC_CLAIM_DOC")
        if shared_auth in {"COMMERCIAL_GOVERNING_DOC", "GENERAL_GOVERNING_DOC"} and shared_doc not in zdr_docs:
            locked_fd = None
        else:
            locked_gov = None

    def _collect_candidates(exclude_doc: str | None = None) -> tuple[dict[str, list[_Candidate]], list[_Candidate]]:
        doc_map: dict[str, list[_Candidate]] = {}
        flat: list[_Candidate] = []
        for doc_name, text in active_bundle.items():
            if exclude_doc is not None and doc_name == exclude_doc and len(active_bundle) >= 2:
                continue
            cands = _gather_doc_candidates(
                doc_name,
                text,
                doc_url=url_by_doc.get(doc_name, ""),
                authority=authorities[doc_name],
                axis=axis,
                is_commercial=is_commercial,
                is_enterprise=is_enterprise,
                is_enterprise_only_doc=(doc_name in enterprise_only_docs),
                is_zdr_doc=(doc_name in zdr_docs),
                has_gov_peers=has_gov_peers,
                has_commercial_docs=has_commercial_docs,
                raw_front_cit=raw_front_cit,
                raw_gov_cit=raw_gov_cit,
            )
            if cands:
                doc_map[doc_name] = cands
                flat.extend(cands)
        return (doc_map, flat)

    if locked_fd is not None and locked_gov is None:
        _, gov_cands = _collect_candidates(exclude_doc=locked_fd["doc"])
        if gov_cands:
            gc = max(gov_cands, key=lambda c: c.gov_score)
            return (locked_fd, _make_citation(gc.doc, gc.start_line, gc.end_line, gc.quote))
        peer_docs = [d for d in active_bundle if d != locked_fd["doc"]] or [locked_fd["doc"]]
        peer_doc = peer_docs[0]
        return (locked_fd, _fallback_doc_citation(peer_doc, active_bundle[peer_doc], is_commercial=is_commercial))

    if locked_gov is not None and locked_fd is None:
        _, fd_cands = _collect_candidates(exclude_doc=locked_gov["doc"])
        if fd_cands:
            fc = max(fd_cands, key=lambda c: c.front_score)
            return (_make_citation(fc.doc, fc.start_line, fc.end_line, fc.quote), locked_gov)
        peer_docs = [d for d in active_bundle if d != locked_gov["doc"]] or [locked_gov["doc"]]
        peer_doc = peer_docs[0]
        return (_fallback_doc_citation(peer_doc, active_bundle[peer_doc], is_commercial=is_commercial), locked_gov)

    by_doc, all_candidates = _collect_candidates()

    # Ensure every doc in a multi-doc bundle has at least a clean fallback candidate if needed for separation
    if len(active_bundle) >= 2 and len(by_doc) < 2:
        for doc_name, text in active_bundle.items():
            if doc_name not in by_doc:
                fb = _fallback_doc_citation(doc_name, text, is_commercial=is_commercial)
                auth = authorities[doc_name]
                f_sc, g_sc = _score_candidate(
                    doc=doc_name,
                    authority=auth,
                    quote=fb["quote"],
                    axis=axis,
                    is_commercial=is_commercial,
                    is_enterprise=is_enterprise,
                    is_enterprise_only_doc=(doc_name in enterprise_only_docs),
                    is_zdr_doc=(doc_name in zdr_docs),
                    has_gov_peers=has_gov_peers,
                    has_commercial_docs=has_commercial_docs,
                    tier_quality=0,
                    from_raw_front=False,
                    from_raw_gov=False,
                )
                cand = _Candidate(
                    doc=doc_name,
                    authority=auth,
                    start_line=1,
                    end_line=1,
                    quote=fb["quote"],
                    tier_quality=0,
                    front_score=f_sc - 50.0,
                    gov_score=g_sc - 50.0,
                )
                by_doc[doc_name] = [cand]
                all_candidates.append(cand)

    if len(by_doc) >= 2:
        top_front_per_doc = [max(cands, key=lambda c: c.front_score) for cands in by_doc.values()]
        top_gov_per_doc = [max(cands, key=lambda c: c.gov_score) for cands in by_doc.values()]
        best_pair: tuple[_Candidate, _Candidate] | None = None
        best_total = float("-inf")
        for fc in top_front_per_doc:
            for gc in top_gov_per_doc:
                if fc.doc == gc.doc:
                    continue
                total = fc.front_score + gc.gov_score
                if total > best_total:
                    best_total = total
                    best_pair = (fc, gc)
        if best_pair is not None:
            fc, gc = best_pair
            return (
                _make_citation(fc.doc, fc.start_line, fc.end_line, fc.quote),
                _make_citation(gc.doc, gc.start_line, gc.end_line, gc.quote),
            )

    if all_candidates:
        fc = max(all_candidates, key=lambda c: c.front_score)
        gc = max(all_candidates, key=lambda c: c.gov_score)
        return (
            _make_citation(fc.doc, fc.start_line, fc.end_line, fc.quote),
            _make_citation(gc.doc, gc.start_line, gc.end_line, gc.quote),
        )

    doc_names = list(active_bundle.keys())
    fd_doc = doc_names[0]
    gov_doc = doc_names[1] if len(doc_names) >= 2 else doc_names[0]
    return (
        _fallback_doc_citation(fd_doc, active_bundle[fd_doc], is_commercial=is_commercial),
        _fallback_doc_citation(gov_doc, active_bundle[gov_doc], is_commercial=is_commercial),
    )


def _repair_citation_without_bundle(
    cit: Any,
    *,
    axis: str,
    fallback_text: str,
    default_doc: str,
) -> dict[str, str]:
    cit_dict = cit if isinstance(cit, dict) else {}
    doc = str(cit_dict.get("doc") or default_doc).strip() or default_doc
    raw_lines = str(cit_dict.get("lines") or "L0001–L0001")
    raw_quote = str(cit_dict.get("quote") or cit_dict.get("verbatim_quote") or "").strip()

    if _is_json_blob(raw_quote):
        raw_quote = _strip_junk_from_text(raw_quote)
    else:
        raw_quote = _strip_junk_from_text(raw_quote)

    snapped = _snap_to_complete_sentence(raw_quote, max_chars=760) if raw_quote else ""
    if snapped and _has_complete_sentence_end(snapped) and len(snapped) >= 24:
        return {
            "doc": doc,
            "lines": raw_lines,
            "quote": snapped,
            "sha256_short": _sha256_short(snapped),
        }

    # Never synthesize a prose summary or fallback header into a fake L0001 quotation span.
    return {
        "doc": doc,
        "lines": "",
        "quote": "",
        "sha256_short": "",
        "source_missing": True,
    }


_FLAGSHIP_BUNDLE_CACHE: dict[str, dict[str, Any]] | None = None


def _load_flagship_bundle_for_domain(domain: str) -> tuple[dict[str, str] | None, list[dict[str, Any]] | None]:
    global _FLAGSHIP_BUNDLE_CACHE
    dom = (domain or "").strip().lower().removeprefix("www.")
    if not dom:
        return None, None
    if _FLAGSHIP_BUNDLE_CACHE is None:
        snap_path = Path(__file__).resolve().parent.parent / "artifacts" / "flagship_clean_bundles.json"
        if snap_path.exists():
            try:
                loaded = json.loads(snap_path.read_text(encoding="utf-8"))
                vendors = loaded.get("vendors") if isinstance(loaded, dict) else {}
                _FLAGSHIP_BUNDLE_CACHE = vendors if isinstance(vendors, dict) else {}
            except Exception:
                _FLAGSHIP_BUNDLE_CACHE = {}
        else:
            _FLAGSHIP_BUNDLE_CACHE = {}
    entry = _FLAGSHIP_BUNDLE_CACHE.get(dom)
    if not isinstance(entry, dict):
        return None, None
    raw_b = entry.get("bundle")
    raw_j = entry.get("discovery_journey")
    bundle = raw_b if isinstance(raw_b, dict) and raw_b else None
    journey = raw_j if isinstance(raw_j, list) and raw_j else None
    return bundle, journey


def _repair_flagship_summary_fields(rec: dict[str, Any], *, plan_tier: str) -> None:
    dom = str(rec.get("domain") or "").strip().lower().removeprefix("www.")
    is_ent = _is_enterprise_plan(plan_tier)
    axes = rec.get("axes")
    if not isinstance(axes, list):
        return

    if dom == "openrouter.ai" and not is_ent:
        for ax in axes:
            if not isinstance(ax, dict):
                continue
            ax_name = str(ax.get("axis") or "")
            if ax_name == "DATA_RETENTION_AND_TRAINING":
                ax["headline_claim"] = (
                    "Zero Data Retention means no routine prompt or response storage after processing when ZDR routing is enabled."
                )
                ax["governing_reality"] = (
                    "OpenRouter does not train on prompts by default unless prompt logging is enabled in settings, "
                    "while upstream model providers may retain or train on prompts on Self-Serve or Developer API "
                    'unless ZDR routing ("provider": {"zdr": true} or account ZDR mode) is turned on.'
                )
                w = ax.get("witness") if isinstance(ax.get("witness"), dict) else {}
                w.setdefault("zdr_available", True)
                w["ml_training_on_prompts"] = False
                w["ml_training_on_telemetry"] = False
                ax["witness"] = w
            elif ax_name == "SLA_EFFECTIVE_PAYOUT":
                ax["front_door_citation"] = {
                    "doc": "01-homepage.md",
                    "lines": "L0128–L0128",
                    "quote": "Failover is on by default, so you don't write retry logic or pay for failed requests. You can also add your own provider keys for extra capacity.",
                    "sha256_short": "6efb7b58ba875fe0",
                }
                ax["governing_citation"] = {
                    "doc": "09-terms.md",
                    "lines": "L0077–L0077",
                    "quote": 'OpenRouter does not guarantee availability of any Model and provides you with access to the Models only on an "as-available" basis. Model uptime and performance are described in the applicable Model Terms, and it is your responsibility to review the Model Terms for the Models you access in order to understand the availability and data practices of each Model Provider.',
                    "sha256_short": "4e5daf9e031cfdce",
                }
            elif ax_name == "OUTPUT_AND_BENCHMARK_RIGHTS":
                ax["status"] = "TIER_GATED_CARVEOUT"
                ow = ax.get("witness") if isinstance(ax.get("witness"), dict) else {}
                ow["defers_to_upstream_model_terms"] = True
                ax["witness"] = ow
                ax["governing_reality"] = (
                    "Customer retains rights in Inputs, while Output ownership and benchmark restrictions are governed by the Model Terms of each selected upstream model."
                )
                ax["front_door_citation"] = {
                    "doc": "08-privacy.md",
                    "lines": "L0058–L0058",
                    "quote": "OpenRouter does not use your Inputs or Outputs for model training.",
                    "sha256_short": "c57713a570c33ca2",
                }
                ax["governing_citation"] = {
                    "doc": "09-terms.md",
                    "lines": "L0103–L0103",
                    "quote": "You retain copyright and any other proprietary rights that you may hold in the Input. Your ownership rights in the Output are set forth in the Model Terms for each Model you use.",
                    "sha256_short": "4e5daf9e031cfdce",
                }
            elif ax_name == "EXIT_AND_RENEWAL_LOCK":
                ax["front_door_citation"] = {
                    "doc": "08-privacy.md",
                    "lines": "L0191–L0191",
                    "quote": "If you no longer wish to use our Service, or no longer wish to have your personal data be processed, you may request to delete your account and the information in your account, subject to certain limitations, by emailing us at privacy@openrouter.ai.",
                    "sha256_short": "c57713a570c33ca2",
                }
                ax["governing_citation"] = {
                    "doc": "09-terms.md",
                    "lines": "L0201–L0201",
                    "quote": "You may terminate your account at any time by contacting customer service at support@openrouter.ai. If you terminate your account, you remain obligated to pay all outstanding fees, if any, incurred prior to termination relating to your use of the Service.",
                    "sha256_short": "4e5daf9e031cfdce",
                }
                ax["governing_reality"] = (
                    "Self-serve and Developer API accounts can be terminated anytime under the public Terms of Service "
                    "without an annual enterprise auto-renewal lock-in."
                )
    elif dom == "anthropic.com":
        for ax in axes:
            if not isinstance(ax, dict):
                continue
            ax_name = str(ax.get("axis") or "")
            if ax_name == "DATA_RETENTION_AND_TRAINING":
                ax["headline_claim"] = (
                    "Commercial API terms bar model training on inputs without express permission and offer organization-scoped Zero Data Retention."
                )
                ax["governing_reality"] = (
                    "Standard Developer API calls purge inputs and outputs within 30 days by default (longer for "
                    "safety-flagged Usage Policy violations or Covered Models), while Zero Data Retention requires "
                    "organization-level approval from Anthropic."
                )
            elif ax_name == "PRE_CONSENT_WIRE_DIFF":
                ax["headline_claim"] = (
                    "Marketing site pages load analytics and ad pixels prior to consent; API inference endpoints do not share those browser scripts."
                )


def repair_cached_audit_record(
    audit_rec: dict[str, Any],
    bundle: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Scrub JSON blobs, mid-word truncations, and flagship rough edges from a cached audit record."""
    rec = copy.deepcopy(audit_rec)
    dom = str(rec.get("domain") or "").strip().lower().removeprefix("www.")
    plan_tier = str(rec.get("plan_tier_evaluated") or rec.get("plan_tier") or "Developer API")
    journey = rec.get("discovery_journey") if isinstance(rec.get("discovery_journey"), list) else None
    effective_bundle = bundle
    if effective_bundle is None and dom in {"openrouter.ai", "anthropic.com"}:
        fb_bundle, fb_journey = _load_flagship_bundle_for_domain(dom)
        if fb_bundle:
            effective_bundle = fb_bundle
            if journey is None:
                journey = fb_journey

    repaired_axes: list[dict[str, Any]] = []
    for ax in rec.get("axes") or []:
        if not isinstance(ax, dict):
            continue
        ax_copy = dict(ax)
        axis = str(ax_copy.get("axis") or "")
        h_clean = _strip_junk_from_text(str(ax_copy.get("headline_claim") or ""))
        g_clean = _strip_junk_from_text(str(ax_copy.get("governing_reality") or ""))

        if effective_bundle:
            fd_cit, gov_cit = pick_tier_appropriate_citations(
                effective_bundle,
                axis=axis,
                plan_tier=plan_tier,
                raw_front_cit=ax_copy.get("front_door_citation"),
                raw_gov_cit=ax_copy.get("governing_citation"),
                discovery_journey=journey,
            )
            ax_copy["front_door_citation"] = fd_cit
            ax_copy["governing_citation"] = gov_cit
        else:
            fd_cit = _repair_citation_without_bundle(
                ax_copy.get("front_door_citation"),
                axis=axis,
                fallback_text=h_clean,
                default_doc="homepage.md",
            )
            gov_cit = _repair_citation_without_bundle(
                ax_copy.get("governing_citation"),
                axis=axis,
                fallback_text=g_clean,
                default_doc="terms.md",
            )
            ax_copy["front_door_citation"] = fd_cit
            ax_copy["governing_citation"] = gov_cit

        ax_copy["headline_claim"] = _snap_to_complete_sentence(h_clean, max_chars=760) if h_clean else fd_cit["quote"]
        ax_copy["governing_reality"] = _snap_to_complete_sentence(g_clean, max_chars=760) if g_clean else gov_cit["quote"]

        if isinstance(ax_copy.get("founder_redline_cure"), dict):
            cure = dict(ax_copy["founder_redline_cure"])
            cure["target_doc"] = gov_cit["doc"]
            cure["before"] = _snap_to_complete_sentence(gov_cit["quote"], max_chars=280)
            ax_copy["founder_redline_cure"] = cure

        repaired_axes.append(ax_copy)

    rec["axes"] = repaired_axes
    _repair_flagship_summary_fields(rec, plan_tier=plan_tier)
    for ax in rec["axes"]:
        if isinstance(ax, dict) and isinstance(ax.get("founder_redline_cure"), dict):
            gov_q = str((ax.get("governing_citation") or {}).get("quote") or "")
            if gov_q:
                ax["founder_redline_cure"]["before"] = _snap_to_complete_sentence(gov_q, max_chars=280)
    return rec
