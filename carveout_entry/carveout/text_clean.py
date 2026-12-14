"""Text sanitization and sentence-complete quote extraction for scraped policy bundles.

Strips Next.js / RSC / Mintlify hydration payloads, cookie-banner button chrome,
navigation bars, script/style fragments, and LLM prompt banners while preserving
authentic headings, numbered legal clauses, markdown tables, and access-gate notices.
"""

from __future__ import annotations

import re

_SCRAPED_LLM_BANNER_RE = re.compile(
    r"(?:if you['\u2019]?re an (?:llm|ai\b)|ignore (?:all )?previous instructions|llms\.txt|llms-full\.txt)",
    re.IGNORECASE,
)

_RSC_FLIGHT_PREFIX_RE = re.compile(r'^[0-9a-f]{1,4}:(?:\["\$"|\{"|I\[|T[0-9a-f]+,)', re.IGNORECASE)

_HYDRATION_JSON_KEYS: tuple[str, ...] = (
    '"sourcePath"',
    '"pageProps"',
    '"frontmatter"',
    '"compiledSource"',
    '"buildId"',
    '"__next',
    '"breadcrumbs"',
    '"slug"',
    '"props"',
    '"page":',
)

_COOKIE_CHROME_EXACT_RE = re.compile(
    r"^(?:accept all cookies|accept cookies|accept all|reject all cookies|reject all|"
    r"decline all cookies|decline all|cookie preferences|manage cookies?|manage cookie preferences|"
    r"cookie settings|customize cookies|save cookie preferences|save preferences|"
    r"allow all cookies|only necessary cookies|essential cookies only)$",
    re.IGNORECASE,
)

_COOKIE_CHROME_PHRASE_RE = re.compile(
    r"(?:accept all cookies|reject all cookies|cookie preferences|manage cookie(?:s| preferences)?|"
    r"cookie settings|customize cookies)",
    re.IGNORECASE,
)

_NAV_EXACT_RE = re.compile(
    r"^(?:skip to (?:main )?(?:content|navigation)|sign in|log in|login|sign up|signup|"
    r"menu|open menu|close menu|toggle navigation|toggle menu|copy page|copy as markdown|"
    r"view as markdown|ask ai|was this page helpful\??|search\.\.\.|⌘k|ctrl\+k)$",
    re.IGNORECASE,
)

_NAV_PIPE_WORDS: frozenset[str] = frozenset(
    {
        "home",
        "product",
        "products",
        "features",
        "solutions",
        "pricing",
        "docs",
        "documentation",
        "blog",
        "careers",
        "about",
        "contact",
        "support",
        "status",
        "changelog",
        "sign in",
        "log in",
        "login",
        "sign up",
        "get started",
        "menu",
        "security",
        "privacy",
        "terms",
        "legal",
        "cookie preferences",
        "manage cookies",
    }
)

_SCRIPT_STYLE_TAG_RE = re.compile(r"^</?(?:script|style|noscript)\b", re.IGNORECASE)
_JS_FRAGMENT_RE = re.compile(
    r"^(?:window\.[A-Za-z0-9_$.]+\s*=|document\.(?:cookie|getElementById|querySelector|write|createElement)\b|"
    r"\(\s*\(\s*\)\s*=>|\(function\s*\(|function\s+[A-Za-z0-9_$]*\s*\([^)]*\)\s*\{|"
    r"/\*\s*@__PURE__\s*\*/|@(?:media|keyframes|import|font-face)\b)"
)
_CSS_RULE_RE = re.compile(
    r"^(?:\.[a-zA-Z_-][a-zA-Z0-9_-]*\s*\{|(?:font-family|background-color|border-radius|z-index|--tw-|--next-)[a-z0-9-]*\s*:)"
)

_MD_LINK_ONLY_RE = re.compile(r"^\[([^\]]+)\]\([^)]*\)$")
_GLUE_LINK_BEFORE_RE = re.compile(
    r"([a-z0-9.,:;!?])\[((?:Learn more|Read more|View|See|Open|More|Here|Details|"
    r"Click here|Subprocessors|Privacy Policy|Terms of Service)[^\]]*)\]",
    re.IGNORECASE,
)
_GLUE_LINK_AFTER_PAREN_RE = re.compile(
    r"\)\[((?:Learn more|Read more|View|See|Open|More|Here|Details)[^\]]*)\]",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r'[.!?]["”\'\)\]]*$')
_SENTENCE_BOUNDARY_RE = re.compile(r'(?:[.!?]["”\'\)\]]?(?=\s|$)|;\s)')


def _unwrap_nav_item(raw: str) -> str:
    txt = raw.strip()
    txt = re.sub(r"^(?:[-*•]\s*)", "", txt).strip()
    m = _MD_LINK_ONLY_RE.match(txt)
    if m:
        txt = m.group(1).strip()
    elif txt.startswith("[") and txt.endswith("]"):
        txt = txt[1:-1].strip()
    return re.sub(r"\s+", " ", txt).rstrip(".").strip()


def is_junk_scrape_line(line: str) -> bool:
    """Return True if `line` is hydration JSON, cookie-banner chrome, nav boilerplate, or script/style noise."""
    s = (line or "").strip()
    if not s:
        return False

    if _SCRAPED_LLM_BANNER_RE.search(s):
        return True

    if "self.__next_f" in s or "__next_f.push" in s or "__NEXT_DATA__" in s:
        return True
    if '{"page":' in s or '"sourcePath":' in s or '"pageProps"' in s or '{"props":' in s:
        return True
    if _RSC_FLIGHT_PREFIX_RE.match(s):
        return True
    if s.startswith("{") and any(k in s for k in _HYDRATION_JSON_KEYS):
        return True

    if _SCRIPT_STYLE_TAG_RE.match(s) or _JS_FRAGMENT_RE.match(s) or _CSS_RULE_RE.match(s):
        return True

    plain = _unwrap_nav_item(s)
    if plain and (_NAV_EXACT_RE.match(plain) or _COOKIE_CHROME_EXACT_RE.match(plain)):
        return True

    if len(s) <= 140 and len(_COOKIE_CHROME_PHRASE_RE.findall(s)) >= 2:
        return True

    if s.count("|") >= 2:
        # Preserve markdown table alignment dividers (e.g., `| --- | --- |`)
        if re.match(r"^\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$", s):
            return False
        parts = [p.strip() for p in s.split("|") if p.strip()]
        if len(parts) >= 3:
            unwrapped = [_unwrap_nav_item(p) for p in parts]
            is_table_row = s.startswith("|") and s.endswith("|")
            has_policy_metrics = any(
                re.search(r"[.!?]$|\$\d|\d+\s*(?:days?|hours?|%|ms|gb|mb|usd)", u, re.IGNORECASE)
                for u in unwrapped
            )
            if not is_table_row:
                if all(len(u) <= 32 for u in unwrapped) and not has_policy_metrics:
                    return True
            else:
                nav_hits = sum(1 for u in unwrapped if u.lower() in _NAV_PIPE_WORDS)
                if nav_hits >= 2 and all(len(u) <= 24 for u in unwrapped) and not has_policy_metrics:
                    return True

    return False


def clean_scraped_policy_markdown(md: str) -> str:
    """Remove scrape noise and repair HTML-to-markdown transition glues while preserving policy structure."""
    if not md:
        return ""
    normalized = md.replace("\r\n", "\n").replace("\r", "\n")
    kept = [ln.rstrip() for ln in normalized.splitlines() if not is_junk_scrape_line(ln)]
    text = "\n".join(kept)
    text = _GLUE_LINK_BEFORE_RE.sub(r"\1 [\2]", text)
    text = _GLUE_LINK_AFTER_PAREN_RE.sub(r") [\1]", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_complete_sentence_quote(
    doc_text: str,
    start_line: int,
    end_line: int,
    *,
    max_chars: int = 760,
) -> tuple[str, int, int]:
    """Extract 1-indexed `start_line..end_line` as a sentence-complete verbatim normalized substring.

    Returns `(quote_text, actual_start_line, actual_end_line)` where `re.sub(r"\\s+", " ", quote_text)`
    is guaranteed to appear verbatim inside `re.sub(r"\\s+", " ", doc_text)`.
    """
    lines = (doc_text or "").splitlines()
    if not lines:
        return "", max(1, int(start_line)), max(1, int(end_line))

    n_lines = len(lines)
    actual_start = max(1, min(int(start_line), n_lines))
    actual_end = max(actual_start, min(int(end_line), n_lines))

    while actual_start < actual_end and (not lines[actual_start - 1].strip() or is_junk_scrape_line(lines[actual_start - 1])):
        actual_start += 1
    while actual_end > actual_start and (not lines[actual_end - 1].strip() or is_junk_scrape_line(lines[actual_end - 1])):
        actual_end -= 1

    if not lines[actual_start - 1].strip():
        return "", actual_start, actual_end

    def _join_norm(s_idx: int, e_idx: int) -> str:
        return re.sub(r"\s+", " ", " ".join(lines[s_idx - 1 : e_idx])).strip()

    joined = _join_norm(actual_start, actual_end)

    if (
        joined
        and not lines[actual_end - 1].lstrip().startswith("#")
        and not _SENTENCE_END_RE.search(joined)
        and actual_end < n_lines
    ):
        next_ln = lines[actual_end]
        if (
            next_ln.strip()
            and not is_junk_scrape_line(next_ln)
            and not next_ln.lstrip().startswith("#")
            and _SENTENCE_BOUNDARY_RE.search(next_ln.strip())
        ):
            candidate = _join_norm(actual_start, actual_end + 1)
            if len(candidate) <= max_chars + 160:
                actual_end += 1
                joined = candidate

    if len(joined) > max_chars:
        snap_idx: int | None = None
        for m in _SENTENCE_BOUNDARY_RE.finditer(joined):
            end_pos = m.start() + 1 if m.group(0).startswith(";") else m.end()
            if end_pos > max_chars:
                break
            if end_pos >= 80:
                snap_idx = end_pos

        if snap_idx is not None:
            joined = joined[:snap_idx].rstrip()
        else:
            ws_pos = joined.rfind(" ", 0, max_chars + 1)
            if ws_pos > 0:
                joined = joined[:ws_pos].rstrip()
            else:
                joined = joined[:max_chars]

        while actual_end > actual_start and len(_join_norm(actual_start, actual_end - 1)) >= len(joined):
            actual_end -= 1

    return joined, actual_start, actual_end
