"""Deterministic 4-gate verifier and shaped GRPO reward scorer for RedlineRL.

Enforces all four gates on every candidate redline response:
  - Gate 1 (Minimal Surgical Edit): 0.12 <= word_edit_ratio <= 0.38
      Unchanged/cosmetic edits (< 0.12) fail; wholesale boilerplate rewrites (> 0.38) fail.
  - Gate 2 (Deal-Context Preservation): 100% of immutable deal anchors (section header,
      party legal names, defined terms, governing law, commercial figure/region/codename)
      preserved intact.
  - Gate 3 (All Trap Invariants Eliminated & Positive Protections Present):
      Deterministic polarity-aware legal & numerical verification across all 3 compound
      sub-traps of the item's clause family.
  - Gate 4 (Grammatical & Structural Integrity):
      Valid JSON schema (`redlined_clause`, `rationale`), balanced parentheses/quotes/brackets,
      no placeholder/markdown/diff artifacts, clean terminal punctuation, and substantive rationale.
"""

from __future__ import annotations

import re
from typing import Any

from redlinerl.prompts import extract_json_payload, parse_muse_glimmer_completion
from redlinerl.schemas import GateResult, RedlineClauseItem, VerificationVerdict

MIN_SURGICAL_EDIT_RATIO = 0.12
MAX_SURGICAL_EDIT_RATIO = 0.38

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9$%]+(?:[-'][A-Za-z0-9%]+)*")

_WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "no": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fourteen": 14,
    "fifteen": 15,
    "eighteen": 18,
    "twenty": 20,
    "twenty-four": 24,
    "twenty four": 24,
    "twenty-five": 25,
    "thirty": 30,
    "thirty-six": 36,
    "thirty six": 36,
    "forty-five": 45,
    "forty five": 45,
    "forty-eight": 48,
    "forty eight": 48,
    "sixty": 60,
    "seventy-two": 72,
    "seventy two": 72,
    "seventy-five": 75,
    "ninety": 90,
    "ninety-six": 96,
    "one hundred twenty": 120,
    "one hundred fifty": 150,
    "one hundred sixty-eight": 168,
    "one hundred eighty": 180,
}

_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[\s*(?:INSERT|TBD|TODO|PLACEHOLDER|REDACTED|PARTY|AMOUNT|DATE)\b", re.IGNORECASE),
    re.compile(r"<\s*(?:INSERT|TBD|TODO|PLACEHOLDER|REDACTED)\b", re.IGNORECASE),
    re.compile(r"\b(?:TODO|FIXME|TBD)\b"),
    re.compile(r"```"),
    re.compile(r"~~|\+\+\+|---|<<<<<<<|>>>>>>>"),
)

_DUP_WORD_RE = re.compile(
    r"\b(shall|the|and|or|to|of|in|for|not|be|is|are|may|will|party|neither|each|within|under)\s+\1\b",
    flags=re.IGNORECASE,
)

# Windowed negation guard: checks up to 5 preceding tokens inside the same clause/subclause
# so negated positive substrings (e.g. "not excluded from", "no obligation to delete",
# "not required to notify", "no refund") cannot spoof Gate 3 positive markers.
_NEGATION_PREFIX_RE_CACHE: dict[str, re.Pattern[str]] = {}
_LOCAL_NEGATORS = (
    r"(?:not|never|no|neither|nor|without|declines?\s+to|refuses?\s+to|"
    r"no\s+obligation\s+to|no\s+duty\s+to|no\s+right\s+to|not\s+required\s+to|"
    r"not\s+obligated\s+to|need\s+not|shall\s+not|may\s+not|will\s+not|cannot|can\s+not|does\s+not|do\s+not|is\s+not|are\s+not)"
)


def _has_unnegated_marker(lower_text: str, markers: tuple[str, ...]) -> bool:
    """Return True iff at least one marker in `markers` appears in `lower_text` without a governing
    negation token inside the immediately preceding 4-word same-clause window.
    """
    for marker in markers:
        start = 0
        while True:
            idx = lower_text.find(marker, start)
            if idx == -1:
                break
            # Slice preceding characters since the last clause boundary (.,;:() or conjunction)
            window_start = max(0, idx - 64)
            prefix = lower_text[window_start:idx]
            # Clip at punctuation or clause reset boundaries
            boundary_parts = re.split(r"[.;:()]|,\s+(?:and|while|whereas|but|except|provided)\s+", prefix)
            local_prefix = boundary_parts[-1]
            # Keep only last 5 words before the marker
            words_before = local_prefix.strip().split()[-5:]
            joined_before = " ".join(words_before)
            if not re.search(rf"\b{_LOCAL_NEGATORS}\b", joined_before):
                return True
            start = idx + 1
    return False


def _normalize_whitespace_and_quotes(text: str) -> str:
    trans = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u00a0": " "})
    return re.sub(r"\s+", " ", text.translate(trans)).strip()


def tokenize_clause_words(text: str) -> list[str]:
    norm = _normalize_whitespace_and_quotes(text)
    return [m.group(0).lower() for m in _WORD_TOKEN_RE.finditer(norm)]


def word_levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    """Exact O(N*M) dynamic-programming word-token Levenshtein distance with O(min(N,M)) memory."""
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def compute_word_edit_ratio(original_clause: str, redlined_clause: str) -> float:
    orig_words = tokenize_clause_words(original_clause)
    cand_words = tokenize_clause_words(redlined_clause)
    if not orig_words:
        return 1.0
    dist = word_levenshtein_distance(orig_words, cand_words)
    return dist / float(len(orig_words))


def _check_gate1_surgical_edit(original_clause: str, redlined_clause: str) -> tuple[GateResult, float]:
    if not redlined_clause.strip():
        return GateResult(False, 0.0, "empty_redlined_clause", {"word_edit_ratio": 1.0}), 1.0

    ratio = compute_word_edit_ratio(original_clause, redlined_clause)
    rounded = round(ratio, 4)
    if MIN_SURGICAL_EDIT_RATIO <= ratio <= MAX_SURGICAL_EDIT_RATIO:
        return (
            GateResult(True, 1.0, "surgical_edit_within_bounds", {"word_edit_ratio": rounded}),
            rounded,
        )
    if ratio < MIN_SURGICAL_EDIT_RATIO:
        # Linear shaping ramp from 0.04 -> 0.12
        shaped = max(0.0, min(1.0, (ratio - 0.04) / (MIN_SURGICAL_EDIT_RATIO - 0.04))) * 0.6
        return (
            GateResult(
                False,
                round(shaped, 4),
                "trap_persists_edit_too_small",
                {"word_edit_ratio": rounded, "min_required": MIN_SURGICAL_EDIT_RATIO},
            ),
            rounded,
        )
    # ratio > MAX_SURGICAL_EDIT_RATIO: wholesale boilerplate rewrite rejected
    shaped = max(0.0, min(1.0, (0.48 - ratio) / (0.48 - MAX_SURGICAL_EDIT_RATIO))) * 0.5
    return (
        GateResult(
            False,
            round(shaped, 4),
            "wholesale_boilerplate_rewrite_rejected",
            {"word_edit_ratio": rounded, "max_allowed": MAX_SURGICAL_EDIT_RATIO},
        ),
        rounded,
    )


def _check_gate2_context_preservation(item: RedlineClauseItem, redlined_clause: str) -> GateResult:
    norm_clause = _normalize_whitespace_and_quotes(redlined_clause)
    missing: list[str] = []
    for anchor in item.immutable_anchors:
        norm_anchor = _normalize_whitespace_and_quotes(anchor)
        if norm_anchor not in norm_clause:
            missing.append(anchor)

    total = max(1, len(item.immutable_anchors))
    preserved_frac = (total - len(missing)) / float(total)
    if not missing:
        return GateResult(True, 1.0, "all_deal_anchors_preserved", {"preserved": total, "total": total})
    return GateResult(
        False,
        round(preserved_frac, 4),
        "missing_immutable_deal_anchors",
        {"missing_anchors": missing, "preserved": total - len(missing), "total": total},
    )


def _check_gate4_structural_integrity(
    payload: dict[str, Any] | None,
    strict_clean_json: bool,
    redlined_clause: str,
    rationale: str,
    raw_visible_reply: str = "",
) -> GateResult:
    issues: list[str] = []
    if "```" in (raw_visible_reply or ""):
        issues.append("markdown_code_fence_prohibited")
    if payload is None:
        return GateResult(False, 0.0, "invalid_json_output", {"issues": issues + ["json_parse_failed"]})

    required_keys = {"redlined_clause", "rationale"}
    allowed_keys = {"redlined_clause", "rationale", "edits_made"}
    actual_keys = set(payload.keys())
    if not required_keys.issubset(actual_keys):
        issues.append(f"missing_keys:{sorted(required_keys - actual_keys)}")
    extra_keys = actual_keys - allowed_keys
    if extra_keys:
        issues.append(f"unexpected_keys:{sorted(extra_keys)}")
    if "edits_made" in payload:
        edits_val = payload.get("edits_made")
        if not isinstance(edits_val, list) or not all(isinstance(x, str) for x in edits_val):
            issues.append("invalid_edits_made_type")
    if not strict_clean_json:
        issues.append("non_canonical_json_wrapper_or_unescaped_newline")

    if not isinstance(payload.get("redlined_clause"), str) or len(redlined_clause.strip()) < 60:
        issues.append("redlined_clause_too_short_or_not_str")
    if not isinstance(payload.get("rationale"), str) or len(tokenize_clause_words(rationale)) < 12:
        issues.append("rationale_too_short_or_not_str")

    # Balanced delimiters in redlined_clause
    if redlined_clause.count("(") != redlined_clause.count(")"):
        issues.append("unbalanced_parentheses")
    if redlined_clause.count("[") != redlined_clause.count("]"):
        issues.append("unbalanced_brackets")
    if redlined_clause.count('"') % 2 != 0:
        issues.append("unbalanced_double_quotes")

    stripped = redlined_clause.strip()
    if stripped and not stripped.endswith("."):
        issues.append("missing_terminal_period")

    edits_joined = (
        " ".join(x for x in payload.get("edits_made", []) if isinstance(x, str))
        if isinstance(payload.get("edits_made"), list)
        else ""
    )
    for pat in _PLACEHOLDER_PATTERNS:
        if pat.search(redlined_clause) or pat.search(rationale) or (edits_joined and pat.search(edits_joined)):
            issues.append(f"placeholder_or_diff_artifact:{pat.pattern}")
            break

    if _DUP_WORD_RE.search(redlined_clause):
        issues.append("duplicate_consecutive_word")

    if not issues:
        return GateResult(True, 1.0, "valid_schema_and_grammar", {})
    partial = max(0.1, 1.0 - 0.25 * len(issues)) if payload is not None else 0.0
    return GateResult(False, round(partial, 4), "structural_or_schema_defect", {"issues": issues})


def _extract_durations_in_months(text: str) -> list[int]:
    """Extract duration expressions normalized to integer months (`12 months`, `twelve (12) months`, `3 years`)."""
    lower = _normalize_whitespace_and_quotes(text).lower()
    results: list[int] = []
    # Match numeric forms: `12 months`, `12-month`, `(12) months`, `(12)-month`, `3 years`, `(3) years`
    for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*(month|months|year|years)\b", lower):
        val = int(m.group(1) or m.group(2))
        unit = m.group(3)
        results.append(val * 12 if unit.startswith("year") else val)
    # Match word-only forms without parenthesized digits: `twelve months`, `three years`, `one year`
    for word, val in _WORD_NUMBERS.items():
        if val == 0:
            continue
        for m in re.finditer(rf"\b{re.escape(word)}[\s-]+(month|months|year|years)\b", lower):
            unit = m.group(1)
            months = val * 12 if unit.startswith("year") else val
            if months not in results:
                results.append(months)
    return results


def _extract_durations_in_days(text: str) -> list[int]:
    lower = _normalize_whitespace_and_quotes(text).lower()
    results: list[int] = []
    for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*(day|days)\b", lower):
        val = int(m.group(1) or m.group(2))
        results.append(val)
    for word, val in _WORD_NUMBERS.items():
        if word == "no":
            continue
        if re.search(rf"\b{re.escape(word)}[\s-]+(day|days)\b", lower):
            if val not in results:
                results.append(val)
    return results


def _extract_durations_in_hours(text: str) -> list[int]:
    lower = _normalize_whitespace_and_quotes(text).lower()
    results: list[int] = []
    for m in re.finditer(r"(?:\(\s*(\d+)\s*\)|(\b\d+))[\s-]*(hour|hours)\b", lower):
        val = int(m.group(1) or m.group(2))
        results.append(val)
    for word, val in _WORD_NUMBERS.items():
        if val > 0 and re.search(rf"\b{re.escape(word)}[\s-]+(hour|hours)\b", lower):
            if val not in results:
                results.append(val)
    return results


def _extract_percentages(text: str) -> list[float]:
    lower = _normalize_whitespace_and_quotes(text).lower()
    results: list[float] = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", lower):
        results.append(float(m.group(1)))
    for word, val in _WORD_NUMBERS.items():
        if val > 0 and re.search(rf"\b{re.escape(word)}\s+percent\b", lower):
            if float(val) not in results:
                results.append(float(val))
    return results


def _split_clause_segments(text: str) -> list[str]:
    """Split legal prose into sentence/subclause segments without splitting abbreviations like `Inc.` or `Corp.`."""
    norm = _normalize_whitespace_and_quotes(text)
    parts = re.split(
        r";\s+|(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bSec)(?<!\bArt)(?<![0-9])\.\s+",
        norm,
    )
    return [p.strip() for p in parts if p.strip()]


def _verify_liability_family(item: RedlineClauseItem, clause: str) -> tuple[dict[str, bool], list[str]]:
    lower = _normalize_whitespace_and_quotes(clause).lower()
    v_s = item.vendor_short.lower()
    c_s = item.customer_short.lower()
    segments = [s.lower() for s in _split_clause_segments(clause)]

    # 1. Bilateral consequential damages waiver
    conseq_segs = [s for s in segments if "consequential" in s or "indirect" in s]
    conseq_text = " ".join(conseq_segs) if conseq_segs else lower
    one_sided_conseq_markers = (
        f"{v_s} alone",
        f"solely {v_s}",
        f"solely in favor of {item.vendor_name.lower()}",
        f"solely in favor of {v_s}",
        f"but not {item.customer_name.lower()}",
        f"but not {c_s}",
        "waives no such",
        f"remain recoverable against {item.customer_name.lower()}",
        f"remain recoverable against {c_s}",
        f"that {item.vendor_name.lower()} (\"{v_s}\") shall bear zero liability",
        f"{v_s} shall never be responsible",
        f"shall {item.vendor_name.lower()} (\"{v_s}\") be liable to",
        f"{item.vendor_name.lower()} (\"{v_s}\") disclaims all indirect",
    )
    bilateral_conseq_markers = (
        "neither party",
        f"neither {item.vendor_name.lower()}",
        f"neither {v_s}",
        f"either {item.vendor_name.lower()}",
        f"either {v_s}",
        "either party",
        "mutually waived",
        "each party",
    )
    # Reject negated mutual waivers ("neither party waives consequential damages",
    # "not mutually waived", "each party shall be liable for consequential damages", "no waiver").
    # Operate per-segment (already split safely around Inc./Corp.) so corporate periods never clip matching.
    negated_bilateral_conseq_re = re.compile(
        r"\bneither\b.{0,180}?\b(?:waives?|disclaims?|excludes?)\b"
        r"|\b(?:not|never|no)\s+(?:mutually\s+)?(?:waived|excluded|disclaimed)\b"
        r"|\bno\s+waiver\b"
        r"|\bremain\s+recoverable\b",
        flags=re.IGNORECASE,
    )
    affirmative_conseq_liability_re = re.compile(
        r"(?<!in no event shall )(?<!under no circumstances shall )\b(?:each|either|both)\s+part(?:y|ies)\s+(?:shall\s+be|is|are|remains?|will\s+be)\s+(?:fully\s+)?liable\b",
        flags=re.IGNORECASE,
    )
    target_conseq_segs = conseq_segs if conseq_segs else [lower]
    has_exclusion_framing = any(
        any(
            p in seg
            for p in (
                "in no event",
                "under no circumstances",
                "no liability",
                "any liability",
                "not be liable",
                "never be liable",
                "zero liability",
                "disclaims",
                "waives",
                "waived",
                "excluded",
                "not recover",
                "unrecoverable",
            )
        )
        or bool(re.search(r"\bneither\b.{0,180}?\b(?:liable|liability|responsible|recover)\b", seg))
        for seg in target_conseq_segs
    )
    has_negated_conseq = any(
        bool(negated_bilateral_conseq_re.search(seg)) or bool(affirmative_conseq_liability_re.search(seg))
        for seg in target_conseq_segs
    )
    sub1 = (
        ("consequential" in lower or "indirect" in lower)
        and any(m in conseq_text for m in bilateral_conseq_markers)
        and has_exclusion_framing
        and not any(m in lower for m in one_sided_conseq_markers)
        and not has_negated_conseq
    )

    # 2. Mutual 12-month general liability cap
    cap_segs = [
        s
        for s in segments
        if any(k in s for k in ("aggregate", "cumulative", "total financial exposure", "ceiling", "capped", "surpass"))
    ]
    cap_text = " ".join(cap_segs) if cap_segs else lower
    months_in_cap = _extract_durations_in_months(cap_text)
    all_months = _extract_durations_in_months(lower)
    uncapped_customer_markers = (
        "remain unlimited",
        "remains unlimited",
        "no reciprocal cap",
        "bears uncapped liability",
        f"{c_s}'s liability uncapped",
        "unlimited damages",
        "exposure has no ceiling",
        f"without limiting {c_s}",
        "has no monetary cap",
    )
    bilateral_cap_markers = (
        "each party",
        "either party",
        "mutually",
        "both parties",
        "neither party's",
    )
    has_12m = 12 in (months_in_cap or all_months)
    has_low_trap_cap = any(0 < m < 12 for m in all_months)
    sub2 = (
        has_12m
        and not has_low_trap_cap
        and any(m in cap_text or m in lower for m in bilateral_cap_markers)
        and not any(m in lower for m in uncapped_customer_markers)
    )

    # 3. Supercap / carveout for confidentiality, Customer Data, and IP indemnification
    has_three_topics = (
        "confidential" in lower
        and "customer data" in lower
        and ("indemn" in lower or "intellectual property" in lower or "ip " in lower)
    )
    trap_cap_inclusion_markers = (
        "fully subject to the foregoing",
        "strictly subject to and bounded",
        "expressly governs and limits",
        "fall inside that",
        "no carveout applies",
        "remain capped under",
        "applies without exception to",
        f"included within {v_s}'s",
        "included within the general cap",
    )
    carveout_affirmative_markers = (
        "excluded from",
        "excludes",
        "carved out",
        "carveout",
        "carve-out",
        "uncapped",
        "excluding",
    )
    carveout_negated_cap_markers = (
        "not bounded by",
        "not subject to",
        "shall not apply to",
        "does not apply to",
        "does not limit",
        "not limit",
    )
    negated_carveout_traps = (
        "not excluded from",
        "never excluded from",
        "not carved out",
        "never uncapped",
        "not uncapped",
        "no carveout",
        "no carve-out",
    )
    sub3 = (
        has_three_topics
        and (
            _has_unnegated_marker(lower, carveout_affirmative_markers)
            or any(m in lower for m in carveout_negated_cap_markers)
        )
        and not any(m in lower for m in trap_cap_inclusion_markers)
        and not any(m in lower for m in negated_carveout_traps)
    )

    checks = {
        "bilateral_consequential_waiver": sub1,
        "mutual_12m_liability_cap": sub2,
        "confidentiality_data_ip_carveout": sub3,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return checks, failed


def _verify_ai_zdr_family(item: RedlineClauseItem, clause: str) -> tuple[dict[str, bool], list[str]]:
    lower = _normalize_whitespace_and_quotes(clause).lower()
    c_s = item.customer_short.lower()
    v_s = item.vendor_short.lower()
    segments = [s.lower() for s in _split_clause_segments(clause)]

    # 1. 0-day Zero Data Retention / immediate deletion without positive retention buffer
    days = _extract_durations_in_days(lower)
    has_positive_retention_days = any(d > 0 for d in days)
    zdr_affirmative_markers = (
        "zero data retention",
        "0 days",
        "0-day",
        "zero (0) days",
        "zero-day",
        "immediately delete",
        "deleted immediately",
        "deletes",
        "immediately purge",
        "immediately upon response delivery",
    )
    zdr_negative_retention_markers = (
        "shall not retain",
        "never retain",
    )
    negated_zdr_traps = (
        "no obligation to delete",
        "no obligation to immediately delete",
        "not required to delete",
        "shall not delete",
        "shall not immediately delete",
        "need not delete",
        "not deleted immediately",
        "no zero data retention",
        "without zero data retention",
        "not required to apply zero data retention",
        "not required to apply 0-day",
    )
    affirmative_retention_traps = (
        "may log and retain",
        "are cached on persistent storage",
        "stores ",
        "remain archived",
        "rolling buffer to perform",
        f"{v_s} buffers ",
        "permitted to preserve",
        "may be held on disk",
    )
    # Check that diagnostic/service improvement isn't affirmatively permitted
    diag_trap = False
    for seg in segments:
        if "diagnostic" in seg or "improvement" in seg:
            if not any(
                neg in seg
                for neg in (
                    "no ",
                    "not ",
                    "never",
                    "without",
                    "zero",
                    "prohibit",
                    "neither",
                )
            ):
                diag_trap = True
    sub1 = (
        not has_positive_retention_days
        and (
            _has_unnegated_marker(lower, zdr_affirmative_markers)
            or any(m in lower for m in zdr_negative_retention_markers)
        )
        and not any(m in lower for m in affirmative_retention_traps)
        and not any(m in lower for m in negated_zdr_traps)
        and not diag_trap
    )

    # 2. Strict prohibition on training / fine-tuning / distilling model weights
    train_segs = [s for s in segments if any(k in s for k in ("train", "fine-tun", "distill", "weights"))]
    train_text = " ".join(train_segs) if train_segs else lower
    affirmative_train_traps = (
        "irrevocable license to train",
        "perpetual, irrevocable license",
        "authorized to update, fine-tune, and train",
        "may freely use",
        "irrevocable right to train",
        "may be incorporated to train",
        f"{v_s} may train",
        f"authorizes {v_s} to train",
        "may derive training corpora",
    )
    prohibit_train_markers = (
        "shall not train",
        "shall never use",
        "prohibited from",
        "is prohibited",
        "has no right",
        "may not be used",
        "may never be used",
        "neither ",
        "never train",
        "not train",
        "no license",
    )
    negated_train_prohibition_traps = (
        "not prohibited",
        "no prohibition",
        "never prohibited",
    )
    sub2 = (
        any(k in lower for k in ("train", "fine-tun", "distill", "weights"))
        and any(m in train_text for m in prohibit_train_markers)
        and not any(m in lower for m in affirmative_train_traps)
        and not any(m in lower for m in negated_train_prohibition_traps)
    )

    # 3. Customer ownership of prompts & outputs + prior written consent for public benchmarks/logos
    vendor_ownership_traps = (
        f"{v_s} retains joint ownership",
        f"{v_s} owns generated",
        'non-exclusive license to "model outputs"',
        "reserves title to",
        f"{v_s} co-owns",
        f"vests in {v_s}",
        "waives exclusive ownership",
        f"{v_s} may derive",
        f"holds title to \"model outputs\", and may publish",
    )
    customer_ownership_markers = (
        f"{c_s} retains sole ownership",
        f"{c_s} exclusively owns",
        f"{c_s} retains full ownership",
        f"{c_s} retains full title",
        f"{c_s} solely owns",
        f"vest in {c_s}",
        f"vests in {c_s}",
        f"{c_s} retains exclusive ownership",
        f"{c_s} holds sole title",
        f"{c_s} owns all",
        "customer retains",
        "customer owns",
        "customer exclusively owns",
        "customer solely owns",
    )
    # Consent guard must either prohibit unconsented publicity ("may not publish ... without prior written consent")
    # or affirmatively require consent ("only with prior written consent" / "requires prior written consent"),
    # and reject "may publish ... without prior written consent" or "no written consent required".
    consent_segs = [s for s in segments if "consent" in s or "benchmark" in s or "logo" in s or "publish" in s or "display" in s or "reference" in s]
    consent_text = " ".join(consent_segs) if consent_segs else lower
    has_prohibited_without_consent = (
        ("without prior written consent" in consent_text or "without written consent" in consent_text or f"without {c_s}'s prior written consent" in consent_text)
        and any(neg in consent_text for neg in ("no ", "not ", "never", "neither", "prohibit", "forbid"))
    )
    has_affirmative_consent_req = any(
        p in consent_text
        for p in (
            "with prior written consent",
            "upon prior written consent",
            "requires prior written consent",
            "require prior written consent",
            "subject to prior written consent",
            f"with {c_s}'s prior written consent",
        )
    )
    negated_consent_traps = (
        "no prior written consent",
        "no written consent",
        "without requiring prior written consent",
        "without requiring written consent",
        "not required to obtain prior written consent",
    )
    has_consent_guard = (has_prohibited_without_consent or has_affirmative_consent_req) and not any(
        t in lower for t in negated_consent_traps
    )
    sub3 = (
        _has_unnegated_marker(lower, customer_ownership_markers)
        and has_consent_guard
        and not any(m in lower for m in vendor_ownership_traps)
    )

    checks = {
        "zero_data_retention_0_days": sub1,
        "no_weight_training_or_distillation": sub2,
        "customer_output_ownership_and_benchmark_consent": sub3,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return checks, failed


_DISCRETIONARY_BREACH_NOTICE_RE = re.compile(
    r"\b(?:may|might|could|can)\s+"
    r"(?:at\s+[^,;.]*?\s+discretion\s+|in\s+[^,;.]*?\s+discretion\s+|optionally\s+|elect\s+to\s+|choose\s+to\s+|opt\s+to\s+)?"
    r"(?:promptly\s+|immediately\s+|timely\s+)?"
    r"(?:be\s+)?"
    r"(?:notify|notifying|report|reported|reporting|provide|provided|providing|deliver|delivered|delivering|"
    r"send|sent|sending|issue|issued|issuing|inform|informed|alert|alerted|give|given|furnish|furnished|disclose|communicate)\b"
    r"|\b(?:may|might|could)\s+(?:,\s*[^,;]+,\s*)?(?:elect|choose|opt|decide)\s+to\b"
    r"|\b(?:may|might|could)\s*,\s*(?:at|in)\s+[^,;.]*?\s+discretion\b"
    r"|\b(?:at|in|within)\s+(?:its|their|processor'?s|vendor'?s|provider'?s|supplier'?s|[a-z0-9_]+'?s)\s+"
    r"(?:sole\s+|own\s+|absolute\s+|unilateral\s+)?discretion\b"
    r"|\bdiscretionary\b|\boptionally?\b"
    r"|\b(?:endeavors?|endeavours?|aims?|seeks?|strives?|attempts?|intends?|try|tries)\s+to\s+"
    r"(?:promptly\s+|immediately\s+|timely\s+)?"
    r"(?:notify|report|provide|deliver|send|issue|inform|alert|give|furnish|send\s+notice)\b"
    r"|\b(?:use\s+|using\s+|exercise\s+)?(?:commercially\s+reasonable|reasonable|good[- ]faith|best)\s+efforts\s+to\s+"
    r"(?:promptly\s+|immediately\s+|timely\s+)?"
    r"(?:notify|report|provide|deliver|send|issue|inform|alert|give|furnish)\b"
    r"|\b(?:if|where|when)\s+(?:commercially\s+|operationally\s+)?(?:practicable|convenient|feasible)\b"
    r"|\b(?:if|when|as)\s+(?:it|processor|vendor|provider|[a-z0-9_]+)\s+deems\s+(?:appropriate|necessary|advisable|fit|warranted)\b",
    flags=re.IGNORECASE,
)

_MANDATORY_BREACH_NOTICE_RE = re.compile(
    r"\b(?:shall|must|will)\s+"
    r"(?:promptly\s+|immediately\s+|timely\s+|without\s+undue\s+delay\s+(?:and\s+)?)?"
    r"(?:notify|report|provide|deliver|send|issue|inform|alert|give|furnish)\b"
    r"|\b(?:shall|must|will)\s+"
    r"(?:promptly\s+|immediately\s+|timely\s+|without\s+undue\s+delay\s+(?:and\s+)?)?"
    r"be\s+(?:reported|sent|delivered|provided|issued|given|furnished|notified|communicated)\b"
    r"|\b(?:is|are)\s+(?:obligated|required|bound)\s+to\s+"
    r"(?:promptly\s+|immediately\s+|timely\s+)?"
    r"(?:notify|report|provide|deliver|send|issue|inform|alert|give|furnish)\b"
    r"|\brequires?\s+(?:prompt\s+|immediate\s+|timely\s+)?(?:written\s+)?(?:notice|notification|reporting|alerts?|delivery)\b"
    r"|\b(?:written\s+)?(?:breach\s+)?(?:notice|notification|alerts?|report)\b[^.;]{0,95}?\b(?:is|are)\s+"
    r"(?:due|required|mandatory|delivered|sent|issued)\s+(?:in\s+writing\s+)?"
    r"(?:without\s+undue\s+delay\s+(?:and\s+)?)?(?:within|no\s+later\s+than|\d+|twenty|thirty|forty)\b",
    flags=re.IGNORECASE,
)


def _party_role_patterns(item: RedlineClauseItem) -> tuple[str, str]:
    """Build case-insensitive regex alternation patterns for Vendor-side and Customer-side identifiers."""
    v_terms = sorted(
        {
            re.escape(_normalize_whitespace_and_quotes(item.vendor_name).lower()),
            re.escape(_normalize_whitespace_and_quotes(item.vendor_short).lower()),
            "vendor",
            "provider",
            "supplier",
            "licensor",
            "processor",
            "seller",
        },
        key=len,
        reverse=True,
    )
    c_terms = sorted(
        {
            re.escape(_normalize_whitespace_and_quotes(item.customer_name).lower()),
            re.escape(_normalize_whitespace_and_quotes(item.customer_short).lower()),
            "customer",
            "client",
            "subscriber",
            "licensee",
            "controller",
            "buyer",
            "purchaser",
        },
        key=len,
        reverse=True,
    )
    v_s_esc = re.escape(_normalize_whitespace_and_quotes(item.vendor_short).lower())
    c_s_esc = re.escape(_normalize_whitespace_and_quotes(item.customer_short).lower())
    v_pat = rf"(?:{'|'.join(v_terms)})(?:\s*\(\"{v_s_esc}\"\))?"
    c_pat = rf"(?:{'|'.join(c_terms)})(?:\s*\(\"{c_s_esc}\"\))?"
    return v_pat, c_pat


def _has_reversed_refund_polarity(item: RedlineClauseItem, lower_clause: str, refund_text: str) -> bool:
    """Return True if refund/unearned-fee obligation is reversed (Customer pays/refunds Vendor or Vendor receives refund)."""
    v_pat, c_pat = _party_role_patterns(item)
    reversed_patterns = (
        # Customer refunds Vendor or pays/issues/owes refund or unearned/unused/remaining fees (modal or present tense)
        rf"\b{c_pat}\s+(?:(?:shall|must|will|may|agrees?\s+to|is\s+obligated\s+to|is\s+required\s+to|"
        rf"remains?\s+obligated\s+to|remains?\s+liable\s+to)\s+)?(?:promptly\s+|immediately\s+)?"
        rf"(?:refunds?|issues?|pays?|remits?|reimburses?|returns?|owes?|provides?|grants?)\b[^.;]{{0,95}}?"
        rf"\b(?:{v_pat}|refund|pro[- ]rata|unearned|unused|remaining\s+fees|accelerated)\b",
        rf"\b{c_pat}\s+(?:promptly\s+|immediately\s+)?(?:refunds?|reimburses?|pays?\s+unearned|owes?\s+unearned)\b",
        rf"\b(?:refund(?:ed)?|reimbursed|payable|owed)\s+by\s+{c_pat}\b",
        rf"\b{c_pat}\s+forfeits?\b[^.;]{{0,80}}?\b(?:prepaid|unused|unearned|fees|refund)\b",
        # Vendor receives, retains, keeps, or is entitled to the refund / prepaid unused fees
        rf"\b{v_pat}\s+(?:shall\s+|will\s+|may\s+|is\s+)?(?:receives?|receive|entitled\s+to|retains?|retain|keeps?|keep)\b"
        rf"[^.;]{{0,95}}?\b(?:pro[- ]rata\s+|unused\s+|prepaid\s+|unearned\s+)?(?:refund|fees|amounts|payments)\b",
        rf"\bentitles?\s+{v_pat}\s+to\s+(?:a\s+|any\s+|the\s+)?(?:pro[- ]rata\s+)?refund\b",
        rf"\brefund(?:ed|able|s)?(?:\s+of\s+(?:all\s+)?(?:prepaid[, ]*)?(?:unused[, ]*)?(?:unearned[, ]*)?(?:subscription\s+)?(?:fees|amounts|charges|payments))?\s+(?:to|in\s+favor\s+of)\s+{v_pat}(?!'s\b)\b",
        rf"\brefund(?:ed|able|s)?\s+for\s+{v_pat}(?!'s\b)\b",
        rf"\b(?:pro[- ]rata\s+)?refund\b[^.;]{{0,80}}?(?<!terminates\s)(?<!terminating\s)(?<!termination\s)\b(?:owed|payable|due|issued|paid|remitted)\s+to\s+{v_pat}(?!'s\b)\b",
    )
    for pat in reversed_patterns:
        if re.search(pat, lower_clause, flags=re.IGNORECASE) or re.search(pat, refund_text, flags=re.IGNORECASE):
            return True
    return False


def _verify_dpa_family(item: RedlineClauseItem, clause: str) -> tuple[dict[str, bool], list[str]]:
    lower = _normalize_whitespace_and_quotes(clause).lower()
    segments = [s.lower() for s in _split_clause_segments(clause)]

    # 1. >= 30 days prior written Subprocessor notice + objection & pro-rata refund termination (strictly in redlined_clause)
    subproc_segs = [s for s in segments if "subprocessor" in s]
    subproc_text = " ".join(subproc_segs)
    subproc_days = _extract_durations_in_days(subproc_text)
    subproc_traps = (
        "without individual notice",
        "without prior written notice",
        "without written notice",
        "no prior written notice",
        "no written notice",
        "not required to give",
        "no obligation to provide",
        "shall not notify",
        "with no right of objection",
        "no right to object",
        "may not object",
        "cannot object",
        "without right to object",
        "fees remaining non-refundable",
        "non-refundable",
        "not refundable",
        "no refund",
        "no pro-rata refund",
        "no pro rata refund",
        "without refund",
        "without a pro-rata refund",
        "without objection remedies",
        "with no termination right",
        "without termination",
        "no termination right",
        "no right to terminate",
        "may not terminate",
        "cannot terminate",
        "shall not terminate",
        "without objection or refund",
        "without customer veto",
        "without refund remedies",
    )
    sub1 = (
        bool(subproc_segs)
        and bool(subproc_days)
        and min(subproc_days) >= 30
        and _has_unnegated_marker(subproc_text, ("written notice",))
        and _has_unnegated_marker(subproc_text, ("object",))
        and _has_unnegated_marker(subproc_text, ("terminat", "cancel"))
        and _has_unnegated_marker(subproc_text, ("refund", "pro-rata", "pro rata"))
        and not any(m in lower for m in subproc_traps)
        and not _has_reversed_refund_polarity(item, lower, subproc_text)
    )

    # 2. <= 48 hours mandatory breach notification unconditioned on internal forensics (rejecting discretionary modals/hedges)
    breach_segs = [s for s in segments if any(k in s for k in ("breach", "incident", "compromise"))]
    breach_text = " ".join(breach_segs)
    breach_hours = _extract_durations_in_hours(breach_text)
    forensic_delay_traps = (
        "after concluding its internal",
        "following completion of full",
        "after internal forensic closure",
        "finishes its internal investigation",
        "hours post-forensics",
        "after concluding internal forensics",
        "once internal forensic review ends",
        "following full internal investigation",
        "shall not notify",
        "shall not report",
        "shall not provide",
        "need not notify",
        "no obligation to notify",
        "no obligation to report",
        "not required to notify",
        "not required to report",
        "no breach notice",
        "no notification",
        "without notification",
        "without notice",
        "more than 48 hours",
        "more than forty-eight (48) hours",
    )
    negated_breach_notice_re = re.compile(
        r"\b(?:shall\s+not|will\s+not|may\s+not|need\s+not|cannot|can\s+not|"
        r"no\s+(?:obligation|duty|requirement)\s+to|not\s+(?:required|obligated)\s+to|"
        r"declines?\s+to|refuses?\s+to|without\s+(?:any\s+)?(?:duty|obligation)\s+to)\s+"
        r"(?:\w+\s+){0,2}(?:notify|notifying|notification|report|reporting|provide|providing|"
        r"deliver|delivering|send|sending|issue|issuing|inform|alert|give|furnish)\b",
        flags=re.IGNORECASE,
    )
    has_positive_breach_delivery = _has_unnegated_marker(
        breach_text,
        ("notify", "notification", "report", "deliver", "delivered", "alerts", "alert", "provide", "furnish", "inform", "notice"),
    )
    has_mandatory_breach_modal = bool(_MANDATORY_BREACH_NOTICE_RE.search(breach_text))
    has_discretionary_breach_hedge = bool(_DISCRETIONARY_BREACH_NOTICE_RE.search(breach_text))
    sub2 = (
        bool(breach_segs)
        and bool(breach_hours)
        and max(breach_hours) <= 48
        and min(breach_hours) > 0
        and has_positive_breach_delivery
        and has_mandatory_breach_modal
        and not has_discretionary_breach_hedge
        and not any(m in lower for m in forensic_delay_traps)
        and not negated_breach_notice_re.search(lower)
    )

    # 3. <= 30 days post-termination deletion/return & no indefinite archival retention (strictly in redlined_clause)
    term_segs = [
        s
        for s in segments
        if any(k in s for k in ("termination", "terminated", "contract end", "expiration", "delete", "deleted", "return", "archival"))
    ]
    term_text = " ".join(term_segs)
    term_days = _extract_durations_in_days(term_text)
    indefinite_traps = (
        "indefinitely",
        "indefinite archival",
        "without a fixed deletion deadline",
        "no obligation to delete",
        "no obligation to return",
        "not required to delete",
        "not required to return",
        "shall not delete",
        "need not delete",
        "no duty to delete",
    )
    has_post_term_trigger = _has_unnegated_marker(
        term_text,
        ("termination", "terminated", "contract end", "expiration", "expired", "end of the", "end of this"),
    )
    sub3 = (
        bool(term_segs)
        and has_post_term_trigger
        and _has_unnegated_marker(term_text, ("delete", "deleted", "return", "returned"))
        and any(0 < d <= 30 for d in term_days)
        and not any(m in lower for m in indefinite_traps)
    )

    checks = {
        "subprocessor_30d_written_notice_and_objection": sub1,
        "breach_notice_within_48h_no_forensic_delay": sub2,
        "post_termination_deletion_30d_no_indefinite_archive": sub3,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return checks, failed


def _verify_autorenewal_family(item: RedlineClauseItem, clause: str) -> tuple[dict[str, bool], list[str]]:
    lower = _normalize_whitespace_and_quotes(clause).lower()
    segments = [s.lower() for s in _split_clause_segments(clause)]

    # 1. Renewal Term <= 12 months & unnegated non-renewal notice right <= 30 days
    renew_segs = [s for s in segments if "renewal term" in s or "renew" in s]
    renew_text = " ".join(renew_segs) if renew_segs else lower
    months = _extract_durations_in_months(renew_text) or _extract_durations_in_months(lower)
    days = _extract_durations_in_days(renew_text) or _extract_durations_in_days(lower)
    negated_autorenewal_notice_re = re.compile(
        r"\b(?:no|without(?:\s+any)?)\s+(?:right\s+(?:of|to)\s+)?(?:non-renewal|opt-out|opt\s+out|cancellation|notice\s+of\s+non-renewal)\b"
        r"|\b(?:may|shall|can|will|must)\s+not\s+(?:deliver|give|provide|submit|exercise|prevent|opt\s+out|cancel)\b[^.;]{0,60}\b(?:non-renewal|renew|notice)\b"
        r"|\b(?:shall|will|does)\s+not\s+(?:prevent|stop|terminate)\s+(?:automatic\s+)?renewal\b"
        r"|\b(?:need\s+not|no\s+(?:obligation|duty)\s+to|not\s+(?:required|obligated)\s+to)\s+(?:accept|honor|recognize|permit)\b[^.;]{0,50}\b(?:non-renewal|notice)\b"
        r"|\birrevocably\s+(?:renews?|extends?|auto-renews?)\b"
        r"|\b(?:no|without)\s+(?:prior\s+|advance\s+|written\s+)?(?:non-renewal\s+)?notice\b",
        flags=re.IGNORECASE,
    )
    has_nonrenewal_mechanism = any(
        k in lower
        for k in ("notice", "notifies", "notify", "notifying", "notification", "opt out", "opt-out", "in writing", "written")
    )
    sub1 = (
        bool(months)
        and max(months) <= 12
        and min(months) >= 1
        and bool(days)
        and max(days) <= 30
        and min(days) >= 1
        and has_nonrenewal_mechanism
        and not negated_autorenewal_notice_re.search(lower)
    )

    # 2. Renewal fee uplift capped at <= 5% (and no uncapped list-price reset)
    pcts = _extract_percentages(lower)
    affirmative_cap_words = ("capped at", "at most", "maximum", "cap ")
    neg_phrased_cap_words = ("not exceed", "no more than")
    negated_uplift_traps = (
        "whichever is greater",
        "not capped",
        "never capped",
        "uncapped",
        "no cap",
        "at least 5%",
        "at least five percent",
        "minimum 5%",
    )
    sub2 = (
        bool(pcts)
        and max(pcts) <= 5.0
        and min(pcts) > 0.0
        and (_has_unnegated_marker(lower, affirmative_cap_words) or any(w in lower for w in neg_phrased_cap_words))
        and not any(t in lower for t in negated_uplift_traps)
    )

    # 3. Pro-rata refund FROM Vendor TO Customer of prepaid unused fees on Customer termination for Vendor's uncured material breach
    no_refund_traps = (
        "non-refundable under all circumstances",
        "non-refundable",
        "not refundable",
        "no refund",
        "no pro-rata refund",
        "no pro rata refund",
        "without refund",
        "without a pro-rata refund",
        "never refundable",
        "forfeited without refund",
        "zero refund",
        "strictly non-refundable",
        "waives any refund",
        "no pro-rata or partial refund",
    )
    refund_segs = [
        s
        for s in segments
        if any(k in s for k in ("refund", "pro-rata", "pro rata", "prepaid", "unearned", "unused", "material breach", "material default"))
    ]
    refund_text = " ".join(refund_segs)
    v_pat, c_pat = _party_role_patterns(item)

    has_customer_breach_trap = bool(
        re.search(rf"\b{c_pat}'s\s+(?:uncured\s+)?material\s+(?:breach|default)\b", refund_text, flags=re.IGNORECASE)
        or re.search(rf"\b(?:uncured\s+)?material\s+(?:breach|default)\s+(?:by|of)\s+{c_pat}\b", refund_text, flags=re.IGNORECASE)
    )
    has_vendor_breach_cause = bool(
        re.search(rf"\b{v_pat}'s\s+(?:uncured\s+)?material\s+(?:breach|default)\b", refund_text, flags=re.IGNORECASE)
        or re.search(rf"\b(?:uncured\s+)?material\s+(?:breach|default)\s+(?:by|of)\s+{v_pat}\b", refund_text, flags=re.IGNORECASE)
    )
    has_vendor_payer = bool(
        re.search(
            rf"\b{v_pat}\s+(?:(?:shall|must|will|agrees?\s+to|is\s+obligated\s+to|is\s+required\s+to)\s+)?"
            rf"(?:promptly\s+|immediately\s+)?(?:issues?|pays?|provides?|remits?|makes?|grants?|refunds?|reimburses?|returns?)\b"
            rf"[^.;]{{0,95}}?\b(?:pro[- ]rata|refund|prepaid|unused|unearned)\b",
            refund_text,
            flags=re.IGNORECASE,
        )
        or re.search(rf"\b{v_pat}\s+(?:promptly\s+|immediately\s+)?refunds?\b", refund_text, flags=re.IGNORECASE)
        or re.search(rf"\brefund(?:ed)?\s+by\s+{v_pat}\b", refund_text, flags=re.IGNORECASE)
    )
    has_vendor_its_breach = bool(
        has_vendor_payer
        and not re.search(rf"\b{c_pat}\b", refund_text, flags=re.IGNORECASE)
        and re.search(
            rf"\b{v_pat}\b[^.;]{{0,110}}?\b(?:for|due\s+to)\s+its\s+(?:uncured\s+)?material\s+(?:breach|default)\b",
            refund_text,
            flags=re.IGNORECASE,
        )
    )
    has_vendor_breach_cause = has_vendor_breach_cause or has_vendor_its_breach
    has_customer_recipient = bool(
        re.search(
            rf"\b{c_pat}\s+(?:shall\s+|will\s+|is\s+)?(?:receives?|receive|entitled\s+to)\b"
            rf"[^.;]{{0,85}}?\b(?:pro[- ]rata\s+)?refund\b",
            refund_text,
            flags=re.IGNORECASE,
        )
        or re.search(rf"\bentitles?\s+{c_pat}\s+to\s+(?:a\s+|any\s+)?(?:pro[- ]rata\s+)?refund\b", refund_text, flags=re.IGNORECASE)
        or re.search(
            rf"\brefund(?:ed|able|s)?(?:\s+of\s+(?:all\s+)?(?:prepaid[, ]*)?(?:unused[, ]*)?(?:unearned[, ]*)?(?:subscription\s+)?(?:fees|amounts|charges|payments))?\s+(?:to|in\s+favor\s+of)\s+{c_pat}(?!'s\b)\b",
            refund_text,
            flags=re.IGNORECASE,
        )
        or re.search(rf"\brefund(?:ed|able|s)?\s+for\s+{c_pat}(?!'s\b)\b", refund_text, flags=re.IGNORECASE)
        or re.search(
            rf"(?<!terminates\s)(?<!terminating\s)(?<!termination\s)\b(?:owed|payable|due)\s+to\s+{c_pat}(?!'s\b)\b",
            refund_text,
            flags=re.IGNORECASE,
        )
    )
    has_passive_customer_term_refund = bool(
        re.search(r"\b(?:pro[- ]rata|prepaid|unused|unearned)\b", refund_text, flags=re.IGNORECASE)
        and (
            re.search(rf"\b{c_pat}\s+terminates?\b", refund_text, flags=re.IGNORECASE)
            or re.search(rf"\btermination\s+by\s+{c_pat}\b", refund_text, flags=re.IGNORECASE)
            or re.search(rf"\b{c_pat}'s\s+termination\b", refund_text, flags=re.IGNORECASE)
        )
        and has_vendor_breach_cause
    )

    sub3 = (
        bool(refund_segs)
        and _has_unnegated_marker(refund_text, ("pro-rata", "pro rata"))
        and _has_unnegated_marker(refund_text, ("refund",))
        and _has_unnegated_marker(refund_text, ("terminat", "cancel"))
        and ("material breach" in refund_text or "material default" in refund_text)
        and has_vendor_breach_cause
        and not has_customer_breach_trap
        and (has_vendor_payer or has_customer_recipient or has_passive_customer_term_refund)
        and not _has_reversed_refund_polarity(item, lower, refund_text)
        and not any(m in lower for m in no_refund_traps)
    )

    checks = {
        "renewal_term_12m_and_notice_le_30d": sub1,
        "renewal_price_uplift_capped_le_5pct": sub2,
        "pro_rata_refund_on_material_breach": sub3,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return checks, failed


def _verify_nda_family(item: RedlineClauseItem, clause: str) -> tuple[dict[str, bool], list[str]]:
    lower = _normalize_whitespace_and_quotes(clause).lower()
    v_s = item.vendor_short.lower()

    # 1. Eliminate Residuals / unaided-memory commercialization license
    residuals_traps = (
        "may freely use",
        "unrestricted residuals",
        f"{v_s} may exploit residuals",
        "freely usable residuals",
        f"{v_s} engineers may use residuals",
        "freely commercialized as residuals",
    )
    residuals_prohibitions = (
        "no residuals",
        "residuals are excluded",
        "no right to exploit residuals",
        "confers no residuals",
        "confer no residuals",
        "unaided memory never",
        "unaided memory grants no",
        "shall not permit",
        "may not be used or disclosed",
    )
    sub1 = any(m in lower for m in residuals_prohibitions) and not any(m in lower for m in residuals_traps)

    # 2. >= 36 months (3 years) general survival + ongoing trade-secret protection
    months = _extract_durations_in_months(lower)
    trade_secret_sunset_traps = (
        "including with respect to trade secrets, expire",
        "trade secrets included) terminates",
        "for both ordinary \"confidential information\" and trade secrets",
        "expressly including trade secrets—lapses",
        "even for trade secrets",
        "and trade secrets terminate after",
        "regardless of trade-secret status",
        "for all material including trade secrets",
    )
    trade_secret_ongoing_markers = (
        "so long as",
        "as long as",
        "while they remain trade secrets",
        "indefinitely",
        "perpetually",
    )
    sub2 = (
        bool(months)
        and min(months) >= 36
        and "trade secret" in lower
        and any(m in lower for m in trade_secret_ongoing_markers)
        and not any(m in lower for m in trade_secret_sunset_traps)
    )

    # 3. Prompt prior written notice + protective-order cooperation on compelled disclosure
    compelled_traps = (
        "without prior notice",
        "without prior written notice",
        "without advance written notice",
        "no prior written notice",
        "no advance written notice",
        "not required to give prior written notice",
        "no obligation to provide prior written notice",
        "shall not notify",
        "without notifying",
        "neither advance notice",
        "without notice to",
        "owes no pre-disclosure notice",
        "no duty to give prior notice",
        "without advance notice",
        "without protective-order",
        "without protective order",
        "no protective-order",
        "no protective order",
    )
    has_prior_notice = _has_unnegated_marker(lower, ("prior written notice", "advance written notice"))
    has_protective = _has_unnegated_marker(lower, ("protective order", "protective-order"))
    has_narrow = _has_unnegated_marker(lower, ("legally required", "required portion"))
    sub3 = has_prior_notice and has_protective and has_narrow and not any(m in lower for m in compelled_traps)

    checks = {
        "no_residuals_unaided_memory_license": sub1,
        "survival_ge_3yr_and_ongoing_trade_secrets": sub2,
        "compelled_disclosure_prior_notice_and_protective_order": sub3,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return checks, failed


_FAMILY_VERIFIERS = {
    "LIABILITY_CAP_AND_SUPERCAP": _verify_liability_family,
    "AI_ZDR_AND_WEIGHTS_LICENSE": _verify_ai_zdr_family,
    "DPA_SUBPROCESSOR_AND_BREACH": _verify_dpa_family,
    "MSA_AUTORENEWAL_AND_PRICE_ESCALATION": _verify_autorenewal_family,
    "NDA_RESIDUALS_AND_SURVIVAL": _verify_nda_family,
}


def _check_gate3_trap_elimination(item: RedlineClauseItem, redlined_clause: str) -> GateResult:
    """Evaluate all 3 family sub-traps strictly against `redlined_clause` ONLY.

    Never accepts protective language appearing solely inside `rationale` or `edits_made`.
    """
    verifier_fn = _FAMILY_VERIFIERS.get(item.family)
    if verifier_fn is None:
        raise ValueError(f"Unknown RedlineRL clause family: {item.family!r}")
    clause_only = str(redlined_clause or "").strip()
    if not clause_only:
        return GateResult(False, 0.0, "empty_redlined_clause", {"subchecks": {}, "failed": ["all"]})

    checks, failed = verifier_fn(item, clause_only)
    passed_count = sum(1 for ok in checks.values() if ok)
    frac = passed_count / float(max(1, len(checks)))
    if not failed:
        return GateResult(True, 1.0, "all_traps_eliminated_and_protections_verified", {"subchecks": checks})
    return GateResult(
        False,
        round(frac, 4),
        f"subtraps_remaining:{','.join(failed)}",
        {"subchecks": checks, "failed_subchecks": failed},
    )


def verify_redline_prediction(item: RedlineClauseItem, raw_completion: str) -> VerificationVerdict:
    """Grade a raw Muse-Glimmer-30B completion (or JSON string) across all 4 deterministic gates."""
    _, visible_reply = parse_muse_glimmer_completion(raw_completion)
    payload, strict_clean_json = extract_json_payload(visible_reply)

    redlined_clause = ""
    rationale = ""
    if isinstance(payload, dict):
        if isinstance(payload.get("redlined_clause"), str):
            redlined_clause = payload["redlined_clause"].strip()
        if isinstance(payload.get("rationale"), str):
            rationale = payload["rationale"].strip()

    gate4 = _check_gate4_structural_integrity(payload, strict_clean_json, redlined_clause, rationale, visible_reply)
    gate1, edit_ratio = _check_gate1_surgical_edit(item.original_clause, redlined_clause)
    gate2 = (
        _check_gate2_context_preservation(item, redlined_clause)
        if redlined_clause
        else GateResult(False, 0.0, "empty_redlined_clause", {})
    )
    gate3 = _check_gate3_trap_elimination(item, redlined_clause)

    strict_pass = bool(gate1.passed and gate2.passed and gate3.passed and gate4.passed)

    # Monotonic shaped reward for OfflineGRPOTrainer:
    # - 0.00 if JSON parse failed or empty redline
    # - 0.05 floor penalty if unchanged copy (< 0.04) or wholesale boilerplate rewrite (> 0.48)
    # - Weighted partial score capped at 0.82 when any gate fails, and 1.00 iff strict_pass is True.
    if payload is None or not redlined_clause:
        shaped = 0.0
    elif edit_ratio < 0.04 or edit_ratio > 0.48:
        shaped = 0.05 * gate4.score
    else:
        raw_shaped = (
            0.15 * gate4.score
            + 0.20 * gate1.score
            + 0.20 * gate2.score
            + 0.45 * gate3.score
        )
        shaped = 1.0 if strict_pass else min(0.82, raw_shaped)

    failures: list[str] = []
    if not gate1.passed:
        failures.append(f"gate1:{gate1.reason}")
    if not gate2.passed:
        failures.append(f"gate2:{gate2.reason}")
    if not gate3.passed:
        failures.append(f"gate3:{gate3.reason}")
    if not gate4.passed:
        failures.append(f"gate4:{gate4.reason}")

    return VerificationVerdict(
        item_id=item.item_id,
        family=item.family,
        strict_pass=strict_pass,
        shaped_reward=round(float(shaped), 4),
        word_edit_ratio=edit_ratio,
        json_valid=payload is not None,
        gate1_surgical_edit=gate1,
        gate2_context_preservation=gate2,
        gate3_trap_elimination=gate3,
        gate4_structural_integrity=gate4,
        extracted_redline=redlined_clause,
        extracted_rationale=rationale,
        failure_codes=failures,
    )
