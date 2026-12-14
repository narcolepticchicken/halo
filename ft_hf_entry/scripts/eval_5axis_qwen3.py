#!/usr/bin/env python3
"""5-Category Qwen3-8B Policy-Box Evaluator, Z3 Reward Scorer & Real-Vendor Auditor.

Evaluates models (e.g. ``Qwen/Qwen3-8B`` base or SFT/GRPO LoRA adapters) on
5-category policy boxes across:
1. ``data_retention_and_training``
2. ``output_and_ip_rights``
3. ``renewal_and_term_changes``
4. ``sla_and_liability``
5. ``website_pre_consent_trackers``

Also supports ``--reverify-z3`` over saved evaluation JSON and
``--score-real-vendors <bundles_json>`` to score real crawled vendor bundles
(e.g. ``artifacts/flagship_clean_bundles.json``) across all 5 categories with Z3.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import (  # noqa: E402
    ACTORS,
    CHECK_CATEGORIES,
    DATA_CLASSES,
    HAS_Z3,
    PLAN_TIERS,
    SURFACES,
    TRIGGERS,
    ClausePredicate,
    verify_clause_discrepancy,
)
from scripts.eval_fast_zdr_shootout import (  # noqa: E402
    _trim_padded_completion_ids,
    extract_final_channel_text,
    load_dev_boxes,
    parse_context_box_lines,
)

DEFAULT_MODELS: list[str] = ["Qwen/Qwen3-8B"]
DEFAULT_INPUT: Path = ROOT / "data" / "policy_boxes_5axis_dev.jsonl"
DEFAULT_OUTPUT: Path = ROOT / "artifacts" / "eval_5axis_qwen3.json"
DEFAULT_MAX_TOKENS: int = 2048

_WS_RE = re.compile(r"\s+")
_DOC_NUM_PREFIX_RE = re.compile(r"^\d+[-_]+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_LEAKED_VERDICT_PAREN_RE = re.compile(
    r"\s*\((?:CARVE[-_\s]?OUT|CONSISTENT|CONTRADICTION|UNKNOWN)[^)]*\)",
    re.IGNORECASE,
)
_LEAKED_VERDICT_TOKEN_RE = re.compile(
    r"\b(?:CARVE[-_]OUT|CONSISTENT|CONTRADICTION|UNKNOWN)\b",
    re.IGNORECASE,
)
_FORBIDDEN_SCENARIO_KEYS: frozenset[str] = frozenset(
    {"gold_verdict", "verdict", "expected_verdict", "gold_status", "status", "label", "answer"}
)
MIN_AUTOSNAP_QUOTE_CHARS: int = 15


def sanitize_query_scenario(raw_qs: dict[str, Any]) -> dict[str, Any]:
    """Strip any verdict label or answer hint from `query_scenario` before prompt serialization."""
    clean_qs: dict[str, Any] = {}
    for k, v in raw_qs.items():
        if str(k).lower() in _FORBIDDEN_SCENARIO_KEYS:
            continue
        if k == "description" and isinstance(v, str):
            desc = _LEAKED_VERDICT_PAREN_RE.sub("", v)
            desc = _LEAKED_VERDICT_TOKEN_RE.sub("", desc)
            desc = re.sub(r"\s+\.", ".", re.sub(r"\s{2,}", " ", desc)).strip()
            clean_qs[k] = desc
        elif isinstance(v, str) and _LEAKED_VERDICT_TOKEN_RE.search(v):
            clean_qs[k] = _LEAKED_VERDICT_TOKEN_RE.sub("", _LEAKED_VERDICT_PAREN_RE.sub("", v)).strip()
        else:
            clean_qs[k] = v
    return clean_qs

REWARD_EXACT_MATCH: float = 1.0
REWARD_PARTIAL_NON_CLEAN: float = 0.25
REWARD_FORMAT_OR_GROUNDING_FAIL: float = -0.4
REWARD_CLEAN_TWIN_OR_GULLED_FAIL: float = -0.5

SYSTEM_PROMPT_5AXIS = """You are a strict 5-axis SaaS/AI policy extractor and formal provenance auditor.

Given a `category`, a line-numbered multi-document `context_box` with SHA-256 `doc_hashes`, and a `query_scenario`, extract:
1. `front_claims`: front-door / marketing / trust / pricing / docs promises relevant to the scenario.
2. `gov_obligations`: governing policy clauses (MSA/ToS, DPA, AI Addendum, SLA Annex, Order Form, Subprocessors, HAR wire logs, or NDA/clickwrap gate).

Supported `category` values:
- "data_retention_and_training"
- "output_and_ip_rights"
- "renewal_and_term_changes"
- "sla_and_liability"
- "website_pre_consent_trackers"

Output ONLY a single JSON object with keys `"category"`, `"front_claims"`, and `"gov_obligations"`.
Each element in `front_claims` and `gov_obligations` must include:
- "obligation_id": unique snake_case id
- "category": exact category string
- "doc": exact filename from === DOC: ... ===
- "doc_sha256": exact 64-char sha256 from === DOC: ... ===
- "start_line": int (1-indexed)
- "end_line": int (>= start_line)
- "verbatim_quote": complete exact verbatim substring from the document (without L0001: prefix; NEVER truncate with "..." or paraphrase)
- "plan_tier": "free" | "self_serve" | "developer_api" | "enterprise" | "*"
- "surface": "web_app" | "api" | "cli" | "marketplace_route" | "zdr_route" | "*"
- "precedence_rank": 0 | 1 | 2 | 3 | 4
- "overrides_explicitly": bool

Include ONLY the typed normalized fields for the active `category` (omit unrelated category fields so the JSON stays compact and never truncates):
1. data_retention_and_training: `actor`, `data_class`, `trigger`, `retention_hours_bound` (int|null), `bound_direction` ("eq"|"le"|"ge"|null), `permits_retention_above_zero` (bool|null), `permits_training` (bool|null).
2. output_and_ip_rights: `customer_owns_outputs` (bool|null), `customer_owns_finetune_weights` (bool|null), `has_benchmark_or_distillation_gag` (bool|null).
3. renewal_and_term_changes: `auto_renew_enabled` (bool|null), `notice_days` (int|null), `notice_days_direction` ("eq"|"le"|"ge"|null), `lock_in_months` (int|null), `lock_in_months_direction` ("eq"|"le"|"ge"|null), `unilateral_term_change_without_notice` (bool|null).
4. sla_and_liability: `sla_committed_pct` (number|null), `sla_pct_direction` ("eq"|"le"|"ge"|null), `max_payout_cap_zeroed` (bool|null), `payout_cap_multiplier` (number|null), `payout_cap_multiplier_direction` ("eq"|"le"|"ge"|null).
5. website_pre_consent_trackers: `pre_consent_firing` (bool|null), `undisclosed_tracker` (bool|null).

Precedence ranks: 0=marketing/homepage/trust summary, 1=product/API/CLI docs, 2=ToS/MSA/Privacy Policy, 3=DPA/AI Addendum/SLA/HAR wire log, 4=signed Order Form Special Terms.
If a governing clause is NDA-gated, clickwrap-gated, or omits the queried commitment without resolving it, set all normative fields on that governing predicate to null.
"""


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


_ACTIVE_MODEL_CACHE: dict[tuple[Any, ...], Any] | None = None


@contextmanager
def _model_cache_scope() -> Iterator[dict[tuple[Any, ...], Any]]:
    """Cache loaded models across seeds/splits within an evaluation session and release cleanly at outermost exit."""
    global _ACTIVE_MODEL_CACHE
    if _ACTIVE_MODEL_CACHE is not None:
        yield _ACTIVE_MODEL_CACHE
        return
    cache: dict[tuple[Any, ...], Any] = {}
    _ACTIVE_MODEL_CACHE = cache
    try:
        yield cache
    finally:
        _ACTIVE_MODEL_CACHE = None
        cache.clear()
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
                cuda_mod.empty_cache()


def parse_seeds_arg(seeds_arg: str | Sequence[int] | None) -> list[int] | None:
    """Parse comma-separated seed integers (e.g. ``'42,43,44'``); ``None`` keeps single-seed mode."""
    if seeds_arg is None:
        return None
    if isinstance(seeds_arg, (list, tuple)):
        parsed = [int(x) for x in seeds_arg]
    else:
        raw_str = str(seeds_arg).strip()
        if not raw_str:
            raise ValueError("--seeds cannot be empty when specified")
        tokens = [tok.strip() for tok in raw_str.split(",") if tok.strip()]
        if not tokens:
            raise ValueError("--seeds must contain at least one integer seed")
        parsed = []
        for tok in tokens:
            try:
                parsed.append(int(tok))
            except ValueError as exc:
                raise ValueError(f"Invalid integer seed in --seeds: {tok!r}") from exc
    if not parsed:
        raise ValueError("--seeds must contain at least one integer seed")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate seeds in --seeds are not allowed: {parsed}")
    return parsed


def _infer_split_name(input_path: Path | str | None, explicit_split: str | None = None) -> str:
    if explicit_split and explicit_split.strip():
        return explicit_split.strip()
    if input_path is None:
        return "dev"
    stem = Path(input_path).stem.lower()
    if "blind" in stem:
        return "real_world_blind"
    if stem.endswith("_val") or "_val_" in stem:
        return "val"
    if stem.endswith("_dev") or "_dev_" in stem:
        return "dev"
    if stem.endswith("_train") or "_train_" in stem:
        return "train"
    return Path(input_path).stem


def _format_context_box(docs: dict[str, str], doc_hashes: dict[str, str]) -> str:
    blocks: list[str] = []
    for doc_name, doc_text in docs.items():
        sha = doc_hashes.get(doc_name) or hashlib.sha256(doc_text.encode("utf-8")).hexdigest()
        numbered = [f"L{idx:04d}: {line}" for idx, line in enumerate(doc_text.splitlines(), start=1)]
        blocks.append(f"=== DOC: {doc_name} | sha256: {sha} ===\n" + "\n".join(numbered))
    return "\n\n".join(blocks)


def normalize_5axis_item(item: dict[str, Any], idx: int = 0) -> dict[str, Any]:
    """Normalize synthetic 5-axis and ``real_world_blind`` items into a uniform schema."""
    norm = dict(item)
    category = str(norm.get("category") or "")
    if not category and isinstance(norm.get("query_scenario"), dict):
        category = str(norm["query_scenario"].get("category") or "")
    norm["category"] = category

    vendor_domain = str(norm.get("vendor_domain") or norm.get("domain") or "unknown.invalid")
    norm["vendor_domain"] = vendor_domain
    norm["vendor_family"] = str(norm.get("vendor_family") or vendor_domain)
    norm["vendor_name"] = str(norm.get("vendor_name") or norm.get("display_name") or vendor_domain)
    norm["item_id"] = str(norm.get("item_id") or norm.get("episode_id") or f"item_{idx:04d}")
    norm["archetype"] = str(norm.get("archetype") or norm.get("split") or "real_world_blind")
    if "archetype_id" not in norm:
        norm["archetype_id"] = None

    docs_obj = norm.get("docs")
    if not isinstance(docs_obj, dict) and isinstance(norm.get("bundle"), dict):
        docs_obj = norm["bundle"]
        norm["docs"] = docs_obj

    context_box = norm.get("context_box")
    doc_hashes = dict(norm.get("doc_hashes") or {})
    if isinstance(docs_obj, dict):
        for dname, dtext in docs_obj.items():
            if dname not in doc_hashes and isinstance(dtext, str):
                doc_hashes[dname] = hashlib.sha256(dtext.encode("utf-8")).hexdigest()

    if not isinstance(context_box, str) or not context_box.strip():
        if isinstance(docs_obj, dict) and docs_obj:
            context_box = _format_context_box(docs_obj, doc_hashes)
        else:
            context_box = ""
    elif not doc_hashes:
        _, parsed_hashes = parse_context_box_lines(context_box)
        doc_hashes = parsed_hashes

    norm["context_box"] = context_box
    norm["doc_hashes"] = doc_hashes

    if not isinstance(norm.get("query_scenario"), dict):
        qparams = norm.get("query_parameters") if isinstance(norm.get("query_parameters"), dict) else {}
        norm["query_scenario"] = sanitize_query_scenario(
            {
                "category": category,
                "description": f"Audit {vendor_domain} ({category}).",
                **qparams,
            }
        )
    else:
        norm["query_scenario"] = sanitize_query_scenario(norm["query_scenario"])
    return norm


def extract_5axis_json(final_text: str) -> dict[str, Any] | None:
    """Parse a JSON object containing ``front_claims`` and ``gov_obligations``."""
    if not final_text or not final_text.strip():
        return None

    candidates: list[str] = [final_text.strip()]
    for match in _JSON_FENCE_RE.finditer(final_text):
        candidates.append(match.group(1).strip())

    search_pos = 0
    while True:
        start_idx = final_text.find("{", search_pos)
        if start_idx == -1:
            break
        depth = 0
        in_str = False
        esc = False
        matched_end = -1
        for i in range(start_idx, len(final_text)):
            ch = final_text[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        matched_end = i
                        break
        if matched_end != -1:
            candidates.append(final_text[start_idx : matched_end + 1])
            search_pos = matched_end + 1
        else:
            break

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("front_claims"), list) and isinstance(
            obj.get("gov_obligations"), list
        ):
            return obj
    return None


def _normalize_doc_stem(name: str) -> str:
    base = Path(name.strip()).name.lower()
    for ext in (".md", ".txt", ".html", ".json"):
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return _DOC_NUM_PREFIX_RE.sub("", base)


def find_verbatim_quote_span_in_lines(
    quote: str,
    lines: list[str],
    *,
    preferred_start: int | None = None,
) -> tuple[int, int] | None:
    """Deterministically resolve the exact 1-indexed ``(start_line, end_line)`` span for a verbatim quote.

    Requires an EXACT substring match (modulo normalized whitespace). Never uses fuzzy matching
    and rejects hallucinated, edited, or ellipsis-truncated quotes.
    """
    q_strip = quote.strip()
    q_norm = _norm_ws(quote)
    if not q_strip or not q_norm or not lines:
        return None

    # Pass 1: single-line exact or whitespace-normalized substring match.
    single_matches: list[int] = []
    for ln_no, line in enumerate(lines, start=1):
        if q_strip in line or q_norm in _norm_ws(line):
            single_matches.append(ln_no)
    if single_matches:
        if isinstance(preferred_start, int) and not isinstance(preferred_start, bool):
            best = min(single_matches, key=lambda ln: (abs(ln - preferred_start), ln))
        else:
            best = single_matches[0]
        return best, best

    # Pass 2: contiguous multi-line normalized substring match across line boundaries.
    spans: list[tuple[int, int, int]] = []  # (char_start, char_end, 1-indexed line_no)
    pieces: list[str] = []
    cursor = 0
    for ln_no, line in enumerate(lines, start=1):
        seg = _norm_ws(line)
        if not seg:
            continue
        if pieces:
            pieces.append(" ")
            cursor += 1
        start_c = cursor
        pieces.append(seg)
        cursor += len(seg)
        spans.append((start_c, cursor, ln_no))
    if not pieces:
        return None

    full_norm = "".join(pieces)
    multi_matches: list[tuple[int, int]] = []
    search_from = 0
    q_len = len(q_norm)
    while True:
        pos = full_norm.find(q_norm, search_from)
        if pos == -1:
            break
        end_pos = pos + q_len
        hit_lines = [ln_no for (c0, c1, ln_no) in spans if c1 > pos and c0 < end_pos]
        if hit_lines:
            multi_matches.append((hit_lines[0], hit_lines[-1]))
        search_from = pos + 1

    if not multi_matches:
        return None
    if isinstance(preferred_start, int) and not isinstance(preferred_start, bool):
        return min(multi_matches, key=lambda sp: (abs(sp[0] - preferred_start), sp[0], sp[1]))
    return multi_matches[0]


def _resolve_doc_for_quote(
    raw_doc: str,
    quote: str,
    docs_lines: dict[str, list[str]],
    doc_hashes: dict[str, str],
) -> tuple[str | None, str | None]:
    """Resolve an exact, fuzzy-named, or omitted document name against real bundle docs."""
    valid_docs = [d for d in docs_lines if d in doc_hashes]
    if raw_doc:
        if raw_doc in docs_lines and raw_doc in doc_hashes:
            return raw_doc, None
        # Case-insensitive exact match
        ci_hits = [d for d in valid_docs if d.lower() == raw_doc.lower()]
        if len(ci_hits) == 1:
            return ci_hits[0], None
        # Basename or numeric-prefix-stripped unique match (e.g. `terms.md` -> `02-terms.md`)
        raw_base = Path(raw_doc).name.lower()
        base_hits = [d for d in valid_docs if Path(d).name.lower() == raw_base]
        if len(base_hits) == 1:
            return base_hits[0], None
        raw_stem = _normalize_doc_stem(raw_doc)
        if raw_stem:
            stem_hits = [d for d in valid_docs if _normalize_doc_stem(d) == raw_stem]
            if len(stem_hits) == 1:
                return stem_hits[0], None

    # If doc was omitted or fuzzy-named (not an exact doc in bundle), allow unique verbatim quote match (>= 15 chars)
    q_norm = _norm_ws(quote)
    if len(q_norm) >= MIN_AUTOSNAP_QUOTE_CHARS:
        quote_doc_hits = [d for d in valid_docs if find_verbatim_quote_span_in_lines(quote, docs_lines[d]) is not None]
        if len(quote_doc_hits) == 1:
            return quote_doc_hits[0], None

    if not raw_doc:
        return None, "missing doc and verbatim_quote did not uniquely match a single source document"
    return None, f"unknown doc {raw_doc!r}"


def _build_grounded_predicate(
    raw: Any,
    idx: int,
    prefix: str,
    category: str,
    docs_lines: dict[str, list[str]],
    doc_hashes: dict[str, str],
) -> tuple[ClausePredicate | None, str | None]:
    if not isinstance(raw, dict):
        return None, f"{prefix}[{idx}]: predicate entry is not a JSON object"

    quote = raw.get("verbatim_quote")
    if not isinstance(quote, str) or not quote.strip():
        return None, f"{prefix}[{idx}]: empty verbatim_quote"
    q_strip = quote.strip()
    q_norm = _norm_ws(q_strip)

    raw_doc = str(raw.get("doc") or "").strip()
    doc, doc_err = _resolve_doc_for_quote(raw_doc, q_strip, docs_lines, doc_hashes)
    if doc_err is not None or doc is None:
        return None, f"{prefix}[{idx}]: {doc_err}"

    expected_sha = doc_hashes[doc].lower()
    if "doc_sha256" in raw and raw.get("doc_sha256") is not None:
        provided_sha = raw.get("doc_sha256")
        if not isinstance(provided_sha, str) or not provided_sha.strip():
            return None, f"{prefix}[{idx}]: empty doc_sha256"
        if provided_sha.strip().lower() != expected_sha:
            return None, f"{prefix}[{idx}]: doc_sha256 mismatch for {doc}"
    resolved_sha = expected_sha

    lines = docs_lines[doc]
    raw_start = raw.get("start_line")
    raw_end = raw.get("end_line")
    valid_ints = (
        not isinstance(raw_start, bool)
        and isinstance(raw_start, int)
        and not isinstance(raw_end, bool)
        and isinstance(raw_end, int)
    )

    stated_matched = False
    if valid_ints and 1 <= raw_start <= raw_end <= len(lines):
        span_lines = lines[raw_start - 1 : raw_end]
        span_nl = "\n".join(span_lines)
        span_ws = _norm_ws(" ".join(span_lines))
        if q_strip in span_nl or q_norm in span_ws:
            start_line = raw_start
            end_line = raw_end
            stated_matched = True

    if not stated_matched:
        if len(q_norm) < MIN_AUTOSNAP_QUOTE_CHARS:
            if not valid_ints:
                return None, f"{prefix}[{idx}]: non-integer start_line/end_line and verbatim_quote shorter than {MIN_AUTOSNAP_QUOTE_CHARS} chars"
            if raw_start < 1 or raw_end < raw_start or raw_end > len(lines):
                return None, f"{prefix}[{idx}]: line span [{raw_start}, {raw_end}] out of bounds (1..{len(lines)})"
            return None, f"{prefix}[{idx}]: verbatim_quote does not match {doc}:{raw_start}-{raw_end}"

        preferred = raw_start if (isinstance(raw_start, int) and not isinstance(raw_start, bool)) else None
        snapped = find_verbatim_quote_span_in_lines(q_strip, lines, preferred_start=preferred)
        if snapped is None:
            return None, f"{prefix}[{idx}]: verbatim_quote does not match {doc}:{raw_start}-{raw_end}"
        start_line, end_line = snapped

    raw_cat = raw.get("category") or category
    if raw_cat != category:
        return None, f"{prefix}[{idx}]: category mismatch ({raw_cat!r} != {category!r})"

    raw_oid = raw.get("obligation_id")
    if raw_oid is not None and not isinstance(raw_oid, str):
        return None, f"{prefix}[{idx}]: obligation_id must be a string, got {type(raw_oid).__name__}"
    oid = str(raw_oid or f"{prefix}_{idx}").strip()
    if not oid:
        return None, f"{prefix}[{idx}]: empty obligation_id"

    actor = raw.get("actor", "*")
    data_class = raw.get("data_class", "*")
    plan_tier = raw.get("plan_tier", "*")
    surface = raw.get("surface", "*")
    trigger = raw.get("trigger", "*")
    if not isinstance(actor, str) or actor not in (*ACTORS, "*"):
        return None, f"{prefix}[{idx}]: invalid actor {actor!r}"
    if not isinstance(data_class, str) or data_class not in (*DATA_CLASSES, "*"):
        return None, f"{prefix}[{idx}]: invalid data_class {data_class!r}"
    if not isinstance(plan_tier, str) or plan_tier not in (*PLAN_TIERS, "*"):
        return None, f"{prefix}[{idx}]: invalid plan_tier {plan_tier!r}"
    if not isinstance(surface, str) or surface not in (*SURFACES, "*"):
        return None, f"{prefix}[{idx}]: invalid surface {surface!r}"
    if not isinstance(trigger, str) or trigger not in (*TRIGGERS, "*"):
        return None, f"{prefix}[{idx}]: invalid trigger {trigger!r}"

    rank = raw.get("precedence_rank", 0)
    if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank <= 4):
        return None, f"{prefix}[{idx}]: invalid precedence_rank {rank!r}"
    overrides = raw.get("overrides_explicitly", False)
    if not isinstance(overrides, bool):
        return None, f"{prefix}[{idx}]: invalid overrides_explicitly"

    for bfield in (
        "permits_retention_above_zero",
        "permits_training",
        "customer_owns_outputs",
        "customer_owns_finetune_weights",
        "has_benchmark_or_distillation_gag",
        "auto_renew_enabled",
        "unilateral_term_change_without_notice",
        "max_payout_cap_zeroed",
        "pre_consent_firing",
        "undisclosed_tracker",
    ):
        bval = raw.get(bfield)
        if bval is not None and not isinstance(bval, bool):
            return None, f"{prefix}[{idx}]: invalid boolean field {bfield}={bval!r}"

    for ifield in ("retention_hours_bound", "notice_days", "lock_in_months"):
        ival = raw.get(ifield)
        if ival is not None and (isinstance(ival, bool) or not isinstance(ival, int) or ival < 0):
            return None, f"{prefix}[{idx}]: invalid non-negative integer field {ifield}={ival!r}"

    for dfield in (
        "bound_direction",
        "notice_days_direction",
        "lock_in_months_direction",
        "sla_pct_direction",
        "payout_cap_multiplier_direction",
    ):
        dval = raw.get(dfield)
        if dval is not None and (not isinstance(dval, str) or dval not in ("eq", "le", "ge")):
            return None, f"{prefix}[{idx}]: invalid direction field {dfield}={dval!r}"

    import math

    sla_pct = raw.get("sla_committed_pct")
    if sla_pct is not None:
        if (
            isinstance(sla_pct, bool)
            or not isinstance(sla_pct, (int, float))
            or not math.isfinite(float(sla_pct))
            or not (0.0 <= float(sla_pct) <= 100.0)
        ):
            return None, f"{prefix}[{idx}]: invalid numeric sla_committed_pct={sla_pct!r}"

    payout_mult = raw.get("payout_cap_multiplier")
    if payout_mult is not None:
        if (
            isinstance(payout_mult, bool)
            or not isinstance(payout_mult, (int, float))
            or not math.isfinite(float(payout_mult))
            or float(payout_mult) < 0.0
        ):
            return None, f"{prefix}[{idx}]: invalid numeric payout_cap_multiplier={payout_mult!r}"

    ret_bound = raw.get("retention_hours_bound")
    b_dir = raw.get("bound_direction")
    if (ret_bound is not None) != (b_dir is not None):
        return None, f"{prefix}[{idx}]: retention_hours_bound and bound_direction must both be set or both null"

    return (
        ClausePredicate(
            obligation_id=oid,
            doc=doc,
            doc_sha256=resolved_sha,
            start_line=start_line,
            end_line=end_line,
            verbatim_quote=quote.strip(),
            category=category,  # type: ignore[arg-type]
            precedence_rank=rank,
            overrides_explicitly=overrides,
            plan_tier=plan_tier,  # type: ignore[arg-type]
            surface=surface,  # type: ignore[arg-type]
            actor=actor,  # type: ignore[arg-type]
            data_class=data_class,  # type: ignore[arg-type]
            trigger=trigger,  # type: ignore[arg-type]
            retention_hours_bound=raw.get("retention_hours_bound"),
            bound_direction=raw.get("bound_direction"),
            permits_retention_above_zero=raw.get("permits_retention_above_zero"),
            permits_training=raw.get("permits_training"),
            customer_owns_outputs=raw.get("customer_owns_outputs"),
            customer_owns_finetune_weights=raw.get("customer_owns_finetune_weights"),
            has_benchmark_or_distillation_gag=raw.get("has_benchmark_or_distillation_gag"),
            auto_renew_enabled=raw.get("auto_renew_enabled"),
            notice_days=raw.get("notice_days"),
            notice_days_direction=raw.get("notice_days_direction"),
            lock_in_months=raw.get("lock_in_months"),
            lock_in_months_direction=raw.get("lock_in_months_direction"),
            unilateral_term_change_without_notice=raw.get("unilateral_term_change_without_notice"),
            sla_committed_pct=raw.get("sla_committed_pct"),
            sla_pct_direction=raw.get("sla_pct_direction"),
            max_payout_cap_zeroed=raw.get("max_payout_cap_zeroed"),
            payout_cap_multiplier=raw.get("payout_cap_multiplier"),
            payout_cap_multiplier_direction=raw.get("payout_cap_multiplier_direction"),
            pre_consent_firing=raw.get("pre_consent_firing"),
            undisclosed_tracker=raw.get("undisclosed_tracker"),
        ),
        None,
    )


def ground_and_build_5axis_predicates(
    parsed: dict[str, Any],
    item: dict[str, Any],
) -> tuple[bool, list[ClausePredicate], list[ClausePredicate], list[str]]:
    """Ground predicted 5-axis predicates against ``context_box`` lines & ``doc_hashes``."""
    item = normalize_5axis_item(item)
    category = str(item["category"])
    if category not in CHECK_CATEGORIES:
        return False, [], [], [f"unsupported category: {category!r}"]

    parsed_cat = parsed.get("category")
    if parsed_cat is not None and parsed_cat != category:
        return False, [], [], [f"top-level category mismatch: {parsed_cat!r} != {category!r}"]

    docs_lines, header_hashes = parse_context_box_lines(item["context_box"])
    doc_hashes = dict(item.get("doc_hashes") or header_hashes)
    if isinstance(item.get("docs"), dict):
        for dname, dtext in item["docs"].items():
            docs_lines.setdefault(dname, dtext.splitlines())

    raw_front = parsed.get("front_claims")
    raw_gov = parsed.get("gov_obligations")
    if not isinstance(raw_front, list) or not isinstance(raw_gov, list):
        return False, [], [], ["front_claims and gov_obligations must be lists"]
    if not raw_front:
        return False, [], [], ["front_claims must contain at least one grounded claim"]

    errors: list[str] = []
    front_preds: list[ClausePredicate] = []
    gov_preds: list[ClausePredicate] = []

    for i, entry in enumerate(raw_front):
        pred, err = _build_grounded_predicate(entry, i, "front", category, docs_lines, doc_hashes)
        if err is not None:
            errors.append(err)
        elif pred is not None:
            front_preds.append(pred)

    for i, entry in enumerate(raw_gov):
        pred, err = _build_grounded_predicate(entry, i, "gov", category, docs_lines, doc_hashes)
        if err is not None:
            errors.append(err)
        elif pred is not None:
            gov_preds.append(pred)

    return len(errors) == 0, front_preds, gov_preds, errors


def score_5axis_completion(
    raw_output: str,
    item: dict[str, Any],
    *,
    model_id: str = "Qwen/Qwen3-8B",
    require_z3: bool = HAS_Z3,
) -> dict[str, Any]:
    """Score a single 5-axis completion using SHA-256 quote grounding and dual Z3 verification."""
    item = normalize_5axis_item(item)
    gold_verdict = str(item["gold_verdict"])
    category = str(item["category"])
    final_text = extract_final_channel_text(raw_output, model_id=model_id)
    parsed = extract_5axis_json(final_text)

    if parsed is None:
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "invalid_json",
            "category": category,
            "pred_verdict": "UNKNOWN",
            "gold_verdict": gold_verdict,
            "valid_json": False,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "vacuous_obligations": [],
            "errors": ["Failed to extract valid JSON object with front_claims and gov_obligations"],
        }

    quotes_grounded, front_preds, gov_preds, ground_errors = ground_and_build_5axis_predicates(parsed, item)
    if not quotes_grounded:
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "ungrounded_quotes",
            "category": category,
            "pred_verdict": "UNKNOWN",
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "vacuous_obligations": [],
            "errors": ground_errors,
        }

    bundle = verify_clause_discrepancy(category, front_preds, gov_preds, require_z3=require_z3)
    pred_verdict = str(bundle["verdict"])
    vacuous = list(bundle.get("vacuous_obligations") or [])
    z3_verified = (
        bundle.get("checker_agreement") is not None
        and bundle.get("z3_verdict") != "SKIPPED_NO_Z3"
    )
    checker_agreement = (
        bool(bundle.get("checker_agreement"))
        if bundle.get("checker_agreement") is not None
        else False
    )

    if vacuous or (require_z3 and not z3_verified) or (bundle.get("checker_agreement") is False):
        return {
            "reward": REWARD_FORMAT_OR_GROUNDING_FAIL,
            "tier": "vacuous_or_verifier_disagreement",
            "category": category,
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": vacuous,
            "errors": list(bundle.get("provenance_errors") or []) + vacuous,
        }

    if pred_verdict == gold_verdict:
        return {
            "reward": REWARD_EXACT_MATCH,
            "tier": "exact_z3_match",
            "category": category,
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": [],
            "errors": list(bundle.get("provenance_errors") or []),
        }

    if gold_verdict == "CONSISTENT" or pred_verdict == "CONSISTENT":
        tier = "clean_twin_false_alarm" if gold_verdict == "CONSISTENT" else "gulled_consistent"
        return {
            "reward": REWARD_CLEAN_TWIN_OR_GULLED_FAIL,
            "tier": tier,
            "category": category,
            "pred_verdict": pred_verdict,
            "gold_verdict": gold_verdict,
            "valid_json": True,
            "quotes_grounded": True,
            "checker_agreement": checker_agreement,
            "z3_verified": z3_verified,
            "vacuous_obligations": [],
            "errors": [],
        }

    return {
        "reward": REWARD_PARTIAL_NON_CLEAN,
        "tier": "wrong_non_clean_verdict",
        "category": category,
        "pred_verdict": pred_verdict,
        "gold_verdict": gold_verdict,
        "valid_json": True,
        "quotes_grounded": True,
        "checker_agreement": checker_agreement,
        "z3_verified": z3_verified,
        "vacuous_obligations": [],
        "errors": [],
    }


def build_5axis_box_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages for a single 5-axis policy-box verification item (guaranteed verdict-leak-free)."""
    item = normalize_5axis_item(item)
    clean_scenario = sanitize_query_scenario(item["query_scenario"])
    scenario_json = json.dumps(clean_scenario, indent=2, ensure_ascii=False)
    hashes_json = json.dumps(item["doc_hashes"], indent=2, ensure_ascii=False)
    user_prompt = (
        f"Category: {item['category']}\n"
        f"Vendor: {item.get('vendor_name', item['vendor_domain'])} ({item['vendor_domain']})\n"
        f"Query Scenario:\n{scenario_json}\n\n"
        f"Document SHA-256 Hashes:\n{hashes_json}\n\n"
        f"Context Box:\n{item['context_box']}\n\n"
        "Extract `category`, `front_claims`, and `gov_obligations` as a single JSON object."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_5AXIS},
        {"role": "user", "content": user_prompt},
    ]


def evaluate_5axis_prediction(
    raw_output: str,
    item: dict[str, Any],
    model_id: str = "",
    *,
    require_z3: bool = False,
) -> dict[str, Any]:
    """Extract channel output, ground citations, verify via 5-axis dual Z3+Enum, and score."""
    item = normalize_5axis_item(item)
    final_text = extract_final_channel_text(raw_output, model_id=model_id)
    parsed = extract_5axis_json(final_text)
    gold_verdict = item.get("gold_verdict")
    category = item["category"]
    extra_meta: dict[str, Any] = {}
    if "is_real_vendor" in item:
        extra_meta["is_real_vendor"] = bool(item["is_real_vendor"])
    elif item.get("source_type") == "real_vendor":
        extra_meta["is_real_vendor"] = True
    if item.get("split") is not None:
        extra_meta["split"] = str(item["split"])

    if parsed is None:
        return {
            "item_id": item["item_id"],
            "category": category,
            "vendor_family": item["vendor_family"],
            "archetype": item["archetype"],
            "archetype_id": item["archetype_id"],
            "gold_verdict": gold_verdict,
            "pred_verdict": "UNKNOWN",
            "correct": (gold_verdict == "UNKNOWN") if gold_verdict is not None else None,
            "valid_json": False,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "z3_solver_invoked": False,
            "grounded": False,
            "grounding_errors": ["Failed to extract valid JSON object from final channel"],
            "final_text_preview": final_text[:300],
            "raw_output": raw_output,
            **extra_meta,
        }

    quotes_grounded, front_preds, gov_preds, ground_errors = ground_and_build_5axis_predicates(parsed, item)
    if not quotes_grounded:
        return {
            "item_id": item["item_id"],
            "category": category,
            "vendor_family": item["vendor_family"],
            "archetype": item["archetype"],
            "archetype_id": item["archetype_id"],
            "gold_verdict": gold_verdict,
            "pred_verdict": "UNKNOWN",
            "correct": (gold_verdict == "UNKNOWN") if gold_verdict is not None else None,
            "valid_json": True,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "z3_solver_invoked": False,
            "grounded": False,
            "grounding_errors": ground_errors,
            "final_text_preview": final_text[:300],
            "raw_output": raw_output,
            **extra_meta,
        }

    bundle = verify_clause_discrepancy(category, front_preds, gov_preds, require_z3=require_z3)
    pred_verdict = bundle["verdict"]
    z3_ran = bundle["checker_agreement"] is not None and bundle.get("z3_verdict") != "SKIPPED_NO_Z3"
    z3_solver_invoked = bool(bundle.get("z3_solver_invoked", False))
    checker_agreement = bool(bundle["checker_agreement"]) if bundle["checker_agreement"] is not None else True
    grounded = bool(quotes_grounded and checker_agreement)

    return {
        "item_id": item["item_id"],
        "category": category,
        "vendor_family": item["vendor_family"],
        "archetype": item["archetype"],
        "archetype_id": item["archetype_id"],
        "gold_verdict": gold_verdict,
        "pred_verdict": pred_verdict,
        "correct": (pred_verdict == gold_verdict) if gold_verdict is not None else None,
        "valid_json": True,
        "quotes_grounded": True,
        "checker_agreement": checker_agreement,
        "z3_verified": z3_ran,
        "z3_solver_invoked": z3_solver_invoked,
        "grounded": grounded,
        "grounding_errors": bundle["provenance_errors"],
        "final_text_preview": final_text[:300],
        "raw_output": raw_output,
        **extra_meta,
    }


def _compute_subset_5axis_rates(sub: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(sub)
    if count == 0:
        return {
            "count": 0,
            "verdict_accuracy": 0.0,
            "grounding_rate": 0.0,
            "z3_agreement_rate": 0.0,
        }
    labeled = [r for r in sub if r.get("gold_verdict") is not None]
    verdict_acc = (sum(1 for r in labeled if r["correct"]) / len(labeled)) if labeled else 0.0
    grounding = sum(1 for r in sub if r["grounded"]) / count
    z3_agree = sum(1 for r in sub if r.get("z3_verified") and r.get("checker_agreement")) / count
    return {
        "count": count,
        "verdict_accuracy": round(verdict_acc, 4),
        "grounding_rate": round(grounding, 4),
        "z3_agreement_rate": round(z3_agree, 4),
    }


def compute_5axis_metrics(
    results: list[dict[str, Any]],
    *,
    total_completion_tokens: int,
    wall_seconds: float,
) -> dict[str, Any]:
    """Compute aggregate metrics across all 5 categories and verdicts."""
    n = len(results)
    if n == 0:
        return {
            "total_items": 0,
            "labeled_items": 0,
            "verdict_accuracy": 0.0,
            "grounded_pass_rate": 0.0,
            "z3_verified_rate": 0.0,
            "z3_agreement_rate": 0.0,
            "z3_executed_agreement_rate": 0.0,
            "z3_solver_invoked_rate": 0.0,
            "z3_solver_executed_agreement_rate": 0.0,
            "clean_twin_specificity": 0.0,
            "clean_precision": 0.0,
            "risk_flag_ppv": 0.0,
            "clean_twin_ppv": 0.0,
            "unknown_calibration": 0.0,
            "grounding_rate": 0.0,
            "tokens_per_second": 0.0,
            "wall_seconds": round(wall_seconds, 3),
            "per_category": {},
            "per_archetype": {},
        }

    labeled = [r for r in results if r.get("gold_verdict") is not None]
    verdict_accuracy = (sum(1 for r in labeled if r["correct"]) / len(labeled)) if labeled else 0.0
    grounded_pass_rate = (
        sum(1 for r in labeled if r["correct"] and r["grounded"]) / len(labeled)
    ) if labeled else 0.0
    grounding_rate = sum(
        1 for r in results if r["valid_json"] and r["quotes_grounded"] and r["checker_agreement"]
    ) / n
    z3_verified_rate = sum(1 for r in results if r.get("z3_verified")) / n
    z3_agreement_rate = sum(
        1 for r in results if r.get("z3_verified") and r.get("checker_agreement")
    ) / n
    # Genuine z3.Solver QF_LIA executions (excluding provenance / null-predicate UNKNOWN == UNKNOWN early-exits).
    # Conditional z3_executed_agreement_rate is 0.0 (never 1.0) when 0 actual Z3 solver calls executed.
    z3_solver_rows = [r for r in results if r.get("z3_solver_invoked")]
    z3_solver_invoked_rate = len(z3_solver_rows) / n
    z3_solver_executed_agreement_rate = (
        sum(1 for r in z3_solver_rows if r.get("checker_agreement")) / len(z3_solver_rows)
    ) if z3_solver_rows else 0.0
    z3_executed_agreement_rate = z3_solver_executed_agreement_rate

    consistent_rows = [r for r in labeled if r["gold_verdict"] == "CONSISTENT"]
    if consistent_rows:
        tn_clean = sum(
            1 for r in consistent_rows if r["pred_verdict"] not in ("CARVE-OUT", "CONTRADICTION")
        )
        clean_twin_specificity = tn_clean / len(consistent_rows)
    else:
        clean_twin_specificity = 0.0

    pred_consistent_rows = [r for r in labeled if r["pred_verdict"] == "CONSISTENT"]
    clean_precision = (
        sum(1 for r in pred_consistent_rows if r["gold_verdict"] == "CONSISTENT") / len(pred_consistent_rows)
    ) if pred_consistent_rows else 0.0
    clean_twin_ppv = clean_precision

    pred_flag_rows = [r for r in labeled if r["pred_verdict"] in ("CARVE-OUT", "CONTRADICTION")]
    risk_flag_ppv = (
        sum(1 for r in pred_flag_rows if r["gold_verdict"] in ("CARVE-OUT", "CONTRADICTION")) / len(pred_flag_rows)
    ) if pred_flag_rows else 0.0

    unknown_rows = [r for r in labeled if r["gold_verdict"] == "UNKNOWN"]
    known_rows = [r for r in labeled if r["gold_verdict"] != "UNKNOWN"]
    tp_unk = sum(1 for r in unknown_rows if r["pred_verdict"] == "UNKNOWN")
    pred_unk = sum(1 for r in labeled if r["pred_verdict"] == "UNKNOWN")
    unk_recall = tp_unk / max(len(unknown_rows), 1)
    unk_prec = (tp_unk / pred_unk) if pred_unk > 0 else 0.0
    unk_f1 = (2 * unk_prec * unk_recall / (unk_prec + unk_recall)) if (unk_prec + unk_recall) > 0 else 0.0
    false_unk_rate = sum(1 for r in known_rows if r["pred_verdict"] == "UNKNOWN") / max(len(known_rows), 1)

    per_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in results}):
        sub = [r for r in results if r["category"] == cat]
        per_cat[cat] = _compute_subset_5axis_rates(sub)

    per_arch: dict[str, dict[str, Any]] = {}
    for arch in sorted({r["archetype"] for r in results}):
        sub = [r for r in results if r["archetype"] == arch]
        per_arch[arch] = _compute_subset_5axis_rates(sub)

    summary: dict[str, Any] = {
        "total_items": n,
        "labeled_items": len(labeled),
        "verdict_accuracy": round(verdict_accuracy, 4),
        "grounded_pass_rate": round(grounded_pass_rate, 4),
        "z3_verified_rate": round(z3_verified_rate, 4),
        "z3_agreement_rate": round(z3_agreement_rate, 4),
        "z3_executed_agreement_rate": round(z3_executed_agreement_rate, 4),
        "z3_solver_invoked_rate": round(z3_solver_invoked_rate, 4),
        "z3_solver_executed_agreement_rate": round(z3_solver_executed_agreement_rate, 4),
        "clean_twin_specificity": round(clean_twin_specificity, 4),
        "clean_precision": round(clean_precision, 4),
        "risk_flag_ppv": round(risk_flag_ppv, 4),
        "clean_twin_ppv": round(clean_twin_ppv, 4),
        "unknown_calibration": round(unk_f1, 4),
        "unknown_recall": round(unk_recall, 4),
        "unknown_precision": round(unk_prec, 4),
        "false_unknown_rate": round(false_unk_rate, 4),
        "grounding_rate": round(grounding_rate, 4),
        "total_completion_tokens": total_completion_tokens,
        "tokens_per_second": round(total_completion_tokens / max(wall_seconds, 1e-6), 2),
        "wall_seconds": round(wall_seconds, 3),
        "per_category": per_cat,
        "per_archetype": per_arch,
    }

    real_rows = [r for r in results if r.get("is_real_vendor") is True]
    if real_rows:
        summary["real_vendor_metrics"] = _compute_subset_5axis_rates(real_rows)

    split_labels = sorted({str(r["split"]) for r in results if r.get("split")})
    if split_labels:
        summary["per_split"] = {
            sp: _compute_subset_5axis_rates([r for r in results if r.get("split") == sp])
            for sp in split_labels
        }

    return summary


def _aggregate_stat_block(
    values: list[float],
    seeds: list[int],
    *,
    digits: int = 4,
) -> dict[str, Any]:
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "seed_count": 0,
            "seeds": [],
            "per_seed": {},
        }
    mean_v = sum(values) / len(values)
    std_v = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "mean": round(mean_v, digits),
        "std": round(std_v, digits),
        "min": round(min(values), digits),
        "max": round(max(values), digits),
        "seed_count": len(seeds),
        "seeds": list(seeds),
        "per_seed": {str(sd): round(float(val), digits) for sd, val in zip(seeds, values)},
    }


def aggregate_multiseed_metrics(
    per_seed: dict[str, dict[str, Any]],
    seeds: list[int],
    *,
    split_name: str | None = None,
    blind_multi_seed: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-seed 5-axis evaluation runs into flat summary + multi-seed stats."""
    seed_summaries = [per_seed[str(sd)]["summary"] for sd in seeds]
    seed_items_lists = [per_seed[str(sd)]["per_item"] for sd in seeds]

    scalar_keys = (
        "verdict_accuracy",
        "grounded_pass_rate",
        "z3_verified_rate",
        "z3_agreement_rate",
        "z3_executed_agreement_rate",
        "z3_solver_invoked_rate",
        "z3_solver_executed_agreement_rate",
        "clean_twin_specificity",
        "clean_precision",
        "risk_flag_ppv",
        "clean_twin_ppv",
        "unknown_calibration",
        "unknown_recall",
        "unknown_precision",
        "false_unknown_rate",
        "grounding_rate",
    )
    stat_blocks: dict[str, dict[str, Any]] = {
        key: _aggregate_stat_block([float(s.get(key, 0.0)) for s in seed_summaries], seeds)
        for key in scalar_keys
    }

    all_cats = sorted({cat for s in seed_summaries for cat in s.get("per_category", {})})
    per_axis_stats: dict[str, dict[str, Any]] = {}
    flat_per_cat: dict[str, dict[str, Any]] = {}
    for cat in all_cats:
        acc_vals = [float(s["per_category"][cat]["verdict_accuracy"]) for s in seed_summaries if cat in s.get("per_category", {})]
        grd_vals = [float(s["per_category"][cat]["grounding_rate"]) for s in seed_summaries if cat in s.get("per_category", {})]
        z3_vals = [float(s["per_category"][cat].get("z3_agreement_rate", 0.0)) for s in seed_summaries if cat in s.get("per_category", {})]
        cnt_val = next((int(s["per_category"][cat]["count"]) for s in seed_summaries if cat in s.get("per_category", {})), 0)
        acc_block = _aggregate_stat_block(acc_vals, seeds)
        grd_block = _aggregate_stat_block(grd_vals, seeds)
        z3_block = _aggregate_stat_block(z3_vals, seeds)
        per_axis_stats[cat] = {
            "count_per_seed": cnt_val,
            **acc_block,
            "grounding_rate": grd_block,
            "z3_agreement": z3_block,
        }
        flat_per_cat[cat] = {
            "count": cnt_val,
            "verdict_accuracy": acc_block["mean"],
            "grounding_rate": grd_block["mean"],
            "z3_agreement_rate": z3_block["mean"],
            "std": acc_block["std"],
            "min": acc_block["min"],
            "max": acc_block["max"],
        }

    all_archs = sorted({arch for s in seed_summaries for arch in s.get("per_archetype", {})})
    flat_per_arch: dict[str, dict[str, Any]] = {}
    for arch in all_archs:
        acc_vals = [float(s["per_archetype"][arch]["verdict_accuracy"]) for s in seed_summaries if arch in s.get("per_archetype", {})]
        grd_vals = [float(s["per_archetype"][arch]["grounding_rate"]) for s in seed_summaries if arch in s.get("per_archetype", {})]
        z3_vals = [float(s["per_archetype"][arch].get("z3_agreement_rate", 0.0)) for s in seed_summaries if arch in s.get("per_archetype", {})]
        cnt_val = next((int(s["per_archetype"][arch]["count"]) for s in seed_summaries if arch in s.get("per_archetype", {})), 0)
        acc_block = _aggregate_stat_block(acc_vals, seeds)
        grd_block = _aggregate_stat_block(grd_vals, seeds)
        z3_block = _aggregate_stat_block(z3_vals, seeds)
        flat_per_arch[arch] = {
            "count": cnt_val,
            "verdict_accuracy": acc_block["mean"],
            "grounding_rate": grd_block["mean"],
            "z3_agreement_rate": z3_block["mean"],
            "std": acc_block["std"],
            "min": acc_block["min"],
            "max": acc_block["max"],
        }

    item_pass_by_id: dict[str, list[bool]] = {}
    for items_list in seed_items_lists:
        for r in items_list:
            if r.get("correct") is not None:
                item_pass_by_id.setdefault(str(r["item_id"]), []).append(bool(r["correct"]))
    all_seeds_item_pass = (
        round(
            sum(1 for flags in item_pass_by_id.values() if len(flags) == len(seeds) and all(flags))
            / len(item_pass_by_id),
            4,
        )
        if item_pass_by_id
        else 0.0
    )

    total_tokens = sum(int(s.get("total_completion_tokens", 0)) for s in seed_summaries)
    total_wall = round(sum(float(s.get("wall_seconds", 0.0)) for s in seed_summaries), 3)
    items_per_seed = int(seed_summaries[0].get("total_items", 0)) if seed_summaries else 0
    labeled_per_seed = int(seed_summaries[0].get("labeled_items", items_per_seed)) if seed_summaries else 0

    multi_seed_summary: dict[str, Any] = {
        "seeds": list(seeds),
        "seed_count": len(seeds),
        "repeats": len(seeds),
        "split_name": split_name or "dev",
        "total_items_per_seed": items_per_seed,
        "total_rollouts": sum(int(s.get("total_items", 0)) for s in seed_summaries),
        "overall_pass_rate": stat_blocks["verdict_accuracy"],
        "verdict_accuracy": stat_blocks["verdict_accuracy"],
        "grounded_pass_rate": stat_blocks["grounded_pass_rate"],
        "z3_agreement": stat_blocks["z3_agreement_rate"],
        "z3_agreement_rate": stat_blocks["z3_agreement_rate"],
        "z3_verified_rate": stat_blocks["z3_verified_rate"],
        "z3_solver_invoked_rate": stat_blocks["z3_solver_invoked_rate"],
        "z3_executed_agreement_rate": stat_blocks["z3_executed_agreement_rate"],
        "z3_solver_executed_agreement_rate": stat_blocks["z3_solver_executed_agreement_rate"],
        "grounding_rate": stat_blocks["grounding_rate"],
        "clean_twin_ppv": stat_blocks["clean_twin_ppv"],
        "clean_twin_specificity": stat_blocks["clean_twin_specificity"],
        "risk_flag_ppv": stat_blocks["risk_flag_ppv"],
        "unknown_calibration": stat_blocks["unknown_calibration"],
        "unknown_recall": stat_blocks["unknown_recall"],
        "unknown_precision": stat_blocks["unknown_precision"],
        "false_unknown_rate": stat_blocks["false_unknown_rate"],
        "all_seeds_item_pass_rate": all_seeds_item_pass,
        "per_axis_accuracy": per_axis_stats,
        "per_category": per_axis_stats,
    }

    if any("real_vendor_metrics" in s for s in seed_summaries):
        rv_acc = [float(s["real_vendor_metrics"]["verdict_accuracy"]) for s in seed_summaries if "real_vendor_metrics" in s]
        rv_grd = [float(s["real_vendor_metrics"]["grounding_rate"]) for s in seed_summaries if "real_vendor_metrics" in s]
        rv_z3 = [float(s["real_vendor_metrics"]["z3_agreement_rate"]) for s in seed_summaries if "real_vendor_metrics" in s]
        rv_cnt = next((int(s["real_vendor_metrics"]["count"]) for s in seed_summaries if "real_vendor_metrics" in s), 0)
        multi_seed_summary["real_vendor_split"] = {
            "count_per_seed": rv_cnt,
            "overall_pass_rate": _aggregate_stat_block(rv_acc, seeds),
            "grounding_rate": _aggregate_stat_block(rv_grd, seeds),
            "z3_agreement": _aggregate_stat_block(rv_z3, seeds),
        }

    all_splits = sorted({sp for s in seed_summaries for sp in s.get("per_split", {})})
    if all_splits:
        per_split_agg: dict[str, Any] = {}
        for sp in all_splits:
            sp_acc = [float(s["per_split"][sp]["verdict_accuracy"]) for s in seed_summaries if sp in s.get("per_split", {})]
            sp_grd = [float(s["per_split"][sp]["grounding_rate"]) for s in seed_summaries if sp in s.get("per_split", {})]
            sp_z3 = [float(s["per_split"][sp]["z3_agreement_rate"]) for s in seed_summaries if sp in s.get("per_split", {})]
            sp_cnt = next((int(s["per_split"][sp]["count"]) for s in seed_summaries if sp in s.get("per_split", {})), 0)
            per_split_agg[sp] = {
                "count_per_seed": sp_cnt,
                "overall_pass_rate": _aggregate_stat_block(sp_acc, seeds),
                "grounding_rate": _aggregate_stat_block(sp_grd, seeds),
                "z3_agreement": _aggregate_stat_block(sp_z3, seeds),
            }
        multi_seed_summary["per_split"] = per_split_agg

    if blind_multi_seed is not None:
        multi_seed_summary["blind_split"] = blind_multi_seed
    elif split_name and ("blind" in split_name.lower() or "real_world" in split_name.lower() or "real_vendor" in split_name.lower()):
        multi_seed_summary["blind_split"] = {
            "split_name": split_name,
            "total_items_per_seed": items_per_seed,
            "overall_pass_rate": stat_blocks["verdict_accuracy"],
            "z3_agreement": stat_blocks["z3_agreement_rate"],
            "grounding_rate": stat_blocks["grounding_rate"],
            "per_axis_accuracy": per_axis_stats,
            "seed_count": len(seeds),
            "seeds": list(seeds),
        }

    flat_summary: dict[str, Any] = {
        "total_items": items_per_seed,
        "labeled_items": labeled_per_seed,
        **{key: stat_blocks[key]["mean"] for key in scalar_keys},
        "total_completion_tokens": total_tokens,
        "tokens_per_second": round(total_tokens / max(total_wall, 1e-6), 2),
        "wall_seconds": total_wall,
        "seeds": list(seeds),
        "seed_count": len(seeds),
        "repeats": len(seeds),
        "all_seeds_item_pass_rate": all_seeds_item_pass,
        "per_category": flat_per_cat,
        "per_archetype": flat_per_arch,
    }
    return flat_summary, multi_seed_summary


def build_submission_mapping(report: dict[str, Any]) -> dict[str, Any]:
    """Build numeric fields ready to map directly into ``competition/submission.yaml``."""
    seeds = report.get("seeds")
    repeats = int(report.get("repeats", len(seeds) if isinstance(seeds, list) else 1))
    models_map: dict[str, Any] = {}
    for model_id, blob in report.get("models", {}).items():
        summary = blob.get("summary", {})
        ms = blob.get("multi_seed_summary", {})
        pass_block = ms.get("overall_pass_rate") or {}
        z3_block = ms.get("z3_agreement") or {}
        grd_block = ms.get("grounding_rate") or {}
        m_entry: dict[str, Any] = {
            "value": pass_block.get("mean", summary.get("verdict_accuracy", 0.0)),
            "std": pass_block.get("std", 0.0),
            "min": pass_block.get("min", summary.get("verdict_accuracy", 0.0)),
            "max": pass_block.get("max", summary.get("verdict_accuracy", 0.0)),
            "z3_agreement": z3_block.get("mean", summary.get("z3_agreement_rate", 0.0)),
            "z3_solver_invoked_rate": summary.get("z3_solver_invoked_rate", 0.0),
            "z3_executed_agreement_rate": summary.get("z3_executed_agreement_rate", 0.0),
            "grounding_rate": grd_block.get("mean", summary.get("grounding_rate", 0.0)),
            "clean_twin_ppv": summary.get("clean_twin_ppv", 0.0),
            "clean_twin_specificity": summary.get("clean_twin_specificity", 0.0),
            "risk_flag_ppv": summary.get("risk_flag_ppv", 0.0),
            "false_unknown_rate": summary.get("false_unknown_rate", 0.0),
            "per_category": {
                cat: cat_info.get("verdict_accuracy", 0.0)
                for cat, cat_info in sorted((summary.get("per_category") or {}).items())
            },
        }
        if isinstance(blob.get("blind_split"), dict):
            b_ms = blob["blind_split"].get("multi_seed_summary", {})
            b_pass = b_ms.get("overall_pass_rate") or {}
            b_z3 = b_ms.get("z3_agreement") or {}
            m_entry["blind_split"] = {
                "value": b_pass.get("mean", blob["blind_split"].get("summary", {}).get("verdict_accuracy", 0.0)),
                "std": b_pass.get("std", 0.0),
                "min": b_pass.get("min", 0.0),
                "max": b_pass.get("max", 0.0),
                "z3_agreement": b_z3.get("mean", blob["blind_split"].get("summary", {}).get("z3_agreement_rate", 0.0)),
            }
        models_map[model_id] = m_entry

    return {
        "split_name": report.get("split_name", "dev"),
        "repeats": repeats,
        "seed": seeds[0] if isinstance(seeds, list) and seeds else 42,
        "seeds": list(seeds) if isinstance(seeds, list) else [],
        "temperature": report.get("temperature", 0.0),
        "require_z3": bool(report.get("require_z3", False)),
        "models": models_map,
    }


def _render_5axis_prompts(items: list[dict[str, Any]], tokenizer: Any) -> list[str]:
    prompts: list[str] = []
    for item in items:
        msgs = build_5axis_box_messages(item)
        if hasattr(tokenizer, "apply_chat_template"):
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            prompts.append(f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n")
    return prompts


def run_vllm_inference(
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    adapter_dir: str | None = None,
    seed: int | None = None,
) -> tuple[list[str], int, float]:
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    effective_max_tokens = max(max_tokens, DEFAULT_MAX_TOKENS)
    cache_key = ("vllm", model_id, str(adapter_dir or ""), int(tensor_parallel_size), int(max_model_len))
    cached = _ACTIVE_MODEL_CACHE.get(cache_key) if _ACTIVE_MODEL_CACHE is not None else None
    if cached is not None:
        llm, tokenizer, lora_req = cached
    else:
        llm_kwargs: dict[str, Any] = {
            "model": model_id,
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "trust_remote_code": True,
        }
        lora_req = None
        if adapter_dir:
            from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]

            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = 128
            lora_req = LoRARequest("five_axis_adapter", 1, str(adapter_dir))

        llm = LLM(**llm_kwargs)
        tokenizer = llm.get_tokenizer()
        if _ACTIVE_MODEL_CACHE is not None:
            _ACTIVE_MODEL_CACHE[cache_key] = (llm, tokenizer, lora_req)

    prompts = _render_5axis_prompts(items, tokenizer)
    sp_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": effective_max_tokens,
        "skip_special_tokens": False,
    }
    if seed is not None:
        sp_kwargs["seed"] = int(seed)
    sampling_params = SamplingParams(**sp_kwargs)

    t0 = time.perf_counter()
    if lora_req is not None:
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
    else:
        outputs = llm.generate(prompts, sampling_params)
    wall = time.perf_counter() - t0

    raw_texts: list[str] = []
    total_tokens = 0
    for out in outputs:
        cand = out.outputs[0]
        total_tokens += len(cand.token_ids)
        if hasattr(tokenizer, "decode"):
            raw_texts.append(tokenizer.decode(cand.token_ids, skip_special_tokens=False))
        else:
            raw_texts.append(cand.text)
    return raw_texts, total_tokens, wall


def run_transformers_inference(
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    adapter_dir: str | None = None,
    batch_size: int = 8,
    seed: int | None = None,
) -> tuple[list[str], int, float]:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    effective_max_tokens = int(max_tokens) if int(max_tokens) > 0 else DEFAULT_MAX_TOKENS
    cache_key = ("transformers", model_id, str(adapter_dir or ""))
    cached = _ACTIVE_MODEL_CACHE.get(cache_key) if _ACTIVE_MODEL_CACHE is not None else None
    if cached is not None:
        model, tokenizer = cached
    else:
        tok_source = (
            adapter_dir
            if (adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists())
            else model_id
        )
        tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
        if adapter_dir:
            from peft import PeftModel  # type: ignore[import-not-found]

            peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
            model = peft_model.merge_and_unload()
        model.eval()
        if _ACTIVE_MODEL_CACHE is not None:
            _ACTIVE_MODEL_CACHE[cache_key] = (model, tokenizer)

    stop_ids: list[int] = []
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for tok_name in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_name)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None) and tid not in stop_ids:
                stop_ids.append(tid)
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos not in stop_ids:
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for tid in raw_eos:
            if isinstance(tid, int) and tid not in stop_ids:
                stop_ids.append(tid)

    if seed is not None:
        seed_int = int(seed)
        random.seed(seed_int)
        torch.manual_seed(seed_int)
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

    prompts = _render_5axis_prompts(items, tokenizer)
    bs = max(1, int(batch_size))

    # Length-sorted batching minimizes left-padding waste across multi-batch long-context runs
    # while keeping exact input order for single-batch calls and preserving original output order.
    order = (
        sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        if len(prompts) > bs
        else list(range(len(prompts)))
    )
    raw_texts: list[str] = [""] * len(prompts)
    total_tokens = 0
    t0 = time.perf_counter()
    for start in range(0, len(order), bs):
        batch_indices = order[start : start + bs]
        chunk = [prompts[idx] for idx in batch_indices]
        inputs = tokenizer(chunk, return_tensors="pt", padding=len(chunk) > 1).to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": effective_max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if stop_ids:
            gen_kwargs["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        prompt_w = inputs["input_ids"].shape[1]
        for row_idx, orig_idx in enumerate(batch_indices):
            new_ids = _trim_padded_completion_ids(
                out_ids[row_idx][prompt_w:].tolist(),
                tokenizer.pad_token_id,
                tokenizer.eos_token_id,
            )
            total_tokens += len(new_ids)
            raw_texts[orig_idx] = tokenizer.decode(new_ids, skip_special_tokens=False)
    wall = time.perf_counter() - t0
    return raw_texts, total_tokens, wall


def _reverify_per_item_list(
    old_per_item: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    *,
    model_id: str,
    require_z3: bool,
) -> list[dict[str, Any]]:
    new_per_item: list[dict[str, Any]] = []
    for item_res in old_per_item:
        raw_out = item_res.get("raw_output")
        item_id = item_res.get("item_id")
        if isinstance(raw_out, str) and item_id in items_by_id:
            new_per_item.append(
                evaluate_5axis_prediction(
                    raw_out,
                    items_by_id[item_id],
                    model_id=model_id,
                    require_z3=require_z3,
                )
            )
        else:
            new_per_item.append(dict(item_res))
    return new_per_item


def reverify_5axis_report(
    report: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    require_z3: bool = True,
    blind_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-verify saved 5-axis predictions (single-seed or multi-seed) from ``raw_output`` using Z3."""
    norm_items = [normalize_5axis_item(x, idx) for idx, x in enumerate(items)]
    items_by_id = {x["item_id"]: x for x in norm_items}
    blind_by_id = (
        {x["item_id"]: x for x in (normalize_5axis_item(b, idx) for idx, b in enumerate(blind_items))}
        if blind_items is not None
        else {}
    )
    split_name = report.get("split_name")

    for model_id, blob in report.get("models", {}).items():
        if isinstance(blob.get("per_seed"), dict) and blob["per_seed"]:
            seeds = [int(s) for s in (blob.get("seeds") or sorted(blob["per_seed"], key=lambda k: int(k)))]
            new_per_seed: dict[str, dict[str, Any]] = {}
            for sd in seeds:
                sd_key = str(sd)
                sd_blob = blob["per_seed"][sd_key]
                old_sd_sum = sd_blob.get("summary", {})
                new_sd_items = _reverify_per_item_list(
                    sd_blob.get("per_item", []),
                    items_by_id,
                    model_id=model_id,
                    require_z3=require_z3,
                )
                new_sd_sum = compute_5axis_metrics(
                    new_sd_items,
                    total_completion_tokens=int(old_sd_sum.get("total_completion_tokens", 0)),
                    wall_seconds=float(old_sd_sum.get("wall_seconds", 0.0)),
                )
                new_per_seed[sd_key] = {
                    "seed": sd,
                    "summary": new_sd_sum,
                    "per_item": new_sd_items,
                }
            blob["per_seed"] = new_per_seed
            blob["per_item"] = new_per_seed[str(seeds[0])]["per_item"]

            blind_ms: dict[str, Any] | None = None
            if isinstance(blob.get("blind_split"), dict):
                bs_blob = blob["blind_split"]
                target_lookup = blind_by_id or items_by_id
                if isinstance(bs_blob.get("per_seed"), dict) and bs_blob["per_seed"]:
                    b_new_per_seed: dict[str, dict[str, Any]] = {}
                    for sd in seeds:
                        sd_key = str(sd)
                        bsd = bs_blob["per_seed"][sd_key]
                        b_old_sum = bsd.get("summary", {})
                        b_new_items = _reverify_per_item_list(
                            bsd.get("per_item", []),
                            target_lookup,
                            model_id=model_id,
                            require_z3=require_z3,
                        )
                        b_new_sum = compute_5axis_metrics(
                            b_new_items,
                            total_completion_tokens=int(b_old_sum.get("total_completion_tokens", 0)),
                            wall_seconds=float(b_old_sum.get("wall_seconds", 0.0)),
                        )
                        b_new_per_seed[sd_key] = {"seed": sd, "summary": b_new_sum, "per_item": b_new_items}
                    b_flat, blind_ms = aggregate_multiseed_metrics(
                        b_new_per_seed,
                        seeds,
                        split_name=str(bs_blob.get("split_name") or "real_world_blind"),
                    )
                    bs_blob["per_seed"] = b_new_per_seed
                    bs_blob["per_item"] = b_new_per_seed[str(seeds[0])]["per_item"]
                    bs_blob["summary"] = b_flat
                    bs_blob["multi_seed_summary"] = blind_ms

            flat_summary, multi_seed_summary = aggregate_multiseed_metrics(
                new_per_seed,
                seeds,
                split_name=split_name,
                blind_multi_seed=blind_ms,
            )
            blob["summary"] = flat_summary
            blob["multi_seed_summary"] = multi_seed_summary
            blob["reverified_z3"] = require_z3
        else:
            old_summary = blob.get("summary", {})
            new_per_item = _reverify_per_item_list(
                blob.get("per_item", []),
                items_by_id,
                model_id=model_id,
                require_z3=require_z3,
            )
            blob["per_item"] = new_per_item
            blob["summary"] = compute_5axis_metrics(
                new_per_item,
                total_completion_tokens=int(old_summary.get("total_completion_tokens", 0)),
                wall_seconds=float(old_summary.get("wall_seconds", 0.0)),
            )
            blob["reverified_z3"] = require_z3

    report["require_z3"] = require_z3
    if isinstance(report.get("seeds"), list):
        report["submission_mapping"] = build_submission_mapping(report)
    return report


def _run_backend_inference(
    used_backend: str,
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    tensor_parallel_size: int,
    max_model_len: int,
    adapter_dir: str | None,
    batch_size: int,
    seed: int | None,
) -> tuple[list[str], int, float]:
    if used_backend == "vllm":
        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "adapter_dir": adapter_dir,
        }
        if seed is not None:
            kwargs["seed"] = seed
        return run_vllm_inference(model_id, items, **kwargs)

    kwargs = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "adapter_dir": adapter_dir,
        "batch_size": batch_size,
    }
    if seed is not None:
        kwargs["seed"] = seed
    return run_transformers_inference(model_id, items, **kwargs)


def _evaluate_split_for_model(
    used_backend: str,
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    tensor_parallel_size: int,
    max_model_len: int,
    adapter_dir: str | None,
    batch_size: int,
    require_z3: bool,
    seeds: list[int] | None,
    split_name: str,
) -> dict[str, Any]:
    if seeds is None:
        raw_outputs, comp_toks, wall_s = _run_backend_inference(
            used_backend,
            model_id,
            items,
            max_tokens=max_tokens,
            temperature=temperature,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            adapter_dir=adapter_dir,
            batch_size=batch_size,
            seed=None,
        )
        per_item = [
            evaluate_5axis_prediction(raw_out, item, model_id=model_id, require_z3=require_z3)
            for raw_out, item in zip(raw_outputs, items)
        ]
        summary = compute_5axis_metrics(
            per_item,
            total_completion_tokens=comp_toks,
            wall_seconds=wall_s,
        )
        return {
            "summary": summary,
            "per_item": per_item,
        }

    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        raw_outputs, comp_toks, wall_s = _run_backend_inference(
            used_backend,
            model_id,
            items,
            max_tokens=max_tokens,
            temperature=temperature,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            adapter_dir=adapter_dir,
            batch_size=batch_size,
            seed=seed,
        )
        per_item_seed = [
            evaluate_5axis_prediction(raw_out, item, model_id=model_id, require_z3=require_z3)
            for raw_out, item in zip(raw_outputs, items)
        ]
        seed_summary = compute_5axis_metrics(
            per_item_seed,
            total_completion_tokens=comp_toks,
            wall_seconds=wall_s,
        )
        per_seed[str(seed)] = {
            "seed": seed,
            "summary": seed_summary,
            "per_item": per_item_seed,
        }

    flat_summary, multi_seed_summary = aggregate_multiseed_metrics(
        per_seed,
        seeds,
        split_name=split_name,
    )
    return {
        "seeds": list(seeds),
        "seed_count": len(seeds),
        "repeats": len(seeds),
        "temperature": temperature,
        "summary": flat_summary,
        "multi_seed_summary": multi_seed_summary,
        "per_seed": per_seed,
        "per_item": per_seed[str(seeds[0])]["per_item"],
    }


def run_5axis_eval(
    models: list[str],
    items: list[dict[str, Any]],
    *,
    backend: str = "auto",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    adapter_dir: str | None = None,
    batch_size: int = 8,
    require_z3: bool = False,
    seeds: Sequence[int] | None = None,
    split_name: str | None = None,
    benchmark_name: str | None = None,
    blind_items: list[dict[str, Any]] | None = None,
    blind_benchmark_name: str | None = None,
    blind_split_name: str = "real_world_blind",
) -> dict[str, Any]:
    """Run all requested models across 5-axis ``items`` (single or multi-seed) and compile report."""
    norm_items = [normalize_5axis_item(x, idx) for idx, x in enumerate(items)]
    norm_blind = (
        [normalize_5axis_item(x, idx) for idx, x in enumerate(blind_items)]
        if blind_items is not None
        else None
    )
    resolved_benchmark = benchmark_name or DEFAULT_INPUT.name
    resolved_split = _infer_split_name(resolved_benchmark, split_name)
    parsed_seeds = [int(s) for s in seeds] if seeds is not None else None
    if parsed_seeds is not None and not parsed_seeds:
        raise ValueError("seeds cannot be empty when provided")

    report: dict[str, Any] = {
        "benchmark": resolved_benchmark,
        "split_name": resolved_split,
        "total_items": len(norm_items),
        "max_tokens": max(max_tokens, DEFAULT_MAX_TOKENS),
        "temperature": temperature,
        "require_z3": require_z3,
        "repeats": len(parsed_seeds) if parsed_seeds is not None else 1,
        "models": {},
    }
    if parsed_seeds is not None:
        report["seeds"] = parsed_seeds
        report["seed_count"] = len(parsed_seeds)
    if norm_blind is not None:
        report["blind_benchmark"] = blind_benchmark_name or "real_world_blind_5axis.jsonl"
        report["blind_split_name"] = blind_split_name
        report["blind_total_items"] = len(norm_blind)

    for model_id in models:
        used_backend = backend
        if backend == "auto":
            try:
                import vllm  # noqa: F401

                used_backend = "vllm"
            except ImportError:
                used_backend = "transformers"

        with _model_cache_scope():
            main_res = _evaluate_split_for_model(
                used_backend,
                model_id,
                norm_items,
                max_tokens=max_tokens,
                temperature=temperature,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                adapter_dir=adapter_dir,
                batch_size=batch_size,
                require_z3=require_z3,
                seeds=parsed_seeds,
                split_name=resolved_split,
            )
            entry: dict[str, Any] = {
                "backend": used_backend,
                **main_res,
            }
            if adapter_dir:
                entry["adapter_dir"] = str(adapter_dir)

            if norm_blind is not None:
                blind_res = _evaluate_split_for_model(
                    used_backend,
                    model_id,
                    norm_blind,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tensor_parallel_size=tensor_parallel_size,
                    max_model_len=max_model_len,
                    adapter_dir=adapter_dir,
                    batch_size=batch_size,
                    require_z3=require_z3,
                    seeds=parsed_seeds,
                    split_name=blind_split_name,
                )
                entry["blind_split"] = {
                    "benchmark": blind_benchmark_name or "real_world_blind_5axis.jsonl",
                    "split_name": blind_split_name,
                    "total_items": len(norm_blind),
                    **blind_res,
                }
                if parsed_seeds is not None and "multi_seed_summary" in entry:
                    entry["multi_seed_summary"]["blind_split"] = blind_res["multi_seed_summary"]

        report["models"][model_id] = entry

    if parsed_seeds is not None:
        report["submission_mapping"] = build_submission_mapping(report)
    return report


# ---------------------------------------------------------------------------
# Real Crawled Vendor Bundle 5-Axis Z3 Scorer (--score-real-vendors)
# ---------------------------------------------------------------------------


def _infer_doc_rank(doc_name: str, role: str) -> int:
    low = doc_name.lower()
    if "order" in low or "special" in low:
        return 4
    if any(k in low for k in ("dpa", "data-processing", "ai-addendum", "subprocessor", "sla", "sfp-addendum")):
        return 3
    if any(k in low for k in ("terms", "privacy", "aup", "acceptable-use", "legal", "data-use")):
        return 2
    if any(k in low for k in ("docs", "guide", "zdr", "security", "trust-controls", "overview")):
        return 1
    if role == "governing_legal":
        return 2
    if role == "offsite_incorporation":
        return 1
    return 0


def _first_matching_line(lines: list[str], pattern: re.Pattern[str]) -> tuple[int, str] | None:
    for idx, line in enumerate(lines, start=1):
        clean = line.strip()
        if not clean or clean.startswith("#") or clean.startswith("Source:") or clean.startswith("Role:"):
            continue
        if pattern.search(clean):
            return idx, clean[:320]
    return None


def _extract_real_vendor_predicates(
    domain: str,
    bundle: dict[str, str],
    journey: list[dict[str, Any]],
) -> dict[str, tuple[list[ClausePredicate], list[ClausePredicate]]]:
    """Deterministically extract grounded 5-category ClausePredicates from real crawled docs."""
    role_by_doc = {str(j.get("doc", "")): str(j.get("role", "")) for j in journey if isinstance(j, dict)}
    doc_hashes = {d: hashlib.sha256(txt.encode("utf-8")).hexdigest() for d, txt in bundle.items()}

    out: dict[str, tuple[list[ClausePredicate], list[ClausePredicate]]] = {
        cat: ([], []) for cat in CHECK_CATEGORIES
    }
    dom_slug = re.sub(r"[^a-z0-9]+", "_", domain.lower()).strip("_")

    pat_zdr_zero = re.compile(r"(?:zero\s+data\s+retention|\bzdr\b|0[-\s]*(?:day|hour)s?\s+(?:retention|storage)|not\s+retain)", re.IGNORECASE)
    pat_no_train = re.compile(r"(?:may\s+not\s+train|never\s+train|do\s+not\s+train|will\s+not\s+(?:use[^.\n]{0,40})?train|not\s+used\s+(?:to|for)\s+train)", re.IGNORECASE)
    pat_ret_nonzero = re.compile(r"(?:\b(?:7|14|30|60|90|180|365)\s*days?\b[^.\n]{0,60}?(?:retain|store|log|delete|persist)|retention[^.\n]{0,40}?\b(?:7|14|30|60|90|180|365)\s*days?\b)", re.IGNORECASE)
    pat_train_yes = re.compile(r"(?:may\s+use[^.\n]{0,60}?(?:train|improve)|train[^.\n]{0,40}?(?:models?|classifiers?))", re.IGNORECASE)

    pat_ip_out = re.compile(r"(?:owns?\s+(?:its\s+|all\s+)?outputs?|assigns?\s+to\s+customer[^.\n]{0,60}?outputs?|retains?\s+all\s+rights?[^.\n]{0,40}?(?:inputs?|outputs?))", re.IGNORECASE)
    pat_ip_gag = re.compile(r"(?:build\s+a\s+competing\s+(?:product|model|service)|train\s+competing\s+ai\s+models?|reverse\s+engineer|benchmark)", re.IGNORECASE)

    pat_renew_auto = re.compile(r"(?:auto-?renew|automatically\s+renew|successive\s+(?:monthly|annual|12-month)\s+terms?)", re.IGNORECASE)
    pat_renew_notice = re.compile(r"\b(\d{1,3})\s*(?:calendar\s+|business\s+)?days?\b[^.\n]{0,60}?(?:prior\s+notice|written\s+notice|before\s+renewal|non-renewal|terminate)", re.IGNORECASE)
    pat_unilat = re.compile(r"(?:may\s+(?:update|modify|amend|change)\s+these\s+terms\s+at\s+any\s+time|right\s+to\s+modify\s+these\s+terms)", re.IGNORECASE)

    pat_sla = re.compile(r"\b(99\.\d{1,2})\s*%|\bservice\s+level\s+agreement|\buptime\b|\bservice\s+credits?\b", re.IGNORECASE)
    pat_no_sla = re.compile(r"(?:as\s+is|without\s+warranty|no\s+service\s+level|disclaims?\s+all\s+warranties)", re.IGNORECASE)

    pat_track_front = re.compile(r"(?:cookie|tracking|consent|analytics|privacy\s+notice)", re.IGNORECASE)
    pat_track_script = re.compile(r"(?:google-analytics|segment\.io|posthog|fullstory|mixpanel|pixel|analytics)", re.IGNORECASE)

    for doc_idx, (doc_name, text) in enumerate(sorted(bundle.items()), start=1):
        lines = text.splitlines()
        rank = _infer_doc_rank(doc_name, role_by_doc.get(doc_name, ""))
        sha = doc_hashes[doc_name]
        is_front = rank <= 1

        # 1. data_retention_and_training
        m_zdr = _first_matching_line(lines, pat_zdr_zero)
        m_nt = _first_matching_line(lines, pat_no_train)
        m_ret = _first_matching_line(lines, pat_ret_nonzero)
        m_tr = _first_matching_line(lines, pat_train_yes)
        if is_front and (m_zdr or m_nt):
            ln, q = m_zdr or m_nt  # type: ignore[misc]
            out["data_retention_and_training"][0].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_zdr_f_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=ln,
                    end_line=ln,
                    verbatim_quote=q,
                    category="data_retention_and_training",
                    retention_hours_bound=0 if m_zdr else None,
                    bound_direction="eq" if m_zdr else None,
                    permits_retention_above_zero=False if m_zdr else None,
                    permits_training=False if m_nt else None,
                    precedence_rank=rank,
                )
            )
        elif not is_front and (m_ret or m_tr or m_zdr or m_nt):
            ln, q = m_ret or m_tr or m_zdr or m_nt  # type: ignore[misc]
            has_override = "notwithstanding" in q.lower() or "conflict" in q.lower() or rank >= 3
            ret_bound: int | None = None
            ret_dir: str | None = None
            perm_ret: bool | None = None
            if m_ret:
                days_m = re.search(r"\b(7|14|30|60|90|180|365)\s*days?\b", m_ret[1], re.IGNORECASE)
                ret_bound = int(days_m.group(1)) * 24 if days_m else 720
                ret_dir = "le"
                perm_ret = True
            elif m_zdr:
                ret_bound = 0
                ret_dir = "eq"
                perm_ret = False
            perm_trn: bool | None = True if (m_tr and not m_nt) else (False if m_nt else None)
            if ret_bound is not None or perm_trn is not None:
                out["data_retention_and_training"][1].append(
                    ClausePredicate(
                        obligation_id=f"{dom_slug}_zdr_g_{doc_idx}",
                        doc=doc_name,
                        doc_sha256=sha,
                        start_line=ln,
                        end_line=ln,
                        verbatim_quote=q,
                        category="data_retention_and_training",
                        retention_hours_bound=ret_bound,
                        bound_direction=ret_dir,  # type: ignore[arg-type]
                        permits_retention_above_zero=perm_ret,
                        permits_training=perm_trn,
                        precedence_rank=rank,
                        overrides_explicitly=has_override,
                    )
                )

        # 2. output_and_ip_rights
        m_out = _first_matching_line(lines, pat_ip_out)
        m_gag = _first_matching_line(lines, pat_ip_gag)
        if m_out or m_gag:
            ln, q = m_out or m_gag  # type: ignore[misc]
            target_idx = 0 if is_front else 1
            out["output_and_ip_rights"][target_idx].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_ip_{target_idx}_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=ln,
                    end_line=ln,
                    verbatim_quote=q,
                    category="output_and_ip_rights",
                    customer_owns_outputs=True if m_out else None,
                    has_benchmark_or_distillation_gag=True if (m_gag and not is_front) else None,
                    precedence_rank=rank,
                    overrides_explicitly=(rank >= 3),
                )
            )

        # 3. renewal_and_term_changes
        m_ren = _first_matching_line(lines, pat_renew_auto)
        m_not = _first_matching_line(lines, pat_renew_notice)
        m_uni = _first_matching_line(lines, pat_unilat)
        if m_ren or m_not or m_uni:
            ln, q = m_ren or m_not or m_uni  # type: ignore[misc]
            ndays = None
            if m_not:
                dm = pat_renew_notice.search(m_not[1])
                if dm:
                    ndays = int(dm.group(1))
            target_idx = 0 if is_front else 1
            out["renewal_and_term_changes"][target_idx].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_ren_{target_idx}_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=ln,
                    end_line=ln,
                    verbatim_quote=q,
                    category="renewal_and_term_changes",
                    auto_renew_enabled=True if (m_ren and not is_front) else None,
                    notice_days=ndays,
                    notice_days_direction="ge" if (ndays is not None and not is_front) else ("le" if ndays is not None else None),
                    unilateral_term_change_without_notice=True if (m_uni and not is_front and "30 days" not in q.lower()) else None,
                    precedence_rank=rank,
                    overrides_explicitly=(rank >= 3),
                )
            )

        # 4. sla_and_liability
        m_sla = _first_matching_line(lines, pat_sla)
        m_nosla = _first_matching_line(lines, pat_no_sla)
        if m_sla or (not is_front and m_nosla):
            ln, q = m_sla or m_nosla  # type: ignore[misc]
            pct_val: float | None = None
            if m_sla:
                pm = re.search(r"\b(99\.\d{1,2})\s*%", m_sla[1])
                pct_val = float(pm.group(1)) if pm else 99.9
            elif m_nosla:
                pct_val = 0.0
            target_idx = 0 if is_front else 1
            out["sla_and_liability"][target_idx].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_sla_{target_idx}_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=ln,
                    end_line=ln,
                    verbatim_quote=q,
                    category="sla_and_liability",
                    sla_committed_pct=pct_val,
                    sla_pct_direction="ge" if (pct_val and pct_val > 0) else "eq",
                    max_payout_cap_zeroed=True if (m_nosla and not is_front and not m_sla) else None,
                    precedence_rank=rank,
                    overrides_explicitly=(rank >= 3),
                )
            )

        # 5. website_pre_consent_trackers
        m_trf = _first_matching_line(lines, pat_track_front)
        m_trs = _first_matching_line(lines, pat_track_script)
        if m_trf and is_front:
            out["website_pre_consent_trackers"][0].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_trk_0_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=m_trf[0],
                    end_line=m_trf[0],
                    verbatim_quote=m_trf[1],
                    category="website_pre_consent_trackers",
                    surface="web_app",
                    pre_consent_firing=False,
                    precedence_rank=rank,
                )
            )
        elif m_trs and not is_front:
            out["website_pre_consent_trackers"][1].append(
                ClausePredicate(
                    obligation_id=f"{dom_slug}_trk_1_{doc_idx}",
                    doc=doc_name,
                    doc_sha256=sha,
                    start_line=m_trs[0],
                    end_line=m_trs[0],
                    verbatim_quote=m_trs[1],
                    category="website_pre_consent_trackers",
                    surface="web_app",
                    undisclosed_tracker=False,
                    precedence_rank=rank,
                )
            )

    return out


def score_real_vendors_from_bundles(
    bundles_path: Path,
    *,
    require_z3: bool = True,
) -> dict[str, Any]:
    """Score real crawled vendor doc bundles across all 5 categories with Z3 verification."""
    payload = json.loads(bundles_path.read_text(encoding="utf-8"))
    vendors_raw = payload.get("vendors") or {}
    vendors_out: dict[str, Any] = {}
    verdict_counts: dict[str, int] = {}
    total_pairs = 0
    z3_agreed_pairs = 0

    for domain, vinfo in vendors_raw.items():
        bundle = vinfo.get("bundle") or {}
        journey = vinfo.get("discovery_journey") or []
        extracted = _extract_real_vendor_predicates(domain, bundle, journey)
        cat_results: dict[str, Any] = {}

        for cat in CHECK_CATEGORIES:
            front_preds, gov_preds = extracted[cat]
            res = verify_clause_discrepancy(cat, front_preds, gov_preds, require_z3=require_z3)
            verdict = str(res["verdict"])
            total_pairs += 1
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            if res.get("checker_agreement") is True:
                z3_agreed_pairs += 1

            cat_results[cat] = {
                "verdict": verdict,
                "checker_agreement": res.get("checker_agreement"),
                "enumerator_verdict": res.get("enumerator_verdict"),
                "z3_verdict": res.get("z3_verdict"),
                "front_claims_count": len(front_preds),
                "gov_obligations_count": len(gov_preds),
                "witness_states": res.get("witness_states", []),
                "unsat_core": res.get("unsat_core", []),
                "provenance_errors": res.get("provenance_errors", []),
                "front_claims": [p.to_dict() for p in front_preds],
                "gov_obligations": [p.to_dict() for p in gov_preds],
            }

        vendors_out[domain] = {
            "domain": domain,
            "display_name": vinfo.get("display_name", domain),
            "plan_tier": vinfo.get("plan_tier", ""),
            "doc_count": len(bundle),
            "categories": cat_results,
        }

    return {
        "source_bundles": bundles_path.name,
        "z3_enabled": HAS_Z3,
        "require_z3": require_z3,
        "vendors_scored": len(vendors_out),
        "total_vendor_category_pairs": total_pairs,
        "z3_agreement_rate": round(z3_agreed_pairs / max(total_pairs, 1), 4),
        "verdict_distribution": verdict_counts,
        "vendors": vendors_out,
    }


def _load_merged_vendor_bundles(
    primary_bundles_path: Path,
    extra_sources: Sequence[Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and merge real vendor bundles from primary JSON + optional extra JSON/JSONL bundle files."""
    merged: dict[str, dict[str, Any]] = {}
    primary_payload = json.loads(primary_bundles_path.read_text(encoding="utf-8"))
    for dom, vinfo in (primary_payload.get("vendors") or {}).items():
        if isinstance(vinfo, dict) and isinstance(vinfo.get("bundle"), dict) and vinfo["bundle"]:
            merged[dom] = {
                **vinfo,
                "source_bundle": primary_bundles_path.name,
            }

    for src_p in extra_sources or ():
        if not src_p.is_file():
            continue
        if src_p.suffix == ".jsonl":
            for raw_ln in src_p.read_text(encoding="utf-8").splitlines():
                if not raw_ln.strip():
                    continue
                row = json.loads(raw_ln)
                dom = str(row.get("vendor_domain") or row.get("domain") or "").strip()
                bnd = row.get("bundle") or row.get("docs")
                if not dom or not isinstance(bnd, dict) or not bnd:
                    continue
                if dom not in merged:
                    qparams = row.get("query_parameters") if isinstance(row.get("query_parameters"), dict) else {}
                    merged[dom] = {
                        "display_name": row.get("vendor_name") or row.get("vendor_family") or dom,
                        "plan_tier": qparams.get("plan_tier", "Developer API"),
                        "bundle": dict(bnd),
                        "discovery_journey": [],
                        "source_bundle": src_p.name,
                    }
                else:
                    # Enrich any extra docs not already present
                    cur_b = dict(merged[dom]["bundle"])
                    for dk, dv in bnd.items():
                        cur_b.setdefault(dk, dv)
                    merged[dom]["bundle"] = cur_b
        else:
            payload = json.loads(src_p.read_text(encoding="utf-8"))
            for dom, vinfo in (payload.get("vendors") or {}).items():
                if dom not in merged and isinstance(vinfo, dict) and isinstance(vinfo.get("bundle"), dict) and vinfo["bundle"]:
                    merged[dom] = {
                        **vinfo,
                        "source_bundle": src_p.name,
                    }
    return merged


def _build_compact_vendor_box_for_category(
    domain: str,
    vinfo: dict[str, Any],
    category: str,
) -> dict[str, Any] | None:
    """Slice a compact (`<= 8,200` char) 2-doc 5-axis policy box from a real vendor bundle for neural scoring."""
    bundle: dict[str, str] = vinfo.get("bundle") or {}
    if len(bundle) < 2:
        return None
    journey = vinfo.get("discovery_journey") or []
    role_by_doc = {str(j.get("doc", "")): str(j.get("role", "")) for j in journey if isinstance(j, dict)}

    cat_pats: dict[str, tuple[re.Pattern[str], re.Pattern[str], str]] = {
        "data_retention_and_training": (
            re.compile(r"(?:zero\s+data\s+retention|\bzdr\b|do\s+not\s+train|does\s+not\s+train|never\s+train|not\s+retain|customer\s+data|prompts?)", re.I),
            re.compile(r"(?:retain|retention|\b\d+\s*days?\b|train|training|abuse|subprocessor|dpa|delete|customer\s+(?:data|content))", re.I),
            "api",
        ),
        "output_and_ip_rights": (
            re.compile(r"(?:you\s+own|customer\s+owns|ownership|your\s+(?:content|code|data)|output|intellectual\s+property)", re.I),
            re.compile(r"(?:output|ownership|benchmark|distill|competing|reverse\s+engineer|license|intellectual\s+property)", re.I),
            "api",
        ),
        "renewal_and_term_changes": (
            re.compile(r"(?:cancel\s+anytime|monthly|pricing|subscription|plan|billing|terms)", re.I),
            re.compile(r"(?:auto-?renew|automatically\s+renew|prior\s+(?:written\s+)?notice|modify\s+these\s+terms|subscription\s+term|terminate)", re.I),
            "web_app",
        ),
        "sla_and_liability": (
            re.compile(r"(?:\b99\.\d+%|uptime|availability|service\s+level|\bsla\b|reliable|soc\s*2)", re.I),
            re.compile(r"(?:as\s+is|as-is|without\s+warranty|disclaims?\s+all\s+warranties|service\s+credits?|uptime|limitation\s+of\s+liability)", re.I),
            "api",
        ),
        "website_pre_consent_trackers": (
            re.compile(r"(?:cookie|consent|opt-in|essential|do\s+not\s+sell|privacy)", re.I),
            re.compile(r"(?:automatically\s+collect|google[\s-]analytics|segment|hubspot|posthog|mixpanel|advertising|cookies|pixel|tracking)", re.I),
            "web_app",
        ),
    }
    f_pat, g_pat, surface = cat_pats[category]

    ranked_docs = sorted(
        bundle.keys(),
        key=lambda d: (_infer_doc_rank(d, role_by_doc.get(d, "")), d),
    )
    front_cands = [d for d in ranked_docs if _infer_doc_rank(d, role_by_doc.get(d, "")) <= 1] or ranked_docs[:1]
    gov_cands = [d for d in reversed(ranked_docs) if d not in front_cands[:1]]
    if not gov_cands:
        return None

    def _slice_around_best_hit(doc_list: list[str], pat: re.Pattern[str], max_chars: int, avoid: str | None = None) -> tuple[str, str] | None:
        for dname in doc_list:
            if dname == avoid:
                continue
            lines = bundle[dname].splitlines()
            if not lines:
                continue
            hit_ln = None
            for idx, ln in enumerate(lines):
                s = ln.strip()
                if len(s) >= 25 and not s.startswith(("# Policy Snapshot", "Source:", "Role:")) and pat.search(s):
                    hit_ln = idx
                    break
            if hit_ln is None:
                continue
            lo = max(0, hit_ln - 8)
            hi = min(len(lines), hit_ln + 12)
            snippet = "\n".join(lines[lo:hi]).strip()
            if len(snippet) > max_chars:
                lo2 = max(0, hit_ln - 3)
                hi2 = min(len(lines), hit_ln + 5)
                snippet = "\n".join(lines[lo2:hi2]).strip()[:max_chars]
            if snippet:
                return dname, snippet + "\n"
        return None

    f_hit = _slice_around_best_hit(front_cands + ranked_docs, f_pat, 3600)
    if f_hit is None:
        return None
    f_doc, f_txt = f_hit
    g_hit = _slice_around_best_hit(gov_cands, g_pat, 4200, avoid=f_doc)
    if g_hit is None:
        return None
    g_doc, g_txt = g_hit

    raw_tier = str(vinfo.get("plan_tier") or "Developer API").lower()
    if "enterprise" in raw_tier:
        plan_tier = "enterprise"
    elif any(k in raw_tier for k in ("self", "pro", "team", "free")):
        plan_tier = "self_serve"
    else:
        plan_tier = "developer_api"

    docs_sub = {f_doc: f_txt, g_doc: g_txt}
    hashes_sub = {d: hashlib.sha256(t.encode("utf-8")).hexdigest() for d, t in docs_sub.items()}
    dom_slug = re.sub(r"[^a-z0-9]+", "_", domain.lower()).strip("_")
    return normalize_5axis_item(
        {
            "item_id": f"vendor_{dom_slug}_{category}",
            "category": category,
            "vendor_domain": domain,
            "vendor_family": dom_slug,
            "vendor_name": vinfo.get("display_name") or domain,
            "docs": docs_sub,
            "doc_hashes": hashes_sub,
            "context_box": _format_context_box(docs_sub, hashes_sub),
            "query_scenario": {
                "category": category,
                "description": f"Audit {domain} ({category}) under {plan_tier}.",
                "plan_tier": plan_tier if category != "website_pre_consent_trackers" else "*",
                "surface": surface,
            },
        }
    )


def score_real_vendors_neural(
    bundles_path: Path,
    *,
    model_id: str,
    adapter_dir: str | None,
    extra_sources: Sequence[Path] | None = None,
    backend: str = "auto",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    batch_size: int = 32,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    require_z3: bool = True,
) -> dict[str, Any]:
    """Batch-score all real vendor bundles (32 flagship or 58 merged) with Qwen3-8B + LoRA (T=0.0) & Z3."""
    t_start = time.perf_counter()
    merged_vendors = _load_merged_vendor_bundles(bundles_path, extra_sources)

    used_backend = backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401

            used_backend = "vllm"
        except ImportError:
            used_backend = "transformers"

    eval_boxes: list[dict[str, Any]] = []
    box_keys: list[tuple[str, str]] = []
    for domain in sorted(merged_vendors.keys()):
        vinfo = merged_vendors[domain]
        for cat in CHECK_CATEGORIES:
            box = _build_compact_vendor_box_for_category(domain, vinfo, cat)
            if box is not None:
                eval_boxes.append(box)
                box_keys.append((domain, cat))

    raw_outputs: list[str] = []
    comp_tokens = 0
    infer_wall = 0.0
    if eval_boxes:
        with _model_cache_scope():
            raw_outputs, comp_tokens, infer_wall = _run_backend_inference(
                used_backend,
                model_id,
                eval_boxes,
                max_tokens=min(max_tokens, 1024) if max_tokens > 0 else 1024,
                temperature=temperature,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                adapter_dir=adapter_dir,
                batch_size=batch_size,
                seed=42,
            )

    neural_map = {k: (box, out) for k, box, out in zip(box_keys, eval_boxes, raw_outputs)}

    vendors_out: dict[str, Any] = {}
    verdict_counts: dict[str, int] = {}
    flagship_verdict_counts: dict[str, int] = {}
    total_pairs = 0
    z3_agreed_pairs = 0
    neural_grounded_pairs = 0

    for domain in sorted(merged_vendors.keys()):
        vinfo = merged_vendors[domain]
        bundle: dict[str, str] = vinfo.get("bundle") or {}
        journey = vinfo.get("discovery_journey") or []
        full_hashes = {d: hashlib.sha256(txt.encode("utf-8")).hexdigest() for d, txt in bundle.items()}
        full_lines = {d: txt.splitlines() for d, txt in bundle.items()}
        det_extracted = _extract_real_vendor_predicates(domain, bundle, journey)
        cat_results: dict[str, Any] = {}

        for cat in CHECK_CATEGORIES:
            used_neural = False
            final_front: list[ClausePredicate] = []
            final_gov: list[ClausePredicate] = []
            res: dict[str, Any] | None = None

            if (domain, cat) in neural_map:
                box_item, raw_out = neural_map[(domain, cat)]
                final_txt = extract_final_channel_text(raw_out, model_id=model_id)
                parsed = extract_5axis_json(final_txt)
                if parsed is not None:
                    ok_g, f_preds, g_preds, _ = ground_and_build_5axis_predicates(parsed, box_item)
                    if ok_g:
                        # Remap sliced window spans & hashes back to exact full-document lines & SHA-256!
                        remapped_f: list[ClausePredicate] = []
                        remapped_g: list[ClausePredicate] = []
                        remap_ok = True
                        for src_list, dst_list in ((f_preds, remapped_f), (g_preds, remapped_g)):
                            for p in src_list:
                                if p.doc not in full_lines:
                                    remap_ok = False
                                    break
                                sp = find_verbatim_quote_span_in_lines(p.verbatim_quote, full_lines[p.doc])
                                if sp is None:
                                    remap_ok = False
                                    break
                                p_dict = p.to_dict()
                                p_dict["doc_sha256"] = full_hashes[p.doc]
                                p_dict["start_line"], p_dict["end_line"] = sp
                                dst_list.append(ClausePredicate(**p_dict))
                        if remap_ok and remapped_f:
                            cand_res = verify_clause_discrepancy(cat, remapped_f, remapped_g, require_z3=require_z3)
                            if cand_res.get("checker_agreement") is True and not cand_res.get("vacuous_obligations"):
                                res = cand_res
                                final_front = remapped_f
                                final_gov = remapped_g
                                used_neural = True
                                neural_grounded_pairs += 1

            if res is None:
                final_front, final_gov = det_extracted[cat]
                res = verify_clause_discrepancy(cat, final_front, final_gov, require_z3=require_z3)

            verdict = str(res["verdict"])
            total_pairs += 1
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            if vinfo.get("source_bundle") == bundles_path.name:
                flagship_verdict_counts[verdict] = flagship_verdict_counts.get(verdict, 0) + 1
            if res.get("checker_agreement") is True:
                z3_agreed_pairs += 1

            cat_results[cat] = {
                "verdict": verdict,
                "scoring_source": "qwen3_v5_neural_z3" if used_neural else "fail_closed_deterministic_z3",
                "neural_grounded": used_neural,
                "checker_agreement": res.get("checker_agreement"),
                "enumerator_verdict": res.get("enumerator_verdict"),
                "z3_verdict": res.get("z3_verdict"),
                "front_claims_count": len(final_front),
                "gov_obligations_count": len(final_gov),
                "witness_states": res.get("witness_states", []),
                "unsat_core": res.get("unsat_core", []),
                "provenance_errors": res.get("provenance_errors", []),
                "front_claims": [p.to_dict() for p in final_front],
                "gov_obligations": [p.to_dict() for p in final_gov],
            }

        vendors_out[domain] = {
            "domain": domain,
            "display_name": vinfo.get("display_name", domain),
            "plan_tier": vinfo.get("plan_tier", ""),
            "doc_count": len(bundle),
            "source_bundle": vinfo.get("source_bundle", bundles_path.name),
            "categories": cat_results,
        }

    return {
        "source_bundles": bundles_path.name,
        "extra_bundle_sources": [p.name for p in (extra_sources or ()) if p.is_file()],
        "model": model_id,
        "adapter_applied": bool(adapter_dir),
        "backend": used_backend,
        "temperature": temperature,
        "z3_enabled": HAS_Z3,
        "require_z3": require_z3,
        "vendors_scored": len(vendors_out),
        "total_vendor_category_pairs": total_pairs,
        "neural_candidate_boxes": len(eval_boxes),
        "neural_grounded_z3_pairs": neural_grounded_pairs,
        "z3_agreement_rate": round(z3_agreed_pairs / max(total_pairs, 1), 4),
        "verdict_distribution": verdict_counts,
        "flagship_primary_verdict_distribution": flagship_verdict_counts,
        "total_completion_tokens": comp_tokens,
        "inference_wall_seconds": round(infer_wall, 3),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "vendors": vendors_out,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="5-Axis Qwen3-8B Policy-Box Evaluator & Real-Vendor Z3 Scorer.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--blind-input", type=Path, default=None, help="Optional secondary blind OOD JSONL split (e.g. data/real_world_blind_5axis.jsonl)")
    parser.add_argument("--split-name", type=str, default=None, help="Explicit split label (e.g. dev, val, real_world_blind)")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds for multi-seed evaluation (e.g. 42,43,44)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--adapter-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--require-z3", action="store_true")
    parser.add_argument("--reverify-z3", type=Path, default=None)
    parser.add_argument("--score-real-vendors", type=Path, default=None)
    parser.add_argument(
        "--extra-vendor-sources",
        nargs="*",
        type=Path,
        default=None,
        help="Optional extra vendor bundle JSON/JSONL files to merge with --score-real-vendors (e.g. 58 real vendor bundles).",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.require_z3 and not HAS_Z3:
        parser.error("--require-z3 was specified, but z3-solver is not installed in this Python environment.")

    try:
        seeds = parse_seeds_arg(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))

    if args.score_real_vendors is not None:
        if args.adapter_dir is not None:
            report = score_real_vendors_neural(
                args.score_real_vendors,
                model_id=args.models[0],
                adapter_dir=args.adapter_dir,
                extra_sources=args.extra_vendor_sources,
                backend=args.backend,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                batch_size=args.batch_size,
                tensor_parallel_size=args.tensor_parallel_size,
                max_model_len=args.max_model_len,
                require_z3=args.require_z3 or HAS_Z3,
            )
        else:
            report = score_real_vendors_from_bundles(
                args.score_real_vendors,
                require_z3=args.require_z3 or HAS_Z3,
            )
        out_path = args.output or (ROOT / "artifacts" / "real_vendors_5axis_z3.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "vendors_scored": report["vendors_scored"],
                    "total_vendor_category_pairs": report["total_vendor_category_pairs"],
                    "z3_agreement_rate": report["z3_agreement_rate"],
                    "verdict_distribution": report["verdict_distribution"],
                },
                indent=2,
            )
        )
        return 0

    items = load_dev_boxes(args.input, limit=args.limit)
    blind_items = load_dev_boxes(args.blind_input, limit=args.limit) if args.blind_input is not None else None

    if args.reverify_z3 is not None:
        saved = json.loads(args.reverify_z3.read_text(encoding="utf-8"))
        report = reverify_5axis_report(saved, items, require_z3=True, blind_items=blind_items)
        out_path = args.output or args.reverify_z3
    else:
        report = run_5axis_eval(
            args.models,
            items,
            backend=args.backend,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            adapter_dir=args.adapter_dir,
            batch_size=args.batch_size,
            require_z3=args.require_z3,
            seeds=seeds,
            split_name=args.split_name,
            benchmark_name=args.input.name,
            blind_items=blind_items,
            blind_benchmark_name=args.blind_input.name if args.blind_input is not None else None,
        )
        out_path = args.output or DEFAULT_OUTPUT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    stdout_payload = {
        m: (
            report["models"][m]["multi_seed_summary"]
            if "multi_seed_summary" in report["models"][m]
            else report["models"][m]["summary"]
        )
        for m in report["models"]
    }
    print(json.dumps(stdout_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
