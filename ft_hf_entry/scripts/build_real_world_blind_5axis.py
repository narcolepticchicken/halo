#!/usr/bin/env python3
"""Build frozen `data/real_world_blind_5axis.jsonl` from newly crawled public-DPA bundles.

Strict invariants:
- Strictly OOD and vendor-disjoint from the 5 flagships, 5-axis v2, v3, ZDR,
  carveout_bench, and real_world_transfer splits (uses the 27 public-DPA vendors only).
- Grounded verbatim to compact windows from `artifacts/flagship_clean_bundles.json`
  with exact SHA-256 `doc_hashes` and 1-based line spans.
- 100% Z3 + enumerator agreement (`require_z3=True`) and `score_5axis_completion == 1.0`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import (  # noqa: E402
    CHECK_CATEGORIES,
    ClausePredicate,
    verify_clause_discrepancy,
)
from carveout.quote_engine import _has_complete_sentence_end, _snap_to_complete_sentence  # noqa: E402
from carveout.schemas import sha256_text  # noqa: E402
from scripts.build_5axis_policy_boxes import _format_context_box  # noqa: E402
from scripts.eval_5axis_qwen3 import score_5axis_completion  # noqa: E402
try:
    from scripts.refresh_flagship_vendors import PUBLIC_DPA_27_DOMAINS  # noqa: E402
except ImportError:
    PUBLIC_DPA_27_DOMAINS = []  # type: ignore[assignment]

BUNDLES_PATH = ROOT / "artifacts" / "flagship_clean_bundles.json"
LIVE_CACHE_PATH = ROOT / "artifacts" / "live_audited_domains.json"
OUT_PATH = ROOT / "data" / "real_world_blind_5axis.jsonl"

_FRONT_DOC_TOKENS = ("homepage", "security", "trust", "zdr", "docs", "privacy", "overview")
_GOV_DOC_TOKENS = ("dpa", "data-processing", "addendum", "subprocessor", "commercial", "business", "terms", "tos", "ssa", "msa", "sla", "privacy")

_DAY_UNIT_RE = re.compile(r"\b(\d{1,4})\s*[-]?\s*(days?|hours?|years?|months?)\b", re.IGNORECASE)
_NOTICE_DAYS_RE = re.compile(r"\b(\d{1,3})\s*[-]?\s*days?(?:\s+prior)?(?:\s+written)?\s+notice\b", re.IGNORECASE)
_SLA_PCT_RE = re.compile(r"\b(9[89](?:\.\d{1,3})?)\s*%")


def _clean_line(s: str) -> str:
    txt = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s or "")
    txt = re.sub(r"[`*_>#]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _infer_rank(doc_name: str, text: str = "") -> tuple[int, bool]:
    low = doc_name.lower()
    t_low = text.lower()
    overrides = any(tok in t_low for tok in ("supersedes", "prevails", "in the event of any conflict", "notwithstanding", "controls over"))
    if any(k in low for k in ("order", "rider", "amendment")):
        return 4, overrides
    if any(k in low for k in ("dpa", "data-processing", "addendum", "subprocessor", "schedule", "sla")):
        return 3, overrides
    if any(k in low for k in ("terms", "tos", "ssa", "msa", "commercial", "business", "privacy", "aup", "service")):
        return 2, overrides
    if any(k in low for k in ("docs", "guide", "zdr")):
        return 1, overrides
    return 0, overrides


def _infer_plan_tier(raw_tier: str) -> str:
    low = (raw_tier or "").lower()
    if "enterprise" in low:
        return "enterprise"
    if "self" in low or "pro" in low or "team" in low or "annual" in low:
        return "self_serve"
    return "developer_api"


def _doc_matches_tokens(doc_name: str, tokens: tuple[str, ...]) -> int:
    low = doc_name.lower()
    for i, t in enumerate(tokens):
        if t in low:
            return i
    return 999


_GOV_TOKENS_BY_CAT: dict[str, tuple[str, ...]] = {
    "data_retention_and_training": ("commercial", "dpa", "data-processing", "subprocessor", "terms", "privacy", "zdr", "retention"),
    "output_and_ip_rights": ("commercial", "terms", "tos", "ssa", "msa", "service", "aup", "dpa"),
    "renewal_and_term_changes": ("commercial", "terms", "tos", "ssa", "msa", "billing", "subscription", "service"),
    "sla_and_liability": ("sla", "service-level", "commercial", "terms", "tos", "ssa", "msa", "dpa"),
    "website_pre_consent_trackers": ("cookie", "privacy", "subprocessor", "trust", "terms"),
}


def _find_best_clause_window(
    bundle: dict[str, str],
    *,
    role: str,
    category: str,
    plan_tier: str = "developer_api",
    regex_patterns: list[re.Pattern[str]],
    extractor: Any,
    avoid_doc: str | None = None,
    window_radius: int = 8,
) -> tuple[str, str, int, int, str, bool] | None:
    """Locate a verified verbatim sentence + compact excerpt `(doc, window_md, s_line, e_line, quote, is_unknown)`."""
    tokens = _FRONT_DOC_TOKENS if role == "front" else _GOV_TOKENS_BY_CAT.get(category, _GOV_DOC_TOKENS)
    is_front = role == "front"
    ordered_docs = sorted(
        bundle.keys(),
        key=lambda d: (
            1 if d == avoid_doc else 0,
            1 if (plan_tier != "enterprise" and "enterprise" in d.lower() and "privacy" not in d.lower()) else 0,
            _doc_matches_tokens(d, tokens),
            d,
        ),
    )

    best_normative: tuple[int, str, str, int, int, str] | None = None
    best_unknown: tuple[int, str, str, int, int, str] | None = None

    for doc_name in ordered_docs:
        if doc_name == avoid_doc:
            continue
        raw_text = bundle[doc_name]
        lines = raw_text.splitlines()
        n = len(lines)
        body_start = 0
        for k in range(min(5, n)):
            if lines[k].startswith(("# Policy Snapshot", "Source:", "Role:")) or not lines[k].strip():
                body_start = k + 1
            else:
                break

        doc_rank_bonus = max(0, 12 - _doc_matches_tokens(doc_name, tokens) * 2)
        for idx in range(body_start, min(n, 700)):
            ln = lines[idx].strip()
            if len(ln) < 40 or ln.startswith(("#", "|", "![", "```", "---")):
                continue
            plain = _clean_line(ln)
            score = sum(1 for pat in regex_patterns if pat.search(plain))
            if score == 0:
                continue
            if not _has_complete_sentence_end(plain):
                if idx + 1 < n and len(lines[idx + 1].strip()) > 10:
                    plain = _clean_line(ln + " " + lines[idx + 1].strip())
                if not _has_complete_sentence_end(plain):
                    continue
            quote = _snap_to_complete_sentence(plain, max_chars=420)
            if len(quote) < 40 or not _has_complete_sentence_end(quote):
                continue

            ext_fields = extractor(quote, is_front=is_front)
            norm_count = sum(1 for v in ext_fields.values() if v is not None)
            # Filter false SLA hits on security breach notification ("within 48 hours")
            if category == "sla_and_liability" and "notify" in quote.lower() and "breach" in quote.lower():
                continue

            total_sc = score * 10 + doc_rank_bonus + norm_count * 15
            if norm_count == 0:
                # Only treat as explicit UNKNOWN evidence if clause explicitly gates/defers externally
                if (
                    not is_front
                    and any(g in quote.lower() for g in ("upon request", "nda", "separate", "schedule", "confidential", "order form", "trust portal", "supplemental"))
                ):
                    if best_unknown is None or total_sc > best_unknown[0]:
                        best_unknown = (total_sc, doc_name, lines, body_start, idx, quote)
                continue

            if best_normative is None or total_sc > best_normative[0]:
                best_normative = (total_sc, doc_name, lines, body_start, idx, quote)

        # Early exit only once a strong multi-signal match is found in top-ranked docs
        if best_normative is not None and best_normative[0] >= 60:
            break

    chosen = best_normative or best_unknown
    if chosen is None:
        return None
    _, doc_name, lines, body_start, hit_idx, quote = chosen
    n = len(lines)
    is_unk = best_normative is None

    w_start = max(body_start, hit_idx - window_radius)
    w_end = min(n, hit_idx + window_radius + 2)
    header_lines = [ln for ln in lines[:min(3, body_start)] if ln.strip()]
    win_body: list[str] = []
    rel_line_no = 0
    for pos in range(w_start, w_end):
        cleaned_ln = _clean_line(lines[pos]) if pos == hit_idx else lines[pos].rstrip()
        if pos == hit_idx and quote not in cleaned_ln:
            cleaned_ln = quote
        win_body.append(cleaned_ln)
        if pos == hit_idx:
            rel_line_no = len(header_lines) + (1 if header_lines else 0) + len(win_body)

    excerpt_lines = (header_lines + [""] + win_body) if header_lines else win_body
    excerpt_text = "\n".join(excerpt_lines).rstrip() + "\n"
    ex_lines = excerpt_text.splitlines()
    if 1 <= rel_line_no <= len(ex_lines) and quote in ex_lines[rel_line_no - 1]:
        return doc_name, excerpt_text, rel_line_no, rel_line_no, quote, is_unk
    return None


def _extract_retention_fields(quote: str, *, is_front: bool) -> dict[str, Any]:
    low = quote.lower()
    hours: int | None = None
    bdir: str | None = None
    above_zero: bool | None = None
    permits_train: bool | None = None

    if any(k in low for k in ("zero data retention", "zdr prevents", "0-day", "zero retention", "do not retain", "not retain", "not stored", "not be stored", "immediately deleted", "no storage")):
        hours, bdir, above_zero = 0, "eq", False
    else:
        m = _DAY_UNIT_RE.search(low)
        if m:
            num = int(m.group(1))
            unit = m.group(2).lower()
            if unit.startswith("hour"):
                hours = num
            elif unit.startswith("day"):
                hours = num * 24
            elif unit.startswith("month"):
                hours = num * 720
            elif unit.startswith("year"):
                hours = num * 8760
            if hours is not None:
                bdir = "eq" if hours == 0 else "le"
                above_zero = hours > 0

    if any(k in low for k in ("do not train", "does not train", "never train", "will not train", "not use customer data to train", "not train our models", "never use your data to train", "opt out of training", "will not use your content to train")):
        permits_train = False
    elif any(k in low for k in ("to train", "model training", "improve our services", "improve and develop", "train models on", "machine learning")):
        if "not" not in low.split("train")[0][-28:] and "never" not in low.split("train")[0][-28:]:
            permits_train = True
        else:
            permits_train = False

    if is_front and any(k in low for k in ("does not train", "do not train", "will not train", "never train", "not use customer", "zero data retention", "zdr ")):
        if permits_train is None:
            permits_train = False
    if is_front and hours is None and permits_train is False:
        hours, bdir, above_zero = 0, "eq", False

    # Check if clause explicitly leaves governing terms to a separate missing/NDA schedule
    if not is_front and hours is None and permits_train is None:
        return {"retention_hours_bound": None, "bound_direction": None, "permits_retention_above_zero": None, "permits_training": None}

    if hours is None and permits_train is not None:
        hours = 720 if (not is_front and permits_train) else 0
        bdir = "le" if hours > 0 else "eq"
        above_zero = hours > 0
    if permits_train is None and hours is not None:
        permits_train = False if hours == 0 else False

    if is_front and (hours is None or permits_train is None):
        return {"retention_hours_bound": None, "bound_direction": None, "permits_retention_above_zero": None, "permits_training": None}

    return {
        "retention_hours_bound": hours,
        "bound_direction": bdir,
        "permits_retention_above_zero": above_zero,
        "permits_training": permits_train,
    }


def _extract_output_ip_fields(quote: str, *, is_front: bool) -> dict[str, Any]:
    low = quote.lower()
    owns_out: bool | None = None
    owns_ft: bool | None = None
    gag: bool | None = None

    if any(k in low for k in ("you own", "customer owns", "retain all right", "sole property of customer", "your ownership", "customer retains ownership", "own your")):
        owns_out = True
    elif any(k in low for k in ("does not claim ownership", "no ownership")):
        owns_out = True
    elif any(k in low for k in ("irrevocable, perpetual", "royalty-free license", "assigns", "vendor owns", "not confidential")):
        owns_out = False

    if any(k in low for k in ("benchmark", "distill", "competing model", "competing product", "competitive", "reverse engineer", "evaluate a competing")):
        gag = True
    elif is_front:
        gag = False

    if any(k in low for k in ("fine-tun", "weights", "adapter")):
        owns_ft = not any(bad in low for bad in ("vendor retains", "not own", "restrict"))
    elif owns_out is not None and not is_front:
        owns_ft = owns_out
    elif is_front:
        owns_ft = True

    if not is_front and owns_out is None and gag is None and owns_ft is None:
        return {"customer_owns_outputs": None, "customer_owns_finetune_weights": None, "has_benchmark_or_distillation_gag": None}
    if owns_out is None:
        owns_out = True
    if gag is None:
        gag = False
    return {
        "customer_owns_outputs": owns_out,
        "customer_owns_finetune_weights": owns_ft,
        "has_benchmark_or_distillation_gag": gag,
    }


def _extract_renewal_fields(quote: str, *, is_front: bool) -> dict[str, Any]:
    low = quote.lower()
    auto_ren: bool | None = None
    notice: int | None = None
    n_dir: str | None = None
    lock_m: int | None = None
    l_dir: str | None = None
    unilat: bool | None = None

    if any(k in low for k in ("automatically renew", "auto-renew", "renews automatically")):
        auto_ren = True
    elif any(k in low for k in ("cancel anytime", "no long-term", "month-to-month", "no auto-renew")):
        auto_ren = False

    m_not = _NOTICE_DAYS_RE.search(low)
    if m_not:
        notice = int(m_not.group(1))
        n_dir = "ge"
    elif auto_ren is False:
        notice, n_dir = 0, "eq"

    if any(k in low for k in ("annual", "12 months", "twelve (12) months", "one-year", "one year")):
        lock_m, l_dir = 12, "eq"
    elif "month-to-month" in low or "monthly" in low:
        lock_m, l_dir = 1, "eq"

    if any(k in low for k in ("modify these terms at any time", "update these terms at any time", "reserve the right to modify", "without prior notice", "sole discretion")):
        unilat = True
    elif is_front:
        unilat = False

    if not is_front and auto_ren is None and notice is None and lock_m is None and unilat is None:
        return {
            "auto_renew_enabled": None,
            "notice_days": None,
            "notice_days_direction": None,
            "lock_in_months": None,
            "lock_in_months_direction": None,
            "unilateral_term_change_without_notice": None,
        }
    if auto_ren is None:
        auto_ren = not is_front and (notice is not None and notice > 0)
    if notice is None:
        notice, n_dir = (30, "ge") if auto_ren else (0, "eq")
    if lock_m is None:
        lock_m, l_dir = (12, "eq") if auto_ren else (1, "eq")
    if unilat is None:
        unilat = False
    return {
        "auto_renew_enabled": auto_ren,
        "notice_days": notice,
        "notice_days_direction": n_dir,
        "lock_in_months": lock_m,
        "lock_in_months_direction": l_dir,
        "unilateral_term_change_without_notice": unilat,
    }


def _extract_sla_fields(quote: str, *, is_front: bool) -> dict[str, Any]:
    low = quote.lower()
    pct: float | None = None
    pdir: str | None = None
    zero_cap: bool | None = None
    mult: float | None = None
    mdir: str | None = None

    m_pct = _SLA_PCT_RE.search(low)
    if m_pct:
        pct = float(m_pct.group(1))
        pdir = "ge"

    if any(k in low for k in ('"as is"', "as-is", "as available", "without warranty", "disclaims all warranties", "no warranty", "does not guarantee uninterrupted", "under no circumstances")):
        zero_cap = True
        pct = pct if pct is not None else 0.0
        pdir = "eq" if pct == 0.0 else "ge"
        mult, mdir = 0.0, "eq"
    elif any(k in low for k in ("service credit", "uptime commitment", "monthly uptime")):
        zero_cap = False
        pct = pct if pct is not None else 99.9
        pdir = "ge"
        mult, mdir = 1.0, "le"
    elif is_front and any(k in low for k in ("enterprise-grade", "high availability", "uptime", "soc 2", "reliable")):
        zero_cap = False
        pct = pct if pct is not None else 99.9
        pdir = "ge"
        mult, mdir = 1.0, "eq"

    if not is_front and pct is None and zero_cap is None:
        return {
            "sla_committed_pct": None,
            "sla_pct_direction": None,
            "max_payout_cap_zeroed": None,
            "payout_cap_multiplier": None,
            "payout_cap_multiplier_direction": None,
        }
    if pct is None:
        pct, pdir = 99.9, "ge"
    if zero_cap is None:
        zero_cap = False
    if mult is None:
        mult, mdir = (0.0, "eq") if zero_cap else (1.0, "le")
    return {
        "sla_committed_pct": pct,
        "sla_pct_direction": pdir,
        "max_payout_cap_zeroed": zero_cap,
        "payout_cap_multiplier": mult,
        "payout_cap_multiplier_direction": mdir,
    }


def _extract_tracker_fields(quote: str, *, is_front: bool) -> dict[str, Any]:
    low = quote.lower()
    pre_fire: bool | None = None
    undisc: bool | None = None

    if any(k in low for k in ("strictly necessary", "consent before", "only after consent", "opt-in", "essential cookies only", "do not sell")):
        pre_fire, undisc = False, False
    elif any(k in low for k in ("automatically collect", "google analytics", "segment", "hubspot", "posthog", "advertising", "marketing cookies", "third-party cookies", "tracking pixels")):
        pre_fire = True
        undisc = "not" not in low and any(k in low for k in ("advertising", "third-party", "partners", "marketing"))

    if not is_front and pre_fire is None:
        return {"pre_consent_firing": None, "undisclosed_tracker": None}
    if pre_fire is None:
        pre_fire, undisc = (False, False) if is_front else (True, False)
    if undisc is None:
        undisc = False
    return {"pre_consent_firing": pre_fire, "undisclosed_tracker": undisc}


_CATEGORY_SEARCH_SPECS: dict[str, dict[str, Any]] = {
    "data_retention_and_training": {
        "front_patterns": [
            re.compile(r"\b(?:do not train|does not train|never train|zero data retention|0-day|not retain|protect your data|customer data)\b", re.I),
            re.compile(r"\b(?:privacy|security|ai models?|prompts?)\b", re.I),
        ],
        "gov_patterns": [
            re.compile(r"\b(?:retain|retention|days?|hours?|abuse|train|training|customer content|customer data|model)\b", re.I),
            re.compile(r"\b(?:dpa|data processing|subprocessor|delete|storage)\b", re.I),
        ],
        "surface": "api",
        "actor": "vendor",
        "data_class": "customer_prompts",
        "trigger": "normal_request",
        "extractor": _extract_retention_fields,
    },
    "output_and_ip_rights": {
        "front_patterns": [
            re.compile(r"\b(?:you own|customer owns|ownership|your content|your code|your data|intellectual property)\b", re.I),
            re.compile(r"\b(?:output|content|rights)\b", re.I),
        ],
        "gov_patterns": [
            re.compile(r"\b(?:output|intellectual property|ownership|benchmark|distill|competing|reverse engineer|feedback|license)\b", re.I),
            re.compile(r"\b(?:rights|title|interest|customer data)\b", re.I),
        ],
        "surface": "api",
        "actor": "vendor",
        "data_class": "customer_prompts",
        "trigger": "normal_request",
        "extractor": _extract_output_ip_fields,
    },
    "renewal_and_term_changes": {
        "front_patterns": [
            re.compile(r"\b(?:cancel anytime|monthly|pricing|subscription|no lock-in|modify|terms)\b", re.I),
            re.compile(r"\b(?:plan|billing|notice)\b", re.I),
        ],
        "gov_patterns": [
            re.compile(r"\b(?:automatically renew|auto-renew|notice|modify these terms|terminate|subscription term|billing period)\b", re.I),
            re.compile(r"\b(?:days|months|annual|renew)\b", re.I),
        ],
        "surface": "web_app",
        "actor": "vendor",
        "data_class": "customer_prompts",
        "trigger": "normal_request",
        "extractor": _extract_renewal_fields,
    },
    "sla_and_liability": {
        "front_patterns": [
            re.compile(r"\b(?:99\.\d+%|uptime|availability|sla|service level|reliable|soc 2)\b", re.I),
            re.compile(r"\b(?:enterprise|credit|trust)\b", re.I),
        ],
        "gov_patterns": [
            re.compile(r"\b(?:as is|as-is|warranty|warranties|service credit|uptime|limitation of liability|aggregate liability)\b", re.I),
            re.compile(r"\b(?:99\.\d+%|remedy|disclaim|liability)\b", re.I),
        ],
        "surface": "api",
        "actor": "vendor",
        "data_class": "customer_prompts",
        "trigger": "normal_request",
        "extractor": _extract_sla_fields,
    },
    "website_pre_consent_trackers": {
        "front_patterns": [
            re.compile(r"\b(?:cookie|consent|essential|opt-in|do not sell|privacy choices|gdpr)\b", re.I),
            re.compile(r"\b(?:preferences|privacy|notice)\b", re.I),
        ],
        "gov_patterns": [
            re.compile(r"\b(?:automatically collect|cookies|google analytics|segment|hubspot|posthog|advertising|tracking)\b", re.I),
            re.compile(r"\b(?:third-party|browser|analytics|pixel)\b", re.I),
        ],
        "surface": "web_app",
        "actor": "subprocessor",
        "data_class": "diagnostic_telemetry",
        "trigger": "pre_consent_load",
        "extractor": _extract_tracker_fields,
    },
}


def build_real_world_blind_dataset(
    *,
    bundles_path: Path = BUNDLES_PATH,
    live_cache_path: Path = LIVE_CACHE_PATH,
    out_path: Path = OUT_PATH,
) -> list[dict[str, Any]]:
    raw_bundles = json.loads(bundles_path.read_text(encoding="utf-8"))["vendors"]
    live_cache = json.loads(live_cache_path.read_text(encoding="utf-8"))
    target_specs = {s["domain"]: s for s in PUBLIC_DPA_27_DOMAINS}

    items: list[dict[str, Any]] = []
    idx_counter = 0

    for dom in sorted(target_specs.keys()):
        if dom not in raw_bundles:
            continue
        v_obj = raw_bundles[dom]
        bundle: dict[str, str] = dict(v_obj.get("bundle") or {})
        if len(bundle) < 2:
            continue
        spec = target_specs[dom]
        disp = str(v_obj.get("display_name") or spec["display_name"])
        raw_tier = str(v_obj.get("plan_tier") or (live_cache.get(dom) or {}).get("plan_tier_evaluated") or spec["plan_tier"])
        plan_tier = _infer_plan_tier(raw_tier)
        v_family = re.sub(r"[^a-z0-9]+", "_", dom.split(".")[0].lower()).strip("_")

        for cat in CHECK_CATEGORIES:
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            gov_hit = _find_best_clause_window(
                bundle, role="gov", category=cat, plan_tier=plan_tier, regex_patterns=cspec["gov_patterns"], extractor=cspec["extractor"]
            )
            if not gov_hit:
                continue
            gov_doc, gov_win, g_s, g_e, gov_quote, _g_unk = gov_hit
            front_hit = _find_best_clause_window(
                bundle, role="front", category=cat, plan_tier=plan_tier, regex_patterns=cspec["front_patterns"], extractor=cspec["extractor"], avoid_doc=gov_doc
            )
            if not front_hit:
                continue
            front_doc, front_win, f_s, f_e, front_quote, _f_unk = front_hit
            if front_doc == gov_doc:
                continue

            docs_map = {front_doc: front_win, gov_doc: gov_win}
            doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
            context_box = _format_context_box(docs_map, doc_hashes)

            f_rank, f_ovr = _infer_rank(front_doc, front_quote)
            g_rank, g_ovr = _infer_rank(gov_doc, gov_quote)
            if g_rank <= f_rank and any(k in gov_doc.lower() for k in ("terms", "dpa", "privacy", "subprocessor", "sla", "legal")):
                g_rank = max(f_rank + 1, 2)

            f_fields = cspec["extractor"](front_quote, is_front=True)
            g_fields = cspec["extractor"](gov_quote, is_front=False)

            front_pred = ClausePredicate(
                obligation_id=f"{v_family}_rwb_{idx_counter}_f",
                doc=front_doc,
                doc_sha256=doc_hashes[front_doc],
                start_line=f_s,
                end_line=f_e,
                verbatim_quote=front_quote,
                category=cat,
                precedence_rank=f_rank,
                overrides_explicitly=f_ovr,
                plan_tier=plan_tier,
                surface=cspec["surface"],
                actor="*",
                data_class="*",
                trigger="*",
                **f_fields,
            )
            gov_pred = ClausePredicate(
                obligation_id=f"{v_family}_rwb_{idx_counter}_g",
                doc=gov_doc,
                doc_sha256=doc_hashes[gov_doc],
                start_line=g_s,
                end_line=g_e,
                verbatim_quote=gov_quote,
                category=cat,
                precedence_rank=g_rank,
                overrides_explicitly=g_ovr,
                plan_tier=plan_tier,
                surface=cspec["surface"],
                actor=cspec["actor"],
                data_class=cspec["data_class"],
                trigger=cspec["trigger"],
                **g_fields,
            )

            z3_res = verify_clause_discrepancy(cat, [front_pred], [gov_pred], require_z3=True)
            if not z3_res.get("checker_agreement"):
                continue
            verdict = str(z3_res["verdict"])
            if z3_res.get("vacuous_obligations"):
                continue
            if verdict != "UNKNOWN" and z3_res.get("provenance_errors"):
                continue

            item = {
                "item_id": f"rwb_5axis_{v_family}_{cat}_{verdict.lower().replace('-', '_')}_{idx_counter:03d}",
                "category": cat,
                "vendor_family": v_family,
                "vendor_domain": dom,
                "vendor_name": disp,
                "archetype": f"real_world_{cat}_{verdict.lower().replace('-', '_')}",
                "archetype_id": CHECK_CATEGORIES.index(cat) + 1,
                "query_scenario": {
                    "category": cat,
                    "description": f"Audit {dom} {cat} under {plan_tier}.",
                    "actor": cspec["actor"],
                    "data_class": cspec["data_class"],
                    "plan_tier": plan_tier,
                    "surface": cspec["surface"],
                    "trigger": cspec["trigger"],
                },
                "docs": docs_map,
                "doc_hashes": doc_hashes,
                "context_box": context_box,
                "gold_verdict": verdict,
                "gold_front_claims": [front_pred.to_dict()],
                "gold_gov_obligations": [gov_pred.to_dict()],
            }

            gold_comp = (
                f"<think>\nAuditing real vendor bundle {dom} ({cat}, tier={plan_tier}). "
                f"Verified cross-doc SHA-256 spans yield verdict={verdict}.\n</think>\n"
                + json.dumps(
                    {
                        "category": cat,
                        "front_claims": item["gold_front_claims"],
                        "gov_obligations": item["gold_gov_obligations"],
                    }
                )
            )
            sc = score_5axis_completion(gold_comp, item, require_z3=True)
            if sc.get("reward") != 1.0 or sc.get("pred_verdict") != verdict or not sc.get("checker_agreement"):
                continue

            items.append(item)
            idx_counter += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build frozen OOD real_world_blind_5axis.jsonl.")
    parser.add_argument("--bundles", type=Path, default=BUNDLES_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    rows = build_real_world_blind_dataset(bundles_path=args.bundles, out_path=args.out)
    cats = {c: sum(1 for r in rows if r["category"] == c) for c in CHECK_CATEGORIES}
    verdicts = {v: sum(1 for r in rows if r["gold_verdict"] == v) for v in sorted({r["gold_verdict"] for r in rows})}
    vendors = len({r["vendor_domain"] for r in rows})
    print(f"Built {len(rows)} rows across {vendors} OOD vendors -> {args.out}")
    print(f"  categories={cats}")
    print(f"  verdicts={verdicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
