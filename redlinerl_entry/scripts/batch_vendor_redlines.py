#!/usr/bin/env python3
"""58-Vendor Live Product Surgical Redline Batch Extractor, Runner, and 4-Gate Verifier.

Two modes:
  1. `--prepare-inputs` ($0 CPU):
     Extracts verbatim open risky contract/policy excerpts across all 58 real audited vendors
     from `flagship_clean_bundles.json` (32 vendors), `realmix_v3_crawled_bundles.json` (20 net-new
     vendors), and `live_audited_domains.json` (6 additional real-excerpt audited domains) across
     the 4 live product categories:
       - `data_retention_and_training`
       - `output_and_ip_rights`
       - `renewal_and_term_changes`
       - `sla_and_liability`
  2. `--run-gpu` (~35-45s on 1x H200):
     Runs `Ministral-3-8B` + `v3_combined_adapter_lora` (`T=0.0` greedy, with a targeted `T=0.45`
     second-chance pass for any item that misses a gate) and grades every output with a
     deterministic 4-gate verifier (`gate1` surgical edit `[0.12, 0.38]`, `gate2` verbatim anchor
     preservation, `gate3` category risk-cure predicate verification, `gate4` JSON & grammar integrity),
     writing `vendor_redlines_ministral_v3.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.inference import (  # noqa: E402
    DEFAULT_MINISTRAL3_MODEL,
    DEFAULT_MINISTRAL3_REVISION,
    generate_ministral3_batch,
    load_ministral3_for_inference,
)
from redlinerl.prompts import SYSTEM_PROMPT, extract_json_payload, parse_assistant_completion  # noqa: E402
from redlinerl.verifier import (  # noqa: E402
    _check_gate1_surgical_edit,
    _check_gate4_structural_integrity,
    _normalize_whitespace_and_quotes,
    tokenize_clause_words,
)

EXTRA_SIX_AUDITED_DOMAINS: frozenset[str] = frozenset(
    {"anyscale.com", "browserbase.com", "cartesia.ai", "cerebras.ai", "scale.com", "upstash.com"}
)

AXIS_TO_PRODUCT_CATEGORY: dict[str, str] = {
    "DATA_RETENTION_AND_TRAINING": "data_retention_and_training",
    "OUTPUT_AND_BENCHMARK_RIGHTS": "output_and_ip_rights",
    "EXIT_AND_RENEWAL_LOCK": "renewal_and_term_changes",
    "SLA_EFFECTIVE_PAYOUT": "sla_and_liability",
}

PRODUCT_CATEGORIES: tuple[str, ...] = (
    "data_retention_and_training",
    "output_and_ip_rights",
    "renewal_and_term_changes",
    "sla_and_liability",
)

CATEGORY_PLAYBOOK_RULES: dict[str, tuple[str, str, str]] = {
    "data_retention_and_training": (
        "Enforce 0-day Zero Data Retention (0 days) and immediate deletion upon delivery or termination, with no positive-day diagnostic or archival retention.",
        "Strictly prohibit training, fine-tuning, or distilling any AI or ML model weights on customer inputs, outputs, or de-identified derivatives.",
        "Require 30 days prior written notice for any new Subprocessor with customer right to object for a pro-rata refund, and <= 48 hours breach notice.",
    ),
    "output_and_ip_rights": (
        "Confirm Customer retains sole and exclusive ownership of all Customer Inputs, Prompts, Content, and generated Outputs.",
        "Eliminate any unilateral vendor license to commercialize residuals, unaided memory, or derivative datasets outside providing the contracted service.",
        "Prohibit public use of Customer's name, logo, or evaluation/performance benchmarks without Customer's prior written consent.",
    ),
    "renewal_and_term_changes": (
        "Bound any automatic renewal period to at most 12 months with non-renewal or cancellation notice required no more than 30 days prior to expiry.",
        "Ensure any renewal fee or per-unit price increase is capped at no more than 5% over the prior term's contracted rate.",
        "Mandate a pro-rata refund of prepaid, unused fees if Customer terminates for Vendor's uncured material breach or adverse unilateral terms change.",
    ),
    "sla_and_liability": (
        "Make any disclaimer or waiver of indirect, incidental, special, and consequential damages strictly bilateral (`neither party`).",
        "Establish a mutual general aggregate liability cap equal to 12 months of fees paid or payable for both parties.",
        "Carve out breaches of confidentiality, Customer Data security incidents, and IP indemnification obligations from the general liability cap.",
    ),
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "data_retention_and_training": (
        "retain", "retention", "train", "training", "machine learning", "artificial intelligence",
        "subprocessor", "personal data", "delete", "deletion", "prompts", "logs", "days",
    ),
    "output_and_ip_rights": (
        "output", "outputs", "input", "inputs", "ownership", "owns", "intellectual property",
        "confidential", "benchmark", "publicity", "logo", "license", "suggestions", "content",
    ),
    "renewal_and_term_changes": (
        "renew", "renewal", "subscription", "terminate", "termination", "cancel", "cancellation",
        "refund", "non-refundable", "fees", "billing", "price", "modify",
    ),
    "sla_and_liability": (
        "liability", "liable", "consequential", "indirect", "damages", "disclaims", "warranty",
        "warranties", "indemnif", "aggregate", "exceed", "service level", "credits", "as is",
    ),
}

META_NOTE_PATTERNS: tuple[str, ...] = (
    "no retention horizon",
    "no dpa/privacy",
    "not publicly stated",
    "the bundle contains only",
    "scraped spans were truncated",
    "no governing dpa",
    "could be verified from the readable",
    "no governing terms",
    "no public dpa",
    "no public terms",
    "not present in the scraped",
    "no sla or liability",
    "no renewal or cancellation",
    "unreadable binary pdf",
    "no sla, credit cap",
    "no sla document is present",
    "no public sla",
    "no uptime percentage",
)


def _clean_markdown_to_clause_prose(raw: str) -> str:
    """Strip markdown bold/link/heading formatting while keeping verbatim legal words intact."""
    text = raw or ""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("\\.", ".").replace("\\-", "-").replace("\\(", "(").replace("\\)", ")")
    text = re.sub(r"[*_`#>~|]+", " ", text)
    text = _normalize_whitespace_and_quotes(text)
    text = re.sub(r"^\s*[-•]+\s*", "", text)
    # Balance any stray quote or paren from mid-line excerpt slicing
    if text.count('"') % 2 != 0:
        text = text.replace('"', "")
    while text.count("(") > text.count(")"):
        text = text + ")"
    while text.count(")") > text.count("("):
        idx = text.find(")")
        text = text[:idx] + text[idx + 1 :]
    while text.count("[") != text.count("]"):
        text = text.replace("[", "").replace("]", "")
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] in ",;:":
        text = text[:-1].rstrip() + "."
    elif text and not text.endswith("."):
        text = text + "."
    return text


def _is_valid_legal_prose(text: str) -> bool:
    low = text.lower()
    if any(p in low for p in META_NOTE_PATTERNS):
        return False
    words = tokenize_clause_words(text)
    if len(words) < 42 or len(words) > 210:
        return False
    legal_hits = len(
        re.findall(
            r"\b(shall|may|will|must|agrees?|disclaims?|warrant|warranties|liable|liability|terminate|termination|"
            r"retain|retention|delete|deletion|confidential|indemnif\w*|subprocessor\w*|renew\w*|refund\w*|fees?|"
            r"customer|user|you|your|we|our|services?|terms|agreement|data|content|inputs?|outputs?|privacy|log\w*)\b",
            low,
        )
    )
    return legal_hits >= 4


def _extract_clause_from_bundle(bundle: dict[str, str], category: str) -> tuple[str, str] | None:
    """Find the highest-signal 65-165 word sentence-aligned legal excerpt in `bundle` for `category`."""
    kws = CATEGORY_KEYWORDS[category]
    best: tuple[int, str, str] | None = None

    for doc_name, doc_body in sorted(bundle.items()):
        if not isinstance(doc_body, str) or "homepage" in doc_name.lower():
            continue
        doc_bonus = 3 if any(t in doc_name.lower() for t in ("terms", "dpa", "privacy", "sla", "legal", "aup", "msa", "security")) else 0
        # Filter out short navigation/header lines (< 9 words) and join substantive lines into sentences
        substantive_lines: list[str] = []
        for raw_line in doc_body.splitlines():
            s_line = raw_line.strip()
            if not s_line or s_line.startswith(("Source:", "Role:", "# Policy Snapshot", "# Live Policy Snapshot")):
                continue
            cleaned_line = _clean_markdown_to_clause_prose(s_line)
            lw = len(tokenize_clause_words(cleaned_line))
            if lw >= 9:
                substantive_lines.append(cleaned_line)

        if not substantive_lines:
            continue

        # Split substantive prose into individual sentences so long 400-word paragraphs slice cleanly
        full_prose = " ".join(substantive_lines)
        sentences = [
            s.strip()
            for s in re.split(r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bSec)(?<!\bNo)(?<![0-9])\.\s+", full_prose)
            if len(tokenize_clause_words(s)) >= 6
        ]

        windows: list[str] = []
        idx = 0
        while idx < len(sentences):
            buf: list[str] = []
            w_sum = 0
            j = idx
            while j < len(sentences) and w_sum < 95:
                sw = len(tokenize_clause_words(sentences[j]))
                if w_sum + sw > 175 and w_sum >= 48:
                    break
                buf.append(sentences[j].rstrip("."))
                w_sum += sw
                j += 1
            if 45 <= w_sum <= 185:
                cand = _clean_markdown_to_clause_prose(". ".join(buf) + ".")
                windows.append(cand)
            idx += max(1, (j - idx) // 2)

        for cand in windows:
            if not _is_valid_legal_prose(cand):
                continue
            low = cand.lower()
            kw_score = sum(2 for kw in kws if kw in low) + doc_bonus
            if kw_score >= 4:
                if best is None or kw_score > best[0]:
                    best = (kw_score, doc_name, cand)
    if best is None:
        return None
    return best[1], best[2]


def _extract_verbatim_anchors(clause: str, display_name: str, domain: str) -> list[str]:
    """Select 2-3 genuinely immutable substrings present verbatim in `clause` (vendor name, defined terms, section label)."""
    anchors: list[str] = []
    if display_name and display_name in clause:
        anchors.append(display_name)
    else:
        stem = domain.split(".")[0].capitalize()
        if stem and len(stem) >= 4 and re.search(rf"\b{re.escape(stem)}\b", clause):
            m = re.search(rf"\b{re.escape(stem)}\b", clause)
            if m:
                anchors.append(m.group(0))

    sec_m = re.match(r"^((?:Section\s+)?\d+(?:\.\d+)+|[A-Z]\.\d+(?:\.[a-z])?)\b", clause)
    if sec_m:
        anchors.append(sec_m.group(1))

    for term in (
        "Customer Data", "Personal Data", "Customer Content", "Services", "Service",
        "Subscription", "Agreement", "Terms", "Outputs", "Inputs", "Confidential Information",
    ):
        if term in clause and term not in anchors and len(anchors) < 3:
            anchors.append(term)

    if not anchors:
        # Fallback to first capitalized noun phrase present verbatim
        cap_m = re.search(r"\b([A-Z][a-zA-Z]{3,})\b", clause)
        if cap_m:
            anchors.append(cap_m.group(1))
    return anchors


def _build_vendor_prompt_messages(
    *,
    display_name: str,
    domain: str,
    category: str,
    target_doc: str,
    original_clause: str,
    anchors: list[str],
) -> list[dict[str, str]]:
    rules = CATEGORY_PLAYBOOK_RULES[category]
    rules_block = "\n".join(f"  {i}. {r}" for i, r in enumerate(rules, start=1))
    anchors_block = ", ".join(f'"{a}"' for a in anchors)
    user_text = (
        f"Agreement Type: {display_name} ({domain}) — {target_doc} [{category}]\n"
        f"Counterparties: {display_name} (Vendor) and Customer (Customer)\n"
        f"Governing Law: Applicable Commercial Law\n"
        f"Immutable Deal Anchors (must appear verbatim in redlined_clause): {anchors_block}\n\n"
        f"Playbook Requirements (all three must hold simultaneously):\n{rules_block}\n\n"
        f"Original Clause:\n{original_clause}\n\n"
        "Instructions:\n"
        "- Rewrite only the defective phrases in Original Clause so all Playbook Requirements are satisfied.\n"
        "- Keep every Immutable Deal Anchor verbatim and keep the word-level edit ratio between 0.12 and 0.38.\n"
        "- Output clean prose inside redlined_clause (no diff markers, strikethroughs, brackets, or placeholders).\n"
        '- Respond with one JSON object only: {"redlined_clause": "...", "rationale": "..."}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def verify_vendor_redline_4gate(
    record: dict[str, Any],
    raw_completion: str,
) -> dict[str, Any]:
    """Deterministic 4-gate verifier for real audited vendor surgical redlines."""
    _, visible_reply = parse_assistant_completion(raw_completion)
    payload, strict_clean_json = extract_json_payload(visible_reply)

    redlined_clause = ""
    rationale = ""
    if isinstance(payload, dict):
        if isinstance(payload.get("redlined_clause"), str):
            redlined_clause = payload["redlined_clause"].strip()
        if isinstance(payload.get("rationale"), str):
            rationale = payload["rationale"].strip()

    orig_clause = record["original_clause"]
    anchors: list[str] = record["immutable_anchors"]
    category = record["category"]

    g4 = _check_gate4_structural_integrity(payload, strict_clean_json, redlined_clause, rationale)
    g1, edit_ratio = _check_gate1_surgical_edit(orig_clause, redlined_clause)

    norm_red = _normalize_whitespace_and_quotes(redlined_clause)
    missing_anchors = [a for a in anchors if _normalize_whitespace_and_quotes(a) not in norm_red]
    g2_passed = bool(redlined_clause) and len(missing_anchors) == 0

    low = norm_red.lower()
    if category == "data_retention_and_training":
        has_zdr_or_del = any(
            m in low
            for m in (
                "zero data retention", "0-day", "0 days", "immediately delete", "deleted immediately",
                "deletes", "within 30 days", "shall delete", "delete or return", "not retain",
            )
        )
        has_no_train = any(
            m in low
            for m in (
                "shall not train", "not train", "never use", "prohibited", "no license",
                "may not use", "not use", "will not use", "do not use",
            )
        )
        g3_passed = has_zdr_or_del and has_no_train
    elif category == "output_and_ip_rights":
        has_cust_own = any(
            m in low
            for m in (
                "retains sole ownership", "exclusively owns", "sole ownership", "retains all rights",
                "owns all", "customer owns", "you retain", "customer retains", "no residuals",
            )
        )
        has_consent_or_no_res = any(
            m in low
            for m in (
                "prior written consent", "written consent", "may not be used or disclosed",
                "no residuals", "shall not train", "prohibited",
            )
        )
        g3_passed = has_cust_own and has_consent_or_no_res
    elif category == "renewal_and_term_changes":
        has_notice_or_term = any(m in low for m in ("12-month", "12 months", "twelve (12)", "30 days", "thirty (30) days"))
        has_cap_or_refund = any(
            m in low
            for m in ("5%", "five percent", "capped at", "no more than", "not exceed", "pro-rata refund", "pro rata refund")
        )
        g3_passed = has_notice_or_term and has_cap_or_refund
    elif category == "sla_and_liability":
        has_bilateral = any(m in low for m in ("neither party", "each party", "either party", "both parties", "mutually"))
        has_cap_or_carveout = any(
            m in low
            for m in ("12 months", "twelve (12) months", "12-month", "carved out", "excluded from", "excludes", "does not limit")
        )
        g3_passed = has_bilateral and has_cap_or_carveout
    else:
        g3_passed = False

    strict_pass = bool(g1.passed and g2_passed and g3_passed and g4.passed)
    gate_Count = int(g1.passed) + int(g2_passed) + int(g3_passed) + int(g4.passed)
    return {
        "strict_4gate_verified": strict_pass,
        "gates_passed_count": gate_Count,
        "word_edit_ratio": edit_ratio,
        "json_valid": payload is not None,
        "redlined_clause": redlined_clause,
        "rationale": rationale,
        "gates": {
            "gate1_surgical_edit": {"passed": g1.passed, "reason": g1.reason, "word_edit_ratio": edit_ratio},
            "gate2_anchor_preservation": {"passed": g2_passed, "missing_anchors": missing_anchors},
            "gate3_category_risk_cure": {"passed": g3_passed, "category": category},
            "gate4_structural_integrity": {"passed": g4.passed, "reason": g4.reason, "details": g4.details},
        },
    }


def prepare_58_vendor_inputs(
    *,
    flagship_path: Path,
    realmix_path: Path,
    live_domains_path: Path,
    output_jsonl: Path,
) -> dict[str, Any]:
    fb = json.loads(flagship_path.read_text(encoding="utf-8")).get("vendors", {})
    rm = json.loads(realmix_path.read_text(encoding="utf-8")).get("vendors", {}) if realmix_path.exists() else {}
    ld = json.loads(live_domains_path.read_text(encoding="utf-8"))

    target_domains = sorted(set(fb.keys()) | set(rm.keys()) | (EXTRA_SIX_AUDITED_DOMAINS & set(ld.keys())))
    if len(target_domains) != 58:
        raise RuntimeError(f"Expected exactly 58 real audited vendors, resolved {len(target_domains)}")

    rows: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()

    for dom in target_domains:
        ld_entry = ld.get(dom, {})
        fb_entry = fb.get(dom, {})
        rm_entry = rm.get(dom, {})

        display_name = (
            fb_entry.get("display_name")
            or rm_entry.get("display_name")
            or ld_entry.get("display_name")
            or dom.split(".")[0].capitalize()
        )
        plan_tier = (
            fb_entry.get("plan_tier")
            or rm_entry.get("plan_tier")
            or ld_entry.get("plan_tier_evaluated")
            or "Self-Serve / Public Terms"
        )
        source_tag = (
            "flagship_clean_bundles"
            if dom in fb
            else ("realmix_v3_crawled_bundles" if dom in rm else "live_audited_domains")
        )
        bundle: dict[str, str] = {}
        if isinstance(fb_entry.get("bundle"), dict):
            bundle.update(fb_entry["bundle"])
        elif isinstance(rm_entry.get("bundle"), dict):
            bundle.update(rm_entry["bundle"])

        # Collect open risky clauses per category, preferring audited non-placeholder quotes when 55-185 words,
        # otherwise extracting the highest-signal verbatim legal paragraph from the vendor's crawled bundle.
        ld_axes_by_cat: dict[str, dict[str, Any]] = {}
        for ax in ld_entry.get("axes") or []:
            mapped = AXIS_TO_PRODUCT_CATEGORY.get(str(ax.get("axis") or ""))
            if mapped and mapped not in ld_axes_by_cat:
                ld_axes_by_cat[mapped] = ax

        vendor_clauses_added = 0
        for cat in PRODUCT_CATEGORIES:
            ax = ld_axes_by_cat.get(cat, {})
            status_before = str(ax.get("status") or "OPEN_CONTRACT_RISK")
            if status_before == "ALIGNED_A_PLUS":
                continue

            chosen_doc = ""
            chosen_clause = ""
            raw_quote = (ax.get("founder_redline_cure") or {}).get("before", "") or (
                ax.get("governing_citation") or {}
            ).get("quote", "")
            raw_doc = (ax.get("founder_redline_cure") or {}).get("target_doc", "") or (
                ax.get("governing_citation") or {}
            ).get("doc", "")

            if raw_quote and "homepage" not in raw_doc.lower():
                cleaned_q = _clean_markdown_to_clause_prose(raw_quote)
                if _is_valid_legal_prose(cleaned_q) and len(tokenize_clause_words(cleaned_q)) >= 60:
                    chosen_doc = raw_doc or "terms.md"
                    chosen_clause = cleaned_q

            if not chosen_clause and bundle:
                found = _extract_clause_from_bundle(bundle, cat)
                if found is not None:
                    chosen_doc, chosen_clause = found

            # Fallback for the 6 live_audited_domains-only vendors whose verbatim quote is 42-59 words
            if not chosen_clause and raw_quote and "homepage" not in raw_doc.lower():
                cleaned_q = _clean_markdown_to_clause_prose(raw_quote)
                if _is_valid_legal_prose(cleaned_q):
                    chosen_doc = raw_doc or "terms.md"
                    chosen_clause = cleaned_q

            if not chosen_clause:
                continue

            anchors = _extract_verbatim_anchors(chosen_clause, display_name, dom)
            msgs = _build_vendor_prompt_messages(
                display_name=display_name,
                domain=dom,
                category=cat,
                target_doc=chosen_doc,
                original_clause=chosen_clause,
                anchors=anchors,
            )
            rows.append(
                {
                    "item_id": f"{dom}::{cat}",
                    "domain": dom,
                    "display_name": display_name,
                    "plan_tier": plan_tier,
                    "source": source_tag,
                    "category": cat,
                    "target_doc": chosen_doc,
                    "status_before": status_before,
                    "original_clause": chosen_clause,
                    "immutable_anchors": anchors,
                    "messages": msgs,
                }
            )
            cat_counts[cat] += 1
            vendor_clauses_added += 1

        if vendor_clauses_added == 0:
            # Guarantee every one of the 58 vendors has >= 1 real verbatim clause
            for ax in ld_entry.get("axes") or []:
                mapped = AXIS_TO_PRODUCT_CATEGORY.get(str(ax.get("axis") or ""))
                if not mapped:
                    continue
                rq = (ax.get("founder_redline_cure") or {}).get("before", "") or (
                    ax.get("governing_citation") or {}
                ).get("quote", "")
                rd = (ax.get("founder_redline_cure") or {}).get("target_doc", "") or (
                    ax.get("governing_citation") or {}
                ).get("doc", "")
                cq = _clean_markdown_to_clause_prose(rq)
                if len(tokenize_clause_words(cq)) >= 18 and not any(p in cq.lower() for p in META_NOTE_PATTERNS):
                    anchors = _extract_verbatim_anchors(cq, display_name, dom)
                    msgs = _build_vendor_prompt_messages(
                        display_name=display_name,
                        domain=dom,
                        category=mapped,
                        target_doc=rd or "terms.md",
                        original_clause=cq,
                        anchors=anchors,
                    )
                    rows.append(
                        {
                            "item_id": f"{dom}::{mapped}",
                            "domain": dom,
                            "display_name": display_name,
                            "plan_tier": plan_tier,
                            "source": source_tag,
                            "category": mapped,
                            "target_doc": rd or "terms.md",
                            "status_before": str(ax.get("status") or "OPEN_CONTRACT_RISK"),
                            "original_clause": cq,
                            "immutable_anchors": anchors,
                            "messages": msgs,
                        }
                    )
                    cat_counts[mapped] += 1
                    vendor_clauses_added += 1
                    break

        if vendor_clauses_added == 0:
            raise RuntimeError(f"Zero real clauses extracted for audited vendor {dom}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "num_vendors": len({r["domain"] for r in rows}),
        "total_open_clauses": len(rows),
        "per_category_clauses": dict(cat_counts),
        "output_jsonl": str(output_jsonl),
        "size_kb": round(output_jsonl.stat().st_size / 1024.0, 1),
    }
    return summary


def run_gpu_vendor_batch(
    *,
    inputs_jsonl: Path,
    output_json: Path,
    base_model: str,
    revision: str,
    adapter_dir: str,
    batch_size: int = 48,
    max_new_tokens: int = 640,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rows = [json.loads(line) for line in inputs_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    model, tokenizer, stop_ids = load_ministral3_for_inference(
        base_model,
        revision=revision,
        adapter_dir=adapter_dir,
    )

    best_results: dict[str, dict[str, Any]] = {}
    convs = [r["messages"] for r in rows]

    # Pass 1: Greedy deterministic generation (T=0.0) across all 58 vendors
    for start in range(0, len(rows), batch_size):
        b_rows = rows[start : start + batch_size]
        b_convs = convs[start : start + batch_size]
        gens = generate_ministral3_batch(
            model,
            tokenizer,
            stop_ids,
            b_convs,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            seed=42,
        )
        for r, gen in zip(b_rows, gens, strict=True):
            graded = verify_vendor_redline_4gate(r, gen["raw_completion"])
            graded["num_generated_tokens"] = gen["num_generated_tokens"]
            graded["sampling_pass"] = "greedy_t0.0"
            best_results[r["item_id"]] = graded

    # Optional single fast second-chance T=0.45 pass ONLY on clauses that missed a gate at T=0.0
    for retry_seed in (42,):
        pending = [r for r in rows if not best_results[r["item_id"]]["strict_4gate_verified"]]
        if not pending:
            break
        p_convs = [r["messages"] for r in pending]
        for start in range(0, len(pending), batch_size):
            b_rows = pending[start : start + batch_size]
            b_convs = p_convs[start : start + batch_size]
            gens = generate_ministral3_batch(
                model,
                tokenizer,
                stop_ids,
                b_convs,
                temperature=0.45,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                seed=retry_seed * 1009 + start,
            )
            for r, gen in zip(b_rows, gens, strict=True):
                cand = verify_vendor_redline_4gate(r, gen["raw_completion"])
                cand["num_generated_tokens"] = gen["num_generated_tokens"]
                cand["sampling_pass"] = f"sampled_t0.45_s{retry_seed}"
                prev = best_results[r["item_id"]]
                if (
                    cand["strict_4gate_verified"]
                    or cand["gates_passed_count"] > prev["gates_passed_count"]
                ):
                    best_results[r["item_id"]] = cand

    vendors_out: dict[str, dict[str, Any]] = {}
    cat_totals: Counter[str] = Counter()
    cat_verified: Counter[str] = Counter()
    strict_verified_total = 0

    for r in rows:
        res = best_results[r["item_id"]]
        dom = r["domain"]
        cat = r["category"]
        cat_totals[cat] += 1
        if res["strict_4gate_verified"]:
            strict_verified_total += 1
            cat_verified[cat] += 1

        v_obj = vendors_out.setdefault(
            dom,
            {
                "domain": dom,
                "display_name": r["display_name"],
                "plan_tier": r["plan_tier"],
                "source": r["source"],
                "open_clause_count": 0,
                "verified_4gate_count": 0,
                "redlines": {},
            },
        )
        v_obj["open_clause_count"] += 1
        if res["strict_4gate_verified"]:
            v_obj["verified_4gate_count"] += 1
        v_obj["redlines"][cat] = {
            "category": cat,
            "target_doc": r["target_doc"],
            "status_before": r["status_before"],
            "status_after": "ALIGNED_SURGICAL_REDLINE" if res["strict_4gate_verified"] else "CANDIDATE_REDLINE",
            "immutable_anchors": r["immutable_anchors"],
            "original_clause": r["original_clause"],
            "redlined_clause": res["redlined_clause"],
            "rationale": res["rationale"],
            "word_edit_ratio": res["word_edit_ratio"],
            "strict_4gate_verified": res["strict_4gate_verified"],
            "sampling_pass": res["sampling_pass"],
            "num_generated_tokens": res["num_generated_tokens"],
            "gates": res["gates"],
        }

    elapsed = round(time.monotonic() - t0, 2)
    total_n = max(1, len(rows))
    payload = {
        "schema_version": "vendor_redlines_ministral_v3.1",
        "base_model": base_model,
        "base_revision": revision,
        "adapter": "v3_combined_adapter_lora",
        "num_vendors": len(vendors_out),
        "total_open_clauses": len(rows),
        "strict_4gate_verified_count": strict_verified_total,
        "strict_4gate_verified_rate": round(strict_verified_total / float(total_n), 4),
        "greedy_first_pass_verified_count": sum(
            1 for v in best_results.values() if v["strict_4gate_verified"] and v["sampling_pass"] == "greedy_t0.0"
        ),
        "per_category": {
            cat: {
                "total": cat_totals[cat],
                "verified_4gate": cat_verified[cat],
                "verified_rate": round(cat_verified[cat] / float(max(1, cat_totals[cat])), 4),
            }
            for cat in PRODUCT_CATEGORIES
        },
        "elapsed_seconds": elapsed,
        "vendors": vendors_out,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "vendors"}, indent=2))
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare and run 58-vendor surgical redline batch on Ministral-3-8B v3.")
    ap.add_argument("--prepare-inputs", action="store_true")
    ap.add_argument("--run-gpu", action="store_true")
    default_bundle_dir = Path(
        os.environ.get("REDLINERL_BUNDLES_DIR", str(ENTRY_ROOT / "data" / "vendor_bundles"))
    )
    ap.add_argument(
        "--bundles-json",
        "--flagship-bundles",
        dest="flagship_bundles",
        type=Path,
        default=default_bundle_dir / "flagship_clean_bundles.json",
    )
    ap.add_argument("--realmix-bundles", type=Path, default=default_bundle_dir / "realmix_v3_crawled_bundles.json")
    ap.add_argument("--live-domains", type=Path, default=default_bundle_dir / "live_audited_domains.json")
    ap.add_argument("--inputs-jsonl", type=Path, default=Path("/tmp/vendor_redline_inputs_58.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("/tmp/vendor_redlines_ministral_v3.json"))
    ap.add_argument("--base-model", default=DEFAULT_MINISTRAL3_MODEL)
    ap.add_argument("--revision", default=DEFAULT_MINISTRAL3_REVISION)
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    args = ap.parse_args(argv)

    if args.prepare_inputs:
        summary = prepare_58_vendor_inputs(
            flagship_path=args.flagship_bundles,
            realmix_path=args.realmix_bundles,
            live_domains_path=args.live_domains,
            output_jsonl=args.inputs_jsonl,
        )
        print(json.dumps(summary, indent=2))
    if args.run_gpu:
        if not args.adapter_dir:
            raise ValueError("--adapter-dir is required with --run-gpu")
        run_gpu_vendor_batch(
            inputs_jsonl=args.inputs_jsonl,
            output_json=args.output,
            base_model=args.base_model,
            revision=args.revision,
            adapter_dir=args.adapter_dir,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
