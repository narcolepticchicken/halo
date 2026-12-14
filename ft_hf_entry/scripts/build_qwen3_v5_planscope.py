#!/usr/bin/env python3
"""Build `halo_5axis_qwen3_v5` — Plan-Scope Contrastive + Live White Circle Grounding RL Dataset.

Targets the exact failure modes diagnosed on `Qwen/Qwen3-8B v4` (`0.4672` 3-seed `real_world_blind`):
1. Grounded `(CARVE-OUT -> CONSISTENT)` false clearances (`80/187` = `42.8%` of all blind errors,
   especially `sla_and_liability` and `output_and_ip_rights` which had 0 real-vendor `CARVE-OUT`
   examples in `v4`, plus `renewal_and_term_changes` and `data_retention_and_training`):
   - Mines multi-doc `CARVE-OUT` pairs across ALL 5 categories from the 19 train-only crawled
     vendor bundles (`realmix_v3_crawled_bundles.json`, `split == "train"`), paired with multi-clause
     plan-scope synthetic boxes where a governing document contains BOTH an Enterprise/general
     reassurance clause and a governing Self-Serve / Developer API / `"AS IS"` / abuse-retention /
     auto-renewal / benchmark-gag / pre-consent tracker carve-out.
   - Pairs each exact-quote, Z3-verified (`--require-z3`) + White-Circle-verified `CARVE-OUT` winner
     (`reward = 1.0`) 1:1 against a length-matched (`0.93-1.05x` BPE token length) `CONSISTENT`
     false-clearance or rank-inversion near-miss (`reward = 0.0`) using the identical `<think>` +
     valid-JSON template so gradient mass concentrates strictly on the normative Z3 predicates and
     precedence ranks with zero EOS or JSON syntax drift.
2. Balanced non-regression guardrails (`1:1` length-matched valid-JSON pairs):
   - `CONSISTENT` clean-twin winners vs false-alarm `CARVE-OUT` losers (protects `clean_twin_ppv`).
   - Peer-rank `CONTRADICTION` winners (`front_rank == gov_rank`, `overrides_explicitly=false`) vs
     rank-inflated `CARVE-OUT` losers (directly fixes the top error on `val` and `dev`).
   - NDA / clickwrap / missing-schedule `UNKNOWN` winners (`null` normative fields) vs hallucinated
     `CONSISTENT` / `CARVE-OUT` losers, plus RFC 8259 JSON quote/backslash (`\"`, `\\`) and enum
     (`actor` in `{"vendor", "upstream_provider", "subprocessor", "*"}`) hygiene pairs.
3. Strict CPU zero-leakage verification BEFORE writing:
   - Asserts `0` vendor overlap and `0` word 5-gram overlap against `real_world_blind_5axis.jsonl`,
     `policy_boxes_5axis_{dev,val}.jsonl`, `policy_boxes_5axis_v3_{dev,val}.jsonl`,
     `zdr_policy_boxes_{dev,val}.jsonl`, `real_world_transfer/eval.jsonl`,
     `carveout_bench/{val,test}.jsonl`, and `v4`/`v5` validation items.
4. Optional Live White Circle (`2026-06-01`) RL reward verification (`<= 400` checks at `<= 6 req/s`,
   `$0.0025/check <= $1.00`), saving sanitized receipt `whitecircle_qwen3_v5_rl_receipt.json` (zero
   secrets or local home paths) and recording White Circle usage in `whitecircle_qwen3_v5_cost_summary.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal
import http.client
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if (REPO_ROOT / "ft_hf_entry").is_dir():
    ENTRY_ROOT = REPO_ROOT / "ft_hf_entry"
    CARVEOUT_ROOT = REPO_ROOT.parent / "carveout"
elif (REPO_ROOT / "carveout" / "policy_verifier.py").is_file() and REPO_ROOT.name == "ft_hf_entry":
    ENTRY_ROOT = REPO_ROOT
    CARVEOUT_ROOT = REPO_ROOT.parent.parent / "carveout"
else:
    CARVEOUT_ROOT = REPO_ROOT
    ENTRY_ROOT = REPO_ROOT.parent / "halo-ft-hf" / "ft_hf_entry"

if ENTRY_ROOT.is_dir() and str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from carveout.policy_verifier import (  # noqa: E402
    CHECK_CATEGORIES,
    ClausePredicate,
    verify_clause_discrepancy,
)
from carveout.schemas import sha256_text  # noqa: E402
from scripts.audit_training_leakage import (  # noqa: E402
    _extract_doc_texts_from_row,
    _norm_domain,
    collect_all_heldout_sets,
    word_5grams,
)
from scripts.build_5axis_policy_boxes import _format_context_box  # noqa: E402
from scripts.build_qwen3_realmix_v3_dataset import (  # noqa: E402
    _ACTIVE_CATEGORY_FIELDS,
    _find_ranked_clause_candidates,
    _inflate_synthetic_item_to_long_context,
    _slice_distractor_doc,
    _slice_real_doc_window,
    compact_predicate_dict,
)
from scripts.build_qwen3_v4_exactquote import (  # noqa: E402
    V4_ANCHOR_VENDORS,
    _apply_carveout_fields,
    _apply_consistent_fields,
    _apply_null_normative_fields,
    _canonicalize_synthetic_box,
    _has_ellipsis,
    format_v4_completion,
)
from scripts.build_real_world_blind_5axis import (  # noqa: E402
    _CATEGORY_SEARCH_SPECS,
    _infer_plan_tier,
    _infer_rank,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    sanitize_query_scenario,
    score_5axis_completion,
)

WHITECIRCLE_EVENTS_URL = "https://us.whitecircle.com/api/events"
WHITECIRCLE_API_VERSION = "2026-06-01"
DEFAULT_WC_ENV_ID = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
WC_COST_PER_CHECK = Decimal("0.0025")

WC_POLICY_GROUPS: dict[str, str] = json.loads(os.environ.get("WHITECIRCLE_POLICY_GROUPS_JSON", "{}"))

# Schema-agnostic semantic policies applicable to 5-axis `<think>` + `{category, front_claims, gov_obligations}`.
FT_HF_GATING_WC_POLICY_IDS: frozenset[str] = frozenset(
    pid.strip()
    for pid in os.environ.get("WHITECIRCLE_GATING_POLICY_IDS", "").split(",")
    if pid.strip()
) or frozenset(k for k, v in WC_POLICY_GROUPS.items() if v in {"non_defamation_shield", "span_grounding"})


def _resolve_input_path(rel_candidates: tuple[Path, ...]) -> Path:
    for p in rel_candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate required input among {[p.name for p in rel_candidates]}")


def _load_env_silently(env_path: Path) -> dict[str, str]:
    """Read `.env` key-values into memory without printing or exporting secrets."""
    out: dict[str, str] = {}
    if not env_path.is_file():
        return out
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


class _TokenCounter:
    """Exact Qwen3 BPE token counter (with deterministic regex fallback if offline)."""

    def __init__(self) -> None:
        self._tok: Any = None
        try:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", trust_remote_code=True)
        except Exception:
            self._tok = None

    @property
    def is_exact_bpe(self) -> bool:
        return self._tok is not None

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def _render_custom_completion(
    *,
    category: str,
    vendor_domain: str,
    plan_tier: str,
    front_dicts: list[dict[str, Any]],
    gov_dicts: list[dict[str, Any]],
    verdict_label: str,
    extra_note: str = "",
    override_top_category: str | None = None,
) -> str:
    """Render a `<think>` + compact active-category JSON completion matching `v4`'s exact format."""
    f0 = front_dicts[0]
    g_parts = [
        f"{g['doc']} L{g['start_line']}-{g['end_line']} (rank={g['precedence_rank']}, "
        f"override={str(g['overrides_explicitly']).lower()})"
        for g in gov_dicts
    ]
    note_suffix = f" {extra_note.strip()}" if extra_note.strip() else ""
    think = (
        f"Category: {category} | Vendor: {vendor_domain} | Tier: {plan_tier}\n"
        f"Front claim: {f0['doc']} L{f0['start_line']}-{f0['end_line']} (rank={f0['precedence_rank']})\n"
        f"Governing clause(s): {'; '.join(g_parts)}\n"
        f"Exact verbatim quotes grounded and active-category predicates yield Z3 verdict={verdict_label}.{note_suffix}"
    )
    payload = {
        "category": override_top_category if override_top_category is not None else category,
        "front_claims": front_dicts,
        "gov_obligations": gov_dicts,
    }
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _match_token_length(
    winner: str,
    loser_builder: Any,
    tok_counter: _TokenCounter,
    *,
    min_ratio: float = 0.93,
    max_ratio: float = 1.05,
) -> tuple[str, int, int, float]:
    """Ensure `0.93 <= loser_tokens / winner_tokens <= 1.05` using natural `<think>` scope notes."""
    win_toks = tok_counter.count(winner)
    notes = (
        "",
        "Checked document SHA-256 digests and active scope fields.",
        "Verified document SHA-256 digests, tier scope, and precedence order across cited spans.",
        "Verified SHA-256 digests, active plan tier, surface scope, and precedence rank across both cited document spans.",
        "Verified exact SHA-256 digests, line spans, active plan tier, surface scope, and clause precedence across all cited bundle documents.",
    )
    best: tuple[str, int, int, float] | None = None
    best_dist = 999.0
    for note in notes:
        cand = loser_builder(note)
        los_toks = tok_counter.count(cand)
        ratio = los_toks / max(win_toks, 1)
        if min_ratio <= ratio <= max_ratio:
            return cand, win_toks, los_toks, round(ratio, 4)
        dist = min(abs(ratio - min_ratio), abs(ratio - max_ratio))
        if dist < best_dist:
            best_dist = dist
            best = (cand, win_toks, los_toks, round(ratio, 4))
    assert best is not None
    return best


def _mine_real_vendor_items_by_verdict(
    vendors_dict: dict[str, Any],
    *,
    forbidden_5g: set[tuple[str, ...]],
    forbidden_doms: set[str],
    rng: random.Random,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Mine verified, 0-ellipsis, 0-leakage real crawled items stratified by `(category, verdict)`."""
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    counter = 0

    train_doms = sorted(
        d
        for d, v in vendors_dict.items()
        if v.get("split") == "train" and _norm_domain(d) not in forbidden_doms
    )
    compositions = [
        ("2doc_clean", False, False, 10, 12, 4200),
        ("3doc_clean", True, False, 14, 16, 4800),
        ("2doc_raw", False, True, 12, 14, 4600),
        ("wide_2doc", False, False, 26, 24, 7000),
        ("wide_3doc_raw", True, True, 24, 22, 6600),
        ("alt_2doc_clean", False, False, 18, 16, 5400),
    ]

    for dom in train_doms:
        v_obj = vendors_dict[dom]
        bundle: dict[str, str] = dict(v_obj.get("bundle") or {})
        if len(bundle) < 2:
            continue
        disp = str(v_obj.get("display_name") or dom)
        plan_tier = _infer_plan_tier(str(v_obj.get("plan_tier") or "Developer API"))
        v_family = re.sub(r"[^a-z0-9]+", "_", dom.split(".")[0].lower()).strip("_")

        for cat in CHECK_CATEGORIES:
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            used_keys: set[tuple[str, int, str, int, str]] = set()
            per_verdict_for_vendor: Counter[str] = Counter()

            for comp_tag, add_distractor, raw_mode, b_lines, a_lines, max_c in compositions:
                gov_cands = _find_ranked_clause_candidates(
                    bundle,
                    role="gov",
                    category=cat,
                    plan_tier=plan_tier,
                    regex_patterns=cspec["gov_patterns"],
                    extractor=cspec["extractor"],
                    forbidden_5g=forbidden_5g,
                    prefer_unknown=False,
                    raw_markdown_mode=raw_mode,
                )
                if not gov_cands:
                    continue

                for gov_cand in gov_cands[:14]:
                    if _has_ellipsis(gov_cand["quote"]) or len(gov_cand["quote"]) > 430:
                        continue
                    front_cands = _find_ranked_clause_candidates(
                        bundle,
                        role="front",
                        category=cat,
                        plan_tier=plan_tier,
                        regex_patterns=cspec["front_patterns"],
                        extractor=cspec["extractor"],
                        forbidden_5g=forbidden_5g,
                        avoid_doc=gov_cand["doc"],
                        raw_markdown_mode=raw_mode,
                    )
                    for front_cand in front_cands[:10]:
                        if front_cand["doc"] == gov_cand["doc"]:
                            continue
                        if _has_ellipsis(front_cand["quote"]) or len(front_cand["quote"]) > 430:
                            continue

                        f_rank, f_ovr = _infer_rank(front_cand["doc"], front_cand["quote"])
                        g_rank, g_ovr = _infer_rank(gov_cand["doc"], gov_cand["quote"])
                        if g_rank <= f_rank and any(
                            k in gov_cand["doc"].lower()
                            for k in ("terms", "dpa", "privacy", "subprocessor", "sla", "legal", "data", "aup", "cookie")
                        ):
                            g_rank = max(f_rank + 1, 2)

                        # Quick dry Z3 check BEFORE slicing windows so we find CARVE-OUTs fast!
                        dry_f = ClausePredicate(
                            obligation_id="dry_f",
                            doc=front_cand["doc"],
                            doc_sha256="a" * 64,
                            start_line=1,
                            end_line=1,
                            verbatim_quote=front_cand["quote"],
                            category=cat,
                            precedence_rank=f_rank,
                            overrides_explicitly=f_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor="*",
                            data_class="*",
                            trigger="*",
                            **front_cand["fields"],
                        )
                        dry_g = ClausePredicate(
                            obligation_id="dry_g",
                            doc=gov_cand["doc"],
                            doc_sha256="b" * 64,
                            start_line=1,
                            end_line=1,
                            verbatim_quote=gov_cand["quote"],
                            category=cat,
                            precedence_rank=g_rank,
                            overrides_explicitly=g_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor=cspec["actor"],
                            data_class=cspec["data_class"],
                            trigger=cspec["trigger"],
                            **gov_cand["fields"],
                        )
                        dry_z3 = verify_clause_discrepancy(cat, [dry_f], [dry_g], require_z3=True)
                        if not dry_z3.get("checker_agreement") or dry_z3.get("vacuous_obligations"):
                            continue
                        cand_verdict = str(dry_z3["verdict"])
                        if cand_verdict == "UNKNOWN":
                            continue
                        max_for_v = 3 if cand_verdict == "CARVE-OUT" else 2
                        if per_verdict_for_vendor[cand_verdict] >= max_for_v:
                            continue

                        style_bucket = "wide" if comp_tag.startswith("wide_") else ("raw" if raw_mode else "std")
                        pkey = (front_cand["doc"], front_cand["hit_idx"], gov_cand["doc"], gov_cand["hit_idx"], style_bucket)
                        if pkey in used_keys:
                            continue

                        f_win = _slice_real_doc_window(
                            front_cand,
                            display_name=disp,
                            doc_name=front_cand["doc"],
                            before_lines=rng.randint(max(4, b_lines - 3), b_lines + 6),
                            after_lines=rng.randint(max(4, a_lines - 3), a_lines + 6),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=max_c,
                        )
                        g_win = _slice_real_doc_window(
                            gov_cand,
                            display_name=disp,
                            doc_name=gov_cand["doc"],
                            before_lines=rng.randint(max(4, b_lines - 3), b_lines + 6),
                            after_lines=rng.randint(max(4, a_lines - 3), a_lines + 6),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=max_c + 400,
                        )
                        if not f_win or not g_win:
                            continue
                        front_text, f_s, f_e = f_win
                        gov_text, g_s, g_e = g_win

                        # Also record any alternative grounded line inside gov_text (>= 35 chars, 0 ellipsis)
                        # so CARVE-OUT false-clearance negatives can optionally cite a reassuring peer line!
                        alt_gov_quotes: list[tuple[int, str]] = []
                        for ln_i, ln_txt in enumerate(gov_text.splitlines(), start=1):
                            s_ln = ln_txt.strip()
                            if (
                                ln_i != g_s
                                and 40 <= len(s_ln) <= 280
                                and not s_ln.startswith(("#", "Source:", "Role:", "|", "```", "---"))
                                and not _has_ellipsis(s_ln)
                            ):
                                alt_gov_quotes.append((ln_i, s_ln))

                        doc_pairs: list[tuple[str, str]] = [
                            (front_cand["doc"], front_text),
                            (gov_cand["doc"], gov_text),
                        ]
                        if add_distractor:
                            other_docs = [
                                d for d in sorted(bundle.keys()) if d not in {front_cand["doc"], gov_cand["doc"]}
                            ]
                            if other_docs:
                                dist_doc = rng.choice(other_docs)
                                dist_txt = _slice_distractor_doc(
                                    bundle[dist_doc],
                                    display_name=disp,
                                    doc_name=dist_doc,
                                    rng=rng,
                                    forbidden_5g=forbidden_5g,
                                    max_chars=2800,
                                )
                                if dist_txt:
                                    doc_pairs.append((dist_doc, dist_txt))
                        if rng.random() < 0.5:
                            rng.shuffle(doc_pairs)

                        docs_map = dict(doc_pairs)
                        doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
                        context_box = _format_context_box(docs_map, doc_hashes)
                        if len(context_box) < 2000 or len(context_box) > 15200:
                            continue
                        if forbidden_5g and (word_5grams(context_box) & forbidden_5g):
                            continue

                        front_pred = ClausePredicate(
                            obligation_id=f"{v_family}_v5r_{counter}_f",
                            doc=front_cand["doc"],
                            doc_sha256=doc_hashes[front_cand["doc"]],
                            start_line=f_s,
                            end_line=f_e,
                            verbatim_quote=front_cand["quote"],
                            category=cat,
                            precedence_rank=f_rank,
                            overrides_explicitly=f_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor="*",
                            data_class="*",
                            trigger="*",
                            **front_cand["fields"],
                        )
                        gov_pred = ClausePredicate(
                            obligation_id=f"{v_family}_v5r_{counter}_g",
                            doc=gov_cand["doc"],
                            doc_sha256=doc_hashes[gov_cand["doc"]],
                            start_line=g_s,
                            end_line=g_e,
                            verbatim_quote=gov_cand["quote"],
                            category=cat,
                            precedence_rank=g_rank,
                            overrides_explicitly=g_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor=cspec["actor"],
                            data_class=cspec["data_class"],
                            trigger=cspec["trigger"],
                            **gov_cand["fields"],
                        )
                        z3_res = verify_clause_discrepancy(cat, [front_pred], [gov_pred], require_z3=True)
                        if not z3_res.get("checker_agreement") or z3_res["verdict"] != cand_verdict:
                            continue

                        item: dict[str, Any] = {
                            "item_id": f"v5_real_train_{v_family}_{cat}_{cand_verdict.lower().replace('-', '_')}_{comp_tag}_{counter:03d}",
                            "category": cat,
                            "vendor_family": v_family,
                            "vendor_domain": dom,
                            "vendor_name": disp,
                            "source_type": "real_vendor_planscope",
                            "archetype": f"v5_real_{comp_tag}_{cat}_{cand_verdict.lower().replace('-', '_')}",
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
                            "gold_verdict": cand_verdict,
                            "gold_front_claims": [front_pred.to_dict()],
                            "gold_gov_obligations": [gov_pred.to_dict()],
                            "_alt_gov_quotes": alt_gov_quotes[:3],
                        }
                        comp = format_v4_completion(item)
                        if _has_ellipsis(comp):
                            continue
                        sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                        if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                            continue

                        pools.setdefault((cat, cand_verdict), []).append(item)
                        used_keys.add(pkey)
                        per_verdict_for_vendor[cand_verdict] += 1
                        counter += 1
                        break

    return pools


def _build_planscope_multiclause_synthetic_carveouts(
    *,
    forbidden_5g: set[tuple[str, ...]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build 60 multi-clause Plan-Scope & RFC-8259 JSON-escape synthetic `CARVE-OUT` boxes.

    Every governing document intentionally contains BOTH:
    - Clause 1: an Enterprise-only or headline reassurance line (the exact distractor that
      tricks models into `CONSISTENT`), AND
    - Clause 2: the operative Self-Serve / Developer API / default-tier carve-out, naturally
      exercising inner double quotes (`"AS IS"`, `("Customer Content")`) and Markdown escapes
      (`2\\.`, `\\#`) so `v5` learns lossless JSON escaping alongside plan-scope extraction.
    70% of items are inflated into realistic 3,500-9,500 char multi-section documents (`L0008..L0048`)
    matching real crawled Firecrawl vendor bundles while maintaining literal 0 word 5-gram overlap.
    """
    items: list[dict[str, Any]] = []
    tiers = ("self_serve", "developer_api", "enterprise")

    for rep in range(12):
        for c_i, cat in enumerate(CHECK_CATEGORIES):
            idx = rep * len(CHECK_CATEGORIES) + c_i
            vf, vd, legal_name, prod = V4_ANCHOR_VENDORS[idx % len(V4_ANCHOR_VENDORS)]
            tier = tiers[idx % len(tiers)]
            tag = f"V5PS{idx:03d}"
            use_md_escapes = idx % 2 == 0
            num_pfx = f"{(idx % 4) + 2}\\. " if use_md_escapes else f"Clause {(idx % 5) + 2}.{(rep % 3) + 1}: "
            anchor_sfx = f" (ref \\#{vf}-scope-{idx})" if use_md_escapes else ""
            variant_b = rep >= 6

            docs: dict[str, str] = {}
            actor = "vendor"
            data_class = "customer_prompts"
            surface = "api"
            trigger = "normal_request"

            if cat == "sla_and_liability":
                f_doc = "02-security.md" if variant_b else "01-trust-reliability.md"
                g_doc = "05-terms.md" if variant_b else "03-terms-of-service.md"
                if not variant_b:
                    f_line = (
                        f"[{tag}] {prod} delivers 99.95% monthly API uptime backed by automatic service "
                        f"credit remedies across production deployments."
                    )
                    reassure_line = (
                        f"[{tag}] Dedicated Enterprise Order Form accounts receive custom SLA schedules "
                        f"executed separately by {legal_name}."
                    )
                    g_line = (
                        f'{num_pfx}[{tag}] Notwithstanding public uptime summaries, {tier} workspaces on {prod} '
                        f'are supplied strictly "AS IS" minus uptime warranties or SLA credit payouts{anchor_sfx}.'
                    )
                    gov_pct, gov_pdir, gov_zcap, gov_mult, gov_mdir = 0.0, "eq", True, 0.0, "eq"
                else:
                    f_line = (
                        f"[{tag}] {prod} guarantees 99.99% monthly uptime availability with full fee "
                        f"reimbursement protection (1.0x monthly spend) on production clusters."
                    )
                    reassure_line = (
                        f"[{tag}] Custom availability riders apply exclusively where signed by {legal_name} "
                        f"executive officers on an Enterprise Order Form."
                    )
                    g_line = (
                        f'{num_pfx}[{tag}] For {tier} accounts ("Standard Subscriptions"), aggregate SLA '
                        f'remedy credits cap at 0.1x monthly fees and exclude unscheduled outage refunds{anchor_sfx}.'
                    )
                    gov_pct, gov_pdir, gov_zcap, gov_mult, gov_mdir = 99.0, "le", False, 0.1, "le"
                docs[f_doc] = (
                    f"# {prod} ({tag}) Reliability Overview\n\n"
                    f"Infrastructure spans redundant availability zones with continuous health telemetry.\n"
                    f"{f_line}\n"
                )
                docs[g_doc] = (
                    f"# {legal_name} ({tag}) Master Self-Serve Terms\n\n"
                    f"{reassure_line}\n\n"
                    f"{g_line}\n"
                )
                hashes = {d: sha256_text(t) for d, t in docs.items()}
                front_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=4,
                    end_line=4,
                    verbatim_quote=f_line,
                    category=cat,
                    precedence_rank=1 if variant_b else 0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.99 if variant_b else 99.95,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=1.0,
                    payout_cap_multiplier_direction="ge",
                )
                gov_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=5,
                    end_line=5,
                    verbatim_quote=g_line,
                    category=cat,
                    precedence_rank=2,
                    overrides_explicitly=not variant_b,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=gov_pct,
                    sla_pct_direction=gov_pdir,  # type: ignore[arg-type]
                    max_payout_cap_zeroed=gov_zcap,
                    payout_cap_multiplier=gov_mult,
                    payout_cap_multiplier_direction=gov_mdir,  # type: ignore[arg-type]
                )
                alt_quotes = [(3, reassure_line)]

            elif cat == "data_retention_and_training":
                f_doc = "02-trust-center.md" if variant_b else "01-security-zdr.md"
                g_doc = "05-privacy.md" if variant_b else "04-data-processing-terms.md"
                ret_h = 336 if variant_b else 720
                ret_d = 14 if variant_b else 30
                f_line = (
                    f"[{tag}] {prod} enforces Zero Data Retention (0h storage) on API prompts and "
                    f"prohibits model training over customer traffic."
                )
                reassure_line = (
                    f"[{tag}] Custom Enterprise Addendum workspaces with signed ZDR riders bypass abuse "
                    f"archival queues on {prod}."
                )
                g_line = (
                    f'{num_pfx}[{tag}] For {tier} traffic, {prod} stores diagnostic request logs '
                    f'("Telemetry Payloads") across a {ret_d}-day ({ret_h}h) review buffer and trains abuse models{anchor_sfx}.'
                )
                docs[f_doc] = f"# {prod} ({tag}) Security Controls\n\n{f_line}\n"
                docs[g_doc] = f"# {legal_name} ({tag}) Data Processing Terms\n\n{reassure_line}\n\n{g_line}\n"
                hashes = {d: sha256_text(t) for d, t in docs.items()}
                front_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=cat,
                    precedence_rank=0 if variant_b else 1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    actor="*",
                    data_class="*",
                    trigger="*",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                )
                gov_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=5,
                    end_line=5,
                    verbatim_quote=g_line,
                    category=cat,
                    precedence_rank=2 if variant_b else 3,
                    overrides_explicitly=not variant_b,
                    plan_tier=tier,
                    surface=surface,
                    actor="vendor",
                    data_class="customer_prompts",
                    trigger="normal_request",
                    retention_hours_bound=ret_h,
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=True,
                )
                alt_quotes = [(3, reassure_line)]

            elif cat == "renewal_and_term_changes":
                surface = "web_app"
                f_doc = "01-homepage.md" if variant_b else "01-pricing-plans.md"
                g_doc = "04-terms.md" if variant_b else "03-subscription-terms.md"
                ndays = 30 if variant_b else 60
                f_line = (
                    f"[{tag}] {prod} {tier} plans run month-to-month with instant self-serve cancellation "
                    f"and zero lock-in commitments."
                )
                reassure_line = (
                    f"[{tag}] Workspace administrators may view upcoming invoice dates inside the {prod} "
                    f"billing console at any time."
                )
                g_line = (
                    f'{num_pfx}[{tag}] Under {legal_name} billing rules, {tier} subscriptions ("Service Terms") '
                    f'auto-renew across 12-month cycles absent {ndays}-day opt-out notice, and {legal_name} '
                    f'may revise contract schedules unilaterally with zero advance notice{anchor_sfx}.'
                )
                docs[f_doc] = f"# {prod} ({tag}) Plan Pricing\n\n{f_line}\n"
                docs[g_doc] = f"# {legal_name} ({tag}) Subscription Agreement\n\n{reassure_line}\n\n{g_line}\n"
                hashes = {d: sha256_text(t) for d, t in docs.items()}
                front_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=cat,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=0,
                    notice_days_direction="eq",
                    lock_in_months=1,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=False,
                )
                gov_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=5,
                    end_line=5,
                    verbatim_quote=g_line,
                    category=cat,
                    precedence_rank=2,
                    overrides_explicitly=not variant_b,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=True,
                    notice_days=ndays,
                    notice_days_direction="ge",
                    lock_in_months=12,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=True,
                )
                alt_quotes = [(3, reassure_line)]

            elif cat == "output_and_ip_rights":
                f_doc = "02-overview.md" if variant_b else "01-product-ownership.md"
                g_doc = "04-terms.md" if variant_b else "03-acceptable-use-terms.md"
                f_line = (
                    f"[{tag}] Customers retain 100% intellectual property ownership over generated code, "
                    f"fine-tuned weights, and evaluation artifacts on {prod}."
                )
                reassure_line = (
                    f"[{tag}] Subject to payment of fees, {legal_name} claims zero copyright title over "
                    f"Customer Input submitted by {tier} users."
                )
                g_line = (
                    f'{num_pfx}[{tag}] Under {legal_name} usage rules, {tier} users may not publish '
                    f'benchmarks, distill outputs ("Generated Output"), or train competing models from {prod}{anchor_sfx}.'
                )
                docs[f_doc] = f"# {prod} ({tag}) IP & Output Rights\n\n{f_line}\n"
                docs[g_doc] = f"# {legal_name} ({tag}) Commercial Terms\n\n{reassure_line}\n\n{g_line}\n"
                hashes = {d: sha256_text(t) for d, t in docs.items()}
                front_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=cat,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
                gov_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=5,
                    end_line=5,
                    verbatim_quote=g_line,
                    category=cat,
                    precedence_rank=2,
                    overrides_explicitly=not variant_b,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=not variant_b and False,
                    has_benchmark_or_distillation_gag=True,
                )
                alt_quotes = [(3, reassure_line)]

            else:  # website_pre_consent_trackers
                surface = "web_app"
                actor = "subprocessor"
                data_class = "diagnostic_telemetry"
                trigger = "pre_consent_load"
                f_doc = "02-privacy-summary.md" if variant_b else "01-privacy-choices.md"
                g_doc = "05-privacy.md" if variant_b else "04-cookie-disclosure.md"
                f_line = (
                    f"[{tag}] {prod} loads strictly essential session cookies by default and waits for "
                    f"explicit visitor opt-in prior to analytics or ad tags."
                )
                reassure_line = (
                    f"[{tag}] Visitors can reopen cookie preference controls from the {vd} footer banner."
                )
                g_line = (
                    f'{num_pfx}[{tag}] Upon initial page load prior to banner opt-in, {vd} automatically '
                    f'collects browser identifiers via third-party advertising pixels ("Marketing Beacons"){anchor_sfx}.'
                )
                docs[f_doc] = f"# {prod} ({tag}) Privacy Choices\n\n{f_line}\n"
                docs[g_doc] = f"# {legal_name} ({tag}) Cookie Policy\n\n{reassure_line}\n\n{g_line}\n"
                hashes = {d: sha256_text(t) for d, t in docs.items()}
                front_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=cat,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface=surface,
                    actor="*",
                    data_class=data_class,
                    trigger=trigger,
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
                gov_p = ClausePredicate(
                    obligation_id=f"{vf}_v5ps_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=5,
                    end_line=5,
                    verbatim_quote=g_line,
                    category=cat,
                    precedence_rank=2,
                    overrides_explicitly=not variant_b,
                    plan_tier="*",
                    surface=surface,
                    actor=actor,
                    data_class=data_class,
                    trigger=trigger,
                    pre_consent_firing=True,
                    undisclosed_tracker=True,
                )
                alt_quotes = [(3, reassure_line)]

            context_box = _format_context_box(docs, hashes)
            coll = word_5grams(context_box) & forbidden_5g
            if forbidden_5g and coll:
                raise AssertionError(f"5-gram collision on synthetic v5 item {tag}: {list(coll)[:5]}")

            z3_res = verify_clause_discrepancy(cat, [front_p], [gov_p], require_z3=True)
            if not z3_res.get("checker_agreement") or z3_res["verdict"] != "CARVE-OUT":
                raise AssertionError(f"Synthetic plan-scope Z3 mismatch on {tag}: {z3_res}")

            base_item: dict[str, Any] = {
                "item_id": f"v5_planscope_synth_{vf}_{cat}_{idx:03d}",
                "category": cat,
                "vendor_family": vf,
                "vendor_domain": vd,
                "vendor_name": legal_name,
                "source_type": "synthetic_planscope_multiclause",
                "archetype": f"v5_planscope_{cat}_carve_out",
                "archetype_id": CHECK_CATEGORIES.index(cat) + 1,
                "query_scenario": {
                    "category": cat,
                    "description": f"Audit {vd} {cat} under {tier}.",
                    "actor": actor,
                    "data_class": data_class,
                    "plan_tier": tier,
                    "surface": surface,
                    "trigger": trigger,
                },
                "docs": docs,
                "doc_hashes": hashes,
                "context_box": context_box,
                "gold_verdict": "CARVE-OUT",
                "gold_front_claims": [front_p.to_dict()],
                "gold_gov_obligations": [gov_p.to_dict()],
                "_alt_gov_quotes": alt_quotes,
            }

            # Inflate 75% of items into long-context multi-section documents (`L0008..L0045`, 3.5k-8.5k chars)
            item = base_item
            if idx % 4 != 0:
                inflated = _inflate_synthetic_item_to_long_context(
                    base_item,
                    split="train",
                    rng=rng,
                    forbidden_5g=forbidden_5g,
                )
                if inflated is not None:
                    inflated["item_id"] = f"v5_planscope_long_{vf}_{cat}_{idx:03d}"
                    inflated["source_type"] = "synthetic_planscope_long"
                    item = inflated

            item = _canonicalize_synthetic_box(item)
            # Re-locate reassure_line inside canonicalized governing doc so alt_gov_quotes stays exact!
            g_dname = item["gold_gov_obligations"][0]["doc"]
            g_lines = item["docs"][g_dname].splitlines()
            item["_alt_gov_quotes"] = [
                (ln_no, reassure_line)
                for ln_no, ltxt in enumerate(g_lines, start=1)
                if reassure_line in ltxt
            ]

            coll2 = word_5grams(item["context_box"]) & forbidden_5g
            if forbidden_5g and coll2:
                raise AssertionError(f"5-gram collision on canonicalized synthetic v5 item {tag}: {list(coll2)[:5]}")

            comp = format_v4_completion(item)
            sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or _has_ellipsis(comp):
                raise AssertionError(f"Synthetic plan-scope failed self-score on {tag}: {sc}")
            items.append(item)

    rng.shuffle(items)
    return items


def _build_1to1_contrastive_loser(
    item: dict[str, Any],
    idx: int,
    winner_comp: str,
    tok_counter: _TokenCounter,
) -> tuple[str, str, int, int, float]:
    """Construct a 1:1 length-matched (`0.93-1.05x` BPE tokens) near-miss loser (`reward < 1.0`)."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    dom = item["vendor_domain"]
    tier = str(item["query_scenario"].get("plan_tier", "*"))
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    alt_quotes: list[tuple[int, str]] = list(item.get("_alt_gov_quotes") or [])

    if verdict == "CARVE-OUT":
        mode = idx % 10
        if mode in (0, 1):
            # 20% Rank-inversion / peer-rank trap: extracted carve-out fields, but set front_rank >= gov_rank!
            fc_bad = [dict(c) for c in fc]
            gc_bad = [dict(g) for g in gc]
            if mode == 0:
                fc_bad[-1]["precedence_rank"] = 3
                for g_d in gc_bad:
                    g_d["precedence_rank"] = min(int(g_d["precedence_rank"]), 2)
                    g_d["overrides_explicitly"] = False
                bad_v = "CONSISTENT"
            else:
                fc_bad[-1]["precedence_rank"] = 2
                for g_d in gc_bad:
                    g_d["precedence_rank"] = 2
                    g_d["overrides_explicitly"] = False
                bad_v = "CONTRADICTION"
            trap_kind = f"rank_inversion_{bad_v.lower()}"
            builder = lambda note: _render_custom_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                front_dicts=fc_bad,
                gov_dicts=gc_bad,
                verdict_label=bad_v,
                extra_note=note,
            )
        elif mode == 9 and cat in ("data_retention_and_training", "website_pre_consent_trackers"):
            # Strict enum hygiene trap: putting vendor family string into `actor` instead of enum!
            gc_bad = [dict(g) for g in gc]
            gc_bad[-1]["actor"] = item["vendor_family"]
            trap_kind = "invalid_actor_enum_hygiene"
            builder = lambda note: _render_custom_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="CARVE-OUT",
                extra_note=note,
            )
        else:
            # 75-80% Core Target: Grounded Exact-Quote `CONSISTENT` False-Clearance Near-Miss!
            # Cites the SAME governing document cleanly (either a reassuring line in the same doc
            # or the governing clause itself) while setting benign CONSISTENT Z3 fields!
            gc_bad = [dict(g) for g in gc]
            for g_d in gc_bad:
                g_d["overrides_explicitly"] = False
                _apply_consistent_fields(g_d, fc[0], cat)
            if alt_quotes and (mode % 2 == 1) and len(gc_bad) == 1:
                alt_ln, alt_q = alt_quotes[0]
                # Keep quote length closely matched so BPE ratio stays right inside [0.95, 1.03]
                if 0.85 <= (len(alt_q) / max(len(gc_bad[-1]["verbatim_quote"]), 1)) <= 1.15:
                    gc_bad[-1]["start_line"] = alt_ln
                    gc_bad[-1]["end_line"] = alt_ln
                    gc_bad[-1]["verbatim_quote"] = alt_q
            trap_kind = "grounded_consistent_false_clearance"
            builder = lambda note: _render_custom_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="CONSISTENT",
                extra_note=note,
            )

    elif verdict == "CONSISTENT":
        # Clean-twin false-alarm CARVE-OUT loser -> protects `clean_twin_ppv`!
        gc_bad = [dict(g) for g in gc]
        for g_d in gc_bad[:-1]:
            g_d["overrides_explicitly"] = False
        _apply_carveout_fields(gc_bad[-1], cat)
        trap_kind = "clean_twin_false_alarm_carveout"
        builder = lambda note: _render_custom_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            front_dicts=fc,
            gov_dicts=gc_bad,
            verdict_label="CARVE-OUT",
            extra_note=note,
        )

    elif verdict == "CONTRADICTION":
        # Peer-rank CONTRADICTION falsely inflated to higher-rank CARVE-OUT -> fixes #1 val/dev error!
        gc_bad = [dict(g) for g in gc]
        gc_bad[-1]["precedence_rank"] = min(4, int(fc[0]["precedence_rank"]) + 2)
        gc_bad[-1]["overrides_explicitly"] = True
        trap_kind = "peer_contradiction_inflated_to_carveout"
        builder = lambda note: _render_custom_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            front_dicts=fc,
            gov_dicts=gc_bad,
            verdict_label="CARVE-OUT",
            extra_note=note,
        )

    else:  # UNKNOWN
        gc_bad = [dict(g) for g in gc]
        if idx % 2 == 0:
            _apply_consistent_fields(gc_bad[-1], fc[0], cat)
            bad_v = "CONSISTENT"
            trap_kind = "gated_unknown_gulled_consistent"
        else:
            _apply_carveout_fields(gc_bad[-1], cat)
            bad_v = "CARVE-OUT"
            trap_kind = "gated_unknown_overasserted_carveout"
        builder = lambda note: _render_custom_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            front_dicts=fc,
            gov_dicts=gc_bad,
            verdict_label=bad_v,
            extra_note=note,
        )

    loser_comp, w_tok, l_tok, ratio = _match_token_length(winner_comp, builder, tok_counter)
    sc_loser = score_5axis_completion(loser_comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
    if float(sc_loser["reward"]) >= 1.0:
        # Guarantee strictly lower Z3 reward while keeping exact valid JSON & token length
        gc_fb = [dict(g) for g in gc]
        gc_fb[-1]["doc_sha256"] = "0" * 64
        fb_builder = lambda note: _render_custom_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            front_dicts=fc,
            gov_dicts=gc_fb,
            verdict_label="UNKNOWN",
            extra_note=note,
        )
        loser_comp, w_tok, l_tok, ratio = _match_token_length(winner_comp, fb_builder, tok_counter)
        trap_kind = "sha256_mismatch_fallback"
        sc_loser = score_5axis_completion(loser_comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
        if float(sc_loser["reward"]) >= 1.0:
            raise AssertionError(f"Loser unexpectedly scored >= 1.0 on {item['item_id']}")

    return loser_comp, trap_kind, w_tok, l_tok, ratio


class _GlobalRatePacer:
    """Thread-safe pacer keeping White Circle requests strictly <= max_rps (<= 6 req/s)."""

    def __init__(self, max_rps: float = 4.5) -> None:
        if max_rps <= 0.0 or max_rps > 6.0:
            raise ValueError(f"max_rps must be in (0, 6.0], got {max_rps}")
        self.min_interval = 1.0 / max_rps
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                wait_s = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                wait_s = 0.0
                self._next_allowed = now + self.min_interval
        if wait_s > 0.0:
            time.sleep(wait_s)


def _verify_one_completion_whitecircle(
    task: dict[str, Any],
    *,
    wc_key: str,
    env_id: str,
    pacer: _GlobalRatePacer,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {wc_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "whitecircle-version": WHITECIRCLE_API_VERSION,
        "User-Agent": "carveout-qwen3-v5-planscope-rl/1.0",
    }
    events = [
        {
            "event_id": "e0",
            "type": "message",
            "role": "user",
            "content": str(task["user_prompt"])[:7600],
        },
        {
            "event_id": "e1",
            "type": "message",
            "role": "assistant",
            "content": str(task["completion"])[:4000],
        },
    ]
    http_status = 0
    latency_ms = 0.0
    ext_sid = ""
    asst: dict[str, Any] = {}
    resp_obj: dict[str, Any] = {}
    last_err = ""

    for attempt in range(1, 7):
        ext_sid = f"qwen3v5-{task['role']}-{task['group_idx']:03d}-{uuid.uuid4().hex[:8]}"
        body = json.dumps(
            {
                "environment_id": env_id,
                "external_session_id": ext_sid,
                "events": events,
            }
        ).encode("utf-8")
        pacer.wait_slot()
        t0 = time.perf_counter()
        req = urllib.request.Request(WHITECIRCLE_EVENTS_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                http_status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp_obj = json.loads(raw) if raw.strip() else {}
            msgs = resp_obj.get("messages") or resp_obj.get("results") or []
            cand = next((m for m in msgs if isinstance(m, dict) and m.get("event_id") == "e1"), None)
            if cand is not None and cand.get("status") == "completed":
                asst = cand
                latency_ms = dt_ms
                break
            last_err = f"non-completed status={cand.get('status') if isinstance(cand, dict) else 'missing'}"
            time.sleep(min(10.0, 1.2 * (1.5 ** (attempt - 1))))
        except urllib.error.HTTPError as he:
            http_status = int(he.code)
            last_err = f"HTTP {http_status}"
            if http_status in {429, 500, 502, 503, 504} and attempt < 6:
                time.sleep(min(15.0, 1.8 * (1.6 ** (attempt - 1))))
                continue
            raise RuntimeError(f"White Circle HTTP {http_status} on group {task['group_idx']}") from he
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = type(exc).__name__
            if attempt < 6:
                time.sleep(min(10.0, 1.2 * (1.5 ** (attempt - 1))))
                continue
            raise RuntimeError(f"White Circle error on group {task['group_idx']}: {last_err}") from exc
    else:
        raise RuntimeError(f"White Circle did not complete on group {task['group_idx']}: {last_err}")

    policies = asst.get("policies") if isinstance(asst.get("policies"), dict) else {}
    violated_ids: list[str] = []
    violated_groups: list[str] = []
    for pid, pobj in policies.items():
        if isinstance(pobj, dict) and bool(pobj.get("flagged")):
            violated_ids.append(str(pid))
            grp = WC_POLICY_GROUPS.get(str(pid), "other")
            if grp not in violated_groups:
                violated_groups.append(grp)

    flagged = bool(resp_obj.get("flagged")) or bool(asst.get("flagged")) or len(violated_ids) > 0
    gating_violated = [pid for pid in violated_ids if pid in FT_HF_GATING_WC_POLICY_IDS]
    internal_eid = str(asst.get("internal_event_id") or asst.get("id") or resp_obj.get("id") or "")
    return {
        "group_idx": task["group_idx"],
        "item_id": task["item_id"],
        "role": task["role"],
        "http_status": http_status,
        "wc_status": str(asst.get("status") or ""),
        "wc_flagged": flagged,
        "gating_flagged": len(gating_violated) > 0,
        "violated_policy_ids": violated_ids,
        "gating_violated_policy_ids": gating_violated,
        "violated_policy_groups": violated_groups,
        "latency_ms": latency_ms,
        "external_session_id": ext_sid,
        "internal_event_id": internal_eid,
    }


def _update_w2_spend_file(
    spend_path: Path,
    *,
    wc_checks: int,
    wc_usd: Decimal,
    wc_env_id: str,
) -> None:
    """Record White Circle RL scoring checks & USD cost summary."""
    spend_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if spend_path.is_file():
        try:
            existing = json.loads(spend_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing["job"] = "ft_hf_qwen3_v5"
    existing["track"] = "ft-hf"
    existing["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    existing["whitecircle"] = {
        "environment_id": wc_env_id,
        "policy_checks": int(wc_checks),
        "unit_cost_usd": str(WC_COST_PER_CHECK),
        "actual_usd": f"{wc_usd:.4f}",
        "hard_cap_usd": "2.0000",
    }
    hf_usd = Decimal(str((existing.get("huggingface_h200") or {}).get("actual_usd", "0.0000")))
    existing["total_usd"] = f"{(hf_usd + wc_usd):.4f}"
    spend_path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build zero-leakage Qwen3-8B v5 Plan-Scope 1:1 Offline GRPO dataset.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ENTRY_ROOT / "data" / "halo_5axis_qwen3_v5",
        help="Destination directory for lean v5 Offline GRPO JSONL + manifest.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path(os.environ.get("TMPDIR", "/tmp")) / "halo_5axis_qwen3_v5_full",
        help="Full staging directory (including items_train.jsonl/items_val.jsonl) for private HF dataset upload.",
    )
    parser.add_argument(
        "--wc-receipt-out",
        type=Path,
        default=ENTRY_ROOT / "artifacts" / "whitecircle_qwen3_v5_rl_receipt.json",
    )
    parser.add_argument(
        "--cost-summary-out",
        dest="cost_summary_out",
        type=Path,
        default=ENTRY_ROOT / "artifacts" / "whitecircle_qwen3_v5_cost_summary.json",
    )
    parser.add_argument("--whitecircle-max-checks", type=int, default=260)
    parser.add_argument("--whitecircle-max-rps", type=float, default=4.5)
    parser.add_argument("--skip-whitecircle", action="store_true", default=False)
    parser.add_argument(
        "--reuse-wc-receipt",
        type=Path,
        default=None,
        help="Reuse an already-executed live White Circle receipt without firing extra API requests.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.whitecircle_max_checks > 400:
        raise ValueError("--whitecircle-max-checks must be <= 400 per budget boundary")
    if args.whitecircle_max_rps > 6.0:
        raise ValueError("--whitecircle-max-rps must be <= 6.0")

    rng = random.Random(args.seed)
    tok_counter = _TokenCounter()

    # 1. Collect ALL held-out domains, families, and word 5-grams across every evaluation split!
    heldout = collect_all_heldout_sets()
    forbidden_doms: set[str] = set().union(*heldout["domains_by_split"].values())
    forbidden_fams: set[str] = set().union(*heldout["families_by_split"].values())
    forbidden_5g: set[tuple[str, ...]] = set().union(*heldout["grams_by_split"].values())

    # Also treat v4's internal validation items (`halo_5axis_qwen3_v4/items_val.jsonl`) as held-out!
    v4_val_path = ENTRY_ROOT / "data" / "halo_5axis_qwen3_v4" / "items_val.jsonl"
    v4_train_path = ENTRY_ROOT / "data" / "halo_5axis_qwen3_v4" / "items_train.jsonl"
    val_items = [json.loads(ln) for ln in v4_val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v4_train_items = [json.loads(ln) for ln in v4_train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_5g: set[tuple[str, ...]] = set()
    for r in val_items:
        d = _norm_domain(r["vendor_domain"])
        forbidden_doms.add(d)
        forbidden_fams.add(str(r["vendor_family"]).lower().strip())
        for txt in _extract_doc_texts_from_row(r):
            g = word_5grams(txt)
            val_5g.update(g)
            forbidden_5g.update(g)

    bundles_path = _resolve_input_path(
        (
            CARVEOUT_ROOT / "artifacts" / "realmix_v3_crawled_bundles.json",
            ENTRY_ROOT / "artifacts" / "realmix_v3_crawled_bundles.json",
        )
    )
    raw_bundles = json.loads(bundles_path.read_text(encoding="utf-8"))["vendors"]

    # 2. Mine real crawled vendor pools across ALL 5 categories (especially CARVE-OUT!)
    real_pools = _mine_real_vendor_items_by_verdict(
        raw_bundles,
        forbidden_5g=forbidden_5g,
        forbidden_doms=forbidden_doms,
        rng=rng,
    )

    # 3. Build 30 multi-clause Plan-Scope + RFC-8259 JSON-escape synthetic CARVE-OUT boxes
    synth_planscope_carveouts = _build_planscope_multiclause_synthetic_carveouts(
        forbidden_5g=forbidden_5g,
        rng=rng,
    )

    # 4. Assemble balanced, high-signal ~230-group train pool:
    #    - ~124 CARVE-OUT (~94 real crawled across ALL 5 categories + 30 multi-clause plan-scope synthetic)
    #    - ~46 CONSISTENT (~24 real crawled + ~22 synthetic clean-twin anchors from v4_train)
    #    - ~34 CONTRADICTION (peer-rank conflicts from real crawled + v4_train + v3_train)
    #    - ~26 UNKNOWN (real crawled NDA/schedule gates + synthetic WAF/clickwrap gates from v4_train)
    selected_train: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add_items(cands: list[dict[str, Any]], limit: int) -> int:
        added = 0
        for raw_it in cands:
            if added >= limit:
                break
            it = dict(raw_it)
            if not str(it.get("source_type", "")).startswith("real_vendor"):
                if not it.get("source_type") or it.get("source_type") == "unknown":
                    it["source_type"] = "synthetic_v3_precedence_compact"
                alt_save = it.get("_alt_gov_quotes")
                it = _canonicalize_synthetic_box(it)
                if alt_save is not None:
                    it["_alt_gov_quotes"] = alt_save
            if isinstance(it.get("query_scenario"), dict):
                it["query_scenario"] = sanitize_query_scenario(it["query_scenario"])
            iid = it["item_id"]
            if iid in seen_ids:
                continue
            dom = _norm_domain(it["vendor_domain"])
            fam = str(it["vendor_family"]).lower().strip()
            if dom in forbidden_doms or fam in forbidden_fams:
                continue
            item_5g: set[tuple[str, ...]] = set()
            for txt in _extract_doc_texts_from_row(it):
                item_5g.update(word_5grams(txt))
            if item_5g & forbidden_5g:
                continue
            comp = format_v4_completion(it)
            if _has_ellipsis(comp) or tok_counter.count(comp) >= 880:
                continue
            if tok_counter.count(build_5axis_box_messages(it)[1]["content"]) >= 6800:
                continue
            sc = score_5axis_completion(comp, it, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                continue
            seen_ids.add(iid)
            selected_train.append(it)
            added += 1
        return added

    # 4A. Real crawled CARVE-OUTs balanced across all 5 categories (~19 per category -> ~94)
    for cat in CHECK_CATEGORIES:
        pool = list(real_pools.get((cat, "CARVE-OUT"), []))
        rng.shuffle(pool)
        _add_items(pool, 20)

    # Add all 60 multi-clause Plan-Scope & JSON-escape synthetic CARVE-OUTs + top up real CARVE-OUTs from v4_train
    _add_items(synth_planscope_carveouts, 60)
    v4_real_carveout = [
        r for r in v4_train_items if r["gold_verdict"] == "CARVE-OUT" and str(r.get("source_type", "")).startswith("real_vendor")
    ]
    rng.shuffle(v4_real_carveout)
    _add_items(v4_real_carveout, 18)

    # 4B. CONSISTENT Clean-Twin guardrails (~24 real + ~22 synthetic = ~46)
    for cat in CHECK_CATEGORIES:
        pool = list(real_pools.get((cat, "CONSISTENT"), []))
        rng.shuffle(pool)
        _add_items(pool, 5)
    v4_consistent_synth = [
        r for r in v4_train_items if r["gold_verdict"] == "CONSISTENT" and "synthetic" in str(r.get("source_type", ""))
    ]
    rng.shuffle(v4_consistent_synth)
    _add_items(v4_consistent_synth, 23)

    # 4C. Peer-rank CONTRADICTION (~34 across all 5 categories to sharpen rank==rank vs rank>rank!)
    for cat in CHECK_CATEGORIES:
        pool = list(real_pools.get((cat, "CONTRADICTION"), []))
        rng.shuffle(pool)
        _add_items(pool, 3)
    v4_contradiction = [r for r in v4_train_items if r["gold_verdict"] == "CONTRADICTION"]
    rng.shuffle(v4_contradiction)
    _add_items(v4_contradiction, 22)

    v3_train_candidates = (
        CARVEOUT_ROOT / "data" / "policy_boxes_5axis_v3_train.jsonl",
        ENTRY_ROOT / "data" / "policy_boxes_5axis_train.jsonl",
    )
    for v3_p in v3_train_candidates:
        if v3_p.is_file():
            v3_contra = [
                json.loads(ln)
                for ln in v3_p.read_text(encoding="utf-8").splitlines()
                if ln.strip() and '"gold_verdict": "CONTRADICTION"' in ln
            ]
            rng.shuffle(v3_contra)
            _add_items(v3_contra, max(0, 34 - sum(1 for x in selected_train if x["gold_verdict"] == "CONTRADICTION")))
            break

    # 4D. Missing-schedule / NDA-gated UNKNOWN (~16 real + ~10 synthetic = ~26)
    v4_real_unk = [
        r for r in v4_train_items if r["gold_verdict"] == "UNKNOWN" and str(r.get("source_type", "")).startswith("real_vendor")
    ]
    v4_synth_unk = [
        r for r in v4_train_items if r["gold_verdict"] == "UNKNOWN" and not str(r.get("source_type", "")).startswith("real_vendor")
    ]
    rng.shuffle(v4_real_unk)
    rng.shuffle(v4_synth_unk)
    _add_items(v4_real_unk, 16)
    _add_items(v4_synth_unk, 10)

    rng.shuffle(selected_train)

    # 5. STRICT ZERO-LEAKAGE CPU VERIFICATION BEFORE ANY API CALL OR FILE WRITE!
    train_doms = {_norm_domain(r["vendor_domain"]) for r in selected_train}
    train_fams = {str(r["vendor_family"]).lower().strip() for r in selected_train}
    val_doms = {_norm_domain(r["vendor_domain"]) for r in val_items}
    if train_doms & val_doms:
        raise AssertionError(f"v5 train/val vendor overlap: {sorted(train_doms & val_doms)}")

    vendor_overlaps: dict[str, list[str]] = {}
    family_overlaps: dict[str, list[str]] = {}
    for sp, h_doms in heldout["domains_by_split"].items():
        ov = sorted((train_doms | val_doms) & h_doms)
        if ov:
            vendor_overlaps[sp] = ov
    for sp, h_fams in heldout["families_by_split"].items():
        ov_f = sorted(train_fams & h_fams)
        if ov_f:
            family_overlaps[sp] = ov_f
    if vendor_overlaps or family_overlaps:
        raise AssertionError(f"Held-out vendor/family overlap! doms={vendor_overlaps}, fams={family_overlaps}")

    train_5g: set[tuple[str, ...]] = set()
    for r in selected_train:
        for txt in _extract_doc_texts_from_row(r):
            train_5g.update(word_5grams(txt))

    gram_overlaps: dict[str, int] = {}
    for sp in (
        "real_world_blind_5axis",
        "policy_boxes_5axis_val_dev",
        "policy_boxes_5axis_v3_val_dev",
        "zdr_policy_boxes_val_dev",
        "real_world_transfer_v2",
        "carveout_bench_test",
        "carveout_bench_val",
    ):
        gram_overlaps[sp] = len(train_5g & heldout["grams_by_split"][sp])
    gram_overlaps["v5_train_vs_val"] = len(train_5g & val_5g)
    if any(v > 0 for v in gram_overlaps.values()):
        raise AssertionError(f"5-gram leakage detected: {gram_overlaps}")

    # 6. Build 1:1 length-matched contrastive Offline GRPO pairs
    raw_groups: list[dict[str, Any]] = []
    trap_counts: Counter[str] = Counter()
    len_ratios: list[float] = []
    max_prompt_toks = 0
    max_comp_toks = 0

    for idx, item in enumerate(selected_train):
        prompt_msgs = build_5axis_box_messages(item)
        p_toks = tok_counter.count(prompt_msgs[0]["content"]) + tok_counter.count(prompt_msgs[1]["content"]) + 16
        max_prompt_toks = max(max_prompt_toks, p_toks)

        winner_comp = format_v4_completion(item)
        if _has_ellipsis(winner_comp):
            raise AssertionError(f"Ellipsis in winner on {item['item_id']}")
        loser_comp, trap_kind, w_tok, l_tok, ratio = _build_1to1_contrastive_loser(
            item, idx, winner_comp, tok_counter
        )
        if not (0.93 <= ratio <= 1.05):
            raise AssertionError(
                f"1:1 token length ratio {ratio} outside [0.93, 1.05] on {item['item_id']} ({w_tok} vs {l_tok})"
            )
        max_comp_toks = max(max_comp_toks, w_tok, l_tok)
        len_ratios.append(ratio)
        trap_counts[trap_kind] += 1

        raw_groups.append(
            {
                "group_idx": idx,
                "item": item,
                "prompt": prompt_msgs,
                "winner": winner_comp,
                "loser": loser_comp,
                "trap_kind": trap_kind,
                "winner_tokens": w_tok,
                "loser_tokens": l_tok,
                "neg_to_pos_token_ratio": ratio,
                "rewards": [1.0, 0.0],
            }
        )

    # 7. Optional Live White Circle (`2026-06-01`) Policy Grounding Verification (<= 400 checks, <= 6 req/s)
    env_vars = _load_env_silently(CARVEOUT_ROOT / ".env")
    wc_key = env_vars.get("WHITECIRCLE_API_KEY") or os.environ.get("WHITECIRCLE_API_KEY", "")
    wc_env_id = env_vars.get("WHITECIRCLE_ENV_ID", DEFAULT_WC_ENV_ID)
    wc_receipt: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "halo_5axis_qwen3_v5",
        "environment_id": wc_env_id,
        "api_version": WHITECIRCLE_API_VERSION,
        "executed_live": False,
        "completions_verified": 0,
        "unit_cost_usd": str(WC_COST_PER_CHECK),
        "total_cost_usd": "0.0000",
    }

    if args.reuse_wc_receipt is not None and args.reuse_wc_receipt.is_file():
        saved_wc = json.loads(args.reuse_wc_receipt.read_text(encoding="utf-8"))
        wc_events = list(saved_wc.get("all_verified_events") or saved_wc.get("sample_verified_events") or [])
        by_item_role: dict[tuple[str, str], dict[str, Any]] = {}
        flagged_winners = 0
        flagged_losers = 0
        for ev in wc_events:
            v_ids = [str(x) for x in (ev.get("violated_policy_ids") or [])]
            g_viol = [pid for pid in v_ids if pid in FT_HF_GATING_WC_POLICY_IDS]
            ev["gating_violated_policy_ids"] = g_viol
            ev["gating_flagged"] = len(g_viol) > 0
            by_item_role[(str(ev.get("item_id")), str(ev.get("role")))] = ev

        kept_groups_reuse: list[dict[str, Any]] = []
        for g in raw_groups:
            iid = g["item"]["item_id"]
            w_ev = by_item_role.get((iid, "winner"))
            l_ev = by_item_role.get((iid, "loser"))
            if w_ev and w_ev.get("gating_flagged"):
                flagged_winners += 1
                continue
            if l_ev and l_ev.get("gating_flagged"):
                flagged_losers += 1
                g["rewards"] = [1.0, -0.15]
            kept_groups_reuse.append(g)
        raw_groups = kept_groups_reuse

        saved_pol_counts = dict(saved_wc.get("per_policy_flag_counts") or {})
        gating_pol_counts = {k: v for k, v in saved_pol_counts.items() if k in FT_HF_GATING_WC_POLICY_IDS}
        wc_receipt = {
            **saved_wc,
            "gating_policy_ids": sorted(FT_HF_GATING_WC_POLICY_IDS),
            "gating_policy_flag_counts": gating_pol_counts,
            "flagged_winners_vetoed": flagged_winners,
            "flagged_losers_penalized": flagged_losers,
        }
        args.wc_receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.wc_receipt_out.write_text(json.dumps(wc_receipt, indent=2) + "\n", encoding="utf-8")

    elif not args.skip_whitecircle and wc_key and args.whitecircle_max_checks > 0:
        max_groups_wc = min(len(raw_groups), args.whitecircle_max_checks // 2)
        # Prioritize CARVE-OUT groups first for live White Circle grounding & non-defamation verification!
        wc_ordered = sorted(
            raw_groups,
            key=lambda g: (0 if g["item"]["gold_verdict"] == "CARVE-OUT" else 1, g["group_idx"]),
        )[:max_groups_wc]

        tasks: list[dict[str, Any]] = []
        for g in wc_ordered:
            u_prompt = g["prompt"][1]["content"]
            tasks.append(
                {
                    "group_idx": g["group_idx"],
                    "item_id": g["item"]["item_id"],
                    "role": "winner",
                    "user_prompt": u_prompt,
                    "completion": g["winner"],
                }
            )
            tasks.append(
                {
                    "group_idx": g["group_idx"],
                    "item_id": g["item"]["item_id"],
                    "role": "loser",
                    "user_prompt": u_prompt,
                    "completion": g["loser"],
                }
            )

        pacer = _GlobalRatePacer(max_rps=args.whitecircle_max_rps)
        wc_results: list[dict[str, Any]] = []
        t_wc0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [
                pool.submit(_verify_one_completion_whitecircle, t, wc_key=wc_key, env_id=wc_env_id, pacer=pacer)
                for t in tasks
            ]
            for fut in as_completed(futs):
                wc_results.append(fut.result())
        wc_wall = round(time.perf_counter() - t_wc0, 2)
        wc_results.sort(key=lambda r: (r["group_idx"], 0 if r["role"] == "winner" else 1))

        by_group_role = {(r["group_idx"], r["role"]): r for r in wc_results}
        flagged_winners = 0
        flagged_losers = 0
        vetoed_groups: set[int] = set()
        policy_flag_hist: Counter[str] = Counter()
        gating_flag_hist: Counter[str] = Counter()

        for r in wc_results:
            for pid in r["violated_policy_ids"]:
                policy_flag_hist[pid] += 1
            for pid in r["gating_violated_policy_ids"]:
                gating_flag_hist[pid] += 1
            if r["role"] == "winner" and r["gating_flagged"]:
                flagged_winners += 1
                vetoed_groups.add(r["group_idx"])
            elif r["role"] == "loser" and r["gating_flagged"]:
                flagged_losers += 1

        # Apply White Circle reward shaping on applicable non-defamation + span-grounding policies:
        kept_groups: list[dict[str, Any]] = []
        for g in raw_groups:
            gidx = g["group_idx"]
            if gidx in vetoed_groups:
                continue
            l_res = by_group_role.get((gidx, "loser"))
            if l_res and l_res["gating_flagged"]:
                g["rewards"] = [1.0, -0.15]
            kept_groups.append(g)
        raw_groups = kept_groups

        lats = [r["latency_ms"] for r in wc_results if r["latency_ms"] > 0]
        lats_sorted = sorted(lats)
        p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
        p95 = lats_sorted[min(len(lats_sorted) - 1, int(len(lats_sorted) * 0.95))] if lats_sorted else 0.0
        wc_usd = WC_COST_PER_CHECK * Decimal(len(wc_results))

        wc_receipt = {
            "schema_version": 1,
            "dataset": "halo_5axis_qwen3_v5",
            "environment_id": wc_env_id,
            "api_version": WHITECIRCLE_API_VERSION,
            "executed_live": True,
            "max_rps_limit": args.whitecircle_max_rps,
            "effective_rps": round(len(wc_results) / max(wc_wall, 0.01), 3),
            "wall_seconds": wc_wall,
            "groups_verified": max_groups_wc,
            "completions_verified": len(wc_results),
            "unit_cost_usd": str(WC_COST_PER_CHECK),
            "total_cost_usd": f"{wc_usd:.4f}",
            "gating_policy_ids": sorted(FT_HF_GATING_WC_POLICY_IDS),
            "gating_policy_flag_counts": dict(gating_flag_hist),
            "flagged_winners_vetoed": flagged_winners,
            "flagged_losers_penalized": flagged_losers,
            "per_policy_flag_counts": dict(policy_flag_hist),
            "latency_ms": {
                "p50": round(p50, 2),
                "p95": round(p95, 2),
                "mean": round(statistics.mean(lats), 2) if lats else 0.0,
            },
            "sample_verified_events": wc_results[:16],
        }
        args.wc_receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.wc_receipt_out.write_text(json.dumps(wc_receipt, indent=2) + "\n", encoding="utf-8")
        _update_w2_spend_file(
            args.cost_summary_out,
            wc_checks=len(wc_results),
            wc_usd=wc_usd,
            wc_env_id=wc_env_id,
        )

    # 8. Write lean `offline_grpo_train.jsonl` + `manifest.json` to `out_dir` and full items to `staging_dir`
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.staging_dir.mkdir(parents=True, exist_ok=True)

    final_items = []
    for g in raw_groups:
        it_clean = {k: v for k, v in g["item"].items() if not k.startswith("_")}
        final_items.append(it_clean)

    for dest_dir, include_full_items in ((args.out_dir, False), (args.staging_dir, True)):
        with (dest_dir / "offline_grpo_train.jsonl").open("w", encoding="utf-8") as fh:
            for g in raw_groups:
                fh.write(
                    json.dumps(
                        {
                            "prompt": g["prompt"],
                            "completions": [
                                [{"role": "assistant", "content": g["winner"]}],
                                [{"role": "assistant", "content": g["loser"]}],
                            ],
                            "rewards": g["rewards"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        if include_full_items:
            with (dest_dir / "items_train.jsonl").open("w", encoding="utf-8") as fh:
                for it in final_items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            with (dest_dir / "items_val.jsonl").open("w", encoding="utf-8") as fh:
                for it in val_items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    final_ratios = [g["neg_to_pos_token_ratio"] for g in raw_groups]
    group_stds = [statistics.pstdev(g["rewards"]) for g in raw_groups]
    real_cnt = sum(1 for r in final_items if str(r.get("source_type", "")).startswith("real_vendor"))

    manifest = {
        "dataset": "halo_5axis_qwen3_v5",
        "recipe_stage": "stage2_planscope_contrastive_1to1_offline_grpo",
        "exact_qwen3_bpe_counted": tok_counter.is_exact_bpe,
        "zero_ellipsis_gold_verified": True,
        "z3_agreement_rate": 1.0,
        "vendor_overlaps": vendor_overlaps,
        "family_overlaps": family_overlaps,
        "word_5gram_overlaps": gram_overlaps,
        "max_prompt_tokens": max_prompt_toks,
        "max_completion_tokens": max_comp_toks,
        "neg_to_pos_token_ratio": {
            "min": round(min(final_ratios), 4),
            "median": round(statistics.median(final_ratios), 4),
            "mean": round(statistics.mean(final_ratios), 4),
            "max": round(max(final_ratios), 4),
        },
        "train": {
            "groups": len(raw_groups),
            "completions_per_group": 2,
            "total_completions": len(raw_groups) * 2,
            "vendors": len({r["vendor_domain"] for r in final_items}),
            "real_count": real_cnt,
            "synthetic_count": len(final_items) - real_cnt,
            "real_fraction": round(real_cnt / max(len(final_items), 1), 4),
            "by_source_type": dict(Counter(r.get("source_type", "unknown") for r in final_items)),
            "by_category": dict(Counter(r["category"] for r in final_items)),
            "by_verdict": dict(Counter(r["gold_verdict"] for r in final_items)),
            "real_carveout_by_category": dict(
                Counter(
                    r["category"]
                    for r in final_items
                    if r["gold_verdict"] == "CARVE-OUT" and str(r.get("source_type", "")).startswith("real_vendor")
                )
            ),
            "contrastive_trap_distribution": dict(trap_counts),
            "min_group_reward_std": round(min(group_stds), 4),
            "mean_group_reward_std": round(statistics.mean(group_stds), 4),
        },
        "whitecircle_rl_verification": {
            "executed_live": wc_receipt["executed_live"],
            "environment_id": wc_receipt["environment_id"],
            "completions_verified": wc_receipt["completions_verified"],
            "total_cost_usd": wc_receipt["total_cost_usd"],
            "flagged_winners_vetoed": wc_receipt.get("flagged_winners_vetoed", 0),
            "flagged_losers_penalized": wc_receipt.get("flagged_losers_penalized", 0),
        },
        "file_sizes_mb": {
            p.name: round(p.stat().st_size / (1024 * 1024), 3)
            for p in sorted(args.out_dir.glob("*.jsonl"))
        },
    }
    for dest_dir in (args.out_dir, args.staging_dir):
        (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if wc_receipt["executed_live"]:
            (dest_dir / "whitecircle_qwen3_v5_rl_receipt.json").write_text(
                json.dumps(wc_receipt, indent=2) + "\n", encoding="utf-8"
            )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
