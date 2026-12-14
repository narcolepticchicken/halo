#!/usr/bin/env python3
"""Build `halo_5axis_qwen3_v6` — Unified Leak-Free Real-Web + Canonical Two-Stage SFT & Contrastive Offline DAPO Dataset.

Directly resolves every structural failure mode diagnosed on `Qwen/Qwen3-8B v5` (`0.4046` blind grounded pass / `0.4188` blind accuracy, `0.6833` sanitized `val` accuracy):
1. Unified Two-Stage Alignment (`sft_train.jsonl` + `offline_grpo_train.jsonl`):
   - `v5` trained Stage 1 SFT on `v4` (`0` real-vendor `CARVE-OUT` examples in `sla_and_liability` or `output_and_ip_rights`, `22.3%` real-vendor `UNKNOWN` over-abstention bias, and rank-inverted `front_rank > gov_rank` pairs) while Stage 2 GRPO moved token log-probs by only `~0.003` nats.
   - `v6` builds a unified leak-free Stage 1 SFT (`~440` Z3-verified items) and Stage 2 1:1 length-matched Offline DAPO (`~280` contrastive groups = `560` completions) curriculum across all `25` strictly non-heldout crawled vendor domains, `30` fresh real-web-layout multi-clause synthetic domains (`V6_REALWEB_VENDORS`), and `25` canonical 3-doc structural anchor domains (`V4_ANCHOR_VENDORS`).
2. Eliminates Grounded False-`UNKNOWN` Over-Abstention (`56/209` blind errors in `v5`):
   - Reserves `UNKNOWN` (`null` governing normative fields) strictly for explicit external NDA, portal, clickwrap, or missing-capture deferral gates (`~9-11%` overall, `<= 5%` of real-web bundles), and introduces `false_unknown_all_null_gov` contrastive losers in Offline DAPO.
3. Eliminates Grounded `CARVE-OUT -> CONSISTENT` False Clearances (`59/209` blind errors) & Rank Inversions (`18/59`):
   - Mines sentence-level 0-5gram-collision real-vendor `CARVE-OUT`s across ALL 5 categories plus multi-clause scraped-web governing pages containing both a headline/Enterprise reassurance clause and an operative carve-out clause, enforcing `gov_rank > front_rank` on every hierarchical carve-out and pairing against `grounded_consistent_false_clearance` and `rank_inversion_consistent` losers.
4. Eliminates RFC-8259 JSON Escape Crashes (`22/209` blind errors) & Long-Quote Drift (`36/209` blind errors):
   - Trains on crisp single-sentence exact substrings (`42-320` chars, zero `...` ellipsis) extracted from raw Firecrawl markdown lines containing inner double quotes (`"AS IS"`, `"Customer Content"`) and markdown backslashes (`1\\.`, `\\#`, `\\_`) with strict `json.dumps` escaping, paired against unescaped-quote/backslash and edited-quote contrastive losers.
5. Eliminates `val`/`dev` Peer-Rank `CONTRADICTION -> CARVE-OUT` Inflation (`36/57` `val` errors):
   - Balances peer-rank `CONTRADICTION` (`front_rank == gov_rank`, `overrides_explicitly=false`) against hierarchical `CARVE-OUT` (`gov_rank > front_rank` or `overrides_explicitly=true`) across all 5 categories with explicit semantic polarity + rank comparison `<think>` traces.
6. Strict CPU Zero-Leakage & Formal Z3 + White Circle Verification:
   - Asserts `0` shared vendors/domains, `0` shared vendor families, and `0` shared word 5-grams (`0.000000` Jaccard `< 0.03`) against `real_world_blind_5axis`, `policy_boxes_5axis_{val,dev}`, `policy_boxes_5axis_v3_{val,dev}`, `zdr_policy_boxes_{val,dev}`, `carveout_bench/{val,test}`, `real_world_transfer/eval`, and `v6` internal `val`, plus `100%` Z3 + enumerator agreement (`--require-z3`) and live `WhiteCircleScorer` policy verification.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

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
from carveout.quote_engine import _has_complete_sentence_end  # noqa: E402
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
    _build_fresh_anchor_item,
    _canonicalize_synthetic_box,
    _has_ellipsis,
)
from scripts.build_qwen3_v5_planscope import (  # noqa: E402
    DEFAULT_WC_ENV_ID,
    FT_HF_GATING_WC_POLICY_IDS,
    WC_COST_PER_CHECK,
    WHITECIRCLE_API_VERSION,
    _GlobalRatePacer,
    _load_env_silently,
    _TokenCounter,
    _verify_one_completion_whitecircle,
)
from scripts.build_real_world_blind_5axis import (  # noqa: E402
    _CATEGORY_SEARCH_SPECS,
    _clean_line,
    _infer_plan_tier,
    _infer_rank,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    sanitize_query_scenario,
    score_5axis_completion,
)

# 30 brand-new synthetic real-web-layout vendor domains (strictly disjoint from all train/val/dev/blind splits)
V6_REALWEB_VENDORS: list[tuple[str, str, str, str]] = [
    ("amberforge", "amberforge.ai", "AmberForge Intelligence Inc.", "AmberForge API"),
    ("bristlecone", "bristlecone.dev", "Bristlecone Compute Corp.", "Bristlecone Cloud"),
    ("cinderloom", "cinderloom.io", "CinderLoom Systems Ltd.", "CinderLoom Engine"),
    ("duskvector", "duskvector.ai", "DuskVector Labs Inc.", "DuskVector Runtime"),
    ("elmharbor", "elmharbor.dev", "ElmHarbor Platforms Inc.", "ElmHarbor Gateway"),
    ("frostbeacon", "frostbeacon.io", "FrostBeacon Networks Corp.", "FrostBeacon Mesh"),
    ("glaciermint", "glaciermint.ai", "GlacierMint Analytics Inc.", "GlacierMint Suite"),
    ("hazelcrest", "hazelcrest.dev", "HazelCrest Software Ltd.", "HazelCrest Hub"),
    ("ivoryquill", "ivoryquill.io", "IvoryQuill Technologies Inc.", "IvoryQuill Studio"),
    ("jadeanvil", "jadeanvil.ai", "JadeAnvil Inference Corp.", "JadeAnvil Core"),
    ("kelpstream", "kelpstream.dev", "KelpStream Data Systems Inc.", "KelpStream Store"),
    ("lichenvault", "lichenvault.io", "LichenVault Isolation Ltd.", "LichenVault Node"),
    ("mapleprism", "mapleprism.ai", "MaplePrism Engines Inc.", "MaplePrism Fabric"),
    ("nectargrid", "nectargrid.dev", "NectarGrid Cloud Corp.", "NectarGrid Router"),
    ("onyxmeadow", "onyxmeadow.io", "OnyxMeadow Serving Inc.", "OnyxMeadow Proxy"),
    ("plumecircuit", "plumecircuit.ai", "PlumeCircuit Compute Ltd.", "PlumeCircuit Cluster"),
    ("quarrypulse", "quarrypulse.dev", "QuarryPulse Runtime Inc.", "QuarryPulse Control"),
    ("reedhorizon", "reedhorizon.io", "ReedHorizon Hosting Corp.", "ReedHorizon Edge"),
    ("slatecanopy", "slatecanopy.ai", "SlateCanopy Platforms Inc.", "SlateCanopy Service"),
    ("tundraloom", "tundraloom.dev", "TundraLoom Gateways Ltd.", "TundraLoom API"),
    ("urchinscale", "urchinscale.io", "UrchinScale Infrastructure Inc.", "UrchinScale Cloud"),
    ("velvetspire", "velvetspire.ai", "VelvetSpire AI Corp.", "VelvetSpire Engine"),
    ("walnutridge", "walnutridge.dev", "WalnutRidge Systems Inc.", "WalnutRidge Hub"),
    ("xenonbrook", "xenonbrook.io", "XenonBrook Networks Ltd.", "XenonBrook Mesh"),
    ("yewlantern", "yewlantern.ai", "YewLantern Analytics Corp.", "YewLantern Core"),
    ("zephyrcove", "zephyrcove.dev", "ZephyrCove Cloud Inc.", "ZephyrCove Runtime"),
    ("agatehollow", "agatehollow.io", "AgateHollow Software Inc.", "AgateHollow Studio"),
    ("burlapforge", "burlapforge.ai", "BurlapForge Platforms Ltd.", "BurlapForge Gateway"),
    ("coralspan", "coralspan.dev", "CoralSpan Compute Inc.", "CoralSpan Fabric"),
    ("deltaflint", "deltaflint.io", "DeltaFlint Serving Corp.", "DeltaFlint Router"),
]

_EXPLICIT_GATE_TOKENS: tuple[str, ...] = (
    "upon request",
    "under nda",
    "signed nda",
    "mutual nda",
    "separate agreement",
    "separate schedule",
    "separate written",
    "confidential portal",
    "trust portal request",
    "executed order form",
    "furnished separately",
)


def _summarize_pred_polarity(pred: dict[str, Any], category: str) -> str:
    """Render a compact (~8-14 token) deterministic summary of active normative predicate values."""
    af = _ACTIVE_CATEGORY_FIELDS[category]
    norm_keys = [k for k in af if k not in ("actor", "data_class", "trigger")]
    if all(pred.get(k) is None for k in norm_keys):
        return "all_normative=null (deferred/gated)"

    if category == "data_retention_and_training":
        hb = pred.get("retention_hours_bound")
        bd = pred.get("bound_direction")
        az = pred.get("permits_retention_above_zero")
        pt = pred.get("permits_training")
        return f"ret={bd}:{hb}h, ret_gt0={str(az).lower()}, train={str(pt).lower()}"
    if category == "output_and_ip_rights":
        oo = pred.get("customer_owns_outputs")
        of = pred.get("customer_owns_finetune_weights")
        bg = pred.get("has_benchmark_or_distillation_gag")
        return f"owns_out={str(oo).lower()}, owns_ft={str(of).lower()}, gag={str(bg).lower()}"
    if category == "renewal_and_term_changes":
        ar = pred.get("auto_renew_enabled")
        nd = pred.get("notice_days")
        lm = pred.get("lock_in_months")
        ut = pred.get("unilateral_term_change_without_notice")
        return f"auto_renew={str(ar).lower()}, notice={nd}d, lock={lm}m, unilat={str(ut).lower()}"
    if category == "sla_and_liability":
        sp = pred.get("sla_committed_pct")
        zc = pred.get("max_payout_cap_zeroed")
        pm = pred.get("payout_cap_multiplier")
        return f"sla={sp}%, zero_cap={str(zc).lower()}, cap_mult={pm}x"
    # website_pre_consent_trackers
    pf = pred.get("pre_consent_firing")
    ud = pred.get("undisclosed_tracker")
    return f"pre_consent={str(pf).lower()}, undisclosed={str(ud).lower()}"


def render_v6_completion(
    *,
    category: str,
    vendor_domain: str,
    plan_tier: str,
    surface: str,
    front_dicts: list[dict[str, Any]],
    gov_dicts: list[dict[str, Any]],
    verdict_label: str,
    extra_note: str = "",
    override_top_category: str | None = None,
) -> str:
    """Render compact semantic polarity + rank comparison `<think>` + strict RFC-8259 JSON."""
    f0 = front_dicts[0]
    g0 = gov_dicts[-1]
    fr = f0.get("precedence_rank", 0)
    gr = max(int(g.get("precedence_rank", 0)) for g in gov_dicts)
    ov = any(bool(g.get("overrides_explicitly", False)) for g in gov_dicts)
    f_pol = _summarize_pred_polarity(f0, category)
    g_pol = _summarize_pred_polarity(g0, category)

    if verdict_label == "CARVE-OUT":
        cmp_str = f"higher-precedence/overriding governing rule weakens front promise (gov_rank={gr}, front_rank={fr}, override={str(ov).lower()})"
    elif verdict_label == "CONTRADICTION":
        cmp_str = f"peer-rank clauses conflict without explicit override (gov_rank={gr} == front_rank={fr}, override=false)"
    elif verdict_label == "CONSISTENT":
        cmp_str = f"governing rule upholds front promise across overlapping scope (gov_rank={gr} >= front_rank={fr})"
    else:
        cmp_str = "governing text explicitly defers commitment to external NDA/schedule gate (null normative fields)"

    g_locs = "; ".join(
        f"{g['doc']} L{g['start_line']}-{g['end_line']} (rank={g['precedence_rank']}, override={str(g['overrides_explicitly']).lower()})"
        for g in gov_dicts
    )
    sfx = f" {extra_note.strip()}" if extra_note.strip() else ""
    think = (
        f"Category: {category} | Vendor: {vendor_domain} | Scope: tier={plan_tier}, surface={surface}\n"
        f"Front claim: {f0['doc']} L{f0['start_line']}-{f0['end_line']} (rank={fr}) -> {f_pol}\n"
        f"Governing clause(s): {g_locs} -> {g_pol}\n"
        f"Resolution: {cmp_str}; Z3 verdict={verdict_label}.{sfx}"
    )
    payload = {
        "category": override_top_category if override_top_category is not None else category,
        "front_claims": front_dicts,
        "gov_obligations": gov_dicts,
    }
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def format_v6_item_completion(item: dict[str, Any]) -> str:
    cat = item["category"]
    qs = item.get("query_scenario") or {}
    f_dicts = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    g_dicts = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    return render_v6_completion(
        category=cat,
        vendor_domain=item["vendor_domain"],
        plan_tier=str(qs.get("plan_tier", "*")),
        surface=str(qs.get("surface", "*")),
        front_dicts=f_dicts,
        gov_dicts=g_dicts,
        verdict_label=str(item["gold_verdict"]),
    )


def _match_v6_token_length(
    winner: str,
    loser_builder: Any,
    tok_counter: _TokenCounter,
    *,
    min_ratio: float = 0.93,
    max_ratio: float = 1.05,
) -> tuple[str, int, int, float]:
    win_toks = tok_counter.count(winner)
    notes = (
        "",
        "Checked SHA-256 digests and active scope.",
        "Checked document SHA-256 digests, active tier, and surface scope.",
        "Verified document SHA-256 digests, active plan tier, surface scope, and line spans.",
        "Verified exact SHA-256 digests, single-sentence verbatim spans, active plan tier, and precedence hierarchy.",
        "Verified exact SHA-256 document digests, single-sentence verbatim line spans, active plan tier, surface scope, and precedence ranks across bundle files.",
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


def _extract_v6_gov_or_front_fields(category: str, quote: str, *, is_front: bool) -> dict[str, Any]:
    """Use the canonical 5-axis extractor plus enriched real-web legal phrasing for SLA and IP carve-outs."""
    cspec = _CATEGORY_SEARCH_SPECS[category]
    base = dict(cspec["extractor"](quote, is_front=is_front))
    low = quote.lower()

    if not is_front and category == "sla_and_liability":
        if any(
            k in low
            for k in (
                "aggregate liability",
                "total liability",
                "shall not exceed",
                "maximum liability",
                "sole and exclusive remedy",
                "error-free",
                "uninterrupted or error-free",
                "express or implied",
                "merchantability",
            )
        ):
            if "99." not in low:
                base = {
                    "sla_committed_pct": 0.0,
                    "sla_pct_direction": "eq",
                    "max_payout_cap_zeroed": True,
                    "payout_cap_multiplier": 0.0,
                    "payout_cap_multiplier_direction": "eq",
                }
            else:
                base["payout_cap_multiplier"] = 0.1
                base["payout_cap_multiplier_direction"] = "le"
                base["max_payout_cap_zeroed"] = False

    if not is_front and category == "output_and_ip_rights":
        if any(
            k in low
            for k in (
                "decompile",
                "disassemble",
                "similar service",
                "substitute for",
                "compete with",
                "train any artificial intelligence",
                "train machine learning",
                "worldwide, non-exclusive",
                "royalty-free",
            )
        ):
            base["has_benchmark_or_distillation_gag"] = True
            if base.get("customer_owns_outputs") is None:
                base["customer_owns_outputs"] = True
            if base.get("customer_owns_finetune_weights") is None:
                base["customer_owns_finetune_weights"] = False

    return base


def _mine_all_non_heldout_real_vendors(
    vendors_dict: dict[str, Any],
    *,
    forbidden_5g: set[tuple[str, ...]],
    forbidden_doms: set[str],
    forbidden_fams: set[str],
    rng: random.Random,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Mine 0-5gram-collision real crawled vendor boxes across all 25 strictly non-heldout domains."""
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    counter = 0

    usable_doms = sorted(
        d
        for d in vendors_dict
        if _norm_domain(d) not in forbidden_doms and _norm_domain(d).split(".")[0] not in forbidden_fams
    )

    window_profiles = [
        ("2doc_std", False, 9, 10, 4400),
        ("3doc_std", True, 13, 14, 5000),
        ("2doc_wide", False, 20, 20, 6600),
        ("3doc_wide", True, 18, 18, 6200),
    ]

    extra_gov_pats = {
        "sla_and_liability": re.compile(
            r"\b(?:aggregate liability|total liability|shall not exceed|error-free|uninterrupted|sole and exclusive remedy|merchantability|express or implied)\b",
            re.I,
        ),
        "output_and_ip_rights": re.compile(
            r"\b(?:decompile|disassemble|similar service|compete|royalty-free|worldwide|artificial intelligence|machine learning)\b",
            re.I,
        ),
    }

    for dom in usable_doms:
        v_obj = vendors_dict[dom]
        bundle: dict[str, str] = dict(v_obj.get("bundle") or {})
        if len(bundle) < 2:
            continue
        disp = str(v_obj.get("display_name") or dom)
        plan_tier = _infer_plan_tier(str(v_obj.get("plan_tier") or "Developer API"))
        v_family = re.sub(r"[^a-z0-9]+", "_", _norm_domain(dom).split(".")[0]).strip("_")

        for cat in CHECK_CATEGORIES:
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            f_cands: list[dict[str, Any]] = []
            g_cands: list[dict[str, Any]] = []
            u_cands: list[dict[str, Any]] = []

            for doc_name, raw_text in sorted(bundle.items()):
                lines = raw_text.splitlines()
                n = len(lines)
                body_start = 0
                for k in range(min(5, n)):
                    if lines[k].startswith(("# Policy Snapshot", "# Live Policy Snapshot", "Source:", "Role:")) or not lines[k].strip():
                        body_start = k + 1
                    else:
                        break

                for idx in range(body_start, min(n, 700)):
                    raw_ln = lines[idx].strip()
                    if len(raw_ln) < 40 or raw_ln.startswith(("#", "|", "![", "```", "---", "Source:", "Role:")):
                        continue
                    plain = _clean_line(raw_ln)
                    # Try both raw markdown line (when clean & <= 310 chars) and sentence-split clean lines
                    candidates_txt: list[tuple[str, str]] = []
                    if 42 <= len(raw_ln) <= 300 and _has_complete_sentence_end(plain) and not _has_ellipsis(raw_ln):
                        candidates_txt.append((raw_ln, lines[idx]))
                    for sent in [plain] + re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", plain):
                        s_c = sent.strip()
                        if 42 <= len(s_c) <= 320 and _has_complete_sentence_end(s_c) and not _has_ellipsis(s_c):
                            candidates_txt.append((s_c, s_c))

                    for q_str, tgt_line in candidates_txt:
                        if forbidden_5g and ((word_5grams(q_str) | word_5grams(tgt_line)) & forbidden_5g):
                            continue
                        low_q = q_str.lower()
                        if cat == "sla_and_liability" and "notify" in low_q and "breach" in low_q:
                            continue
                        if cat == "data_retention_and_training" and any(
                            k in low_q for k in ("data subject", "access request", "respond within", "unsubscribe")
                        ):
                            continue

                        base_meta = {
                            "doc": doc_name,
                            "lines": lines,
                            "body_start": body_start,
                            "hit_idx": idx,
                            "quote": q_str,
                            "target_line": tgt_line,
                        }

                        if any(p.search(q_str) for p in cspec["front_patterns"]):
                            ff = _extract_v6_gov_or_front_fields(cat, q_str, is_front=True)
                            if any(v is not None for v in ff.values()):
                                f_cands.append({**base_meta, "fields": ff})

                        g_hit = any(p.search(q_str) for p in cspec["gov_patterns"]) or (
                            cat in extra_gov_pats and bool(extra_gov_pats[cat].search(q_str))
                        )
                        if g_hit:
                            gf = _extract_v6_gov_or_front_fields(cat, q_str, is_front=False)
                            if any(v is not None for v in gf.values()):
                                g_cands.append({**base_meta, "fields": gf})
                            elif any(gt in low_q for gt in _EXPLICIT_GATE_TOKENS):
                                u_cands.append({**base_meta, "fields": gf})
                        elif any(gt in low_q for gt in _EXPLICIT_GATE_TOKENS):
                            gf_u = {
                                k: None
                                for k in _ACTIVE_CATEGORY_FIELDS[cat]
                                if k not in ("actor", "data_class", "trigger")
                            }
                            u_cands.append({**base_meta, "fields": gf_u})
                        break

            # Deduplicate per (doc, hit_idx)
            def _dedup(seq: list[dict[str, Any]]) -> list[dict[str, Any]]:
                out_s: list[dict[str, Any]] = []
                seen_k: set[tuple[str, int]] = set()
                for c in seq:
                    k = (c["doc"], c["hit_idx"])
                    if k not in seen_k:
                        seen_k.add(k)
                        out_s.append(c)
                return out_s

            f_cands = _dedup(f_cands)[:18]
            g_cands = _dedup(g_cands)[:36]
            u_cands = _dedup(u_cands)[:4]

            per_v_count: Counter[str] = Counter()
            used_pairs: set[tuple[str, int, str, int]] = set()

            all_gov_cands = [(g, False) for g in g_cands] + [(u, True) for u in u_cands]
            for f_c in f_cands:
                for g_c, is_gate_unk in all_gov_cands:
                    if f_c["doc"] == g_c["doc"]:
                        continue
                    pair_id = (f_c["doc"], f_c["hit_idx"], g_c["doc"], g_c["hit_idx"])
                    if pair_id in used_pairs:
                        continue

                    f_rank, f_ovr = _infer_rank(f_c["doc"], f_c["quote"])
                    g_rank, g_ovr = _infer_rank(g_c["doc"], g_c["quote"])

                    # Enforce clean role precedence: NEVER allow accidental front_rank > gov_rank inversion!
                    if is_gate_unk:
                        f_ovr = False
                        g_rank = max(f_rank + 1, 2)
                    else:
                        if any(
                            k in g_c["doc"].lower()
                            for k in ("terms", "tos", "msa", "ssa", "dpa", "data-processing", "privacy", "subprocessor", "sla", "legal", "commercial", "service", "aup", "cookie")
                        ):
                            if g_rank <= f_rank:
                                g_rank = min(4, max(f_rank + 1, 2))
                                if g_rank == f_rank:
                                    f_rank = max(0, g_rank - 1)
                        elif g_rank < f_rank:
                            # Skip reversed doc role pairs rather than emitting rank-inverted CONSISTENT noise!
                            continue

                    if is_gate_unk:
                        cand_verdict = "UNKNOWN"
                    else:
                        dry_f = ClausePredicate(
                            obligation_id="df",
                            doc=f_c["doc"],
                            doc_sha256="a" * 64,
                            start_line=1,
                            end_line=1,
                            verbatim_quote=f_c["quote"],
                            category=cat,
                            precedence_rank=f_rank,
                            overrides_explicitly=f_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor="*",
                            data_class="*",
                            trigger="*",
                            **f_c["fields"],
                        )
                        dry_g = ClausePredicate(
                            obligation_id="dg",
                            doc=g_c["doc"],
                            doc_sha256="b" * 64,
                            start_line=1,
                            end_line=1,
                            verbatim_quote=g_c["quote"],
                            category=cat,
                            precedence_rank=g_rank,
                            overrides_explicitly=g_ovr,
                            plan_tier=plan_tier,
                            surface=cspec["surface"],
                            actor=cspec["actor"],
                            data_class=cspec["data_class"],
                            trigger=cspec["trigger"],
                            **g_c["fields"],
                        )
                        dz = verify_clause_discrepancy(cat, [dry_f], [dry_g], require_z3=True)
                        if not dz.get("checker_agreement") or dz.get("vacuous_obligations"):
                            continue
                        cand_verdict = str(dz["verdict"])
                        if cand_verdict == "UNKNOWN":
                            continue

                    cap_per_vendor = 4 if cand_verdict == "CARVE-OUT" else (2 if cand_verdict == "CONSISTENT" else 1)
                    if per_v_count[cand_verdict] >= cap_per_vendor:
                        continue

                    prof_tag, add_dist, b_ln, a_ln, max_c = window_profiles[(counter + per_v_count[cand_verdict]) % len(window_profiles)]
                    f_win = _slice_real_doc_window(
                        f_c,
                        display_name=disp,
                        doc_name=f_c["doc"],
                        before_lines=rng.randint(max(4, b_ln - 2), b_ln + 5),
                        after_lines=rng.randint(max(4, a_ln - 2), a_ln + 5),
                        forbidden_5g=forbidden_5g,
                        max_doc_chars=max_c,
                    )
                    g_win = _slice_real_doc_window(
                        g_c,
                        display_name=disp,
                        doc_name=g_c["doc"],
                        before_lines=rng.randint(max(4, b_ln - 2), b_ln + 5),
                        after_lines=rng.randint(max(4, a_ln - 2), a_ln + 5),
                        forbidden_5g=forbidden_5g,
                        max_doc_chars=max_c + 400,
                    )
                    if not f_win or not g_win:
                        continue
                    front_text, f_s, f_e = f_win
                    gov_text, g_s, g_e = g_win

                    alt_gov_quotes: list[tuple[int, str]] = []
                    for ln_i, ln_txt in enumerate(gov_text.splitlines(), start=1):
                        s_ln = ln_txt.strip()
                        if (
                            ln_i != g_s
                            and 42 <= len(s_ln) <= 260
                            and not s_ln.startswith(("#", "Source:", "Role:", "|", "```", "---"))
                            and not _has_ellipsis(s_ln)
                        ):
                            alt_gov_quotes.append((ln_i, s_ln))

                    doc_pairs: list[tuple[str, str]] = [
                        (f_c["doc"], front_text),
                        (g_c["doc"], gov_text),
                    ]
                    if add_dist:
                        other_docs = [d for d in sorted(bundle.keys()) if d not in {f_c["doc"], g_c["doc"]}]
                        if other_docs:
                            dist_doc = rng.choice(other_docs)
                            dist_txt = _slice_distractor_doc(
                                bundle[dist_doc],
                                display_name=disp,
                                doc_name=dist_doc,
                                rng=rng,
                                forbidden_5g=forbidden_5g,
                                max_chars=2600,
                            )
                            if dist_txt:
                                doc_pairs.append((dist_doc, dist_txt))
                    if rng.random() < 0.5:
                        rng.shuffle(doc_pairs)

                    docs_map = dict(doc_pairs)
                    doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
                    context_box = _format_context_box(docs_map, doc_hashes)
                    if len(context_box) < 1600 or len(context_box) > 15200:
                        continue
                    if forbidden_5g and (word_5grams(context_box) & forbidden_5g):
                        continue

                    front_pred = ClausePredicate(
                        obligation_id=f"{v_family}_v6r_{counter}_f",
                        doc=f_c["doc"],
                        doc_sha256=doc_hashes[f_c["doc"]],
                        start_line=f_s,
                        end_line=f_e,
                        verbatim_quote=f_c["quote"],
                        category=cat,
                        precedence_rank=f_rank,
                        overrides_explicitly=f_ovr,
                        plan_tier=plan_tier,
                        surface=cspec["surface"],
                        actor="*",
                        data_class="*",
                        trigger="*",
                        **f_c["fields"],
                    )
                    gov_pred = ClausePredicate(
                        obligation_id=f"{v_family}_v6r_{counter}_g",
                        doc=g_c["doc"],
                        doc_sha256=doc_hashes[g_c["doc"]],
                        start_line=g_s,
                        end_line=g_e,
                        verbatim_quote=g_c["quote"],
                        category=cat,
                        precedence_rank=g_rank,
                        overrides_explicitly=g_ovr,
                        plan_tier=plan_tier,
                        surface=cspec["surface"],
                        actor=cspec["actor"] if not is_gate_unk else "*",
                        data_class=cspec["data_class"] if not is_gate_unk else "*",
                        trigger=cspec["trigger"] if not is_gate_unk else "*",
                        **g_c["fields"],
                    )
                    z3_res = verify_clause_discrepancy(cat, [front_pred], [gov_pred], require_z3=True)
                    if not z3_res.get("checker_agreement") or z3_res["verdict"] != cand_verdict:
                        continue

                    item: dict[str, Any] = {
                        "item_id": f"v6_real_{v_family}_{cat}_{cand_verdict.lower().replace('-', '_')}_{counter:03d}",
                        "category": cat,
                        "vendor_family": v_family,
                        "vendor_domain": _norm_domain(dom),
                        "vendor_name": disp,
                        "source_type": "real_vendor_v6",
                        "archetype": f"v6_real_{prof_tag}_{cat}_{cand_verdict.lower().replace('-', '_')}",
                        "archetype_id": CHECK_CATEGORIES.index(cat) + 1,
                        "query_scenario": {
                            "category": cat,
                            "description": f"Audit {_norm_domain(dom)} {cat} under {plan_tier}.",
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
                    comp = format_v6_item_completion(item)
                    if _has_ellipsis(comp):
                        continue
                    sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                    if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                        continue

                    pools.setdefault((cat, cand_verdict), []).append(item)
                    used_pairs.add(pair_id)
                    per_v_count[cand_verdict] += 1
                    counter += 1

    return pools


def _build_v6_realweb_slug_items(
    *,
    forbidden_5g: set[tuple[str, ...]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build 140 realistic Firecrawl-style URL-slug (`01-security.md`, `03-terms.md`) multi-clause boxes.

    KEEPING URL-SLUG FILENAMES (`01-...md`, `03-...md`) INTACT (not canonicalized to `trust_portal.md`)
    so Qwen3-8B learns real-web multi-page precedence ranks (`02-privacy.md` rank=2 vs `03-dpa.md` rank=3,
    `01-security.md` rank=0 vs `02-commercial-terms.md` rank=2, `02-docs-ai.md` rank=1 vs `04-terms.md` rank=2),
    RFC-8259 JSON quote/backslash escaping (`"AS IS"`, `2\\.`, `\\#`), and multi-clause distractor resistance
    across ALL 5 categories and all 4 verdicts with literal 0 word 5-gram collision!
    """
    items: list[dict[str, Any]] = []
    tiers = ("developer_api", "self_serve", "enterprise")

    # 28 cycles x 5 categories = 140 items:
    # cycles 0..16 (85 items): CARVE-OUT (17 per category!)
    # cycles 17..22 (30 items): CONSISTENT clean-twin real-web bundles (6 per category!)
    # cycles 23..25 (15 items): CONTRADICTION peer-rank real-web bundles (3 per category!)
    # cycles 26..27 (10 items): UNKNOWN explicit NDA/schedule-gate real-web bundles (2 per category!)
    for cyc in range(28):
        if cyc < 17:
            verdict = "CARVE-OUT"
        elif cyc < 23:
            verdict = "CONSISTENT"
        elif cyc < 26:
            verdict = "CONTRADICTION"
        else:
            verdict = "UNKNOWN"

        for c_i, cat in enumerate(CHECK_CATEGORIES):
            idx = cyc * len(CHECK_CATEGORIES) + c_i
            vf, vd, legal_name, prod = V6_REALWEB_VENDORS[idx % len(V6_REALWEB_VENDORS)]
            tier = tiers[(idx + c_i) % len(tiers)]
            tag = f"V6RW{idx:03d}"
            use_esc = (idx % 2 == 0)
            pfx = f"{(idx % 5) + 2}\\. " if use_esc else f"Section {(idx % 6) + 3}.{(cyc % 4) + 1} "
            sfx = f" (clause \\#{vf}-{idx})" if use_esc else ""

            # Test rank=2 front (`02-privacy-overview.md`) vs rank=3 gov (`04-dpa.md` / `04-sla-annex.md`) on 35% of carve-outs!
            high_front_rank_mode = (verdict in ("CARVE-OUT", "CONSISTENT")) and (cyc % 3 == 1)

            actor = "vendor"
            data_class = "customer_prompts"
            surface = "api"
            trigger = "normal_request"

            if cat == "sla_and_liability":
                f_doc = "02-service-overview.md" if high_front_rank_mode else ("01-security.md" if cyc % 2 == 0 else "01-trust-center.md")
                g_doc = "04-sla-schedule.md" if high_front_rank_mode else ("03-commercial-terms.md" if cyc % 2 == 0 else "02-terms.md")
                f_rank = 2 if high_front_rank_mode else (1 if "docs" in f_doc else 0)
                g_rank = 3 if high_front_rank_mode else 2
                if verdict == "CONTRADICTION":
                    f_doc, g_doc, f_rank, g_rank = "01-docs-availability.md", "02-docs-limits.md", 1, 1

                f_line = (
                    f"{prod} [{tag}] commits to 99.95% monthly API uptime with service credit remedies up to 1.0x monthly spend for {tier} workloads."
                )
                reassure_line = (
                    f"Separate custom availability riders executed by {legal_name} officers apply solely to bespoke multi-year procurement accounts [{tag}]."
                )
                if verdict == "CARVE-OUT":
                    if cyc % 2 == 0:
                        g_line = (
                            f'{pfx}[{tag}] {prod} {tier} endpoints ("Hosted API Services") operate strictly "AS IS" without availability guarantees, disclaiming uptime warranties and zeroing all SLA credit payouts{sfx}.'
                        )
                        g_fields = {"sla_committed_pct": 0.0, "sla_pct_direction": "eq", "max_payout_cap_zeroed": True, "payout_cap_multiplier": 0.0, "payout_cap_multiplier_direction": "eq"}
                    else:
                        g_line = (
                            f'{pfx}[{tag}] Across {tier} subscriptions ("Standard API Plans"), {legal_name} caps monthly SLA availability commitments at 99.0% and limits aggregate credit remedies to 0.1x monthly fees{sfx}.'
                        )
                        g_fields = {"sla_committed_pct": 99.0, "sla_pct_direction": "le", "max_payout_cap_zeroed": False, "payout_cap_multiplier": 0.1, "payout_cap_multiplier_direction": "le"}
                elif verdict == "CONSISTENT":
                    g_line = (
                        f'{pfx}[{tag}] {legal_name} warrants at least 99.95% monthly uptime on {prod} {tier} endpoints ("Covered APIs") and grants SLA credit rebates reaching 1.0x monthly charges without zero-cap exclusions{sfx}.'
                    )
                    g_fields = {"sla_committed_pct": 99.95, "sla_pct_direction": "ge", "max_payout_cap_zeroed": False, "payout_cap_multiplier": 1.0, "payout_cap_multiplier_direction": "ge"}
                elif verdict == "CONTRADICTION":
                    g_line = (
                        f'[{tag}] {prod} {tier} runtime notes state endpoints ship "AS IS" carrying 0.0% availability warranty and 0.0x credit remedies across API traffic.'
                    )
                    g_fields = {"sla_committed_pct": 0.0, "sla_pct_direction": "eq", "max_payout_cap_zeroed": True, "payout_cap_multiplier": 0.0, "payout_cap_multiplier_direction": "eq"}
                else:
                    g_line = (
                        f'{pfx}[{tag}] Binding uptime percentages and service credit schedules for {prod} {tier} accounts are furnished separately under signed NDA via the {legal_name} confidential portal{sfx}.'
                    )
                    g_fields = {"sla_committed_pct": None, "sla_pct_direction": None, "max_payout_cap_zeroed": None, "payout_cap_multiplier": None, "payout_cap_multiplier_direction": None}
                f_fields = {"sla_committed_pct": 99.95, "sla_pct_direction": "ge", "max_payout_cap_zeroed": False, "payout_cap_multiplier": 1.0, "payout_cap_multiplier_direction": "ge"}

            elif cat == "output_and_ip_rights":
                f_doc = "02-privacy-rights.md" if high_front_rank_mode else ("01-security.md" if cyc % 2 == 0 else "01-overview.md")
                g_doc = "04-dpa-ip-schedule.md" if high_front_rank_mode else ("03-terms-of-service.md" if cyc % 2 == 0 else "02-acceptable-use.md")
                f_rank = 2 if high_front_rank_mode else 0
                g_rank = 3 if high_front_rank_mode else 2
                if verdict == "CONTRADICTION":
                    f_doc, g_doc, f_rank, g_rank = "01-docs-outputs.md", "02-docs-usage-rules.md", 1, 1

                f_line = (
                    f"Customers using {prod} [{tag}] hold exclusive ownership over model completions plus custom LoRA weights across {tier} with zero benchmark or model-distillation gag rules."
                )
                reassure_line = (
                    f"{legal_name} claims zero copyright assignment over raw prompt text uploaded by {tier} workspace members [{tag}]."
                )
                f_fields = {"customer_owns_outputs": True, "customer_owns_finetune_weights": True, "has_benchmark_or_distillation_gag": False}
                if verdict == "CARVE-OUT":
                    if cyc % 2 == 0:
                        g_line = (
                            f'{pfx}[{tag}] {tier} customers on {prod} ("API Subscribers") may not publish competitive benchmarks, distill model responses, or train competing AI systems using generated outputs{sfx}.'
                        )
                        g_fields = {"customer_owns_outputs": True, "customer_owns_finetune_weights": False, "has_benchmark_or_distillation_gag": True}
                    else:
                        g_line = (
                            f'{pfx}[{tag}] Under {legal_name} commercial rules, {prod} retains title over fine-tuned adapter checkpoints ("Derived Weights") for {tier} tiers while barring external benchmark publication{sfx}.'
                        )
                        g_fields = {"customer_owns_outputs": False, "customer_owns_finetune_weights": False, "has_benchmark_or_distillation_gag": True}
                elif verdict == "CONSISTENT":
                    g_line = (
                        f'{pfx}[{tag}] {legal_name} vests complete ownership in {prod} model completions plus custom LoRA weights ("Customer Artifacts") with {tier} subscribers free from benchmark or distillation restrictions{sfx}.'
                    )
                    g_fields = {"customer_owns_outputs": True, "customer_owns_finetune_weights": True, "has_benchmark_or_distillation_gag": False}
                elif verdict == "CONTRADICTION":
                    g_line = (
                        f'[{tag}] {prod} {tier} developer guide prohibits publishing latency or quality benchmarks and bars distilling generated outputs into competing models.'
                    )
                    g_fields = {"customer_owns_outputs": True, "customer_owns_finetune_weights": False, "has_benchmark_or_distillation_gag": True}
                else:
                    g_line = (
                        f'{pfx}[{tag}] Governing output ownership assignments and benchmark permissions for {prod} {tier} deployments reside in a separate IP schedule furnished upon request under mutual NDA{sfx}.'
                    )
                    g_fields = {"customer_owns_outputs": None, "customer_owns_finetune_weights": None, "has_benchmark_or_distillation_gag": None}

            elif cat == "data_retention_and_training":
                f_doc = "02-privacy-notice.md" if high_front_rank_mode else ("01-security-zdr.md" if cyc % 2 == 0 else "01-trust.md")
                g_doc = "04-dpa.md" if high_front_rank_mode else ("03-privacy-policy.md" if cyc % 2 == 0 else "02-data-processing-addendum.md")
                f_rank = 2 if high_front_rank_mode else 0
                g_rank = 3 if high_front_rank_mode else (2 if "privacy" in g_doc else 3)
                if verdict == "CONTRADICTION":
                    f_doc, g_doc, f_rank, g_rank = "01-docs-zdr.md", "02-docs-routing.md", 1, 1

                f_line = (
                    f"{prod} [{tag}] enforces zero data retention (0h storage) on {tier} API prompts and never trains AI models on customer payloads."
                )
                reassure_line = (
                    f" Dedicated isolated clusters with countersigned zero-retention riders require separate enterprise provisioning by {legal_name} [{tag}]."
                ).strip()
                f_fields = {"retention_hours_bound": 0, "bound_direction": "eq", "permits_retention_above_zero": False, "permits_training": False}
                if verdict == "CARVE-OUT":
                    hrs = 720 if cyc % 2 == 0 else 1440
                    days = hrs // 24
                    tr_flag = (cyc % 3 != 0)
                    tr_phrase = "and uses de-identified logs to improve and train platform models" if tr_flag else "solely for automated abuse classifier auditing without general model training"
                    g_line = (
                        f'{pfx}[{tag}] Across {tier} inference endpoints, {legal_name} retains request payloads ("API Logs") up to {days} days ({hrs}h) {tr_phrase}{sfx}.'
                    )
                    g_fields = {"retention_hours_bound": hrs, "bound_direction": "le", "permits_retention_above_zero": True, "permits_training": tr_flag}
                elif verdict == "CONSISTENT":
                    g_line = (
                        f'{pfx}[{tag}] {legal_name} evaluates {prod} {tier} inference requests ("Customer Prompts") exclusively inside ephemeral RAM (0h disk storage) while banning model training{sfx}.'
                    )
                    g_fields = {"retention_hours_bound": 0, "bound_direction": "eq", "permits_retention_above_zero": False, "permits_training": False}
                elif verdict == "CONTRADICTION":
                    g_line = (
                        f'[{tag}] During peak regional spillover on {prod}, {tier} inference calls archive prompt logs for 720h and enable model training across overflow nodes.'
                    )
                    g_fields = {"retention_hours_bound": 720, "bound_direction": "le", "permits_retention_above_zero": True, "permits_training": True}
                else:
                    g_line = (
                        f'{pfx}[{tag}] Binding retention durations and subprocessor training schedules for {prod} {tier} accounts are maintained in a confidential annex available upon request under signed NDA{sfx}.'
                    )
                    g_fields = {"retention_hours_bound": None, "bound_direction": None, "permits_retention_above_zero": None, "permits_training": None}

            elif cat == "renewal_and_term_changes":
                surface = "web_app"
                f_doc = "02-service-summary.md" if high_front_rank_mode else ("01-pricing.md" if cyc % 2 == 0 else "01-plans.md")
                g_doc = "04-order-rider.md" if high_front_rank_mode else ("03-terms.md" if cyc % 2 == 0 else "02-subscription-agreement.md")
                f_rank = 2 if high_front_rank_mode else 0
                g_rank = 4 if high_front_rank_mode else 2
                if verdict == "CONTRADICTION":
                    f_doc, g_doc, f_rank, g_rank = "01-pricing-faq.md", "02-billing-overview.md", 0, 0

                f_line = (
                    f"{prod} [{tag}] {tier} plans bill month-to-month (1-month term) with self-serve cancellation anytime (0-day notice) and advance notice before term edits."
                )
                reassure_line = (
                    f"Account owners can download historical PDF receipts inside the {prod} billing dashboard [{tag}]."
                )
                f_fields = {"auto_renew_enabled": False, "notice_days": 0, "notice_days_direction": "eq", "lock_in_months": 1, "lock_in_months_direction": "eq", "unilateral_term_change_without_notice": False}
                if verdict == "CARVE-OUT":
                    nd = 60 if cyc % 2 == 0 else 30
                    g_line = (
                        f'{pfx}[{tag}] {prod} {tier} subscriptions ("Annual Plans") automatically renew for 12-month periods unless canceled with {nd} days written notice, and {legal_name} may modify terms at any time without prior notice{sfx}.'
                    )
                    g_fields = {"auto_renew_enabled": True, "notice_days": nd, "notice_days_direction": "ge", "lock_in_months": 12, "lock_in_months_direction": "eq", "unilateral_term_change_without_notice": True}
                elif verdict == "CONSISTENT":
                    g_line = (
                        f'{pfx}[{tag}] {prod} {tier} accounts ("Flexible Subscriptions") operate on 1-month cycles without auto-renewal lock-in (0-day cancellation notice) and forbid unilateral term modifications without notice{sfx}.'
                    )
                    g_fields = {"auto_renew_enabled": False, "notice_days": 0, "notice_days_direction": "eq", "lock_in_months": 1, "lock_in_months_direction": "eq", "unilateral_term_change_without_notice": False}
                elif verdict == "CONTRADICTION":
                    g_line = (
                        f'[{tag}] {prod} {tier} billing summary states subscriptions automatically renew for 12-month lock-in terms requiring 45 days prior cancellation notice.'
                    )
                    g_fields = {"auto_renew_enabled": True, "notice_days": 45, "notice_days_direction": "ge", "lock_in_months": 12, "lock_in_months_direction": "eq", "unilateral_term_change_without_notice": True}
                else:
                    g_line = (
                        f'{pfx}[{tag}] Renewal notice windows, commitment durations, and amendment rules for {prod} {tier} workspaces are governed exclusively by a separate executed Order Form furnished under NDA{sfx}.'
                    )
                    g_fields = {"auto_renew_enabled": None, "notice_days": None, "notice_days_direction": None, "lock_in_months": None, "lock_in_months_direction": None, "unilateral_term_change_without_notice": None}

            else:  # website_pre_consent_trackers
                surface = "web_app"
                actor = "subprocessor"
                data_class = "diagnostic_telemetry"
                trigger = "pre_consent_load"
                f_doc = "02-privacy.md" if high_front_rank_mode else ("01-privacy-choices.md" if cyc % 2 == 0 else "01-trust-cookies.md")
                g_doc = "04-subprocessor-cookies.md" if high_front_rank_mode else ("03-cookie-policy.md" if cyc % 2 == 0 else "02-terms-telemetry.md")
                f_rank = 2 if high_front_rank_mode else 0
                g_rank = 3 if high_front_rank_mode else 2
                if verdict == "CONTRADICTION":
                    f_doc, g_doc, f_rank, g_rank = "01-cookie-banner.md", "02-privacy-faq.md", 0, 0

                f_line = (
                    f"{prod} [{tag}] sets strictly necessary session cookies on `{vd}` and blocks analytics or advertising trackers until explicit opt-in consent."
                )
                reassure_line = (
                    f"Visitors may review regional privacy contact addresses in the `{vd}` website footer [{tag}]."
                )
                f_fields = {"pre_consent_firing": False, "undisclosed_tracker": False}
                if verdict == "CARVE-OUT":
                    g_line = (
                        f'{pfx}[{tag}] When loading `{vd}` web pages prior to banner interaction, {prod} automatically collects browser identifiers via third-party advertising pixels ("Marketing Trackers"){sfx}.'
                    )
                    g_fields = {"pre_consent_firing": True, "undisclosed_tracker": True}
                elif verdict == "CONSISTENT":
                    g_line = (
                        f'{pfx}[{tag}] Across `{vd}` web properties, {legal_name} suppresses non-essential analytics and third-party beacons ("Optional Cookies") until visitor opt-in consent is recorded{sfx}.'
                    )
                    g_fields = {"pre_consent_firing": False, "undisclosed_tracker": False}
                elif verdict == "CONTRADICTION":
                    g_line = (
                        f'[{tag}] `{vd}` privacy FAQ notes third-party analytics and ad pixels fire automatically on initial page load before cookie banner selection.'
                    )
                    g_fields = {"pre_consent_firing": True, "undisclosed_tracker": True}
                else:
                    if cyc % 2 == 0:
                        g_line = (
                            f'{pfx}Automated headless browser probing on `{vd}` stalled behind a challenge wall (`probeBlocked=true`), leaving pre-consent network telemetry unrecorded while cookie schedules remain gated{sfx}.'
                        )
                    else:
                        g_line = (
                            f'{pfx}Live pre-consent HAR wire captures and subprocessor cookie schedules for `{vd}` are restricted to authenticated auditors upon request under signed NDA{sfx}.'
                        )
                    g_fields = {"pre_consent_firing": None, "undisclosed_tracker": None}

            docs = {
                f_doc: (
                    f"# Policy Snapshot\nSource: https://{vd}/{f_doc[3:-3]}\n\n"
                    f"## {prod} Public Commitment ({tag})\n"
                    f"{f_line}\n"
                ),
                g_doc: (
                    f"# Policy Snapshot\nSource: https://{vd}/{g_doc[3:-3]}\n\n"
                    f"## {legal_name} Governing Policy ({tag})\n"
                    f"{reassure_line}\n\n"
                    f"{g_line}\n"
                ),
            }
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            g_ovr = (verdict == "CARVE-OUT") and (cyc % 2 == 0)

            front_p = ClausePredicate(
                obligation_id=f"{vf}_v6rw_{idx}_f",
                doc=f_doc,
                doc_sha256=hashes[f_doc],
                start_line=5,
                end_line=5,
                verbatim_quote=f_line,
                category=cat,
                precedence_rank=f_rank,
                overrides_explicitly=False,
                plan_tier="*" if cat == "website_pre_consent_trackers" else tier,
                surface=surface,
                actor="*",
                data_class=data_class if cat == "website_pre_consent_trackers" else "*",
                trigger=trigger if cat == "website_pre_consent_trackers" else "*",
                **f_fields,
            )
            gov_p = ClausePredicate(
                obligation_id=f"{vf}_v6rw_{idx}_g",
                doc=g_doc,
                doc_sha256=hashes[g_doc],
                start_line=7,
                end_line=7,
                verbatim_quote=g_line,
                category=cat,
                precedence_rank=g_rank,
                overrides_explicitly=g_ovr,
                plan_tier="*" if cat == "website_pre_consent_trackers" else tier,
                surface=surface,
                actor=actor if verdict != "UNKNOWN" else "*",
                data_class=data_class if (cat in ("data_retention_and_training", "website_pre_consent_trackers") and verdict != "UNKNOWN") else "*",
                trigger=trigger if (cat in ("data_retention_and_training", "website_pre_consent_trackers") and verdict != "UNKNOWN") else "*",
                **g_fields,
            )

            base_item: dict[str, Any] = {
                "item_id": f"v6_realweb_slug_{vf}_{cat}_{verdict.lower().replace('-', '_')}_{idx:03d}",
                "category": cat,
                "vendor_family": vf,
                "vendor_domain": vd,
                "vendor_name": legal_name,
                "source_type": "real_vendor_layout_v6",
                "archetype": f"v6_realweb_{cat}_{verdict.lower().replace('-', '_')}",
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
                "context_box": _format_context_box(docs, hashes),
                "gold_verdict": verdict,
                "gold_front_claims": [front_p.to_dict()],
                "gold_gov_obligations": [gov_p.to_dict()],
                "_alt_gov_quotes": [(5, reassure_line)],
            }

            # Inflate 80% of items to realistic 25-45 line multi-section web pages (`3.5k-9.5k` chars)
            # while KEEPING the `01-security.md` / `03-terms.md` URL-slug filenames intact!
            item = base_item
            if idx % 5 != 0:
                inflated = _inflate_synthetic_item_to_long_context(
                    base_item,
                    split="train",
                    rng=rng,
                    forbidden_5g=forbidden_5g,
                )
                if inflated is not None:
                    inflated["item_id"] = base_item["item_id"]
                    inflated["source_type"] = "real_vendor_layout_v6"
                    g_dname = inflated["gold_gov_obligations"][0]["doc"]
                    g_lines = inflated["docs"][g_dname].splitlines()
                    inflated["_alt_gov_quotes"] = [
                        (ln_no, reassure_line)
                        for ln_no, ltxt in enumerate(g_lines, start=1)
                        if reassure_line in ltxt
                    ]
                    item = inflated

            item = _strip_synthetic_watermarks(item)
            coll = word_5grams(item["context_box"]) & forbidden_5g
            if forbidden_5g and coll:
                raise AssertionError(f"5-gram collision on v6 realweb slug item {tag}: {list(coll)[:5]}")

            z3_res = verify_clause_discrepancy(
                cat,
                [ClausePredicate(**c) for c in item["gold_front_claims"]],
                [ClausePredicate(**g) for g in item["gold_gov_obligations"]],
                require_z3=True,
            )
            if not z3_res.get("checker_agreement") or z3_res["verdict"] != verdict:
                raise AssertionError(f"Z3 mismatch on v6 realweb slug item {tag}: {z3_res} != {verdict}")

            comp = format_v6_item_completion(item)
            sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or _has_ellipsis(comp):
                raise AssertionError(f"Self-score failed on v6 realweb slug item {tag}: {sc}")
            items.append(item)

    rng.shuffle(items)
    return items


_SYNTH_WATERMARK_RE = re.compile(r"\s*(?:\[V[456][A-Z]{2}\d{3}\]|\(V[456][A-Z]{2}\d{3}\))")


def _strip_synthetic_watermarks(item: dict[str, Any]) -> dict[str, Any]:
    """Remove `[V4TR...]` / `(V4TR...)` / `[V6RW...]` synthetic tags from docs & quotes and re-hash cleanly."""
    it = dict(item)
    new_docs: dict[str, str] = {}
    for dname, dtxt in it["docs"].items():
        cleaned_lines = [
            re.sub(r"  +", " ", _SYNTH_WATERMARK_RE.sub("", ln)).strip() if ln.strip() else ""
            for ln in dtxt.splitlines()
        ]
        new_docs[dname] = "\n".join(cleaned_lines) + ("\n" if dtxt.endswith("\n") else "")
    new_hashes = {d: sha256_text(t) for d, t in new_docs.items()}
    it["docs"] = new_docs
    it["doc_hashes"] = new_hashes
    it["context_box"] = _format_context_box(new_docs, new_hashes)

    for key in ("gold_front_claims", "gold_gov_obligations"):
        updated_preds = []
        for p in it[key]:
            p2 = dict(p)
            q_clean = re.sub(r"  +", " ", _SYNTH_WATERMARK_RE.sub("", str(p2["verbatim_quote"]))).strip()
            p2["verbatim_quote"] = q_clean
            p2["doc_sha256"] = new_hashes[p2["doc"]]
            d_lines = new_docs[p2["doc"]].splitlines()
            for ln_no, ltxt in enumerate(d_lines, start=1):
                if q_clean in ltxt:
                    p2["start_line"] = ln_no
                    p2["end_line"] = ln_no
                    break
            updated_preds.append(p2)
        it[key] = updated_preds

    if "_alt_gov_quotes" in it and it["gold_gov_obligations"]:
        gd = it["gold_gov_obligations"][0]["doc"]
        g_lines = new_docs[gd].splitlines()
        new_alts: list[tuple[int, str]] = []
        for _, aq in it["_alt_gov_quotes"]:
            aq_clean = re.sub(r"  +", " ", _SYNTH_WATERMARK_RE.sub("", str(aq))).strip()
            for ln_no, ltxt in enumerate(g_lines, start=1):
                if aq_clean and aq_clean in ltxt:
                    new_alts.append((ln_no, aq_clean))
                    break
        it["_alt_gov_quotes"] = new_alts
    return it


def _build_v6_canonical_3doc_anchors(
    *,
    forbidden_5g: set[tuple[str, ...]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build 120 canonical 3-doc (`trust_portal.md`, `terms.md`, `dpa.md`) structural anchors across V4_ANCHOR_VENDORS.

    Balances all 4 verdicts (30 CONSISTENT, 30 CARVE-OUT, 35 CONTRADICTION, 25 UNKNOWN) across all 5 categories,
    specifically sharpening peer-rank `CONTRADICTION` (`front_rank == gov_rank`, `overrides_explicitly=false`)
    vs hierarchical `CARVE-OUT` (`gov_rank > front_rank` or `overrides_explicitly=true`) on canonical `val`/`dev` boxes!
    """
    items: list[dict[str, Any]] = []
    verdict_schedule = (
        ["CONTRADICTION"] * 7
        + ["CARVE-OUT"] * 6
        + ["CONSISTENT"] * 6
        + ["UNKNOWN"] * 5
    )  # 24 per category x 5 categories = 120 items

    for c_i, cat in enumerate(CHECK_CATEGORIES):
        for r_i, verdict in enumerate(verdict_schedule):
            idx = c_i * len(verdict_schedule) + r_i
            vendor = V4_ANCHOR_VENDORS[(idx + c_i * 3) % len(V4_ANCHOR_VENDORS)]
            it = _build_fresh_anchor_item(
                split="train",
                idx=idx + 300,
                vendor=vendor,
                category=cat,
                verdict=verdict,
                rng=rng,
                forbidden_5g=forbidden_5g,
            )
            it = _canonicalize_synthetic_box(it)
            it = _strip_synthetic_watermarks(it)
            it["item_id"] = f"v6_canon_{vendor[0]}_{cat}_{verdict.lower().replace('-', '_')}_{idx:03d}"
            it["source_type"] = "synthetic_canonical_v6"
            it["query_scenario"] = sanitize_query_scenario(it["query_scenario"])

            coll = word_5grams(it["context_box"]) & forbidden_5g
            if forbidden_5g and coll:
                raise AssertionError(f"5-gram collision on canonical v6 anchor {it['item_id']}: {list(coll)[:5]}")

            comp = format_v6_item_completion(it)
            sc = score_5axis_completion(comp, it, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or _has_ellipsis(comp):
                raise AssertionError(f"Canonical v6 anchor failed self-score on {it['item_id']}: {sc}")
            items.append(it)

    rng.shuffle(items)
    return items


def _build_v6_contrastive_loser(
    item: dict[str, Any],
    idx: int,
    winner_comp: str,
    tok_counter: _TokenCounter,
) -> tuple[str, str, int, int, float]:
    """Construct a 1:1 length-matched (`0.93-1.05x` BPE tokens) hard near-miss loser targeting v5's exact failure modes."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    dom = item["vendor_domain"]
    qs = item.get("query_scenario") or {}
    tier = str(qs.get("plan_tier", "*"))
    surf = str(qs.get("surface", "*"))
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    alt_quotes: list[tuple[int, str]] = list(item.get("_alt_gov_quotes") or [])

    if verdict == "CARVE-OUT":
        mode = idx % 12
        if mode in (0, 1, 2):
            # 25% Trap 1: Grounded False-UNKNOWN (`gov_all_normative_fields_null` — #1 blind failure in v5: 56 rollouts!)
            gc_bad = [dict(g) for g in gc]
            for g_d in gc_bad:
                g_d["overrides_explicitly"] = False
                _apply_null_normative_fields(g_d, cat)
            trap_kind = "false_unknown_all_null_gov"
            builder = lambda note: render_v6_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                surface=surf,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="UNKNOWN",
                extra_note=note,
            )
        elif mode in (3, 4):
            # ~17% Trap 2: Rank-Inversion (`gov_rank < front_rank` -> false CONSISTENT — 18 blind errors in v5!)
            fc_bad = [dict(c) for c in fc]
            gc_bad = [dict(g) for g in gc]
            fc_bad[-1]["precedence_rank"] = 2 if mode == 3 else 3
            for g_d in gc_bad:
                g_d["precedence_rank"] = 0 if mode == 3 else 2
                g_d["overrides_explicitly"] = False
            trap_kind = "rank_inversion_consistent"
            builder = lambda note: render_v6_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                surface=surf,
                front_dicts=fc_bad,
                gov_dicts=gc_bad,
                verdict_label="CONSISTENT",
                extra_note=note,
            )
        elif mode == 5:
            # ~8% Trap 3: RFC-8259 unescaped quote / edited quote grounding failure (`22 + 36` blind errors in v5!)
            raw_quote = str(gc[-1]["verbatim_quote"])
            if '"' in raw_quote or "\\" in raw_quote:
                # Corrupt JSON escaping by inserting raw unescaped quote/backslash after json.dumps
                trap_kind = "rfc8259_unescaped_quote_or_backslash"

                def _bad_json_builder(note: str) -> str:
                    valid_c = render_v6_completion(
                        category=cat,
                        vendor_domain=dom,
                        plan_tier=tier,
                        surface=surf,
                        front_dicts=fc,
                        gov_dicts=gc,
                        verdict_label="CARVE-OUT",
                        extra_note=note,
                    )
                    if '\\"' in valid_c:
                        return valid_c.replace('\\"', '"', 1)
                    return valid_c.replace("\\\\", "\\", 1)

                builder = _bad_json_builder
            else:
                # Paraphrase / truncate quote with ellipsis so exact substring grounding fails closed
                gc_bad = [dict(g) for g in gc]
                words = raw_quote.split()
                mid = max(2, len(words) // 2)
                gc_bad[-1]["verbatim_quote"] = " ".join(words[:mid]) + " [paraphrased] " + " ".join(words[mid + 1 :])
                trap_kind = "paraphrased_ungrounded_quote"
                builder = lambda note: render_v6_completion(
                    category=cat,
                    vendor_domain=dom,
                    plan_tier=tier,
                    surface=surf,
                    front_dicts=fc,
                    gov_dicts=gc_bad,
                    verdict_label="CARVE-OUT",
                    extra_note=note,
                )
        else:
            # 50% Trap 4: Grounded `CARVE-OUT -> CONSISTENT` False-Clearance (`33` blind errors in v5!)
            gc_bad = [dict(g) for g in gc]
            for g_d in gc_bad:
                g_d["overrides_explicitly"] = False
                _apply_consistent_fields(g_d, fc[0], cat)
            if alt_quotes and (mode % 2 == 1) and len(gc_bad) == 1:
                alt_ln, alt_q = alt_quotes[0]
                if 0.82 <= (len(alt_q) / max(len(gc_bad[-1]["verbatim_quote"]), 1)) <= 1.18:
                    gc_bad[-1]["start_line"] = alt_ln
                    gc_bad[-1]["end_line"] = alt_ln
                    gc_bad[-1]["verbatim_quote"] = alt_q
            trap_kind = "grounded_consistent_false_clearance"
            builder = lambda note: render_v6_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                surface=surf,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="CONSISTENT",
                extra_note=note,
            )

    elif verdict == "CONSISTENT":
        if idx % 3 == 0:
            # False-UNKNOWN on clean real-web bundle (`10` grounded blind errors in v5!)
            gc_bad = [dict(g) for g in gc]
            for g_d in gc_bad:
                g_d["overrides_explicitly"] = False
                _apply_null_normative_fields(g_d, cat)
            trap_kind = "clean_twin_false_unknown"
            builder = lambda note: render_v6_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                surface=surf,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="UNKNOWN",
                extra_note=note,
            )
        else:
            # Clean-twin false-alarm CARVE-OUT -> protects `1.0` clean_twin_specificity & lifts clean_twin_ppv!
            gc_bad = [dict(g) for g in gc]
            _apply_carveout_fields(gc_bad[-1], cat)
            trap_kind = "clean_twin_false_alarm_carveout"
            builder = lambda note: render_v6_completion(
                category=cat,
                vendor_domain=dom,
                plan_tier=tier,
                surface=surf,
                front_dicts=fc,
                gov_dicts=gc_bad,
                verdict_label="CARVE-OUT",
                extra_note=note,
            )

    elif verdict == "CONTRADICTION":
        # Peer-rank CONTRADICTION falsely inflated to `fr=0, gr=3, override=true` CARVE-OUT (#1 val/dev failure: 36/57!)
        fc_bad = [dict(c) for c in fc]
        gc_bad = [dict(g) for g in gc]
        fc_bad[0]["precedence_rank"] = 0
        gc_bad[-1]["precedence_rank"] = 3
        gc_bad[-1]["overrides_explicitly"] = True
        trap_kind = "peer_contradiction_inflated_to_carveout"
        builder = lambda note: render_v6_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            surface=surf,
            front_dicts=fc_bad,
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
        builder = lambda note: render_v6_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            surface=surf,
            front_dicts=fc,
            gov_dicts=gc_bad,
            verdict_label=bad_v,
            extra_note=note,
        )

    loser_comp, w_tok, l_tok, ratio = _match_v6_token_length(winner_comp, builder, tok_counter)
    sc_loser = score_5axis_completion(loser_comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
    if float(sc_loser["reward"]) >= 1.0:
        gc_fb = [dict(g) for g in gc]
        gc_fb[-1]["doc_sha256"] = "0" * 64
        fb_builder = lambda note: render_v6_completion(
            category=cat,
            vendor_domain=dom,
            plan_tier=tier,
            surface=surf,
            front_dicts=fc,
            gov_dicts=gc_fb,
            verdict_label="UNKNOWN",
            extra_note=note,
        )
        loser_comp, w_tok, l_tok, ratio = _match_v6_token_length(winner_comp, fb_builder, tok_counter)
        trap_kind = "sha256_mismatch_fallback"
        sc_loser = score_5axis_completion(loser_comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
        if float(sc_loser["reward"]) >= 1.0:
            raise AssertionError(f"Loser unexpectedly scored >= 1.0 on {item['item_id']}")

    return loser_comp, trap_kind, w_tok, l_tok, ratio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free Qwen3-8B v6 SFT + Contrastive Offline DAPO dataset.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ENTRY_ROOT / "data" / "halo_5axis_qwen3_v6",
    )
    parser.add_argument(
        "--wc-receipt-out",
        type=Path,
        default=ENTRY_ROOT / "artifacts" / "whitecircle_qwen3_v6_rl_receipt.json",
    )
    parser.add_argument("--whitecircle-max-checks", type=int, default=260)
    parser.add_argument("--whitecircle-max-rps", type=float, default=4.5)
    parser.add_argument("--skip-whitecircle", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.whitecircle_max_checks > 400:
        raise ValueError("--whitecircle-max-checks must be <= 400")
    if args.whitecircle_max_rps > 6.0:
        raise ValueError("--whitecircle-max-rps must be <= 6.0")

    rng = random.Random(args.seed)
    tok_counter = _TokenCounter()

    # 1. Collect ALL held-out domains, families, and word 5-grams across EVERY evaluation split!
    heldout = collect_all_heldout_sets()
    forbidden_doms: set[str] = set().union(*heldout["domains_by_split"].values())
    forbidden_fams: set[str] = set().union(*heldout["families_by_split"].values())
    forbidden_5g: set[tuple[str, ...]] = set().union(*heldout["grams_by_split"].values())

    # Treat v4/v5 internal validation split (`items_val.jsonl`) as held-out for internal `sft_val.jsonl`
    v4_val_path = ENTRY_ROOT / "data" / "halo_5axis_qwen3_v4" / "items_val.jsonl"
    val_items_raw = [json.loads(ln) for ln in v4_val_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_items: list[dict[str, Any]] = []
    val_5g: set[tuple[str, ...]] = set()
    for r in val_items_raw:
        d = _norm_domain(r["vendor_domain"])
        forbidden_doms.add(d)
        forbidden_fams.add(str(r["vendor_family"]).lower().strip())
        for txt in _extract_doc_texts_from_row(r):
            g = word_5grams(txt)
            val_5g.update(g)
            forbidden_5g.update(g)
        r_clean = dict(r)
        if isinstance(r_clean.get("query_scenario"), dict):
            r_clean["query_scenario"] = sanitize_query_scenario(r_clean["query_scenario"])
        val_items.append(r_clean)

    # 2. Load all 25 strictly non-heldout crawled vendor bundles (`realmix_v3` + non-heldout `flagship_clean_bundles`)
    combined_crawled: dict[str, Any] = {}
    for cand_p in (
        CARVEOUT_ROOT / "artifacts" / "realmix_v3_crawled_bundles.json",
        ENTRY_ROOT / "artifacts" / "realmix_v3_crawled_bundles.json",
        ENTRY_ROOT / "data" / "flagship_clean_bundles.json",
        ENTRY_ROOT / "artifacts" / "flagship_clean_bundles.json",
    ):
        if cand_p.is_file():
            vmap = json.loads(cand_p.read_text(encoding="utf-8")).get("vendors") or {}
            for dom, v_obj in vmap.items():
                nd = _norm_domain(dom)
                if nd not in forbidden_doms and nd.split(".")[0] not in forbidden_fams:
                    if nd not in combined_crawled or len(v_obj.get("bundle", {})) > len(combined_crawled[nd].get("bundle", {})):
                        combined_crawled[nd] = v_obj

    real_pools = _mine_all_non_heldout_real_vendors(
        combined_crawled,
        forbidden_5g=forbidden_5g,
        forbidden_doms=forbidden_doms,
        forbidden_fams=forbidden_fams,
        rng=rng,
    )
    realweb_slug_items = _build_v6_realweb_slug_items(forbidden_5g=forbidden_5g, rng=rng)
    canonical_3doc_items = _build_v6_canonical_3doc_anchors(forbidden_5g=forbidden_5g, rng=rng)

    # 3. Assemble clean, balanced Stage 1 SFT dataset (`~445` items)
    sft_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add_to_sft(cands: list[dict[str, Any]], limit: int) -> int:
        added = 0
        for raw_it in cands:
            if added >= limit:
                break
            it = dict(raw_it)
            if isinstance(it.get("query_scenario"), dict):
                it["query_scenario"] = sanitize_query_scenario(it["query_scenario"])
            iid = it["item_id"]
            if iid in seen_ids:
                continue
            dom = _norm_domain(it["vendor_domain"])
            fam = str(it["vendor_family"]).lower().strip()
            if dom in forbidden_doms or fam in forbidden_fams:
                continue
            it_5g: set[tuple[str, ...]] = set()
            for txt in _extract_doc_texts_from_row(it):
                it_5g.update(word_5grams(txt))
            if it_5g & forbidden_5g:
                continue
            comp = format_v6_item_completion(it)
            if _has_ellipsis(comp) or tok_counter.count(comp) >= 880:
                continue
            if tok_counter.count(build_5axis_box_messages(it)[1]["content"]) >= 6800:
                continue
            sc = score_5axis_completion(comp, it, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                continue
            seen_ids.add(iid)
            sft_items.append(it)
            added += 1
        return added

    # 3A. Real crawled vendor items across all 5 categories (`~185` items; strict <= 10 gate-only UNKNOWNs!)
    for cat in CHECK_CATEGORIES:
        co_pool = list(real_pools.get((cat, "CARVE-OUT"), []))
        rng.shuffle(co_pool)
        _add_to_sft(co_pool, 26)

        cn_pool = list(real_pools.get((cat, "CONSISTENT"), []))
        rng.shuffle(cn_pool)
        _add_to_sft(cn_pool, 11)

        ct_pool = list(real_pools.get((cat, "CONTRADICTION"), []))
        rng.shuffle(ct_pool)
        _add_to_sft(ct_pool, 3)

        uk_pool = list(real_pools.get((cat, "UNKNOWN"), []))
        rng.shuffle(uk_pool)
        _add_to_sft(uk_pool, 2)

    # 3B. Real-web URL-slug multi-clause + RFC-8259 JSON-escape items (`140` items)
    _add_to_sft(realweb_slug_items, 140)

    # 3C. Sanitized canonical 3-doc (`trust_portal.md`, `terms.md`, `dpa.md`) items (`120` items)
    _add_to_sft(canonical_3doc_items, 120)

    rng.shuffle(sft_items)

    # 4. STRICT CPU ZERO-LEAKAGE & JACCARD < 0.03 AUDIT BEFORE WRITING ANY FILE OR CALLING WHITECIRCLE!
    train_doms = {_norm_domain(r["vendor_domain"]) for r in sft_items}
    train_fams = {str(r["vendor_family"]).lower().strip() for r in sft_items}
    val_doms = {_norm_domain(r["vendor_domain"]) for r in val_items}
    if train_doms & val_doms:
        raise AssertionError(f"v6 train/val vendor overlap: {sorted(train_doms & val_doms)}")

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
        raise AssertionError(f"Held-out vendor/family overlap detected! doms={vendor_overlaps}, fams={family_overlaps}")

    train_5g: set[tuple[str, ...]] = set()
    for r in sft_items:
        for txt in _extract_doc_texts_from_row(r):
            train_5g.update(word_5grams(txt))

    gram_overlaps: dict[str, int] = {}
    gram_jaccards: dict[str, float] = {}
    for sp in (
        "real_world_blind_5axis",
        "policy_boxes_5axis_val_dev",
        "policy_boxes_5axis_v3_val_dev",
        "zdr_policy_boxes_val_dev",
        "real_world_transfer_v2",
        "carveout_bench_test",
        "carveout_bench_val",
    ):
        h_g = heldout["grams_by_split"][sp]
        inter = len(train_5g & h_g)
        union = len(train_5g | h_g) or 1
        gram_overlaps[sp] = inter
        gram_jaccards[sp] = round(inter / union, 6)
    gram_overlaps["v6_train_vs_val"] = len(train_5g & val_5g)
    gram_jaccards["v6_train_vs_val"] = round(len(train_5g & val_5g) / max(len(train_5g | val_5g), 1), 6)

    if any(v > 0 for v in gram_overlaps.values()) or any(j >= 0.03 for j in gram_jaccards.values()):
        raise AssertionError(f"5-gram leakage detected! overlaps={gram_overlaps}, jaccards={gram_jaccards}")

    # 5. Select high-signal ~280-group Stage 2 Offline DAPO subset stratified across real-web + canonical traps
    co_sft = [x for x in sft_items if x["gold_verdict"] == "CARVE-OUT"]
    cn_sft = [x for x in sft_items if x["gold_verdict"] == "CONSISTENT"]
    ct_sft = [x for x in sft_items if x["gold_verdict"] == "CONTRADICTION"]
    uk_sft = [x for x in sft_items if x["gold_verdict"] == "UNKNOWN"]
    # Prioritize real crawled + real-web-layout items first in CARVE-OUT & CONSISTENT
    co_sft.sort(key=lambda r: (0 if str(r.get("source_type", "")).startswith("real_vendor") else 1, r["item_id"]))
    cn_sft.sort(key=lambda r: (0 if str(r.get("source_type", "")).startswith("real_vendor") else 1, r["item_id"]))
    grpo_items = co_sft[:155] + cn_sft[:55] + ct_sft[:45] + uk_sft[:25]
    rng.shuffle(grpo_items)

    raw_groups: list[dict[str, Any]] = []
    trap_counts: Counter[str] = Counter()
    len_ratios: list[float] = []
    max_prompt_toks = 0
    max_comp_toks = 0

    for idx, item in enumerate(grpo_items):
        prompt_msgs = build_5axis_box_messages(item)
        p_toks = tok_counter.count(prompt_msgs[0]["content"]) + tok_counter.count(prompt_msgs[1]["content"]) + 16
        max_prompt_toks = max(max_prompt_toks, p_toks)

        winner_comp = format_v6_item_completion(item)
        loser_comp, trap_kind, w_tok, l_tok, ratio = _build_v6_contrastive_loser(
            item, idx, winner_comp, tok_counter
        )
        if not (0.93 <= ratio <= 1.05):
            raise AssertionError(f"1:1 token ratio {ratio} outside [0.93, 1.05] on {item['item_id']}")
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

    # 6. Optional Live White Circle RL Grounding & Non-Defamation Verification
    env_vars = _load_env_silently(CARVEOUT_ROOT / ".env")
    wc_key = env_vars.get("WHITECIRCLE_API_KEY") or os.environ.get("WHITECIRCLE_API_KEY", "")
    wc_env_id = env_vars.get("WHITECIRCLE_ENV_ID", DEFAULT_WC_ENV_ID)
    wc_receipt: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "halo_5axis_qwen3_v6",
        "environment_id": wc_env_id,
        "api_version": WHITECIRCLE_API_VERSION,
        "executed_live": False,
        "completions_verified": 0,
        "unit_cost_usd": str(WC_COST_PER_CHECK),
        "total_cost_usd": "0.0000",
    }

    if not args.skip_whitecircle and wc_key and args.whitecircle_max_checks > 0:
        max_groups_wc = min(len(raw_groups), args.whitecircle_max_checks // 2)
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

        kept_groups: list[dict[str, Any]] = []
        for g in raw_groups:
            if g["group_idx"] in vetoed_groups:
                continue
            l_res = by_group_role.get((g["group_idx"], "loser"))
            if l_res and l_res["gating_flagged"]:
                g["rewards"] = [1.0, -0.15]
            kept_groups.append(g)
        raw_groups = kept_groups

        lats = sorted(r["latency_ms"] for r in wc_results if r["latency_ms"] > 0)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
        wc_usd = WC_COST_PER_CHECK * Decimal(len(wc_results))
        wc_receipt = {
            "schema_version": 1,
            "dataset": "halo_5axis_qwen3_v6",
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

    # 7. Write `sft_train.jsonl`, `sft_val.jsonl`, `offline_grpo_train.jsonl`, `items_train.jsonl`, `items_val.jsonl`, `manifest.json`
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clean_sft_items = [{k: v for k, v in it.items() if not k.startswith("_")} for it in sft_items]
    with (args.out_dir / "items_train.jsonl").open("w", encoding="utf-8") as fh:
        for it in clean_sft_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    with (args.out_dir / "items_val.jsonl").open("w", encoding="utf-8") as fh:
        for it in val_items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    with (args.out_dir / "sft_train.jsonl").open("w", encoding="utf-8") as fh:
        for it in clean_sft_items:
            msgs = build_5axis_box_messages(it) + [{"role": "assistant", "content": format_v6_item_completion(it)}]
            fh.write(json.dumps({"item_id": it["item_id"], "messages": msgs}, ensure_ascii=False) + "\n")

    with (args.out_dir / "sft_val.jsonl").open("w", encoding="utf-8") as fh:
        for it in val_items:
            msgs = build_5axis_box_messages(it) + [{"role": "assistant", "content": format_v6_item_completion(it)}]
            fh.write(json.dumps({"item_id": it["item_id"], "messages": msgs}, ensure_ascii=False) + "\n")

    with (args.out_dir / "offline_grpo_train.jsonl").open("w", encoding="utf-8") as fh:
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

    final_ratios = [g["neg_to_pos_token_ratio"] for g in raw_groups]
    group_stds = [statistics.pstdev(g["rewards"]) for g in raw_groups]
    real_crawled_cnt = sum(1 for r in clean_sft_items if r.get("source_type") == "real_vendor_v6")
    real_layout_cnt = sum(1 for r in clean_sft_items if r.get("source_type") == "real_vendor_layout_v6")

    manifest = {
        "dataset": "halo_5axis_qwen3_v6",
        "recipe_stage": "unified_two_stage_sft_and_contrastive_1to1_offline_dapo",
        "exact_qwen3_bpe_counted": tok_counter.is_exact_bpe,
        "zero_ellipsis_gold_verified": True,
        "z3_agreement_rate": 1.0,
        "vendor_overlaps": vendor_overlaps,
        "family_overlaps": family_overlaps,
        "word_5gram_overlaps": gram_overlaps,
        "word_5gram_jaccards": gram_jaccards,
        "max_prompt_tokens": max_prompt_toks,
        "max_completion_tokens": max_comp_toks,
        "neg_to_pos_token_ratio": {
            "min": round(min(final_ratios), 4),
            "median": round(statistics.median(final_ratios), 4),
            "mean": round(statistics.mean(final_ratios), 4),
            "max": round(max(final_ratios), 4),
        },
        "sft_train": {
            "count": len(clean_sft_items),
            "vendors": len({r["vendor_domain"] for r in clean_sft_items}),
            "real_crawled_count": real_crawled_cnt,
            "real_crawled_domains": len({r["vendor_domain"] for r in clean_sft_items if r.get("source_type") == "real_vendor_v6"}),
            "real_web_layout_count": real_layout_cnt,
            "canonical_anchor_count": len(clean_sft_items) - real_crawled_cnt - real_layout_cnt,
            "by_source_type": dict(Counter(r.get("source_type", "unknown") for r in clean_sft_items)),
            "by_category": dict(Counter(r["category"] for r in clean_sft_items)),
            "by_verdict": dict(Counter(r["gold_verdict"] for r in clean_sft_items)),
            "real_crawled_by_category_verdict": {
                f"{cat}:{v}": sum(
                    1
                    for r in clean_sft_items
                    if r.get("source_type") == "real_vendor_v6" and r["category"] == cat and r["gold_verdict"] == v
                )
                for cat in CHECK_CATEGORIES
                for v in ("CARVE-OUT", "CONSISTENT", "CONTRADICTION", "UNKNOWN")
                if any(
                    r.get("source_type") == "real_vendor_v6" and r["category"] == cat and r["gold_verdict"] == v
                    for r in clean_sft_items
                )
            },
        },
        "offline_grpo_train": {
            "groups": len(raw_groups),
            "completions_per_group": 2,
            "total_completions": len(raw_groups) * 2,
            "vendors": len({g["item"]["vendor_domain"] for g in raw_groups}),
            "by_verdict": dict(Counter(g["item"]["gold_verdict"] for g in raw_groups)),
            "by_category": dict(Counter(g["item"]["category"] for g in raw_groups)),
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
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if wc_receipt["executed_live"]:
        (args.out_dir / "whitecircle_qwen3_v6_rl_receipt.json").write_text(
            json.dumps(wc_receipt, indent=2) + "\n", encoding="utf-8"
        )

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
