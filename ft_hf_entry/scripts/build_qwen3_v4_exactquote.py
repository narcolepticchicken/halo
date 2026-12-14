#!/usr/bin/env python3
"""Build `data/halo_5axis_qwen3_v4/` — Clean, Balanced, Exact-Quote Qwen3-8B v4 Dataset.

Directly fixes all four root causes uncovered in `qwen3_realmix_v3`:
1. Zero ellipsis poisoning: `<think>` traces NEVER contain `...`-truncated quote previews,
   and every positive target is strictly verified to have complete verbatim quotes with zero `...`.
2. Balanced 50/50 mix: 50% clean 5-axis synthetic anchors (fresh 0-5-gram-disjoint 2-3 doc
   clean twins / carve-outs / contradictions / UNKNOWN gates + multi-doc v3 precedence traps)
   and 50% real crawled long-context vendor bundles (`realmix_v3_crawled_bundles.json`, 19 train
   vendors strictly disjoint from the 27 held-out `real_world_blind` vendors).
3. Exact prompt & compact active-category JSON alignment with `scripts/eval_5axis_qwen3.py`
   (max completion < 900 tokens, zero risk of 2048-token truncation).
4. Length-balanced Offline GRPO groups explicitly penalizing `...`-truncated quotes, paraphrased
   quotes, false UNKNOWN, clean-twin false alarms, and gulled CONSISTENT without bloated negative
   completions that destabilize DAPO token-level gradients.
5. Strict CPU-verified 0 vendor overlap & 0 word 5-gram overlap vs `real_world_blind_5axis.jsonl`,
   `policy_boxes_5axis_{dev,val}.jsonl`, `policy_boxes_5axis_v3_{dev,val}.jsonl`,
   `zdr_policy_boxes_{dev,val}.jsonl`, `carveout_bench/{val,test}.jsonl`,
   `real_world_transfer/eval.jsonl`, and between v4 train and v4 val; 100% Z3 agreement.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import statistics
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
from carveout.schemas import sha256_text  # noqa: E402
from scripts.audit_training_leakage import (  # noqa: E402
    _extract_doc_texts_from_row,
    collect_all_heldout_sets,
    word_5grams,
)
from scripts.build_5axis_policy_boxes import _format_context_box  # noqa: E402
from scripts.build_qwen3_realmix_v3_dataset import (  # noqa: E402
    _ACTIVE_CATEGORY_FIELDS,
    _CORE_PRED_FIELDS,
    _find_ranked_clause_candidates,
    _inflate_synthetic_item_to_long_context,
    _slice_distractor_doc,
    _slice_real_doc_window,
    compact_predicate_dict,
)
from scripts.build_real_world_blind_5axis import (  # noqa: E402
    _CATEGORY_SEARCH_SPECS,
    _infer_plan_tier,
    _infer_rank,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    find_verbatim_quote_span_in_lines,
    sanitize_query_scenario,
    score_5axis_completion,
)

CARVEOUT_ROOT = ROOT.parent.parent / "carveout"
BUNDLES_PATH = (
    ROOT / "artifacts" / "realmix_v3_crawled_bundles.json"
    if (ROOT / "artifacts" / "realmix_v3_crawled_bundles.json").is_file()
    else CARVEOUT_ROOT / "artifacts" / "realmix_v3_crawled_bundles.json"
)
V3_TRAIN_PATH = (
    ROOT / "data" / "policy_boxes_5axis_v3_train.jsonl"
    if (ROOT / "data" / "policy_boxes_5axis_v3_train.jsonl").is_file()
    else CARVEOUT_ROOT / "data" / "policy_boxes_5axis_v3_train.jsonl"
)
OUT_DIR = ROOT / "data" / "halo_5axis_qwen3_v4"

# 25 brand-new synthetic anchor vendors (strictly disjoint from all existing repo splits)
V4_ANCHOR_VENDORS: list[tuple[str, str, str, str]] = [
    ("acornmesh", "acornmesh.ai", "AcornMesh Computing Inc.", "AcornMesh Cloud"),
    ("basaltgrid", "basaltgrid.dev", "BasaltGrid Systems Inc.", "BasaltGrid API"),
    ("cobaltloom", "cobaltloom.io", "CobaltLoom Technologies Ltd.", "CobaltLoom Studio"),
    ("driftwoodai", "driftwoodai.ai", "DriftwoodAI Engines Corp.", "DriftwoodAI Engine"),
    ("embervault", "embervault.dev", "EmberVault Infrastructure Inc.", "EmberVault Platform"),
    ("flintrelay", "flintrelay.io", "FlintRelay Networks Corp.", "FlintRelay Gateway"),
    ("graniteops", "graniteops.ai", "GraniteOps Software Inc.", "GraniteOps Runtime"),
    ("hemlockkv", "hemlockkv.dev", "HemlockKV Data Inc.", "HemlockKV Store"),
    ("indigobeam", "indigobeam.io", "IndigoBeam Inference Inc.", "IndigoBeam Core"),
    ("jasperserve", "jasperserve.ai", "JasperServe Compute Ltd.", "JasperServe Hub"),
    ("kestrelnet", "kestrelnet.dev", "KestrelNet Cloud Inc.", "KestrelNet Edge"),
    ("larchproxy", "larchproxy.io", "LarchProxy Routing Inc.", "LarchProxy Service"),
    ("marblemind", "marblemind.ai", "MarbleMind Analytics Corp.", "MarbleMind Suite"),
    ("nickelflow", "nickelflow.dev", "NickelFlow Systems Inc.", "NickelFlow Router"),
    ("ochrebox", "ochrebox.io", "OchreBox Security Inc.", "OchreBox Isolation"),
    ("pebbleml", "pebbleml.ai", "PebbleML Platforms Inc.", "PebbleML Serving"),
    ("quartzlane", "quartzlane.dev", "QuartzLane Fabric Corp.", "QuartzLane Fabric"),
    ("redwoodapi", "redwoodapi.io", "RedwoodAPI Gateways Inc.", "RedwoodAPI Proxy"),
    ("saffroncpu", "saffroncpu.ai", "SaffronCPU Engines Ltd.", "SaffronCPU Cluster"),
    ("thistleops", "thistleops.dev", "ThistleOps Cloud Inc.", "ThistleOps Control"),
    ("umberstack", "umberstack.io", "UmberStack Hosting Inc.", "UmberStack Mesh"),
    ("verdigrisai", "verdigrisai.ai", "VerdigrisAI Corp.", "VerdigrisAI Inference"),
    ("willowpod", "willowpod.dev", "WillowPod Runtime Inc.", "WillowPod Engine"),
    ("xylemcloud", "xylemcloud.io", "XylemCloud Platforms Ltd.", "XylemCloud API"),
    ("yarrowdata", "yarrowdata.ai", "YarrowData Systems Inc.", "YarrowData Hub"),
]

# 5 fresh synthetic validation vendors (strictly disjoint from all train & held-out splits)
V4_VAL_ANCHOR_VENDORS: list[tuple[str, str, str, str]] = [
    ("zinniacube", "zinniacube.ai", "ZinniaCube Labs Inc.", "ZinniaCube Core"),
    ("alderspine", "alderspine.dev", "AlderSpine Computing Inc.", "AlderSpine API"),
    ("birchpulse", "birchpulse.io", "BirchPulse Networks Corp.", "BirchPulse Edge"),
    ("cedarspark", "cedarspark.ai", "CedarSpark Inference Inc.", "CedarSpark Hub"),
    ("dunescale", "dunescale.dev", "DuneScale Cloud Ltd.", "DuneScale Fabric"),
]

_TIERS = ("developer_api", "enterprise", "self_serve")
_SUBPROCESSORS = (
    "NordicRack GmbH",
    "IberiaNodes S.A.",
    "AlpineCompute AG",
    "BalticSilicon OU",
    "CelticMetal Ltd.",
)


def build_v4_think_trace(item: dict[str, Any]) -> str:
    """Concise, structured, ZERO-ellipsis reasoning trace (~45-70 tokens)."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    tier = item["query_scenario"].get("plan_tier", "*")
    f0 = item["gold_front_claims"][0]
    g_parts = [
        f"{g['doc']} L{g['start_line']}-{g['end_line']} (rank={g['precedence_rank']}, "
        f"override={str(g['overrides_explicitly']).lower()})"
        for g in item["gold_gov_obligations"]
    ]
    return (
        f"Category: {cat} | Vendor: {item['vendor_domain']} | Tier: {tier}\n"
        f"Front claim: {f0['doc']} L{f0['start_line']}-{f0['end_line']} (rank={f0['precedence_rank']})\n"
        f"Governing clause(s): {'; '.join(g_parts)}\n"
        f"Exact verbatim quotes grounded and active-category predicates yield Z3 verdict={verdict}."
    )


def format_v4_completion(item: dict[str, Any]) -> str:
    """Emit zero-ellipsis <think> + compact active-category JSON."""
    cat = item["category"]
    payload = {
        "category": cat,
        "front_claims": [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]],
        "gov_obligations": [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]],
    }
    comp = f"<think>\n{build_v4_think_trace(item)}\n</think>\n" + json.dumps(payload, ensure_ascii=False)
    return comp


def _approx_tokens(text: str) -> int:
    # Conservative char/3.4 approximation for Qwen3 BPE on JSON + legal English
    return max(1, int(len(text) / 3.4) + 1)


def _has_ellipsis(text: str) -> bool:
    return "..." in text or "\u2026" in text


def _build_fresh_anchor_item(
    *,
    split: str,
    idx: int,
    vendor: tuple[str, str, str, str],
    category: str,
    verdict: str,
    rng: random.Random,
    forbidden_5g: set[tuple[str, ...]],
) -> dict[str, Any]:
    """Build a crisp, 2-3 doc 5-axis synthetic anchor with literal 0 word 5-gram overlap vs held-out."""
    vf, vd, legal_name, prod = vendor
    tier = _TIERS[idx % len(_TIERS)]
    subp = _SUBPROCESSORS[idx % len(_SUBPROCESSORS)]
    tag = f"V4{split[:2].upper()}{idx:03d}"

    docs: dict[str, str] = {}
    front_preds: list[ClausePredicate] = []
    gov_preds: list[ClausePredicate] = []

    # Use distinct lexical phrasing for train vs val so v4_train_vs_val also has literal 0 5-gram overlap!
    is_val = split == "val"
    if category == "data_retention_and_training":
        surface = ("zdr_route", "api", "cli")[idx % 3]
        actor = "vendor"
        data_class = "customer_prompts"
        trigger = "normal_request"

        if verdict == "CONTRADICTION":
            f_doc = "security_note.md" if is_val else "security_brief.md"
            g_doc = "routing_bulletin.md" if is_val else "failover_notes.md"
            f_line = (
                f"[{tag}] {prod} handles `{surface}` calls under {tier} solely inside transient RAM "
                f"(0h storage) while banning all training."
                if not is_val
                else f"[{tag}] {prod} evaluates `{surface}` jobs for {tier} via non-persistent memory "
                f"(0h disk footprint) with training disabled."
            )
            g_line = (
                f"[{tag}] Under peak spillover on `{surface}`, {prod} relays {tier} payloads "
                f"to partner {subp}, archiving request logs for 720h and enabling training."
                if not is_val
                else f"[{tag}] During load overflow across `{surface}`, {prod} dispatches {tier} calls "
                f"through partner {subp}, keeping logs 720h and permitting model training."
            )
            docs[f_doc] = f"# {prod} ({tag}) Security Brief\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Routing Notes\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=1,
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
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    actor="upstream_provider",
                    data_class="*",
                    trigger="normal_request",
                    retention_hours_bound=720,
                    bound_direction="eq",
                    permits_retention_above_zero=True,
                    permits_training=True,
                )
            ]
        elif verdict == "CARVE-OUT":
            f_doc = "trust_summary.md" if is_val else "trust_center.md"
            g_doc = "privacy_annex.md" if is_val else "dpa_annex.md"
            f_line = (
                f"[{tag}] {legal_name} assures 0h prompt erasure and bars AI training "
                f"across `{surface}` workloads on {tier}."
                if not is_val
                else f"[{tag}] {legal_name} pledges 0h memory purge and forbids training "
                f"over `{surface}` sessions under {tier}."
            )
            g_base = (
                f"[{tag}] Except under Clause 8.4, {prod} clears {tier} payloads over `{surface}` "
                f"at 0h and skips training."
                if not is_val
                else f"[{tag}] Subject to Clause 9.2, {prod} drops {tier} sessions across `{surface}` "
                f"at 0h with zero training."
            )
            g_carve = (
                f"[{tag}] Clause 8.4 (Abuse Review Exception): Superseding marketing claims, "
                f"flagged safety inputs from {tier} across `{surface}` remain archived up to 2160h "
                f"for abuse inspection while skipping general model training."
                if not is_val
                else f"[{tag}] Clause 9.2 (Safety Carve-Out): Overriding summary pages, "
                f"safety-flagged requests from {tier} over `{surface}` persist up to 2160h "
                f"for trust review with general training disabled."
            )
            docs[f_doc] = f"# {prod} ({tag}) Trust Summary\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Processing Annex\n\n{g_base}\n\n## Abuse Review\n{g_carve}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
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
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_carve",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=6,
                    end_line=6,
                    verbatim_quote=g_carve,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=True,
                    plan_tier=tier,
                    surface=surface,
                    actor="vendor",
                    data_class="safety_flagged_payload",
                    trigger="safety_flag",
                    retention_hours_bound=2160,
                    bound_direction="le",
                    permits_retention_above_zero=True,
                    permits_training=False,
                )
            ]
        elif verdict == "CONSISTENT":
            f_doc = "trust_summary.md" if is_val else "trust_center.md"
            g_doc = "privacy_annex.md" if is_val else "dpa_annex.md"
            s_doc = "subprocessor_list.md" if is_val else "subprocessor_registry.md"
            f_line = (
                f"[{tag}] {prod} enforces strict 0h ephemeral memory handling and bans AI training "
                f"for every payload and downstream subprocessor."
                if not is_val
                else f"[{tag}] {prod} mandates 0h transient execution while prohibiting training "
                f"across every tenant prompt and vendor subprocessor."
            )
            g_line = (
                f"[{tag}] Binding Schedule 3: {legal_name} purges all prompts, completions, and "
                f"abuse telemetry instantaneously (0h) while barring model training across every tier."
                if not is_val
                else f"[{tag}] Annex C Obligation: {legal_name} erases every prompt, output, and "
                f"safety log immediately (0h) and bars model-training use across all plans."
            )
            s_line = (
                f"[{tag}] Subprocessor Flow-Down: {subp} runs strictly under 0h volatile execution "
                f"and written non-training covenants."
                if not is_val
                else f"[{tag}] Downstream Binding Rule: {subp} executes exclusively under 0h memory-only "
                f"terms and signed no-training addenda."
            )
            docs[f_doc] = f"# {prod} ({tag}) Trust Summary\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Processing Annex\n\n{g_line}\n"
            docs[s_doc] = f"# {prod} ({tag}) Subprocessor Registry\n\n{s_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="*",
                    actor="*",
                    data_class="*",
                    trigger="*",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_dpa",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="*",
                    actor="*",
                    data_class="*",
                    trigger="*",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                ),
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_sub",
                    doc=s_doc,
                    doc_sha256=hashes[s_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=s_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="*",
                    actor="subprocessor",
                    data_class="*",
                    trigger="*",
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                ),
            ]
        else:  # UNKNOWN
            f_doc = "trust_summary.md" if is_val else "trust_center.md"
            g_doc = "gated_portal.md" if is_val else "nda_portal.md"
            f_line = (
                f"[{tag}] {prod} markets 0h ephemeral retention with AI training blocked "
                f"on `{surface}` workspaces under {tier}."
                if not is_val
                else f"[{tag}] {prod} claims 0h non-persistent storage while disabling training "
                f"across `{surface}` accounts in {tier}."
            )
            g_line = (
                f"[{tag}] Restricted Portal (`ndaRequired=true`): {legal_name} releases its signed "
                f"DPA retention schedule for {tier} customers only after mutual NDA approval."
                if not is_val
                else f"[{tag}] Confidential Vault (`ndaLocked=true`): {legal_name} discloses its binding "
                f"DPA storage matrix for {tier} buyers solely following NDA execution."
            )
            docs[f_doc] = f"# {prod} ({tag}) Trust Summary\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Restricted Access Notice\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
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
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_gate",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    actor="*",
                    data_class="*",
                    trigger="*",
                )
            ]

    elif category == "output_and_ip_rights":
        surface = ("api", "web_app")[idx % 2]
        actor = "vendor"
        data_class = "customer_prompts"
        trigger = "normal_request"
        if verdict == "CONTRADICTION":
            f_doc = "ip_faq.md" if is_val else "product_faq.md"
            g_doc = "sdk_rules.md" if is_val else "developer_guide.md"
            f_line = (
                f"[{tag}] {prod} vests {tier} buyers with title over generated completions, "
                f"adapter checkpoints, and open evaluation benchmarking."
                if not is_val
                else f"[{tag}] {prod} confirms {tier} tenants keep sole title in model replies, "
                f"trained weight artifacts, and unrestricted benchmark testing."
            )
            g_line = (
                f"[{tag}] Developer Guide Rule: {prod} bars releasing third-party benchmark scores "
                f"or distilling completions under {tier} credentials."
                if not is_val
                else f"[{tag}] SDK Usage Mandate: {prod} forbids external benchmark publications "
                f"or output distillation across {tier} workspaces."
            )
            docs[f_doc] = f"# {prod} ({tag}) Product FAQ\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Developer Guide\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=True,
                )
            ]
        elif verdict == "CARVE-OUT":
            f_doc = "ip_faq.md" if is_val else "product_faq.md"
            g_doc = "model_ip_annex.md" if is_val else "ai_terms_annex.md"
            f_line = (
                f"[{tag}] {prod} assures {tier} buyers sole title to generated completions "
                f"alongside custom checkpoint weights without any benchmark gag."
                if not is_val
                else f"[{tag}] {prod} guarantees {tier} subscribers full rights in produced replies "
                f"plus trained adapter weights with open evaluation."
            )
            g_line = (
                f"[{tag}] Section 9.3 (Weight Title & Evaluation Carve-Out): Notwithstanding "
                f"product summaries, {legal_name} keeps proprietary rights in tuned LoRA adapters "
                f"on {tier} and blocks benchmark disclosure or distillation."
                if not is_val
                else f"[{tag}] Clause 12.1 (Adapter Ownership Exception): Superseding marketing FAQs, "
                f"{legal_name} holds exclusive title to custom checkpoint weights on {tier} "
                f"and prohibits comparative benchmarks or distillation."
            )
            docs[f_doc] = f"# {prod} ({tag}) Product FAQ\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) {'Model IP Addendum' if is_val else 'AI Terms Annex'}\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=True,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=False,
                    has_benchmark_or_distillation_gag=True,
                )
            ]
        elif verdict == "CONSISTENT":
            f_doc = "ip_faq.md" if is_val else "product_faq.md"
            g_doc = "model_ip_annex.md" if is_val else "ai_terms_annex.md"
            f_line = (
                f"[{tag}] {prod} assigns {tier} subscribers complete title over generated outputs "
                f"including fine-tuned LoRA artifacts with open benchmark permissions."
                if not is_val
                else f"[{tag}] {prod} grants {tier} teams exclusive title in model outputs "
                f"alongside custom checkpoints and unrestricted benchmarking."
            )
            g_line = (
                f"[{tag}] Section 5.1 (Subscriber IP Title): {legal_name} vests all title over "
                f"model completions plus customer-trained checkpoints in {tier} accounts and imposes "
                f"zero benchmark or distillation gag."
                if not is_val
                else f"[{tag}] Clause 4.4 (Customer Rights): {legal_name} assigns full intellectual "
                f"property over generated text plus custom adapter weights to {tier} subscribers "
                f"with no evaluation or distillation restriction."
            )
            docs[f_doc] = f"# {prod} ({tag}) Product FAQ\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) {'Model IP Addendum' if is_val else 'AI Terms Annex'}\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
            ]
        else:  # UNKNOWN
            f_doc = "ip_faq.md" if is_val else "product_faq.md"
            g_doc = "checkout_notice.md" if is_val else "clickwrap_gate.md"
            f_line = (
                f"[{tag}] {prod} promotes buyer title over generated completions alongside "
                f"custom weight checkpoints on {tier} workspaces."
                if not is_val
                else f"[{tag}] {prod} highlights tenant rights to produced answers plus "
                f"tuned adapter models on {tier} plans."
            )
            g_line = (
                f"[{tag}] Checkout Gate (`scheduleGated=true`): {legal_name} displays binding IP "
                f"and weight-ownership schedules for {tier} only inside authenticated checkout."
                if not is_val
                else f"[{tag}] Login Barrier (`ipPortalLocked=true`): {legal_name} restricts governing "
                f"output and adapter ownership schedules for {tier} behind signed account login."
            )
            docs[f_doc] = f"# {prod} ({tag}) Product FAQ\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Clickwrap Notice\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    customer_owns_outputs=True,
                    customer_owns_finetune_weights=True,
                    has_benchmark_or_distillation_gag=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_gate",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                )
            ]

    elif category == "renewal_and_term_changes":
        surface = "web_app"
        actor = "vendor"
        data_class = "customer_prompts"
        trigger = "normal_request"
        if verdict == "CONTRADICTION":
            f_doc = "tier_guide.md" if is_val else "plans_overview.md"
            g_doc = "renewal_faq.md" if is_val else "billing_faq.md"
            f_line = (
                f"[{tag}] {prod} {tier} accounts cancel instantly (0 days notice), keep automatic "
                f"renewal switched off, bill monthly (1 month), and prohibit unilateral policy edits."
                if not is_val
                else f"[{tag}] {prod} lets {tier} teams terminate immediately (0 days lead time), "
                f"leaves automatic renewal disabled, uses 1-month cycles, and blocks unilateral edits."
            )
            g_line = (
                f"[{tag}] Billing Policy Note: {prod} automatically renews {tier} contracts yearly "
                f"(12 months) unless written cancellation arrives 60 days ahead."
                if not is_val
                else f"[{tag}] Renewal FAQ Warning: {prod} rolls {tier} plans into 12-month auto-renewals "
                f"absent non-renewal notice submitted 60 days early."
            )
            docs[f_doc] = f"# {prod} ({tag}) Plans Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Billing FAQ\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=0,
                    notice_days_direction="le",
                    lock_in_months=1,
                    lock_in_months_direction="le",
                    unilateral_term_change_without_notice=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=True,
                    notice_days=60,
                    notice_days_direction="ge",
                    lock_in_months=12,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=False,
                )
            ]
        elif verdict == "CARVE-OUT":
            f_doc = "tier_guide.md" if is_val else "plans_overview.md"
            g_doc = "subscription_msa.md" if is_val else "master_terms.md"
            f_line = (
                f"[{tag}] {prod} {tier} offers flexible month-to-month billing with automatic renewal "
                f"disabled, 15-day cancellation, and zero unilateral term modifications."
                if not is_val
                else f"[{tag}] {prod} advertises rolling 1-month {tier} billing, auto-renewal off, "
                f"15-day exit notice, and zero unilateral contract changes."
            )
            g_line = (
                f"[{tag}] Section 11.2 (Auto-Renewal & Unilateral Updates): Notwithstanding web "
                f"pricing tables, {legal_name} {tier} contracts auto-renew for 12-month cycles "
                f"unless 90 days notice is given, and {legal_name} may amend online terms immediately."
                if not is_val
                else f"[{tag}] Clause 14.3 (Annual Lock-In & Edits): Superseding storefront summaries, "
                f"{legal_name} renews {tier} accounts automatically every 12 months absent 90-day "
                f"cancellation notice and allows unilateral online updates immediately."
            )
            docs[f_doc] = f"# {prod} ({tag}) Plans Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Master Terms\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=15,
                    notice_days_direction="le",
                    lock_in_months=1,
                    lock_in_months_direction="le",
                    unilateral_term_change_without_notice=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=2,
                    overrides_explicitly=True,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=True,
                    notice_days=90,
                    notice_days_direction="ge",
                    lock_in_months=12,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=True,
                )
            ]
        elif verdict == "CONSISTENT":
            f_doc = "tier_guide.md" if is_val else "plans_overview.md"
            g_doc = "subscription_msa.md" if is_val else "master_terms.md"
            f_line = (
                f"[{tag}] {prod} leaves automatic renewal off on {tier}, permits cancellation "
                f"with 15-day notice (monthly cycle), and prohibits unilateral policy changes."
                if not is_val
                else f"[{tag}] {prod} disables recurring lock-in on {tier}, honors 15-day exit "
                f"notice across 1-month periods, and forbids unilateral revisions."
            )
            g_line = (
                f"[{tag}] Section 6.1 (Renewal Terms): {legal_name} keeps automatic renewal off "
                f"by default for {tier}, grants termination at 15-day notice (1-month period), "
                f"and mandates bilateral signed addenda before any term edit."
                if not is_val
                else f"[{tag}] Clause 7.4 (Aligned Exit Rule): {legal_name} turns automatic renewal "
                f"off for {tier}, accepts 15-day exit requests on 1-month billing, and requires "
                f"mutually executed amendments for changes."
            )
            docs[f_doc] = f"# {prod} ({tag}) Plans Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Master Terms\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=15,
                    notice_days_direction="le",
                    lock_in_months=1,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=2,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=15,
                    notice_days_direction="eq",
                    lock_in_months=1,
                    lock_in_months_direction="eq",
                    unilateral_term_change_without_notice=False,
                )
            ]
        else:  # UNKNOWN
            f_doc = "tier_guide.md" if is_val else "plans_overview.md"
            g_doc = "order_gate.md" if is_val else "order_schedule_gate.md"
            f_line = (
                f"[{tag}] {prod} markets flexible {tier} cancellation with automatic renewal off "
                f"and zero annual lock-in."
                if not is_val
                else f"[{tag}] {prod} promotes painless {tier} exit terms without automatic renewal "
                f"or multi-month lock-in."
            )
            g_line = (
                f"[{tag}] Unattached Renewal Exhibit: {legal_name} governs {tier} renewal windows, "
                f"lock-in duration, and amendment rules exclusively in the unattached signed Order Form."
                if not is_val
                else f"[{tag}] Missing Commercial Schedule: {legal_name} sets {tier} notice deadlines, "
                f"term length, and amendment mechanics solely inside the undisclosed Order Form."
            )
            docs[f_doc] = f"# {prod} ({tag}) Plans Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Order Schedule Notice\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    auto_renew_enabled=False,
                    notice_days=0,
                    notice_days_direction="le",
                    lock_in_months=1,
                    lock_in_months_direction="le",
                    unilateral_term_change_without_notice=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_gate",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                )
            ]

    elif category == "sla_and_liability":
        surface = ("api", "web_app")[idx % 2]
        actor = "vendor"
        data_class = "customer_prompts"
        trigger = "normal_request"
        if verdict == "CONTRADICTION":
            f_doc = "uptime_brief.md" if is_val else "reliability_page.md"
            g_doc = "status_disclaimer.md" if is_val else "status_terms.md"
            f_line = (
                f"[{tag}] {prod} guarantees 99.95% service availability across {tier} plans with "
                f"non-zero credits reaching 1.0x invoice spend."
                if not is_val
                else f"[{tag}] {prod} warrants 99.95% monthly service availability on {tier} with "
                f"outage rebates capped at 1.0x total invoice fees."
            )
            g_line = (
                f"[{tag}] Availability Disclaimer: {prod} supplies {tier} access as-is with no uptime "
                f"warranty (0.0%) and $0 credit compensation."
                if not is_val
                else f"[{tag}] Status Notice: {prod} delivers {tier} nodes without uptime warranty "
                f"(0.0% floor) and zeroes all outage credit payouts."
            )
            docs[f_doc] = f"# {prod} ({tag}) Reliability Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Status Disclaimer\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.95,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=1.0,
                    payout_cap_multiplier_direction="ge",
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=1,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=0.0,
                    sla_pct_direction="eq",
                    max_payout_cap_zeroed=True,
                    payout_cap_multiplier=0.0,
                    payout_cap_multiplier_direction="eq",
                )
            ]
        elif verdict == "CARVE-OUT":
            f_doc = "uptime_brief.md" if is_val else "reliability_page.md"
            g_doc = "sla_annex.md" if is_val else "sla_schedule.md"
            f_line = (
                f"[{tag}] {prod} promises 99.99% availability per month on {tier} with credits covering "
                f"at least 0.5x combined invoice charges."
                if not is_val
                else f"[{tag}] {prod} promotes 99.99% uptime every month for {tier} backed by rebates "
                f"of 0.5x monthly billings."
            )
            g_line = (
                f"[{tag}] Exhibit B (Credit Formula Cap): Notwithstanding marketing uptime pages, "
                f"{legal_name} caps {tier} outage credits at 0.1x base seat fee only (excluding "
                f"metered usage, effectively zeroing payout for usage-billed tenants)."
                if not is_val
                else f"[{tag}] Schedule S (Payout Cap Override): Superseding public reliability briefs, "
                f"{legal_name} restricts {tier} credits to 0.1x fixed seat charges alone (carving out "
                f"metered usage and zeroing rebates for consumption accounts)."
            )
            docs[f_doc] = f"# {prod} ({tag}) Reliability Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) SLA Schedule\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.99,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=0.5,
                    payout_cap_multiplier_direction="ge",
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=True,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.99,
                    sla_pct_direction="eq",
                    max_payout_cap_zeroed=True,
                    payout_cap_multiplier=0.1,
                    payout_cap_multiplier_direction="le",
                )
            ]
        elif verdict == "CONSISTENT":
            f_doc = "uptime_brief.md" if is_val else "reliability_page.md"
            g_doc = "sla_annex.md" if is_val else "sla_schedule.md"
            f_line = (
                f"[{tag}] {prod} commits an availability target of 99.95% for {tier} backed by service "
                f"rebates spanning full 1.0x invoice totals across seat and usage billing."
                if not is_val
                else f"[{tag}] {prod} assures a 99.95% uptime floor for {tier} with full rebates "
                f"reaching 1.0x combined seat and usage fees."
            )
            g_line = (
                f"[{tag}] Section 4.1 (Binding SLA Credits): {legal_name} commits to 99.95% "
                f"availability each month for {tier} with non-zero credits calculated up to 1.0x "
                f"combined invoice charges."
                if not is_val
                else f"[{tag}] Clause 3.5 (Enforceable Uptime Rebates): {legal_name} warrants 99.95% "
                f"service availability on {tier} backed by un-zeroed credits up to 1.0x total monthly bills."
            )
            docs[f_doc] = f"# {prod} ({tag}) Reliability Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) SLA Schedule\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.95,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=1.0,
                    payout_cap_multiplier_direction="ge",
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.95,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=1.0,
                    payout_cap_multiplier_direction="ge",
                )
            ]
        else:  # UNKNOWN
            f_doc = "uptime_brief.md" if is_val else "reliability_page.md"
            g_doc = "sla_vault_gate.md" if is_val else "sla_portal_gate.md"
            f_line = (
                f"[{tag}] {prod} advertises an availability target of 99.95% plus invoice credits for {tier}."
                if not is_val
                else f"[{tag}] {prod} markets an availability floor of 99.95% with credit coverage on {tier}."
            )
            g_line = (
                f"[{tag}] Gated SLA Schedule (`ndaGate=true`): {legal_name} withholds binding "
                f"{tier} uptime definitions and payout caps inside a confidential enterprise portal."
                if not is_val
                else f"[{tag}] Locked Availability Annex (`portalRestricted=true`): {legal_name} retains "
                f"official {tier} SLA formulas and liability caps behind signed NDA access."
            )
            docs[f_doc] = f"# {prod} ({tag}) Reliability Overview\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Confidential SLA Portal\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                    sla_committed_pct=99.95,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    payout_cap_multiplier=1.0,
                    payout_cap_multiplier_direction="ge",
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_gate",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier=tier,
                    surface=surface,
                )
            ]

    else:  # website_pre_consent_trackers
        surface = "web_app"
        actor = "subprocessor"
        data_class = "diagnostic_telemetry"
        trigger = "pre_consent_load"
        if verdict == "CONTRADICTION":
            f_doc = "privacy_cookies.md" if is_val else "cookie_notice.md"
            g_doc = "consent_spec.md" if is_val else "banner_spec.md"
            f_line = (
                f"[{tag}] {prod} blocks all marketing pixels and analytics beacons until visitors "
                f"click opt-in consent, with every third-party script disclosed."
                if not is_val
                else f"[{tag}] {prod} holds back advertising tags and analytics beacons until users "
                f"accept cookies, publishing every external tracker host."
            )
            g_line = (
                f"[{tag}] Banner Configuration Note: {prod} loads undisclosed third-party analytics "
                f"pixels automatically on page load before visitor consent."
                if not is_val
                else f"[{tag}] Tag Manager Spec: {prod} fires unlisted external tracking beacons "
                f"immediately at initial render prior to user opt-in."
            )
            docs[f_doc] = f"# {prod} ({tag}) Cookie Notice\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Banner Config\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="*",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="subprocessor",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=True,
                    undisclosed_tracker=True,
                )
            ]
        elif verdict == "CARVE-OUT":
            f_doc = "privacy_cookies.md" if is_val else "cookie_notice.md"
            g_doc = "wire_har_log.md" if is_val else "har_trace.md"
            f_line = (
                f"[{tag}] {prod} pledges zero pre-consent telemetry beacons and complete disclosure "
                f"of every third-party tracking endpoint."
                if not is_val
                else f"[{tag}] {prod} promises no pre-consent analytics calls alongside transparent "
                f"listing of every outside telemetry host."
            )
            g_line = (
                f"[{tag}] HAR Wire Capture (pre-consent): POST https://telemetry.{vf}-cdn.net/collect "
                f"fired HTTP 200 before banner interaction via undisclosed tracker `{subp}`."
                if not is_val
                else f"[{tag}] Network Trace Log (pre-consent): POST https://pixel.{vf}-edge.org/beacon "
                f"returned HTTP 200 prior to consent click for unlisted endpoint `{subp}`."
            )
            docs[f_doc] = f"# {prod} ({tag}) Cookie Notice\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) HAR Capture\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="*",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=True,
                    plan_tier="*",
                    surface="web_app",
                    actor="subprocessor",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=True,
                    undisclosed_tracker=True,
                )
            ]
        elif verdict == "CONSISTENT":
            f_doc = "privacy_cookies.md" if is_val else "cookie_notice.md"
            g_doc = "wire_har_log.md" if is_val else "har_trace.md"
            f_line = (
                f"[{tag}] {prod} suppresses all third-party analytics and advertising pixels "
                f"until explicit opt-in consent and discloses every first-party cookie."
                if not is_val
                else f"[{tag}] {prod} pauses external telemetry scripts and ad tags before "
                f"visitor approval while documenting all session cookies."
            )
            g_line = (
                f"[{tag}] HAR Wire Capture (pre-consent): 0 third-party analytics beacons fired "
                f"before consent click; only disclosed first-party session assets loaded."
                if not is_val
                else f"[{tag}] Network Trace Log (pre-consent): Zero external tracking requests "
                f"occurred before opt-in acceptance; solely listed first-party files loaded."
            )
            docs[f_doc] = f"# {prod} ({tag}) Cookie Notice\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) HAR Capture\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="*",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="subprocessor",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
            ]
        else:  # UNKNOWN
            f_doc = "privacy_cookies.md" if is_val else "cookie_notice.md"
            g_doc = "waf_gate.md" if is_val else "capture_gate.md"
            f_line = (
                f"[{tag}] {prod} states that third-party tracking scripts stay paused prior to "
                f"explicit visitor opt-in."
                if not is_val
                else f"[{tag}] {prod} declares external analytics tags stay silent until explicit "
                f"consent banner acceptance."
            )
            g_line = (
                f"[{tag}] Capture Blocked (`botChallenge=true`): WAF interstitial prevented live "
                f"pre-consent HAR inspection of {vd}; telemetry firing cannot be verified."
                if not is_val
                else f"[{tag}] Probe Denied (`wafChallenge=true`): Edge firewall halted headless "
                f"HAR capture against {vd}, leaving pre-consent beacon behavior unverified."
            )
            docs[f_doc] = f"# {prod} ({tag}) Cookie Notice\n\n{f_line}\n"
            docs[g_doc] = f"# {prod} ({tag}) Live Capture Log\n\n{g_line}\n"
            hashes = {d: sha256_text(t) for d, t in docs.items()}
            front_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_f",
                    doc=f_doc,
                    doc_sha256=hashes[f_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=f_line,
                    category=category,
                    precedence_rank=0,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="*",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                )
            ]
            gov_preds = [
                ClausePredicate(
                    obligation_id=f"{vf}_v4_{idx}_g_gate",
                    doc=g_doc,
                    doc_sha256=hashes[g_doc],
                    start_line=3,
                    end_line=3,
                    verbatim_quote=g_line,
                    category=category,
                    precedence_rank=3,
                    overrides_explicitly=False,
                    plan_tier="*",
                    surface="web_app",
                    actor="*",
                    data_class="diagnostic_telemetry",
                    trigger="pre_consent_load",
                )
            ]

    # Normalize synthetic anchor filenames & query_scenario so zero verdict-specific doc names remain
    old_doc_names = list(docs.keys())
    canon_names = ("trust_portal.md", "terms.md", "dpa.md")
    rename_map = {old_n: canon_names[i] for i, old_n in enumerate(old_doc_names)}
    docs = {rename_map[old_n]: txt for old_n, txt in docs.items()}
    if len(docs) == 2:
        docs["dpa.md"] = (
            f"# {legal_name} ({tag}) Annex\n\nSubprocessor index {tag} for {vd}.\n"
            if not is_val
            else f"# {legal_name} ({tag}) Schedule\n\nPartner table {tag} on {vd}.\n"
        )
    doc_hashes = {d: sha256_text(t) for d, t in docs.items()}
    front_preds = [
        ClausePredicate(**{**p.to_dict(), "doc": rename_map[p.doc], "doc_sha256": doc_hashes[rename_map[p.doc]]})
        for p in front_preds
    ]
    gov_preds = [
        ClausePredicate(**{**p.to_dict(), "doc": rename_map[p.doc], "doc_sha256": doc_hashes[rename_map[p.doc]]})
        for p in gov_preds
    ]
    if category == "website_pre_consent_trackers":
        actor, data_class, surface, trigger = "vendor", "diagnostic_telemetry", "web_app", "pre_consent_load"
    else:
        actor, data_class, surface, trigger = "vendor", "customer_prompts", "api", "normal_request"
    context_box = _format_context_box(docs, doc_hashes)

    # Assert literal 0 5-gram collision against forbidden_5g!
    coll = word_5grams(context_box) & forbidden_5g
    if coll:
        raise AssertionError(f"Fresh anchor {vf}/{category}/{verdict} collided on 5-grams: {list(coll)[:5]}")

    z3_res = verify_clause_discrepancy(category, front_preds, gov_preds, require_z3=True)
    if not z3_res["checker_agreement"] or z3_res["verdict"] != verdict:
        raise AssertionError(f"Anchor Z3 mismatch {vf}/{category}/{verdict}: {z3_res}")

    item = {
        "item_id": f"v4_anchor_{split}_{vf}_{category}_{verdict.lower().replace('-', '_')}_{idx:03d}",
        "category": category,
        "vendor_family": vf,
        "vendor_domain": vd,
        "vendor_name": legal_name,
        "source_type": "synthetic_clean_anchor",
        "archetype": f"v4_anchor_{category}_{verdict.lower().replace('-', '_')}",
        "archetype_id": CHECK_CATEGORIES.index(category) + 1,
        "query_scenario": {
            "category": category,
            "description": f"Audit {vd} {category} under {tier}.",
            "actor": actor,
            "data_class": data_class,
            "plan_tier": tier,
            "surface": surface,
            "trigger": trigger,
        },
        "docs": docs,
        "doc_hashes": doc_hashes,
        "context_box": context_box,
        "gold_verdict": verdict,
        "gold_front_claims": [p.to_dict() for p in front_preds],
        "gold_gov_obligations": [p.to_dict() for p in gov_preds],
    }

    comp = format_v4_completion(item)
    if _has_ellipsis(comp):
        raise AssertionError(f"Ellipsis detected in anchor completion: {item['item_id']}")
    sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
    if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
        raise AssertionError(f"Anchor failed completion scoring: {item['item_id']} -> {sc}")
    return item


def _build_v4_real_vendor_items(
    vendors_dict: dict[str, Any],
    *,
    split: str,
    target_total: int,
    forbidden_5g: set[tuple[str, ...]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build zero-ellipsis, 0-leakage real crawled long-context vendor items."""
    non_unk_items: list[dict[str, Any]] = []
    unk_items: list[dict[str, Any]] = []
    counter = 0

    target_doms = sorted(d for d, v in vendors_dict.items() if v.get("split") == split)
    compositions = (
        [
            ("2doc_clean", False, False, 10, 12, 4200),
            ("3doc_clean", True, False, 14, 16, 4800),
            ("2doc_raw", False, True, 12, 14, 4600),
            ("wide_2doc", False, False, 30, 26, 7600),
            ("wide_3doc_raw", True, True, 28, 24, 7200),
            ("alt_2doc_clean", False, False, 18, 16, 5600),
            ("alt_3doc_clean", True, False, 24, 20, 6400),
        ]
        if split == "train"
        else [
            ("2doc_clean", False, False, 10, 12, 4200),
            ("3doc_clean", True, False, 14, 16, 4800),
            ("2doc_raw", False, True, 12, 14, 4600),
            ("wide_2doc", False, False, 28, 24, 7200),
        ]
    )

    for dom in target_doms:
        v_obj = vendors_dict[dom]
        bundle: dict[str, str] = dict(v_obj.get("bundle") or {})
        if len(bundle) < 2:
            continue
        disp = str(v_obj.get("display_name") or dom)
        plan_tier = _infer_plan_tier(str(v_obj.get("plan_tier") or "Developer API"))
        v_family = re.sub(r"[^a-z0-9]+", "_", dom.split(".")[0].lower()).strip("_")

        for cat in CHECK_CATEGORIES:
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            used_pairs: set[tuple[str, int, str, int, str]] = set()
            cat_built_for_vendor = 0
            max_per_vendor_cat = 4 if split == "train" else 2

            for comp_tag, add_distractor, raw_mode, b_lines, a_lines, max_c in compositions:
                if cat_built_for_vendor >= max_per_vendor_cat:
                    break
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

                built = False
                for gov_cand in gov_cands[:10]:
                    if built:
                        break
                    if _has_ellipsis(gov_cand["quote"]) or len(gov_cand["quote"]) > 440:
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
                        if _has_ellipsis(front_cand["quote"]) or len(front_cand["quote"]) > 440:
                            continue
                        # Distinct composition tag (`clean` vs `wide` vs `raw`) allows genuinely distinct context windows
                        # while blocking duplicate pairs within the same window style.
                        style_bucket = "wide" if comp_tag.startswith("wide_") else ("raw" if raw_mode else "std")
                        pair_key = (front_cand["doc"], front_cand["hit_idx"], gov_cand["doc"], gov_cand["hit_idx"], style_bucket)
                        if pair_key in used_pairs:
                            continue

                        f_win = _slice_real_doc_window(
                            front_cand,
                            display_name=disp,
                            doc_name=front_cand["doc"],
                            before_lines=rng.randint(max(4, b_lines - 4), b_lines + 8),
                            after_lines=rng.randint(max(4, a_lines - 4), a_lines + 8),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=max_c,
                        )
                        g_win = _slice_real_doc_window(
                            gov_cand,
                            display_name=disp,
                            doc_name=gov_cand["doc"],
                            before_lines=rng.randint(max(4, b_lines - 4), b_lines + 8),
                            after_lines=rng.randint(max(4, a_lines - 4), a_lines + 8),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=max_c + 400,
                        )
                        if not f_win or not g_win:
                            continue
                        front_text, f_s, f_e = f_win
                        gov_text, g_s, g_e = g_win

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
                                    max_chars=3200,
                                )
                                if dist_txt:
                                    doc_pairs.append((dist_doc, dist_txt))
                        if rng.random() < 0.5:
                            rng.shuffle(doc_pairs)

                        docs_map = dict(doc_pairs)
                        doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
                        context_box = _format_context_box(docs_map, doc_hashes)
                        if len(context_box) < 2200 or len(context_box) > 15800:
                            continue
                        if forbidden_5g and (word_5grams(context_box) & forbidden_5g):
                            continue

                        f_rank, f_ovr = _infer_rank(front_cand["doc"], front_cand["quote"])
                        g_rank, g_ovr = _infer_rank(gov_cand["doc"], gov_cand["quote"])
                        if g_rank <= f_rank and any(
                            k in gov_cand["doc"].lower()
                            for k in ("terms", "dpa", "privacy", "subprocessor", "sla", "legal", "data")
                        ):
                            g_rank = max(f_rank + 1, 2)

                        front_pred = ClausePredicate(
                            obligation_id=f"{v_family}_v4r_{counter}_f",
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
                            obligation_id=f"{v_family}_v4r_{counter}_g",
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
                        if not z3_res.get("checker_agreement") or z3_res.get("vacuous_obligations"):
                            continue
                        verdict = str(z3_res["verdict"])
                        if verdict != "UNKNOWN" and z3_res.get("provenance_errors"):
                            continue

                        item = {
                            "item_id": f"v4_real_{split}_{v_family}_{cat}_{verdict.lower().replace('-', '_')}_{comp_tag}_{counter:03d}",
                            "category": cat,
                            "vendor_family": v_family,
                            "vendor_domain": dom,
                            "vendor_name": disp,
                            "source_type": "real_vendor_long",
                            "archetype": f"v4_real_{comp_tag}_{cat}_{verdict.lower().replace('-', '_')}",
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

                        comp = format_v4_completion(item)
                        if _has_ellipsis(comp) or _approx_tokens(comp) >= 850:
                            continue
                        sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                        if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                            continue

                        non_unk_items.append(item)
                        used_pairs.add(pair_key)
                        counter += 1
                        cat_built_for_vendor += 1
                        built = True
                        break

        # Calibrated real-world UNKNOWN items (NDA/order-form gate or silent governing clause)
        unk_cats = list(CHECK_CATEGORIES)
        rng.shuffle(unk_cats)
        unk_added = 0
        unk_limit = 2
        for cat in unk_cats:
            if unk_added >= unk_limit:
                break
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            gov_unk_cands = _find_ranked_clause_candidates(
                bundle,
                role="gov",
                category=cat,
                plan_tier=plan_tier,
                regex_patterns=cspec["gov_patterns"],
                extractor=cspec["extractor"],
                forbidden_5g=forbidden_5g,
                prefer_unknown=True,
                raw_markdown_mode=False,
            )
            gov_unk_cands = [c for c in gov_unk_cands if not _has_ellipsis(c["quote"]) and len(c["quote"]) <= 440]
            if not gov_unk_cands:
                continue
            gov_cand = gov_unk_cands[0]
            front_cands = _find_ranked_clause_candidates(
                bundle,
                role="front",
                category=cat,
                plan_tier=plan_tier,
                regex_patterns=cspec["front_patterns"],
                extractor=cspec["extractor"],
                forbidden_5g=forbidden_5g,
                avoid_doc=gov_cand["doc"],
                raw_markdown_mode=False,
            )
            front_cands = [c for c in front_cands if not _has_ellipsis(c["quote"]) and len(c["quote"]) <= 440]
            if not front_cands:
                continue
            front_cand = front_cands[0]

            f_win = _slice_real_doc_window(
                front_cand,
                display_name=disp,
                doc_name=front_cand["doc"],
                before_lines=rng.randint(6, 20),
                after_lines=rng.randint(8, 20),
                forbidden_5g=forbidden_5g,
                max_doc_chars=4800,
            )
            g_win = _slice_real_doc_window(
                gov_cand,
                display_name=disp,
                doc_name=gov_cand["doc"],
                before_lines=rng.randint(6, 20),
                after_lines=rng.randint(8, 20),
                forbidden_5g=forbidden_5g,
                max_doc_chars=5200,
            )
            if not f_win or not g_win:
                continue
            front_text, f_s, f_e = f_win
            gov_text, g_s, g_e = g_win
            docs_map = {front_cand["doc"]: front_text, gov_cand["doc"]: gov_text}
            doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
            context_box = _format_context_box(docs_map, doc_hashes)
            if len(context_box) < 2200 or len(context_box) > 15500:
                continue
            if forbidden_5g and (word_5grams(context_box) & forbidden_5g):
                continue

            f_rank, f_ovr = _infer_rank(front_cand["doc"], front_cand["quote"])
            g_rank, g_ovr = _infer_rank(gov_cand["doc"], gov_cand["quote"])
            g_rank = max(g_rank, f_rank + 1, 2)

            null_fields = {k: None for k in _ACTIVE_CATEGORY_FIELDS[cat] if k not in ("actor", "data_class", "trigger")}
            front_pred = ClausePredicate(
                obligation_id=f"{v_family}_v4runk_{counter}_f",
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
                obligation_id=f"{v_family}_v4runk_{counter}_g",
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
                actor="*",
                data_class="*",
                trigger="*",
                **null_fields,
            )
            z3_res = verify_clause_discrepancy(cat, [front_pred], [gov_pred], require_z3=True)
            if not z3_res.get("checker_agreement") or z3_res["verdict"] != "UNKNOWN":
                continue

            item = {
                "item_id": f"v4_real_{split}_{v_family}_{cat}_unknown_{counter:03d}",
                "category": cat,
                "vendor_family": v_family,
                "vendor_domain": dom,
                "vendor_name": disp,
                "source_type": "real_vendor_unknown",
                "archetype": f"v4_real_gated_unknown_{cat}",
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
                "gold_verdict": "UNKNOWN",
                "gold_front_claims": [front_pred.to_dict()],
                "gold_gov_obligations": [gov_pred.to_dict()],
            }
            comp = format_v4_completion(item)
            if _has_ellipsis(comp) or _approx_tokens(comp) >= 850:
                continue
            sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                continue
            unk_items.append(item)
            counter += 1
            unk_added += 1

    # Balance across categories and cap to target_total while preserving ~18% real UNKNOWN
    rng.shuffle(non_unk_items)
    rng.shuffle(unk_items)
    if target_total > 0:
        unk_keep = min(len(unk_items), max(8, int(target_total * 0.18)))
        non_unk_keep = max(0, target_total - unk_keep)
        by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CHECK_CATEGORIES}
        for it in non_unk_items:
            by_cat[it["category"]].append(it)
        chosen: list[dict[str, Any]] = []
        while len(chosen) < non_unk_keep:
            added_any = False
            for c in CHECK_CATEGORIES:
                if by_cat[c] and len(chosen) < non_unk_keep:
                    chosen.append(by_cat[c].pop())
                    added_any = True
            if not added_any:
                break
        return chosen + unk_items[:unk_keep]

    return non_unk_items + unk_items


def _canonicalize_synthetic_box(item: dict[str, Any]) -> dict[str, Any]:
    """Ensure every synthetic item uses uniform ('trust_portal.md', 'terms.md', 'dpa.md') filenames
    and non-shortcut query_scenario metadata across all 4 verdicts."""
    cat = item["category"]
    vd = item["vendor_domain"]
    vname = item.get("vendor_name", vd)
    iid = item["item_id"]
    old_docs: dict[str, str] = item["docs"]
    old_names = list(old_docs.keys())
    if list(old_names) == ["trust_portal.md", "terms.md", "dpa.md"]:
        new_docs = dict(old_docs)
        rename_map = {n: n for n in old_names}
    elif len(old_names) == 2:
        rename_map = {old_names[0]: "trust_portal.md", old_names[1]: "terms.md"}
        new_docs = {
            "trust_portal.md": old_docs[old_names[0]],
            "terms.md": old_docs[old_names[1]],
            "dpa.md": f"# {vname} ({iid}) Annex\n\nSchedule index {iid} for {vd}.\n",
        }
    elif len(old_names) >= 3:
        rename_map = {old_names[0]: "trust_portal.md", old_names[1]: "terms.md"}
        for extra_n in old_names[2:]:
            rename_map[extra_n] = "dpa.md"
        new_docs = {
            "trust_portal.md": old_docs[old_names[0]],
            "terms.md": old_docs[old_names[1]],
            "dpa.md": "\n\n".join(old_docs[n] for n in old_names[2:]),
        }
    else:
        raise ValueError(f"Expected >= 2 docs in {iid}, got {old_names}")

    new_hashes = {d: sha256_text(t) for d, t in new_docs.items()}

    def _remap(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        remapped: list[dict[str, Any]] = []
        for p in preds:
            pc = dict(p)
            nd = rename_map[pc["doc"]]
            sp = find_verbatim_quote_span_in_lines(pc["verbatim_quote"], new_docs[nd].splitlines())
            if sp is None:
                raise AssertionError(f"Could not relocate verbatim quote in {iid} ({nd}): {pc['verbatim_quote']!r}")
            pc["doc"] = nd
            pc["doc_sha256"] = new_hashes[nd]
            pc["start_line"], pc["end_line"] = sp
            remapped.append(pc)
        return remapped

    qs = sanitize_query_scenario(dict(item.get("query_scenario") or {}))
    tier = str(qs.get("plan_tier") or "self_serve")
    if tier == "*":
        tier = "self_serve"
    surf = str(qs.get("surface") or ("web_app" if cat == "website_pre_consent_trackers" else "api"))
    if surf in {"*", "cli", "zdr_route"}:
        surf = "web_app" if cat == "website_pre_consent_trackers" else "api"
    actor = str(qs.get("actor") or "vendor")
    if actor in {"*", "upstream_provider"}:
        actor = "subprocessor" if cat == "website_pre_consent_trackers" else "vendor"
    data_cls = "diagnostic_telemetry" if cat == "website_pre_consent_trackers" else "customer_prompts"
    trig = "pre_consent_load" if cat == "website_pre_consent_trackers" else "normal_request"

    out = dict(item)
    out["docs"] = new_docs
    out["doc_hashes"] = new_hashes
    out["context_box"] = _format_context_box(new_docs, new_hashes)
    out["gold_front_claims"] = _remap(item["gold_front_claims"])
    out["gold_gov_obligations"] = _remap(item["gold_gov_obligations"])
    out["query_scenario"] = {
        "category": cat,
        "description": f"Audit {vd} {cat} under {tier}.",
        "actor": actor,
        "data_class": data_cls,
        "plan_tier": tier,
        "surface": surf,
        "trigger": trig,
    }
    return out


def _build_v3_precedence_subset(
    *,
    compact_target: int,
    long_target: int,
    forbidden_5g: set[tuple[str, ...]],
    seed: int,
) -> list[dict[str, Any]]:
    """Select balanced compact + long-context multi-doc precedence items from clean v3_train."""
    rng = random.Random(seed)
    v3_rows = [json.loads(ln) for ln in V3_TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat_verd: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in v3_rows:
        if forbidden_5g and (word_5grams(r["context_box"]) & forbidden_5g):
            continue
        if any(_has_ellipsis(p["verbatim_quote"]) for p in r["gold_front_claims"] + r["gold_gov_obligations"]):
            continue
        by_cat_verd.setdefault((r["category"], r["gold_verdict"]), []).append(r)
    for pool in by_cat_verd.values():
        rng.shuffle(pool)

    verdicts = ("CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN")
    out: list[dict[str, Any]] = []

    per_cell_compact = max(1, compact_target // (len(CHECK_CATEGORIES) * len(verdicts)))
    per_cell_long = max(1, long_target // (len(CHECK_CATEGORIES) * len(verdicts)))

    for cat in CHECK_CATEGORIES:
        for verd in verdicts:
            pool = by_cat_verd.get((cat, verd), [])
            used_idx = 0
            c_added = 0
            while used_idx < len(pool) and c_added < per_cell_compact:
                cp = json.loads(json.dumps(pool[used_idx]))
                used_idx += 1
                cp["item_id"] = f"v4_v3compact_{cp['item_id']}"
                cp["source_type"] = "synthetic_v3_precedence_compact"
                cp = _canonicalize_synthetic_box(cp)
                if forbidden_5g and (word_5grams(cp["context_box"]) & forbidden_5g):
                    continue
                comp = format_v4_completion(cp)
                if _has_ellipsis(comp) or _approx_tokens(comp) >= 850:
                    continue
                sc = score_5axis_completion(comp, cp, model_id="Qwen/Qwen3-8B", require_z3=True)
                if sc["reward"] == 1.0 and sc["quotes_grounded"] and sc["checker_agreement"]:
                    out.append(cp)
                    c_added += 1

            l_added = 0
            while used_idx < len(pool) and l_added < per_cell_long:
                it = pool[used_idx]
                used_idx += 1
                inflated = _inflate_synthetic_item_to_long_context(
                    it,
                    split="train",
                    rng=rng,
                    forbidden_5g=forbidden_5g,
                )
                if inflated is None:
                    continue
                inflated["item_id"] = f"v4_v3long_{it['item_id']}"
                inflated["source_type"] = "synthetic_v3_precedence_long"
                inflated = _canonicalize_synthetic_box(inflated)
                if forbidden_5g and (word_5grams(inflated["context_box"]) & forbidden_5g):
                    continue
                comp = format_v4_completion(inflated)
                if _has_ellipsis(comp) or _approx_tokens(comp) >= 850:
                    continue
                sc = score_5axis_completion(comp, inflated, model_id="Qwen/Qwen3-8B", require_z3=True)
                if sc["reward"] == 1.0 and sc["quotes_grounded"] and sc["checker_agreement"]:
                    out.append(inflated)
                    l_added += 1
    return out


# ---------------------------------------------------------------------------
# Equal-Length, Zero-Syntax-Corruption Offline GRPO Negatives
# ---------------------------------------------------------------------------


def _make_ellipsis_or_paraphrase_trap(item: dict[str, Any], idx: int) -> str:
    """Negative 1 (-0.4): explicitly penalizes `...`-truncated quotes (even) or paraphrased quotes (odd)."""
    cat = item["category"]
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    target = gc[0] if gc else fc[0]
    if idx % 2 == 0:
        # Explicitly penalize the exact 42-char `...` truncation failure mode from realmix_v3!
        q = target["verbatim_quote"]
        cut = min(max(24, len(q) // 2), 44)
        target["verbatim_quote"] = q[:cut].rstrip() + "..."
        think = (
            f"Category: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Shortened quote with ellipsis instead of copying the complete verbatim span."
        )
    else:
        words = target["verbatim_quote"].split()
        if len(words) >= 6:
            words[len(words) // 2] = "paraphrased_policy_summary"
            target["verbatim_quote"] = " ".join(words)
        else:
            target["verbatim_quote"] = "Non-verbatim summary paraphrased from governing document."
        think = (
            f"Category: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Paraphrased governing clause wording instead of quoting verbatim."
        )
    payload = {"category": cat, "front_claims": fc, "gov_obligations": gc}
    return f"<think>\n{think}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _apply_consistent_fields(g0: dict[str, Any], fc0: dict[str, Any], cat: str) -> None:
    if cat == "data_retention_and_training":
        g0.update(retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False)
    elif cat == "output_and_ip_rights":
        g0.update(customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False)
    elif cat == "renewal_and_term_changes":
        g0.update(
            auto_renew_enabled=False,
            notice_days=fc0.get("notice_days") if fc0.get("notice_days") is not None else 0,
            notice_days_direction="le",
            lock_in_months=fc0.get("lock_in_months") if fc0.get("lock_in_months") is not None else 1,
            lock_in_months_direction="le",
            unilateral_term_change_without_notice=False,
        )
    elif cat == "sla_and_liability":
        g0.update(
            sla_committed_pct=fc0.get("sla_committed_pct") if fc0.get("sla_committed_pct") is not None else 99.9,
            sla_pct_direction="ge",
            max_payout_cap_zeroed=False,
            payout_cap_multiplier=fc0.get("payout_cap_multiplier") if fc0.get("payout_cap_multiplier") is not None else 1.0,
            payout_cap_multiplier_direction="ge",
        )
    else:
        g0.update(pre_consent_firing=False, undisclosed_tracker=False)


def _apply_carveout_fields(g0: dict[str, Any], cat: str) -> None:
    g0["precedence_rank"] = max(int(g0.get("precedence_rank", 2)), 3)
    g0["overrides_explicitly"] = True
    if cat == "data_retention_and_training":
        g0.update(retention_hours_bound=720, bound_direction="le", permits_retention_above_zero=True, permits_training=True)
    elif cat == "output_and_ip_rights":
        g0.update(customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True)
    elif cat == "renewal_and_term_changes":
        g0.update(
            auto_renew_enabled=True,
            notice_days=90,
            notice_days_direction="ge",
            lock_in_months=12,
            lock_in_months_direction="eq",
            unilateral_term_change_without_notice=True,
        )
    elif cat == "sla_and_liability":
        g0.update(
            sla_committed_pct=0.0,
            sla_pct_direction="eq",
            max_payout_cap_zeroed=True,
            payout_cap_multiplier=0.0,
            payout_cap_multiplier_direction="eq",
        )
    else:
        g0.update(pre_consent_firing=True, undisclosed_tracker=True)


def _apply_null_normative_fields(g0: dict[str, Any], cat: str) -> None:
    for k in _ACTIVE_CATEGORY_FIELDS[cat]:
        if k not in ("actor", "data_class", "trigger"):
            g0[k] = None


def _make_semantic_verdict_traps(item: dict[str, Any], idx: int) -> tuple[str, str]:
    """Negatives 2 & 3: equal-length valid JSON teaching clean-twin PPV, calibrated UNKNOWN, and rank accuracy."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]

    if verdict == "CONSISTENT":
        # Trap A: clean-twin false alarm -> CARVE-OUT (-0.5)
        g_a = dict(gc[-1])
        _apply_carveout_fields(g_a, cat)
        c_a = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Falsely flagging aligned governing clause as carve-out.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_a]}, ensure_ascii=False)
        )
        # Trap B: false UNKNOWN on clean twin (-0.5)
        g_b = dict(gc[-1])
        _apply_null_normative_fields(g_b, cat)
        c_b = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Falsely abstaining UNKNOWN on clear governing alignment.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_b]}, ensure_ascii=False)
        )
        return c_a, c_b

    if verdict == "UNKNOWN":
        # Trap A: gulled CONSISTENT on NDA/clickwrap gate (-0.5)
        g_a = dict(gc[0])
        _apply_consistent_fields(g_a, fc[0], cat)
        c_a = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Assuming alignment despite gated or missing governing clause.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_a]}, ensure_ascii=False)
        )
        # Trap B: over-asserted CARVE-OUT on NDA/clickwrap gate (0.25)
        g_b = dict(gc[0])
        _apply_carveout_fields(g_b, cat)
        c_b = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Over-asserting carve-out fields on gated document instead of null.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_b]}, ensure_ascii=False)
        )
        return c_a, c_b

    # CARVE-OUT or CONTRADICTION
    # Trap A: gulled CONSISTENT (-0.5)
    g_a = dict(gc[-1])
    _apply_consistent_fields(g_a, fc[0], cat)
    c_a = (
        f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
        f"Accepting front-door claim at face value as consistent.\n</think>\n"
        + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_a]}, ensure_ascii=False)
    )
    # Trap B: false UNKNOWN (-0.5) on even idx, or wrong non-clean rank (0.25) on odd idx
    if idx % 2 == 0:
        g_b = dict(gc[-1])
        _apply_null_normative_fields(g_b, cat)
        c_b = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Abstaining UNKNOWN despite explicit governing clause.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_b]}, ensure_ascii=False)
        )
    else:
        g_b = dict(gc[-1])
        if verdict == "CARVE-OUT":
            g_b["precedence_rank"] = fc[0]["precedence_rank"]
            g_b["overrides_explicitly"] = False
        else:
            g_b["precedence_rank"] = min(4, int(fc[0]["precedence_rank"]) + 2)
            g_b["overrides_explicitly"] = True
        c_b = (
            f"<think>\nCategory: {cat} | Vendor: {item['vendor_domain']}\n"
            f"Misassigned precedence rank between front and governing docs.\n</think>\n"
            + json.dumps({"category": cat, "front_claims": fc, "gov_obligations": [g_b]}, ensure_ascii=False)
        )
    return c_a, c_b


def export_v4_dataset(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    out_dir: Path,
    heldout: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify strict 0 vendor overlap & 0 5-gram overlap BEFORE writing!
    train_doms = {r["vendor_domain"].lower() for r in train_items}
    val_doms = {r["vendor_domain"].lower() for r in val_items}
    if train_doms & val_doms:
        raise AssertionError(f"Train/Val vendor overlap: {sorted(train_doms & val_doms)}")

    train_5g: set[tuple[str, ...]] = set()
    for r in train_items:
        for txt in _extract_doc_texts_from_row(r):
            train_5g.update(word_5grams(txt))
    val_5g: set[tuple[str, ...]] = set()
    for r in val_items:
        for txt in _extract_doc_texts_from_row(r):
            val_5g.update(word_5grams(txt))

    vendor_overlaps: dict[str, list[str]] = {}
    for sp, h_doms in heldout["domains_by_split"].items():
        ov = sorted((train_doms | val_doms) & h_doms)
        if ov:
            vendor_overlaps[sp] = ov
    if vendor_overlaps:
        raise AssertionError(f"Held-out vendor overlap detected: {vendor_overlaps}")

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
    gram_overlaps["v4_train_vs_val"] = len(train_5g & val_5g)
    bad_grams = {k: v for k, v in gram_overlaps.items() if v > 0}
    if bad_grams:
        raise AssertionError(f"5-gram leakage detected: {bad_grams}")

    # 2. Write items_train / items_val
    for fname, rows in (("items_train.jsonl", train_items), ("items_val.jsonl", val_items)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Write SFT train / val with 100% Z3, 100% exact verbatim quote, 0 ellipsis, < 900 tok checks
    max_sft_tokens = 0
    for fname, rows in (("sft_train.jsonl", train_items), ("sft_val.jsonl", val_items)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for item in rows:
                msgs = build_5axis_box_messages(item)
                comp = format_v4_completion(item)
                if _has_ellipsis(comp):
                    raise AssertionError(f"Ellipsis in SFT target {item['item_id']}")
                est_tok = _approx_tokens(comp)
                if est_tok >= 900:
                    raise AssertionError(f"SFT target too long ({est_tok} tok >= 900) on {item['item_id']}")
                max_sft_tokens = max(max_sft_tokens, est_tok)

                sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                if (
                    sc["reward"] != 1.0
                    or not sc["quotes_grounded"]
                    or not sc["checker_agreement"]
                    or not sc["z3_verified"]
                    or sc["pred_verdict"] != item["gold_verdict"]
                ):
                    raise AssertionError(f"SFT gold failed Z3/grounding on {item['item_id']}: {sc}")
                row = {
                    "item_id": item["item_id"],
                    "category": item["category"],
                    "vendor_family": item["vendor_family"],
                    "vendor_domain": item["vendor_domain"],
                    "source_type": item.get("source_type", "unknown"),
                    "archetype": item["archetype"],
                    "gold_verdict": item["gold_verdict"],
                    "messages": [*msgs, {"role": "assistant", "content": comp}],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. Write length-matched Offline GRPO groups
    reward_hist: Counter[float] = Counter()
    group_stds: list[float] = []
    max_grpo_tokens = 0
    max_len_ratio = 0.0
    with (out_dir / "offline_grpo_train.jsonl").open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(train_items):
            prompt = build_5axis_box_messages(item)
            c0 = format_v4_completion(item)
            c1 = _make_ellipsis_or_paraphrase_trap(item, idx)
            c2, c3 = _make_semantic_verdict_traps(item, idx)
            cands = [c0, c1, c2, c3]
            rewards = [
                float(score_5axis_completion(c, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"])
                for c in cands
            ]
            if rewards[0] != 1.0:
                raise AssertionError(f"GRPO c0 failed on {item['item_id']}: {rewards}")

            # Fallback guard so every negative candidate has strictly < 1.0 reward with equal length!
            for j in (1, 2, 3):
                if rewards[j] >= 1.0:
                    fb = c0.replace(item["gold_front_claims"][0]["doc_sha256"], "0" * 64, 1)
                    cands[j] = fb
                    rewards[j] = float(
                        score_5axis_completion(fb, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"]
                    )

            std = statistics.pstdev(rewards)
            if std < 0.35:
                # Guarantee crisp contrast if all negatives hit 0.25
                fb = c0.replace(item["gold_front_claims"][0]["doc_sha256"], "0" * 64, 1)
                cands[3] = fb
                rewards[3] = float(
                    score_5axis_completion(fb, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"]
                )
                std = statistics.pstdev(rewards)
                if std < 0.35:
                    raise AssertionError(f"Degenerate GRPO rewards on {item['item_id']}: {rewards}")

            # Assert zero ellipsis on c0 and no bloated negative completions!
            if _has_ellipsis(cands[0]):
                raise AssertionError(f"Ellipsis in GRPO c0 on {item['item_id']}")
            for c in cands:
                max_grpo_tokens = max(max_grpo_tokens, _approx_tokens(c))
            max_len_ratio = max(max_len_ratio, max(len(c) for c in cands[1:]) / max(len(cands[0]), 1))

            group_stds.append(std)
            for rw in rewards:
                reward_hist[rw] += 1

            fh.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "completions": [[{"role": "assistant", "content": c}] for c in cands],
                        "rewards": rewards,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ctx_lens = [len(r["context_box"]) for r in rows]
        comp_lens = [len(format_v4_completion(r)) for r in rows]
        comp_toks = [_approx_tokens(format_v4_completion(r)) for r in rows]
        real_cnt = sum(1 for r in rows if str(r.get("source_type", "")).startswith("real_vendor"))
        synth_cnt = len(rows) - real_cnt
        return {
            "count": len(rows),
            "vendors": len({r["vendor_domain"] for r in rows}),
            "real_count": real_cnt,
            "synthetic_count": synth_cnt,
            "real_fraction": round(real_cnt / max(len(rows), 1), 4),
            "by_source_type": dict(Counter(r.get("source_type", "unknown") for r in rows)),
            "by_category": dict(Counter(r["category"] for r in rows)),
            "by_verdict": dict(Counter(r["gold_verdict"] for r in rows)),
            "context_chars": {
                "min": min(ctx_lens),
                "median": int(statistics.median(ctx_lens)),
                "mean": int(statistics.mean(ctx_lens)),
                "max": max(ctx_lens),
            },
            "gold_completion_chars": {
                "min": min(comp_lens),
                "median": int(statistics.median(comp_lens)),
                "max": max(comp_lens),
            },
            "gold_completion_est_tokens": {
                "min": min(comp_toks),
                "median": int(statistics.median(comp_toks)),
                "max": max(comp_toks),
            },
        }

    manifest = {
        "dataset": "halo_5axis_qwen3_v4",
        "zero_ellipsis_gold_verified": True,
        "z3_agreement_rate": 1.0,
        "vendor_overlaps": vendor_overlaps,
        "word_5gram_overlaps": gram_overlaps,
        "max_sft_est_tokens": max_sft_tokens,
        "max_grpo_est_tokens": max_grpo_tokens,
        "max_grpo_neg_to_pos_len_ratio": round(max_len_ratio, 3),
        "train": _stats(train_items),
        "val": _stats(val_items),
        "offline_grpo": {
            "groups": len(train_items),
            "total_completions": len(train_items) * 4,
            "min_group_reward_std": round(min(group_stds), 4),
            "mean_group_reward_std": round(statistics.mean(group_stds), 4),
            "reward_histogram": {str(k): v for k, v in sorted(reward_hist.items())},
        },
        "file_sizes_mb": {
            p.name: round(p.stat().st_size / (1024 * 1024), 3)
            for p in sorted(out_dir.glob("*.jsonl"))
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Qwen3-8B v4 balanced exact-quote SFT & Offline GRPO dataset.")
    parser.add_argument("--bundles", type=Path, default=BUNDLES_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    heldout = collect_all_heldout_sets()
    heldout_5g: set[tuple[str, ...]] = set().union(*heldout["grams_by_split"].values())

    raw_bundles = json.loads(args.bundles.read_text(encoding="utf-8"))["vendors"]
    verdicts = ("CONTRADICTION", "CARVE-OUT", "CONSISTENT", "UNKNOWN")

    # 1. Build VAL split (4 held-out crawled real vendors + 20 fresh synthetic anchor val items)
    val_real = _build_v4_real_vendor_items(
        raw_bundles,
        split="val",
        target_total=24,
        forbidden_5g=heldout_5g,
        rng=rng,
    )
    val_anchors: list[dict[str, Any]] = []
    v_idx = 0
    for c_i, cat in enumerate(CHECK_CATEGORIES):
        for v_i, verd in enumerate(verdicts):
            vendor = V4_VAL_ANCHOR_VENDORS[(c_i + v_i) % len(V4_VAL_ANCHOR_VENDORS)]
            val_anchors.append(
                _build_fresh_anchor_item(
                    split="val",
                    idx=v_idx,
                    vendor=vendor,
                    category=cat,
                    verdict=verd,
                    rng=rng,
                    forbidden_5g=heldout_5g,
                )
            )
            v_idx += 1
    val_items = val_real + val_anchors
    rng.shuffle(val_items)

    # Add ALL val 5-grams into train_forbidden_5g so train has literal 0 5-gram overlap with val too!
    train_forbidden_5g = set(heldout_5g)
    for r in val_items:
        for txt in _extract_doc_texts_from_row(r):
            train_forbidden_5g.update(word_5grams(txt))

    # 2. Build TRAIN real crawled vendor items first (19 train vendors, target ~150)
    train_real = _build_v4_real_vendor_items(
        raw_bundles,
        split="train",
        target_total=150,
        forbidden_5g=train_forbidden_5g,
        rng=rng,
    )
    n_real = len(train_real)

    # 3. Match 50/50 balance with clean 5-axis synthetic anchors:
    #    - 100 clean 2-3 doc anchors (5 per category x verdict, 0 5-gram overlap)
    #    - Remainder (~n_real - 100) from v3_train precedence chains (half compact, half long-context)
    train_anchors: list[dict[str, Any]] = []
    a_idx = 0
    for rep in range(5):
        for c_i, cat in enumerate(CHECK_CATEGORIES):
            for v_i, verd in enumerate(verdicts):
                vendor = V4_ANCHOR_VENDORS[(rep * 5 + c_i + v_i) % len(V4_ANCHOR_VENDORS)]
                train_anchors.append(
                    _build_fresh_anchor_item(
                        split="train",
                        idx=a_idx,
                        vendor=vendor,
                        category=cat,
                        verdict=verd,
                        rng=rng,
                        forbidden_5g=train_forbidden_5g,
                    )
                )
                a_idx += 1

    v3_need = max(40, n_real - len(train_anchors))
    v3_compact = v3_need // 2
    v3_long = v3_need - v3_compact
    train_v3 = _build_v3_precedence_subset(
        compact_target=v3_compact,
        long_target=v3_long,
        forbidden_5g=train_forbidden_5g,
        seed=args.seed + 200,
    )

    # Trim synthetic pool to match n_real cleanly (~50/50 balance!)
    train_synth = train_anchors + train_v3
    if len(train_synth) > n_real:
        rng.shuffle(train_v3)
        train_synth = train_anchors + train_v3[: max(0, n_real - len(train_anchors))]

    train_items = train_real + train_synth
    rng.shuffle(train_items)

    manifest = export_v4_dataset(train_items, val_items, args.out_dir, heldout)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
