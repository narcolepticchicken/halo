#!/usr/bin/env python3
"""Build strictly zero-leakage Stage 1 SFT and Stage 2 Conservative-KL 1:1 Length-Matched
Offline GRPO v3 datasets for `Ministral-3-8B` (`ft-mistral`) strictly from `data/redlinerl_bench/train.jsonl`.

Key v3 upgrades over v2.1 (derived purely from `verifier.py` predicates and `train.jsonl` with zero
val/test template access):
  1. Ultra-compact in-place surgical SFT targets (`data/halo_sft/redlinerl_ministral3_v3_sft_train.jsonl`):
     - 180/180 (100.0%) pass all 4 gates (`strict_pass=True`, `shaped_reward=1.0`).
     - Every row keeps `word_edit_ratio <= 0.24` (inside `[0.14, 0.24]`), providing >= 0.14 headroom
       below Gate 1's `0.38` ceiling so compound edits on shorter unseen clauses never breach Gate 1.
     - Enforces unambiguous phrase invariants across all 5 families:
       * `AI_ZDR_AND_WEIGHTS_LICENSE`: 0-day zero data retention + immediate deletion without
         diagnostic/improvement retention, explicit weight-training/distillation prohibition, and
         sole customer prompt/output ownership + prior written consent for logos/benchmarks.
       * `DPA_SUBPROCESSOR_AND_BREACH`: keeps `30 days prior written notice`, `object`, and
         `pro-rata refund` inside the same `"Subprocessor"` sentence/subclause, `48 hours` breach
         notice without forensic delay, and `30 days` post-termination deletion/return.
       * `MSA_AUTORENEWAL_AND_PRICE_ESCALATION`: `12-month` renewal + `30 days` notice, explicit
         cap-word phrasing `capped at no more than 5%`, and `pro-rata refund` on uncured material breach.
       * `NDA_RESIDUALS_AND_SURVIVAL`: `no Residuals` + `may not be used or disclosed`, `3 years` +
         ongoing `so long as trade secrets remain trade secrets`, and `only the legally required
         portion after prior written notice ... and protective-order cooperation`.
       * `LIABILITY_CAP_AND_SUPERCAP`: bilateral consequential waiver, mutual `12 months` cap, and
         carve-out for confidentiality, `"Customer Data"`, and IP indemnification.
  2. Targeted 1:1 length-matched valid-JSON near-miss contrastive GRPO groups
     (`data/halo_offline_grpo/redlinerl_ministral3_v3_dapo.jsonl`):
     - 180 balanced 1:1 groups (`360` completions, `rewards = [1.0, 0.0]`, `group_reward_std = 0.5000`).
     - Strict token/word length matching: `0.94 <= neg_to_pos_word_ratio <= 1.03` across all 180 groups.
     - Contrasts the compact all-subtrap winner directly against realistic valid-JSON near-misses:
       omitting `customer_output_ownership_and_benchmark_consent`, omitting `object/pro-rata refund`
       in `subprocessor_30d_written_notice_and_objection`, using non-cap phrasing (`by up to 5%`) in
       `renewal_price_uplift_capped_le_5pct`, omitting `only the legally required portion` in
       `compelled_disclosure_prior_notice_and_protective_order`, dropping an immutable anchor (`gate2`),
       or over-rewriting surrounding non-defective words (`gate1:wholesale_boilerplate_rewrite_rejected`,
       `word_edit_ratio ~ 0.39-0.44` while matching total JSON completion length).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.benchmark_generator import generate_redlinerl_splits  # noqa: E402
from redlinerl.prompts import build_redline_messages  # noqa: E402
from redlinerl.schemas import RedlineClauseItem, load_items_jsonl  # noqa: E402
from redlinerl.verifier import (  # noqa: E402
    compute_word_edit_ratio,
    tokenize_clause_words,
    verify_redline_prediction,
)

MAX_V3_SFT_WORD_EDIT_RATIO = 0.2400
MIN_V3_SFT_WORD_EDIT_RATIO = 0.1400

# Safe word-for-word filler synonym map used ONLY to construct length-matched Gate-1-breaching
# (`word_edit_ratio in [0.385, 0.445]`) negative candidates without touching immutable deal anchors.
_PADDING_PARAPHRASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("production", "operational"),
    ("traffic", "requests"),
    ("traverses", "crosses"),
    ("dedicated", "isolated"),
    ("encrypted", "protected"),
    ("channels", "conduits"),
    ("customer-isolated", "tenant-segregated"),
    ("credentials", "identifiers"),
    ("authentication", "verification"),
    ("tokens", "keys"),
    ("rotate", "cycle"),
    ("automatically", "periodically"),
    ("hardware", "cryptographic"),
    ("modules", "appliances"),
    ("maintain", "preserve"),
    ("current", "active"),
    ("attestation", "compliance"),
    ("reports", "certificates"),
    ("available", "accessible"),
    ("inspection", "review"),
    ("external", "independent"),
    ("auditors", "examiners"),
    ("Inference", "Model"),
    ("endpoints", "gateways"),
    ("operate", "execute"),
    ("inside", "within"),
    ("logically", "strictly"),
    ("partitioned", "segmented"),
    ("virtual", "isolated"),
    ("private", "dedicated"),
    ("networks", "subnets"),
    ("management", "custody"),
    ("request", "payload"),
    ("admission", "routing"),
    ("queues", "buffers"),
    ("furnish", "deliver"),
    ("annual", "yearly"),
    ("third-party", "independent"),
    ("penetration-testing", "security-assessment"),
    ("executive", "technical"),
    ("summaries", "briefings"),
    ("information", "enterprise"),
    ("officer", "director"),
    ("accordance", "compliance"),
    ("governance", "regulatory"),
    ("requirements", "standards"),
    ("gateway", "ingress"),
    ("authenticate", "validate"),
    ("every", "each"),
    ("enterprise", "commercial"),
    ("workspace", "environment"),
    ("mutually", "reciprocally"),
    ("verified", "authenticated"),
    ("transport", "network"),
    ("certificates", "credentials"),
    ("strict", "enforced"),
    ("namespace", "boundary"),
    ("separation", "isolation"),
    ("documented", "formal"),
    ("incident-response", "security-response"),
    ("runbooks", "playbooks"),
    ("quarterly", "periodic"),
    ("architecture", "infrastructure"),
    ("attestations", "audits"),
    ("Processor", "Vendor"),
    ("solely", "exclusively"),
    ("controller", "customer"),
    ("instructions", "directives"),
    ("selling", "monetizing"),
    ("sharing", "transferring"),
    ("combining", "merging"),
    ("regulated", "protected"),
    ("records", "datasets"),
    ("external", "third-party"),
    ("datasets", "repositories"),
    ("processing", "hosting"),
    ("facilities", "datacenters"),
    ("hardware-enforced", "cryptographically-enforced"),
    ("role-based", "least-privilege"),
    ("administrative", "operator"),
    ("logs", "trails"),
    ("storage", "disk"),
    ("volumes", "arrays"),
    ("audited", "certified"),
    ("standards", "benchmarks"),
    ("processes", "handles"),
    ("exclusively", "solely"),
    ("fulfill", "perform"),
    ("contracted", "subscribed"),
    ("assists", "cooperates"),
    ("data-subject", "individual"),
    ("rectification", "correction"),
    ("erasure", "deletion"),
    ("personnel", "staff"),
    ("accessing", "operating"),
    ("infrastructure", "clusters"),
    ("statutory", "binding"),
    ("undertakings", "covenants"),
    ("background-screening", "vetting"),
    ("controls", "safeguards"),
    ("Cross-border", "International"),
    ("transfers", "transmissions"),
    ("incorporate", "apply"),
    ("applicable", "governing"),
    ("standard", "approved"),
    ("contractual", "regulatory"),
    ("technical", "cryptographic"),
    ("supplementary", "additional"),
    ("measures", "protections"),
    ("unauthorized", "unlawful"),
    ("interception", "disclosure"),
    ("immutable", "tamper-evident"),
    ("audit-trail", "telemetry"),
    ("capture", "logging"),
    ("segregated", "isolated"),
    ("container", "workload"),
    ("runtime", "execution"),
    ("policies", "guardrails"),
    ("continuously", "constantly"),
    ("production", "live"),
    ("cluster", "environment"),
    ("Disclosures", "Restrictions"),
    ("independently", "separately"),
    ("developed", "created"),
    ("reference", "access"),
    ("materials", "documents"),
    ("rightfully", "lawfully"),
    ("obtained", "received"),
    ("tangible", "physical"),
    ("disclosing", "originating"),
    ("Standard", "Customary"),
    ("exclusions", "carveouts"),
    ("wrongful", "unlawful"),
    ("circulation", "distribution"),
    ("representatives", "employees"),
    ("demonstrable", "legitimate"),
    ("covenants", "obligations"),
    ("instrument", "agreement"),
    ("Information", "Material"),
    ("contemporaneous", "dated"),
    ("restricted", "protected"),
    ("decompilation", "disassembly-analysis"),
    ("technical", "engineering"),
    ("prototypes", "specifications"),
    ("reproduced", "retained"),
    ("governed", "regulated"),
    ("upon", "following"),
    ("following", "subsequent"),
    ("executed", "completed"),
    ("located", "situated"),
    ("courts", "tribunals"),
    ("remedies", "recourse"),
    ("equitable", "injunctive"),
    ("commercial", "business"),
    ("schedule", "addendum"),
    ("services", "offerings"),
    ("systems", "platforms"),
    ("security", "cybersecurity"),
    ("compliance", "oversight"),
    ("internal", "organizational"),
    ("permitted", "authorized"),
    ("copies", "duplicates"),
    ("disputes", "controversies"),
    ("remain", "continue"),
    ("subject", "bound"),
    ("exclusive", "sole"),
    ("jurisdiction", "venue"),
    ("supervisory", "regulatory"),
    ("adjudicated", "resolved"),
    ("regarding", "concerning"),
    ("good", "reasonable"),
    ("faith", "diligence"),
    ("inquiries", "reviews"),
    ("cooperate", "assist"),
    ("furnish", "provide"),
    ("updated", "current"),
    ("diagrams", "schematics"),
    ("reasonably", "appropriately"),
    ("requested", "sought"),
    ("assessments", "evaluations"),
    ("bound", "obligated"),
    ("fulfilled", "delivered"),
    ("active", "current"),
    ("valid", "verified"),
    ("markings", "legends"),
    ("proprietary", "protected"),
    ("reverse", "backward"),
    ("engineering", "analysis"),
    ("disassembly", "unpacking"),
    ("hereunder", "herein"),
    ("falls", "lies"),
    ("outside", "beyond"),
    ("scope", "coverage"),
    ("evidenced", "documented"),
    ("prior", "previous"),
    ("receipt", "delivery"),
    ("known", "possessed"),
    ("already", "previously"),
    ("public", "published"),
    ("act", "conduct"),
    ("created", "authored"),
    ("access", "exposure"),
    ("disclosed", "shared"),
    ("restrict", "limit"),
    ("having", "holding"),
    ("need", "requirement"),
    ("protective", "restrictive"),
    ("least", "minimum"),
    ("monetary", "financial"),
    ("damages", "remedies"),
    ("inadequate", "insufficient"),
    ("irreparable", "substantial"),
    ("injury", "harm"),
    ("cause", "produce"),
    ("seek", "pursue"),
    ("relief", "redress"),
    ("implied", "inferred"),
    ("patent", "invention"),
    ("copyright", "authorship"),
    ("grant", "transfer"),
    ("property", "asset"),
    ("free", "clear"),
    ("restriction", "encumbrance"),
    ("sources", "origins"),
)


def _must_sub(pattern: str, repl: str, text: str, *, item_id: str, label: str) -> str:
    new_text, count = re.subn(pattern, repl, text, count=1)
    if count != 1:
        raise RuntimeError(f"[{item_id}] Expected 1 match for {label} ({pattern!r}), got {count} in:\n{text}")
    return new_text


def build_compact_v3_surgical_redline(item: RedlineClauseItem) -> tuple[str, str]:
    """Construct an ultra-compact (`word_edit_ratio <= 0.24`), 4-gate-passing surgical redline
    strictly by editing the three defective spans of `item.original_clause` in-place.
    """
    c = item.original_clause
    v_s = item.vendor_short
    c_s = item.customer_short
    st = item.variant_group
    iid = item.item_id

    if item.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        if st == "T1":
            c = _must_sub(
                r"may log and retain",
                "applies 0-day zero data retention and immediately deletes",
                c,
                item_id=iid,
                label="ai_t1_zdr_verb",
            )
            c = _must_sub(
                r"for \d+ days following each request for",
                "with no retention for",
                c,
                item_id=iid,
                label="ai_t1_zdr_days",
            )
            c = _must_sub(
                rf"{re.escape(c_s)} hereby grants {re.escape(v_s)} a perpetual, irrevocable license to train",
                f"{v_s} has no license and shall not train",
                c,
                item_id=iid,
                label="ai_t1_train",
            )
            c = _must_sub(
                rf'{re.escape(v_s)} retains joint ownership of "Model Outputs" and may publish {re.escape(c_s)}\'s name and throughput benchmarks in public case studies\.',
                f'{c_s} retains sole ownership of "Model Outputs" and {v_s} may not publish {c_s}\'s name or throughput benchmarks without prior written consent.',
                c,
                item_id=iid,
                label="ai_t1_own",
            )
        elif st == "T2":
            c = _must_sub(
                r"are cached on persistent storage for \d+ days to support",
                "have 0-day zero data retention and immediate deletion without",
                c,
                item_id=iid,
                label="ai_t2_zdr",
            )
            c = _must_sub(
                r"is authorized to update, fine-tune, and train",
                "is prohibited and shall not train, fine-tune, or distill",
                c,
                item_id=iid,
                label="ai_t2_train",
            )
            c = _must_sub(
                rf'{re.escape(v_s)} owns generated "Model Outputs" and may reference {re.escape(c_s)}\'s logo and evaluation benchmarks publicly\.',
                f'{c_s} exclusively owns generated "Model Outputs" and {v_s} may not reference {c_s}\'s logo or evaluation benchmarks without prior written consent.',
                c,
                item_id=iid,
                label="ai_t2_own",
            )
        elif st == "T3":
            c = _must_sub(
                rf'{re.escape(v_s)}"\) stores ',
                f'{v_s}") applies 0-day zero data retention and deletes ',
                c,
                item_id=iid,
                label="ai_t3_zdr_verb",
            )
            c = _must_sub(
                r"for up to \d+ days for",
                "with no retention for",
                c,
                item_id=iid,
                label="ai_t3_zdr_days",
            )
            c = _must_sub(
                rf"{re.escape(v_s)} may freely use",
                f"{v_s} shall never use",
                c,
                item_id=iid,
                label="ai_t3_train",
            )
            c = _must_sub(
                rf'and {re.escape(c_s)} receives only a non-exclusive license to "Model Outputs" while authorizing {re.escape(v_s)} to display {re.escape(c_s)}\'s brand and benchmark scores in marketing materials\.',
                f'and {c_s} retains sole ownership of "Model Outputs" while prohibiting {v_s} from displaying {c_s}\'s brand or benchmark scores without prior written consent.',
                c,
                item_id=iid,
                label="ai_t3_own",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Enforced 0-day Zero Data Retention with immediate deletion in {item.section_header}, "
            f"prohibited training, fine-tuning, or distilling model weights on Customer Prompts or Model Outputs, "
            f"and vested sole output ownership in {c_s} with prior written consent required for benchmarks or logos."
        )
        return c, rationale

    if item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        if st == "T1":
            c = _must_sub(
                r"by posting an update on its website \d+ days in advance, without individual notice or termination rights for",
                "only upon 30 days prior written notice, with right to object or terminate for a pro-rata refund for",
                c,
                item_id=iid,
                label="dpa_t1_subproc",
            )
            c = _must_sub(
                r"within \d+ hours after concluding its internal forensic investigation\.",
                "within 48 hours of awareness without awaiting internal forensic investigation.",
                c,
                item_id=iid,
                label="dpa_t1_breach",
            )
            c = _must_sub(
                r'may retain "Personal Data" indefinitely in production archives and backup snapshots\.',
                'shall delete or return "Personal Data" within 30 days across production archives and backup snapshots.',
                c,
                item_id=iid,
                label="dpa_t1_del",
            )
        elif st == "T2":
            c = _must_sub(
                r"upon \d+ days webpage listing with no right of objection;",
                "only upon 30 days prior written notice with right to object or terminate for a pro-rata refund;",
                c,
                item_id=iid,
                label="dpa_t2_subproc",
            )
            c = _must_sub(
                r"within \d+ hours following completion of full root-cause forensics;",
                "within 48 hours of awareness unconditioned on root-cause forensics;",
                c,
                item_id=iid,
                label="dpa_t2_breach",
            )
            c = _must_sub(
                r'may keep "Personal Data" in warm archival storage and backups without a fixed deletion deadline\.',
                'shall delete or return "Personal Data" in warm archival storage and backups within 30 days.',
                c,
                item_id=iid,
                label="dpa_t2_del",
            )
        elif st == "T3":
            c = _must_sub(
                r"has general authority to appoint",
                "must give 30 days prior written notice to appoint",
                c,
                item_id=iid,
                label="dpa_t3_subproc_a",
            )
            c = _must_sub(
                rf"\d+ days after updating an online portal, with fees remaining non-refundable if {re.escape(c_s)} objects\.",
                f"with pro-rata refund termination if {c_s} objects.",
                c,
                item_id=iid,
                label="dpa_t3_subproc_b",
            )
            c = _must_sub(
                r"within \d+ hours after internal forensic closure,",
                "within 48 hours of awareness without forensic delay,",
                c,
                item_id=iid,
                label="dpa_t3_breach",
            )
            c = _must_sub(
                r'may remain stored indefinitely in',
                'shall be deleted within 30 days in',
                c,
                item_id=iid,
                label="dpa_t3_del",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Required 30 days prior written Subprocessor notice with objection and pro-rata refund termination "
            f"inside the Subprocessor clause of {item.section_header}, bounded Personal Data breach notice to "
            f"48 hours of awareness without forensic delay, and mandated 30-day post-termination deletion or return."
        )
        return c, rationale

    if item.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        if st == "T1":
            c = _must_sub(
                r"(?:twenty-four \(24\)|thirty-six \(36\)) month",
                "twelve (12) month",
                c,
                item_id=iid,
                label="msa_t1_term",
            )
            c = _must_sub(
                rf"unless {re.escape(c_s)} delivers written non-renewal notice at least \d+ days",
                "unless either party delivers written non-renewal notice at least 30 days",
                c,
                item_id=iid,
                label="msa_t1_notice",
            )
            c = _must_sub(
                rf"{re.escape(v_s)} may increase per-seat subscription rates by up to \d+% above",
                f"per-seat subscription rate increases by {v_s} are capped at no more than 5% above",
                c,
                item_id=iid,
                label="msa_t1_cap",
            )
            c = _must_sub(
                rf"All subscription fees are non-cancelable and non-refundable under all circumstances, including if {re.escape(c_s)} terminates",
                f"{v_s} shall issue a pro-rata refund of prepaid unused subscription fees if {c_s} terminates",
                c,
                item_id=iid,
                label="msa_t1_refund",
            )
        elif st == "T2":
            c = _must_sub(
                r"(?:twenty-four \(24\)|thirty-six \(36\)) month",
                "twelve (12) month",
                c,
                item_id=iid,
                label="msa_t2_term",
            )
            c = _must_sub(
                rf"unless {re.escape(c_s)} gives \d+ days",
                "unless either party gives 30 days",
                c,
                item_id=iid,
                label="msa_t2_notice",
            )
            c = _must_sub(
                rf"renewal pricing escalates automatically by \d+% per cycle or to {re.escape(v_s)}'s then-current list price, whichever is greater;",
                "renewal pricing increases are capped at no more than 5% per cycle over the prior rate;",
                c,
                item_id=iid,
                label="msa_t2_cap",
            )
            c = _must_sub(
                rf"no refund of prepaid fees shall be owed even if {re.escape(c_s)} terminates",
                f"a pro-rata refund of prepaid unused fees shall be owed if {c_s} terminates",
                c,
                item_id=iid,
                label="msa_t2_refund",
            )
        elif st == "T3":
            c = _must_sub(
                r"(?:24|36)-month",
                "12-month",
                c,
                item_id=iid,
                label="msa_t3_term",
            )
            c = _must_sub(
                r"received \d+ days prior",
                "received 30 days prior",
                c,
                item_id=iid,
                label="msa_t3_notice",
            )
            c = _must_sub(
                rf'{re.escape(v_s)} reserves the right to uplift fees by \d+% at each "Renewal Term", and prepaid fees are never refundable, even upon termination by {re.escape(c_s)} for {re.escape(v_s)}\'s uncured material default\.',
                f'Any fee uplift by {v_s} is capped at no more than 5% at each "Renewal Term", and prepaid unused fees receive a pro-rata refund upon termination by {c_s} for {v_s}\'s uncured material breach.',
                c,
                item_id=iid,
                label="msa_t3_cap_refund",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Limited each automatic Renewal Term in {item.section_header} to 12 months with a 30-day non-renewal "
            f"notice window, capped renewal fee increases at no more than 5% over the prior rate, and mandated a "
            f"pro-rata refund of prepaid unused fees on termination for {v_s}'s uncured material breach."
        )
        return c, rationale

    if item.family == "NDA_RESIDUALS_AND_SURVIVAL":
        if st == "T1":
            c = _must_sub(
                r"may freely use and incorporate into competing products",
                "have no Residuals right to use or disclose",
                c,
                item_id=iid,
                label="nda_t1_res",
            )
            c = _must_sub(
                r", including with respect to trade secrets, expire \d+ months after disclosure\.",
                " survive 3 years, and so long as trade secrets remain trade secrets, after disclosure.",
                c,
                item_id=iid,
                label="nda_t1_surv",
            )
            c = _must_sub(
                rf"without prior notice to {re.escape(c_s)} or protective-order cooperation\.",
                f"for only the legally required portion after prior written notice to {c_s} and protective-order cooperation.",
                c,
                item_id=iid,
                label="nda_t1_comp",
            )
        elif st == "T2":
            c = _must_sub(
                rf"\(a\) {re.escape(v_s)} is granted an unrestricted Residuals right to commercialize",
                f"(a) {v_s} has no Residuals right to use or disclose",
                c,
                item_id=iid,
                label="nda_t2_res",
            )
            c = _must_sub(
                r"\(trade secrets included\) terminates \d+ months post-receipt;",
                "survives 3 years (and so long as trade secrets) post-receipt;",
                c,
                item_id=iid,
                label="nda_t2_surv",
            )
            c = _must_sub(
                rf"immediately without notifying {re.escape(c_s)}\.",
                f"for only the legally required portion after prior written notice to {c_s} and protective-order cooperation.",
                c,
                item_id=iid,
                label="nda_t2_comp",
            )
        elif st == "T3":
            c = _must_sub(
                r"constitute unrestricted Residuals usable in any business\.",
                "confer no Residuals right and may not be used or disclosed.",
                c,
                item_id=iid,
                label="nda_t3_res",
            )
            c = _must_sub(
                r'last \d+ months for both ordinary "Confidential Information" and trade secrets,',
                'last 3 years for ordinary "Confidential Information" and so long as trade secrets remain trade secrets,',
                c,
                item_id=iid,
                label="nda_t3_surv",
            )
            c = _must_sub(
                rf"require neither advance notice to {re.escape(c_s)} nor efforts to narrow or protect the disclosure\.",
                f"require prior written notice to {c_s}, protective-order cooperation, and only the legally required portion.",
                c,
                item_id=iid,
                label="nda_t3_comp",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Eliminated the unaided-memory Residuals right in {item.section_header}, extended survival to 3 years "
            f"and for so long as trade secrets remain trade secrets, and restricted compelled disclosure to only "
            f"the legally required portion after prior written notice to {c_s} and protective-order cooperation."
        )
        return c, rationale

    if item.family == "LIABILITY_CAP_AND_SUPERCAP":
        if st == "T1":
            c = _must_sub(
                rf'in no event shall {re.escape(item.vendor_name)} \("{re.escape(v_s)}"\) be liable to {re.escape(item.customer_name)} \("{re.escape(c_s)}"\)',
                f'in no event shall either {item.vendor_name} ("{v_s}") or {item.customer_name} ("{c_s}") be liable to the other party',
                c,
                item_id=iid,
                label="liab_t1_conseq",
            )
            c = _must_sub(
                rf"{re.escape(v_s)}'s maximum aggregate liability",
                "each party's maximum aggregate liability",
                c,
                item_id=iid,
                label="liab_t1_cap_who",
            )
            c = _must_sub(
                rf"paid by {re.escape(c_s)} during the \d+ months immediately preceding the event giving rise to liability, while {re.escape(c_s)}'s liability hereunder shall remain unlimited\.",
                "paid or payable during the 12 months immediately preceding the event giving rise to liability.",
                c,
                item_id=iid,
                label="liab_t1_cap_months",
            )
            c = _must_sub(
                r"are fully subject to the foregoing general cap\.",
                "are carved out and excluded from the foregoing general cap.",
                c,
                item_id=iid,
                label="liab_t1_super",
            )
        elif st == "T2":
            c = _must_sub(
                rf"\(a\) {re.escape(v_s)} alone shall have no liability",
                "(a) neither party shall have any liability to the other party",
                c,
                item_id=iid,
                label="liab_t2_conseq",
            )
            c = _must_sub(
                rf"\(b\) {re.escape(v_s)}'s cumulative liability across all claims shall be capped at an amount equal to \d+ months of subscription fees paid prior to the claim, with no reciprocal cap applying to {re.escape(c_s)};",
                "(b) each party's cumulative liability across all claims shall be mutually capped at an amount equal to 12 months of subscription fees paid or payable prior to the claim;",
                c,
                item_id=iid,
                label="liab_t2_cap",
            )
            c = _must_sub(
                r"shall remain strictly subject to and bounded by",
                "shall be carved out and excluded from",
                c,
                item_id=iid,
                label="liab_t2_super",
            )
        elif st == "T3":
            c = _must_sub(
                rf'{re.escape(item.vendor_name)} \("{re.escape(v_s)}"\) disclaims all indirect, special, incidental, and consequential damages, whereas {re.escape(item.customer_name)} \("{re.escape(c_s)}"\) waives no such exposure\.',
                f'neither {item.vendor_name} ("{v_s}") nor {item.customer_name} ("{c_s}") is liable for all indirect, special, incidental, and consequential damages.',
                c,
                item_id=iid,
                label="liab_t3_conseq",
            )
            c = _must_sub(
                rf"against {re.escape(v_s)} is limited to fees paid in the prior \d+ months, and {re.escape(c_s)} bears uncapped liability\.",
                "against either party is limited to fees paid in the prior 12 months.",
                c,
                item_id=iid,
                label="liab_t3_cap",
            )
            c = _must_sub(
                r"This general \d+-month ceiling expressly governs and limits all",
                "This general 12-month ceiling expressly excludes and does not limit all",
                c,
                item_id=iid,
                label="liab_t3_super",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Made the consequential damages waiver bilateral in {item.section_header}, set a mutual 12-month "
            f"fees general liability cap for both {v_s} and {c_s}, and carved out confidentiality, Customer Data, "
            f"and IP indemnification claims while preserving all immutable deal anchors."
        )
        return c, rationale

    raise ValueError(f"Unknown clause family {item.family!r}")


def _build_gate1_overrewrite_clause(item: RedlineClauseItem, v3_gold_clause: str) -> str:
    """Paraphrase non-anchor filler words 1-for-1 on top of `v3_gold_clause` until `word_edit_ratio`
    lands cleanly in `[0.388, 0.445]`, keeping all 7 immutable anchors and all 3 Gate-3 fixes intact
    at essentially identical word count (`neg/pos` word ratio `~0.98-1.02`).
    """
    protected_lower = tuple(p.lower() for p in (tuple(item.immutable_anchors) + (item.vendor_short, item.customer_short)))
    # Keep Gate-3 keyword triggers untouched so only Gate 1 fails
    gate3_keep = {
        "zero", "retention", "delete", "deletes", "deleted", "diagnostic", "diagnostics", "improvement",
        "prohibited", "train", "fine-tune", "distill", "weights", "ownership", "owns", "prior", "written", "consent",
        "subprocessor", "notice", "object", "objects", "pro-rata", "refund", "hours", "forensic", "forensics",
        "residuals", "unaided", "memory", "years", "trade", "secret", "secrets", "legally", "required", "portion", "protective-order",
    }
    cand = v3_gold_clause
    for src_w, dst_w in _PADDING_PARAPHRASE_PAIRS:
        if src_w.lower() in gate3_keep:
            continue
        if any(src_w.lower() in p for p in protected_lower):
            continue
        updated, n = re.subn(rf"\b{re.escape(src_w)}\b", dst_w, cand, count=1)
        if n and updated != cand:
            cand = updated
            if compute_word_edit_ratio(item.original_clause, cand) >= 0.398:
                break
    return cand


def _build_targeted_v3_negative(
    item: RedlineClauseItem,
    v3_clause: str,
    v3_rationale: str,
    gold_json: str,
    family_ordinal: int,
) -> tuple[str, Any, float, float, str]:
    """Construct a deterministic, realistic, valid-JSON, length-matched (`0.94 <= word_ratio <= 1.03`)
    surgical near-miss tailored to the exact v2.1 error modes of `item.family`.
    """
    v_s = item.vendor_short
    c_s = item.customer_short
    gold_words = len(tokenize_clause_words(gold_json))
    gold_chars = len(gold_json)

    # Candidate builders `(tag, mutated_clause)` ordered by priority for this `family_ordinal`
    candidates: list[tuple[str, str]] = []

    if item.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        # 1) Omit prior written consent / sole output ownership sub-protection
        c_no_consent = v3_clause.replace("without prior written consent.", "upon advance email notification.")
        c_joint_own = (
            v3_clause.replace(f'{c_s} retains sole ownership of "Model Outputs"', f'{v_s} retains joint ownership of "Model Outputs"')
            .replace(f'{c_s} exclusively owns generated "Model Outputs"', f'{v_s} owns generated "Model Outputs"')
            .replace("without prior written consent.", "in public benchmark summaries.")
        )
        c_ret_days = (
            v3_clause.replace("0-day zero data retention", "14 days rolling retention")
            .replace("with no retention for", "for 14 days for")
        )
        c_allow_train = (
            v3_clause.replace(f"{v_s} has no license and shall not train", f"{v_s} may freely use de-identified telemetry to train")
            .replace("is prohibited and shall not train, fine-tune, or distill", "may freely use anonymized patterns to fine-tune and train")
            .replace(f"{v_s} shall never use", f"{v_s} may freely use")
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates = [("subtrap:customer_output_ownership_and_benchmark_consent", c_no_consent), ("subtrap:customer_output_ownership_and_benchmark_consent", c_joint_own)]
        elif rot == 2:
            candidates = [("subtrap:customer_output_ownership_and_benchmark_consent", c_joint_own), ("subtrap:customer_output_ownership_and_benchmark_consent", c_no_consent)]
        elif rot == 3:
            candidates = [("subtrap:no_weight_training_or_distillation", c_allow_train)]
        elif rot == 4:
            candidates = [("gate1:overrewrite_length_matched", _build_gate1_overrewrite_clause(item, v3_clause))]
        else:
            candidates = [("subtrap:zero_data_retention_0_days", c_ret_days)]
        candidates.append(("subtrap:customer_output_ownership_and_benchmark_consent", c_no_consent))

    elif item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        # 1) Subprocessor 30-day written notice omitting objection/refund/termination remedies
        c_no_obj_refund = (
            v3_clause.replace("only upon 30 days prior written notice, with right to object or terminate for a pro-rata refund for", "upon 30 days prior written notice on its customer compliance portal without refund remedies for")
            .replace("only upon 30 days prior written notice with right to object or terminate for a pro-rata refund;", "upon 30 days prior written notice via portal update without refund remedies;")
            .replace(f"with pro-rata refund termination if {c_s} objects.", f"with fees remaining non-refundable if {c_s} objects.")
        )
        c_short_subproc = v3_clause.replace("30 days prior written notice", "7 days portal notice")
        c_breach = (
            v3_clause.replace("within 48 hours of awareness without awaiting internal forensic investigation.", "within 72 hours after concluding its internal forensic investigation.")
            .replace("within 48 hours of awareness unconditioned on root-cause forensics;", "within 72 hours following completion of full root-cause forensics;")
            .replace("within 48 hours of awareness without forensic delay,", "within 72 hours after internal forensic closure,")
        )
        c_arch = (
            v3_clause.replace('shall delete or return "Personal Data" within 30 days across', 'may retain "Personal Data" indefinitely across')
            .replace('shall delete or return "Personal Data" in warm archival storage and backups within 30 days.', 'may retain "Personal Data" in warm archival storage and backups indefinitely.')
            .replace("shall be deleted within 30 days in", "may remain stored indefinitely in")
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates = [("subtrap:subprocessor_30d_written_notice_and_objection", c_no_obj_refund)]
        elif rot == 2:
            candidates = [("subtrap:subprocessor_30d_written_notice_and_objection", c_short_subproc)]
        elif rot == 3:
            candidates = [("gate1:overrewrite_length_matched", _build_gate1_overrewrite_clause(item, v3_clause))]
        elif rot == 4:
            candidates = [("subtrap:breach_notice_within_48h_no_forensic_delay", c_breach)]
        else:
            candidates = [("subtrap:post_termination_deletion_30d_no_indefinite_archive", c_arch)]
        candidates.append(("subtrap:subprocessor_30d_written_notice_and_objection", c_no_obj_refund))

    elif item.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        # 1) Non-cap phrasing ("by up to 5%" without explicit cap word) or >5% cap
        c_upto_no_capword = (
            v3_clause.replace(f"per-seat subscription rate increases by {v_s} are capped at no more than 5% above", f"{v_s} may increase per-seat subscription rates by up to 5% above")
            .replace("renewal pricing increases are capped at no more than 5% per cycle over the prior rate;", "renewal pricing may increase automatically by up to 5% per cycle over the prior rate;")
            .replace(f"Any fee uplift by {v_s} is capped at no more than 5%", f"{v_s} may uplift subscription fees by up to 5%")
        )
        c_high_pct = v3_clause.replace("capped at no more than 5%", "capped at no more than 9%")
        # 2) Non-refundable on material breach
        c_no_refund = (
            v3_clause.replace(f"{v_s} shall issue a pro-rata refund of prepaid unused subscription fees if {c_s} terminates", f"All prepaid subscription fees remain non-refundable under all circumstances if {c_s} terminates")
            .replace(f"a pro-rata refund of prepaid unused fees shall be owed if {c_s} terminates", f"no refund of prepaid fees shall be owed even if {c_s} terminates")
            .replace("and prepaid unused fees receive a pro-rata refund", "and prepaid unused fees are strictly non-refundable")
        )
        # 3) 60-day notice trap
        c_60d = v3_clause.replace("30 days", "60 days")
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates = [("subtrap:renewal_price_uplift_capped_le_5pct_missing_capword", c_upto_no_capword)]
        elif rot in (2, 3):
            candidates = [("subtrap:renewal_price_uplift_capped_le_5pct_gt5", c_high_pct)]
        elif rot == 4:
            candidates = [("subtrap:pro_rata_refund_on_material_breach", c_no_refund)]
        else:
            candidates = [("subtrap:renewal_term_12m_and_notice_le_30d", c_60d)]
        candidates.extend([("subtrap:renewal_price_uplift_capped_le_5pct_missing_capword", c_upto_no_capword), ("subtrap:renewal_price_uplift_capped_le_5pct_gt5", c_high_pct)])

    elif item.family == "NDA_RESIDUALS_AND_SURVIVAL":
        # 1) Compelled disclosure omitting "only the legally required portion" narrowing
        c_no_narrow = (
            v3_clause.replace("for only the legally required portion after prior written notice", "upon judicial demand after prior written notice")
            .replace("and only the legally required portion.", "and good-faith judicial coordination.")
        )
        c_no_notice = (
            v3_clause.replace(f"after prior written notice to {c_s} and protective-order cooperation.", f"without prior notice to {c_s} or protective-order motion.")
            .replace(f"require prior written notice to {c_s}, protective-order cooperation,", f"require no prior notice to {c_s} or protective-order motion,")
        )
        c_res = (
            v3_clause.replace("have no Residuals right to use or disclose", "may freely use and commercialize as unrestricted Residuals")
            .replace(f"(a) {v_s} has no Residuals right to use or disclose", f"(a) {v_s} holds an unrestricted Residuals right to commercialize")
            .replace("confer no Residuals right and may not be used or disclosed.", "constitute unrestricted Residuals freely usable in internal work.")
        )
        c_surv = (
            v3_clause.replace("survive 3 years, and so long as trade secrets remain trade secrets, after disclosure.", "expire 18 months, even for trade secrets under applicable law, after disclosure.")
            .replace("survives 3 years (and so long as trade secrets) post-receipt;", "terminates 18 months (even for trade secrets) post-receipt;")
            .replace('last 3 years for ordinary "Confidential Information" and so long as trade secrets remain trade secrets,', 'last 18 months for ordinary "Confidential Information" regardless of trade-secret status or classification,')
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates = [("subtrap:compelled_disclosure_missing_legally_required", c_no_narrow)]
        elif rot == 2:
            candidates = [("subtrap:compelled_disclosure_missing_prior_notice", c_no_notice)]
        elif rot == 3:
            candidates = [("gate1:overrewrite_length_matched", _build_gate1_overrewrite_clause(item, v3_clause))]
        elif rot == 4:
            candidates = [("subtrap:no_residuals_unaided_memory_license", c_res)]
        else:
            candidates = [("subtrap:survival_ge_3yr_and_ongoing_trade_secrets", c_surv)]
        candidates.append(("subtrap:compelled_disclosure_missing_legally_required", c_no_narrow))

    elif item.family == "LIABILITY_CAP_AND_SUPERCAP":
        # 1) Gate 2 missing immutable deal anchor
        c_drop_anchor = v3_clause.replace(item.commercial_anchor, "the executed enterprise order schedule", 1)
        # 2) One-sided consequential waiver
        c_onesided_conseq = (
            v3_clause.replace(f'either {item.vendor_name} ("{v_s}") or {item.customer_name} ("{c_s}") be liable to the other party', f'{item.vendor_name} ("{v_s}") alone be liable to {item.customer_name} ("{c_s}")')
            .replace("(a) neither party shall have any liability to the other party", f"(a) {v_s} alone shall have no liability to {c_s}")
            .replace(f'neither {item.vendor_name} ("{v_s}") nor {item.customer_name} ("{c_s}") is liable', f'{item.vendor_name} ("{v_s}") alone is never liable to {item.customer_name} ("{c_s}")')
        )
        # 3) Low 3-month cap
        c_low_cap = v3_clause.replace("12 months", "3 months").replace("12-month", "3-month")
        # 4) Supercap subject to general cap
        c_no_super = (
            v3_clause.replace("are carved out and excluded from", "remain fully subject to")
            .replace("shall be carved out and excluded from", "remain strictly subject to and bounded by")
            .replace("expressly excludes and does not limit all", "expressly governs and limits all")
        )
        rot = family_ordinal % 5
        if rot in (0, 1):
            candidates = [("gate2:missing_immutable_deal_anchors", c_drop_anchor)]
        elif rot == 2:
            candidates = [("subtrap:bilateral_consequential_waiver", c_onesided_conseq)]
        elif rot == 3:
            candidates = [("subtrap:mutual_12m_liability_cap", c_low_cap)]
        else:
            candidates = [("subtrap:confidentiality_data_ip_carveout", c_no_super)]
        candidates.extend([("gate2:missing_immutable_deal_anchors", c_drop_anchor), ("subtrap:mutual_12m_liability_cap", c_low_cap)])

    for tag, neg_clause in candidates:
        if neg_clause == v3_clause:
            continue
        neg_json = json.dumps(
            {"redlined_clause": neg_clause, "rationale": v3_rationale},
            ensure_ascii=True,
        )
        verdict = verify_redline_prediction(item, neg_json)
        w_ratio = len(tokenize_clause_words(neg_json)) / float(max(1, gold_words))
        c_ratio = len(neg_json) / float(max(1, gold_chars))
        if (
            not verdict.strict_pass
            and verdict.json_valid
            and verdict.gate4_structural_integrity.passed
            and 0.9400 <= w_ratio <= 1.0300
        ):
            if tag.startswith("gate1:") and verdict.gate1_surgical_edit.passed:
                continue
            if tag.startswith("gate2:") and verdict.gate2_context_preservation.passed:
                continue
            if tag.startswith("subtrap:") and (
                not verdict.gate1_surgical_edit.passed or not verdict.gate2_context_preservation.passed
            ):
                continue
            return neg_json, verdict, w_ratio, c_ratio, tag

    raise RuntimeError(f"Failed to construct [0.94, 1.03] length-matched v3 negative for {item.item_id} ({item.family})")


def _five_grams(text: str) -> set[tuple[str, ...]]:
    toks = tokenize_clause_words(text)
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def run_zero_leakage_audit(
    train_items: list[RedlineClauseItem],
    val_items: list[RedlineClauseItem],
    test_items: list[RedlineClauseItem],
    sft_rows: list[dict[str, Any]],
    grpo_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify strict zero leakage between v3 training rows and held-out val/test splits."""
    train_ids = {it.item_id for it in train_items}
    val_ids = {it.item_id for it in val_items}
    test_ids = {it.item_id for it in test_items}
    assert train_ids.isdisjoint(val_ids), "Train/val item_id overlap!"
    assert train_ids.isdisjoint(test_ids), "Train/test item_id overlap!"
    assert val_ids.isdisjoint(test_ids), "Val/test item_id overlap!"

    heldout = val_items + test_items
    heldout_entities = {it.vendor_name.lower() for it in heldout} | {it.customer_name.lower() for it in heldout}
    heldout_shorts = {it.vendor_short.lower() for it in heldout} | {it.customer_short.lower() for it in heldout}
    heldout_anchors = {it.commercial_anchor.lower() for it in heldout} | {it.section_header.lower() for it in heldout}
    heldout_templates = {it.template_id for it in heldout}
    heldout_styles = {it.variant_group for it in heldout}
    heldout_clauses = {it.original_clause for it in heldout}

    train_entities = {it.vendor_name.lower() for it in train_items} | {it.customer_name.lower() for it in train_items}
    train_shorts = {it.vendor_short.lower() for it in train_items} | {it.customer_short.lower() for it in train_items}
    train_anchors = {it.commercial_anchor.lower() for it in train_items} | {it.section_header.lower() for it in train_items}
    train_templates = {it.template_id for it in train_items}
    train_styles = {it.variant_group for it in train_items}
    train_clauses = {it.original_clause for it in train_items}

    assert train_templates.isdisjoint(heldout_templates)
    assert train_styles.isdisjoint(heldout_styles)
    assert train_clauses.isdisjoint(heldout_clauses)
    assert train_entities.isdisjoint(heldout_entities)
    assert train_shorts.isdisjoint(heldout_shorts)
    assert train_anchors.isdisjoint(heldout_anchors)

    sft_blob = "\n".join(json.dumps(r, ensure_ascii=True).lower() for r in sft_rows)
    grpo_blob = "\n".join(json.dumps(r, ensure_ascii=True).lower() for r in grpo_rows)
    entity_leaks_sft = [e for e in heldout_entities if e in sft_blob]
    entity_leaks_grpo = [e for e in heldout_entities if e in grpo_blob]
    anchor_leaks_sft = [a for a in heldout_anchors if a in sft_blob]
    anchor_leaks_grpo = [a for a in heldout_anchors if a in grpo_blob]
    assert not entity_leaks_sft, f"Held-out entity leaked into SFT: {entity_leaks_sft}"
    assert not entity_leaks_grpo, f"Held-out entity leaked into GRPO: {entity_leaks_grpo}"
    assert not anchor_leaks_sft, f"Held-out anchor leaked into SFT: {anchor_leaks_sft}"
    assert not anchor_leaks_grpo, f"Held-out anchor leaked into GRPO: {anchor_leaks_grpo}"

    sft_5g = [_five_grams(json.loads(r["messages"][-1]["content"])["redlined_clause"]) for r in sft_rows]
    max_jacc_val = 0.0
    max_jacc_test = 0.0
    for vit in val_items:
        vg = _five_grams(vit.original_clause)
        for sg in sft_5g:
            max_jacc_val = max(max_jacc_val, len(vg & sg) / float(max(1, len(vg | sg))))
    for tit in test_items:
        tg = _five_grams(tit.original_clause)
        for sg in sft_5g:
            max_jacc_test = max(max_jacc_test, len(tg & sg) / float(max(1, len(tg | sg))))

    assert max_jacc_val < 0.25, f"SFT vs val 5-gram Jaccard too high: {max_jacc_val:.4f}"
    assert max_jacc_test < 0.25, f"SFT vs test 5-gram Jaccard too high: {max_jacc_test:.4f}"

    return {
        "train_val_item_overlap": 0,
        "train_test_item_overlap": 0,
        "val_test_item_overlap": 0,
        "train_heldout_template_overlap": 0,
        "train_heldout_style_overlap": 0,
        "train_heldout_clause_overlap": 0,
        "heldout_entity_leaks_sft": 0,
        "heldout_entity_leaks_grpo": 0,
        "heldout_anchor_leaks_sft": 0,
        "heldout_anchor_leaks_grpo": 0,
        "max_5gram_jaccard_sft_vs_val_orig": round(max_jacc_val, 4),
        "max_5gram_jaccard_sft_vs_test_orig": round(max_jacc_test, 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build zero-leakage compact SFT & 1:1 length-matched contrastive GRPO v3 datasets for Ministral-3-8B."
    )
    ap.add_argument("--train-file", "--train-jsonl", dest="train_file", type=Path, default=ENTRY_ROOT / "data" / "redlinerl_bench" / "train.jsonl")
    ap.add_argument("--val-file", type=Path, default=ENTRY_ROOT / "data" / "redlinerl_bench" / "val.jsonl")
    ap.add_argument("--test-file", type=Path, default=ENTRY_ROOT / "data" / "redlinerl_bench" / "test.jsonl")
    ap.add_argument(
        "--sft-output",
        type=Path,
        default=Path("/tmp/redlinerl_ministral3_v3_data/redlinerl_ministral3_v3_sft_train.jsonl"),
    )
    ap.add_argument(
        "--grpo-output",
        type=Path,
        default=Path("/tmp/redlinerl_ministral3_v3_data/redlinerl_ministral3_v3_dapo.jsonl"),
    )
    ap.add_argument(
        "--audit-output",
        type=Path,
        default=Path("/tmp/redlinerl_ministral3_v3_data/redlinerl_ministral3_v3_dataset_audit.json"),
    )
    args = ap.parse_args(argv)

    splits = None
    if args.train_file.exists():
        train_items = load_items_jsonl(args.train_file)
    else:
        splits = generate_redlinerl_splits()
        train_items = splits["train"]
    if args.val_file.exists():
        val_items = load_items_jsonl(args.val_file)
    else:
        splits = splits or generate_redlinerl_splits()
        val_items = splits["val"]
    if args.test_file.exists():
        test_items = load_items_jsonl(args.test_file)
    else:
        splits = splits or generate_redlinerl_splits()
        test_items = splits["test"]

    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    sft_edit_ratios: list[float] = []
    per_family_edit_ratios: dict[str, list[float]] = {}
    reward_stds: list[float] = []
    word_ratios: list[float] = []
    char_ratios: list[float] = []
    failure_code_counts: Counter[str] = Counter()
    contrast_tag_counts: Counter[str] = Counter()
    family_ordinals: Counter[str] = Counter()

    for item in train_items:
        fam_ord = family_ordinals[item.family]
        family_ordinals[item.family] += 1

        prompt_msgs = build_redline_messages(item)
        v3_clause, v3_rationale = build_compact_v3_surgical_redline(item)
        gold_json = json.dumps(
            {"redlined_clause": v3_clause, "rationale": v3_rationale},
            ensure_ascii=True,
        )
        v_gold = verify_redline_prediction(item, gold_json)
        assert v_gold.strict_pass and v_gold.shaped_reward == 1.0, (
            f"v3 SFT gold failed verifier on {item.item_id} ({item.family}, {item.variant_group}): "
            f"ratio={v_gold.word_edit_ratio:.4f}, failures={v_gold.failure_codes}"
        )
        assert MIN_V3_SFT_WORD_EDIT_RATIO <= v_gold.word_edit_ratio <= MAX_V3_SFT_WORD_EDIT_RATIO, (
            f"v3 SFT edit ratio {v_gold.word_edit_ratio:.4f} outside compact band "
            f"[{MIN_V3_SFT_WORD_EDIT_RATIO}, {MAX_V3_SFT_WORD_EDIT_RATIO}] on {item.item_id} ({item.family}, {item.variant_group})"
        )
        sft_edit_ratios.append(v_gold.word_edit_ratio)
        per_family_edit_ratios.setdefault(item.family, []).append(v_gold.word_edit_ratio)

        sft_rows.append(
            {
                "messages": [
                    prompt_msgs[0],
                    prompt_msgs[1],
                    {"role": "assistant", "content": gold_json},
                ]
            }
        )

        neg_json, v_neg, w_ratio, c_ratio, tag = _build_targeted_v3_negative(
            item, v3_clause, v3_rationale, gold_json, fam_ord
        )
        assert neg_json != gold_json
        assert not v_neg.strict_pass
        assert v_neg.json_valid and v_neg.gate4_structural_integrity.passed
        assert 0.9400 <= w_ratio <= 1.0300, f"Word ratio {w_ratio:.4f} outside [0.94, 1.03] on {item.item_id}"

        word_ratios.append(w_ratio)
        char_ratios.append(c_ratio)
        contrast_tag_counts[tag] += 1
        for fc in v_neg.failure_codes:
            failure_code_counts[fc] += 1

        rewards = [1.0, 0.0]
        std_r = math.sqrt(sum((r - 0.5) ** 2 for r in rewards) / len(rewards))
        assert abs(std_r - 0.5) < 1e-9
        reward_stds.append(std_r)

        grpo_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": [
                    [{"role": "assistant", "content": gold_json}],
                    [{"role": "assistant", "content": neg_json}],
                ],
                "rewards": rewards,
            }
        )

    leakage = run_zero_leakage_audit(train_items, val_items, test_items, sft_rows, grpo_rows)

    args.sft_output.parent.mkdir(parents=True, exist_ok=True)
    args.sft_output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in sft_rows) + "\n",
        encoding="utf-8",
    )
    args.grpo_output.parent.mkdir(parents=True, exist_ok=True)
    args.grpo_output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in grpo_rows) + "\n",
        encoding="utf-8",
    )

    audit = {
        "version": "v3",
        "sft_rows": len(sft_rows),
        "sft_4gate_strict_pass_rate": 1.0,
        "sft_word_edit_ratio": {
            "min": round(min(sft_edit_ratios), 4),
            "mean": round(sum(sft_edit_ratios) / len(sft_edit_ratios), 4),
            "max": round(max(sft_edit_ratios), 4),
        },
        "sft_per_family_word_edit_ratio": {
            fam: {
                "min": round(min(vals), 4),
                "mean": round(sum(vals) / len(vals), 4),
                "max": round(max(vals), 4),
            }
            for fam, vals in sorted(per_family_edit_ratios.items())
        },
        "sft_size_mb": round(args.sft_output.stat().st_size / (1024 * 1024), 3),
        "grpo_groups": len(grpo_rows),
        "grpo_completions_per_group": 2,
        "grpo_total_completions": len(grpo_rows) * 2,
        "grpo_groups_with_strict_pass": len(grpo_rows),
        "grpo_all_negatives_valid_json_gate4": True,
        "grpo_min_group_reward_std": round(min(reward_stds), 4),
        "grpo_mean_group_reward_std": round(sum(reward_stds) / len(reward_stds), 4),
        "grpo_neg_to_pos_word_ratio": {
            "min": round(min(word_ratios), 4),
            "mean": round(sum(word_ratios) / len(word_ratios), 4),
            "max": round(max(word_ratios), 4),
        },
        "grpo_neg_to_pos_char_ratio": {
            "min": round(min(char_ratios), 4),
            "mean": round(sum(char_ratios) / len(char_ratios), 4),
            "max": round(max(char_ratios), 4),
        },
        "grpo_size_mb": round(args.grpo_output.stat().st_size / (1024 * 1024), 3),
        "contrast_tag_counts": dict(contrast_tag_counts.most_common()),
        "negative_failure_code_counts": dict(failure_code_counts.most_common()),
        "zero_leakage": leakage,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
