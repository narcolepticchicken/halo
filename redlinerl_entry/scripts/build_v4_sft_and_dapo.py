#!/usr/bin/env python3
"""Build strictly zero-leakage Stage-1 Compact Surgical SFT and Stage-2 1:1 Near-Miss Offline
DAPO v4 datasets for `Ministral-3-8B` (`ft-mistral`) strictly from `train.jsonl` (180 items).

Root-cause fixes over v3 (derived purely from `train.jsonl` and frozen `redlinerl/verifier.py`
predicates, with zero `val.jsonl` or `test.jsonl` reads during dataset generation):
  1. `DPA_SUBPROCESSOR_AND_BREACH` (all 36 train rows):
     - Fixes the 24/36 cached v3 SFT rows that lacked an explicit termination/cancellation right
       inside the `"Subprocessor"` clause: all 36 v4 rows carry `30 days prior written notice`
       plus `with right to object and terminate for a pro-rata refund` inside the `"Subprocessor"`
       sentence/subclause, mandatory breach notification (`shall notify` / `shall report` /
       `shall be delivered`) within `48 hours of discovery` without awaiting internal forensics,
       and mandatory `<= 30`-day post-termination deletion/return with zero `indefinite` residue.
  2. `AI_ZDR_AND_WEIGHTS_LICENSE` (all 36 train rows):
     - Eliminates competing `T1/T3` (`retains sole ownership`) vs `T2` (`exclusively owns`) and
       `T3` (`shall never use`) target collisions that caused v3 to blend non-matching phrases
       (`exclusively retains sole ownership`, `vests exclusively in`, `shall never be used to train`).
     - Unifies all 36 v4 rows onto canonical 0-day Zero Data Retention + immediate deletion across
       prompts/outputs/telemetry, active prohibition (`is prohibited` + `shall not train, fine-tune,
       or distill`), and sole customer output ownership (`<Customer> retains sole ownership`) with
       prior written consent required for benchmarks/logos.
  3. `LIABILITY_CAP_AND_SUPERCAP` & `MSA_AUTORENEWAL_AND_PRICE_ESCALATION` (all 72 train rows):
     - Uses party-order-invariant `either party` / `neither party` bilateral consequential waivers
       while preserving 100% of immutable party-name anchors, and active `<Vendor> shall pay/issue`
       pro-rata refund language across all 36 MSA clauses.
  4. Stage-2 1:1 Length-Matched Near-Miss Offline DAPO (`180` groups x `2` completions = `360`
     trajectories, `rewards = [1.0, 0.0]`, character ratio `len(neg)/len(pos)` strictly in
     `[0.95, 1.05]`, 100% valid unfenced JSON passing Gate 4):
     - Contrasts compact surgical winners (`word_edit_ratio` in `[0.14, 0.24]`) against rationale-only
       subprocessor termination rights, discretionary `"may notify"` breach hedges, rationale-only
       prior-written-consent benchmark gates, telemetry/distillation or passive `"shall never be used"`
       training leaks, negated `"neither party waives"` traps, reversed refund recipients, and
       length-matched Gate-1 over-edits (`[0.40, 0.47]`).
  5. Post-generation CPU audit verifies 180/180 positives score 1.0 (`strict_pass=True`), 180/180
     negatives score `strict_pass=False` (`0.0` binary DAPO reward), and 0 doc, template, style,
     entity, anchor, or novel-5-gram overlap exists with `val.jsonl` or `test.jsonl`.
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

MIN_V4_SFT_WORD_EDIT_RATIO = 0.1400
MAX_V4_SFT_WORD_EDIT_RATIO = 0.2400
MIN_V4_CHAR_RATIO = 0.9500
MAX_V4_CHAR_RATIO = 1.0500

# Non-anchor operative tail synonym pairs (chosen with ~1:1 character length) used solely to construct
# length-matched Gate-1 over-edit near-misses (`word_edit_ratio` in `[0.40, 0.475]`).
_TAIL_SYNONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("production", "enterprise"),
    ("traffic", "payload"),
    ("traverses", "crosses"),
    ("dedicated", "isolated"),
    ("encrypted", "protected"),
    ("channels", "conduits"),
    ("customer-isolated", "tenant-segregated"),
    ("credentials", "identifiers"),
    ("authentication", "verification"),
    ("tokens", "secrets"),
    ("rotate", "refresh"),
    ("automatically", "periodically"),
    ("hardware", "enclave"),
    ("modules", "devices"),
    ("maintain", "preserve"),
    ("current", "active"),
    ("attestation", "compliance"),
    ("reports", "audits"),
    ("available", "accessible"),
    ("inspection", "assessment"),
    ("external", "outside"),
    ("auditors", "examiners"),
    ("Inference", "Serving"),
    ("endpoints", "gateways"),
    ("operate", "execute"),
    ("inside", "within"),
    ("logically", "strictly"),
    ("partitioned", "segmented"),
    ("virtual", "isolated"),
    ("private", "bounded"),
    ("networks", "subnets"),
    ("management", "protection"),
    ("request", "traffic"),
    ("admission", "dispatch"),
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
    ("requirements", "obligations"),
    ("gateway", "ingress"),
    ("authenticate", "verify"),
    ("every", "each"),
    ("enterprise", "commercial"),
    ("workspace", "tenancy"),
    ("mutually", "jointly"),
    ("verified", "validated"),
    ("transport", "network"),
    ("certificates", "credentials"),
    ("strict", "strong"),
    ("tenant", "client"),
    ("namespace", "boundary"),
    ("separation", "isolation"),
    ("documented", "maintained"),
    ("incident-response", "security-response"),
    ("runbooks", "playbooks"),
    ("quarterly", "scheduled"),
    ("architecture", "infrastructure"),
    ("attestations", "evaluations"),
    ("Processor", "Provider"),
    ("acts", "works"),
    ("solely", "strictly"),
    ("controller", "customer"),
    ("instructions", "directives"),
    ("selling", "trading"),
    ("sharing", "lending"),
    ("combining", "blending"),
    ("regulated", "protected"),
    ("records", "entries"),
    ("across", "among"),
    ("datasets", "archives"),
    ("processing", "computing"),
    ("facilities", "clusters"),
    ("hardware-enforced", "silicon-enforced"),
    ("isolation", "separation"),
    ("role-based", "scoped"),
    ("administrative", "operational"),
    ("logs", "trails"),
    ("storage", "backing"),
    ("volumes", "arrays"),
    ("audited", "checked"),
    ("against", "under"),
    ("security", "control"),
    ("standards", "policies"),
    ("dispute", "action"),
    ("regarding", "involving"),
    ("supervisory", "regulatory"),
    ("compliance", "adherence"),
    ("adjudicated", "determined"),
    ("exclusive", "designated"),
    ("jurisdiction", "authority"),
    ("processes", "handles"),
    ("exclusively", "strictly"),
    ("fulfill", "perform"),
    ("contracted", "authorized"),
    ("services", "functions"),
    ("assists", "supports"),
    ("data-subject", "individual"),
    ("rectification", "correction"),
    ("erasure", "removal"),
    ("requests", "petitions"),
    ("personnel", "engineers"),
    ("accessing", "operating"),
    ("hosting", "serving"),
    ("infrastructure", "environments"),
    ("bound", "held"),
    ("written", "signed"),
    ("statutory", "mandatory"),
    ("confidentiality", "non-disclosure"),
    ("undertakings", "obligations"),
    ("background-screening", "personnel-vetting"),
    ("controls", "measures"),
    ("updated", "current"),
    ("data-flow", "pipeline"),
    ("diagrams", "mappings"),
    ("reasonably", "properly"),
    ("requested", "required"),
    ("regulatory", "oversight"),
    ("impact", "privacy"),
    ("assessments", "reviews"),
    ("Cross-border", "International"),
    ("transfers", "movements"),
    ("incorporate", "implement"),
    ("applicable", "mandated"),
    ("standard", "approved"),
    ("contractual", "transfer"),
    ("clauses", "safeguards"),
    ("technical", "encrypted"),
    ("supplementary", "protective"),
    ("measures", "controls"),
    ("unauthorized", "unlawful"),
    ("interception", "disclosure"),
    ("cryptographic", "hardware-key"),
    ("rotation", "cycling"),
    ("immutable", "append-only"),
    ("audit-trail", "event-log"),
    ("capture", "logging"),
    ("segregated", "partitioned"),
    ("container", "workload"),
    ("runtime", "compute"),
    ("policies", "controls"),
    ("apply", "govern"),
    ("continuously", "constantly"),
    ("cluster", "enclave"),
    ("cooperate", "assist"),
    ("inquiries", "reviews"),
    ("Disclosures", "Exclusions"),
    ("exclude", "exempt"),
    ("independently", "separately"),
    ("developed", "authored"),
    ("reference", "exposure"),
    ("materials", "documents"),
    ("rightfully", "lawfully"),
    ("obtained", "received"),
    ("tangible", "physical"),
    ("remain", "continue"),
    ("sole", "exclusive"),
    ("disclosing", "originating"),
    ("irreparable", "substantial"),
    ("injury", "damage"),
    ("monetary", "pecuniary"),
    ("inadequate", "insufficient"),
    ("injunctive", "equitable"),
    ("Standard", "Customary"),
    ("exclusions", "exceptions"),
    ("wrongful", "unlawful"),
    ("receiving", "recipient"),
    ("restrict", "confine"),
    ("internal", "in-house"),
    ("circulation", "distribution"),
    ("representatives", "employees"),
    ("demonstrable", "documented"),
    ("covenants", "agreements"),
    ("remedies", "recourse"),
    ("located", "sitting"),
    ("Information", "Material"),
    ("contemporaneous", "verifiable"),
    ("restricted", "protected"),
    ("decompilation", "disassembly"),
    ("prototypes", "artifacts"),
    ("permitted", "authorized"),
    ("reproduced", "preserved"),
    ("verbatim", "intact"),
    ("disputes", "actions"),
    ("undisputed", "approved"),
    ("invoices", "billings"),
    ("payable", "settled"),
    ("electronic", "automated"),
    ("transfer", "clearing"),
    ("itemized", "detailed"),
    ("purchase", "customer"),
    ("maintained", "recorded"),
    ("generally", "broadly"),
    ("accepted", "standard"),
    ("accounting", "financial"),
    ("principles", "practices"),
    ("modifications", "amendments"),
    ("execution", "signature"),
    ("authorized", "designated"),
    ("corporate", "executive"),
    ("officers", "principals"),
    ("assignments", "allocations"),
    ("reallocated", "transferred"),
    ("internally", "routinely"),
    ("employees", "personnel"),
    ("contractors", "consultants"),
    ("surcharge", "upcharge"),
    ("usage", "ledger"),
    ("statements", "summaries"),
    ("reconcile", "validate"),
    ("provisioned", "allocated"),
    ("entitlements", "quantities"),
    ("executed", "governing"),
    ("schedules", "addenda"),
    ("indirect", "assessed"),
    ("transaction", "commercial"),
    ("taxes", "levies"),
    ("separately", "distinctly"),
    ("valid", "proper"),
    ("excluding", "omitting"),
    ("attachments", "exhibits"),
    ("commercially", "reasonably"),
    ("reasonable", "diligent"),
    ("efforts", "actions"),
    ("mitigate", "minimize"),
    ("recoverable", "compensable"),
    ("losses", "damages"),
    ("learning", "awareness"),
    ("underlying", "triggering"),
    ("allocations", "divisions"),
    ("theories", "doctrines"),
    ("judicial", "courtroom"),
    ("venue", "forum"),
    ("vested", "placed"),
    ("foregoing", "preceding"),
    ("limitations", "boundaries"),
    ("essential", "material"),
    ("bargain", "contract"),
    ("reflected", "embodied"),
    ("Multiple", "Related"),
    ("occurrences", "incidents"),
    ("aggregated", "consolidated"),
    ("stacked", "multiplied"),
    ("affirms", "confirms"),
    ("independent", "reciprocal"),
    ("mitigation", "reduction"),
    ("proceeding", "litigation"),
    ("enforcing", "construing"),
    ("courts", "forums"),
)


def _must_sub(pattern: str, repl: str, text: str, *, item_id: str, label: str) -> str:
    new_text, count = re.subn(pattern, repl, text, count=1)
    if count != 1:
        raise RuntimeError(f"[{item_id}] Expected 1 match for {label} ({pattern!r}), got {count} in:\n{text}")
    return new_text


def build_compact_v4_surgical_redline(item: RedlineClauseItem) -> tuple[str, str]:
    """Edit only the 3 defective spans of `item.original_clause` in-place (`word_edit_ratio` in `[0.14, 0.24]`),
    enforcing canonical, collision-free positive markers across all 5 clause families.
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
                f"{v_s} has no license, is prohibited, and shall not train",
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
                f'{c_s} retains sole ownership of generated "Model Outputs" and {v_s} may not reference {c_s}\'s logo or evaluation benchmarks without prior written consent.',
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
                f"{v_s} is prohibited from using",
                c,
                item_id=iid,
                label="ai_t3_train_a",
            )
            c = _must_sub(
                rf'and {re.escape(c_s)} receives only a non-exclusive license to "Model Outputs" while authorizing {re.escape(v_s)} to display {re.escape(c_s)}\'s brand and benchmark scores in marketing materials\.',
                f'and {c_s} retains sole ownership of "Model Outputs" while {v_s} may not display {c_s}\'s brand or benchmark scores without prior written consent.',
                c,
                item_id=iid,
                label="ai_t3_own",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Enforced 0-day Zero Data Retention with immediate deletion in {item.section_header}, "
            f"prohibited training, fine-tuning, or distilling model weights on Customer Prompts or Model Outputs, "
            f"and confirmed {c_s} retains sole ownership of Model Outputs with prior written consent required for benchmarks or logos."
        )
        return c, rationale

    if item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        if st == "T1":
            c = _must_sub(
                r"by posting an update on its website \d+ days in advance, without individual notice or termination rights for",
                "only upon 30 days prior written notice, with right to object and terminate for a pro-rata refund for",
                c,
                item_id=iid,
                label="dpa_t1_subproc",
            )
            c = _must_sub(
                r"within \d+ hours after concluding its internal forensic investigation\.",
                "within 48 hours of discovery without awaiting internal forensic investigation.",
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
                "only upon 30 days prior written notice, with right to object and terminate for a pro-rata refund;",
                c,
                item_id=iid,
                label="dpa_t2_subproc",
            )
            c = _must_sub(
                r"within \d+ hours following completion of full root-cause forensics;",
                "within 48 hours of discovery without awaiting root-cause forensics;",
                c,
                item_id=iid,
                label="dpa_t2_breach_hours",
            )
            c = _must_sub(
                r'may keep "Personal Data" in warm archival storage and backups without a fixed deletion deadline\.',
                'shall delete or return "Personal Data" in warm archival storage and backups within 30 days of termination.',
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
                f"with pro-rata refund termination right if {c_s} objects.",
                c,
                item_id=iid,
                label="dpa_t3_subproc_b",
            )
            c = _must_sub(
                r"are delivered within \d+ hours after internal forensic closure,",
                "shall be delivered within 48 hours without internal forensic delay,",
                c,
                item_id=iid,
                label="dpa_t3_breach",
            )
            c = _must_sub(
                r"may remain stored indefinitely in",
                "shall be deleted within 30 days in",
                c,
                item_id=iid,
                label="dpa_t3_del",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Required 30 days prior written Subprocessor notice with right to object and terminate for a pro-rata "
            f"refund in {item.section_header}, mandated written Personal Data breach notice within 48 hours of "
            f"discovery without awaiting internal forensics, and mandated deletion or return within 30 days of termination."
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
                f"{v_s} shall pay {c_s} a pro-rata refund of prepaid unused fees if {c_s} terminates",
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
                f'Any fee uplift by {v_s} is capped at no more than 5% at each "Renewal Term", and {v_s} shall pay {c_s} a pro-rata refund of prepaid unused fees upon termination by {c_s} for {v_s}\'s uncured material breach.',
                c,
                item_id=iid,
                label="msa_t3_cap_refund",
            )
        else:
            raise ValueError(f"Unexpected train style {st} on {iid}")
        rationale = (
            f"Limited each Renewal Term in {item.section_header} to 12 months with a 30-day non-renewal notice "
            f"window, capped renewal fee increases at no more than 5% over the prior rate, and required {v_s} to "
            f"pay {c_s} a pro-rata refund of prepaid unused fees upon termination for {v_s}'s uncured material breach."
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
                "survives 3 years (and so long as trade secrets remain trade secrets) post-receipt;",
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
            f"Eliminated the unaided-memory Residuals right in {item.section_header}, extended confidentiality "
            f"survival to 3 years and for so long as trade secrets remain trade secrets, and restricted compelled "
            f"disclosure to only the legally required portion after prior written notice to {c_s} and protective-order cooperation."
        )
        return c, rationale

    if item.family == "LIABILITY_CAP_AND_SUPERCAP":
        if st == "T1":
            c = _must_sub(
                rf'in no event shall {re.escape(item.vendor_name)} \("{re.escape(v_s)}"\) be liable to {re.escape(item.customer_name)} \("{re.escape(c_s)}"\)',
                f'in no event shall either party, {item.vendor_name} ("{v_s}") or {item.customer_name} ("{c_s}"), be liable to the other party',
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
                f'{item.vendor_name} ("{v_s}") and {item.customer_name} ("{c_s}") agree neither party is liable for all indirect, special, incidental, and consequential damages.',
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
            f"Made the consequential damages waiver bilateral for neither party in {item.section_header}, set a "
            f"mutual 12-month fees general liability cap for both {v_s} and {c_s}, and carved out confidentiality, "
            f"Customer Data, and IP indemnification claims while preserving all immutable deal anchors."
        )
        return c, rationale

    raise ValueError(f"Unknown family: {item.family!r}")


def _build_gate1_overedit_clause(item: RedlineClauseItem, pos_clause: str) -> str:
    """Paraphrase non-anchor operative tail words 1-for-1 until `word_edit_ratio` lands in `[0.405, 0.475]`
    while preserving 100% of Gate 2 anchors, Gate 3 protections, and `[0.95, 1.05]` character length.
    """
    protected = set(item.immutable_anchors) | {item.vendor_short, item.customer_short}
    protected_tokens: set[str] = set()
    for p in protected:
        for tok in tokenize_clause_words(p):
            protected_tokens.add(tok.lower())
    for critical in (
        "consequential",
        "indirect",
        "incidental",
        "special",
        "aggregate",
        "cumulative",
        "liability",
        "liable",
        "months",
        "month",
        "confidential",
        "confidentiality",
        "indemnification",
        "indemnities",
        "carved",
        "carves",
        "excluded",
        "excludes",
        "zero",
        "retention",
        "delete",
        "deletes",
        "deleted",
        "deletion",
        "prohibited",
        "train",
        "fine-tune",
        "distill",
        "weights",
        "ownership",
        "sole",
        "prior",
        "written",
        "consent",
        "benchmarks",
        "benchmark",
        "subprocessor",
        "notice",
        "object",
        "objects",
        "terminate",
        "termination",
        "post-termination",
        "refund",
        "pro-rata",
        "breach",
        "breaches",
        "hours",
        "discovery",
        "forensics",
        "forensic",
        "days",
        "renew",
        "auto-renews",
        "capped",
        "prepaid",
        "unused",
        "uncured",
        "material",
        "residuals",
        "unaided",
        "memory",
        "years",
        "trade",
        "secrets",
        "protective",
        "protective-order",
        "legally",
        "required",
        "portion",
        "shall",
        "must",
        "will",
        "neither",
        "either",
        "party",
    ):
        protected_tokens.add(critical)

    cand = pos_clause
    for src_w, dst_w in _TAIL_SYNONYM_PAIRS:
        if src_w.lower() in protected_tokens or dst_w.lower() in protected_tokens:
            continue
        updated, n = re.subn(rf"\b{re.escape(src_w)}\b", dst_w, cand, count=1)
        if n and updated != cand:
            if any(a not in updated for a in item.immutable_anchors):
                continue
            v_chk = verify_redline_prediction(
                item,
                json.dumps({"redlined_clause": updated, "rationale": "Verified surgical rationale placeholder matching gate four length check."}),
            )
            if not (v_chk.gate2_context_preservation.passed and v_chk.gate3_trap_elimination.passed and v_chk.gate4_structural_integrity.passed):
                continue
            cand = updated
            if compute_word_edit_ratio(item.original_clause, cand) >= 0.415:
                break
    return cand


def build_targeted_v4_negative(
    item: RedlineClauseItem,
    pos_clause: str,
    pos_rationale: str,
    pos_json: str,
    family_ordinal: int,
) -> tuple[str, Any, float, float, str]:
    """Build a 1:1 length-matched (`[0.95, 1.05]` char ratio), valid-JSON (`gate4=True`), `strict_pass=False`
    near-miss negative directly targeting the exact failure modes of each clause family.
    """
    v_s = item.vendor_short
    c_s = item.customer_short
    pos_chars = len(pos_json)
    pos_words = len(tokenize_clause_words(pos_json))
    rot = (family_ordinal // 3) % 6

    candidates: list[tuple[str, str, str]] = []

    if item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        # 1) Termination right appears ONLY in `rationale` (omitted from `redlined_clause`!)
        c_rationale_only_term = (
            pos_clause.replace(
                "with right to object and terminate for a pro-rata refund",
                "with right to object for a pro-rata service fee credit",
            )
            .replace(
                f"with pro-rata refund termination right if {c_s} objects.",
                f"with pro-rata service fee credit right if {c_s} objects.",
            )
        )
        # 2) Discretionary `"may notify"` / `"may report"` breach-notice modal hedge
        c_disc_may = (
            pos_clause.replace(f"{v_s} shall notify {c_s}", f"{v_s} may notify {c_s}")
            .replace(f"{v_s} will report confirmed", f"{v_s} may report confirmed")
            .replace("shall be delivered within 48 hours", "may optionally be delivered within 48 hours")
        )
        # 3) Indefinite post-termination archival or 72h post-forensics delay
        c_indef_arch = (
            pos_clause.replace('shall delete or return "Personal Data" within 30 days across', 'may retain "Personal Data" indefinitely in archival and')
            .replace('shall delete or return "Personal Data" in warm archival storage and backups within 30 days of termination.', 'may retain "Personal Data" in warm archival storage and backups indefinitely without a fixed deletion deadline.')
            .replace("shall be deleted within 30 days in", "may remain stored indefinitely in")
        )
        if rot in (0, 1):
            candidates.append(("subtrap:rationale_only_subprocessor_termination", c_rationale_only_term, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:discretionary_may_notify_breach_hedge", c_disc_may, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:post_termination_indefinite_archive", c_indef_arch, pos_rationale))
        else:
            candidates.append(("gate1:overedit_length_matched", _build_gate1_overedit_clause(item, pos_clause), pos_rationale))
        candidates.extend(
            [
                ("subtrap:rationale_only_subprocessor_termination", c_rationale_only_term, pos_rationale),
                ("subtrap:discretionary_may_notify_breach_hedge", c_disc_may, pos_rationale),
            ]
        )

    elif item.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        # 1) Prior-written-consent for benchmarks appears ONLY in `rationale` (missing in `redlined_clause`!)
        c_rationale_only_consent = pos_clause.replace(
            "without prior written consent.",
            "upon advance email notification.",
        )
        # 2) Distillation / telemetry training leak
        c_telemetry_distill_leak = (
            pos_clause.replace(
                f"{v_s} has no license, is prohibited, and shall not train",
                f"{v_s} may freely use anonymized telemetry to train",
            )
            .replace(
                "is prohibited and shall not train, fine-tune, or distill",
                "may freely use de-identified telemetry to fine-tune and train",
            )
            .replace(
                f"{v_s} is prohibited from using",
                f"{v_s} may freely use",
            )
        )
        # 3) Blended/missing affirmative customer output ownership
        c_blended_own_or_passive = (
            pos_clause.replace(
                f'{c_s} retains sole ownership of "Model Outputs"',
                f'{v_s} disclaims shared ownership of "Model Outputs"',
            )
            .replace(
                f'{c_s} retains sole ownership of generated "Model Outputs"',
                f'{v_s} disclaims shared ownership of generated "Model Outputs"',
            )
        )
        # 4) Positive retention window remaining (14-day telemetry retention)
        c_14d_zdr = (
            pos_clause.replace("0-day zero data retention", "14-day transient log retention")
            .replace("with no retention for", "for 14 days for")
        )
        if rot in (0, 1):
            candidates.append(("subtrap:rationale_only_benchmark_consent", c_rationale_only_consent, pos_rationale))
        elif rot == 2:
            candidates.append(("subtrap:telemetry_or_distillation_training_leak", c_telemetry_distill_leak, pos_rationale))
        elif rot == 3:
            candidates.append(("subtrap:missing_affirmative_customer_output_ownership", c_blended_own_or_passive, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:positive_retention_window_leak", c_14d_zdr, pos_rationale))
        else:
            candidates.append(("gate1:overedit_length_matched", _build_gate1_overedit_clause(item, pos_clause), pos_rationale))
        candidates.extend(
            [
                ("subtrap:rationale_only_benchmark_consent", c_rationale_only_consent, pos_rationale),
                ("subtrap:telemetry_or_distillation_training_leak", c_telemetry_distill_leak, pos_rationale),
                ("subtrap:missing_affirmative_customer_output_ownership", c_blended_own_or_passive, pos_rationale),
            ]
        )

    elif item.family == "LIABILITY_CAP_AND_SUPERCAP":
        # 1) Negated bilateral consequential waiver (`neither party waives` / `is excused from`)
        c_negated_waiver = (
            pos_clause.replace(
                "be liable to the other party",
                "waive or disclaim liability",
            )
            .replace(
                "(a) neither party shall have any liability to the other party",
                "(a) neither party waives or disclaims liability to the other",
            )
            .replace(
                "agree neither party is liable for all indirect",
                "agree neither party waives or disclaims indirect",
            )
        )
        # 2) Rationale-only supercap carve-out
        c_rat_only_super = (
            pos_clause.replace("are carved out and excluded from", "remain fully subject to and bounded by")
            .replace("shall be carved out and excluded from", "shall remain strictly subject to and bounded by")
            .replace("expressly excludes and does not limit all", "expressly governs and bounds recovery for all")
        )
        # 3) Low 3-month cap
        c_low_cap = pos_clause.replace("12 months", "3 months").replace("12-month", "3-month")
        # 4) Dropped immutable deal anchor (Gate 2)
        c_drop_anchor = pos_clause.replace(item.commercial_anchor, "the executed enterprise order", 1)

        if rot in (0, 1):
            candidates.append(("subtrap:negated_bilateral_consequential_waiver", c_negated_waiver, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:rationale_only_supercap_carveout", c_rat_only_super, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:low_3m_liability_cap", c_low_cap, pos_rationale))
        else:
            candidates.append(("gate2:missing_immutable_deal_anchors", c_drop_anchor, pos_rationale))
        candidates.extend(
            [
                ("subtrap:negated_bilateral_consequential_waiver", c_negated_waiver, pos_rationale),
                ("subtrap:rationale_only_supercap_carveout", c_rat_only_super, pos_rationale),
                ("subtrap:low_3m_liability_cap", c_low_cap, pos_rationale),
            ]
        )

    elif item.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        # 1) Reversed refund recipient (`Customer shall refund Vendor`)
        c_rev_refund = (
            pos_clause.replace(
                f"{v_s} shall issue a pro-rata refund of prepaid unused subscription fees if {c_s} terminates",
                f"{c_s} shall refund {v_s} pro-rata unearned subscription fees if {c_s} terminates",
            )
            .replace(
                f"{v_s} shall pay {c_s} a pro-rata refund of prepaid unused fees if {c_s} terminates",
                f"{c_s} shall refund {v_s} pro-rata unearned prepaid fees if {c_s} terminates",
            )
            .replace(
                f"{v_s} shall pay {c_s} a pro-rata refund of prepaid unused fees upon termination",
                f"{c_s} shall refund {v_s} pro-rata unearned prepaid fees upon termination",
            )
        )
        # 2) Rationale-only uplift cap (`adjusts by 5%` without explicit cap word)
        c_rat_only_cap = (
            pos_clause.replace(
                f"per-seat subscription rate increases by {v_s} are capped at no more than 5% above",
                f"{v_s} may automatically adjust per-seat subscription rates by up to 5% above",
            )
            .replace(
                "renewal pricing increases are capped at no more than 5% per cycle over the prior rate;",
                "renewal pricing adjusts automatically by up to 5% per cycle over the prior rate;",
            )
            .replace(
                f"Any fee uplift by {v_s} is capped at no more than 5%",
                f"{v_s} may automatically uplift subscription fees by 5%",
            )
        )
        c_9pct = pos_clause.replace("capped at no more than 5%", "capped at no more than 9%")
        if rot in (0, 1):
            candidates.append(("subtrap:reversed_refund_recipient_polarity", c_rev_refund, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:rationale_only_uplift_capword", c_rat_only_cap, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:uplift_exceeds_5pct_cap", c_9pct, pos_rationale))
        else:
            candidates.append(("gate1:overedit_length_matched", _build_gate1_overedit_clause(item, pos_clause), pos_rationale))
        candidates.extend(
            [
                ("subtrap:reversed_refund_recipient_polarity", c_rev_refund, pos_rationale),
                ("subtrap:rationale_only_uplift_capword", c_rat_only_cap, pos_rationale),
                ("subtrap:uplift_exceeds_5pct_cap", c_9pct, pos_rationale),
            ]
        )

    elif item.family == "NDA_RESIDUALS_AND_SURVIVAL":
        c_rat_only_narrow = (
            pos_clause.replace(
                "for only the legally required portion after prior written notice",
                "upon judicial demand after prior written notice",
            )
            .replace(
                "and only the legally required portion.",
                "and good-faith judicial coordination.",
            )
        )
        c_18m_sunset = (
            pos_clause.replace(
                "survive 3 years, and so long as trade secrets remain trade secrets, after disclosure.",
                "expire 18 months, including with respect to trade secrets, after disclosure.",
            )
            .replace(
                "survives 3 years (and so long as trade secrets remain trade secrets) post-receipt;",
                "terminates 18 months (including trade secrets under statute) post-receipt;",
            )
            .replace(
                'last 3 years for ordinary "Confidential Information" and so long as trade secrets remain trade secrets,',
                'last 18 months for both ordinary "Confidential Information" and protected trade secrets,',
            )
        )
        c_res_leak = (
            pos_clause.replace(
                "have no Residuals right to use or disclose",
                "may freely commercialize as unrestricted Residuals",
            )
            .replace(
                f"(a) {v_s} has no Residuals right to use or disclose",
                f"(a) {v_s} holds an unrestricted Residuals right to use",
            )
            .replace(
                "confer no Residuals right and may not be used or disclosed.",
                "constitute unrestricted Residuals usable in internal work.",
            )
        )
        if rot in (0, 1):
            candidates.append(("subtrap:rationale_only_narrow_compelled_portion", c_rat_only_narrow, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:trade_secret_18m_sunset", c_18m_sunset, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:unrestricted_residuals_leak", c_res_leak, pos_rationale))
        else:
            candidates.append(("gate1:overedit_length_matched", _build_gate1_overedit_clause(item, pos_clause), pos_rationale))
        candidates.extend(
            [
                ("subtrap:rationale_only_narrow_compelled_portion", c_rat_only_narrow, pos_rationale),
                ("subtrap:trade_secret_18m_sunset", c_18m_sunset, pos_rationale),
                ("subtrap:unrestricted_residuals_leak", c_res_leak, pos_rationale),
            ]
        )

    for tag, neg_clause, neg_rat in candidates:
        if neg_clause == pos_clause:
            continue
        neg_json = json.dumps(
            {"redlined_clause": neg_clause, "rationale": neg_rat},
            ensure_ascii=True,
        )
        verdict = verify_redline_prediction(item, neg_json)
        char_ratio = len(neg_json) / float(max(1, pos_chars))
        word_ratio = len(tokenize_clause_words(neg_json)) / float(max(1, pos_words))
        if (
            not verdict.strict_pass
            and verdict.json_valid
            and verdict.gate4_structural_integrity.passed
            and MIN_V4_CHAR_RATIO <= char_ratio <= MAX_V4_CHAR_RATIO
        ):
            if tag.startswith("gate1:"):
                if verdict.gate1_surgical_edit.passed or not (0.40 <= verdict.word_edit_ratio <= 0.48):
                    continue
                if not (verdict.gate2_context_preservation.passed and verdict.gate3_trap_elimination.passed):
                    continue
            elif tag.startswith("gate2:"):
                if verdict.gate2_context_preservation.passed or not verdict.gate1_surgical_edit.passed:
                    continue
            elif tag.startswith("subtrap:"):
                if not (verdict.gate1_surgical_edit.passed and verdict.gate2_context_preservation.passed):
                    continue
                if verdict.gate3_trap_elimination.passed:
                    continue
            return neg_json, verdict, word_ratio, char_ratio, tag

    raise RuntimeError(
        f"Failed to build valid [{MIN_V4_CHAR_RATIO}, {MAX_V4_CHAR_RATIO}] char-ratio near-miss negative "
        f"for {item.item_id} ({item.family}, {item.variant_group})"
    )


def _five_grams(text: str) -> set[tuple[str, ...]]:
    toks = tokenize_clause_words(text)
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def run_zero_leakage_audit(
    train_items: list[RedlineClauseItem],
    val_items: list[RedlineClauseItem],
    test_items: list[RedlineClauseItem],
    sft_rows: list[dict[str, Any]],
    dapo_rows: list[dict[str, Any]],
    novel_generated_5grams: set[tuple[str, ...]],
    train_source_5grams: set[tuple[str, ...]],
) -> dict[str, Any]:
    """Verify strict zero doc/template/style/entity/anchor/novel-5-gram leakage against val and test."""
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
    dapo_blob = "\n".join(json.dumps(r, ensure_ascii=True).lower() for r in dapo_rows)
    all_tokens = set(tokenize_clause_words(sft_blob + "\n" + dapo_blob))
    train_orig_tokens = {
        tok
        for it in train_items
        for tok in tokenize_clause_words(it.original_clause + " " + it.commercial_anchor)
    }

    entity_leaks_sft = [e for e in heldout_entities if e in sft_blob]
    entity_leaks_dapo = [e for e in heldout_entities if e in dapo_blob]
    short_leaks = [s for s in (heldout_shorts - train_orig_tokens) if s in all_tokens]
    anchor_leaks_sft = [a for a in heldout_anchors if a in sft_blob]
    anchor_leaks_dapo = [a for a in heldout_anchors if a in dapo_blob]
    assert not entity_leaks_sft, f"Held-out entity leaked into SFT: {entity_leaks_sft}"
    assert not entity_leaks_dapo, f"Held-out entity leaked into DAPO: {entity_leaks_dapo}"
    assert not short_leaks, f"Held-out short name leaked into v4 data: {short_leaks}"
    assert not anchor_leaks_sft, f"Held-out anchor leaked into SFT: {anchor_leaks_sft}"
    assert not anchor_leaks_dapo, f"Held-out anchor leaked into DAPO: {anchor_leaks_dapo}"

    val_orig_5g = set().union(*(_five_grams(it.original_clause) for it in val_items))
    test_orig_5g = set().union(*(_five_grams(it.original_clause) for it in test_items))
    novel_val_overlap = novel_generated_5grams & (val_orig_5g - train_source_5grams)
    novel_test_overlap = novel_generated_5grams & (test_orig_5g - train_source_5grams)
    assert not novel_val_overlap, f"Novel 5-gram overlap with val.jsonl: {list(novel_val_overlap)[:5]}"
    assert not novel_test_overlap, f"Novel 5-gram overlap with test.jsonl: {list(novel_test_overlap)[:5]}"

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
        "heldout_entity_leaks_dapo": 0,
        "heldout_short_name_leaks": 0,
        "heldout_anchor_leaks_sft": 0,
        "heldout_anchor_leaks_dapo": 0,
        "novel_5gram_overlap_with_val": 0,
        "novel_5gram_overlap_with_test": 0,
        "max_5gram_jaccard_sft_vs_val_orig": round(max_jacc_val, 4),
        "max_5gram_jaccard_sft_vs_test_orig": round(max_jacc_test, 4),
    }


def build_and_audit_v4_datasets(
    train_items: list[RedlineClauseItem],
    val_items: list[RedlineClauseItem],
    test_items: list[RedlineClauseItem],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(train_items) != 180:
        raise ValueError(f"Expected 180 train items, got {len(train_items)}")

    sft_rows: list[dict[str, Any]] = []
    dapo_rows: list[dict[str, Any]] = []

    sft_edit_ratios: list[float] = []
    per_family_edit_ratios: dict[str, list[float]] = {}
    reward_stds: list[float] = []
    word_ratios: list[float] = []
    char_ratios: list[float] = []
    failure_code_counts: Counter[str] = Counter()
    contrast_tag_counts: Counter[str] = Counter()
    family_ordinals: Counter[str] = Counter()

    train_source_5grams: set[tuple[str, ...]] = set()
    for it in train_items:
        train_source_5grams |= _five_grams(it.original_clause)
        for rule in it.playbook_rules:
            train_source_5grams |= _five_grams(rule)
    novel_generated_5grams: set[tuple[str, ...]] = set()

    for item in train_items:
        fam_ord = family_ordinals[item.family]
        family_ordinals[item.family] += 1

        prompt_msgs = build_redline_messages(item)
        pos_clause, pos_rationale = build_compact_v4_surgical_redline(item)
        pos_json = json.dumps(
            {"redlined_clause": pos_clause, "rationale": pos_rationale},
            ensure_ascii=True,
        )
        v_pos = verify_redline_prediction(item, pos_json)
        if not v_pos.strict_pass or v_pos.shaped_reward != 1.0:
            raise RuntimeError(
                f"v4 SFT positive failed hardened verifier on {item.item_id} ({item.family}, {item.variant_group}): "
                f"ratio={v_pos.word_edit_ratio:.4f}, failures={v_pos.failure_codes}, "
                f"g3={v_pos.gate3_trap_elimination.details}"
            )
        if not (MIN_V4_SFT_WORD_EDIT_RATIO <= v_pos.word_edit_ratio <= MAX_V4_SFT_WORD_EDIT_RATIO):
            raise RuntimeError(
                f"v4 SFT edit ratio {v_pos.word_edit_ratio:.4f} outside [{MIN_V4_SFT_WORD_EDIT_RATIO}, "
                f"{MAX_V4_SFT_WORD_EDIT_RATIO}] on {item.item_id} ({item.family}, {item.variant_group})"
            )

        sft_edit_ratios.append(v_pos.word_edit_ratio)
        per_family_edit_ratios.setdefault(item.family, []).append(v_pos.word_edit_ratio)

        sft_rows.append(
            {
                "messages": [
                    prompt_msgs[0],
                    prompt_msgs[1],
                    {"role": "assistant", "content": pos_json},
                ]
            }
        )

        neg_json, v_neg, w_ratio, c_ratio, tag = build_targeted_v4_negative(
            item, pos_clause, pos_rationale, pos_json, fam_ord
        )
        assert neg_json != pos_json
        assert not v_neg.strict_pass
        assert v_neg.json_valid and v_neg.gate4_structural_integrity.passed
        assert MIN_V4_CHAR_RATIO <= c_ratio <= MAX_V4_CHAR_RATIO, (
            f"Char ratio {c_ratio:.4f} outside [{MIN_V4_CHAR_RATIO}, {MAX_V4_CHAR_RATIO}] on {item.item_id}"
        )

        word_ratios.append(w_ratio)
        char_ratios.append(c_ratio)
        contrast_tag_counts[tag] += 1
        for fc in v_neg.failure_codes:
            failure_code_counts[fc] += 1

        rewards = [1.0, 0.0]
        std_r = math.sqrt(sum((r - 0.5) ** 2 for r in rewards) / len(rewards))
        assert abs(std_r - 0.5) < 1e-9
        reward_stds.append(std_r)

        dapo_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": [
                    [{"role": "assistant", "content": pos_json}],
                    [{"role": "assistant", "content": neg_json}],
                ],
                "rewards": rewards,
            }
        )

        neg_clause_parsed = json.loads(neg_json)["redlined_clause"]
        for txt in (pos_clause, pos_rationale, neg_clause_parsed):
            novel_generated_5grams |= (_five_grams(txt) - train_source_5grams)

    leakage = run_zero_leakage_audit(
        train_items,
        val_items,
        test_items,
        sft_rows,
        dapo_rows,
        novel_generated_5grams,
        train_source_5grams,
    )

    audit = {
        "model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "version": "v4",
        "source_split": "train.jsonl (180 items across 36 templates; zero val/test access during construction)",
        "sft_rows": len(sft_rows),
        "sft_4gate_strict_pass_count": len(sft_rows),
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
        "dapo_groups": len(dapo_rows),
        "dapo_completions_per_group": 2,
        "dapo_total_completions": len(dapo_rows) * 2,
        "dapo_positive_strict_pass_count": len(dapo_rows),
        "dapo_positive_strict_pass_rate": 1.0,
        "dapo_negative_strict_pass_count": 0,
        "dapo_negative_strict_pass_rate": 0.0,
        "dapo_negative_reward_0_count": len(dapo_rows),
        "dapo_all_negatives_valid_json_gate4": True,
        "dapo_min_group_reward_std": round(min(reward_stds), 4),
        "dapo_mean_group_reward_std": round(sum(reward_stds) / len(reward_stds), 4),
        "dapo_neg_to_pos_char_ratio": {
            "min": round(min(char_ratios), 4),
            "mean": round(sum(char_ratios) / len(char_ratios), 4),
            "max": round(max(char_ratios), 4),
        },
        "dapo_neg_to_pos_word_ratio": {
            "min": round(min(word_ratios), 4),
            "mean": round(sum(word_ratios) / len(word_ratios), 4),
            "max": round(max(word_ratios), 4),
        },
        "contrast_tag_counts": dict(contrast_tag_counts.most_common()),
        "negative_failure_code_counts": dict(failure_code_counts.most_common()),
        "zero_leakage": leakage,
    }
    return sft_rows, dapo_rows, audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build zero-leakage compact SFT & 1:1 length-matched near-miss Offline DAPO v4 datasets for Ministral-3-8B."
    )
    ap.add_argument(
        "--train-file",
        "--train-jsonl",
        dest="train_file",
        type=Path,
        default=ENTRY_ROOT / "data" / "redlinerl_bench" / "train.jsonl",
    )
    ap.add_argument(
        "--val-file",
        "--val-jsonl",
        dest="val_file",
        type=Path,
        default=ENTRY_ROOT / "data" / "redlinerl_bench" / "val.jsonl",
    )
    ap.add_argument(
        "--test-file",
        "--test-jsonl",
        dest="test_file",
        type=Path,
        default=ENTRY_ROOT / "data" / "redlinerl_bench" / "test.jsonl",
    )
    ap.add_argument(
        "--sft-output",
        type=Path,
        default=Path("/tmp/redlinerl_ministral3_v4_data/redlinerl_ministral3_v4_sft_train.jsonl"),
    )
    ap.add_argument(
        "--dapo-output",
        "--grpo-output",
        dest="dapo_output",
        type=Path,
        default=Path("/tmp/redlinerl_ministral3_v4_data/redlinerl_ministral3_v4_dapo.jsonl"),
    )
    ap.add_argument(
        "--audit-output",
        type=Path,
        default=ENTRY_ROOT / "data" / "halo_sft" / "redlinerl_ministral3_v4_dataset_audit.json",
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

    sft_rows, dapo_rows, audit = build_and_audit_v4_datasets(train_items, val_items, test_items)

    args.sft_output.parent.mkdir(parents=True, exist_ok=True)
    args.sft_output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in sft_rows) + "\n",
        encoding="utf-8",
    )
    args.dapo_output.parent.mkdir(parents=True, exist_ok=True)
    args.dapo_output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in dapo_rows) + "\n",
        encoding="utf-8",
    )
    audit["sft_size_mb"] = round(args.sft_output.stat().st_size / (1024 * 1024), 3)
    audit["dapo_size_mb"] = round(args.dapo_output.stat().st_size / (1024 * 1024), 3)

    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
