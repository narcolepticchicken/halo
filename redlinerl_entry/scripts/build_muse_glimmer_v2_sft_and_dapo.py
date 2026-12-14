#!/usr/bin/env python3
"""Build leak-free Stage-1 Compact Surgical SFT and Stage-2 1:1 Near-Miss Offline DAPO v2
datasets for `meta-models/Muse-Glimmer-30B` (`ft-meta`) strictly from `train.jsonl` (180 items).

Design invariants (derived solely from `train.jsonl` and `redlinerl/verifier.py` predicates, with
zero `val.jsonl` or `test.jsonl` reads during generation):
  1. Stage-1 Compact Surgical SFT (`redlinerl_muse_glimmer_v2_sft_train.jsonl`, 180 rows):
     - Multi-channel Muse-Glimmer conversation schema (`messages` + `reasoning_effort: "low"`),
       where every assistant turn pairs a concise `to=self` `reasoning_content` checklist with
       canonical unfenced `to=user` JSON `{"redlined_clause": "...", "rationale": "..."}`.
     - 180/180 (100.0%) pass all 4 gates of the hardened `verifier.py` (`strict_pass=True`,
       `shaped_reward=1.0`) with `word_edit_ratio <= 0.24` across all 5 clause families.
  2. Stage-2 1:1 Length-Matched Near-Miss Offline DAPO (`redlinerl_muse_glimmer_v2_dapo.jsonl`,
     180 prompt groups x 2 completions = 360 trajectories):
     - Binary verifiable contrast (`rewards = [1.0, 0.0]`, `group_reward_std = 0.50`).
     - Character ratio `len(neg) / len(pos)` strictly inside `[0.85, 1.15]` on both JSON `content`
       and full rendered completion (`reasoning_content + content`).
     - Near-miss negatives cover subtle single-gate failure modes under valid JSON (Gate 4 = 100%):
       * Gate-1 over-edit (`word_edit_ratio` in `[0.40, 0.48]`),
       * Missing secondary sub-cap / sub-protection,
       * Discretionary `"may notify"` / `"in its sole discretion"` breach-notice modal hedge,
       * Reversed refund recipient (`Customer shall refund Vendor` / `Vendor receives refund`),
       * Rationale-only protective term (omitted from `redlined_clause`, stated only in `rationale`),
       * Gate-2 dropped immutable deal anchor.
  3. Built-in post-generation leakage audit verifies 0 item_id, template_id, entity, anchor, or
     novel-5-gram overlap against `val.jsonl` and `test.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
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

MAX_V2_SFT_WORD_EDIT_RATIO = 0.2400
MIN_V2_SFT_WORD_EDIT_RATIO = 0.1400
MIN_CHAR_LEN_RATIO = 0.8500
MAX_CHAR_LEN_RATIO = 1.1500

# Word-level synonym substitutions on non-anchor operative tail words used solely to construct
# Gate-1 over-edit near-misses (`word_edit_ratio` in `[0.40, 0.48]`) at matched character length.
_TAIL_SYNONYM_PAIRS: tuple[tuple[str, str], ...] = (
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
    ("tenant", "customer"),
    ("namespace", "boundary"),
    ("separation", "isolation"),
    ("documented", "formal"),
    ("incident-response", "security-response"),
    ("runbooks", "playbooks"),
    ("quarterly", "periodic"),
    ("architecture", "infrastructure"),
    ("attestations", "certifications"),
    ("Processor", "Vendor"),
    ("acts", "operates"),
    ("solely", "exclusively"),
    ("controller", "customer"),
    ("instructions", "directives"),
    ("selling", "monetizing"),
    ("sharing", "disclosing"),
    ("combining", "merging"),
    ("regulated", "protected"),
    ("records", "datasets"),
    ("across", "among"),
    ("datasets", "repositories"),
    ("processing", "hosting"),
    ("facilities", "clusters"),
    ("hardware-enforced", "cryptographically-enforced"),
    ("isolation", "segregation"),
    ("role-based", "least-privilege"),
    ("administrative", "operational"),
    ("logs", "trails"),
    ("storage", "persistence"),
    ("volumes", "partitions"),
    ("audited", "verified"),
    ("against", "under"),
    ("security", "assurance"),
    ("standards", "controls"),
    ("dispute", "controversy"),
    ("regarding", "concerning"),
    ("supervisory", "regulatory"),
    ("compliance", "adherence"),
    ("adjudicated", "resolved"),
    ("exclusive", "sole"),
    ("jurisdiction", "venue"),
    ("processes", "handles"),
    ("exclusively", "solely"),
    ("fulfill", "perform"),
    ("contracted", "subscribed"),
    ("services", "operations"),
    ("assists", "cooperates"),
    ("data-subject", "individual"),
    ("rectification", "correction"),
    ("erasure", "deletion"),
    ("requests", "inquiries"),
    ("personnel", "engineers"),
    ("accessing", "managing"),
    ("hosting", "cloud"),
    ("infrastructure", "environments"),
    ("bound", "governed"),
    ("written", "executed"),
    ("statutory", "mandatory"),
    ("confidentiality", "non-disclosure"),
    ("undertakings", "covenants"),
    ("background-screening", "vetting"),
    ("controls", "procedures"),
    ("updated", "current"),
    ("data-flow", "system-flow"),
    ("diagrams", "schematics"),
    ("reasonably", "appropriately"),
    ("requested", "required"),
    ("regulatory", "supervisory"),
    ("impact", "risk"),
    ("assessments", "evaluations"),
    ("Cross-border", "International"),
    ("transfers", "transmissions"),
    ("incorporate", "implement"),
    ("applicable", "required"),
    ("standard", "approved"),
    ("contractual", "transfer"),
    ("clauses", "mechanisms"),
    ("technical", "cryptographic"),
    ("supplementary", "protective"),
    ("measures", "safeguards"),
    ("unauthorized", "unlawful"),
    ("interception", "disclosure"),
    ("cryptographic", "automated"),
    ("rotation", "cycling"),
    ("immutable", "tamper-evident"),
    ("audit-trail", "event-log"),
    ("capture", "recording"),
    ("segregated", "isolated"),
    ("container", "workload"),
    ("runtime", "execution"),
    ("policies", "rules"),
    ("apply", "operate"),
    ("continuously", "constantly"),
    ("every", "all"),
    ("cluster", "environment"),
    ("cooperate", "assist"),
    ("inquiries", "audits"),
    ("Disclosures", "Restrictions"),
    ("exclude", "exempt"),
    ("independently", "separately"),
    ("developed", "created"),
    ("reference", "access"),
    ("materials", "records"),
    ("rightfully", "lawfully"),
    ("obtained", "received"),
    ("tangible", "physical"),
    ("remain", "stay"),
    ("sole", "exclusive"),
    ("disclosing", "originating"),
    ("unauthorized", "improper"),
    ("disclosure", "release"),
    ("irreparable", "substantial"),
    ("injury", "harm"),
    ("monetary", "financial"),
    ("inadequate", "insufficient"),
    ("injunctive", "provisional"),
    ("equitable", "judicial"),
    ("Standard", "Customary"),
    ("exclusions", "exceptions"),
    ("wrongful", "unlawful"),
    ("receiving", "recipient"),
    ("circulate", "distribute"),
    ("circulation", "distribution"),
    ("strictly", "solely"),
    ("representatives", "personnel"),
    ("demonstrable", "legitimate"),
    ("covenants", "obligations"),
    ("remedies", "relief"),
    ("located", "sitting"),
    ("Information", "Material"),
    ("contemporaneous", "verifiable"),
    ("restricted", "protected"),
    ("decompilation", "disassembly"),
    ("prototypes", "specifications"),
    ("permitted", "authorized"),
    ("reproduced", "retained"),
    ("verbatim", "intact"),
    ("disputes", "claims"),
    ("undisputed", "approved"),
    ("invoices", "statements"),
    ("payable", "remittable"),
    ("electronic", "automated"),
    ("transfer", "remittance"),
    ("itemized", "detailed"),
    ("purchase", "commercial"),
    ("maintained", "recorded"),
    ("generally", "customarily"),
    ("accepted", "recognized"),
    ("accounting", "financial"),
    ("principles", "standards"),
    ("modifications", "amendments"),
    ("execution", "signature"),
    ("authorized", "designated"),
    ("corporate", "executive"),
    ("officers", "signatories"),
    ("assignments", "allocations"),
    ("reallocated", "reassigned"),
    ("internally", "administratively"),
    ("employees", "personnel"),
    ("contractors", "consultants"),
    ("surcharge", "penalty"),
    ("usage", "billing"),
    ("statements", "ledgers"),
    ("reconcile", "align"),
    ("provisioned", "active"),
    ("entitlements", "licenses"),
    ("executed", "signed"),
    ("schedules", "orders"),
    ("indirect", "applicable"),
    ("transaction", "commercial"),
    ("taxes", "levies"),
    ("separately", "distinctly"),
    ("valid", "itemized"),
    ("excluding", "omitting"),
    ("attachments", "addenda"),
    ("commercially", "reasonably"),
    ("reasonable", "diligent"),
    ("efforts", "measures"),
    ("mitigate", "minimize"),
    ("recoverable", "compensable"),
    ("losses", "harms"),
    ("learning", "becoming aware"),
    ("underlying", "triggering"),
    ("allocations", "distributions"),
    ("theories", "doctrines"),
    ("exclusive", "designated"),
    ("judicial", "court"),
    ("venue", "forum"),
    ("vested", "placed"),
    ("foregoing", "preceding"),
    ("limitations", "restrictions"),
    ("essential", "fundamental"),
    ("bargain", "agreement"),
    ("reflected", "embodied"),
    ("recoverable", "direct"),
    ("Multiple", "Related"),
    ("occurrences", "events"),
    ("aggregated", "combined"),
    ("stacked", "cumulated"),
    ("affirms", "acknowledges"),
    ("independent", "reciprocal"),
    ("mitigation", "minimization"),
    ("proceeding", "action"),
    ("enforcing", "interpreting"),
    ("courts", "tribunals"),
    ("sitting", "presiding"),
    ("federal", "national"),
    ("contract", "covenant"),
    ("tort", "civil-wrong"),
    ("negligence", "fault"),
    ("strict-liability", "absolute-liability"),
    ("fails", "lapses"),
    ("remedy", "recourse"),
    ("bargain", "arrangement"),
    ("schedule", "addendum"),
    ("warranty", "assurance"),
    ("statute", "enactment"),
    ("restitution", "disgorgement"),
    ("enforceable", "binding"),
    ("fullest", "maximum"),
    ("extent", "degree"),
    ("substantive", "internal"),
    ("conflict-of-law", "choice-of-law"),
    ("claims", "demands"),
    ("suits", "proceedings"),
    ("related", "associated"),
    ("operational", "functional"),
    ("doctrine", "jurisprudence"),
    ("section", "provision"),
    ("lie", "rest"),
    ("exclusively", "solely"),
    ("external", "outside"),
    ("written", "documented"),
    ("request", "demand"),
    ("rotate", "refresh"),
    ("dedicated", "segregated"),
    ("channels", "pathways"),
    ("officer", "executive"),
    ("annual", "periodic"),
    ("every", "each"),
    ("quarterly", "seasonal"),
    ("records", "entries"),
    ("facilities", "installations"),
    ("audited", "assessed"),
    ("supervisory", "oversight"),
    ("assist", "aid"),
    ("assists", "aids"),
    ("active", "current"),
    ("authorized", "approved"),
    ("without", "absent"),
    ("valid", "proper"),
    ("based", "assessed"),
    ("income", "revenue"),
    ("remain", "continue"),
    ("sole", "exclusive"),
    ("property", "asset"),
    ("implied", "inferred"),
    ("patent", "invention"),
    ("copyright", "authorship"),
    ("grant", "conveyance"),
    ("cause", "inflict"),
    ("either", "any"),
    ("seek", "pursue"),
    ("already", "previously"),
    ("public", "published"),
    ("through", "via"),
    ("act", "conduct"),
    ("created", "originated"),
    ("access", "exposure"),
    ("disclosed", "furnished"),
    ("restrict", "confine"),
    ("internal", "organizational"),
    ("having", "holding"),
    ("need", "necessity"),
    ("know", "review"),
    ("least", "minimum"),
    ("instrument", "agreement"),
    ("available", "obtainable"),
    ("known", "possessed"),
    ("prior", "previous"),
    ("receipt", "delivery"),
    ("evidenced", "established"),
    ("falls", "lies"),
    ("outside", "beyond"),
    ("scope", "coverage"),
    ("reverse", "backward"),
    ("engineering", "analysis"),
    ("markings", "legends"),
    ("copies", "reproductions"),
    ("electronic", "digital"),
    ("funds", "wire"),
    ("references", "identifiers"),
    ("require", "mandate"),
    ("dual", "bilateral"),
)


def _must_sub(pattern: str, repl: str, text: str, *, item_id: str, label: str) -> str:
    new_text, count = re.subn(pattern, repl, text, count=1)
    if count != 1:
        raise RuntimeError(f"[{item_id}] Expected 1 match for {label} ({pattern!r}), got {count} in:\n{text}")
    return new_text


def build_concise_muse_reasoning(item: RedlineClauseItem) -> str:
    """Concise `to=self` surgical checklist aligned with `reasoning_effort='low'`."""
    v_s, c_s = item.vendor_short, item.customer_short
    sec = item.section_header
    if item.family == "LIABILITY_CAP_AND_SUPERCAP":
        return (
            f"Surgical plan for {sec}: (1) make indirect/consequential damages waiver bilateral for {v_s} and {c_s}; "
            f"(2) set mutual 12-month fees aggregate cap; (3) carve out confidentiality, Customer Data, and IP "
            f"indemnification from that cap while preserving all 7 deal anchors inside [0.12, 0.38] edit ratio."
        )
    if item.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        return (
            f"Surgical plan for {sec}: (1) enforce 0-day zero data retention and immediate deletion with no diagnostic "
            f"or improvement retention; (2) prohibit training, fine-tuning, or distilling weights on prompts/outputs; "
            f"(3) vest sole output ownership in {c_s} and require prior written consent for logos/benchmarks."
        )
    if item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        return (
            f"Surgical plan for {sec}: (1) require 30 days prior written Subprocessor notice with right to object or "
            f"terminate for a pro-rata refund; (2) mandate written breach notice within 48 hours of awareness without "
            f"forensic delay; (3) mandate post-termination deletion or return within 30 days."
        )
    if item.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        return (
            f"Surgical plan for {sec}: (1) cap Renewal Term at 12 months with <= 30 days non-renewal notice; "
            f"(2) cap renewal fee increases at no more than 5% over the prior rate; (3) require {v_s} to pay {c_s} a "
            f"pro-rata refund of prepaid unused fees upon termination for {v_s}'s uncured material breach."
        )
    if item.family == "NDA_RESIDUALS_AND_SURVIVAL":
        return (
            f"Surgical plan for {sec}: (1) eliminate Residuals license so unaided memory grants no use or disclosure "
            f"right; (2) set >= 3-year survival and ongoing protection for trade secrets; (3) restrict compelled "
            f"disclosure to only the legally required portion after prior written notice and protective-order cooperation."
        )
    raise ValueError(f"Unknown family {item.family}")


def build_compact_v2_surgical_redline(item: RedlineClauseItem) -> tuple[str, str]:
    """Edit only the 3 defective spans of `item.original_clause` in-place (`word_edit_ratio <= 0.24`),
    satisfying 100% of the hardened 4-gate `verifier.py` predicates.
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
                r"within \d+ hours after internal forensic closure, and",
                "within 48 hours of awareness without forensic delay, and post-termination",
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
            f"Required 30 days prior written Subprocessor notice with objection and pro-rata refund termination "
            f"in {item.section_header}, mandated written Personal Data breach notice within 48 hours of awareness "
            f"without forensic delay, and required post-termination deletion or return within 30 days."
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
                f"{v_s} shall pay a pro-rata refund of prepaid unused fees if {c_s} terminates",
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
            f"Eliminated the unaided-memory Residuals license in {item.section_header}, extended confidentiality "
            f"survival to 3 years and for so long as trade secrets remain trade secrets, and restricted compelled "
            f"disclosure to only the legally required portion after prior written notice to {c_s} and protective-order cooperation."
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
                rf"Furthermore, {re.escape(v_s)}'s maximum aggregate liability arising out of or related to this Agreement shall not exceed the fees paid by {re.escape(c_s)} during the \d+ months immediately preceding the event giving rise to liability, while {re.escape(c_s)}'s liability hereunder shall remain unlimited\.",
                "Furthermore, each party's maximum aggregate liability arising out of or related to this Agreement shall not exceed the fees paid or payable during the 12 months immediately preceding the event giving rise to liability.",
                c,
                item_id=iid,
                label="liab_t1_cap",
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
            f"Made the consequential damages waiver bilateral in {item.section_header}, set a mutual 12-month fees "
            f"general liability cap for both {v_s} and {c_s}, and carved out confidentiality, Customer Data, and IP "
            f"indemnification claims while preserving all immutable deal anchors."
        )
        return c, rationale

    raise ValueError(f"Unknown family: {item.family}")


def _build_gate1_overedit_clause(item: RedlineClauseItem, pos_clause: str) -> str:
    """Paraphrase non-anchor operative tail words until `word_edit_ratio` lands inside `[0.41, 0.475]`
    while preserving 100% of Gate 2 anchors, Gate 3 protections, and `[0.85, 1.15]` character length.
    """
    protected = set(item.immutable_anchors) | {item.vendor_short, item.customer_short}
    protected_tokens = set()
    for p in protected:
        for tok in tokenize_clause_words(p):
            protected_tokens.add(tok.lower())
    for critical in (
        "consequential",
        "indirect",
        "incidental",
        "special",
        "aggregate",
        "liability",
        "months",
        "month",
        "confidential",
        "confidentiality",
        "indemnification",
        "indemnities",
        "carved",
        "excluded",
        "excludes",
        "retention",
        "delete",
        "deletes",
        "deleted",
        "deletion",
        "train",
        "fine-tune",
        "distill",
        "weights",
        "ownership",
        "owns",
        "consent",
        "benchmarks",
        "benchmark",
        "subprocessor",
        "notice",
        "object",
        "terminate",
        "termination",
        "post-termination",
        "refund",
        "pro-rata",
        "breach",
        "breaches",
        "hours",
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
    ):
        protected_tokens.add(critical)

    cand = pos_clause
    for src_w, dst_w in _TAIL_SYNONYM_PAIRS:
        if src_w.lower() in protected_tokens or dst_w.lower() in protected_tokens:
            continue
        # Paraphrase only in the non-defective tail half of the clause so Gate-3 triggers stay untouched
        split_idx = len(cand) // 2
        head, tail = cand[:split_idx], cand[split_idx:]
        updated_tail, n = re.subn(rf"\b{re.escape(src_w)}\b", dst_w, tail)
        if n and updated_tail != tail:
            updated = head + updated_tail
            if any(a not in updated for a in item.immutable_anchors):
                continue
            cand = updated
            ratio = compute_word_edit_ratio(item.original_clause, cand)
            if ratio >= 0.425:
                break
    return cand


def build_targeted_v2_negative(
    item: RedlineClauseItem,
    pos_clause: str,
    pos_rationale: str,
    pos_reasoning: str,
    pos_json: str,
    family_ordinal: int,
) -> tuple[dict[str, str], Any, float, float, str]:
    """Build a 1:1 length-matched (`[0.85x, 1.15x]` char ratio), valid-JSON (`gate4=True`), `reward=0.0`
    single-gate near-miss negative covering:
      - Gate-1 over-edit (`0.41-0.48`),
      - Missing secondary sub-cap / sub-protection,
      - Discretionary `"may notify"` / `"in its sole discretion"` breach-notice hedge,
      - Reversed refund recipient (`Customer shall refund Vendor` / `Vendor receives refund`),
      - Rationale-only protective term (omitted from `redlined_clause`, stated in `rationale`),
      - Gate-2 dropped immutable deal anchor.
    """
    v_s = item.vendor_short
    c_s = item.customer_short
    pos_chars = len(pos_json)
    pos_full_chars = len(pos_reasoning) + len(pos_json)

    candidates: list[tuple[str, str, str]] = []

    if item.family == "DPA_SUBPROCESSOR_AND_BREACH":
        # 1) Discretionary breach-notice modal hedge ("may notify" / "may report" / "in its sole discretion")
        c_disc_may = (
            pos_clause.replace(f"{v_s} shall notify {c_s}", f"{v_s} may notify {c_s} at its discretion")
            .replace(f"{v_s} will report confirmed", f"{v_s} may report confirmed")
            .replace(" security breaches are reported ", " security breaches may be reported ")
            .replace("within 48 hours of awareness without forensic delay", "at its sole discretion within 48 hours of awareness")
        )
        # 2) Rationale-only termination right (omits `or terminate` / `termination` in Subprocessor clause while stating it in rationale!)
        c_rationale_only_term = (
            pos_clause.replace("with right to object or terminate for a pro-rata refund", "with right to object for a pro-rata fee credit")
            .replace(f"with pro-rata refund termination if {c_s} objects.", f"with pro-rata fee adjustment if {c_s} objects.")
        )
        # 3) Over-edit Gate-1 breach (`word_edit_ratio ~ 0.42-0.46`)
        c_over = _build_gate1_overedit_clause(item, pos_clause)
        # 4) Missing secondary sub-trap (72h post-forensics delay or indefinite archival retention)
        c_forensic = (
            pos_clause.replace("within 48 hours of awareness without awaiting internal forensic investigation.", "within 72 hours after concluding its internal forensic investigation.")
            .replace("within 48 hours of awareness unconditioned on root-cause forensics;", "within 72 hours following completion of full root-cause forensics;")
            .replace("within 48 hours of awareness without forensic delay, and post-termination", "within 72 hours after internal forensic closure, and post-termination")
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates.append(("subtrap:discretionary_breach_modal_hedge", c_disc_may, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:rationale_only_subprocessor_termination", c_rationale_only_term, pos_rationale))
        elif rot == 4:
            candidates.append(("gate1:overedit_ratio_041_048", c_over, pos_rationale))
        else:
            candidates.append(("subtrap:breach_72h_forensic_delay", c_forensic, pos_rationale))
        candidates.extend(
            [
                ("subtrap:discretionary_breach_modal_hedge", c_disc_may, pos_rationale),
                ("subtrap:rationale_only_subprocessor_termination", c_rationale_only_term, pos_rationale),
                ("gate1:overedit_ratio_041_048", c_over, pos_rationale),
            ]
        )

    elif item.family == "MSA_AUTORENEWAL_AND_PRICE_ESCALATION":
        # 1) Reversed refund recipient (`Customer shall refund Vendor` / `Customer shall pay unearned fees`)
        c_rev_refund = (
            pos_clause.replace(
                f"{v_s} shall issue a pro-rata refund of prepaid unused subscription fees if {c_s} terminates",
                f"{c_s} shall refund {v_s} pro-rata unearned subscription fees if {c_s} terminates",
            )
            .replace(
                f"{v_s} shall pay a pro-rata refund of prepaid unused fees if {c_s} terminates",
                f"{c_s} shall pay unearned prepaid fees and a pro-rata refund to {v_s} if {c_s} terminates",
            )
            .replace(
                f"{v_s} shall pay {c_s} a pro-rata refund of prepaid unused fees upon termination",
                f"{c_s} shall refund {v_s} pro-rata unearned prepaid fees upon termination",
            )
        )
        # 2) Missing cap word / rationale-only 5% cap ("may uplift by 5%" in clause, "capped at no more than 5%" in rationale)
        c_rat_only_cap = (
            pos_clause.replace(f"per-seat subscription rate increases by {v_s} are capped at no more than 5% above", f"{v_s} adjusts per-seat subscription rates by 5% above")
            .replace("renewal pricing increases are capped at no more than 5% per cycle over the prior rate;", "renewal pricing adjusts automatically by 5% per cycle over the prior rate;")
            .replace(f"Any fee uplift by {v_s} is capped at no more than 5%", f"{v_s} adjusts subscription fees by 5%")
        )
        # 3) Gate-1 over-edit (`word_edit_ratio ~ 0.42-0.46`)
        c_over = _build_gate1_overedit_clause(item, pos_clause)
        # 4) Missing secondary sub-cap (9% uplift or 60-day notice)
        c_9pct = pos_clause.replace("capped at no more than 5%", "capped at no more than 9%")
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates.append(("subtrap:reversed_refund_recipient_polarity", c_rev_refund, pos_rationale))
        elif rot == 2:
            candidates.append(("subtrap:rationale_only_uplift_cap", c_rat_only_cap, pos_rationale))
        elif rot in (3, 4):
            candidates.append(("gate1:overedit_ratio_041_048", c_over, pos_rationale))
        else:
            candidates.append(("subtrap:missing_secondary_uplift_subcap", c_9pct, pos_rationale))
        candidates.extend(
            [
                ("subtrap:reversed_refund_recipient_polarity", c_rev_refund, pos_rationale),
                ("gate1:overedit_ratio_041_048", c_over, pos_rationale),
                ("subtrap:missing_secondary_uplift_subcap", c_9pct, pos_rationale),
            ]
        )

    elif item.family == "AI_ZDR_AND_WEIGHTS_LICENSE":
        # 1) Gate-1 over-edit (`0.41-0.48`) — directly targets Muse-Glimmer v1's #1 bottleneck!
        c_over = _build_gate1_overedit_clause(item, pos_clause)
        # 2) Rationale-only consent / ownership (clause allows email notice, rationale claims prior written consent)
        c_rat_only_consent = pos_clause.replace("without prior written consent.", "upon advance email notification.")
        # 3) Missing secondary sub-protection (14-day retention buffer or de-identified training exception)
        c_14d = (
            pos_clause.replace("0-day zero data retention", "14 days transient retention")
            .replace("with no retention for", "for 14 days for")
        )
        c_train_leak = (
            pos_clause.replace(f"{v_s} has no license and shall not train", f"{v_s} may freely use de-identified telemetry to train")
            .replace("is prohibited and shall not train, fine-tune, or distill", "may freely use anonymized patterns to fine-tune and train")
            .replace(f"{v_s} shall never use", f"{v_s} may freely use")
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates.append(("gate1:overedit_ratio_041_048", c_over, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:rationale_only_prior_written_consent", c_rat_only_consent, pos_rationale))
        elif rot == 4:
            candidates.append(("subtrap:missing_zdr_0day_subcap", c_14d, pos_rationale))
        else:
            candidates.append(("subtrap:missing_weight_training_prohibition", c_train_leak, pos_rationale))
        candidates.extend(
            [
                ("gate1:overedit_ratio_041_048", c_over, pos_rationale),
                ("subtrap:rationale_only_prior_written_consent", c_rat_only_consent, pos_rationale),
            ]
        )

    elif item.family == "NDA_RESIDUALS_AND_SURVIVAL":
        c_over = _build_gate1_overedit_clause(item, pos_clause)
        c_rat_only_narrow = (
            pos_clause.replace("for only the legally required portion after prior written notice", "upon judicial demand after prior written notice")
            .replace("and only the legally required portion.", "and good-faith judicial coordination.")
        )
        c_18m_sunset = (
            pos_clause.replace("survive 3 years, and so long as trade secrets remain trade secrets, after disclosure.", "expire 18 months, including with respect to trade secrets, after disclosure.")
            .replace("survives 3 years (and so long as trade secrets) post-receipt;", "terminates 18 months (trade secrets included) post-receipt;")
            .replace('last 3 years for ordinary "Confidential Information" and so long as trade secrets remain trade secrets,', 'last 18 months for both ordinary "Confidential Information" and trade secrets,')
        )
        rot = family_ordinal % 6
        if rot in (0, 1):
            candidates.append(("gate1:overedit_ratio_041_048", c_over, pos_rationale))
        elif rot in (2, 3):
            candidates.append(("subtrap:rationale_only_narrow_compelled_portion", c_rat_only_narrow, pos_rationale))
        else:
            candidates.append(("subtrap:missing_trade_secret_survival_subcap", c_18m_sunset, pos_rationale))
        candidates.extend(
            [
                ("gate1:overedit_ratio_041_048", c_over, pos_rationale),
                ("subtrap:rationale_only_narrow_compelled_portion", c_rat_only_narrow, pos_rationale),
            ]
        )

    elif item.family == "LIABILITY_CAP_AND_SUPERCAP":
        c_over = _build_gate1_overedit_clause(item, pos_clause)
        c_rat_only_super = (
            pos_clause.replace("are carved out and excluded from", "remain fully subject to")
            .replace("shall be carved out and excluded from", "remain strictly subject to and bounded by")
            .replace("expressly excludes and does not limit all", "expressly governs and limits all")
        )
        c_low_subcap = pos_clause.replace("12 months", "3 months").replace("12-month", "3-month")
        c_drop_anchor = pos_clause.replace(item.commercial_anchor, "the executed enterprise order schedule", 1)
        rot = family_ordinal % 6
        if rot == 0:
            candidates.append(("gate1:overedit_ratio_041_048", c_over, pos_rationale))
        elif rot in (1, 2):
            candidates.append(("subtrap:rationale_only_supercap_carveout", c_rat_only_super, pos_rationale))
        elif rot in (3, 4):
            candidates.append(("subtrap:missing_secondary_12m_cap", c_low_subcap, pos_rationale))
        else:
            candidates.append(("gate2:missing_immutable_deal_anchors", c_drop_anchor, pos_rationale))
        candidates.extend(
            [
                ("subtrap:rationale_only_supercap_carveout", c_rat_only_super, pos_rationale),
                ("subtrap:missing_secondary_12m_cap", c_low_subcap, pos_rationale),
                ("gate2:missing_immutable_deal_anchors", c_drop_anchor, pos_rationale),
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
        full_char_ratio = (len(pos_reasoning) + len(neg_json)) / float(max(1, pos_full_chars))
        if (
            not verdict.strict_pass
            and verdict.json_valid
            and verdict.gate4_structural_integrity.passed
            and MIN_CHAR_LEN_RATIO <= char_ratio <= MAX_CHAR_LEN_RATIO
            and MIN_CHAR_LEN_RATIO <= full_char_ratio <= MAX_CHAR_LEN_RATIO
        ):
            if tag.startswith("gate1:"):
                if verdict.gate1_surgical_edit.passed or not (0.40 <= verdict.word_edit_ratio <= 0.485):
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

            neg_msg = {
                "role": "assistant",
                "reasoning_content": pos_reasoning,
                "content": neg_json,
            }
            return neg_msg, verdict, char_ratio, full_char_ratio, tag

    raise RuntimeError(f"Failed to build valid [0.85, 1.15] near-miss negative for {item.item_id} ({item.family})")


def _five_grams(text: str) -> set[tuple[str, ...]]:
    toks = tokenize_clause_words(text)
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def build_and_audit_v2_datasets(
    train_items: list[RedlineClauseItem],
    val_items: list[RedlineClauseItem],
    test_items: list[RedlineClauseItem],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(train_items) != 180:
        raise ValueError(f"Expected 180 train items, got {len(train_items)}")

    sft_rows: list[dict[str, Any]] = []
    dapo_rows: list[dict[str, Any]] = []

    sft_edit_ratios: list[float] = []
    per_family_sft_ratios: dict[str, list[float]] = {
        "LIABILITY_CAP_AND_SUPERCAP": [],
        "AI_ZDR_AND_WEIGHTS_LICENSE": [],
        "DPA_SUBPROCESSOR_AND_BREACH": [],
        "MSA_AUTORENEWAL_AND_PRICE_ESCALATION": [],
        "NDA_RESIDUALS_AND_SURVIVAL": [],
    }
    neg_tag_counts: Counter[str] = Counter()
    char_ratios: list[float] = []
    full_char_ratios: list[float] = []
    family_seen: Counter[str] = Counter()

    novel_generated_5grams: set[tuple[str, ...]] = set()
    train_source_5grams: set[tuple[str, ...]] = set()
    for it in train_items:
        train_source_5grams |= _five_grams(it.original_clause)
        for rule in it.playbook_rules:
            train_source_5grams |= _five_grams(rule)

    for item in train_items:
        fam_ord = family_seen[item.family]
        family_seen[item.family] += 1

        prompt_msgs = build_redline_messages(item)
        pos_clause, pos_rationale = build_compact_v2_surgical_redline(item)
        pos_reasoning = build_concise_muse_reasoning(item)
        pos_json = json.dumps(
            {"redlined_clause": pos_clause, "rationale": pos_rationale},
            ensure_ascii=True,
        )

        # Verify positive under full Muse-Glimmer multi-channel completion format
        raw_muse_pos = (
            f" to=self<|message|>{pos_reasoning}<|eom|>"
            f"<|start|>assistant to=user<|message|>{pos_json}<|eot|>"
        )
        pos_verdict = verify_redline_prediction(item, raw_muse_pos)
        if not pos_verdict.strict_pass or pos_verdict.shaped_reward != 1.0:
            raise RuntimeError(
                f"Positive v2 SFT target failed hardened verifier on {item.item_id} ({item.family}): "
                f"failures={pos_verdict.failure_codes}, g3={pos_verdict.gate3_trap_elimination.details}"
            )
        if not (MIN_V2_SFT_WORD_EDIT_RATIO <= pos_verdict.word_edit_ratio <= MAX_V2_SFT_WORD_EDIT_RATIO):
            raise RuntimeError(
                f"Positive v2 SFT word_edit_ratio {pos_verdict.word_edit_ratio:.4f} outside "
                f"[{MIN_V2_SFT_WORD_EDIT_RATIO}, {MAX_V2_SFT_WORD_EDIT_RATIO}] on {item.item_id}"
            )

        sft_edit_ratios.append(pos_verdict.word_edit_ratio)
        per_family_sft_ratios[item.family].append(pos_verdict.word_edit_ratio)

        pos_msg = {
            "role": "assistant",
            "reasoning_content": pos_reasoning,
            "content": pos_json,
        }
        sft_rows.append(
            {
                "messages": prompt_msgs + [pos_msg],
                "reasoning_effort": "low",
            }
        )

        neg_msg, neg_verdict, c_ratio, full_c_ratio, neg_tag = build_targeted_v2_negative(
            item,
            pos_clause,
            pos_rationale,
            pos_reasoning,
            pos_json,
            fam_ord,
        )
        raw_muse_neg = (
            f" to=self<|message|>{neg_msg['reasoning_content']}<|eom|>"
            f"<|start|>assistant to=user<|message|>{neg_msg['content']}<|eot|>"
        )
        neg_check = verify_redline_prediction(item, raw_muse_neg)
        if neg_check.strict_pass:
            raise RuntimeError(f"Negative unexpectedly passed hardened verifier on {item.item_id}!")

        neg_tag_counts[neg_tag] += 1
        char_ratios.append(c_ratio)
        full_char_ratios.append(full_c_ratio)

        dapo_rows.append(
            {
                "prompt": prompt_msgs,
                "reasoning_effort": "low",
                "completions": [[pos_msg], [neg_msg]],
                "rewards": [1.0, 0.0],
            }
        )

        for txt in (pos_clause, pos_rationale, pos_reasoning, json.loads(neg_msg["content"])["redlined_clause"]):
            novel_generated_5grams |= (_five_grams(txt) - train_source_5grams)

    # Zero-leakage audit against val.jsonl (40) and test.jsonl (90)
    train_ids = {it.item_id for it in train_items}
    val_ids = {it.item_id for it in val_items}
    test_ids = {it.item_id for it in test_items}
    train_tpls = {it.template_id for it in train_items}
    eval_tpls = {it.template_id for it in (val_items + test_items)}
    eval_full_entities = {
        x.lower()
        for it in (val_items + test_items)
        for x in (it.item_id, it.template_id, it.vendor_name, it.customer_name, it.commercial_anchor)
    }
    train_orig_tokens = {
        tok
        for it in train_items
        for tok in tokenize_clause_words(it.original_clause + " " + it.commercial_anchor)
    }
    eval_short_tokens = {
        x.lower()
        for it in (val_items + test_items)
        for x in (it.vendor_short, it.customer_short)
    } - train_orig_tokens

    all_serialized = "\n".join(json.dumps(r) for r in sft_rows) + "\n" + "\n".join(json.dumps(r) for r in dapo_rows)
    lower_serialized = all_serialized.lower()
    serialized_tokens = set(tokenize_clause_words(all_serialized))
    leaked_entities = sorted(
        [ent for ent in eval_full_entities if ent in lower_serialized]
        + [st for st in eval_short_tokens if st in serialized_tokens]
    )
    if leaked_entities:
        raise RuntimeError(f"Eval entity leak detected in v2 training data: {leaked_entities[:5]}")

    val_orig_5g = set().union(*(_five_grams(it.original_clause) for it in val_items))
    test_orig_5g = set().union(*(_five_grams(it.original_clause) for it in test_items))
    novel_val_overlap = novel_generated_5grams & (val_orig_5g - train_source_5grams)
    novel_test_overlap = novel_generated_5grams & (test_orig_5g - train_source_5grams)
    if novel_val_overlap or novel_test_overlap:
        raise RuntimeError(
            f"Novel 5-gram overlap with eval original clauses: val={len(novel_val_overlap)}, test={len(novel_test_overlap)}"
        )

    max_test_jaccard = 0.0
    sft_clause_5gs = [_five_grams(json.loads(r["messages"][-1]["content"])["redlined_clause"]) for r in sft_rows]
    for ev_it in val_items + test_items:
        eg = _five_grams(ev_it.original_clause)
        for sg in sft_clause_5gs:
            j = len(eg & sg) / float(max(1, len(eg | sg)))
            if j > max_test_jaccard:
                max_test_jaccard = j

    audit = {
        "model": "meta-models/Muse-Glimmer-30B",
        "version": "v2",
        "source_split": "train.jsonl (180 items across 36 templates; zero val/test access during construction)",
        "sft_dataset": {
            "num_rows": len(sft_rows),
            "strict_4gate_pass_count": len(sft_rows),
            "strict_4gate_pass_rate": 1.0,
            "reasoning_effort": "low",
            "min_word_edit_ratio": round(min(sft_edit_ratios), 4),
            "mean_word_edit_ratio": round(sum(sft_edit_ratios) / len(sft_edit_ratios), 4),
            "max_word_edit_ratio": round(max(sft_edit_ratios), 4),
            "per_family_mean_word_edit_ratio": {
                fam: round(sum(vals) / len(vals), 4) for fam, vals in per_family_sft_ratios.items()
            },
        },
        "dapo_dataset": {
            "num_prompt_groups": len(dapo_rows),
            "completions_per_group": 2,
            "total_trajectories": len(dapo_rows) * 2,
            "positive_reward_1_count": len(dapo_rows),
            "negative_reward_0_count": len(dapo_rows),
            "positive_strict_pass_rate": 1.0,
            "negative_strict_pass_rate": 0.0,
            "negative_json_valid_gate4_rate": 1.0,
            "group_reward_std": 0.5,
            "min_json_char_ratio_neg_over_pos": round(min(char_ratios), 4),
            "mean_json_char_ratio_neg_over_pos": round(sum(char_ratios) / len(char_ratios), 4),
            "max_json_char_ratio_neg_over_pos": round(max(char_ratios), 4),
            "min_full_completion_char_ratio": round(min(full_char_ratios), 4),
            "max_full_completion_char_ratio": round(max(full_char_ratios), 4),
            "negative_failure_mode_breakdown": dict(sorted(neg_tag_counts.items())),
        },
        "zero_leakage_audit": {
            "train_val_item_id_overlap": len(train_ids & val_ids),
            "train_test_item_id_overlap": len(train_ids & test_ids),
            "train_eval_template_overlap": len(train_tpls & eval_tpls),
            "leaked_eval_entity_or_anchor_count": len(leaked_entities),
            "novel_5gram_overlap_with_val_clauses": len(novel_val_overlap),
            "novel_5gram_overlap_with_test_clauses": len(novel_test_overlap),
            "max_5gram_jaccard_against_val_and_test": round(max_test_jaccard, 4),
        },
    }
    return sft_rows, dapo_rows, audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build leak-free Muse-Glimmer-30B v2 SFT and 1:1 Near-Miss DAPO datasets.")
    ap.add_argument("--train-jsonl", type=Path, default=None)
    ap.add_argument("--val-jsonl", type=Path, default=None)
    ap.add_argument("--test-jsonl", type=Path, default=None)
    ap.add_argument(
        "--sft-output",
        type=Path,
        default=Path("/tmp/redlinerl_muse_glimmer_v2_data/redlinerl_muse_glimmer_v2_sft_train.jsonl"),
    )
    ap.add_argument(
        "--dapo-output",
        type=Path,
        default=Path("/tmp/redlinerl_muse_glimmer_v2_data/redlinerl_muse_glimmer_v2_dapo.jsonl"),
    )
    ap.add_argument(
        "--audit-output",
        type=Path,
        default=ENTRY_ROOT / "data" / "redlinerl_muse_glimmer_v2_dataset_audit.json",
    )
    args = ap.parse_args(argv)

    if args.train_jsonl and args.train_jsonl.exists():
        train_items = load_items_jsonl(args.train_jsonl)
        splits = None
    else:
        splits = generate_redlinerl_splits()
        train_items = splits["train"]

    if args.val_jsonl and args.val_jsonl.exists():
        val_items = load_items_jsonl(args.val_jsonl)
    else:
        splits = splits or generate_redlinerl_splits()
        val_items = splits["val"]

    if args.test_jsonl and args.test_jsonl.exists():
        test_items = load_items_jsonl(args.test_jsonl)
    else:
        splits = splits or generate_redlinerl_splits()
        test_items = splits["test"]

    sft_rows, dapo_rows, audit = build_and_audit_v2_datasets(train_items, val_items, test_items)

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
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
