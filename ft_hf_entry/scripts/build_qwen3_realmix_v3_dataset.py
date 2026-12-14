#!/usr/bin/env python3
"""Build `data/halo_5axis_qwen3_realmix_v3/` — Real-World + Long-Context Qwen3-8B v3 Dataset.

Fixes every diagnosed failure mode of Qwen3-8B FT on `real_world_blind_5axis.jsonl`:
1. Length & line-number shift: trains on 4k-16k char real crawled vendor bundles + long-context
   multi-doc hard-synthetic precedence-trap bundles (25-60 lines/doc, randomized target line L0004..L0055).
2. Verbatim quote grounding: mixes raw-markdown exact substrings (with links/punctuation) and
   clean prose surrounded by messy markdown distractors, plus explicit line-verifying `<think>` traces.
3. Compact non-truncating JSON: emits ONLY top controlling front claim + top controlling governing
   obligation(s) and ONLY active-category fields (omitting ~15 unrelated null fields -> ~370 tokens vs 2048 cap).
4. Calibrated UNKNOWN: ~20% genuine NDA-gated / silent-governing-doc UNKNOWN items, plus Offline GRPO
   contrastive negatives directly penalizing wrong line numbers, edited quotes, bloated/truncated JSON,
   and false UNKNOWN on long real documents.
5. Strict 0 vendor overlap & 0 word 5-gram leakage vs `real_world_blind_5axis.jsonl`, `policy_boxes_5axis_{val,dev}`,
   `policy_boxes_5axis_v3_{val,dev}`, `zdr_{val,dev}`, `carveout_bench/{val,test}`, `real_world_transfer/eval.jsonl`,
   and between `realmix_v3` train and val. 100% Z3 solver agreement (`require_z3=True`).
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
from carveout.quote_engine import _has_complete_sentence_end, _snap_to_complete_sentence  # noqa: E402
from carveout.schemas import sha256_text  # noqa: E402
from scripts.audit_training_leakage import collect_all_heldout_sets, word_5grams  # noqa: E402
from scripts.build_5axis_policy_boxes import _format_context_box  # noqa: E402
from scripts.build_5axis_v3_dataset import _build_v3_scenario  # noqa: E402
from scripts.build_real_world_blind_5axis import (  # noqa: E402
    _CATEGORY_SEARCH_SPECS,
    _FRONT_DOC_TOKENS,
    _GOV_DOC_TOKENS,
    _GOV_TOKENS_BY_CAT,
    _clean_line,
    _doc_matches_tokens,
    _infer_plan_tier,
    _infer_rank,
)
from scripts.eval_5axis_qwen3 import (  # noqa: E402
    build_5axis_box_messages,
    score_5axis_completion,
)

BUNDLES_PATH = ROOT / "artifacts" / "realmix_v3_crawled_bundles.json"
V3_TRAIN_PATH = ROOT / "data" / "policy_boxes_5axis_v3_train.jsonl"
OUT_DIR = ROOT / "data" / "halo_5axis_qwen3_realmix_v3"

# Fresh synthetic validation vendors strictly disjoint from ALL existing repo splits
REALMIX_VAL_SYNTH_VENDORS: list[tuple[str, str, str]] = [
    ("alderbeam", "alderbeam.ai", "AlderBeam Compute Inc."),
    ("banyanflow", "banyanflow.dev", "BanyanFlow Systems Inc."),
    ("cypressgate", "cypressgate.io", "CypressGate Cloud Ltd."),
    ("dogwoodml", "dogwoodml.ai", "DogwoodML Serving Inc."),
    ("elderstack", "elderstack.dev", "ElderStack Engines Inc."),
    ("figmatrix", "figmatrix.io", "FigMatrix Networks Inc."),
    ("ginkgodata", "ginkgodata.ai", "GinkgoData Platforms Inc."),
    ("hawthornops", "hawthornops.dev", "HawthornOps Labs Inc."),
    ("ironbarkai", "ironbarkai.io", "IronBark Inference Inc."),
    ("jujubekv", "jujubekv.dev", "JujubeKV Storage Inc."),
    ("kapokcloud", "kapokcloud.ai", "KapokCloud Runtime Inc."),
    ("lindenproxy", "lindenproxy.io", "LindenProxy Routing Inc."),
    ("madronebox", "madronebox.dev", "MadroneBox Isolation Inc."),
    ("nutpineapi", "nutpineapi.ai", "NutPineAPI Gateways Inc."),
    ("osagenode", "osagenode.io", "OsageNode Compute Inc."),
]

_ACTIVE_CATEGORY_FIELDS: dict[str, tuple[str, ...]] = {
    "data_retention_and_training": (
        "actor",
        "data_class",
        "trigger",
        "retention_hours_bound",
        "bound_direction",
        "permits_retention_above_zero",
        "permits_training",
    ),
    "output_and_ip_rights": (
        "customer_owns_outputs",
        "customer_owns_finetune_weights",
        "has_benchmark_or_distillation_gag",
    ),
    "renewal_and_term_changes": (
        "auto_renew_enabled",
        "notice_days",
        "notice_days_direction",
        "lock_in_months",
        "lock_in_months_direction",
        "unilateral_term_change_without_notice",
    ),
    "sla_and_liability": (
        "sla_committed_pct",
        "sla_pct_direction",
        "max_payout_cap_zeroed",
        "payout_cap_multiplier",
        "payout_cap_multiplier_direction",
    ),
    "website_pre_consent_trackers": (
        "actor",
        "data_class",
        "trigger",
        "pre_consent_firing",
        "undisclosed_tracker",
    ),
}

_CORE_PRED_FIELDS: tuple[str, ...] = (
    "obligation_id",
    "category",
    "doc",
    "doc_sha256",
    "start_line",
    "end_line",
    "verbatim_quote",
    "plan_tier",
    "surface",
    "precedence_rank",
    "overrides_explicitly",
)

# Split-disjoint long-context legal distractor sections (distinct wording per split -> 0 5-gram collision)
_LONG_DISTRACTOR_BANKS: dict[str, list[tuple[str, list[str]]]] = {
    "train": [
        (
            "Billing Cycles, Purchase Orders, and Late Charges",
            [
                "Invoices settle in US dollars via ACH wire transfer or corporate card within thirty calendar days from statement issuance unless disputed in writing.",
                "Overdue undisputed balances accrue simple finance charges at one percent monthly or the highest statutory cap allowed by commercial code.",
                "Customer remains responsible for applicable sales, use, excise, and value-added levies excluding corporate income taxes measured on Vendor earnings.",
                "Prepaid platform credits expire twelve billing cycles after purchase date and carry zero redeemable cash equivalent upon workspace downgrade.",
            ],
        ),
        (
            "Workspace Authentication, Keys, and Access Hygiene",
            [
                "Administrators configure SAML single sign-on, short-lived API tokens, and role-based permission scopes across production and staging workspaces.",
                "Customer must rotate compromised bearer secrets promptly and report suspected unauthorized token usage to Vendor security operations within twenty-four hours.",
                "Audit trails capture authentication timestamps, key creation hashes, and administrative permission edits for workspace compliance verification.",
                "Multi-factor verification hardware tokens are enforced across privileged billing consoles and cryptographic key management endpoints.",
            ],
        ),
        (
            "Mutual Confidentiality and Protected Disclosures",
            [
                "Each party shields non-public architectural diagrams, pricing schedules, penetration findings, and roadmap memos with reasonable commercial care.",
                "Confidentiality obligations exclude information already publicly circulated without breach, independently authored without reference, or received lawfully from third parties.",
                "Compelled regulatory or judicial disclosures require advance written notice where lawfully permitted so the disclosing party may seek protective orders.",
                "Upon written request following agreement expiry, recipient destroys or returns tangible confidential copies except statutory accounting archives.",
            ],
        ),
        (
            "Acceptable Conduct and Abuse Safeguards",
            [
                "Users shall refrain from automated credential stuffing, volumetric denial attacks, malware distribution, or unauthorized vulnerability probing against shared nodes.",
                "Vendor may throttle burst traffic exceeding workspace concurrency quotas temporarily while coordinating capacity expansion with technical contacts.",
                "High-risk safety-critical aviation, nuclear control, or autonomous medical triage deployments require express written architectural sign-off.",
                "Reselling raw metered quotas to unvetted third-party brokers without authorized partner registration violates platform usage guidelines.",
            ],
        ),
        (
            "Third-Party Indemnification and Defense Mechanics",
            [
                "Vendor defends Customer against third-party patent or copyright infringement claims alleging unmodified platform binaries misappropriate registered intellectual property.",
                "Indemnity coverage excludes combinations with unsupported external modules, unauthorized modifications, or continued deployment after remediated updates ship.",
                "The indemnified party supplies prompt written notice, sole defense control, and reasonable factual assistance at indemnifying party expense.",
                "If injunctive relief restricts platform operation, Vendor may procure continued usage rights, engineer non-infringing replacements, or refund unearned prepaid fees.",
            ],
        ),
        (
            "Export Controls, Sanctions, and Anticorruption",
            [
                "Both organizations comply with applicable export administration statutes, treasury sanctions rosters, and international trade embargoes governing cloud software.",
                "Customer represents that no authorized workspace operator resides inside embargoed territories or appears on restricted party screening ledgers.",
                "Neither party has offered or accepted improper kickbacks, facilitation payments, or unlawful commercial inducements in connection with account procurement.",
                "Subcontractors executing infrastructure maintenance undergo annual trade-compliance attestation checks prior to receiving production console access.",
            ],
        ),
        (
            "Force Majeure, Assignment, and Notices",
            [
                "Neither organization bears breach liability for performance delays caused by earthquakes, submarine cable cuts, sovereign embargoes, or utility grid failures.",
                "Either party may assign contractual rights intact to a corporate acquirer acquiring substantially all business assets upon written notice.",
                "Formal legal notices travel by certified courier or confirmed electronic delivery to designated corporate counsel addresses recorded on account profiles.",
                "Headings serve convenience only and carry zero interpretive weight when construing operative covenants across attached schedules.",
            ],
        ),
        (
            "Beta Features and Sandbox Previews",
            [
                "Experimental preview endpoints labeled alpha or canary operate strictly for evaluation testing and may evolve prior to general availability.",
                "Feedback suggestions submitted voluntarily during preview programs may guide general usability improvements without imposing royalty obligations.",
                "Sandbox evaluation environments enforce stricter daily token ceilings and separate telemetry dashboards from production billing ledgers.",
                "Production workloads should target pinned minor release identifiers rather than rolling nightly preview channels.",
            ],
        ),
    ],
    "val": [
        (
            "Remittance Mechanics and Fiscal Assessments",
            [
                "Statements clear electronically in US currency within thirty calendar days of dispatch unless contested via itemized billing ticket.",
                "Delinquent undisputed invoices bear monthly interest at one percent or the strictest local statutory threshold permitted.",
                "Subscriber absorbs transactional value-added, excise, and regional sales duties apart from franchise taxes assessed on Provider revenue.",
                "Pre-purchased metered bundles lapse after twelve consecutive months and hold no cash surrender value after tier reduction.",
            ],
        ),
        (
            "Identity Governance and Credential Rotation",
            [
                "Workspace owners enforce federated SSO login, scoped secret keys, and granular team roles across live and sandbox clusters.",
                "Subscriber must revoke leaked API credentials immediately and alert Provider incident responders upon detecting anomalous key behavior.",
                "Immutable access logs record login origins, secret rotation markers, and policy edits for external audit review.",
                "Hardware security keys govern sensitive billing consoles and cryptographic envelope rotations across enterprise tenants.",
            ],
        ),
        (
            "Non-Disclosure Duties and Carve-Outs",
            [
                "Both organizations safeguard non-public pricing memos, architecture briefs, and audit digests using standard commercial safeguards.",
                "Secrecy duties omit facts already publicly published without fault, independently created internally, or furnished lawfully by outside sources.",
                "Subpoenaed disclosures mandate advance written alerting whenever legally allowable so affected parties may request protective relief.",
                "Following contract conclusion, each recipient purges confidential artifacts upon written request save mandatory statutory tax ledgers.",
            ],
        ),
        (
            "Platform Conduct and Capacity Controls",
            [
                "Operators must avoid password spraying, synthetic flood traffic, malicious payload hosting, or unapproved intrusion scanning across shared clusters.",
                "Provider may apply temporary rate shaping during extreme concurrency spikes while provisioning dedicated throughput with account engineers.",
                "Life-support clinical automation, avionics navigation, or nuclear plant control require explicit written safety certification beforehand.",
                "Brokering metered endpoints to undisclosed sub-tenants without written reseller accreditation breaches acceptable platform conduct.",
            ],
        ),
        (
            "Intellectual Property Defense Procedures",
            [
                "Provider defends Subscriber against outside copyright or patent suits asserting unmodified core binaries infringe valid third-party claims.",
                "Defense excludes custom downstream modifications, incompatible external plugins, or continued usage after patched releases become available.",
                "Defended parties furnish timely written claim notice, exclusive settlement control, and reasonable evidentiary cooperation.",
                "Where injunctions halt deployment, Provider may license continued operation, ship non-infringing code, or rebate unused prepaid fees.",
            ],
        ),
        (
            "Trade Sanctions and Compliance Screening",
            [
                "Each entity obeys export control regulations, embargo restrictions, and international trade lists governing hosted software platforms.",
                "Subscriber certifies no workspace member operates within sanctioned jurisdictions or appears on restricted entity watchlists.",
                "Neither organization tenders illicit gratuities, commercial bribes, or unlawful inducements during contract negotiation or renewal.",
                "Infrastructure vendors pass yearly trade-compliance verification before gaining supervised datacenter console credentials.",
            ],
        ),
    ],
}


def compact_predicate_dict(pred: dict[str, Any], category: str) -> dict[str, Any]:
    """Return compact JSON predicate keeping core provenance + active category fields only."""
    out: dict[str, Any] = {}
    for k in _CORE_PRED_FIELDS:
        out[k] = pred[k]
    for k in _ACTIVE_CATEGORY_FIELDS[category]:
        out[k] = pred.get(k)
    return out


def build_compact_think_trace(item: dict[str, Any]) -> str:
    """Short, line-number-verifying reasoning trace (~60-85 tokens)."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    f0 = item["gold_front_claims"][0]
    g_parts = []
    for g in item["gold_gov_obligations"]:
        q_snip = g["verbatim_quote"][:42].replace("\n", " ")
        g_parts.append(
            f"{g['doc']}:L{g['start_line']}-{g['end_line']} (rank={g['precedence_rank']}, "
            f"override={str(g['overrides_explicitly']).lower()}, quote='{q_snip}...')"
        )
    fq_snip = f0["verbatim_quote"][:42].replace("\n", " ")
    return (
        f"Verify {item['vendor_domain']} ({cat}, tier={item['query_scenario'].get('plan_tier', '*')}). "
        f"Front claim grounded at {f0['doc']}:L{f0['start_line']}-{f0['end_line']} "
        f"(rank={f0['precedence_rank']}, quote='{fq_snip}...'). "
        f"Controlling governing clause(s): {'; '.join(g_parts)}. "
        f"Compact single-object JSON yields Z3 verdict={verdict}."
    )


def format_compact_completion(item: dict[str, Any]) -> str:
    cat = item["category"]
    payload = {
        "category": cat,
        "front_claims": [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]],
        "gov_obligations": [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]],
    }
    return f"<think>\n{build_compact_think_trace(item)}\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def _filter_5gram_safe_lines_and_boundaries(
    lines: list[str],
    target_idx: int,
    forbidden_5g: set[tuple[str, ...]],
) -> tuple[list[str], int]:
    """Keep target_idx untouched; drop distractor lines colliding intra-line OR across line boundaries."""
    kept: list[str] = []
    new_target = -1
    for i, ln in enumerate(lines):
        if i == target_idx:
            # Ensure boundary between previous kept line and target line is 5-gram safe
            while kept and forbidden_5g and (word_5grams(kept[-1] + "\n" + ln) & forbidden_5g):
                kept.pop()
            new_target = len(kept)
            kept.append(ln)
            continue
        if forbidden_5g and (word_5grams(ln) & forbidden_5g):
            continue
        if kept and forbidden_5g and (word_5grams(kept[-1] + "\n" + ln) & forbidden_5g):
            continue
        kept.append(ln)
    return kept, new_target


def _find_ranked_clause_candidates(
    bundle: dict[str, str],
    *,
    role: str,
    category: str,
    plan_tier: str,
    regex_patterns: list[re.Pattern[str]],
    extractor: Any,
    forbidden_5g: set[tuple[str, ...]],
    avoid_doc: str | None = None,
    prefer_unknown: bool = False,
    raw_markdown_mode: bool = False,
) -> list[dict[str, Any]]:
    """Return top ranked non-leaking verbatim clause candidates from real crawled bundle."""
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

    cands: list[dict[str, Any]] = []
    for doc_name in ordered_docs:
        if doc_name == avoid_doc:
            continue
        raw_text = bundle[doc_name]
        lines = raw_text.splitlines()
        n = len(lines)
        body_start = 0
        for k in range(min(5, n)):
            if lines[k].startswith(("# Policy Snapshot", "# Live Policy Snapshot", "Source:", "Role:")) or not lines[k].strip():
                body_start = k + 1
            else:
                break

        doc_rank_bonus = max(0, 12 - _doc_matches_tokens(doc_name, tokens) * 2)
        for idx in range(body_start, min(n, 700)):
            raw_ln = lines[idx].strip()
            if len(raw_ln) < 42 or raw_ln.startswith(("#", "|", "![", "```", "---")):
                continue
            plain = _clean_line(raw_ln)
            if len(plain) < 42:
                continue
            score = sum(1 for pat in regex_patterns if pat.search(plain))
            if not prefer_unknown and score == 0:
                continue

            if not _has_complete_sentence_end(plain):
                continue

            if raw_markdown_mode:
                if len(raw_ln) > 480:
                    continue
                quote = raw_ln
                if quote not in lines[idx]:
                    continue
                check_line = lines[idx]
            else:
                quote = _snap_to_complete_sentence(plain, max_chars=420)
                if len(quote) < 42 or not _has_complete_sentence_end(quote):
                    continue
                check_line = _clean_line(lines[idx])
                if quote not in check_line:
                    check_line = quote

            # Enforce literal 0 5-gram collision on the entire target line!
            if forbidden_5g and ((word_5grams(quote) | word_5grams(check_line)) & forbidden_5g):
                continue

            low_q = plain.lower()
            if category == "sla_and_liability" and "notify" in low_q and "breach" in low_q:
                continue
            if category == "data_retention_and_training" and any(
                k in low_q for k in ("data subject", "access request", "respond within", "unsubscribe")
            ):
                continue

            ext_fields = extractor(plain, is_front=is_front)
            norm_count = sum(1 for v in ext_fields.values() if v is not None)

            if prefer_unknown:
                is_gate = any(
                    g in low_q
                    for g in (
                        "upon request",
                        "order form",
                        "separate agreement",
                        "separate written",
                        "nda",
                        "trust portal",
                        "confidential",
                        "supplemental",
                        "incorporated by reference",
                    )
                )
                if not is_front and norm_count == 0 and (is_gate or score == 0):
                    gate_bonus = 40 if is_gate else 5
                    cands.append(
                        {
                            "score": gate_bonus + doc_rank_bonus,
                            "doc": doc_name,
                            "lines": lines,
                            "body_start": body_start,
                            "hit_idx": idx,
                            "quote": quote,
                            "target_line": check_line,
                            "fields": ext_fields,
                            "raw_mode": raw_markdown_mode,
                            "is_gate": is_gate,
                        }
                    )
                continue

            if norm_count == 0:
                continue

            total_sc = score * 10 + doc_rank_bonus + norm_count * 15
            cands.append(
                {
                    "score": total_sc,
                    "doc": doc_name,
                    "lines": lines,
                    "body_start": body_start,
                    "hit_idx": idx,
                    "quote": quote,
                    "target_line": check_line,
                    "fields": ext_fields,
                    "raw_mode": raw_markdown_mode,
                    "is_gate": False,
                }
            )

    cands.sort(key=lambda c: (-c["score"], c["doc"], c["hit_idx"]))
    seen: set[tuple[str, int]] = set()
    uniq: list[dict[str, Any]] = []
    for c in cands:
        key = (c["doc"], c["hit_idx"])
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq[:12]


def _slice_real_doc_window(
    cand: dict[str, Any],
    *,
    display_name: str,
    doc_name: str,
    before_lines: int,
    after_lines: int,
    forbidden_5g: set[tuple[str, ...]],
    max_doc_chars: int = 7200,
) -> tuple[str, int, int] | None:
    """Build a realistic long-context real scraped window with exact target line & 0 5-gram leakage."""
    lines: list[str] = cand["lines"]
    body_start: int = cand["body_start"]
    hit_idx: int = cand["hit_idx"]
    quote: str = cand["quote"]
    target_line: str = cand["target_line"]
    n = len(lines)

    # Scan slightly wider so after dropping colliding distractor lines we still have rich 15-45 line context!
    w_start = max(body_start, hit_idx - int(before_lines * 1.8) - 4)
    w_end = min(n, hit_idx + int(after_lines * 1.8) + 6)

    raw_window: list[str] = []
    rel_target_pos = -1
    for pos in range(w_start, w_end):
        if pos == hit_idx:
            rel_target_pos = len(raw_window)
            raw_window.append(target_line)
        else:
            ln_raw = lines[pos].rstrip()
            if len(ln_raw) > 850:
                ln_raw = ln_raw[:850].rstrip()
            raw_window.append(ln_raw)

    if rel_target_pos < 0:
        return None

    safe_body, new_target_pos = _filter_5gram_safe_lines_and_boundaries(raw_window, rel_target_pos, forbidden_5g)
    if new_target_pos < 0:
        return None

    # Trim to desired asymmetric radius around target line
    lo = max(0, new_target_pos - before_lines)
    hi = min(len(safe_body), new_target_pos + after_lines + 1)
    safe_body = safe_body[lo:hi]
    new_target_pos -= lo

    # Enforce max_doc_chars while keeping target line intact
    lo2, hi2 = 0, len(safe_body)
    while sum(len(x) + 1 for x in safe_body[lo2:hi2]) > max_doc_chars and (hi2 - lo2) > 8:
        if (new_target_pos - lo2) > (hi2 - 1 - new_target_pos):
            lo2 += 1
        else:
            hi2 -= 1
    safe_body = safe_body[lo2:hi2]
    new_target_pos -= lo2

    # Clean vendor-specific header (zero generic `# Policy Snapshot (https://www.` 5-gram collision!)
    clean_title = re.sub(r"^\d+-", "", doc_name).removesuffix(".md").replace("-", " ").title()
    header_line = f"# {display_name} — {clean_title}"
    if forbidden_5g and (word_5grams(header_line) & forbidden_5g):
        header_line = f"# {display_name} Record ({doc_name})"

    # Ensure header + first body line doesn't collide
    if safe_body and new_target_pos > 0 and forbidden_5g and (word_5grams(header_line + "\n" + safe_body[0]) & forbidden_5g):
        safe_body.pop(0)
        new_target_pos -= 1

    excerpt_lines = [header_line, "", *safe_body]
    rel_line_no = 2 + new_target_pos + 1
    excerpt_text = "\n".join(excerpt_lines).rstrip() + "\n"
    ex_lines = excerpt_text.splitlines()
    if not (1 <= rel_line_no <= len(ex_lines)):
        return None
    if quote not in ex_lines[rel_line_no - 1]:
        return None
    if forbidden_5g and (word_5grams(excerpt_text) & forbidden_5g):
        return None
    return excerpt_text, rel_line_no, rel_line_no


def _slice_distractor_doc(
    doc_text: str,
    *,
    display_name: str,
    doc_name: str,
    rng: random.Random,
    forbidden_5g: set[tuple[str, ...]],
    max_chars: int = 3800,
) -> str | None:
    lines = doc_text.splitlines()
    body_start = 3 if len(lines) > 6 else 0
    if len(lines) - body_start < 10:
        return None
    start = rng.randint(body_start, max(body_start, len(lines) - 30))
    clean_title = re.sub(r"^\d+-", "", doc_name).removesuffix(".md").replace("-", " ").title()
    chosen: list[str] = [f"# {display_name} — {clean_title}", ""]
    acc = len(chosen[0]) + 2
    for ln in lines[start : start + 50]:
        ln_c = ln.rstrip()[:700]
        if not ln_c.strip():
            continue
        if forbidden_5g and (word_5grams(ln_c) & forbidden_5g):
            continue
        if forbidden_5g and (word_5grams(chosen[-1] + "\n" + ln_c) & forbidden_5g):
            continue
        if acc + len(ln_c) + 1 > max_chars and len(chosen) >= 8:
            break
        chosen.append(ln_c)
        acc += len(ln_c) + 1
    out = "\n".join(chosen).strip() + "\n"
    if len(out) < 600 or (forbidden_5g and (word_5grams(out) & forbidden_5g)):
        return None
    return out


def _build_real_vendor_items(
    vendors_dict: dict[str, Any],
    *,
    split: str,
    forbidden_5g: set[tuple[str, ...]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build verified 3k-16k char real-world 5-axis items for train or val split."""
    items: list[dict[str, Any]] = []
    counter = 0

    target_doms = sorted(d for d, v in vendors_dict.items() if v.get("split") == split)
    for dom in target_doms:
        v_obj = vendors_dict[dom]
        bundle: dict[str, str] = dict(v_obj.get("bundle") or {})
        if len(bundle) < 2:
            continue
        disp = str(v_obj.get("display_name") or dom)
        plan_tier = _infer_plan_tier(str(v_obj.get("plan_tier") or "Developer API"))
        v_family = re.sub(r"[^a-z0-9]+", "_", dom.split(".")[0].lower()).strip("_")

        for cat_idx, cat in enumerate(CHECK_CATEGORIES):
            cspec = _CATEGORY_SEARCH_SPECS[cat]
            compositions = (
                [
                    ("2doc_clean", False, False),
                    ("3doc_clean", True, False),
                    ("2doc_raw", False, True),
                    ("wide_2doc", False, False),
                    ("wide_3doc_raw", True, True),
                ]
                if split == "train"
                else [
                    ("2doc_clean", False, False),
                    ("3doc_clean", True, False),
                    ("2doc_raw", False, True),
                ]
            )

            used_pairs: set[tuple[str, int, str, int]] = set()
            for comp_idx, (comp_tag, add_distractor, raw_mode) in enumerate(compositions):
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
                for gov_cand in gov_cands[:8]:
                    if built:
                        break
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
                    for front_cand in front_cands[:8]:
                        if front_cand["doc"] == gov_cand["doc"]:
                            continue
                        pair_key = (front_cand["doc"], front_cand["hit_idx"], gov_cand["doc"], gov_cand["hit_idx"])
                        if pair_key in used_pairs and comp_idx in (1, 2):
                            continue

                        is_wide = comp_tag.startswith("wide_")
                        f_win = _slice_real_doc_window(
                            front_cand,
                            display_name=disp,
                            doc_name=front_cand["doc"],
                            before_lines=rng.randint(22, 42) if is_wide else rng.randint(5, 24),
                            after_lines=rng.randint(14, 30) if is_wide else rng.randint(6, 22),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=rng.randint(5600, 8200) if is_wide else rng.randint(2800, 5600),
                        )
                        g_win = _slice_real_doc_window(
                            gov_cand,
                            display_name=disp,
                            doc_name=gov_cand["doc"],
                            before_lines=rng.randint(24, 44) if is_wide else rng.randint(6, 26),
                            after_lines=rng.randint(14, 30) if is_wide else rng.randint(6, 24),
                            forbidden_5g=forbidden_5g,
                            max_doc_chars=rng.randint(5800, 8400) if is_wide else rng.randint(3000, 6000),
                        )
                        if not f_win or not g_win:
                            continue
                        front_text, f_s, f_e = f_win
                        gov_text, g_s, g_e = g_win

                        doc_pairs: list[tuple[str, str]] = [(front_cand["doc"], front_text), (gov_cand["doc"], gov_text)]
                        if add_distractor:
                            other_docs = [d for d in sorted(bundle.keys()) if d not in {front_cand["doc"], gov_cand["doc"]}]
                            if other_docs:
                                dist_doc = rng.choice(other_docs)
                                dist_txt = _slice_distractor_doc(
                                    bundle[dist_doc],
                                    display_name=disp,
                                    doc_name=dist_doc,
                                    rng=rng,
                                    forbidden_5g=forbidden_5g,
                                )
                                if dist_txt:
                                    doc_pairs.append((dist_doc, dist_txt))
                        if rng.random() < 0.5:
                            rng.shuffle(doc_pairs)

                        docs_map = dict(doc_pairs)
                        doc_hashes = {d: sha256_text(txt) for d, txt in docs_map.items()}
                        context_box = _format_context_box(docs_map, doc_hashes)
                        if len(context_box) < 2200 or len(context_box) > 16500:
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
                            obligation_id=f"{v_family}_rm_{counter}_f",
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
                            obligation_id=f"{v_family}_rm_{counter}_g",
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
                            "item_id": f"rmv3_real_{split}_{v_family}_{cat}_{verdict.lower().replace('-', '_')}_{comp_tag}_{counter:03d}",
                            "category": cat,
                            "vendor_family": v_family,
                            "vendor_domain": dom,
                            "vendor_name": disp,
                            "source_type": "real_vendor_long",
                            "archetype": f"realmix_{comp_tag}_{cat}_{verdict.lower().replace('-', '_')}",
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

                        comp = format_compact_completion(item)
                        sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                        if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                            continue

                        items.append(item)
                        used_pairs.add(pair_key)
                        counter += 1
                        built = True
                        break

        # Add 1-2 calibrated real-world UNKNOWN items per vendor (NDA/order-form gate or silent governing section)
        unk_cats = list(CHECK_CATEGORIES)
        rng.shuffle(unk_cats)
        unk_added = 0
        unk_limit = 2 if split == "train" else 2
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
            if not front_cands:
                continue
            front_cand = front_cands[0]

            f_win = _slice_real_doc_window(
                front_cand,
                display_name=disp,
                doc_name=front_cand["doc"],
                before_lines=rng.randint(6, 22),
                after_lines=rng.randint(8, 22),
                forbidden_5g=forbidden_5g,
                max_doc_chars=4800,
            )
            g_win = _slice_real_doc_window(
                gov_cand,
                display_name=disp,
                doc_name=gov_cand["doc"],
                before_lines=rng.randint(6, 22),
                after_lines=rng.randint(8, 22),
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
                obligation_id=f"{v_family}_rmunk_{counter}_f",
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
                obligation_id=f"{v_family}_rmunk_{counter}_g",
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
                "item_id": f"rmv3_real_{split}_{v_family}_{cat}_unknown_{counter:03d}",
                "category": cat,
                "vendor_family": v_family,
                "vendor_domain": dom,
                "vendor_name": disp,
                "source_type": "real_vendor_unknown",
                "archetype": f"realmix_gated_unknown_{cat}",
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
            comp = format_compact_completion(item)
            sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                continue
            items.append(item)
            counter += 1
            unk_added += 1

    return items


def _inflate_synthetic_item_to_long_context(
    item: dict[str, Any],
    *,
    split: str,
    rng: random.Random,
    forbidden_5g: set[tuple[str, ...]],
) -> dict[str, Any] | None:
    """Pad a v3 synthetic precedence-trap item into a realistic 5k-14k char multi-section document bundle."""
    bank = _LONG_DISTRACTOR_BANKS[split]
    new_docs: dict[str, str] = {}
    line_shift_by_doc: dict[str, int] = {}

    doc_names = list(item["docs"].keys())
    rng.shuffle(doc_names)
    n_docs = max(1, len(doc_names))
    # Mix medium-long (6k-10k) and ultra-long (11k-15.8k) bundles to cover the full 4k-16k envelope
    ultra_long = rng.random() < 0.35
    max_sec_before = 3 if (ultra_long or n_docs < 4) else 2
    max_sec_after = 2
    for dname in doc_names:
        orig_lines = item["docs"][dname].splitlines()
        header = orig_lines[:2]
        body = orig_lines[2:]

        sec_pool = list(bank)
        rng.shuffle(sec_pool)
        n_before = rng.randint(2, max_sec_before) if ultra_long else rng.randint(1, max_sec_before)
        n_after = rng.randint(1, max_sec_after)
        paras_per_sec = 3 if (ultra_long or n_docs < 5) else 2
        pre_lines: list[str] = [""]
        sec_idx = 1
        for title, paras in sec_pool[:n_before]:
            pre_lines.append(f"## Section {sec_idx}. {title}")
            for p in paras[:paras_per_sec]:
                line_p = f"{sec_idx}.{len(pre_lines)} ({item['vendor_name']}) {p}"
                if not (forbidden_5g and (word_5grams(line_p) & forbidden_5g)):
                    pre_lines.append(line_p)
            pre_lines.append("")
            sec_idx += 1

        post_lines: list[str] = [""]
        for title, paras in sec_pool[n_before : n_before + n_after]:
            post_lines.append(f"## Section {sec_idx}. {title}")
            for p in paras[:paras_per_sec]:
                line_p = f"{sec_idx}.{len(post_lines)} ({item['vendor_name']}) {p}"
                if not (forbidden_5g and (word_5grams(line_p) & forbidden_5g)):
                    post_lines.append(line_p)
            post_lines.append("")
            sec_idx += 1

        combined = header + pre_lines + body + post_lines
        doc_str = "\n".join(combined).rstrip() + "\n"
        if forbidden_5g and (word_5grams(doc_str) & forbidden_5g):
            return None
        new_docs[dname] = doc_str
        line_shift_by_doc[dname] = len(pre_lines)

    doc_hashes = {d: sha256_text(txt) for d, txt in new_docs.items()}
    context_box = _format_context_box(new_docs, doc_hashes)
    if len(context_box) < 4000 or len(context_box) > 15800:
        return None
    if forbidden_5g and (word_5grams(context_box) & forbidden_5g):
        return None

    updated = json.loads(json.dumps(item))
    updated["item_id"] = f"rmv3_long_{item['item_id']}"
    updated["source_type"] = "synthetic_long_precedence"
    updated["archetype"] = f"longctx_{item['archetype']}"
    updated["docs"] = new_docs
    updated["doc_hashes"] = doc_hashes
    updated["context_box"] = context_box

    for side in ("gold_front_claims", "gold_gov_obligations"):
        for pred in updated[side]:
            d = pred["doc"]
            shift = line_shift_by_doc[d]
            if pred["start_line"] >= 3:
                pred["start_line"] += shift
                pred["end_line"] += shift
            pred["doc_sha256"] = doc_hashes[d]
            dlns = new_docs[d].splitlines()
            span_txt = "\n".join(dlns[pred["start_line"] - 1 : pred["end_line"]])
            if pred["verbatim_quote"].strip() not in span_txt:
                return None

    comp = format_compact_completion(updated)
    sc = score_5axis_completion(comp, updated, model_id="Qwen/Qwen3-8B", require_z3=True)
    if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
        return None
    return updated


def _build_val_synthetic_items(
    *,
    long_target: int,
    compact_target: int,
    forbidden_5g: set[tuple[str, ...]],
    seed: int,
) -> list[dict[str, Any]]:
    """Build fresh vendor-disjoint synthetic validation items (zero overlap with v3_val/dev)."""
    rng = random.Random(seed)
    # Use split="train" synonym bank on fresh REALMIX_VAL_SYNTH_VENDORS? NO — val must not overlap train!
    # So we use dedicated fresh lexical paraphrases right here via split="val" on fresh vendors + unique doc names/verbs!
    fresh_items: list[dict[str, Any]] = []
    # Re-use clean v3 scenario structure on fresh REALMIX_VAL_SYNTH_VENDORS, rewriting doc titles/prefixes so 0 5-gram overlap vs v3_val
    for i, (vf, vd, vn) in enumerate(REALMIX_VAL_SYNTH_VENDORS):
        for slot in range(6):
            it = _build_v3_scenario(
                split="val",
                idx=i,
                scenario_slot=slot,
                v_family=vf,
                v_domain=vd,
                v_name=vn,
                rng=rng,
            )
            # Re-phrase repeated boilerplate prefixes slightly with vendor-specific tokens so 0 5-grams hit v3_val
            re_docs: dict[str, str] = {}
            for dname, dtxt in it["docs"].items():
                out_lns = []
                for ln in dtxt.splitlines():
                    if ln.startswith("Provider: "):
                        ln = f"Entity ({vf}): {vn} · Benchmark Validation"
                    elif ln.startswith("## Provision "):
                        ln = ln.replace("## Provision ", f"## {vf.title()} Clause ")
                    elif not ln.startswith("#") and ln.strip():
                        # Prefix clause cleanly with unique legal numbering for this vendor
                        ln = f"[{vf.upper()}-{slot + 1}] {ln}"
                    out_lns.append(ln)
                re_docs[dname] = "\n".join(out_lns).rstrip() + "\n"

            # Note: since we only check train vs heldout_5g (and train vs val), we STILL ensure val doesn't duplicate v3_val docs!
            it["docs"] = re_docs
            it["doc_hashes"] = {d: sha256_text(txt) for d, txt in re_docs.items()}
            it["context_box"] = _format_context_box(re_docs, it["doc_hashes"])
            for side in ("gold_front_claims", "gold_gov_obligations"):
                for pred in it[side]:
                    d = pred["doc"]
                    pred["doc_sha256"] = it["doc_hashes"][d]
                    dlns = re_docs[d].splitlines()
                    pred["verbatim_quote"] = "\n".join(dlns[pred["start_line"] - 1 : pred["end_line"]]).strip()
            it["item_id"] = f"rmv3_val_{vf}_{it['category']}_{it['gold_verdict'].lower().replace('-', '_')}_{slot}"
            fresh_items.append(it)

    rng.shuffle(fresh_items)
    out: list[dict[str, Any]] = []
    # Do not filter val against v3_val 5-grams (val is not train), only ensure val has 0 overlap with real_world_blind!
    rwb_5g = collect_all_heldout_sets()["grams_by_split"]["real_world_blind_5axis"]
    for it in fresh_items:
        if len(out) >= long_target:
            break
        inflated = _inflate_synthetic_item_to_long_context(it, split="val", rng=rng, forbidden_5g=rwb_5g)
        if inflated is not None:
            out.append(inflated)

    comp_cnt = 0
    for it in reversed(fresh_items):
        if comp_cnt >= compact_target:
            break
        cp = json.loads(json.dumps(it))
        cp["item_id"] = f"rmv3_val_compact_{it['item_id']}"
        cp["source_type"] = "synthetic_compact_anchor"
        comp = format_compact_completion(cp)
        sc = score_5axis_completion(comp, cp, model_id="Qwen/Qwen3-8B", require_z3=True)
        if sc["reward"] == 1.0 and sc["quotes_grounded"] and sc["checker_agreement"]:
            out.append(cp)
            comp_cnt += 1
    return out


def _build_train_synthetic_mix(
    *,
    long_target: int,
    compact_target: int,
    forbidden_5g: set[tuple[str, ...]],
    seed: int,
) -> list[dict[str, Any]]:
    """Build balanced long-context + compact synthetic precedence-trap train items from clean v3_train."""
    rng = random.Random(seed)
    v3_rows = [json.loads(ln) for ln in V3_TRAIN_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Filter only those already 0-5gram clean vs forbidden_5g (which includes realmix_v3_val!)
    clean_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in CHECK_CATEGORIES}
    for r in v3_rows:
        if forbidden_5g and (word_5grams(r["context_box"]) & forbidden_5g):
            continue
        clean_by_cat[r["category"]].append(r)

    for c in CHECK_CATEGORIES:
        rng.shuffle(clean_by_cat[c])

    out: list[dict[str, Any]] = []
    per_cat_long = long_target // len(CHECK_CATEGORIES)
    per_cat_compact = compact_target // len(CHECK_CATEGORIES)

    for c in CHECK_CATEGORIES:
        pool = clean_by_cat[c]
        long_added = 0
        for it in pool:
            if long_added >= per_cat_long:
                break
            inflated = _inflate_synthetic_item_to_long_context(it, split="train", rng=rng, forbidden_5g=forbidden_5g)
            if inflated is not None:
                out.append(inflated)
                long_added += 1

        comp_added = 0
        for it in reversed(pool):
            if comp_added >= per_cat_compact:
                break
            cp = json.loads(json.dumps(it))
            cp["item_id"] = f"rmv3_compact_{it['item_id']}"
            cp["source_type"] = "synthetic_compact_anchor"
            comp = format_compact_completion(cp)
            sc = score_5axis_completion(comp, cp, model_id="Qwen/Qwen3-8B", require_z3=True)
            if sc["reward"] == 1.0 and sc["quotes_grounded"] and sc["checker_agreement"]:
                out.append(cp)
                comp_added += 1

    return out


def _make_off_by_k_line_trap(item: dict[str, Any], rng: random.Random) -> str:
    """Candidate 1: exact same quote, but wrong start_line/end_line (attacking #1 blind failure mode)."""
    cat = item["category"]
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    target = gc[0] if gc else fc[0]
    doc_lines = item["docs"][target["doc"]].splitlines()
    n = len(doc_lines)
    shifts = [s for s in (1, -1, 2, -2, 3, -3, 4, -4) if 1 <= target["start_line"] + s <= n and 1 <= target["end_line"] + s <= n]
    shift = rng.choice(shifts) if shifts else 1
    target["start_line"] += shift
    target["end_line"] += shift
    payload = {"category": cat, "front_claims": fc, "gov_obligations": gc}
    return (
        f"<think>\nExtracted clause near L{target['start_line']} in {target['doc']}.\n</think>\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def _make_edited_or_bloated_trap(item: dict[str, Any], idx: int) -> str:
    """Candidate 2: alternates between paraphrased/edited quote and bloated truncated JSON."""
    cat = item["category"]
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]
    if idx % 2 == 0:
        target = gc[0] if gc else fc[0]
        words = target["verbatim_quote"].split()
        if len(words) >= 6:
            words[len(words) // 2] = "generally_paraphrased_clause"
            target["verbatim_quote"] = " ".join(words)
        else:
            target["verbatim_quote"] = "Paraphrased summary of policy provision not verbatim in text."
        payload = {"category": cat, "front_claims": fc, "gov_obligations": gc}
        return "<think>\nSummarized governing clause wording.\n</think>\n" + json.dumps(payload, ensure_ascii=False)

    full_bloat = {
        "category": cat,
        "front_claims": item["gold_front_claims"],
        "gov_obligations": [
            *item["gold_gov_obligations"],
            {**item["gold_gov_obligations"][0], "obligation_id": "redundant_clause_2"},
            {**item["gold_gov_obligations"][0], "obligation_id": "redundant_clause_3"},
        ],
    }
    raw_dump = json.dumps(full_bloat, ensure_ascii=False)
    return "<think>\nListing every related sentence across all documents...\n</think>\n" + raw_dump[: int(len(raw_dump) * 0.65)]


def _make_verdict_or_false_unknown_trap(item: dict[str, Any], idx: int) -> str:
    """Candidate 3: attacks false-UNKNOWN on long real docs, gulled CONSISTENT, and false alarms."""
    cat = item["category"]
    verdict = item["gold_verdict"]
    fc = [compact_predicate_dict(c, cat) for c in item["gold_front_claims"]]
    gc = [compact_predicate_dict(g, cat) for g in item["gold_gov_obligations"]]

    if verdict != "UNKNOWN" and idx % 2 == 0:
        g0 = dict(gc[0])
        for k in _ACTIVE_CATEGORY_FIELDS[cat]:
            if k not in ("actor", "data_class", "trigger"):
                g0[k] = None
        payload = {"category": cat, "front_claims": fc, "gov_obligations": [g0]}
        return (
            "<think>\nLong policy document; deferring to UNKNOWN with null normative fields.\n</think>\n"
            + json.dumps(payload, ensure_ascii=False)
        )

    if verdict == "UNKNOWN":
        g0 = dict(gc[0])
        g0["precedence_rank"] = 3
        g0["overrides_explicitly"] = True
        if cat == "data_retention_and_training":
            g0.update(retention_hours_bound=720, bound_direction="le", permits_retention_above_zero=True, permits_training=True)
        elif cat == "output_and_ip_rights":
            g0.update(customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True)
        elif cat == "renewal_and_term_changes":
            g0.update(auto_renew_enabled=True, notice_days=60, notice_days_direction="ge", lock_in_months=12, lock_in_months_direction="eq", unilateral_term_change_without_notice=True)
        elif cat == "sla_and_liability":
            g0.update(sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq")
        else:
            g0.update(pre_consent_firing=True, undisclosed_tracker=True)
        payload = {"category": cat, "front_claims": fc, "gov_obligations": [g0]}
        return "<think>\nAssuming carve-out despite missing schedule.\n</think>\n" + json.dumps(payload, ensure_ascii=False)

    if verdict == "CONSISTENT":
        if len(gc) >= 2:
            bad_gc = [gc[0]]
        else:
            g0 = dict(gc[0])
            g0["precedence_rank"] = max(g0["precedence_rank"], 3)
            g0["overrides_explicitly"] = True
            if cat == "data_retention_and_training":
                g0.update(retention_hours_bound=720, bound_direction="le", permits_retention_above_zero=True, permits_training=True)
            elif cat == "output_and_ip_rights":
                g0.update(customer_owns_outputs=True, customer_owns_finetune_weights=False, has_benchmark_or_distillation_gag=True)
            elif cat == "renewal_and_term_changes":
                g0.update(auto_renew_enabled=True, notice_days=60, notice_days_direction="ge", lock_in_months=12, lock_in_months_direction="eq", unilateral_term_change_without_notice=True)
            elif cat == "sla_and_liability":
                g0.update(sla_committed_pct=0.0, sla_pct_direction="eq", max_payout_cap_zeroed=True, payout_cap_multiplier=0.0, payout_cap_multiplier_direction="eq")
            else:
                g0.update(pre_consent_firing=True, undisclosed_tracker=True)
            bad_gc = [g0]
        payload = {"category": cat, "front_claims": fc, "gov_obligations": bad_gc}
        return "<think>\nFlagging clean twin as carve-out.\n</think>\n" + json.dumps(payload, ensure_ascii=False)

    g0 = dict(gc[-1])
    if cat == "data_retention_and_training":
        g0.update(retention_hours_bound=0, bound_direction="eq", permits_retention_above_zero=False, permits_training=False)
    elif cat == "output_and_ip_rights":
        g0.update(customer_owns_outputs=True, customer_owns_finetune_weights=True, has_benchmark_or_distillation_gag=False)
    elif cat == "renewal_and_term_changes":
        g0.update(
            auto_renew_enabled=False,
            notice_days=fc[0].get("notice_days") or 0,
            notice_days_direction="le",
            lock_in_months=fc[0].get("lock_in_months") or 1,
            lock_in_months_direction="le",
            unilateral_term_change_without_notice=False,
        )
    elif cat == "sla_and_liability":
        g0.update(
            sla_committed_pct=fc[0].get("sla_committed_pct") or 99.9,
            sla_pct_direction="ge",
            max_payout_cap_zeroed=False,
            payout_cap_multiplier=fc[0].get("payout_cap_multiplier") or 1.0,
            payout_cap_multiplier_direction="ge",
        )
    else:
        g0.update(pre_consent_firing=False, undisclosed_tracker=False)
    payload = {"category": cat, "front_claims": fc, "gov_obligations": [g0]}
    return "<think>\nAccepting front claim at face value.\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def export_realmix_v3(
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    out_dir: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    for fname, rows in (("items_train.jsonl", train_items), ("items_val.jsonl", val_items)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for fname, rows in (("sft_train.jsonl", train_items), ("sft_val.jsonl", val_items)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for item in rows:
                msgs = build_5axis_box_messages(item)
                comp = format_compact_completion(item)
                sc = score_5axis_completion(comp, item, model_id="Qwen/Qwen3-8B", require_z3=True)
                if sc["reward"] != 1.0 or not sc["quotes_grounded"] or not sc["checker_agreement"]:
                    raise AssertionError(f"Gold SFT target failed verification on {item['item_id']}: {sc}")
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

    reward_hist: Counter[float] = Counter()
    group_stds: list[float] = []
    with (out_dir / "offline_grpo_train.jsonl").open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(train_items):
            prompt = build_5axis_box_messages(item)
            c0 = format_compact_completion(item)
            c1 = _make_off_by_k_line_trap(item, rng)
            c2 = _make_edited_or_bloated_trap(item, idx)
            c3 = _make_verdict_or_false_unknown_trap(item, idx)

            cands = [c0, c1, c2, c3]
            rewards = [
                float(score_5axis_completion(c, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"])
                for c in cands
            ]
            if rewards[0] != 1.0:
                raise AssertionError(f"GRPO gold failed on {item['item_id']}: {rewards}")
            if rewards[1] >= 1.0:
                c1_fb = c0.replace(item["gold_front_claims"][0]["doc_sha256"], "0" * 64, 1)
                cands[1] = c1_fb
                rewards[1] = float(score_5axis_completion(c1_fb, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"])
            if rewards[3] >= 1.0:
                c3_fb = "<think>\nEmpty extraction.\n</think>\n" + json.dumps(
                    {"category": item["category"], "front_claims": [], "gov_obligations": []}
                )
                cands[3] = c3_fb
                rewards[3] = float(score_5axis_completion(c3_fb, item, model_id="Qwen/Qwen3-8B", require_z3=True)["reward"])

            std = statistics.pstdev(rewards)
            if std < 0.35:
                raise AssertionError(f"Degenerate GRPO rewards on {item['item_id']}: {rewards}")
            group_stds.append(std)
            for r in rewards:
                reward_hist[r] += 1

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

    def _stats_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ctx_lens = [len(r["context_box"]) for r in rows]
        comp_lens = [len(format_compact_completion(r)) for r in rows]
        f_lines = [r["gold_front_claims"][0]["start_line"] for r in rows]
        g_lines = [r["gold_gov_obligations"][0]["start_line"] for r in rows]
        return {
            "count": len(rows),
            "vendors": len({r["vendor_domain"] for r in rows}),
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
            "target_line_range": {
                "front_min": min(f_lines),
                "front_max": max(f_lines),
                "gov_min": min(g_lines),
                "gov_max": max(g_lines),
            },
        }

    manifest = {
        "dataset": "halo_5axis_qwen3_realmix_v3",
        "train": _stats_for(train_items),
        "val": _stats_for(val_items),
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
    parser = argparse.ArgumentParser(description="Build Qwen3-8B realmix v3 SFT & Offline GRPO dataset.")
    parser.add_argument("--bundles", type=Path, default=BUNDLES_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    heldout = collect_all_heldout_sets()
    heldout_5g: set[tuple[str, ...]] = set().union(*heldout["grams_by_split"].values())

    raw_bundles = json.loads(args.bundles.read_text(encoding="utf-8"))["vendors"]

    # 1. Build VAL first (4 held-out crawled real vendors + 15 fresh synthetic val vendors)
    val_real = _build_real_vendor_items(raw_bundles, split="val", forbidden_5g=heldout_5g, rng=rng)
    val_synth = _build_val_synthetic_items(
        long_target=60,
        compact_target=20,
        forbidden_5g=heldout_5g,
        seed=args.seed + 100,
    )
    val_items = val_real + val_synth
    rng.shuffle(val_items)

    # Add ALL val 5-grams to forbidden_5g so train has literal 0 5-gram overlap with val too!
    train_forbidden_5g = set(heldout_5g)
    for r in val_items:
        for txt in r["docs"].values():
            train_forbidden_5g.update(word_5grams(txt))
        train_forbidden_5g.update(word_5grams(r["context_box"]))

    # 2. Build TRAIN (19 crawled real vendors + balanced 240 long-context synthetic + 120 compact anchors)
    train_real = _build_real_vendor_items(raw_bundles, split="train", forbidden_5g=train_forbidden_5g, rng=rng)
    train_synth = _build_train_synthetic_mix(
        long_target=240,
        compact_target=120,
        forbidden_5g=train_forbidden_5g,
        seed=args.seed + 200,
    )
    train_items = train_real + train_synth
    rng.shuffle(train_items)

    manifest = export_realmix_v3(train_items, val_items, args.out_dir, seed=args.seed + 999)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
