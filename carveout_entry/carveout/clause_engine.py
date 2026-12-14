"""Deep Multi-Clause Precedence, Definition-Carveout & Commercial Quantity Engine.

Evaluates pasted or uploaded contracts (MSAs, DPAs, Order Forms, AI Addenda, SLAs, Riders)
sentence-by-sentence with exact 1-based line provenance:
  1. Lossless legal number normalization ("ninety (90) days" -> "90 days", "twelve percent (12%)" -> "12%").
  2. Scoped & reverse order-of-precedence resolution ("prevails for pricing only" vs full override;
     "Online Terms prevail over the Order Form"; unilateral URL policy amendments).
  3. Definition exclusions ("Customer Data excludes Service Data" + training/retention grants on
     de-identified prompts, completions, or telemetry) without false-firing on "will not train".
  4. Router capacity failover / unattested upstream overflow host routing.
  5. Semantic commercial quantity separation:
     - SLA uptime %, efforts qualifiers, credit cap %, metered exclusion, upstream fault exclusion,
       claim forfeiture window (days), and sole-and-exclusive-remedy bars.
     - Renewal term (months) and non-renewal notice (days) separated from invoice payment due days;
       renewal price uplift % / uncapped list-rate discretion separated from late-payment charges;
       post-termination data export withholding / extraction fees; and benchmark publication gags.
  6. Side-by-side Promise Span vs Takeback Span pairing and protective rider generation when public
     vendor bundles lack an operative clause to strike.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from carveout.schemas import sha256_text

_WORD_NUM_MAP: tuple[tuple[str, int], ...] = (
    ("one hundred eighty", 180),
    ("one hundred twenty", 120),
    ("ninety-six", 96),
    ("ninety six", 96),
    ("ninety", 90),
    ("seventy-two", 72),
    ("seventy two", 72),
    ("sixty", 60),
    ("forty-eight", 48),
    ("forty eight", 48),
    ("forty-five", 45),
    ("forty five", 45),
    ("thirty-six", 36),
    ("thirty six", 36),
    ("thirty", 30),
    ("twenty-four", 24),
    ("twenty four", 24),
    ("twenty", 20),
    ("eighteen", 18),
    ("fifteen", 15),
    ("fourteen", 14),
    ("twelve", 12),
    ("ten", 10),
    ("nine", 9),
    ("eight", 8),
    ("seven", 7),
    ("six", 6),
    ("five", 5),
    ("four", 4),
    ("three", 3),
    ("two", 2),
    ("one", 1),
    ("zero", 0),
)

_PAREN_NUM_RE = re.compile(
    r"\b(?:[a-z]+(?:[-\s]+[a-z]+){0,2})\s*\(\s*(\d+(?:\.\d+)?)\s*(%|percent)?\s*\)",
    re.IGNORECASE,
)
_BARE_PAREN_UNIT_RE = re.compile(
    r"\(\s*(\d+(?:\.\d+)?)\s*\)(?=\s*(?:calendar\s+|business\s+)?(?:days?|months?|years?|hours?|%|percent)\b)",
    re.IGNORECASE,
)
_SYNTHETIC_HEADER_LINE_RE = re.compile(
    r"^(?:#\s*Uploaded Negotiable Paper:|#\s*Live Policy Snapshot|Source:\s*uploaded://|Source:\s*https?://|Referenced Online URLs:|Role:\s*\S+)",
    re.IGNORECASE,
)

_SYNTHETIC_QUOTE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^no\s+(?:governing|public|sla|output-ownership|renewal|cancellation)\b", re.IGNORECASE),
    re.compile(r"\bin\s+the\s+scraped\s+bundle\b", re.IGNORECASE),
    re.compile(r"\bin\s+the\s+bundle;\s*(?:terms|zdr|any\s+sla|deletion)\b", re.IGNORECASE),
    re.compile(r"^#\s*live\s+policy\s+snapshot\b", re.IGNORECASE),
    re.compile(r"^evaluated\s+\d+\s+reachable\s+document", re.IGNORECASE),
    re.compile(r"^automated\s+policy\s+fetch\s+blocked\b", re.IGNORECASE),
    re.compile(r"^security\s+page\s+advertises\s+soc\s*2\b", re.IGNORECASE),
    re.compile(r"^no\s+matching\s+(?:contract|website)\s+quote\s+saved", re.IGNORECASE),
)

_NUMBERED_SECTION = r"(?:(?:DPA|MSA|Order\s+Form|Addendum|Rider)\s+)?(?:§\s*|(?:Section|Sec\.|Article|Art\.|Clause|Paragraph|Exhibit|Schedule|Annex)\s+)\d+(?:\.\d+)*"
_SECTION_START_RE = re.compile(
    rf"^(?:#{{1,4}}\s+|{_NUMBERED_SECTION}|\d+\.\d+\b|\(\d+\))",
    re.IGNORECASE,
)
# "MSA §8.4 overrides ... " is a reference in the priority clause, not a new section.
_INLINE_SECTION_RE = re.compile(
    rf"(?<=[.!?])\s+(?={_NUMBERED_SECTION}\b(?!\.\d|\s+(?:overrides?|supersedes?|controls?|prevails?|governs?)\b))",
    re.I,
)


def normalize_legal_numbers(text: str) -> str:
    """Normalize spelled-out and parenthesized numbers ('ninety (90) days' -> '90 days', 'twelve percent (12%)' -> '12%')."""
    if not text:
        return ""
    s = (text or "").replace("’", "'").replace("“", '"').replace("”", '"')
    # Case 1: "twelve percent (12%)" -> "12%"
    # Case 1 & 2: "<number-word> [percent] (N[%])" -> "N" or "N%" without consuming preceding verbs/prepositions like "capped at"
    for word, val in _WORD_NUM_MAP:
        s = re.sub(
            rf"\b{re.escape(word)}(?:\s+percent)?\s*\(\s*{val}(?:\.0+)?\s*(%|percent)?\s*\)",
            lambda m, v=val: f"{v}%" if (m.group(1) or "percent" in m.group(0).lower()) else str(v),
            s,
            flags=re.IGNORECASE,
        )
    s = _BARE_PAREN_UNIT_RE.sub(r"\1", s)

    # Case 3: bare word numbers directly before units ("ninety days", "twenty-four month", "five percent")
    unit_tail = r"(?=\s*(?:calendar\s+|business\s+|working\s+)?(?:days?|months?|years?|hours?|weeks?|percent|%)\b)"
    for word, val in _WORD_NUM_MAP:
        s = re.sub(rf"\b{re.escape(word)}\b{unit_tail}", str(val), s, flags=re.IGNORECASE)

    s = re.sub(r"(\d+(?:\.\d+)?)\s+percent\b", r"\1%", s, flags=re.IGNORECASE)
    return s


def is_synthetic_commentary_quote(quote: str) -> bool:
    """Return True when a stored quote slot is analyst/missing-bundle commentary rather than verbatim contract prose."""
    q = " ".join((quote or "").strip().split())
    if not q or len(q) < 18:
        return True
    return any(pat.search(q) for pat in _SYNTHETIC_QUOTE_PATTERNS)


def build_protective_rider_for_missing_clause(
    *,
    domain: str,
    axis: str,
    plan_tier: str = "Enterprise",
    posture: str = "strict_zdr",
) -> dict[str, Any]:
    """Return a standalone protective rider clause verified by a real Z3 solver run (never hardcoded literals)."""
    import time as _time

    from carveout.buyer_actions import service_data_rider
    from carveout.live_auditor import verify_clause_family_z3
    from carveout.redline_scope import unresolved_scope
    from carveout.verifier import find_defamatory_tokens

    t0 = _time.perf_counter()
    dom = (domain or "vendor.example").strip().lower()
    norm_ax = (axis or "DATA_RETENTION_AND_TRAINING").strip().upper()
    strict = "strict" in (posture or "").lower() or "zero" in (posture or "").lower()
    norm_posture = "strict_zdr" if strict else "buyer_safe"
    posture_label = "Strict Enterprise Zero-Retention" if strict else "Buyer-Safe Standard"

    riders: dict[str, tuple[str, str, str, str, dict[str, bool]]] = {
        "DATA_RETENTION_AND_TRAINING": (
            "AI_ZDR_AND_WEIGHTS_LICENSE",
            "AI Data Custody, Zero-Retention & Subprocessor Rider",
            "Public pages do not publish an enforceable active retention schedule or model-training ban for this plan.",
            (
                f"Section 1 (Zero Data Retention and Model Training Prohibition). Notwithstanding any online terms or "
                f"linked policies at {dom}, Provider and all authorized subprocessors shall process Customer Data, "
                f"including prompts, outputs, error payloads, and diagnostic telemetry, in volatile memory only "
                f"and delete them immediately after each response. Provider and its subprocessors shall never use Customer Data "
                f"or derived telemetry to train, fine-tune, distill, or evaluate any model. Customer exclusively owns "
                f"all Outputs and may publish benchmark comparisons without prior approval."
            ),
            {
                "zero_day_retention_and_telemetry": True,
                "model_training_prohibited": True,
                "output_and_benchmark_rights": True,
            },
        ),
        "OUTPUT_AND_BENCHMARK_RIGHTS": (
            "OUTPUT_AND_BENCHMARK_RIGHTS",
            "Output Ownership & Benchmark Evaluation Rider",
            "Public pages do not verify customer ownership of generated outputs, custom weights, or benchmark rights.",
            (
                "Section 2 (Output Ownership and Benchmark Publication). Customer exclusively owns all right, title, "
                "and interest in all Outputs and custom fine-tuned weights derived from Customer Data, and "
                "Customer may publish benchmark evaluations and accuracy or latency comparisons without prior approval "
                "from Provider."
            ),
            {
                "sole_customer_output_ip": True,
                "benchmark_publication_allowed": True,
            },
        ),
        "EXIT_AND_RENEWAL_LOCK": (
            "MSA_AUTORENEWAL_AND_PRICE_ESCALATION",
            "Renewal Cap, Price Protection & Post-Termination Data Export Rider",
            "Public pages do not publish annual non-renewal notice cutoffs, renewal uplift caps, or post-termination export windows.",
            (
                "Section 3 (Renewal Notice, Fee Cap, and Data Export). Any automatic Renewal Term shall not exceed "
                "twelve (12) months, Customer may cancel by email or billing toggle at least thirty (30) days prior to "
                "expiration, renewal fee increases for equivalent scope are capped at five percent (5%), Customer shall "
                "receive a pro-rata refund of prepaid fees upon Provider's uncured material breach, and Provider shall "
                "provide free machine-readable export of Customer Data for thirty (30) days after termination."
            ),
            {
                "renewal_le_12m_and_notice_le_30d": True,
                "price_uplift_capped_le_5pct": True,
                "pro_rata_refund_on_breach": True,
                "exit_export_and_benchmark_clear": True,
            },
        ),
        "SLA_EFFECTIVE_PAYOUT": (
            "SLA_AND_UPTIME_CREDITS",
            "99.9% Uptime SLA & Full Monthly Fee Pool Rider",
            "Public terms carry no enforceable uptime credit schedule covering monthly seat and usage charges.",
            (
                "Section 4 (99.9% Monthly Uptime SLA and Service Credits). Provider commits to at least 99.9% monthly "
                "availability across production workspaces and API endpoints, backed by service credits (10% below "
                "99.9%, 25% below 99.0%, and 50% below 95.0% monthly uptime) calculated across 100% of monthly seat "
                "and metered usage fees, with a thirty (30) business day claim window and a termination-with-refund "
                "right for chronic downtime."
            ),
            {
                "committed_uptime_target": True,
                "metered_usage_in_credit_pool": True,
                "claim_window_and_remedy_preserved": True,
            },
        ),
        "PRE_CONSENT_WIRE_DIFF": (
            "DPA_SUBPROCESSOR_AND_BREACH",
            "Pre-Consent Web Beacon Gate, 48h Breach & 30-Day Subprocessor Notice Rider",
            "Public pages do not confirm a pre-consent tracker block or a 30-day subprocessor objection window.",
            (
                "Section 5 (Subprocessor Notice, Breach Notification, and Tracker Isolation). Provider shall load zero "
                "non-essential analytics, advertising, or session-replay scripts across authenticated Customer workspaces "
                "prior to affirmative user consent. Provider shall provide thirty (30) days prior written notice before "
                "onboarding any subprocessor so Customer may object or terminate penalty-free, Provider shall notify "
                "Customer within forty-eight (48) hours of discovery of any security breach, and Provider shall "
                "permanently delete Customer Data within thirty (30) days after termination."
            ),
            {
                "breach_notice_le_48h": True,
                "subprocessor_30d_notice_and_objection": True,
                "post_termination_deletion_le_30d": True,
            },
        ),
    }

    z3_family, family_label, diag_text, rider_clause, base_subchecks = riders.get(
        norm_ax,
        riders["DATA_RETENTION_AND_TRAINING"],
    )
    if service_rider := service_data_rider(dom):
        if norm_ax == "DATA_RETENTION_AND_TRAINING":
            z3_family = "DPA_SUBPROCESSOR_AND_BREACH"
            family_label = "Service records, deletion and subprocessor safeguards"
            diag_text = "The new rider limits record use, sets a deletion deadline and requires written notice of new subprocessors."
            rider_clause = (
                f"{service_rider} Provider shall give 30 days’ prior written notice before engaging a new subprocessor. "
                "Customer may object. Provider shall notify Customer within 48 hours of discovery of a security breach."
            )
            base_subchecks = riders["PRE_CONSENT_WIRE_DIFF"][4].copy()
        elif norm_ax == "OUTPUT_AND_BENCHMARK_RIGHTS":
            family_label = "Ownership of customer records and reports"
            diag_text = "The rider reserves the customer’s rights to its records and permits publication of performance comparisons."
            records = "payment records, transaction reports and API exports" if dom == "stripe.com" else "customer records and reports"
            rider_clause = (
                f"Customer exclusively owns all Outputs, including its {records}. "
                "Customer may publish benchmark comparisons of service performance without prior approval from Provider."
            )
    cand_norm = normalize_legal_numbers(rider_clause)
    scope_open = unresolved_scope(z3_family, cand_norm)
    subchecks = {**base_subchecks, "scope_supported": not scope_open}
    z3_res = verify_clause_family_z3(
        family=z3_family,
        cand_norm=cand_norm,
        orig_norm="",
        posture=norm_posture,
        subchecks=subchecks,
    )
    bad_tokens = find_defamatory_tokens(rider_clause)
    struct_ok = not bad_tokens and rider_clause.count("(") == rider_clause.count(")") and rider_clause.count('"') % 2 == 0
    z3_ok = bool(z3_res.get("z3_verified")) and str(z3_res.get("z3_verdict")) == "CONSISTENT" and not scope_open

    gates_list = [
        {
            "id": "gate1",
            "label": "Gate 1: Standalone Rider",
            "passed": True,
            "reason": "No public clause was published to strike; drafted a standalone Order Form rider.",
            "word_edit_ratio": 1.0,
        },
        {
            "id": "gate2",
            "label": "Gate 2: Deal Context",
            "passed": True,
            "reason": f"Scoped to {dom} ({plan_tier}) as a proposed Order Form rider.",
            "missing_anchors": [],
        },
        {
            "id": "gate3",
            "label": "Gate 3: Traps Cleared",
            "passed": not scope_open,
            "reason": "Verified against family scope and obligation polarity rules." if not scope_open else "Open scope issue in template.",
            "subchecks": subchecks,
        },
        {
            "id": "gate4",
            "label": "Gate 4: Clean Structure",
            "passed": struct_ok,
            "reason": "Balanced punctuation and neutral contract wording." if struct_ok else "Structural or neutrality issue.",
            "issues": bad_tokens,
        },
    ]
    passed_cnt = sum(1 for g in gates_list if g["passed"])
    all_passed = passed_cnt == 4 and z3_ok
    measured_ms = round((_time.perf_counter() - t0) * 1000.0, 3)

    return {
        "mode": "protective_rider",
        "review_status": "PROPOSED_PROTECTIVE_RIDER",
        "scope_notice": "Proposed standalone Order Form rider (no public governing clause was available to strike; requires countersigned agreement).",
        "domain": dom,
        "axis": norm_ax,
        "posture": norm_posture,
        "posture_label": posture_label,
        "model_engine": "Standalone Protective Rider Template + Live Z3 Check",
        "live_llm_used": False,
        "latency_ms": measured_ms,
        "original_clause": "",
        "redlined_clause": rider_clause,
        "rationale": f"{diag_text} Added a standalone clause to the Order Form.",
        "diagnosis": {
            "family": z3_family,
            "family_label": family_label,
            "posture": norm_posture,
            "risk_level": "medium",
            "fired_count": 1,
            "plain_english_diagnosis": diag_text,
            "sub_traps": [],
            "fired_sub_traps": [],
            "immutable_anchors": [],
        },
        "word_diff": {
            "ops": [{"op": "insert", "text": rider_clause}],
            "markdown_diff": f"**{rider_clause}**",
            "word_edit_ratio": 1.0,
            "word_edit_pct": 100.0,
            "orig_word_count": 0,
            "redlined_word_count": len(rider_clause.split()),
            "deleted_words": 0,
            "inserted_words": len(rider_clause.split()),
        },
        "gates": {
            "all_passed": all_passed,
            "gates_passed_count": passed_cnt,
            "gates_total": 4,
            "word_edit_ratio": 1.0,
            "word_edit_pct": 100.0,
            "z3_verified": z3_ok,
            "z3_verdict": str(z3_res.get("z3_verdict") or "UNKNOWN"),
            "z3_proposition": str(z3_res.get("z3_proposition") or ""),
            "z3_counterexample": z3_res.get("z3_counterexample"),
            "gates": gates_list,
            "gate1_surgical_edit": gates_list[0],
            "gate2_context_preservation": gates_list[1],
            "gate3_trap_elimination": gates_list[2],
            "gate4_structural_integrity": gates_list[3],
        },
        "z3_verified": z3_ok,
        "z3_verdict": str(z3_res.get("z3_verdict") or "UNKNOWN"),
        "z3_proposition": str(z3_res.get("z3_proposition") or ""),
        "z3_counterexample": z3_res.get("z3_counterexample"),
        "whitecircle": {
            "clear": not bool(bad_tokens),
            "live_api_called": False,
            "status": "LOCAL_ONLY",
            "verdict": "LOCAL_ONLY (local neutrality check passed; live White Circle API not called)",
            "event_id": None,
        },
    }


@dataclass
class ClauseUnit:
    start_line: int
    end_line: int
    section_label: str
    raw_text: str
    norm_text: str
    low_text: str

    def to_citation(self, doc_name: str = "00-uploaded-paper.md") -> dict[str, Any]:
        quote = self.raw_text.strip()
        return {
            "doc": doc_name,
            "section": self.section_label,
            "lines": f"L{self.start_line:04d}–L{self.end_line:04d}",
            "start_line": self.start_line,
            "end_line": self.end_line,
            "quote": quote,
            "sha256_short": sha256_text(quote)[:16],
        }


def _extract_section_label(text: str, fallback_idx: int) -> str:
    clean = re.sub(r"^#{1,4}\s*", "", text.strip())
    m = re.match(
        rf"^((?:{_NUMBERED_SECTION}|\d+\.\d+)(?:\s*\([^)]{{1,55}}\))?)",
        clean,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    words = clean.split()
    return " ".join(words[:5]).rstrip(".,:") if words else f"Clause {fallback_idx}"


def segment_contract_clauses(markdown_text: str) -> list[ClauseUnit]:
    """Segment contract markdown into line-accurate sections/clauses, skipping injected upload headers."""
    raw_lines = (markdown_text or "").splitlines(keepends=True)
    units: list[ClauseUnit] = []
    cur_lines: list[tuple[int, str]] = []

    def _flush() -> None:
        if not cur_lines:
            return
        s_ln = cur_lines[0][0]
        e_ln = cur_lines[-1][0]
        joined = "".join(txt for _, txt in cur_lines).strip()
        cur_lines.clear()
        if not joined:
            return
        norm = normalize_legal_numbers(joined)
        units.append(
            ClauseUnit(
                start_line=s_ln,
                end_line=e_ln,
                section_label=_extract_section_label(joined, len(units) + 1),
                raw_text=joined,
                norm_text=norm,
                low_text=norm.lower(),
            )
        )

    for idx_0, raw_ln in enumerate(raw_lines):
        ln_num = idx_0 + 1
        stripped = raw_ln.strip()
        if not stripped:
            _flush()
            continue
        if _SYNTHETIC_HEADER_LINE_RE.match(stripped):
            _flush()
            continue
        if stripped.startswith("## Page "):
            _flush()
            continue
        # Start a new unit when a line begins a distinct Section / Clause / Heading
        for part in _INLINE_SECTION_RE.split(raw_ln):
            if cur_lines and _SECTION_START_RE.match(part.lstrip()):
                _flush()
            cur_lines.append((ln_num, part))
    _flush()
    return units


_FRAGMENT_BREAK_RE = re.compile(
    r"(?<=[.!?])\s+|(?<=[.!?][\"”])\s+|"
    r";\s*(?!\s*(?:prior\s+)?(?:written\s+)?(?:approval|consent|authorization|permission)\b)|"
    r",?\s+(?=(?:but|however|except|although|while|yet|nor\s+(?:shall|may|will|must))\b"
    r"(?!,?\s+(?:only\s+)?(?:with|upon|after|if|when|required|subject\s+to)\b))|"
    r"(?<=\S),?\s+(?=(?:(?:and|or|provided\s+that)\s+(?:the\s+)?(?:provider|vendor|customer|subprocessor)\s+"
    r"(?:may|can|shall|must|will)\b|(?:and|or)\s+(?:may|can|shall|must|will)\s+"
    r"(?:use|process|analyze|train|distill|fine[-\s]?tune|retain|store|keep)\b))",
    re.I,
)


def _fragments(text: str) -> list[str]:
    """Retain verbatim spans, isolating a new permission from any earlier prohibition."""
    return [p.strip() for p in _FRAGMENT_BREAK_RE.split(text) if p.strip()]


_SECTION_HEADING_RE = re.compile(
    rf"^#*\s*{_NUMBERED_SECTION}\b(?!\.\d)"
    r"(?:[ \t]*[-–—:][ \t]*[^.!?;\r\n]{1,80}(?:\r\n?|\n)|"
    # Pasting from a PDF can flatten the heading and the first sentence.
    r"[ \t]*[-–—:,][ \t]*[^.!?;\r\n]{1,65}?[ \t]+(?=(?:Provider|Vendor|Customer|If these|In the event|Neither)\b)|"
    r"[.:]?\s+(?!overrides?|supersedes?|controls?|prevails?|governs?))",
    re.I,
)


def _split_unit_sentences(unit: ClauseUnit) -> list[ClauseUnit]:
    """Split a ClauseUnit into sentence- and contrast-clause sub-units (including `, but ...` and `; ...`)."""
    # Keep a standalone heading out of the operative sentence. Its label
    # stays on each citation, and edits leave the heading itself untouched.
    body = _SECTION_HEADING_RE.sub("", unit.raw_text)
    parts = _fragments(body)
    if len(parts) <= 1 and body == unit.raw_text:
        return [unit]
    out: list[ClauseUnit] = []
    offset, line = 0, unit.start_line
    for p in parts:
        start = unit.raw_text.index(p, offset)
        line += len(re.findall(r"\r\n?|\n", unit.raw_text[offset:start]))
        end_line = line + len(re.findall(r"\r\n?|\n", p))
        offset = start + len(p)
        norm = normalize_legal_numbers(p)
        out.append(
            ClauseUnit(
                start_line=line,
                end_line=end_line,
                section_label=unit.section_label,
                raw_text=p,
                norm_text=norm,
                low_text=norm.lower(),
            )
        )
        line = end_line
    return out


_TRAIN_ACTION = r"(?:train(?:s|ed|ing)?|(?:fine[-\s]?)?tun(?:e|es|ed|ing)|distill(?:s|ed|ing|ation)?|improv(?:e|es|ing|ement))"
_NEGATED_TRAIN_RE = re.compile(
    r"\b(?:"
    r"neither\b[^.;]{1,100}?\bnor\b[^.;]{0,100}?\b(?:may|can|will|shall|must|is\s+permitted\s+to)|"
    r"nor\s+(?:shall|may|will|must|can)|"
    r"no\s+(?:provider|vendor|sub[-\s]?processor|affiliate)\s+(?:may|can|will|shall|must)|"
    r"not\s+(?:to|for)|"
    r"(?:will|shall|may|must|does|do|can|agrees?\s+to)\s+not|cannot|never|"
    r"(?:prohibited|forbidden|barred)\s+from|forbids?|bars?|no\s+(?:right|license)\s+to"
    rf")\b[^.;]{{0,150}}?\b{_TRAIN_ACTION}\b|"
    r"\b(?:without|no)\s+(?:any\s+)?(?:model\s+)?(?:training|fine[-\s]?tuning|distillation)\b|"
    rf"\b{_TRAIN_ACTION}\b[^.;]{{0,100}}?\b(?:is|are|shall\s+be)\s+(?:strictly\s+)?(?:forbidden|prohibited|barred)\b",
    re.IGNORECASE,
)
_TRAIN_PERMISSION_EXCEPTION_RE = re.compile(
    rf"\bnot\s+(?:prohibited|forbidden|barred)\s+from\b[^.;]{{0,100}}?\b{_TRAIN_ACTION}\b", re.I,
)

_AFFIRMATIVE_TRAIN_GRANT_RE = re.compile(
    r"\b(?:"
    r"(?:may|can|will|shall|is\s+permitted\s+to|reserves?\s+the\s+right\s+to)\s+"
    r"(?:(?:retain|keep|store|collect)[^.;]{0,130}?\band\s+)?(?:use|analyze|process|retain|keep|store|collect|be\s+used)\b"
    rf"[^.;]{{0,140}}?\b(?:to|for)\s+(?:model\s+)?{_TRAIN_ACTION}\b|"
    r"(?:may|can|will|shall|is\s+permitted\s+to|reserves?\s+the\s+right\s+to)\s+(?:train|fine[-\s]?tune|distill|tune)\b|"
    r"(?:grants?|granted)\s+[^.;]{0,65}?\blicense\s+to\s+[^.;]{0,110}?\b(?:train|fine[-\s]?tune|distill|improve)\b[^.;]{0,90}?\bmodels?\b|"
    r"\buse\s+(?:all\s+|any\s+)?(?:customer\s+data|personal\s+data|customer\s+content|prompts?|inputs?|outputs?|service\s+data)\b[^.;]{0,80}?\bto\s+(?:train|fine[-\s]?tune|distill|improve|tune)\b[^.;]{0,80}?\b(?:models?|classifiers?|routers?|ai)\b|"
    r"(?:may|can|is\s+permitted\s+to|reserves?\s+the\s+right\s+to)\b[^.;]{0,150}?\b(?:and|or)\s+(?:train|fine[-\s]?tune|distill)\s+(?:its\s+|any\s+|foundation\s+|ai\s+)?models?\b|"
    r"used\s+to\s+(?:train|fine[-\s]?tune|distill|improve)\b[^.;]{0,90}?\b(?:foundation\s+)?models?\b|"
    r"(?:may|can|is\s+permitted\s+to|reserves?\s+the\s+right\s+to)\b[^.;]{0,120}?\bsell\s+(?:all\s+|any\s+)?customer\s+data\b(?!\s+only\s+(?:if|when|as)\s+(?:separately\s+|expressly\s+)?instructed)"
    r")",
    re.IGNORECASE,
)


def training_prohibition_span(text: str) -> str | None:
    """A training prohibition, including paired subject negation and nominal 'for training'."""
    return next((p for p in _fragments(text) if _NEGATED_TRAIN_RE.search(p) and not _TRAIN_PERMISSION_EXCEPTION_RE.search(p)), None)


def training_grant_span(text: str) -> str | None:
    """An affirmative training right, never an embedded 'may train' under 'neither...nor'."""
    return next(
        (p for p in _fragments(text) if _TRAIN_PERMISSION_EXCEPTION_RE.search(p)
         or (_AFFIRMATIVE_TRAIN_GRANT_RE.search(p) and not _NEGATED_TRAIN_RE.search(p))),
        None,
    )

_NEGATED_ZDR_RE = re.compile(
    r"(?:"
    r"\b(?:does\s+not|do\s+not|will\s+not|shall\s+not|cannot|can\s+not|not)\s+(?:offer|provide|support|apply|guarantee|include)[^.;]{0,70}?\b(?:zero[-\s]+(?:data[-\s]+)?retention|zdr)\b|"
    r"\b(?:zero[-\s]+(?:data[-\s]+)?retention|zdr)\s+is\s+(?:not\s+available|unavailable|not\s+offered|not\s+supported|disabled)\b|"
    r"\b(?:no|without)\s+zero[-\s]+(?:data[-\s]+)?retention\b"
    r")",
    re.IGNORECASE,
)

_CONDITIONAL_ZDR_RE = re.compile(
    r"\b(?:zero[-\s]+(?:data[-\s]+)?retention|zdr)\b[^.;]{0,110}?\b(?:"
    r"available\s+(?:at\s+extra\s+charge|for\s+an?\s+(?:additional|extra)\s+fee|only\s+(?:on|for|upon)|upon\s+execution)|"
    r"upon\s+execution\s+of\s+a\s+separate|"
    r"requires?\s+a\s+separate\s+(?:enterprise\s+)?(?:amendment|addendum|agreement|order\s+form)|"
    r"optional\s+paid\s+add[-\s]?on"
    r")\b",
    re.IGNORECASE,
)

_INDEFINITE_RETENTION_RE = re.compile(
    r"\b(?:archived|retained|stored|kept|persisted|maintained)\s+indefinitely\b|\bindefinite\s+(?:retention|storage|archival)\b",
    re.IGNORECASE,
)

_NEGATED_FAIL_OPEN_RE = re.compile(
    r"\b(?:shall\s+never|must\s+never|will\s+never|never|shall\s+not|must\s+not|may\s+not|will\s+not|cannot|prohibited\s+from)\b"
    r"[^.;]{0,90}?\b(?:fail\s+open|(?:route|forward|fall\s+back)[^.;]{0,65}?\bwithout\s+zdr)\b",
    re.IGNORECASE,
)

_NEGATED_UNILATERAL_MOD_RE = re.compile(
    r"\b(?:may\s+not|shall\s+not|must\s+not|will\s+not|cannot|can\s+not|never|has\s+no\s+right\s+to)\s+"
    r"(?:unilaterally\s+|materially\s+)?(?:modify|amend|update|revise)\b",
    re.IGNORECASE,
)

_NEGATED_RETENTION_RE = re.compile(
    r"\b(?:shall\s+not|will\s+not|may\s+not|must\s+not|does\s+not|do\s+not|never)\s+(?:log\s+and\s+)?(?:retain|store|keep|persist|archive)\b",
    re.IGNORECASE,
)

_BILLING_RECORDS_RETENTION_RE = re.compile(
    r"\b(?:retain|retains|retained|keep|keeps|store|stores)\s+(?:only\s+)?(?:invoice|invoicing|billing|tax|accounting|payment)\s+(?:records?|ledgers?|histories|receipts?)\b",
    re.IGNORECASE,
)

_DEF_EXCLUSION_RE = re.compile(
    r"(?:"
    r"\"?customer\s+data\"?\s+(?:expressly\s+)?(?:excludes?|does\s+not\s+include)\s+\"?(?:service\s+data|usage\s+data|telemetry|diagnostic\s+data|derived\s+data)\"?|"
    r"\"?(?:service\s+data|usage\s+data|derived\s+data)\"?\s+includes?\s+[^.;]{0,140}?\b(?:de-?identified\s+prompts?|prompts?|completions?|error\s+payloads?|telemetry|diagnostic)"
    r")",
    re.IGNORECASE,
)

_OVERFLOW_FAIL_OPEN_RE = re.compile(
    r"(?:"
    r"\bfail\s+open\b|"
    r"\boverflow\s+hosts?\b[^.;]{0,80}?\b(?:without\s+zdr|not\s+attested|unattested|logging)\b|"
    r"(?:capacity\s+spikes?|rate[-\s]?limit|fallback|failover)[^.;]{0,140}?\b(?:route|fall\s+back|forward)[^.;]{0,120}?\b(?:upstream|third[-\s]?party)[^.;]{0,120}?\b(?:standard|their\s+own|respective)[^.;]{0,80}?\b(?:logging|retention|policies)|"
    r"\bwithout\s+zdr\s+attestations?\b"
    r")",
    re.IGNORECASE,
)

_REVERSE_PRECEDENCE_RE = re.compile(
    r"(?:"
    r"(?:online\s+terms(?:\s+of\s+service)?|standard\s+terms|hyperlinked\s+terms|website\s+terms|privacy\s+policy)"
    r"(?:\s+(?:located\s+)?at\s+\S+)?\s+(?:shall\s+|will\s+|always\s+)?(?:prevail|control|govern|supersede)s?\b(?:\s+and\s+(?:control|prevail|govern)s?)?"
    r"(?:\s+over\s+(?:this|the|any)\s+(?:order\s+form|agreement|dpa|addendum|msa))?|"
    r"notwithstanding\s+this\s+order\s+form,\s+the\s+(?:privacy\s+policy|online\s+terms)\s+(?:prevails?|controls?|governs?)"
    r")",
    re.IGNORECASE,
)

_SCOPED_ONLY_PRECEDENCE_RE = re.compile(
    r"\b(?:prevails?|controls?|governs?|supersedes?)\b[^.;]{0,85}?\b(?:for\s+pricing\s+only|solely\s+(?:for|with\s+respect\s+to)\s+(?:pricing|fees|payment|invoicing)|only\s+with\s+respect\s+to\s+(?:pricing|fees))\b",
    re.IGNORECASE,
)

_FULL_PRECEDENCE_RE = re.compile(
    r"(?:"
    r"notwithstanding\s+anything\s+to\s+the\s+contrary|"
    r"(?:this\s+(?:order\s+form|addendum|rider|dpa)|special\s+terms)[^.;]{0,95}?\b(?:supersedes?|prevails?\s+over|controls?\s+over|governs?\s+over|takes?\s+precedence\s+over)\b[^.;]{0,110}?\b(?:online|hyperlinked|url|standard|clickwrap|terms|msa|policy)"
    r")",
    re.IGNORECASE,
)

_UNILATERAL_URL_AMEND_RE = re.compile(
    r"(?:"
    r"as\s+updated\s+from\s+time\s+to\s+time\s+at\s+(?:vendor|provider|company)(?:'s)?\s+sole\s+discretion|"
    r"(?:modify|amend|update|revise)[^.;]{0,120}?\b(?:at\s+(?:its|vendor's|provider's)\s+sole\s+discretion|simply\s+by\s+posting|by\s+posting\s+(?:an?\s+)?(?:updated|revised)\s+version)[^.;]{0,90}?(?:website|url|online|without\s+(?:individual\s+|prior\s+)?notice)?|"
    r"continued\s+use\s+(?:of\s+the\s+services?\s+)?[^.;]{0,45}?\bconstitutes?\s+(?:binding\s+)?acceptance\s+of\s+(?:all\s+|the\s+|such\s+)?(?:changes|revised\s+terms|modifications|updates)"
    r")",
    re.IGNORECASE,
)

_MUTUAL_WRITTEN_AMEND_PROMISE_RE = re.compile(
    r"\bmay\s+be\s+(?:amended|modified)\s+only\s+by\s+(?:a\s+)?(?:mutual\s+)?written\s+(?:agreement|amendment|instrument)\b",
    re.IGNORECASE,
)

_ACTIVE_RETENTION_DAYS_RE = re.compile(
    r"\b(?:retain|retains|retained|keep|keeps|store|stores|log\s+and\s+retain|persist)[^.;]{0,95}?\b(?:for\s+)?(?:up\s+to\s+)?(\d{1,4})\s+(?:calendar\s+|business\s+)?days?\b",
    re.IGNORECASE,
)
_ACTIVE_RETENTION_MONTHS_RE = re.compile(
    r"\b(?:retain(?:s|ed)?|keep(?:s)?|kept|stor(?:e|es|ed)|persist)\b[^.;]{0,95}?\b([1-9]\d{0,3})\s+months?\b",
    re.I,
)
_POST_TERM_DELETE_CONTEXT_RE = re.compile(
    r"\b(?:upon|after|following)\s+(?:expiration|termination)\b|\bpost[-\s]?termination\b",
    re.IGNORECASE,
)

_ZDR_PROMISE_RE = re.compile(
    r"\b(?:zero[-\s]+(?:data[-\s]+)?retention|zdr\s+applies|(?:zero|0)[-\s]*days?(?:\s*\(\s*0[-\s]*days?\s*\))?\s+(?:volatile\s+)?(?:retention|memory)|volatile\s+memory\s+with\s+(?:zero|0)[-\s]*(?:day|data)\s+retention|synchronous\s+deletion|immediately\s+deleted|deleted\s+immediately|immediate\s+deletion\s+(?:upon|after)\s+(?:delivery|response)|"
    r"(?:shall|will|must)\s+(?:erase|delete)\b[^.;]{0,130}?\b(?:immediately\s+(?:upon|after)|as\s+soon\s+as)\b[^.;]{0,50}?\b(?:response|request|delivery))\b",
    re.IGNORECASE,
)

_BENCHMARK_SUBJECT_RE = re.compile(
    r"\b(?:benchmark\w*|(?:comparative\s+)?performance\s+(?:figures?|tests?|metrics?|results?|comparisons?)|"
    r"(?:latency|accuracy|throughput)\s+comparisons?)\b", re.I,
)
_PUBLISH_RE = re.compile(
    r"\b(?:publish\w*|public(?:ation)?|disclos\w*|distribut\w*|shar(?:e|es|ed|ing)|releas\w*)\b", re.I,
)
_PUBLICATION_BAN_RE = re.compile(
    r"\b(?:(?:shall|may|must|can)\s+not|cannot|(?:is|are|(?:will|shall|must)\s+be)\s+"
    r"(?:forbidden|prohibited|barred|restricted|not\s+(?:permitted|authorized))|"
    r"no\s+benchmark\w*(?:\s+results?)?\s+(?:may|can|shall)\s+be|"
    r"no\s+(?:customer|user|subscriber|client)\s+may|(?:shall|must)\s+refrain\s+from|has\s+no\s+right\s+to)\b", re.I,
)
_PERMISSION = r"(?:approval|consent|authorization|permission)"
_PERMISSION_CONDITION_RE = re.compile(
    rf"\b{_PERMISSION}\b[^.;]{{0,55}}?\b(?:required|mandatory|necessary|a\s+(?:(?:pre)?condition|prerequisite)|"
    r"(?:must|shall)\s+be\s+(?:obtained|given|secured))\b|"
    r"\b(?:requires?|requiring|needs?|(?:must|shall)\s+(?:first\s+)?(?:obtain|secure|receive)|subject\s+to|"
    r"conditioned\s+(?:up)?on|contingent\s+(?:up)?on|with|provided\s+that|(?:only\s+)?(?:upon|after|if))\s+"
    rf"[^.;]{{0,65}}?\b{_PERMISSION}\b|"
    r"\b(?:only\s+if|provided\s+that|upon|after|unless)\s+(?:the\s+)?(?:provider|vendor)\s+"
    r"(?:consents?|approves?|agrees?\s+in\s+writing)\b", re.I,
)
_UNCONDITIONAL_PERMISSION_RE = re.compile(
    rf"\b(?:without|no|does\s+not\s+require|need\s+not\s+obtain)\b[^.;,]{{0,95}}?\b{_PERMISSION}\b|"
    rf"\b{_PERMISSION}\b[^.;,]{{0,40}}?\b(?:(?:is\s+not|isn['’]t)\s+"
    r"(?:required|necessary|mandatory|a\s+(?:(?:pre)?condition|prerequisite))|need\s+not\s+be\s+obtained)\b", re.I,
)
_NO_PUBLICATION_APPROVAL_RE = re.compile(
    r"\b(?:shall|must|may|will|can)\s+not\s+(?:be\s+(?:prohibited|barred|prevented|restricted|subject\s+to)|"
    r"be\s+required\s+to\s+(?:obtain|seek|secure)|"
    r"(?:require|demand|condition|prohibit|restrict|prevent|limit))\b|"
    r"\b(?:prohibited|barred|forbidden)\s+from\s+(?:requiring|demanding|limiting|restricting)\b", re.I,
)
_PROVIDER_PUBLICATION_BAN_RE = re.compile(
    r"\b(?:provider|vendor)\s+(?:(?:shall|must|may|will|can)\s+not|cannot|is\s+prohibited\s+from)\s+"
    r"(?:publish\w*|disclos\w*|distribut\w*|shar(?:e|ing)|releas\w*)\b", re.I,
)


def benchmark_restriction_span(text: str) -> str | None:
    """Locate a publication ban or a consent condition in either order.

    Scope to the same clause as both publication and a benchmark subject. A direct ban
    takes priority over 'without consent', which otherwise indicates a buyer right.
    """
    for span in _fragments(text):
        if not (_BENCHMARK_SUBJECT_RE.search(span) and _PUBLISH_RE.search(span)):
            continue
        if _NO_PUBLICATION_APPROVAL_RE.search(span) or _PROVIDER_PUBLICATION_BAN_RE.search(span):
            continue
        if _PUBLICATION_BAN_RE.search(span):
            return span
        if _PERMISSION_CONDITION_RE.search(_UNCONDITIONAL_PERMISSION_RE.sub("", span)):
            return span
    return None


_VENDOR_OUTPUT_OWNERSHIP_RE = re.compile(
    r"\b(?:provider|vendor|company)\s+(?:retains?\s+joint\s+ownership\s+of|exclusively\s+owns|owns\s+all(?:\s+right,\s*title,\s*and\s*interest\s+in)?)\s+(?:all\s+)?(?:model\s+)?outputs?\b",
    re.IGNORECASE,
)

_CUSTOMER_OUTPUT_PROMISE_RE = re.compile(
    r"\bcustomer\s+(?:(?:exclusively\s+)?owns|retains?\s+all\s+right,\s*title,\s*and\s*interest\s+in|"
    r"retains?\s+sole\s+ownership\s+of)\s+(?:(?:all|the|its|generated|model|customer|resulting)\s+)*"
    r"(?:inputs?\s+and\s+)?outputs?\b",
    re.IGNORECASE,
)

_DATA_HOSTAGE_RE = re.compile(
    r"(?:"
    r"\bwithhold\s+(?:export|return|access)\s+of\s+customer\s+data\b[^.;]{0,120}?\b(?:disputed|paid\s+in\s+full|unpaid)|"
    r"\b(?:export|extraction|retrieval)\s+fee\s+of\s+\$[\d,]+|"
    r"\bdelete\s+all\s+customer\s+data\s+(?:immediately|[1-9])\s+days?\s+after\s+termination\b"
    r")",
    re.IGNORECASE,
)


_CUSTOMER_TERM = r'["“]?(?P<protected>customer\s+(?:data|content|information))\b["”]?'
_EXCLUDED_TERM = r'["“]?(?P<term>[\w-]+(?:\s+[\w-]+){0,4}?)\b["”]?'
_EXCLUSION_PATTERNS = (
    re.compile(rf"^{_EXCLUDED_TERM}\s+(?:is|are)\s+(?:expressly\s+)?excluded\s+from\s+{_CUSTOMER_TERM}", re.I),
    re.compile(
        rf"{_CUSTOMER_TERM}\s+"
        rf"(?:expressly\s+)?(?:excludes?|does\s+not\s+include)\s+{_EXCLUDED_TERM}(?=[.,;:\"”]|$)",
        re.I,
    ),
)
_TERM_PRIORITY_RE = re.compile(
    r"\b(?:prevails?|controls?|governs?|takes?\s+precedence)\s+over\b[^.;]{0,90}?\b(?:DPA|data\s+processing\s+(?:addendum|agreement))\b|"
    r"\b(?:supersedes?|overrides?)\s+(?:the\s+)?DPA\b|"
    r"\bnotwithstanding\s+(?:the\s+)?DPA\b(?:[^.;]|\.(?=\d)){0,105}?\b(?:controls?|governs?|prevails?|takes?\s+precedence)\b|"
    r"\bDPA\s+(?:is\s+)?(?:subordinate\s+to|overridden\s+by|subject\s+to|yields?\s+to)\s+(?:the\s+)?(?:Order\s+Form|MSA)\b",
    re.I,
)


def adverse_dpa_priority(text: str) -> bool:
    """An instrument displaces the DPA, including a numbered cross-reference."""
    return any(not re.search(r"\b(?:not|never)\s+$", text[:m.start()], re.I) for m in _TERM_PRIORITY_RE.finditer(text))


def customer_data_exclusion(text: str) -> re.Match[str] | None:
    return _EXCLUSION_PATTERNS[0].search(text) or _EXCLUSION_PATTERNS[1].search(text)


def _priority_rules(sentences: list[ClauseUnit], term: str) -> list[ClauseUnit]:
    # An Order Form can set the hierarchy generally, then apply it to the term
    # in the following sentence. Both provisions must be repaired together.
    return [s for s in sentences if adverse_dpa_priority(s.raw_text) and (
        term.casefold() in s.raw_text.casefold() or re.search(r"\b(?:Order\s+Form|MSA)\b", s.raw_text, re.I)
    )]


def _trace_excluded_term(sentences: list[ClauseUnit]) -> tuple[str, str, dict[str, ClauseUnit]] | None:
    """Join permission and priority by the actual excluded name, not document proximity."""
    for exclusion in sentences:
        if "exclud" not in exclusion.low_text and "does not include" not in exclusion.low_text:
            continue
        match = customer_data_exclusion(exclusion.raw_text)
        if not match:
            continue
        term, protected = match.group("term", "protected")
        alias = re.compile(rf"\b{re.escape(term)}\b", re.I)
        grant = next((
            s for s in sentences if alias.search(s.raw_text) and (
                training_grant_span(s.raw_text)
                or not _NEGATED_RETENTION_RE.search(s.low_text) and (
                    any(int(m.group(1)) for m in _ACTIVE_RETENTION_DAYS_RE.finditer(s.low_text))
                    or _ACTIVE_RETENTION_MONTHS_RE.search(s.low_text)
                )
            )
        ), None)
        if not grant:
            continue
        promise = next((s for s in sentences if protected.lower() in s.low_text and training_prohibition_span(s.raw_text)), None)
        priority = next(iter(_priority_rules(sentences, term)), None)
        spans = {"prohibition": promise, "exclusion": exclusion, "grant": grant, "override": priority}
        return term, protected, {role: unit for role, unit in spans.items() if unit}
    return None


def defined_term_conflict(text: str) -> dict[str, Any] | None:
    """Return source sentences and section labels for an exclusion used by a grant."""
    if not re.search(r"\b(?:exclud\w*|does\s+not\s+include)\b", text, re.I):
        return None
    sentences = [s for u in segment_contract_clauses(text) for s in _split_unit_sentences(u)]
    linked = _trace_excluded_term(sentences)
    if not linked:
        return None
    term, protected, spans = linked
    return {
        "term": term,
        "protected_term": protected,
        "priority_rules": [s.raw_text for s in _priority_rules(sentences, term)],
        **{role: spans[role].raw_text if role in spans else "" for role in ("prohibition", "exclusion", "grant", "override")},
        "sections": {role: unit.section_label for role, unit in spans.items()},
    }


def repair_linked_terms(text: str, linked: dict[str, Any]) -> str:
    """Edit operative spans in the original agreement. Keep definitions, headings and unrelated terms."""
    protected, term = linked["protected_term"], linked["term"]
    telemetry = "" if "telemetry" in term.lower() else " and diagnostic telemetry"
    replacement = f"{protected} includes {term}{telemetry}."
    edited = text.replace(linked["exclusion"], replacement, 1)
    edited = edited.replace(
        linked["grant"],
        f"{protected} shall be deleted immediately after each response and never used for model training or tuning.",
        1,
    )
    for index, rule in enumerate(linked["priority_rules"]):
        # Retain an introductory condition, but never a "notwithstanding DPA" exception.
        condition = re.match(r"(?:If these documents conflict|In the event of a conflict),\s*", rule, re.I)
        intro = condition[0] + "the" if condition else "The"
        priority = f"{intro} DPA controls over the MSA and the Order Form for {protected}."
        edited = edited.replace(rule, priority if not index else "", 1)
    return edited.strip()


def unchanged_linked_sections(source: str, revision: str, linked: dict[str, Any]) -> list[ClauseUnit]:
    """A partial redline cannot silently repeal a numbered grant, exclusion or override."""
    def heading(unit: ClauseUnit) -> str:
        m = re.match(_NUMBERED_SECTION, unit.section_label, re.I)
        return re.sub(r"\s+", "", m[0]).casefold() if m else ""

    edited = {heading(u) for u in segment_contract_clauses(revision)}
    operative = [linked["exclusion"], linked["grant"], *linked["priority_rules"]]
    return [
        u for u in segment_contract_clauses(source)
        if heading(u) and heading(u) not in edited and any(rule in u.raw_text for rule in operative)
    ]


def extract_all_risky_clauses_from_document(markdown_text: str) -> list[dict[str, Any]]:
    """Return all risky contract sections ranked by risk score (never picking synthetic upload headers or truncating mid-word)."""
    units = segment_contract_clauses(markdown_text)
    linked = defined_term_conflict(markdown_text)
    scored: list[tuple[int, int, ClauseUnit, str]] = []

    for idx, u in enumerate(units):
        low = u.low_text
        if len(u.raw_text) < 35:
            continue
        score = 0
        tag = "Contract Clause"
        if _DEF_EXCLUSION_RE.search(low) or training_grant_span(u.raw_text):
            score += 12
            tag = "Data & Model Training Carve-Out"
        if _OVERFLOW_FAIL_OPEN_RE.search(low):
            score += 12
            tag = "Upstream Fail-Open / Overflow Routing"
        if _UNILATERAL_URL_AMEND_RE.search(low) or _REVERSE_PRECEDENCE_RE.search(low) or _SCOPED_ONLY_PRECEDENCE_RE.search(low):
            score += 11
            tag = "Precedence & Unilateral Policy Update"
        if any(k in low for k in ("capped at 10%", "capped at 15%", "forfeited", "sole and exclusive remedy", "excluding all metered", "excluding metered", "as-available", "as available")):
            score += 10
            tag = "SLA Cap, Forfeiture & Sole Remedy"
        if any(k in low for k in ("automatically renews", "auto-renews", "renewal terms")) and any(k in low for k in ("90 days", "60 days", "24 month", "list prices", "list rates", "without cap", "without limit", "sole discretion", "non-refundable")):
            score += 10
            tag = "Auto-Renewal, Notice Cliff & Price Uplift"
        if _DATA_HOSTAGE_RE.search(low) or benchmark_restriction_span(low) or _VENDOR_OUTPUT_OWNERSHIP_RE.search(low):
            score += 9
            tag = "Post-Termination Export & Benchmark Gag"
        if any(k in low for k in ("limitation of liability", "aggregate cumulative liability", "aggregate liability", "consequential damages")):
            score += 9
            tag = "Liability Cap & Consequential Shield"
        if any(k in low for k in ("unaided memory", "residuals", "subpoena", "trade secrets, expire")):
            score += 9
            tag = "NDA Residuals & Trade Secret Sunset"
        if linked and linked["grant"] in u.raw_text:
            score, tag = 16, f"{linked['term']} retention or training grant"
        elif linked and linked["exclusion"] in u.raw_text:
            score, tag = 15, f"{linked['term']} exclusion"
        elif linked and linked["override"] and linked["override"] in u.raw_text:
            score, tag = 14, f"{linked['term']} precedence"
        elif linked and linked["prohibition"] and linked["prohibition"] in u.raw_text and not score:
            continue
        if any(k in low for k in ("personal data breach", "indefinitely", "new subprocessor", "add subprocessor")) and score == 0:
            score += 8
            tag = "DPA Subprocessors & Breach Clock"
        if score == 0 and any(k in low for k in ("retain", "train", "liability", "renew", "uptime", "service credit", "confidential")):
            score += 3

        if score > 0:
            scored.append((score, -idx, u, tag))

    scored.sort(reverse=True)
    results: list[dict[str, Any]] = []
    for score, _neg_idx, u, tag in scored[:8]:
        results.append(
            {
                "section_label": u.section_label,
                "tag": tag,
                "lines": f"L{u.start_line:04d}–L{u.end_line:04d}",
                "start_line": u.start_line,
                "end_line": u.end_line,
                "score": score,
                "clause_text": u.raw_text,
            }
        )
    return results


def _verify_uploaded_terms(
    document: str,
    doc_name: str,
    categories: dict[str, list[tuple[str, str, bool, ClauseUnit | None, ClauseUnit | None]]],
    *,
    priority_override: bool,
    unchecked_categories: list[str],
) -> dict[str, Any]:
    """Check only extracted terms. A missing duration must not become a 30-day allowance."""
    from carveout.policy_verifier import HAS_Z3, ClausePredicate, verify_clause_discrepancy

    digest = sha256_text(document)
    results = {}
    for category, dimensions in categories.items():
        claims, obligations = [], []
        for key, buyer_rule, expected, promise, adverse in dimensions:
            operative = adverse or promise
            if not operative:
                continue
            claims.append(ClausePredicate(
                obligation_id=f"buyer_{key}", category=category,
                doc=doc_name if promise else "buyer-requirements",
                doc_sha256=digest if promise else sha256_text(buyer_rule),
                start_line=promise.start_line if promise else 1,
                end_line=promise.end_line if promise else 1,
                verbatim_quote=promise.raw_text if promise else buyer_rule,
                **{key: expected},
            ))
            obligations.append(ClausePredicate(
                obligation_id=f"upload_{key}", category=category, doc=doc_name, doc_sha256=digest,
                start_line=operative.start_line, end_line=operative.end_line, verbatim_quote=operative.raw_text,
                overrides_explicitly=priority_override and category == "data_retention_and_training",
                **{key: not expected if adverse else expected},
            ))
        if obligations:
            results[category] = verify_clause_discrepancy(category, claims, obligations, require_z3=True)
    verdicts = {key: r["verdict"] for key, r in results.items()}
    # Commercial terms are identified by the document scan, but this upload
    # verifier cannot translate them into a formal SLA or renewal predicate.
    for key in unchecked_categories:
        verdicts[key] = "UNKNOWN"
    verdict = next((v for v in ("CONTRADICTION", "CARVE-OUT", "UNKNOWN", "CONSISTENT") if v in verdicts.values()), "OUT_OF_SCOPE")
    return {
        "z3_available": HAS_Z3,
        "z3_verified": verdict == "CONSISTENT",
        "z3_verdict": verdict,
        "z3_checker_agreement": bool(results) and all(r["checker_agreement"] for r in results.values()),
        "category_verdicts": verdicts,
        "unchecked_categories": unchecked_categories,
    }


def analyze_contract_document_deep(
    markdown_text: str,
    *,
    domain: str = "uploaded-contract.example",
    plan_tier: str = "Enterprise",
    doc_name: str = "00-uploaded-paper.md",
    verify_upload: bool = False,
) -> dict[str, Any]:
    """Perform deep sentence-level, cross-section conflict & commercial-quantity extraction on a contract document."""
    units = segment_contract_clauses(markdown_text)
    sentences: list[ClauseUnit] = []
    for u in units:
        sentences.extend(_split_unit_sentences(u))

    fallback_unit = units[0] if units else ClauseUnit(1, 1, "Document", (markdown_text or "").strip()[:240], "", "")
    full_norm = normalize_legal_numbers(markdown_text or "")
    full_low = full_norm.lower()

    # 1. Precedence & Unilateral Modification scan
    promise_amend_u: ClauseUnit | None = None
    full_prec_u: ClauseUnit | None = None
    reverse_prec_u: ClauseUnit | None = None
    scoped_prec_u: ClauseUnit | None = None
    unilateral_amend_u: ClauseUnit | None = None

    # 2. Data Retention, Training, Definition Carve-out & Overflow scan
    zdr_promise_u: ClauseUnit | None = None
    zdr_denied_u: ClauseUnit | None = None
    conditional_zdr_u: ClauseUnit | None = None
    indefinite_ret_u: ClauseUnit | None = None
    no_train_promise_u: ClauseUnit | None = None
    train_grant_u: ClauseUnit | None = None
    overflow_u: ClauseUnit | None = None
    retention_takeback_u: ClauseUnit | None = None
    max_active_ret_days: int | None = None
    max_active_ret_months: int | None = None
    trains_prompts = False
    trains_telemetry = False

    # 3. SLA scan
    sla_promise_u: ClauseUnit | None = None
    sla_takeback_u: ClauseUnit | None = None
    uptime_pct: float | None = None
    sla_efforts_only = False
    sla_credit_cap_pct: float | None = None
    sla_excludes_metered = False
    sla_includes_metered_explicit = False
    sla_excludes_upstream = False
    sla_claim_window_days: int | None = None
    sla_claim_window_unit: str | None = None
    sla_sole_remedy = False
    sla_chronic_termination_preserved = bool(
        re.search(
            r"\b(?:customer|either\s+party)\s+may\s+terminate\b[^.;]{0,95}?\b(?:chronic|repeated|multiple|(?:\d+|two|three|four|five)\s+outages|below\s+\d{2})",
            full_low,
        )
        and "barring termination" not in full_low
    )

    # 4. Renewal, Uplift & Data Hostage scan
    renewal_u: ClauseUnit | None = None
    uplift_u: ClauseUnit | None = None
    data_hostage_u: ClauseUnit | None = None
    non_refundable_u: ClauseUnit | None = None
    affirmative_exit_u: ClauseUnit | None = None
    renewal_term_months: int | None = None
    renewal_notice_days = 0
    renewal_notice_unit = "calendar_days"
    renewal_uplift_pct: float | None = None
    uncapped_uplift = False

    # 5. Output & Benchmark scan
    output_promise_u: ClauseUnit | None = None
    benchmark_promise_u: ClauseUnit | None = None
    benchmark_gag_u: ClauseUnit | None = None
    vendor_owns_outputs_u: ClauseUnit | None = None

    for s in sentences:
        low = s.low_text

        # Precedence & Amendment
        if (_MUTUAL_WRITTEN_AMEND_PROMISE_RE.search(low) or _NEGATED_UNILATERAL_MOD_RE.search(low)) and promise_amend_u is None:
            promise_amend_u = s
        if _REVERSE_PRECEDENCE_RE.search(low) and reverse_prec_u is None:
            reverse_prec_u = s
        elif _SCOPED_ONLY_PRECEDENCE_RE.search(low) and scoped_prec_u is None:
            scoped_prec_u = s
        elif _FULL_PRECEDENCE_RE.search(low) and full_prec_u is None:
            full_prec_u = s
        if _UNILATERAL_URL_AMEND_RE.search(low) and not _NEGATED_UNILATERAL_MOD_RE.search(low) and unilateral_amend_u is None:
            unilateral_amend_u = s

        # Data & Training promises vs takebacks (with strict negation and conditional guards)
        if _NEGATED_ZDR_RE.search(low):
            if zdr_denied_u is None:
                zdr_denied_u = s
        elif _CONDITIONAL_ZDR_RE.search(low):
            if conditional_zdr_u is None:
                conditional_zdr_u = s
        elif (
            _ZDR_PROMISE_RE.search(low)
            and (not _OVERFLOW_FAIL_OPEN_RE.search(low) or _NEGATED_FAIL_OPEN_RE.search(low))
            and zdr_promise_u is None
        ):
            zdr_promise_u = s

        if _INDEFINITE_RETENTION_RE.search(low) and not _NEGATED_RETENTION_RE.search(low) and indefinite_ret_u is None:
            indefinite_ret_u = s

        if no_train_promise_u is None and training_prohibition_span(s.raw_text):
            no_train_promise_u = s
            # Check if a signed superseding rider explicitly deletes/overrides an earlier online-terms training grant
            if train_grant_u is not None and s.start_line > train_grant_u.start_line and (
                full_prec_u is not None
                or "supersedes" in full_low
                or re.search(r"\b(?:provision|section|clause|paragraph)\s+\d+\s+is\s+(?:hereby\s+)?deleted\b", full_low)
            ) and (
                "under the online terms" in train_grant_u.low_text
                or re.search(r"\b(?:provision|section|clause|paragraph)\s+1\s+is\s+(?:hereby\s+)?deleted\b", full_low)
            ):
                train_grant_u = None
                trains_prompts = False
                trains_telemetry = False

        if _CUSTOMER_OUTPUT_PROMISE_RE.search(low) and output_promise_u is None:
            output_promise_u = s
        is_gag = benchmark_restriction_span(s.raw_text) is not None
        if not is_gag and re.search(r"\b(?:may|permitted\s+to|entitled\s+to)\s+publish\s+benchmark|\bunrestricted\s+benchmark\b", low) and benchmark_promise_u is None:
            benchmark_promise_u = s

        if training_grant_span(s.raw_text):
            if train_grant_u is None:
                train_grant_u = s
            if any(k in low for k in ("prompt", "input", "completion", "output", "customer data", "service data")):
                trains_prompts = True
            if any(k in low for k in ("telemetry", "diagnostic", "feedback", "error", "metadata", "service data", "usage")):
                trains_telemetry = True
            if not trains_prompts and not trains_telemetry:
                trains_prompts = True

        if _OVERFLOW_FAIL_OPEN_RE.search(low) and not _NEGATED_FAIL_OPEN_RE.search(low) and overflow_u is None:
            overflow_u = s

        if (
            not _POST_TERM_DELETE_CONTEXT_RE.search(low)
            and not _NEGATED_RETENTION_RE.search(low)
            and not _BILLING_RECORDS_RETENTION_RE.search(low)
        ):
            for m_ret in _ACTIVE_RETENTION_DAYS_RE.finditer(low):
                d_val = int(m_ret.group(1))
                if d_val > 0 and (max_active_ret_days is None or d_val > max_active_ret_days):
                    max_active_ret_days = d_val
                    retention_takeback_u = s
            for m_ret in _ACTIVE_RETENTION_MONTHS_RE.finditer(low):
                if int(m_ret.group(1)) > (max_active_ret_months or 0):
                    max_active_ret_months = int(m_ret.group(1))
                    retention_takeback_u = s

        # SLA
        if any(k in low for k in ("uptime", "availability", "service level", "service credit")):
            for m_up in re.finditer(r"(9\d(?:\.\d+)?|100(?:\.0+)?)%\s*(?:monthly\s+)?(?:uptime|availability)", low):
                val_up = float(m_up.group(1))
                if uptime_pct is None or val_up > uptime_pct:
                    uptime_pct = val_up
                    if sla_promise_u is None:
                        sla_promise_u = s
            if "commercially reasonable efforts" in low and ("uptime" in low or "availability" in low or "provide" in low):
                sla_efforts_only = True
                sla_takeback_u = sla_takeback_u or s

        if any(k in low for k in ("service credit", "credits", "downtime", "uptime", "outage", "unavailability")):
            m_cap = re.search(r"(?:capped\s+at|not\s+exceed|maximum[^.;]{0,45}?of)\s+(\d+(?:\.\d+)?)%", low)
            if m_cap:
                sla_credit_cap_pct = float(m_cap.group(1))
                sla_takeback_u = sla_takeback_u or s
            if re.search(r"\b(?:and|plus|including)\s+(?:all\s+)?(?:metered|token|gpu|usage)\b", low) and not re.search(
                r"\b(?:exclud\w+|outside|omitt\w+)\b[^.;]{0,65}?\b(?:metered|token|gpu|usage)\b", low
            ):
                sla_includes_metered_explicit = True
            elif re.search(r"\b(?:exclud\w+|outside|omitt\w+)\b[^.;]{0,65}?\b(?:metered|token|gpu|usage)\b", low) or (
                "base monthly seat fees" in low and not sla_includes_metered_explicit
            ):
                sla_excludes_metered = True
                sla_takeback_u = sla_takeback_u or s
            if re.search(r"\b(?:third[-\s]?party|upstream)[^.;]{0,65}?\b(?:exclud\w+|not\s+count|exempt)", low) or re.search(
                r"\bexclud\w+[^.;]{0,65}?\b(?:third[-\s]?party|upstream)", low
            ):
                sla_excludes_upstream = True
                sla_takeback_u = sla_takeback_u or s
            m_claim = re.search(r"\bwithin\s+(\d{1,3})\s+(?:(business|calendar)\s+)?days?\b", low)
            if m_claim and any(k in low for k in ("claim", "ticket", "request", "forfeit", "waive", "submitted", "filed")):
                sla_claim_window_days = int(m_claim.group(1))
                raw_unit = (m_claim.group(2) or "").lower()
                sla_claim_window_unit = (
                    "business_days" if raw_unit == "business" else ("calendar_days" if raw_unit == "calendar" else "days")
                )
                sla_takeback_u = sla_takeback_u or s
            if "sole and exclusive remedy" in low and not sla_chronic_termination_preserved:
                sla_sole_remedy = True
                sla_takeback_u = sla_takeback_u or s

        # Renewal & Price Uplift (strictly ignore invoice payment due days & late payment interest!)
        is_invoice_or_late_fee = any(
            k in low
            for k in (
                "invoices are due",
                "payment of undisputed invoices",
                "undisputed invoices",
                "invoice date",
                "after receipt",
                "late charge",
                "late fee",
                "overdue balance",
                "interest at",
            )
        )
        if not is_invoice_or_late_fee and any(
            k in low for k in ("renew", "non-renewal", "nonrenewal", "cancel", "expiration", "initial term")
        ):
            if re.search(r"\b(?:will\s+not|shall\s+not|does\s+not)\s+automatically\s+renew\b|\bcancel\s+at\s+any\s+time\b|\bcancel\s+anytime\b", low):
                affirmative_exit_u = affirmative_exit_u or s
            m_term_m = re.search(r"\b(\d{1,3})[\s-]*months?\s+(?:renewal\s+)?terms?\b", low)
            if m_term_m:
                renewal_term_months = max(renewal_term_months or 0, int(m_term_m.group(1)))
                renewal_u = renewal_u or s
            m_term_y = re.search(r"\b(?:successive\s+)?(\d{1,2}|one)[\s-]*years?\s+(?:renewal\s+)?(?:periods?|terms?)\b", low)
            if m_term_y:
                y_val = 1 if m_term_y.group(1) == "one" else int(m_term_y.group(1))
                renewal_term_months = max(renewal_term_months or 0, y_val * 12)
                renewal_u = renewal_u or s
            for m_not in re.finditer(
                r"(?:at\s+least\s+|notice\s+(?:of\s+)?|within\s+|provides?\s+|gives?\s+|delivers?\s+|sends?\s+)?"
                r"(\d{1,3})\s+(?:(calendar|business)\s+)?days?(?:'|’)?\s+"
                r"(?:prior|before|in\s+advance|(?:prior\s+|advance\s+)?(?:written\s+)?notice(?:\s+of\s+(?:non[-\s]?renewal|termination|cancellation))?)",
                low,
            ):
                nd = int(m_not.group(1))
                if nd > renewal_notice_days:
                    renewal_notice_days = nd
                    u_tok = (m_not.group(2) or "").lower()
                    renewal_notice_unit = "business_days" if u_tok == "business" else "calendar_days"
                    renewal_u = s
                    affirmative_exit_u = affirmative_exit_u or s

        if re.search(r"\b(?:all\s+(?:prepaid\s+)?fees\s+are\s+(?:strictly\s+)?non[-\s]?refundable|strictly\s+non[-\s]?refundable)\b", low):
            non_refundable_u = non_refundable_u or s

        if not is_invoice_or_late_fee and any(k in low for k in ("upon each renewal", "renewal", "increase", "subscription fees", "usage fees", "pricing")):
            if any(
                k in low
                for k in (
                    "then-current list",
                    "without cap",
                    "without limit",
                    "sole discretion",
                    "at its discretion",
                    "whichever is greater",
                )
            ) and any(k in low for k in ("fee", "price", "rate", "increase", "raise")):
                uncapped_uplift = True
                uplift_u = uplift_u or s
            for m_up_pct in re.finditer(r"\b(?:increase|raise|uplift|adjust)[^.;]{0,75}?\b(\d+(?:\.\d+)?)%", low):
                up_v = float(m_up_pct.group(1))
                if renewal_uplift_pct is None or up_v > renewal_uplift_pct:
                    renewal_uplift_pct = up_v
                    uplift_u = uplift_u or s

        if _DATA_HOSTAGE_RE.search(low) and data_hostage_u is None:
            data_hostage_u = s

        # Output & Benchmarks
        if is_gag and benchmark_gag_u is None:
            benchmark_gag_u = s
        if _VENDOR_OUTPUT_OWNERSHIP_RE.search(low) and vendor_owns_outputs_u is None:
            vendor_owns_outputs_u = s

    # A defined-term exception is operative only if the grant uses the excluded term.
    linked = _trace_excluded_term(sentences)

    has_effective_precedence = (
        full_prec_u is not None
        and reverse_prec_u is None
        and scoped_prec_u is None
        and unilateral_amend_u is None
        and not (linked and "override" in linked[2])
    )
    has_overflow = overflow_u is not None
    has_any_training = trains_prompts or trains_telemetry
    has_indefinite_ret = indefinite_ret_u is not None
    has_zdr_denied = zdr_denied_u is not None
    has_conditional_zdr = conditional_zdr_u is not None
    has_zdr_clean = (
        zdr_promise_u is not None
        and not has_zdr_denied
        and not has_conditional_zdr
        and not has_indefinite_ret
        and not has_any_training
        and not has_overflow
        and (max_active_ret_days in (None, 0))
        and max_active_ret_months is None
        and reverse_prec_u is None
    )
    effective_ret_days: int | None = (
        0 if has_zdr_clean else (3650 if (has_indefinite_ret and max_active_ret_days is None) else max_active_ret_days)
    )
    training_addressed = bool(no_train_promise_u is not None or has_any_training)

    detected_conflicts: list[dict[str, Any]] = []

    def _redline_target_for(t_u: ClauseUnit, p_u: ClauseUnit | None = None) -> str:
        if p_u is not None and p_u.start_line == t_u.start_line:
            return t_u.raw_text
        parent = next((sec for sec in units if sec.start_line == t_u.start_line and sec.end_line == t_u.end_line), None)
        if parent is not None and len(parent.raw_text) <= 1400:
            return parent.raw_text
        return t_u.raw_text

    def _pick_distinct_pair(
        promise_cand: ClauseUnit | None,
        takeback_cand: ClauseUnit | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        p_u = promise_cand or takeback_cand or fallback_unit
        t_u = takeback_cand or promise_cand or fallback_unit
        # A different line is not evidence of a promise. A single relevant
        # passage can support both fields and is displayed once in the UI.
        return p_u.to_citation(doc_name), t_u.to_citation(doc_name)

    def _optional_promise_span(promise_cand: ClauseUnit | None, takeback_cand: ClauseUnit) -> dict[str, Any] | None:
        if promise_cand is None:
            return None
        if promise_cand.raw_text.strip() == takeback_cand.raw_text.strip():
            return None
        return promise_cand.to_citation(doc_name)

    # --- Build Axis 1: DATA_RETENTION_AND_TRAINING ---
    data_promise = zdr_promise_u or no_train_promise_u
    data_takeback = (
        train_grant_u
        or overflow_u
        or indefinite_ret_u
        or zdr_denied_u
        or conditional_zdr_u
        or retention_takeback_u
        or reverse_prec_u
    )
    data_fd, data_gv = _pick_distinct_pair(data_promise, data_takeback)

    if linked:
        term, protected, spans = linked
        grant = spans["grant"]
        promise = spans.get("prohibition")
        exclusion = spans["exclusion"]
        priority = spans.get("override")
        data_fd = (promise or exclusion).to_citation(doc_name)
        data_gv = grant.to_citation(doc_name)
        zdr_grade, zdr_status = "D", "DEFINITION_CARVEOUT"
        detail: list[str] = []
        if promise:
            detail.append(f"{promise.section_label} bars training on {protected}.")
        detail.append(f"{exclusion.section_label} excludes {term} from {protected}.")
        permissions: list[str] = []
        months = _ACTIVE_RETENTION_MONTHS_RE.search(grant.low_text)
        days = _ACTIVE_RETENTION_DAYS_RE.search(grant.low_text)
        if months or days:
            duration = f"{months.group(1)} months" if months else f"{days.group(1)} days"
            permissions.append(f"retention for {duration}")
        if training_grant_span(grant.raw_text):
            permissions.append("shared model tuning" if "shared" in grant.low_text else "model training")
        detail.append(f"{grant.section_label} permits {' and '.join(permissions)} for {term}.")
        if priority:
            detail.append(f"{priority.section_label} gives the exception priority over the DPA.")
        zdr_reality = " ".join(detail)
        # Preserve the surrounding agreement when handing a private conflict
        # to the workbench. The preview header is never contract language.
        body = markdown_text.partition("\n\n")[2] if markdown_text.startswith("# Uploaded Negotiable Paper:") else markdown_text
        if priority:
            rules = _priority_rules(sentences, term)
            if len(rules) > 1 and rules[0].section_label == rules[-1].section_label:
                section = next((u for u in units if u.section_label == priority.section_label
                                and all(r.raw_text in u.raw_text for r in rules)), None)
                if section:
                    priority = spans["override"] = section
        detected_conflicts.append({
            "id": "definition_service_data_carveout" if term.lower() == "service data" else "defined_term_carveout",
            "axis": "DATA_RETENTION_AND_TRAINING",
            "title": f"{term} excluded from {protected}",
            "promise_span": _optional_promise_span(promise, grant),
            "exclusion_span": exclusion.to_citation(doc_name),
            "takeback_span": data_gv,
            "override_span": priority.to_citation(doc_name) if priority else None,
            "trace": [{"role": role, **s.to_citation(doc_name)} for role, s in spans.items()],
            "business_damage": zdr_reality,
            "clause_to_redline": body.strip(),
        })
    elif train_grant_u:
        zdr_grade, zdr_status = "D", "DEFINITION_CARVEOUT"
        data_gv = train_grant_u.to_citation(doc_name)
        permission = "the sale of customer data" if "sell " in train_grant_u.low_text else "model training"
        zdr_reality = f"{train_grant_u.section_label} permits {permission}."
        if retention_takeback_u:
            duration = f"{max_active_ret_months} months" if max_active_ret_months else f"{max_active_ret_days} days"
            zdr_reality += f" {retention_takeback_u.section_label} allows retention for {duration}."
        detected_conflicts.append({
            "id": "direct_training_or_retention_grant",
            "axis": "DATA_RETENTION_AND_TRAINING",
            "title": f"Permission for {permission}",
            "promise_span": _optional_promise_span(data_promise, train_grant_u),
            "takeback_span": data_gv,
            "business_damage": zdr_reality,
            "clause_to_redline": _redline_target_for(train_grant_u, data_promise),
        })
    elif has_overflow:
        zdr_grade, zdr_status = "D", "DEFINITION_CARVEOUT"
        p_u = zdr_promise_u or no_train_promise_u
        t_u = overflow_u or fallback_unit
        if p_u is not None:
            data_fd = p_u.to_citation(doc_name)
        data_gv = t_u.to_citation(doc_name)
        ret_note = f" (retaining payloads up to {max_active_ret_days} days)" if max_active_ret_days else ""
        zdr_reality = (
            f"{(p_u or t_u).section_label} promises Zero Data Retention on primary nodes, while {t_u.section_label} fails open "
            f"during capacity spikes to unattested upstream providers under standard logging policies{ret_note}."
        )
        detected_conflicts.append(
            {
                "id": "router_overflow_fail_open",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "title": "Zero-Retention Promise Undercut by Capacity-Spike Failover to Logging Providers",
                "promise_span": _optional_promise_span(p_u, t_u),
                "takeback_span": data_gv,
                "business_damage": (
                    f"Traffic spikes silently route live prompts to overflow hosts without ZDR attestations{ret_note}."
                ),
                "clause_to_redline": _redline_target_for(t_u, p_u),
            }
        )
    elif has_zdr_denied or has_indefinite_ret:
        zdr_grade, zdr_status = "D", "DEFINITION_CARVEOUT"
        t_u = indefinite_ret_u or zdr_denied_u or fallback_unit
        data_gv = t_u.to_citation(doc_name)
        parts_den: list[str] = []
        if has_zdr_denied:
            parts_den.append("expressly denies Zero Data Retention")
        if has_indefinite_ret:
            parts_den.append("permits indefinite archival of requests")
        zdr_reality = "This contract " + " and ".join(parts_den) + (
            "; model-training rights are not prohibited in this excerpt." if not no_train_promise_u else "."
        )
        detected_conflicts.append(
            {
                "id": "zdr_denied_or_indefinite_archival",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "title": "Zero Data Retention Denied or Indefinite Request Archival",
                "promise_span": _optional_promise_span(data_promise, t_u),
                "takeback_span": data_gv,
                "business_damage": "Requests are excluded from Zero Data Retention and may be archived indefinitely.",
                "clause_to_redline": _redline_target_for(t_u, data_promise),
            }
        )
    elif has_conditional_zdr:
        zdr_grade, zdr_status = "C", "TIER_GATED_CARVEOUT"
        t_u = conditional_zdr_u or fallback_unit
        data_gv = t_u.to_citation(doc_name)
        zdr_reality = (
            "Zero Data Retention is gated behind an optional paid add-on or separate unexecuted enterprise amendment; "
            "current terms do not establish active 0-day retention until that amendment is countersigned."
        )
    elif has_zdr_clean:
        zdr_grade, zdr_status = "A+" if no_train_promise_u is not None else "A", "ALIGNED_A_PLUS"
        zdr_reality = (
            "The text requires immediate deletion and prohibits model training on customer data."
            if no_train_promise_u is not None
            else "The text requires immediate deletion. It does not address model training."
        )
    elif max_active_ret_months is not None:
        zdr_grade, zdr_status = "C", "TIER_GATED_CARVEOUT"
        zdr_reality = f"These terms allow retention for {max_active_ret_months} months."
    elif no_train_promise_u is not None and (max_active_ret_days or 0) == 0:
        zdr_grade, zdr_status = "B", "TIER_GATED_CARVEOUT"
        zdr_reality = "These terms bar model training on Customer Data, while an active 0-day deletion bound is not specified."
    elif (max_active_ret_days or 0) > 0:
        zdr_grade = "C" if (max_active_ret_days or 0) > 30 else "B"
        zdr_status = "TIER_GATED_CARVEOUT"
        zdr_reality = f"These terms permit retaining operational or request logs for up to {max_active_ret_days} days."
    else:
        zdr_grade, zdr_status = "UNVERIFIED", "DOC_GATED_BEHIND_CLICKWRAP"
        zdr_reality = "Data retention windows and AI model-training rules are not addressed in this excerpt."

    if reverse_prec_u is not None or scoped_prec_u is not None:
        prec_bad_u = reverse_prec_u or scoped_prec_u or fallback_unit
        prec_prom_u = full_prec_u or no_train_promise_u or zdr_promise_u
        detected_conflicts.append(
            {
                "id": "precedence_trap",
                "axis": "DATA_RETENTION_AND_TRAINING",
                "title": (
                    "Order of Precedence Lets Online Terms Override Signed Paper"
                    if reverse_prec_u is not None
                    else "Order Form Precedence Restricted to Pricing Only"
                ),
                "promise_span": _optional_promise_span(prec_prom_u, prec_bad_u),
                "takeback_span": prec_bad_u.to_citation(doc_name),
                "business_damage": (
                    f"{prec_bad_u.section_label} lets hyperlinked online terms override negotiated data and privacy protections."
                ),
                "clause_to_redline": _redline_target_for(prec_bad_u, prec_prom_u),
            }
        )

    # --- Build Axis 2: SLA_EFFECTIVE_PAYOUT ---
    has_sla_gutted = bool(
        (sla_credit_cap_pct is not None and sla_credit_cap_pct <= 25.0)
        or sla_excludes_metered
        or sla_excludes_upstream
        or (sla_claim_window_days is not None and sla_claim_window_days < 15)
        or sla_sole_remedy
        or (uptime_pct is not None and sla_efforts_only)
    )
    sla_fd, sla_gv = _pick_distinct_pair(sla_promise_u, sla_takeback_u)
    if uptime_pct is not None and has_sla_gutted:
        sla_status, sla_grade = "FORMULA_CAP_ZEROED", "D"
        traps_desc: list[str] = []
        if sla_efforts_only:
            traps_desc.append("qualifies uptime as 'commercially reasonable efforts'")
        if sla_credit_cap_pct is not None:
            traps_desc.append(f"caps credits at {sla_credit_cap_pct:g}% of monthly fees")
        if sla_excludes_metered:
            traps_desc.append("excludes metered API/GPU usage from the credit base")
        if sla_excludes_upstream:
            traps_desc.append("excludes upstream cloud/LLM provider outages")
        if sla_claim_window_days is not None and sla_claim_window_days < 15:
            unit_lbl = "business days" if sla_claim_window_unit == "business_days" else ("calendar days" if sla_claim_window_unit == "calendar_days" else "days")
            traps_desc.append(f"requires credit claims within {sla_claim_window_days} {unit_lbl}")
        if sla_sole_remedy:
            traps_desc.append("bars termination via a sole-and-exclusive-remedy clause")
        sla_reality = f"Commits to {uptime_pct:g}% uptime while fine print " + ", ".join(traps_desc) + "."
        if sla_takeback_u is not None:
            detected_conflicts.append(
                {
                    "id": "sla_gutted_by_caps_and_forfeiture",
                    "axis": "SLA_EFFECTIVE_PAYOUT",
                    "title": f"{uptime_pct:g}% Uptime Promise Gutted by Credit Cap & Forfeiture Fine Print",
                    "promise_span": _optional_promise_span(sla_promise_u, sla_takeback_u),
                    "takeback_span": sla_gv,
                    "business_damage": (
                        f"Even in a total multi-day outage, the SLA {', '.join(traps_desc[:3])}."
                    ),
                    "clause_to_redline": _redline_target_for(sla_takeback_u, sla_promise_u),
                }
            )
    elif uptime_pct is not None and uptime_pct >= 99.9:
        sla_status, sla_grade = "ALIGNED_A_PLUS", "A"
        sla_reality = f"Commits to {uptime_pct:g}% monthly uptime without metered-fee exclusion or <15-day forfeiture."
    else:
        sla_status, sla_grade = "DOC_GATED_BEHIND_CLICKWRAP", "UNVERIFIED"
        sla_reality = "Uptime SLA commitments and service-credit schedules are not addressed in this excerpt."

    # --- Build Axis 3: EXIT_AND_RENEWAL_LOCK ---
    has_exit_trap = bool(
        renewal_notice_days > 30
        or (renewal_term_months is not None and renewal_term_months > 12)
        or uncapped_uplift
        or (renewal_uplift_pct is not None and renewal_uplift_pct > 5.0)
        or unilateral_amend_u is not None
        or data_hostage_u is not None
        or non_refundable_u is not None
    )
    exit_takeback = unilateral_amend_u or renewal_u or uplift_u or data_hostage_u or non_refundable_u
    exit_promise = promise_amend_u or full_prec_u or affirmative_exit_u
    exit_fd, exit_gv = _pick_distinct_pair(exit_promise, exit_takeback)
    if has_exit_trap:
        exit_status, exit_grade = "NOTICE_RATCHET_LOCK", "D" if (unilateral_amend_u or data_hostage_u or renewal_notice_days >= 60 or uncapped_uplift) else "C"
        exit_parts: list[str] = []
        if unilateral_amend_u is not None:
            exit_parts.append("permits unilateral online policy updates at Vendor's sole discretion upon continued use")
            p_cand = exit_promise or (units[0] if len(units) >= 2 and units[0].start_line != unilateral_amend_u.start_line else None)
            detected_conflicts.append(
                {
                    "id": "unilateral_url_policy_amendment",
                    "axis": "EXIT_AND_RENEWAL_LOCK",
                    "title": "Unilateral Website Policy Modification Overrides Negotiated Terms",
                    "promise_span": _optional_promise_span(p_cand, unilateral_amend_u),
                    "takeback_span": unilateral_amend_u.to_citation(doc_name),
                    "business_damage": "Vendor can rewrite incorporated privacy or retention rules mid-term by posting an updated URL.",
                    "clause_to_redline": _redline_target_for(unilateral_amend_u, p_cand),
                }
            )
        if renewal_notice_days > 30 or (renewal_term_months or 0) > 12:
            term_s = f"{renewal_term_months}-month auto-renewal" if renewal_term_months else "auto-renewal"
            n_unit = "business days" if renewal_notice_unit == "business_days" else "days"
            exit_parts.append(f"locks in {term_s} unless cancelled {renewal_notice_days} {n_unit} in advance")
        if uncapped_uplift:
            exit_parts.append("allows uncapped renewal fee increases to list rates")
        elif renewal_uplift_pct is not None and renewal_uplift_pct > 5.0:
            exit_parts.append(f"allows {renewal_uplift_pct:g}% renewal fee uplift")
        if non_refundable_u is not None:
            exit_parts.append("makes all fees non-refundable")
        if data_hostage_u is not None:
            exit_parts.append("allows withholding post-termination data export or deleting data within 7 days")
            detected_conflicts.append(
                {
                    "id": "renewal_and_data_hostage",
                    "axis": "EXIT_AND_RENEWAL_LOCK",
                    "title": "Auto-Renewal Lock-In, Price Escalation & Post-Termination Data Withholding",
                    "promise_span": _optional_promise_span(renewal_u, data_hostage_u),
                    "takeback_span": data_hostage_u.to_citation(doc_name),
                    "business_damage": "Vendor can raise renewal fees without cap and hold Customer Data export hostage during any billing dispute.",
                    "clause_to_redline": _redline_target_for(data_hostage_u, renewal_u),
                }
            )
        elif renewal_u is not None or uplift_u is not None:
            t_ren = uplift_u or renewal_u or fallback_unit
            detected_conflicts.append(
                {
                    "id": "autorenewal_notice_and_uplift",
                    "axis": "EXIT_AND_RENEWAL_LOCK",
                    "title": "Auto-Renewal Notice Cliff & Renewal Price Escalator",
                    "promise_span": _optional_promise_span(renewal_u if t_ren != renewal_u else full_prec_u, t_ren),
                    "takeback_span": t_ren.to_citation(doc_name),
                    "business_damage": "Missing the advance notice deadline locks in automatic renewal commitment or renewal price increases.",
                    "clause_to_redline": _redline_target_for(t_ren, full_prec_u),
                }
            )
        exit_reality = "This contract " + "; ".join(exit_parts) + "."
    elif affirmative_exit_u is not None or promise_amend_u is not None:
        exit_status, exit_grade = "ALIGNED_A_PLUS", "A"
        exit_reality = (
            f"These terms specify {renewal_notice_days}-day cancellation notice without uncapped uplift or unilateral URL modification."
            if renewal_notice_days > 0
            else "These terms forbid automatic renewal or require mutual written amendment without >30-day lock-in."
        )
    else:
        exit_status, exit_grade = "DOC_GATED_BEHIND_CLICKWRAP", "UNVERIFIED"
        exit_reality = "Auto-renewal notice windows and cancellation terms are not addressed in this excerpt."

    # --- Build Axis 4: OUTPUT_AND_BENCHMARK_RIGHTS ---
    out_takeback = vendor_owns_outputs_u or benchmark_gag_u
    out_promise = (benchmark_promise_u or output_promise_u) if benchmark_gag_u else (output_promise_u or benchmark_promise_u)
    out_fd, out_gv = _pick_distinct_pair(out_promise, out_takeback)
    if vendor_owns_outputs_u is not None:
        out_status, out_grade = "WEIGHT_OWNERSHIP_RETAINED", "D"
        out_reality = f"{vendor_owns_outputs_u.section_label} assigns joint or vendor ownership over generated Outputs."
        detected_conflicts.append(
            {
                "id": "output_ownership_takeback",
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "title": "Output Ownership Diluted or Retained by Vendor",
                "promise_span": _optional_promise_span(out_promise, vendor_owns_outputs_u),
                "takeback_span": vendor_owns_outputs_u.to_citation(doc_name),
                "business_damage": "Vendor retains joint or exclusive ownership over model outputs generated from Customer Data.",
                "clause_to_redline": _redline_target_for(vendor_owns_outputs_u, out_promise),
            }
        )
    elif benchmark_gag_u is not None:
        out_status, out_grade = "BENCHMARK_OR_DISTILLATION_GAG", "C"
        conditional = bool(re.search(rf"\b{_PERMISSION}\b", benchmark_gag_u.low_text))
        out_reality = (
            "The clause requires permission to publish benchmark results."
            if conditional else "The clause prohibits publication of benchmark results."
        )
        detected_conflicts.append(
            {
                "id": "benchmark_publication_gag",
                "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
                "title": "Permission required to publish benchmarks" if conditional else "Benchmark publication prohibited",
                "promise_span": _optional_promise_span(out_promise, benchmark_gag_u),
                "takeback_span": benchmark_gag_u.to_citation(doc_name),
                "business_damage": out_reality,
                "clause_to_redline": _redline_target_for(benchmark_gag_u, out_promise),
            }
        )
    elif out_promise is not None:
        out_status, out_grade = "ALIGNED_A_PLUS", "A+"
        if benchmark_promise_u and output_promise_u:
            out_gv = benchmark_promise_u.to_citation(doc_name)
            out_reality = "The customer owns the outputs and may publish benchmarks."
        elif benchmark_promise_u:
            out_reality = "The customer may publish benchmarks. Output ownership is unverified."
        else:
            out_reality = "The customer owns the outputs. Benchmark publication rights are unverified."
    else:
        out_status, out_grade = "DOC_GATED_BEHIND_CLICKWRAP", "UNVERIFIED"
        out_reality = "Output ownership and benchmark publication rights are not addressed in this excerpt."

    # --- Build Axis 5: PRE_CONSENT_WIRE_DIFF ---
    wire_cit = fallback_unit.to_citation(doc_name)

    # Overall worst grade across addressed contract axes (or UNVERIFIED when zero checked axes are addressed)
    four_axes = [
        (zdr_grade, zdr_status),
        (sla_grade, sla_status),
        (exit_grade, exit_status),
        (out_grade, out_status),
    ]
    addressed_axes = [(g, st) for (g, st) in four_axes if g != "UNVERIFIED"]
    if not addressed_axes:
        worst_ax = (2, "UNVERIFIED", "DOC_GATED_BEHIND_CLICKWRAP")
    else:
        grade_rank = {"D": 4, "C": 3, "B": 2, "A": 1, "A+": 0}
        worst_ax = max(
            [(grade_rank.get(g, 2), g, st) for (g, st) in addressed_axes],
            key=lambda x: x[0],
        )

    sla_witness: dict[str, Any] = {
        "sla_committed": bool(uptime_pct is not None and not sla_efforts_only),
        "enterprise_order_scoped": False,
        "uptime_pct": uptime_pct,
        "credit_cap_pct": sla_credit_cap_pct,
        "fee_pool_includes_token_usage": sla_includes_metered_explicit or (uptime_pct is not None and not sla_excludes_metered),
        "excludes_upstream_provider_fault": sla_excludes_upstream,
        "claim_window_days": sla_claim_window_days,
        "claim_window_unit": sla_claim_window_unit,
        "claim_window_business_days": sla_claim_window_days if sla_claim_window_unit in ("business_days", None) else None,
        "claim_window_calendar_days": sla_claim_window_days if sla_claim_window_unit == "calendar_days" else None,
        "sole_and_exclusive_remedy": sla_sole_remedy,
        "chronic_outage_termination_preserved": sla_chronic_termination_preserved,
    }
    if sla_credit_cap_pct is not None and sla_status == "FORMULA_CAP_ZEROED":
        sla_witness["credit_cap_fraction"] = round(sla_credit_cap_pct / 100.0, 4)

    axes = [
        {
            "axis": "DATA_RETENTION_AND_TRAINING",
            "status": zdr_status,
            "grade": zdr_grade,
            "headline_claim": data_fd["quote"],
            "governing_reality": zdr_reality,
            "witness": {
                "zdr_available": has_zdr_clean,
                "zdr_expressly_denied": has_zdr_denied,
                "zdr_requires_separate_amendment": has_conditional_zdr,
                "indefinite_retention": has_indefinite_ret,
                "max_retention_days": effective_ret_days,
                "max_retention_months": max_active_ret_months,
                "ml_training_on_prompts": trains_prompts,
                "ml_training_on_telemetry": trains_telemetry,
                "ml_training_unspecified": not training_addressed,
                "fail_open_unattested_upstream_routing": has_overflow,
                "definition_carveout": bool(linked),
                "defined_term": linked[0] if linked else None,
                "protected_term": linked[1] if linked else None,
                "precedence_override": bool(linked and "override" in linked[2]),
            },
            "front_door_citation": data_fd,
            "governing_citation": data_gv,
        },
        {
            "axis": "SLA_EFFECTIVE_PAYOUT",
            "status": sla_status,
            "grade": sla_grade,
            "headline_claim": sla_fd["quote"],
            "governing_reality": sla_reality,
            "witness": sla_witness,
            "front_door_citation": sla_fd,
            "governing_citation": sla_gv,
        },
        {
            "axis": "EXIT_AND_RENEWAL_LOCK",
            "status": exit_status,
            "grade": exit_grade,
            "headline_claim": exit_fd["quote"],
            "governing_reality": exit_reality,
            "witness": {
                "self_serve_cancel_anytime": bool(affirmative_exit_u is not None and not has_exit_trap and renewal_notice_days == 0),
                "enterprise_notice_days": renewal_notice_days,
                "notice_day_unit": renewal_notice_unit,
                "renewal_term_months": renewal_term_months,
                "renewal_uplift_pct": renewal_uplift_pct,
                "uncapped_price_uplift": uncapped_uplift,
                "non_refundable_fees": non_refundable_u is not None,
                "unilateral_url_amendment": unilateral_amend_u is not None,
                "post_termination_data_hostage": data_hostage_u is not None,
            },
            "front_door_citation": exit_fd,
            "governing_citation": exit_gv,
        },
        {
            "axis": "OUTPUT_AND_BENCHMARK_RIGHTS",
            "status": out_status,
            "grade": out_grade,
            "headline_claim": out_fd["quote"],
            "governing_reality": out_reality,
            "witness": {
                "owns_outputs": True if output_promise_u is not None else (False if vendor_owns_outputs_u is not None else None),
                "can_publish_benchmarks": False if benchmark_gag_u else (True if benchmark_promise_u else None),
                "can_publish_benchmarks_without_consent": False if benchmark_gag_u else (True if benchmark_promise_u else None),
            },
            "front_door_citation": out_fd,
            "governing_citation": out_gv,
        },
        {
            "axis": "PRE_CONSENT_WIRE_DIFF",
            "status": "DOC_GATED_BEHIND_CLICKWRAP",
            "grade": "UNVERIFIED",
            "headline_claim": "Contract text excerpt only (no live browser or .har capture attached).",
            "governing_reality": "Contract prose alone cannot verify pre-consent website trackers; run a live domain check or attach a .har capture.",
            "witness": {"subprocessor_schedule_public": "subprocessor" in full_low, "har_upload_supported": True, "wire_observed": False},
            "front_door_citation": wire_cit,
            "governing_citation": wire_cit,
        },
    ]

    verification = {}
    if verify_upload:
        verification = _verify_uploaded_terms(markdown_text, doc_name, {
            "data_retention_and_training": [
                ("permits_training", "No training on customer data.", False, no_train_promise_u, train_grant_u),
                ("permits_retention_above_zero", "Delete customer data immediately.", False, zdr_promise_u,
                 retention_takeback_u or indefinite_ret_u or zdr_denied_u or conditional_zdr_u or overflow_u),
            ],
            "output_and_ip_rights": [
                ("customer_owns_outputs", "Customer owns outputs.", True, output_promise_u, vendor_owns_outputs_u),
                ("has_benchmark_or_distillation_gag", "Customer may publish benchmarks without approval.",
                 False, benchmark_promise_u, benchmark_gag_u),
            ],
        }, priority_override=bool(linked and "override" in linked[2]), unchecked_categories=[
            key for key, grade in (("sla_and_liability", sla_grade), ("renewal_and_term_changes", exit_grade))
            if grade != "UNVERIFIED"
        ])
    return {
        **({"z3_verification": verification} if verify_upload else {}),
        "display_name": domain.split(".")[0].capitalize() if domain and not domain.endswith(".example") else "Uploaded Contract",
        "overall_grade": worst_ax[1],
        "overall_status": worst_ax[2],
        "axes": axes,
        "detected_conflicts": detected_conflicts,
        "risky_clauses": extract_all_risky_clauses_from_document(markdown_text),
        "precedence_flags": {
            "has_full_precedence_override": has_effective_precedence,
            "reverse_online_prevails": reverse_prec_u is not None,
            "scoped_precedence_only": scoped_prec_u is not None,
            "unilateral_url_amendment": unilateral_amend_u is not None,
            "reverse_precedence_citation": reverse_prec_u.to_citation(doc_name) if reverse_prec_u else None,
            "scoped_precedence_citation": scoped_prec_u.to_citation(doc_name) if scoped_prec_u else None,
            "unilateral_amend_citation": unilateral_amend_u.to_citation(doc_name) if unilateral_amend_u else None,
            "full_precedence_citation": full_prec_u.to_citation(doc_name) if full_prec_u else None,
        },
    }
