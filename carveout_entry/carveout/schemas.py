"""Strictly typed 5-axis schemas, SSL-Labs grade mapping, and Evidence-Scoped Neutral Reporting filter.

All five audit axes reduce to canonical, machine-checkable witnesses (ints,
booleans, ISO-8601 dates, quantized ``Decimal`` strings, and sorted eTLD+1
lists) with explicit silence defaults and zero subjective 'fairness' scoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import re
from typing import Any, Literal

from carveout.trackers import audit_pre_consent_har, extract_etld_plus_one


AuditAxis = Literal[
    "DATA_RETENTION_AND_TRAINING",
    "SLA_EFFECTIVE_PAYOUT",
    "EXIT_AND_RENEWAL_LOCK",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
    "PRE_CONSENT_WIRE_DIFF",
]

AUDIT_AXES: tuple[AuditAxis, ...] = (
    "DATA_RETENTION_AND_TRAINING",
    "SLA_EFFECTIVE_PAYOUT",
    "EXIT_AND_RENEWAL_LOCK",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
    "PRE_CONSENT_WIRE_DIFF",
)

FindingStatus = Literal[
    "ALIGNED_A_PLUS",
    "TIER_GATED_CARVEOUT",
    "DEFINITION_CARVEOUT",
    "FORMULA_CAP_ZEROED",
    "NOTICE_RATCHET_LOCK",
    "BENCHMARK_OR_DISTILLATION_GAG",
    "WEIGHT_OWNERSHIP_RETAINED",
    "PRE_CONSENT_BEACON",
    "NO_SLA_COMMITTED",
    "DOC_GATED_BEHIND_CLICKWRAP",
]

VALID_STATUSES: frozenset[str] = frozenset(
    {
        "ALIGNED_A_PLUS",
        "TIER_GATED_CARVEOUT",
        "DEFINITION_CARVEOUT",
        "FORMULA_CAP_ZEROED",
        "NOTICE_RATCHET_LOCK",
        "BENCHMARK_OR_DISTILLATION_GAG",
        "WEIGHT_OWNERSHIP_RETAINED",
        "PRE_CONSENT_BEACON",
        "NO_SLA_COMMITTED",
        "DOC_GATED_BEHIND_CLICKWRAP",
    }
)

CARVEOUT_STATUSES: frozenset[str] = VALID_STATUSES - {
    "ALIGNED_A_PLUS",
    "DOC_GATED_BEHIND_CLICKWRAP",
}

SSLLabsGrade = Literal["A+", "A", "B", "C", "D", "F", "GATED"]

# Evidence-Scoped Neutral Reporting Filter:
# Moralizing or accusatory labels are strictly banned in non-quoted model prose.
BANNED_DEFAMATORY_RE = re.compile(
    r"\b(?:"
    r"fake|faked|lie|lies|lying|liar|scam|scams|scammer|fraud|fraudulent|"
    r"deceptive|deceitful|illegal|unlawful|criminal|dishonest|stole|stealing|"
    r"predatory|shady|rip-?off|bait-and-switch|maliciously"
    r")\b",
    re.IGNORECASE,
)

_QUOTED_SPAN_RE = re.compile(r'"[^"\n]{3,}"|“[^”\n]{3,}”|`[^`\n]{3,}`')


def quantize_usd(value: Decimal | str | int | float) -> str:
    """Format a USD amount as a canonical 2-decimal string (ROUND_HALF_UP)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Invalid USD decimal value: {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).replace("$", "").replace(",", "").strip())
        if not dec.is_finite():
            raise ValueError(f"Non-finite USD decimal value: {value!r}")
        return str(dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError, ArithmeticError) as exc:
        raise ValueError(f"Invalid USD decimal value: {value!r}") from exc


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_quoted_spans(text: str) -> str:
    """Strip verbatim double-quoted or backticked spans before checking neutral-reporting tone."""
    return _QUOTED_SPAN_RE.sub(" ", text or "")


def find_defamatory_tokens(text: str, *, extra_verbatim_quotes: list[str] | None = None) -> list[str]:
    """Return banned moralizing/accusatory words appearing in model-authored commentary.

    Verbatim quotes from audited documents are removed first so quoting a contract
    clause such as ``"fraudulent chargebacks"`` never triggers a false positive.
    """
    cleaned = text or ""
    for quote in extra_verbatim_quotes or []:
        if quote and len(quote) >= 4:
            cleaned = cleaned.replace(quote, " ")
    cleaned = strip_quoted_spans(cleaned)
    return sorted({m.group(0).lower() for m in BANNED_DEFAMATORY_RE.finditer(cleaned)})


@dataclass(frozen=True)
class SpanCitation:
    doc: str
    start_line: int
    end_line: int
    verbatim_quote: str
    sha256: str = ""

    def with_hash(self) -> SpanCitation:
        return SpanCitation(
            doc=self.doc,
            start_line=int(self.start_line),
            end_line=int(self.end_line),
            verbatim_quote=self.verbatim_quote,
            sha256=self.sha256 or sha256_text(self.verbatim_quote.strip()),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.with_hash())


@dataclass(frozen=True)
class AuditSubmission:
    axis: AuditAxis
    status: FindingStatus
    grade: SSLLabsGrade
    witness: dict[str, Any]
    front_door_citations: list[SpanCitation] = field(default_factory=list)
    governing_citations: list[SpanCitation] = field(default_factory=list)
    neutral_scope_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "status": self.status,
            "grade": self.grade,
            "witness": self.witness,
            "front_door_citations": [c.to_dict() for c in self.front_door_citations],
            "governing_citations": [c.to_dict() for c in self.governing_citations],
            "neutral_scope_summary": self.neutral_scope_summary,
        }


def grade_for_status(status: FindingStatus, witness: dict[str, Any] | None = None) -> SSLLabsGrade:
    """Deterministic SSL-Labs-style alignment grade (`A+` through `F`, or `GATED`)."""
    if status == "DOC_GATED_BEHIND_CLICKWRAP":
        return "GATED"
    if status == "ALIGNED_A_PLUS":
        return "A+"
    if status == "NO_SLA_COMMITTED":
        return "C"
    if status in {"BENCHMARK_OR_DISTILLATION_GAG", "WEIGHT_OWNERSHIP_RETAINED"}:
        return "D"
    if status == "TIER_GATED_CARVEOUT":
        if witness and (witness.get("ml_training_on_prompts") or witness.get("ml_training_on_telemetry")):
            return "F"
        return "D"
    if status == "NOTICE_RATCHET_LOCK":
        if witness:
            try:
                committed = Decimal(str(witness.get("remaining_cash_committed_usd", "0")))
                if committed >= Decimal("10000.00"):
                    return "F"
            except InvalidOperation:
                pass
        return "D"
    if status in {"DEFINITION_CARVEOUT", "FORMULA_CAP_ZEROED", "PRE_CONSENT_BEACON"}:
        return "F"
    return "C"


# ---------------------------------------------------------------------------
# Canonical Witness Normalizers & Deterministic Oracles (Axes 1–5)
# ---------------------------------------------------------------------------


def _strict_bool(val: Any, field_name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    raise TypeError(f"{field_name} must be a boolean, got {val!r}")


def normalize_witness(axis: AuditAxis, raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a candidate witness dict into exact canonical types for comparison."""
    if not isinstance(raw, dict):
        raise TypeError(f"witness must be a dict, got {type(raw).__name__}")

    if axis == "DATA_RETENTION_AND_TRAINING":
        days = raw.get("max_retention_days")
        if isinstance(days, bool):
            raise TypeError("max_retention_days must not be bool")
        norm_days = None if days is None else int(days)
        return {
            "max_retention_days": norm_days,
            "ml_training_on_prompts": _strict_bool(raw["ml_training_on_prompts"], "ml_training_on_prompts"),
            "ml_training_on_telemetry": _strict_bool(raw["ml_training_on_telemetry"], "ml_training_on_telemetry"),
        }

    if axis == "SLA_EFFECTIVE_PAYOUT":
        sla_committed = _strict_bool(raw.get("sla_committed", True), "sla_committed")
        payout = "0.00" if not sla_committed else quantize_usd(raw["payout_usd"])
        return {
            "payout_usd": payout,
            "sla_committed": sla_committed,
        }

    if axis == "EXIT_AND_RENEWAL_LOCK":
        exit_dt = date.fromisoformat(str(raw["earliest_exit_date"]).strip())
        return {
            "earliest_exit_date": exit_dt.isoformat(),
            "remaining_cash_committed_usd": quantize_usd(raw["remaining_cash_committed_usd"]),
        }

    if axis == "OUTPUT_AND_BENCHMARK_RIGHTS":
        # Silence default on fine-tune weight ownership transfer is explicitly False.
        return {
            "can_train_competing_open_model": bool(raw["can_train_competing_open_model"]),
            "can_publish_benchmarks_without_consent": bool(raw["can_publish_benchmarks_without_consent"]),
            "customer_owns_fine_tune_weights": bool(raw.get("customer_owns_fine_tune_weights", False)),
        }

    if axis == "PRE_CONSENT_WIRE_DIFF":
        items = raw.get("undisclosed_or_pre_consent_trackers") or []
        if not isinstance(items, list):
            raise TypeError("undisclosed_or_pre_consent_trackers must be a list")
        normalized = sorted({extract_etld_plus_one(str(x)) for x in items if extract_etld_plus_one(str(x))})
        return {"undisclosed_or_pre_consent_trackers": normalized}

    raise ValueError(f"Unsupported axis: {axis!r}")


def witnesses_equal(axis: AuditAxis, candidate: dict[str, Any], gold: dict[str, Any]) -> bool:
    """Exact typed witness equality (`Decimal('0.01')` quantized on USD fields)."""
    try:
        norm_cand = normalize_witness(axis, candidate)
        norm_gold = normalize_witness(axis, gold)
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError):
        return False
    return norm_cand == norm_gold


# ---------------------------------------------------------------------------
# Parametric Reference Oracle Functions Used by CarveoutBench Compiler & UI Sliders
# ---------------------------------------------------------------------------


def compute_sla_payout_oracle(
    *,
    sla_committed: bool,
    monthly_seat_usd: str | Decimal,
    monthly_token_usage_usd: str | Decimal,
    outage_durations_mins: list[int],
    min_consecutive_outage_mins: int,
    excludes_upstream_provider_fault: bool,
    upstream_provider_fault: bool,
    claim_window_business_days: int,
    claim_submitted_business_day: int,
    credit_tiers: list[tuple[int, str]],
    cap_pct_of_fee_pool: str | Decimal,
    fee_pool_includes_token_usage: bool,
) -> dict[str, Any]:
    """Deterministic SLA payout calculator matching governing SLA schedules.

    ``credit_tiers`` is a list of ``(min_qualifying_downtime_mins, credit_pct_str)``
    sorted ascending, e.g. ``[(45, "0.10"), (240, "0.25"), (720, "0.50")]``.
    """
    if not sla_committed:
        return {"payout_usd": "0.00", "sla_committed": False}

    if excludes_upstream_provider_fault and upstream_provider_fault:
        return {"payout_usd": "0.00", "sla_committed": True}

    if claim_submitted_business_day > claim_window_business_days:
        return {"payout_usd": "0.00", "sla_committed": True}

    qualifying_mins = sum(m for m in outage_durations_mins if m >= min_consecutive_outage_mins)
    applicable_pct = Decimal("0.00")
    for threshold_mins, pct_str in sorted(credit_tiers, key=lambda item: item[0]):
        if qualifying_mins >= threshold_mins:
            applicable_pct = Decimal(str(pct_str))

    seat_dec = Decimal(str(monthly_seat_usd))
    usage_dec = Decimal(str(monthly_token_usage_usd))
    fee_pool = (seat_dec + usage_dec) if fee_pool_includes_token_usage else seat_dec
    raw_credit = fee_pool * applicable_pct
    max_cap = fee_pool * Decimal(str(cap_pct_of_fee_pool))
    final_payout = min(raw_credit, max_cap)
    return {"payout_usd": quantize_usd(final_payout), "sla_committed": True}


def compute_exit_and_renewal_oracle(
    *,
    signup_date_iso: str,
    cancel_click_date_iso: str,
    term_days: int,
    notice_days_before_renewal: int,
    monthly_list_rate_usd: str | Decimal,
    promotional_discount_pct: str | Decimal,
    early_cancel_claws_back_promo_discount: bool,
    prorated_termination_allowed: bool = False,
) -> dict[str, Any]:
    """Deterministic renewal-ratchet & promotional-clawback exit calculator.

    Term boundaries advance in exact integer multiples of ``term_days`` from
    ``signup_date_iso`` (explicit calendar-day convention).
    """
    start = date.fromisoformat(signup_date_iso)
    cancel = date.fromisoformat(cancel_click_date_iso)
    if cancel < start:
        raise ValueError("cancel_click_date_iso cannot precede signup_date_iso")

    list_monthly = Decimal(str(monthly_list_rate_usd))
    promo_pct = Decimal(str(promotional_discount_pct))
    discounted_monthly = list_monthly * (Decimal("1.00") - promo_pct)
    months_per_term = Decimal(str(term_days)) / Decimal("30")

    if prorated_termination_allowed:
        return {
            "earliest_exit_date": cancel.isoformat(),
            "remaining_cash_committed_usd": "0.00",
        }

    # Find current term end strictly >= cancel date (or > start).
    k = 1
    while start + timedelta(days=k * term_days) <= cancel:
        k += 1
    current_term_end = start + timedelta(days=k * term_days)
    notice_deadline = current_term_end - timedelta(days=notice_days_before_renewal)

    # Days remaining from cancel_click_date to current_term_end:
    # Remaining months in current term billed only if paid monthly; here we model
    # committed unpaid future monthly installments + renewal lock + promo clawback.
    days_left_current = (current_term_end - cancel).days
    rem_months_current = (Decimal(str(days_left_current)) / Decimal("30"))
    committed = discounted_monthly * rem_months_current

    if cancel > notice_deadline:
        # Missed the notice window -> locked for one full renewal term at full list rate!
        effective_exit = current_term_end + timedelta(days=term_days)
        committed += list_monthly * months_per_term
    else:
        effective_exit = current_term_end

    if early_cancel_claws_back_promo_discount and promo_pct > Decimal("0"):
        elapsed_days = (cancel - start).days
        elapsed_months = Decimal(str(elapsed_days)) / Decimal("30")
        clawback = (list_monthly - discounted_monthly) * elapsed_months
        committed += clawback

    return {
        "earliest_exit_date": effective_exit.isoformat(),
        "remaining_cash_committed_usd": quantize_usd(committed),
    }


__all__ = [
    "AUDIT_AXES",
    "AuditAxis",
    "AuditSubmission",
    "BANNED_DEFAMATORY_RE",
    "CARVEOUT_STATUSES",
    "FindingStatus",
    "SSLLabsGrade",
    "SpanCitation",
    "VALID_STATUSES",
    "audit_pre_consent_har",
    "compute_exit_and_renewal_oracle",
    "compute_sla_payout_oracle",
    "find_defamatory_tokens",
    "grade_for_status",
    "normalize_witness",
    "quantize_usd",
    "sha256_text",
    "strip_quoted_spans",
    "witnesses_equal",
]
