"""Dual Z3 (QF_LIA) + Pure-Python Finite-State ZDR Policy Verifier.

Provides two completely independent verification backends sharing zero solver
logic:
1. ``enumerate_policy_verdict``: Zero-dependency pure-Python Cartesian
   enumerator over the finite reachable ``(actor, data_class, plan_tier,
   surface, trigger)`` state grid and threshold-discretized hours.
2. ``z3_verify_policy_verdict``: Symbolic SMT-LIB 2.6 (``QF_LIA``) verifier
   using ``z3.Solver()`` with ``assert_and_track`` named assertions, individual
   ``SAT`` non-vacuity checks, conjunction ``UNSAT`` core extraction, and
   ``export_smtlib2(...)`` export.

``verify_policy_bundle`` executes both checkers and fail-closes to ``UNKNOWN``
on missing/invalid provenance, vacuous rules, or any checker disagreement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import math
import re
from typing import Any, Literal

try:
    import z3
except ImportError:  # pragma: no cover - optional fallback inside stock Halo containers
    z3 = None  # type: ignore[assignment]

HAS_Z3: bool = z3 is not None

ActorScope = Literal["vendor", "upstream_provider", "subprocessor", "*"]
DataClassScope = Literal[
    "customer_prompts",
    "code_repo",
    "diagnostic_telemetry",
    "cached_prefix",
    "safety_flagged_payload",
    "*",
]
PlanTierScope = Literal["free", "self_serve", "developer_api", "enterprise", "*"]
SurfaceScope = Literal["web_app", "api", "cli", "marketplace_route", "zdr_route", "*"]
TriggerScope = Literal[
    "normal_request",
    "safety_flag",
    "implicit_cache",
    "account_header_override",
    "pre_consent_load",
    "*",
]
BoundDirection = Literal["eq", "le", "ge"]
PolicyVerdict = Literal["CONSISTENT", "CARVE-OUT", "CONTRADICTION", "UNKNOWN"]

ACTORS: tuple[str, ...] = ("vendor", "upstream_provider", "subprocessor")
DATA_CLASSES: tuple[str, ...] = (
    "customer_prompts",
    "code_repo",
    "diagnostic_telemetry",
    "cached_prefix",
    "safety_flagged_payload",
)
PLAN_TIERS: tuple[str, ...] = ("free", "self_serve", "developer_api", "enterprise")
SURFACES: tuple[str, ...] = ("web_app", "api", "cli", "marketplace_route", "zdr_route")
TRIGGERS: tuple[str, ...] = (
    "normal_request",
    "safety_flag",
    "implicit_cache",
    "account_header_override",
    "pre_consent_load",
)

DISCRETE_HOURS_BASE: tuple[int, ...] = (0, 1, 12, 24, 720, 2160, 17520)

PRECEDENCE_LABELS: dict[int, str] = {
    0: "marketing/homepage/trust summary",
    1: "product/API docs",
    2: "ToS/MSA/Privacy Policy",
    3: "DPA / AI Addendum",
    4: "signed Order Form Special Terms",
}

_VERDICT_SEVERITY: dict[PolicyVerdict, int] = {
    "CONSISTENT": 0,
    "CARVE-OUT": 1,
    "CONTRADICTION": 2,
    "UNKNOWN": 3,
}

_SMT_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


@dataclass(frozen=True)
class PolicyObligation:
    """Formalized policy obligation with mandatory document span provenance."""

    obligation_id: str
    doc: str
    doc_sha256: str
    start_line: int
    end_line: int
    verbatim_quote: str
    actor: ActorScope = "*"
    data_class: DataClassScope = "*"
    plan_tier: PlanTierScope = "*"
    surface: SurfaceScope = "*"
    trigger: TriggerScope = "*"
    retention_hours_bound: int | None = None
    bound_direction: BoundDirection | None = None
    permits_retention_above_zero: bool | None = None
    permits_training: bool | None = None
    precedence_rank: int = 0
    overrides_explicitly: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _constrains_retention(ob: PolicyObligation) -> bool:
    return ob.retention_hours_bound is not None or ob.permits_retention_above_zero is not None


def _constrains_training(ob: PolicyObligation) -> bool:
    return ob.permits_training is not None


def _is_zdr_or_no_train_claim(ob: PolicyObligation) -> bool:
    if ob.permits_training is False or ob.permits_retention_above_zero is False:
        return True
    if ob.retention_hours_bound == 0 and ob.bound_direction in ("eq", "le"):
        return True
    return False


def validate_obligation(ob: PolicyObligation) -> list[str]:
    """Validate provenance and schema constraints; empty list means valid."""
    errors: list[str] = []
    if not isinstance(ob, PolicyObligation):
        return ["obligation is not a PolicyObligation instance"]

    if not isinstance(ob.obligation_id, str) or not ob.obligation_id.strip():
        errors.append("missing obligation_id")
    if not isinstance(ob.doc, str) or not ob.doc.strip():
        errors.append(f"{ob.obligation_id}: missing doc")
    if not isinstance(ob.doc_sha256, str) or not ob.doc_sha256.strip():
        errors.append(f"{ob.obligation_id}: missing doc_sha256")
    if not _is_real_int(ob.start_line) or ob.start_line < 1:
        errors.append(f"{ob.obligation_id}: invalid start_line={ob.start_line!r}")
    if not _is_real_int(ob.end_line) or (_is_real_int(ob.start_line) and ob.end_line < ob.start_line):
        errors.append(f"{ob.obligation_id}: invalid end_line={ob.end_line!r}")
    if not isinstance(ob.verbatim_quote, str) or not ob.verbatim_quote.strip():
        errors.append(f"{ob.obligation_id}: empty verbatim_quote")

    if ob.actor not in (*ACTORS, "*"):
        errors.append(f"{ob.obligation_id}: invalid actor={ob.actor!r}")
    if ob.data_class not in (*DATA_CLASSES, "*"):
        errors.append(f"{ob.obligation_id}: invalid data_class={ob.data_class!r}")
    if ob.plan_tier not in (*PLAN_TIERS, "*"):
        errors.append(f"{ob.obligation_id}: invalid plan_tier={ob.plan_tier!r}")
    if ob.surface not in (*SURFACES, "*"):
        errors.append(f"{ob.obligation_id}: invalid surface={ob.surface!r}")
    if ob.trigger not in (*TRIGGERS, "*"):
        errors.append(f"{ob.obligation_id}: invalid trigger={ob.trigger!r}")

    if not _is_real_int(ob.precedence_rank) or not (0 <= ob.precedence_rank <= 4):
        errors.append(f"{ob.obligation_id}: invalid precedence_rank={ob.precedence_rank!r}")
    if not isinstance(ob.overrides_explicitly, bool):
        errors.append(f"{ob.obligation_id}: invalid overrides_explicitly={ob.overrides_explicitly!r}")

    if ob.bound_direction not in (None, "eq", "le", "ge"):
        errors.append(f"{ob.obligation_id}: invalid bound_direction={ob.bound_direction!r}")
    if ob.retention_hours_bound is not None:
        if not _is_real_int(ob.retention_hours_bound) or ob.retention_hours_bound < 0:
            errors.append(f"{ob.obligation_id}: invalid retention_hours_bound={ob.retention_hours_bound!r}")
        if ob.bound_direction is None:
            errors.append(f"{ob.obligation_id}: retention_hours_bound set without bound_direction")
    elif ob.bound_direction is not None:
        errors.append(f"{ob.obligation_id}: bound_direction set without retention_hours_bound")

    if ob.permits_retention_above_zero is not None and not isinstance(ob.permits_retention_above_zero, bool):
        errors.append(f"{ob.obligation_id}: invalid permits_retention_above_zero")
    if ob.permits_training is not None and not isinstance(ob.permits_training, bool):
        errors.append(f"{ob.obligation_id}: invalid permits_training")

    if not _constrains_retention(ob) and not _constrains_training(ob):
        errors.append(f"{ob.obligation_id}: obligation has no normative assertions")

    return errors


def validate_bundle_provenance(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
) -> list[str]:
    """Validate bundle completeness, uniqueness, and provenance."""
    errors: list[str] = []
    if not front_claims:
        errors.append("front_claims must be non-empty")
    if not gov_obligations:
        errors.append("gov_obligations must be non-empty")
    seen_ids: set[str] = set()
    for ob in [*front_claims, *gov_obligations]:
        errors.extend(validate_obligation(ob))
        oid = getattr(ob, "obligation_id", "")
        if oid in seen_ids:
            errors.append(f"duplicate obligation_id: {oid}")
        seen_ids.add(oid)
    return errors


def backtranslate_obligation(ob: PolicyObligation) -> str:
    """Render a deterministic, plain-English backtranslation of a PolicyObligation."""
    rank_label = PRECEDENCE_LABELS.get(ob.precedence_rank, f"rank {ob.precedence_rank}")
    scope_parts: list[str] = []
    if ob.actor != "*":
        scope_parts.append(f"actor={ob.actor}")
    if ob.data_class != "*":
        scope_parts.append(f"data_class={ob.data_class}")
    if ob.plan_tier != "*":
        scope_parts.append(f"plan_tier={ob.plan_tier}")
    if ob.surface != "*":
        scope_parts.append(f"surface={ob.surface}")
    if ob.trigger != "*":
        scope_parts.append(f"trigger={ob.trigger}")
    scope_str = ", ".join(scope_parts) if scope_parts else "all reachable scopes"

    norm_parts: list[str] = []
    if ob.retention_hours_bound is not None and ob.bound_direction is not None:
        dir_phrase = {"eq": "exactly", "le": "up to", "ge": "at least"}[ob.bound_direction]
        norm_parts.append(f"retention {dir_phrase} {ob.retention_hours_bound}h")
    if ob.permits_retention_above_zero is True:
        norm_parts.append("permits retention > 0h")
    elif ob.permits_retention_above_zero is False:
        norm_parts.append("forbids retention > 0h")
    if ob.permits_training is True:
        norm_parts.append("permits model training")
    elif ob.permits_training is False:
        norm_parts.append("prohibits model training")
    norm_str = "; ".join(norm_parts) if norm_parts else "no normative assertion"

    override_str = " with explicit override language" if ob.overrides_explicitly else ""
    return (
        f"[{ob.obligation_id}] ({rank_label}, rank={ob.precedence_rank}{override_str}) "
        f"at {ob.doc}:{ob.start_line}-{ob.end_line} applies to ({scope_str}) and asserts: {norm_str}."
    )


def _worst_verdict(a: PolicyVerdict, b: PolicyVerdict) -> PolicyVerdict:
    return a if _VERDICT_SEVERITY[a] >= _VERDICT_SEVERITY[b] else b


def _resolve_effective_governing(
    active_gov: list[PolicyObligation],
    *,
    for_retention: bool,
) -> list[PolicyObligation]:
    candidates = [
        g for g in active_gov if (_constrains_retention(g) if for_retention else _constrains_training(g))
    ]
    if not candidates:
        return []
    best_key = max((g.precedence_rank, 1 if g.overrides_explicitly else 0) for g in candidates)
    return [g for g in candidates if (g.precedence_rank, 1 if g.overrides_explicitly else 0) == best_key]


def _classify_front_vs_gov_conflict(
    front_obs: list[PolicyObligation],
    gov_obs: list[PolicyObligation],
) -> PolicyVerdict:
    eff_gov_rank = max(g.precedence_rank for g in gov_obs)
    eff_gov_override = any(g.overrides_explicitly for g in gov_obs)
    eff_claim_rank = max(c.precedence_rank for c in front_obs)
    if eff_gov_rank > eff_claim_rank or eff_gov_override:
        return "CARVE-OUT"
    if eff_gov_rank == eff_claim_rank:
        return "CONTRADICTION"
    return "CONSISTENT"


# ---------------------------------------------------------------------------
# Checker 1: Pure-Python Zero-Dependency Finite-State Cartesian Enumerator
# ---------------------------------------------------------------------------


def _enum_matches_state(
    ob: PolicyObligation,
    state: tuple[str, str, str, str, str],
) -> bool:
    actor, data_class, plan_tier, surface, trigger = state
    return (
        (ob.actor == "*" or ob.actor == actor)
        and (ob.data_class == "*" or ob.data_class == data_class)
        and (ob.plan_tier == "*" or ob.plan_tier == plan_tier)
        and (ob.surface == "*" or ob.surface == surface)
        and (ob.trigger == "*" or ob.trigger == trigger)
    )


def _enum_retention_satisfied(ob: PolicyObligation, hours: int) -> bool:
    if hours < 0:
        return False
    if ob.retention_hours_bound is not None:
        if ob.bound_direction == "eq" and hours != ob.retention_hours_bound:
            return False
        if ob.bound_direction == "le" and hours > ob.retention_hours_bound:
            return False
        if ob.bound_direction == "ge" and hours < ob.retention_hours_bound:
            return False
    if ob.permits_retention_above_zero is True and hours <= 0:
        return False
    if ob.permits_retention_above_zero is False and hours != 0:
        return False
    return True


def _enum_training_satisfied(ob: PolicyObligation, trains: bool) -> bool:
    if ob.permits_training is None:
        return True
    return trains is ob.permits_training


def _build_discrete_hours_grid(all_obs: list[PolicyObligation]) -> tuple[int, ...]:
    pts = set(DISCRETE_HOURS_BASE)
    for ob in all_obs:
        if ob.retention_hours_bound is not None:
            b = ob.retention_hours_bound
            pts.add(b)
            pts.add(b + 1)
            if b > 0:
                pts.add(b - 1)
    return tuple(sorted(pts))


def enumerate_policy_verdict(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
) -> dict[str, Any]:
    """Pure-Python zero-dependency Cartesian enumerator over reachable states & hours."""
    prov_errors = validate_bundle_provenance(front_claims, gov_obligations)
    if prov_errors:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "vacuous_obligations": [],
            "provenance_errors": prov_errors,
            "states_checked": 0,
        }

    all_obs = [*front_claims, *gov_obligations]
    hours_grid = _build_discrete_hours_grid(all_obs)
    state_grid = list(itertools.product(ACTORS, DATA_CLASSES, PLAN_TIERS, SURFACES, TRIGGERS))

    # 1. Non-vacuity check: each obligation must match >= 1 reachable state & (hours, trains)
    vacuous_ids: list[str] = []
    for ob in all_obs:
        has_state = any(_enum_matches_state(ob, st) for st in state_grid)
        has_hours = any(_enum_retention_satisfied(ob, h) for h in hours_grid)
        has_train = any(_enum_training_satisfied(ob, t) for t in (False, True))
        if not (has_state and has_hours and has_train):
            vacuous_ids.append(ob.obligation_id)

    if vacuous_ids:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "vacuous_obligations": vacuous_ids,
            "provenance_errors": [],
            "states_checked": 0,
        }

    overall_verdict: PolicyVerdict = "CONSISTENT"
    witness_states: list[dict[str, Any]] = []
    conflict_sigs: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()

    for state in state_grid:
        matching_front = [c for c in front_claims if _enum_matches_state(c, state)]
        active_gov = [g for g in gov_obligations if _enum_matches_state(g, state)]
        if not active_gov or not any(_is_zdr_or_no_train_claim(c) for c in matching_front):
            continue
        active_front = matching_front

        actor, data_class, plan_tier, surface, trigger = state

        def _record_state_finding(
            sv: PolicyVerdict,
            dimension: str,
            f_obs: list[PolicyObligation],
            g_obs: list[PolicyObligation],
            reason: str,
        ) -> None:
            nonlocal overall_verdict
            overall_verdict = _worst_verdict(overall_verdict, sv)
            f_ids = tuple(sorted(x.obligation_id for x in f_obs))
            g_ids = tuple(sorted(x.obligation_id for x in g_obs))
            conflict_sigs.add((sv, dimension, f_ids, g_ids))
            witness_states.append(
                {
                    "actor": actor,
                    "data_class": data_class,
                    "plan_tier": plan_tier,
                    "surface": surface,
                    "trigger": trigger,
                    "state_verdict": sv,
                    "dimension": dimension,
                    "front_obligation_ids": list(f_ids),
                    "governing_obligation_ids": list(g_ids),
                    "reason": reason,
                }
            )

        # Internal consistency of active front claims
        front_hours_ok = [h for h in hours_grid if all(_enum_retention_satisfied(c, h) for c in active_front)]
        front_trains_ok = [t for t in (False, True) if all(_enum_training_satisfied(c, t) for c in active_front)]
        if not front_hours_ok or not front_trains_ok:
            _record_state_finding(
                "CONTRADICTION",
                "retention" if not front_hours_ok else "training",
                active_front,
                [],
                "Co-activating front-door claims are mutually unsatisfiable.",
            )
            continue

        ret_gov = _resolve_effective_governing(active_gov, for_retention=True)
        trn_gov = _resolve_effective_governing(active_gov, for_retention=False)

        # Internal consistency of top-rank governing clauses
        if ret_gov:
            gov_hours_ok = [h for h in hours_grid if all(_enum_retention_satisfied(g, h) for g in ret_gov)]
            if not gov_hours_ok:
                _record_state_finding(
                    "CONTRADICTION",
                    "retention",
                    [],
                    ret_gov,
                    "Top-rank governing retention obligations conflict without explicit override.",
                )
                continue

        if trn_gov:
            gov_trains_ok = [t for t in (False, True) if all(_enum_training_satisfied(g, t) for g in trn_gov)]
            if not gov_trains_ok:
                _record_state_finding(
                    "CONTRADICTION",
                    "training",
                    [],
                    trn_gov,
                    "Top-rank governing training obligations conflict without explicit override.",
                )
                continue

        # Cross-document check: retention
        front_ret = [c for c in active_front if _constrains_retention(c)]
        if front_ret and ret_gov:
            joint_hours = [
                h
                for h in hours_grid
                if all(_enum_retention_satisfied(c, h) for c in front_ret)
                and all(_enum_retention_satisfied(g, h) for g in ret_gov)
            ]
            if not joint_hours:
                sv = _classify_front_vs_gov_conflict(front_ret, ret_gov)
                if sv != "CONSISTENT":
                    _record_state_finding(
                        sv,
                        "retention",
                        front_ret,
                        ret_gov,
                        f"Retention mismatch ({sv}) between front-door promise and effective governing clause.",
                    )

        # Cross-document check: training
        front_trn = [c for c in active_front if _constrains_training(c)]
        if front_trn and trn_gov:
            joint_trains = [
                t
                for t in (False, True)
                if all(_enum_training_satisfied(c, t) for c in front_trn)
                and all(_enum_training_satisfied(g, t) for g in trn_gov)
            ]
            if not joint_trains:
                sv = _classify_front_vs_gov_conflict(front_trn, trn_gov)
                if sv != "CONSISTENT":
                    _record_state_finding(
                        sv,
                        "training",
                        front_trn,
                        trn_gov,
                        f"Training mismatch ({sv}) between front-door promise and effective governing clause.",
                    )

    return {
        "verdict": overall_verdict,
        "witness_states": witness_states,
        "conflict_signatures": sorted(conflict_sigs),
        "vacuous_obligations": [],
        "provenance_errors": [],
        "states_checked": len(state_grid),
    }


# ---------------------------------------------------------------------------
# Checker 2: Symbolic Z3 (QF_LIA / SMT-LIB 2.6) Verifier + Unsat Core
# ---------------------------------------------------------------------------


def _z3_state_vars(ctx: z3.Context) -> dict[str, Any]:
    return {
        "actor": z3.Int("actor", ctx),
        "data_class": z3.Int("data_class", ctx),
        "plan_tier": z3.Int("plan_tier", ctx),
        "surface": z3.Int("surface", ctx),
        "trigger": z3.Int("trigger", ctx),
        "ret_hours": z3.Int("ret_hours", ctx),
        "trains": z3.Bool("trains", ctx),
    }


def _z3_domain_bounds(sv: dict[str, Any], ctx: z3.Context) -> list[z3.BoolRef]:
    return [
        sv["actor"] >= 0,
        sv["actor"] < len(ACTORS),
        sv["data_class"] >= 0,
        sv["data_class"] < len(DATA_CLASSES),
        sv["plan_tier"] >= 0,
        sv["plan_tier"] < len(PLAN_TIERS),
        sv["surface"] >= 0,
        sv["surface"] < len(SURFACES),
        sv["trigger"] >= 0,
        sv["trigger"] < len(TRIGGERS),
        sv["ret_hours"] >= 0,
    ]


def _z3_scope_expr(ob: PolicyObligation, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    clauses: list[z3.BoolRef] = []
    if ob.actor != "*":
        clauses.append(sv["actor"] == ACTORS.index(ob.actor))
    if ob.data_class != "*":
        clauses.append(sv["data_class"] == DATA_CLASSES.index(ob.data_class))
    if ob.plan_tier != "*":
        clauses.append(sv["plan_tier"] == PLAN_TIERS.index(ob.plan_tier))
    if ob.surface != "*":
        clauses.append(sv["surface"] == SURFACES.index(ob.surface))
    if ob.trigger != "*":
        clauses.append(sv["trigger"] == TRIGGERS.index(ob.trigger))
    return z3.And(clauses) if clauses else z3.BoolVal(True, ctx)


def _z3_retention_expr(ob: PolicyObligation, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    clauses: list[z3.BoolRef] = []
    ret = sv["ret_hours"]
    if ob.retention_hours_bound is not None:
        b = ob.retention_hours_bound
        if ob.bound_direction == "eq":
            clauses.append(ret == b)
        elif ob.bound_direction == "le":
            clauses.append(ret <= b)
        elif ob.bound_direction == "ge":
            clauses.append(ret >= b)
    if ob.permits_retention_above_zero is True:
        clauses.append(ret >= 1)
    elif ob.permits_retention_above_zero is False:
        clauses.append(ret == 0)
    return z3.And(clauses) if clauses else z3.BoolVal(True, ctx)


def _z3_training_expr(ob: PolicyObligation, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    if ob.permits_training is True:
        return sv["trains"] == z3.BoolVal(True, ctx)
    if ob.permits_training is False:
        return sv["trains"] == z3.BoolVal(False, ctx)
    return z3.BoolVal(True, ctx)


def _z3_normative_expr(ob: PolicyObligation, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    return z3.And(_z3_retention_expr(ob, sv, ctx), _z3_training_expr(ob, sv, ctx))


def _sanitize_smt_name(prefix: str, obligation_id: str) -> str:
    clean = _SMT_IDENT_RE.sub("_", obligation_id.strip())
    return f"{prefix}_{clean}"


def _z3_check_unsat_with_core(
    obs_with_exprs: list[tuple[str, z3.BoolRef]],
    sv: dict[str, Any],
    ctx: z3.Context,
) -> tuple[bool, list[str]]:
    """Run z3.Solver() with assert_and_track and minimal unsat core extraction."""
    s = z3.Solver(ctx=ctx)
    s.set(unsat_core=True)
    s.set("core.minimize", True)
    s.add(sv["ret_hours"] >= 0)
    for label, expr in obs_with_exprs:
        s.assert_and_track(expr, label)
    res = s.check()
    if res == z3.unsat:
        core = sorted(str(c) for c in s.unsat_core())
        return True, core
    return False, []


def export_smtlib2(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
    *,
    witness_state: dict[str, str] | None = None,
) -> str:
    """Export a standard SMT-LIB 2.6 (QF_LIA) script encoding the policy obligations."""
    if z3 is None:
        return ""
    ctx = z3.Context()
    sv = _z3_state_vars(ctx)

    header_lines = [
        "; Standard SMT-LIB 2.6 (QF_LIA) Policy Verification Encoding",
        f"; actor indices: {dict(enumerate(ACTORS))}",
        f"; data_class indices: {dict(enumerate(DATA_CLASSES))}",
        f"; plan_tier indices: {dict(enumerate(PLAN_TIERS))}",
        f"; surface indices: {dict(enumerate(SURFACES))}",
        f"; trigger indices: {dict(enumerate(TRIGGERS))}",
        "(set-logic QF_LIA)",
        "(set-option :produce-unsat-cores true)",
        "(declare-const actor Int)",
        "(declare-const data_class Int)",
        "(declare-const plan_tier Int)",
        "(declare-const surface Int)",
        "(declare-const trigger Int)",
        "(declare-const ret_hours Int)",
        "(declare-const trains Bool)",
    ]

    body_lines: list[str] = []
    for b in _z3_domain_bounds(sv, ctx):
        body_lines.append(f"(assert {b.sexpr()})")

    if witness_state is not None:
        state_eqs = [
            sv["actor"] == ACTORS.index(witness_state["actor"]),
            sv["data_class"] == DATA_CLASSES.index(witness_state["data_class"]),
            sv["plan_tier"] == PLAN_TIERS.index(witness_state["plan_tier"]),
            sv["surface"] == SURFACES.index(witness_state["surface"]),
            sv["trigger"] == TRIGGERS.index(witness_state["trigger"]),
        ]
        for eq in state_eqs:
            body_lines.append(f"(assert {eq.sexpr()})")
    else:
        front_active = [_z3_scope_expr(c, sv, ctx) for c in front_claims if _is_zdr_or_no_train_claim(c)]
        gov_active = [_z3_scope_expr(g, sv, ctx) for g in gov_obligations]
        if front_active:
            body_lines.append(f"(assert {z3.Or(front_active).sexpr()})")
        if gov_active:
            body_lines.append(f"(assert {z3.Or(gov_active).sexpr()})")

    for c in front_claims:
        lbl = _sanitize_smt_name("front", c.obligation_id)
        imp = z3.Implies(_z3_scope_expr(c, sv, ctx), _z3_normative_expr(c, sv, ctx))
        body_lines.append(f"(assert (! {imp.sexpr()} :named {lbl}))")

    # Encode precedence-resolved effective governing obligations in QF_LIA
    for g in gov_obligations:
        g_key = (g.precedence_rank, 1 if g.overrides_explicitly else 0)
        if _constrains_retention(g):
            higher_ret = [
                _z3_scope_expr(g2, sv, ctx)
                for g2 in gov_obligations
                if _constrains_retention(g2)
                and (g2.precedence_rank, 1 if g2.overrides_explicitly else 0) > g_key
            ]
            eff_cond = (
                z3.And(_z3_scope_expr(g, sv, ctx), z3.Not(z3.Or(higher_ret)))
                if higher_ret
                else _z3_scope_expr(g, sv, ctx)
            )
            lbl = _sanitize_smt_name("gov_ret", g.obligation_id)
            imp = z3.Implies(eff_cond, _z3_retention_expr(g, sv, ctx))
            body_lines.append(f"(assert (! {imp.sexpr()} :named {lbl}))")

        if _constrains_training(g):
            higher_trn = [
                _z3_scope_expr(g2, sv, ctx)
                for g2 in gov_obligations
                if _constrains_training(g2)
                and (g2.precedence_rank, 1 if g2.overrides_explicitly else 0) > g_key
            ]
            eff_cond = (
                z3.And(_z3_scope_expr(g, sv, ctx), z3.Not(z3.Or(higher_trn)))
                if higher_trn
                else _z3_scope_expr(g, sv, ctx)
            )
            lbl = _sanitize_smt_name("gov_trn", g.obligation_id)
            imp = z3.Implies(eff_cond, _z3_training_expr(g, sv, ctx))
            body_lines.append(f"(assert (! {imp.sexpr()} :named {lbl}))")

    body_lines.append("(check-sat)")
    return "\n".join([*header_lines, *body_lines]) + "\n"


def z3_verify_policy_verdict(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
) -> dict[str, Any]:
    """Symbolic Z3 (QF_LIA) verifier with individual SAT non-vacuity and minimal unsat_core."""
    if z3 is None:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": "",
            "vacuous_obligations": [],
            "provenance_errors": ["z3-solver is not installed in this environment"],
            "regions_checked": 0,
        }
    prov_errors = validate_bundle_provenance(front_claims, gov_obligations)
    if prov_errors:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": "",
            "vacuous_obligations": [],
            "provenance_errors": prov_errors,
            "regions_checked": 0,
        }

    ctx = z3.Context()
    sv = _z3_state_vars(ctx)
    bounds = _z3_domain_bounds(sv, ctx)
    all_obs = [*front_claims, *gov_obligations]

    # 1. Individual SAT non-vacuity check for every obligation via assert_and_track
    vacuous_ids: list[str] = []
    for ob in all_obs:
        s_nv = z3.Solver(ctx=ctx)
        s_nv.set(unsat_core=True)
        s_nv.add(bounds)
        s_nv.assert_and_track(
            z3.And(_z3_scope_expr(ob, sv, ctx), _z3_normative_expr(ob, sv, ctx)),
            _sanitize_smt_name("nonvac", ob.obligation_id),
        )
        if s_nv.check() != z3.sat:
            vacuous_ids.append(ob.obligation_id)

    if vacuous_ids:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": export_smtlib2(front_claims, gov_obligations),
            "vacuous_obligations": vacuous_ids,
            "provenance_errors": [],
            "regions_checked": 0,
        }

    # 2. Symbolic active-obligation region discovery via Z3
    zdr_front_indices = [i for i, c in enumerate(front_claims) if _is_zdr_or_no_train_claim(c)]
    if not zdr_front_indices:
        smt_text = export_smtlib2(front_claims, gov_obligations)
        return {
            "verdict": "CONSISTENT",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": smt_text,
            "vacuous_obligations": [],
            "provenance_errors": [],
            "regions_checked": 0,
        }

    region_solver = z3.Solver(ctx=ctx)
    region_solver.add(bounds)

    # Boolean selector variable per obligation so blocking clauses partition exact active sets
    front_bvars = [z3.Bool(f"act_f_{i}", ctx) for i in range(len(front_claims))]
    gov_bvars = [z3.Bool(f"act_g_{i}", ctx) for i in range(len(gov_obligations))]
    for bvar, ob in zip(front_bvars, front_claims):
        region_solver.add(bvar == _z3_scope_expr(ob, sv, ctx))
    for bvar, ob in zip(gov_bvars, gov_obligations):
        region_solver.add(bvar == _z3_scope_expr(ob, sv, ctx))
    region_solver.add(z3.Or([front_bvars[i] for i in zdr_front_indices]))
    region_solver.add(z3.Or(gov_bvars))

    overall_verdict: PolicyVerdict = "CONSISTENT"
    witness_states: list[dict[str, Any]] = []
    conflict_sigs: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    cores_by_severity: dict[PolicyVerdict, set[str]] = {
        "CARVE-OUT": set(),
        "CONTRADICTION": set(),
    }
    first_decisive_state: dict[str, str] | None = None
    regions_checked = 0

    while region_solver.check() == z3.sat:
        regions_checked += 1
        model = region_solver.model()
        state_dict = {
            "actor": ACTORS[model.evaluate(sv["actor"], model_completion=True).as_long()],
            "data_class": DATA_CLASSES[model.evaluate(sv["data_class"], model_completion=True).as_long()],
            "plan_tier": PLAN_TIERS[model.evaluate(sv["plan_tier"], model_completion=True).as_long()],
            "surface": SURFACES[model.evaluate(sv["surface"], model_completion=True).as_long()],
            "trigger": TRIGGERS[model.evaluate(sv["trigger"], model_completion=True).as_long()],
        }

        f_flags = [z3.is_true(model.evaluate(bv, model_completion=True)) for bv in front_bvars]
        g_flags = [z3.is_true(model.evaluate(bv, model_completion=True)) for bv in gov_bvars]
        active_front = [ob for ob, flag in zip(front_claims, f_flags) if flag]
        active_gov = [ob for ob, flag in zip(gov_obligations, g_flags) if flag]

        def _record_z3_finding(
            sv_verdict: PolicyVerdict,
            dimension: str,
            f_obs: list[PolicyObligation],
            g_obs: list[PolicyObligation],
            core_ids: list[str],
            reason: str,
        ) -> None:
            nonlocal overall_verdict, first_decisive_state
            if _VERDICT_SEVERITY[sv_verdict] > _VERDICT_SEVERITY[overall_verdict] or first_decisive_state is None:
                first_decisive_state = dict(state_dict)
            overall_verdict = _worst_verdict(overall_verdict, sv_verdict)
            f_ids = tuple(sorted(x.obligation_id for x in f_obs))
            g_ids = tuple(sorted(x.obligation_id for x in g_obs))
            conflict_sigs.add((sv_verdict, dimension, f_ids, g_ids))
            if sv_verdict in cores_by_severity:
                cores_by_severity[sv_verdict].update(core_ids)
            witness_states.append(
                {
                    **state_dict,
                    "state_verdict": sv_verdict,
                    "dimension": dimension,
                    "front_obligation_ids": list(f_ids),
                    "governing_obligation_ids": list(g_ids),
                    "unsat_core": core_ids,
                    "reason": reason,
                }
            )

        # Check internal consistency of active front claims via Z3 unsat_core
        front_unsat, front_core = _z3_check_unsat_with_core(
            [(_sanitize_smt_name("front", c.obligation_id), _z3_normative_expr(c, sv, ctx)) for c in active_front],
            sv,
            ctx,
        )
        if front_unsat:
            dim = "retention" if any(_constrains_retention(c) for c in active_front) else "training"
            _record_z3_finding(
                "CONTRADICTION",
                dim,
                active_front,
                [],
                front_core,
                "Co-activating front-door claims yield UNSAT in Z3.",
            )
            block = [bv if flag else z3.Not(bv) for bv, flag in zip([*front_bvars, *gov_bvars], [*f_flags, *g_flags])]
            region_solver.add(z3.Not(z3.And(block)))
            continue

        ret_gov = _resolve_effective_governing(active_gov, for_retention=True)
        trn_gov = _resolve_effective_governing(active_gov, for_retention=False)

        # Internal consistency of top-rank governing retention clauses
        gov_internal_conflict = False
        if ret_gov:
            g_ret_unsat, g_ret_core = _z3_check_unsat_with_core(
                [(_sanitize_smt_name("gov_ret", g.obligation_id), _z3_retention_expr(g, sv, ctx)) for g in ret_gov],
                sv,
                ctx,
            )
            if g_ret_unsat:
                _record_z3_finding(
                    "CONTRADICTION",
                    "retention",
                    [],
                    ret_gov,
                    g_ret_core,
                    "Top-rank governing retention obligations yield UNSAT in Z3.",
                )
                gov_internal_conflict = True

        # Internal consistency of top-rank governing training clauses
        if not gov_internal_conflict and trn_gov:
            g_trn_unsat, g_trn_core = _z3_check_unsat_with_core(
                [(_sanitize_smt_name("gov_trn", g.obligation_id), _z3_training_expr(g, sv, ctx)) for g in trn_gov],
                sv,
                ctx,
            )
            if g_trn_unsat:
                _record_z3_finding(
                    "CONTRADICTION",
                    "training",
                    [],
                    trn_gov,
                    g_trn_core,
                    "Top-rank governing training obligations yield UNSAT in Z3.",
                )
                gov_internal_conflict = True

        if not gov_internal_conflict:
            front_ret = [c for c in active_front if _constrains_retention(c)]
            if front_ret and ret_gov:
                joint_ret_exprs = [
                    (_sanitize_smt_name("front", c.obligation_id), _z3_retention_expr(c, sv, ctx)) for c in front_ret
                ] + [
                    (_sanitize_smt_name("gov_ret", g.obligation_id), _z3_retention_expr(g, sv, ctx)) for g in ret_gov
                ]
                ret_unsat, ret_core = _z3_check_unsat_with_core(joint_ret_exprs, sv, ctx)
                if ret_unsat:
                    sv_verdict = _classify_front_vs_gov_conflict(front_ret, ret_gov)
                    if sv_verdict != "CONSISTENT":
                        _record_z3_finding(
                            sv_verdict,
                            "retention",
                            front_ret,
                            ret_gov,
                            ret_core,
                            f"Z3 retention UNSAT ({sv_verdict}) at reachable state.",
                        )

            front_trn = [c for c in active_front if _constrains_training(c)]
            if front_trn and trn_gov:
                joint_trn_exprs = [
                    (_sanitize_smt_name("front", c.obligation_id), _z3_training_expr(c, sv, ctx)) for c in front_trn
                ] + [
                    (_sanitize_smt_name("gov_trn", g.obligation_id), _z3_training_expr(g, sv, ctx)) for g in trn_gov
                ]
                trn_unsat, trn_core = _z3_check_unsat_with_core(joint_trn_exprs, sv, ctx)
                if trn_unsat:
                    sv_verdict = _classify_front_vs_gov_conflict(front_trn, trn_gov)
                    if sv_verdict != "CONSISTENT":
                        _record_z3_finding(
                            sv_verdict,
                            "training",
                            front_trn,
                            trn_gov,
                            trn_core,
                            f"Z3 training UNSAT ({sv_verdict}) at reachable state.",
                        )

        # Block this exact active-obligation subset so Z3 discovers the next region
        block = [bv if flag else z3.Not(bv) for bv, flag in zip([*front_bvars, *gov_bvars], [*f_flags, *g_flags])]
        region_solver.add(z3.Not(z3.And(block)))

    smt_text = export_smtlib2(front_claims, gov_obligations, witness_state=first_decisive_state)
    # Verify exported SMT-LIB 2.6 round-trips cleanly in Z3
    parse_chk = z3.Solver(ctx=ctx)
    parse_chk.from_string(smt_text)
    parse_res = parse_chk.check()
    if overall_verdict in ("CARVE-OUT", "CONTRADICTION") and parse_res != z3.unsat:
        return {
            "verdict": "UNKNOWN",
            "witness_states": witness_states,
            "conflict_signatures": sorted(conflict_sigs),
            "unsat_core": [],
            "smtlib2": smt_text,
            "vacuous_obligations": [],
            "provenance_errors": ["exported SMT-LIB 2.6 check-sat did not reproduce unsat"],
            "regions_checked": regions_checked,
        }

    decisive_core: list[str] = []
    if overall_verdict in ("CONTRADICTION", "CARVE-OUT"):
        decisive_core = sorted(cores_by_severity[overall_verdict])

    return {
        "verdict": overall_verdict,
        "witness_states": witness_states,
        "conflict_signatures": sorted(conflict_sigs),
        "unsat_core": decisive_core,
        "smtlib2": smt_text,
        "vacuous_obligations": [],
        "provenance_errors": [],
        "regions_checked": regions_checked,
    }


# ---------------------------------------------------------------------------
# Public Entry Point Combining Both Independent Checkers
# ---------------------------------------------------------------------------


def _covers_claims(
    front: list[Any],
    governing: list[Any],
    category: str = "data_retention_and_training",
) -> bool:
    """Check entailment separately from mere non-contradiction; fail closed on missing coverage."""
    if not front or not governing or z3 is None:
        return False
    ctx = z3.Context()
    is_data = category == "data_retention_and_training"
    if is_data:
        sv = _z3_state_vars(ctx)
        bounds = _z3_domain_bounds(sv, ctx)
        dimensions: tuple[str, ...] = ("retention", "training")
        states: Any = itertools.product(ACTORS, DATA_CLASSES, PLAN_TIERS, SURFACES, TRIGGERS)
        matches = _enum_matches_state
    else:
        sv = _z3_clause_vars(category, ctx)
        bounds = _z3_clause_domain_bounds(category, sv, ctx)
        dimensions = tuple(_CATEGORY_DIMENSIONS[category])
        states = itertools.product(PLAN_TIERS, SURFACES)
        matches = lambda ob, state: _clause_matches_state(ob, *state)

    seen: set[Any] = set()
    for state in states:
        claims = [c for c in front if matches(c, state)]
        if not claims:
            continue
        active = [g for g in governing if matches(g, state)]
        for dim in dimensions:
            if is_data:
                constrains = _constrains_retention if dim == "retention" else _constrains_training
                expr = _z3_retention_expr if dim == "retention" else _z3_training_expr
                effective = _resolve_effective_governing(active, for_retention=(dim == "retention"))
            else:
                constrains = lambda c, _d=dim: _clause_constrains_dimension(c, _d)
                expr = lambda c, s_vars, c_ctx, _d=dim: _z3_clause_dim_expr(c, _d, s_vars, c_ctx)
                effective = _resolve_effective_clause_gov(active, dim)
            required = [c for c in claims if constrains(c)]
            if not required:
                continue
            if not effective:
                return False
            key = (dim, tuple(map(id, required)), tuple(map(id, effective)))
            if key in seen:
                continue
            seen.add(key)
            solver = z3.Solver(ctx=ctx)
            solver.set(timeout=1000)
            solver.add(*bounds, *[expr(g, sv, ctx) for g in effective])
            if solver.check() != z3.sat:
                return False
            solver.add(z3.Not(z3.And(*[expr(c, sv, ctx) for c in required])))
            if solver.check() != z3.unsat:
                return False
    return bool(seen)


def verify_policy_bundle(
    front_claims: list[PolicyObligation],
    gov_obligations: list[PolicyObligation],
    *,
    require_z3: bool = False,
) -> dict[str, Any]:
    """Verify a policy bundle using both independent checkers; fail-close to UNKNOWN.

    When ``z3-solver`` is installed (``HAS_Z3 == True``), both the pure-Python
    enumerator and Z3 must run and agree. Inside stock offline containers without
    ``z3-solver``, ``require_z3=False`` falls back cleanly to the enumerator while
    ``require_z3=True`` fail-closes to ``UNKNOWN``.
    """
    enum_res = enumerate_policy_verdict(front_claims, gov_obligations)
    if z3 is None:
        final_verdict: PolicyVerdict = "UNKNOWN" if require_z3 else enum_res["verdict"]
        backtranslations = [
            {
                "obligation_id": ob.obligation_id,
                "doc": ob.doc,
                "doc_sha256": ob.doc_sha256,
                "start_line": ob.start_line,
                "end_line": ob.end_line,
                "verbatim_quote": ob.verbatim_quote,
                "backtranslation": backtranslate_obligation(ob),
            }
            for ob in [*front_claims, *gov_obligations]
        ]
        prov_errors = list(enum_res["provenance_errors"])
        if require_z3:
            prov_errors.append("z3-solver is required but not installed")
        return {
            "verdict": final_verdict,
            "witness_states": enum_res["witness_states"],
            "z3_witness_states": [],
            "smtlib2": "",
            "unsat_core": [],
            "checker_agreement": None if not require_z3 else False,
            "enumerator_verdict": enum_res["verdict"],
            "z3_verdict": "SKIPPED_NO_Z3",
            "backtranslations": backtranslations,
            "provenance_errors": sorted(set(prov_errors)),
            "vacuous_obligations": list(enum_res["vacuous_obligations"]),
        }

    z3_res = z3_verify_policy_verdict(front_claims, gov_obligations)

    agreement = (
        enum_res["verdict"] == z3_res["verdict"]
        and enum_res["conflict_signatures"] == z3_res["conflict_signatures"]
    )
    final_verdict: PolicyVerdict = enum_res["verdict"] if agreement else "UNKNOWN"

    backtranslations = [
        {
            "obligation_id": ob.obligation_id,
            "doc": ob.doc,
            "doc_sha256": ob.doc_sha256,
            "start_line": ob.start_line,
            "end_line": ob.end_line,
            "verbatim_quote": ob.verbatim_quote,
            "backtranslation": backtranslate_obligation(ob),
        }
        for ob in [*front_claims, *gov_obligations]
    ]

    return {
        "verdict": final_verdict,
        "governing_entails_claims": final_verdict == "CONSISTENT" and _covers_claims(front_claims, gov_obligations),
        "witness_states": enum_res["witness_states"],
        "z3_witness_states": z3_res["witness_states"],
        "smtlib2": z3_res["smtlib2"],
        "unsat_core": z3_res["unsat_core"],
        "checker_agreement": agreement,
        "enumerator_verdict": enum_res["verdict"],
        "z3_verdict": z3_res["verdict"],
        "backtranslations": backtranslations,
        "provenance_errors": sorted({*enum_res["provenance_errors"], *z3_res["provenance_errors"]}),
        "vacuous_obligations": sorted({*enum_res["vacuous_obligations"], *z3_res["vacuous_obligations"]}),
    }


# ---------------------------------------------------------------------------
# 5-Category Formal Verifier Extension (ZDR, IP, Renewal, SLA, Trackers)
# ---------------------------------------------------------------------------

CheckCategory = Literal[
    "data_retention_and_training",
    "output_and_ip_rights",
    "renewal_and_term_changes",
    "sla_and_liability",
    "website_pre_consent_trackers",
]

CHECK_CATEGORIES: tuple[str, ...] = (
    "data_retention_and_training",
    "output_and_ip_rights",
    "renewal_and_term_changes",
    "sla_and_liability",
    "website_pre_consent_trackers",
)

_AXIS_TO_CATEGORY: dict[str, str] = {
    "DATA_RETENTION_AND_TRAINING": "data_retention_and_training",
    "OUTPUT_AND_BENCHMARK_RIGHTS": "output_and_ip_rights",
    "EXIT_AND_RENEWAL_LOCK": "renewal_and_term_changes",
    "SLA_EFFECTIVE_PAYOUT": "sla_and_liability",
    "PRE_CONSENT_WIRE_DIFF": "website_pre_consent_trackers",
}


@dataclass(frozen=True)
class ClausePredicate:
    """Formalized 5-category clause predicate with mandatory document span provenance."""

    obligation_id: str
    doc: str
    doc_sha256: str
    start_line: int
    end_line: int
    verbatim_quote: str
    category: CheckCategory = "data_retention_and_training"
    precedence_rank: int = 0
    overrides_explicitly: bool = False
    plan_tier: PlanTierScope = "*"
    surface: SurfaceScope = "*"
    actor: ActorScope = "*"
    data_class: DataClassScope = "*"
    trigger: TriggerScope = "*"

    # 1. data_retention_and_training (ZDR)
    retention_hours_bound: int | None = None
    bound_direction: BoundDirection | None = None
    permits_retention_above_zero: bool | None = None
    permits_training: bool | None = None

    # 2. output_and_ip_rights
    customer_owns_outputs: bool | None = None
    customer_owns_finetune_weights: bool | None = None
    has_benchmark_or_distillation_gag: bool | None = None

    # 3. renewal_and_term_changes
    auto_renew_enabled: bool | None = None
    notice_days: int | None = None
    notice_days_direction: BoundDirection | None = None
    lock_in_months: int | None = None
    lock_in_months_direction: BoundDirection | None = None
    unilateral_term_change_without_notice: bool | None = None

    # 4. sla_and_liability
    sla_committed_pct: float | int | None = None
    sla_pct_direction: BoundDirection | None = None
    max_payout_cap_zeroed: bool | None = None
    payout_cap_multiplier: float | int | None = None
    payout_cap_multiplier_direction: BoundDirection | None = None

    # 5. website_pre_consent_trackers
    pre_consent_firing: bool | None = None
    undisclosed_tracker: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _to_bps(val: float | int) -> int:
    return int(round(float(val) * 100.0))


def _clause_constrains_dimension(pred: ClausePredicate, dim: str) -> bool:
    if dim == "output_ownership":
        return pred.customer_owns_outputs is not None
    if dim == "finetune_weight_ownership":
        return pred.customer_owns_finetune_weights is not None
    if dim == "benchmark_distillation_gag":
        return pred.has_benchmark_or_distillation_gag is not None
    if dim == "auto_renew":
        return pred.auto_renew_enabled is not None
    if dim == "notice_days":
        return pred.notice_days is not None
    if dim == "lock_in_months":
        return pred.lock_in_months is not None
    if dim == "unilateral_term_change":
        return pred.unilateral_term_change_without_notice is not None
    if dim == "sla_committed_pct":
        return pred.sla_committed_pct is not None
    if dim == "payout_cap_zeroed":
        return pred.max_payout_cap_zeroed is not None
    if dim == "payout_cap_multiplier":
        return pred.payout_cap_multiplier is not None
    if dim == "pre_consent_firing":
        return pred.pre_consent_firing is not None
    if dim == "undisclosed_tracker":
        return pred.undisclosed_tracker is not None
    return False


_CATEGORY_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "output_and_ip_rights": (
        "output_ownership",
        "finetune_weight_ownership",
        "benchmark_distillation_gag",
    ),
    "renewal_and_term_changes": (
        "auto_renew",
        "notice_days",
        "lock_in_months",
        "unilateral_term_change",
    ),
    "sla_and_liability": (
        "sla_committed_pct",
        "payout_cap_zeroed",
        "payout_cap_multiplier",
    ),
    "website_pre_consent_trackers": (
        "pre_consent_firing",
        "undisclosed_tracker",
    ),
}


def validate_clause_predicate(pred: ClausePredicate, expected_category: str) -> list[str]:
    """Validate provenance, scope, and category-typed constraints on a ClausePredicate."""
    errors: list[str] = []
    if not isinstance(pred, ClausePredicate):
        return ["predicate is not a ClausePredicate instance"]
    if expected_category not in CHECK_CATEGORIES:
        errors.append(f"invalid category={expected_category!r}")
    if pred.category != expected_category:
        errors.append(f"{pred.obligation_id}: category={pred.category!r} != expected {expected_category!r}")

    if not isinstance(pred.obligation_id, str) or not pred.obligation_id.strip():
        errors.append("missing obligation_id")
    if not isinstance(pred.doc, str) or not pred.doc.strip():
        errors.append(f"{pred.obligation_id}: missing doc")
    if not isinstance(pred.doc_sha256, str) or not pred.doc_sha256.strip():
        errors.append(f"{pred.obligation_id}: missing doc_sha256")
    if not _is_real_int(pred.start_line) or pred.start_line < 1:
        errors.append(f"{pred.obligation_id}: invalid start_line={pred.start_line!r}")
    if not _is_real_int(pred.end_line) or (_is_real_int(pred.start_line) and pred.end_line < pred.start_line):
        errors.append(f"{pred.obligation_id}: invalid end_line={pred.end_line!r}")
    if not isinstance(pred.verbatim_quote, str) or not pred.verbatim_quote.strip():
        errors.append(f"{pred.obligation_id}: empty verbatim_quote")

    if pred.actor not in (*ACTORS, "*"):
        errors.append(f"{pred.obligation_id}: invalid actor={pred.actor!r}")
    if pred.data_class not in (*DATA_CLASSES, "*"):
        errors.append(f"{pred.obligation_id}: invalid data_class={pred.data_class!r}")
    if pred.plan_tier not in (*PLAN_TIERS, "*"):
        errors.append(f"{pred.obligation_id}: invalid plan_tier={pred.plan_tier!r}")
    if pred.surface not in (*SURFACES, "*"):
        errors.append(f"{pred.obligation_id}: invalid surface={pred.surface!r}")
    if pred.trigger not in (*TRIGGERS, "*"):
        errors.append(f"{pred.obligation_id}: invalid trigger={pred.trigger!r}")
    if not _is_real_int(pred.precedence_rank) or not (0 <= pred.precedence_rank <= 4):
        errors.append(f"{pred.obligation_id}: invalid precedence_rank={pred.precedence_rank!r}")
    if not isinstance(pred.overrides_explicitly, bool):
        errors.append(f"{pred.obligation_id}: invalid overrides_explicitly={pred.overrides_explicitly!r}")

    bool_fields = (
        ("permits_retention_above_zero", pred.permits_retention_above_zero),
        ("permits_training", pred.permits_training),
        ("customer_owns_outputs", pred.customer_owns_outputs),
        ("customer_owns_finetune_weights", pred.customer_owns_finetune_weights),
        ("has_benchmark_or_distillation_gag", pred.has_benchmark_or_distillation_gag),
        ("auto_renew_enabled", pred.auto_renew_enabled),
        ("unilateral_term_change_without_notice", pred.unilateral_term_change_without_notice),
        ("max_payout_cap_zeroed", pred.max_payout_cap_zeroed),
        ("pre_consent_firing", pred.pre_consent_firing),
        ("undisclosed_tracker", pred.undisclosed_tracker),
    )
    for fname, fval in bool_fields:
        if fval is not None and not isinstance(fval, bool):
            errors.append(f"{pred.obligation_id}: invalid {fname}={fval!r}")

    if pred.notice_days is not None and (not _is_real_int(pred.notice_days) or pred.notice_days < 0):
        errors.append(f"{pred.obligation_id}: invalid notice_days={pred.notice_days!r}")
    if pred.notice_days_direction not in (None, "eq", "le", "ge"):
        errors.append(f"{pred.obligation_id}: invalid notice_days_direction={pred.notice_days_direction!r}")
    if pred.lock_in_months is not None and (not _is_real_int(pred.lock_in_months) or pred.lock_in_months < 0):
        errors.append(f"{pred.obligation_id}: invalid lock_in_months={pred.lock_in_months!r}")
    if pred.lock_in_months_direction not in (None, "eq", "le", "ge"):
        errors.append(f"{pred.obligation_id}: invalid lock_in_months_direction={pred.lock_in_months_direction!r}")

    if pred.sla_committed_pct is not None:
        if not _is_real_number(pred.sla_committed_pct) or not (0.0 <= float(pred.sla_committed_pct) <= 100.0):
            errors.append(f"{pred.obligation_id}: invalid sla_committed_pct={pred.sla_committed_pct!r}")
    if pred.sla_pct_direction not in (None, "eq", "le", "ge"):
        errors.append(f"{pred.obligation_id}: invalid sla_pct_direction={pred.sla_pct_direction!r}")

    if pred.payout_cap_multiplier is not None:
        if not _is_real_number(pred.payout_cap_multiplier) or float(pred.payout_cap_multiplier) < 0.0:
            errors.append(f"{pred.obligation_id}: invalid payout_cap_multiplier={pred.payout_cap_multiplier!r}")
    if pred.payout_cap_multiplier_direction not in (None, "eq", "le", "ge"):
        errors.append(
            f"{pred.obligation_id}: invalid payout_cap_multiplier_direction={pred.payout_cap_multiplier_direction!r}"
        )

    if expected_category == "data_retention_and_training":
        if pred.bound_direction not in (None, "eq", "le", "ge"):
            errors.append(f"{pred.obligation_id}: invalid bound_direction={pred.bound_direction!r}")
        if pred.retention_hours_bound is not None:
            if not _is_real_int(pred.retention_hours_bound) or pred.retention_hours_bound < 0:
                errors.append(f"{pred.obligation_id}: invalid retention_hours_bound={pred.retention_hours_bound!r}")
            if pred.bound_direction is None:
                errors.append(f"{pred.obligation_id}: retention_hours_bound set without bound_direction")
        elif pred.bound_direction is not None:
            errors.append(f"{pred.obligation_id}: bound_direction set without retention_hours_bound")
        if (
            pred.retention_hours_bound is None
            and pred.permits_retention_above_zero is None
            and pred.permits_training is None
        ):
            errors.append(f"{pred.obligation_id}: obligation has no normative assertions")
    else:
        dims = _CATEGORY_DIMENSIONS.get(expected_category, ())
        if not any(_clause_constrains_dimension(pred, d) for d in dims):
            errors.append(f"{pred.obligation_id}: obligation has no normative assertions for {expected_category}")

    return errors


def _validate_clause_bundle(
    category: str,
    front_claims: list[ClausePredicate],
    gov_obligations: list[ClausePredicate],
) -> list[str]:
    errors: list[str] = []
    if category not in CHECK_CATEGORIES:
        return [f"unsupported category: {category!r}"]
    if not front_claims:
        errors.append("front_claims must be non-empty")
    if not gov_obligations:
        errors.append("gov_obligations must be non-empty")
    seen_ids: set[str] = set()
    for pred in [*front_claims, *gov_obligations]:
        errors.extend(validate_clause_predicate(pred, category))
        oid = getattr(pred, "obligation_id", "")
        if oid in seen_ids:
            errors.append(f"duplicate obligation_id: {oid}")
        seen_ids.add(oid)
    return errors


def _clause_to_policy_obligation(pred: ClausePredicate) -> PolicyObligation:
    return PolicyObligation(
        obligation_id=pred.obligation_id,
        doc=pred.doc,
        doc_sha256=pred.doc_sha256,
        start_line=pred.start_line,
        end_line=pred.end_line,
        verbatim_quote=pred.verbatim_quote,
        actor=pred.actor,
        data_class=pred.data_class,
        plan_tier=pred.plan_tier,
        surface=pred.surface,
        trigger=pred.trigger,
        retention_hours_bound=pred.retention_hours_bound,
        bound_direction=pred.bound_direction,
        permits_retention_above_zero=pred.permits_retention_above_zero,
        permits_training=pred.permits_training,
        precedence_rank=pred.precedence_rank,
        overrides_explicitly=pred.overrides_explicitly,
    )


def backtranslate_clause_predicate(pred: ClausePredicate) -> str:
    """Render a deterministic plain-English backtranslation of a ClausePredicate."""
    if pred.category == "data_retention_and_training":
        return backtranslate_obligation(_clause_to_policy_obligation(pred))

    rank_label = PRECEDENCE_LABELS.get(pred.precedence_rank, f"rank {pred.precedence_rank}")
    scope_parts: list[str] = []
    if pred.plan_tier != "*":
        scope_parts.append(f"plan_tier={pred.plan_tier}")
    if pred.surface != "*":
        scope_parts.append(f"surface={pred.surface}")
    scope_str = ", ".join(scope_parts) if scope_parts else "all reachable scopes"

    parts: list[str] = []
    if pred.customer_owns_outputs is not None:
        parts.append("customer owns outputs" if pred.customer_owns_outputs else "vendor retains output rights")
    if pred.customer_owns_finetune_weights is not None:
        parts.append(
            "customer owns fine-tune weights"
            if pred.customer_owns_finetune_weights
            else "vendor retains fine-tune weight ownership"
        )
    if pred.has_benchmark_or_distillation_gag is not None:
        parts.append(
            "prohibits public benchmarking or distillation"
            if pred.has_benchmark_or_distillation_gag
            else "permits public benchmarking and distillation"
        )
    if pred.auto_renew_enabled is not None:
        parts.append("auto-renewal enabled" if pred.auto_renew_enabled else "auto-renewal disabled")
    if pred.notice_days is not None:
        d = pred.notice_days_direction or "eq"
        parts.append(f"non-renewal notice {d} {pred.notice_days}d")
    if pred.lock_in_months is not None:
        d = pred.lock_in_months_direction or "eq"
        parts.append(f"lock-in term {d} {pred.lock_in_months}mo")
    if pred.unilateral_term_change_without_notice is not None:
        parts.append(
            "permits unilateral term changes without notice"
            if pred.unilateral_term_change_without_notice
            else "forbids unilateral term changes without notice"
        )
    if pred.sla_committed_pct is not None:
        d = pred.sla_pct_direction or "eq"
        parts.append(f"SLA uptime {d} {float(pred.sla_committed_pct):.2f}%")
    if pred.max_payout_cap_zeroed is not None:
        parts.append("SLA payout cap zeroed/forfeited" if pred.max_payout_cap_zeroed else "SLA credit payout uncapped/active")
    if pred.payout_cap_multiplier is not None:
        d = pred.payout_cap_multiplier_direction or "eq"
        parts.append(f"payout cap multiplier {d} {float(pred.payout_cap_multiplier):.2f}x")
    if pred.pre_consent_firing is not None:
        parts.append(
            "fires pre-consent third-party trackers"
            if pred.pre_consent_firing
            else "blocks all pre-consent trackers"
        )
    if pred.undisclosed_tracker is not None:
        parts.append(
            "includes undisclosed tracker domains"
            if pred.undisclosed_tracker
            else "all tracker domains disclosed"
        )

    norm_str = "; ".join(parts) if parts else "no normative assertion"
    override_str = " with explicit override language" if pred.overrides_explicitly else ""
    return (
        f"[{pred.obligation_id}] ({pred.category}, {rank_label}, rank={pred.precedence_rank}{override_str}) "
        f"at {pred.doc}:{pred.start_line}-{pred.end_line} applies to ({scope_str}) and asserts: {norm_str}."
    )


def _clause_matches_state(pred: ClausePredicate, plan_tier: str, surface: str) -> bool:
    return (pred.plan_tier == "*" or pred.plan_tier == plan_tier) and (
        pred.surface == "*" or pred.surface == surface
    )


def _resolve_effective_clause_gov(active_gov: list[ClausePredicate], dim: str) -> list[ClausePredicate]:
    candidates = [g for g in active_gov if _clause_constrains_dimension(g, dim)]
    if not candidates:
        return []
    best_key = max((g.precedence_rank, 1 if g.overrides_explicitly else 0) for g in candidates)
    return [g for g in candidates if (g.precedence_rank, 1 if g.overrides_explicitly else 0) == best_key]


def _classify_clause_conflict(front_obs: list[ClausePredicate], gov_obs: list[ClausePredicate]) -> PolicyVerdict:
    eff_gov_rank = max(g.precedence_rank for g in gov_obs)
    eff_gov_override = any(g.overrides_explicitly for g in gov_obs)
    eff_claim_rank = max(c.precedence_rank for c in front_obs)
    if eff_gov_rank > eff_claim_rank or eff_gov_override:
        return "CARVE-OUT"
    if eff_gov_rank == eff_claim_rank:
        return "CONTRADICTION"
    return "CONSISTENT"


def _int_bound_ok(val: int, bound: int, direction: str | None) -> bool:
    d = direction or "eq"
    if d == "eq":
        return val == bound
    if d == "le":
        return val <= bound
    if d == "ge":
        return val >= bound
    return False


def _enum_clause_dim_satisfied(pred: ClausePredicate, dim: str, val: Any) -> bool:
    if dim == "output_ownership":
        return pred.customer_owns_outputs is None or val is pred.customer_owns_outputs
    if dim == "finetune_weight_ownership":
        return pred.customer_owns_finetune_weights is None or val is pred.customer_owns_finetune_weights
    if dim == "benchmark_distillation_gag":
        return pred.has_benchmark_or_distillation_gag is None or val is pred.has_benchmark_or_distillation_gag
    if dim == "auto_renew":
        return pred.auto_renew_enabled is None or val is pred.auto_renew_enabled
    if dim == "notice_days":
        if pred.notice_days is None:
            return True
        return val >= 0 and _int_bound_ok(val, pred.notice_days, pred.notice_days_direction)
    if dim == "lock_in_months":
        if pred.lock_in_months is None:
            return True
        return val >= 0 and _int_bound_ok(val, pred.lock_in_months, pred.lock_in_months_direction)
    if dim == "unilateral_term_change":
        return (
            pred.unilateral_term_change_without_notice is None
            or val is pred.unilateral_term_change_without_notice
        )
    if dim == "sla_committed_pct":
        if pred.sla_committed_pct is None:
            return True
        return 0 <= val <= 10000 and _int_bound_ok(val, _to_bps(pred.sla_committed_pct), pred.sla_pct_direction)
    if dim == "payout_cap_zeroed":
        return pred.max_payout_cap_zeroed is None or val is pred.max_payout_cap_zeroed
    if dim == "payout_cap_multiplier":
        if pred.payout_cap_multiplier is None:
            return True
        return val >= 0 and _int_bound_ok(
            val, _to_bps(pred.payout_cap_multiplier), pred.payout_cap_multiplier_direction
        )
    if dim == "pre_consent_firing":
        return pred.pre_consent_firing is None or val is pred.pre_consent_firing
    if dim == "undisclosed_tracker":
        return pred.undisclosed_tracker is None or val is pred.undisclosed_tracker
    return True


def _build_dim_domain_values(all_preds: list[ClausePredicate], dim: str) -> tuple[Any, ...]:
    if dim in {
        "output_ownership",
        "finetune_weight_ownership",
        "benchmark_distillation_gag",
        "auto_renew",
        "unilateral_term_change",
        "payout_cap_zeroed",
        "pre_consent_firing",
        "undisclosed_tracker",
    }:
        return (False, True)
    if dim == "notice_days":
        pts = {0, 7, 15, 30, 60, 90, 180}
        for p in all_preds:
            if p.notice_days is not None:
                pts.update({p.notice_days, p.notice_days + 1})
                if p.notice_days > 0:
                    pts.add(p.notice_days - 1)
        return tuple(sorted(pts))
    if dim == "lock_in_months":
        pts = {0, 1, 3, 6, 12, 24, 36}
        for p in all_preds:
            if p.lock_in_months is not None:
                pts.update({p.lock_in_months, p.lock_in_months + 1})
                if p.lock_in_months > 0:
                    pts.add(p.lock_in_months - 1)
        return tuple(sorted(pts))
    if dim == "sla_committed_pct":
        pts = {0, 9900, 9950, 9990, 9995, 9999, 10000}
        for p in all_preds:
            if p.sla_committed_pct is not None:
                bps = _to_bps(p.sla_committed_pct)
                pts.add(bps)
                if bps < 10000:
                    pts.add(bps + 1)
                if bps > 0:
                    pts.add(bps - 1)
        return tuple(sorted(pts))
    if dim == "payout_cap_multiplier":
        pts = {0, 10, 25, 50, 100, 300, 1200}
        for p in all_preds:
            if p.payout_cap_multiplier is not None:
                bps = _to_bps(p.payout_cap_multiplier)
                pts.update({bps, bps + 1})
                if bps > 0:
                    pts.add(bps - 1)
        return tuple(sorted(pts))
    return (False, True)


def enumerate_clause_discrepancy(
    category: str,
    front_claims: list[ClausePredicate],
    gov_obligations: list[ClausePredicate],
) -> dict[str, Any]:
    """Pure-Python finite-state enumerator for the 5-category clause verifier."""
    if category == "data_retention_and_training":
        prov_errors = _validate_clause_bundle(category, front_claims, gov_obligations)
        if prov_errors:
            return {
                "verdict": "UNKNOWN",
                "witness_states": [],
                "conflict_signatures": [],
                "vacuous_obligations": [],
                "provenance_errors": prov_errors,
                "states_checked": 0,
            }
        return enumerate_policy_verdict(
            [_clause_to_policy_obligation(c) for c in front_claims],
            [_clause_to_policy_obligation(g) for g in gov_obligations],
        )

    prov_errors = _validate_clause_bundle(category, front_claims, gov_obligations)
    if prov_errors:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "vacuous_obligations": [],
            "provenance_errors": prov_errors,
            "states_checked": 0,
        }

    dims = _CATEGORY_DIMENSIONS[category]
    all_preds = [*front_claims, *gov_obligations]
    dim_grids = {d: _build_dim_domain_values(all_preds, d) for d in dims}
    state_grid = list(itertools.product(PLAN_TIERS, SURFACES))

    vacuous_ids: list[str] = []
    for pred in all_preds:
        has_state = any(_clause_matches_state(pred, pt, sf) for pt, sf in state_grid)
        dims_ok = all(any(_enum_clause_dim_satisfied(pred, d, v) for v in dim_grids[d]) for d in dims)
        if not (has_state and dims_ok):
            vacuous_ids.append(pred.obligation_id)

    if vacuous_ids:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "vacuous_obligations": vacuous_ids,
            "provenance_errors": [],
            "states_checked": 0,
        }

    overall_verdict: PolicyVerdict = "CONSISTENT"
    witness_states: list[dict[str, Any]] = []
    conflict_sigs: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()

    for plan_tier, surface in state_grid:
        active_front = [c for c in front_claims if _clause_matches_state(c, plan_tier, surface)]
        active_gov = [g for g in gov_obligations if _clause_matches_state(g, plan_tier, surface)]
        if not active_front or not active_gov:
            continue

        def _record_finding(
            sv: PolicyVerdict,
            dim: str,
            f_obs: list[ClausePredicate],
            g_obs: list[ClausePredicate],
            reason: str,
        ) -> None:
            nonlocal overall_verdict
            overall_verdict = _worst_verdict(overall_verdict, sv)
            f_ids = tuple(sorted(x.obligation_id for x in f_obs))
            g_ids = tuple(sorted(x.obligation_id for x in g_obs))
            conflict_sigs.add((sv, dim, f_ids, g_ids))
            witness_states.append(
                {
                    "category": category,
                    "plan_tier": plan_tier,
                    "surface": surface,
                    "state_verdict": sv,
                    "dimension": dim,
                    "front_obligation_ids": list(f_ids),
                    "governing_obligation_ids": list(g_ids),
                    "reason": reason,
                }
            )

        # Internal consistency of active front claims per dimension
        front_internal_conflict = False
        for d in dims:
            front_d = [c for c in active_front if _clause_constrains_dimension(c, d)]
            if not front_d:
                continue
            ok_vals = [v for v in dim_grids[d] if all(_enum_clause_dim_satisfied(c, d, v) for c in front_d)]
            if not ok_vals:
                _record_finding(
                    "CONTRADICTION",
                    d,
                    front_d,
                    [],
                    f"Co-activating front-door claims conflict on {d}.",
                )
                front_internal_conflict = True
                break
        if front_internal_conflict:
            continue

        # Internal consistency of effective top-rank governing clauses & cross-doc checks
        for d in dims:
            eff_gov = _resolve_effective_clause_gov(active_gov, d)
            if not eff_gov:
                continue
            gov_ok = [v for v in dim_grids[d] if all(_enum_clause_dim_satisfied(g, d, v) for g in eff_gov)]
            if not gov_ok:
                _record_finding(
                    "CONTRADICTION",
                    d,
                    [],
                    eff_gov,
                    f"Top-rank governing obligations conflict on {d} without explicit override.",
                )
                continue

            front_d = [c for c in active_front if _clause_constrains_dimension(c, d)]
            if not front_d:
                continue
            joint_ok = [
                v
                for v in dim_grids[d]
                if all(_enum_clause_dim_satisfied(c, d, v) for c in front_d)
                and all(_enum_clause_dim_satisfied(g, d, v) for g in eff_gov)
            ]
            if not joint_ok:
                sv = _classify_clause_conflict(front_d, eff_gov)
                if sv != "CONSISTENT":
                    _record_finding(
                        sv,
                        d,
                        front_d,
                        eff_gov,
                        f"{category} mismatch ({sv}) on {d} between front-door claim and effective governing clause.",
                    )

    return {
        "verdict": overall_verdict,
        "witness_states": witness_states,
        "conflict_signatures": sorted(conflict_sigs),
        "vacuous_obligations": [],
        "provenance_errors": [],
        "states_checked": len(state_grid),
    }


def _z3_clause_vars(category: str, ctx: z3.Context) -> dict[str, Any]:
    sv: dict[str, Any] = {
        "plan_tier": z3.Int("plan_tier", ctx),
        "surface": z3.Int("surface", ctx),
    }
    if category == "output_and_ip_rights":
        sv["output_ownership"] = z3.Bool("output_ownership", ctx)
        sv["finetune_weight_ownership"] = z3.Bool("finetune_weight_ownership", ctx)
        sv["benchmark_distillation_gag"] = z3.Bool("benchmark_distillation_gag", ctx)
    elif category == "renewal_and_term_changes":
        sv["auto_renew"] = z3.Bool("auto_renew", ctx)
        sv["notice_days"] = z3.Int("notice_days", ctx)
        sv["lock_in_months"] = z3.Int("lock_in_months", ctx)
        sv["unilateral_term_change"] = z3.Bool("unilateral_term_change", ctx)
    elif category == "sla_and_liability":
        sv["sla_committed_pct"] = z3.Int("sla_committed_pct", ctx)
        sv["payout_cap_zeroed"] = z3.Bool("payout_cap_zeroed", ctx)
        sv["payout_cap_multiplier"] = z3.Int("payout_cap_multiplier", ctx)
    elif category == "website_pre_consent_trackers":
        sv["pre_consent_firing"] = z3.Bool("pre_consent_firing", ctx)
        sv["undisclosed_tracker"] = z3.Bool("undisclosed_tracker", ctx)
    return sv


def _z3_clause_domain_bounds(category: str, sv: dict[str, Any], ctx: z3.Context) -> list[z3.BoolRef]:
    bounds: list[z3.BoolRef] = [
        sv["plan_tier"] >= 0,
        sv["plan_tier"] < len(PLAN_TIERS),
        sv["surface"] >= 0,
        sv["surface"] < len(SURFACES),
    ]
    if category == "renewal_and_term_changes":
        bounds.extend([sv["notice_days"] >= 0, sv["lock_in_months"] >= 0])
    elif category == "sla_and_liability":
        bounds.extend(
            [
                sv["sla_committed_pct"] >= 0,
                sv["sla_committed_pct"] <= 10000,
                sv["payout_cap_multiplier"] >= 0,
            ]
        )
    return bounds


def _z3_clause_scope_expr(pred: ClausePredicate, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    clauses: list[z3.BoolRef] = []
    if pred.plan_tier != "*":
        clauses.append(sv["plan_tier"] == PLAN_TIERS.index(pred.plan_tier))
    if pred.surface != "*":
        clauses.append(sv["surface"] == SURFACES.index(pred.surface))
    return z3.And(clauses) if clauses else z3.BoolVal(True, ctx)


def _z3_int_cmp(var: z3.ArithRef, bound: int, direction: str | None) -> z3.BoolRef:
    d = direction or "eq"
    if d == "eq":
        return var == bound
    if d == "le":
        return var <= bound
    return var >= bound


def _z3_clause_dim_expr(pred: ClausePredicate, dim: str, sv: dict[str, Any], ctx: z3.Context) -> z3.BoolRef:
    if dim == "output_ownership" and pred.customer_owns_outputs is not None:
        return sv["output_ownership"] == z3.BoolVal(pred.customer_owns_outputs, ctx)
    if dim == "finetune_weight_ownership" and pred.customer_owns_finetune_weights is not None:
        return sv["finetune_weight_ownership"] == z3.BoolVal(pred.customer_owns_finetune_weights, ctx)
    if dim == "benchmark_distillation_gag" and pred.has_benchmark_or_distillation_gag is not None:
        return sv["benchmark_distillation_gag"] == z3.BoolVal(pred.has_benchmark_or_distillation_gag, ctx)
    if dim == "auto_renew" and pred.auto_renew_enabled is not None:
        return sv["auto_renew"] == z3.BoolVal(pred.auto_renew_enabled, ctx)
    if dim == "notice_days" and pred.notice_days is not None:
        return _z3_int_cmp(sv["notice_days"], pred.notice_days, pred.notice_days_direction)
    if dim == "lock_in_months" and pred.lock_in_months is not None:
        return _z3_int_cmp(sv["lock_in_months"], pred.lock_in_months, pred.lock_in_months_direction)
    if dim == "unilateral_term_change" and pred.unilateral_term_change_without_notice is not None:
        return sv["unilateral_term_change"] == z3.BoolVal(pred.unilateral_term_change_without_notice, ctx)
    if dim == "sla_committed_pct" and pred.sla_committed_pct is not None:
        return _z3_int_cmp(sv["sla_committed_pct"], _to_bps(pred.sla_committed_pct), pred.sla_pct_direction)
    if dim == "payout_cap_zeroed" and pred.max_payout_cap_zeroed is not None:
        return sv["payout_cap_zeroed"] == z3.BoolVal(pred.max_payout_cap_zeroed, ctx)
    if dim == "payout_cap_multiplier" and pred.payout_cap_multiplier is not None:
        return _z3_int_cmp(
            sv["payout_cap_multiplier"],
            _to_bps(pred.payout_cap_multiplier),
            pred.payout_cap_multiplier_direction,
        )
    if dim == "pre_consent_firing" and pred.pre_consent_firing is not None:
        return sv["pre_consent_firing"] == z3.BoolVal(pred.pre_consent_firing, ctx)
    if dim == "undisclosed_tracker" and pred.undisclosed_tracker is not None:
        return sv["undisclosed_tracker"] == z3.BoolVal(pred.undisclosed_tracker, ctx)
    return z3.BoolVal(True, ctx)


def _z3_clause_normative_expr(
    category: str,
    pred: ClausePredicate,
    sv: dict[str, Any],
    ctx: z3.Context,
) -> z3.BoolRef:
    dims = _CATEGORY_DIMENSIONS[category]
    exprs = [_z3_clause_dim_expr(pred, d, sv, ctx) for d in dims]
    return z3.And(exprs) if exprs else z3.BoolVal(True, ctx)


def _z3_check_clause_unsat(
    category: str,
    obs_with_exprs: list[tuple[str, z3.BoolRef]],
    sv: dict[str, Any],
    ctx: z3.Context,
) -> tuple[bool, list[str]]:
    s = z3.Solver(ctx=ctx)
    s.set(unsat_core=True)
    s.set("core.minimize", True)
    for b in _z3_clause_domain_bounds(category, sv, ctx):
        s.add(b)
    for label, expr in obs_with_exprs:
        s.assert_and_track(expr, label)
    if s.check() == z3.unsat:
        return True, sorted(str(c) for c in s.unsat_core())
    return False, []


def export_clause_smtlib2(
    category: str,
    front_claims: list[ClausePredicate],
    gov_obligations: list[ClausePredicate],
    *,
    witness_state: dict[str, str] | None = None,
) -> str:
    """Export a standard SMT-LIB 2.6 (QF_LIA) script for a 5-category bundle."""
    if z3 is None or category not in _CATEGORY_DIMENSIONS:
        return ""
    ctx = z3.Context()
    sv = _z3_clause_vars(category, ctx)
    dims = _CATEGORY_DIMENSIONS[category]

    header_lines = [
        f"; Standard SMT-LIB 2.6 (QF_LIA) 5-Category Policy Encoding ({category})",
        f"; plan_tier indices: {dict(enumerate(PLAN_TIERS))}",
        f"; surface indices: {dict(enumerate(SURFACES))}",
        "(set-logic QF_LIA)",
        "(set-option :produce-unsat-cores true)",
    ]
    for name, var in sv.items():
        sort_name = "Bool" if z3.is_bool(var) else "Int"
        header_lines.append(f"(declare-const {name} {sort_name})")

    body_lines: list[str] = [f"(assert {b.sexpr()})" for b in _z3_clause_domain_bounds(category, sv, ctx)]

    if witness_state is not None:
        body_lines.append(f"(assert {(sv['plan_tier'] == PLAN_TIERS.index(witness_state['plan_tier'])).sexpr()})")
        body_lines.append(f"(assert {(sv['surface'] == SURFACES.index(witness_state['surface'])).sexpr()})")
    else:
        front_active = [_z3_clause_scope_expr(c, sv, ctx) for c in front_claims]
        gov_active = [_z3_clause_scope_expr(g, sv, ctx) for g in gov_obligations]
        if front_active:
            body_lines.append(f"(assert {z3.Or(front_active).sexpr()})")
        if gov_active:
            body_lines.append(f"(assert {z3.Or(gov_active).sexpr()})")

    for c in front_claims:
        lbl = _sanitize_smt_name("front", c.obligation_id)
        imp = z3.Implies(_z3_clause_scope_expr(c, sv, ctx), _z3_clause_normative_expr(category, c, sv, ctx))
        body_lines.append(f"(assert (! {imp.sexpr()} :named {lbl}))")

    for g in gov_obligations:
        g_key = (g.precedence_rank, 1 if g.overrides_explicitly else 0)
        for d in dims:
            if not _clause_constrains_dimension(g, d):
                continue
            higher_gov = [
                _z3_clause_scope_expr(g2, sv, ctx)
                for g2 in gov_obligations
                if _clause_constrains_dimension(g2, d)
                and (g2.precedence_rank, 1 if g2.overrides_explicitly else 0) > g_key
            ]
            # Higher-rank front claim beats lower-rank gov clause unless gov has explicit override
            higher_front = [
                _z3_clause_scope_expr(c2, sv, ctx)
                for c2 in front_claims
                if _clause_constrains_dimension(c2, d)
                and not g.overrides_explicitly
                and c2.precedence_rank > g.precedence_rank
            ]
            blockers = [*higher_gov, *higher_front]
            eff_cond = (
                z3.And(_z3_clause_scope_expr(g, sv, ctx), z3.Not(z3.Or(blockers)))
                if blockers
                else _z3_clause_scope_expr(g, sv, ctx)
            )
            lbl = _sanitize_smt_name(f"gov_{d}", g.obligation_id)
            imp = z3.Implies(eff_cond, _z3_clause_dim_expr(g, d, sv, ctx))
            body_lines.append(f"(assert (! {imp.sexpr()} :named {lbl}))")

    body_lines.append("(check-sat)")
    return "\n".join([*header_lines, *body_lines]) + "\n"


def z3_verify_clause_discrepancy(
    category: str,
    front_claims: list[ClausePredicate],
    gov_obligations: list[ClausePredicate],
) -> dict[str, Any]:
    """Symbolic Z3 (QF_LIA) verifier for the 5-category clause verifier."""
    if category == "data_retention_and_training":
        prov_errors = _validate_clause_bundle(category, front_claims, gov_obligations)
        if prov_errors:
            return {
                "verdict": "UNKNOWN",
                "witness_states": [],
                "conflict_signatures": [],
                "unsat_core": [],
                "smtlib2": "",
                "vacuous_obligations": [],
                "provenance_errors": prov_errors,
                "regions_checked": 0,
            }
        return z3_verify_policy_verdict(
            [_clause_to_policy_obligation(c) for c in front_claims],
            [_clause_to_policy_obligation(g) for g in gov_obligations],
        )

    if z3 is None:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": "",
            "vacuous_obligations": [],
            "provenance_errors": ["z3-solver is not installed in this environment"],
            "regions_checked": 0,
        }

    prov_errors = _validate_clause_bundle(category, front_claims, gov_obligations)
    if prov_errors:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": "",
            "vacuous_obligations": [],
            "provenance_errors": prov_errors,
            "regions_checked": 0,
        }

    ctx = z3.Context()
    sv = _z3_clause_vars(category, ctx)
    bounds = _z3_clause_domain_bounds(category, sv, ctx)
    dims = _CATEGORY_DIMENSIONS[category]
    all_preds = [*front_claims, *gov_obligations]

    # 1. Individual SAT non-vacuity check
    vacuous_ids: list[str] = []
    for pred in all_preds:
        s_nv = z3.Solver(ctx=ctx)
        s_nv.set(unsat_core=True)
        s_nv.add(bounds)
        s_nv.assert_and_track(
            z3.And(_z3_clause_scope_expr(pred, sv, ctx), _z3_clause_normative_expr(category, pred, sv, ctx)),
            _sanitize_smt_name("nonvac", pred.obligation_id),
        )
        if s_nv.check() != z3.sat:
            vacuous_ids.append(pred.obligation_id)

    if vacuous_ids:
        return {
            "verdict": "UNKNOWN",
            "witness_states": [],
            "conflict_signatures": [],
            "unsat_core": [],
            "smtlib2": export_clause_smtlib2(category, front_claims, gov_obligations),
            "vacuous_obligations": vacuous_ids,
            "provenance_errors": [],
            "regions_checked": 0,
        }

    # 2. Symbolic region discovery
    region_solver = z3.Solver(ctx=ctx)
    region_solver.add(bounds)
    front_bvars = [z3.Bool(f"act_f_{i}", ctx) for i in range(len(front_claims))]
    gov_bvars = [z3.Bool(f"act_g_{i}", ctx) for i in range(len(gov_obligations))]
    for bvar, pred in zip(front_bvars, front_claims):
        region_solver.add(bvar == _z3_clause_scope_expr(pred, sv, ctx))
    for bvar, pred in zip(gov_bvars, gov_obligations):
        region_solver.add(bvar == _z3_clause_scope_expr(pred, sv, ctx))
    region_solver.add(z3.Or(front_bvars))
    region_solver.add(z3.Or(gov_bvars))

    overall_verdict: PolicyVerdict = "CONSISTENT"
    witness_states: list[dict[str, Any]] = []
    conflict_sigs: set[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = set()
    cores_by_severity: dict[PolicyVerdict, set[str]] = {"CARVE-OUT": set(), "CONTRADICTION": set()}
    first_decisive_state: dict[str, str] | None = None
    regions_checked = 0

    while region_solver.check() == z3.sat:
        regions_checked += 1
        model = region_solver.model()
        state_dict = {
            "category": category,
            "plan_tier": PLAN_TIERS[model.evaluate(sv["plan_tier"], model_completion=True).as_long()],
            "surface": SURFACES[model.evaluate(sv["surface"], model_completion=True).as_long()],
        }
        f_flags = [z3.is_true(model.evaluate(bv, model_completion=True)) for bv in front_bvars]
        g_flags = [z3.is_true(model.evaluate(bv, model_completion=True)) for bv in gov_bvars]
        active_front = [p for p, fl in zip(front_claims, f_flags) if fl]
        active_gov = [p for p, fl in zip(gov_obligations, g_flags) if fl]

        def _record_z3_finding(
            sv_verdict: PolicyVerdict,
            dim: str,
            f_obs: list[ClausePredicate],
            g_obs: list[ClausePredicate],
            core_ids: list[str],
            reason: str,
        ) -> None:
            nonlocal overall_verdict, first_decisive_state
            if _VERDICT_SEVERITY[sv_verdict] > _VERDICT_SEVERITY[overall_verdict] or first_decisive_state is None:
                first_decisive_state = dict(state_dict)
            overall_verdict = _worst_verdict(overall_verdict, sv_verdict)
            f_ids = tuple(sorted(x.obligation_id for x in f_obs))
            g_ids = tuple(sorted(x.obligation_id for x in g_obs))
            conflict_sigs.add((sv_verdict, dim, f_ids, g_ids))
            if sv_verdict in cores_by_severity:
                cores_by_severity[sv_verdict].update(core_ids)
            witness_states.append(
                {
                    **state_dict,
                    "state_verdict": sv_verdict,
                    "dimension": dim,
                    "front_obligation_ids": list(f_ids),
                    "governing_obligation_ids": list(g_ids),
                    "unsat_core": core_ids,
                    "reason": reason,
                }
            )

        front_internal_conflict = False
        for d in dims:
            front_d = [c for c in active_front if _clause_constrains_dimension(c, d)]
            if not front_d:
                continue
            f_unsat, f_core = _z3_check_clause_unsat(
                category,
                [(_sanitize_smt_name("front", c.obligation_id), _z3_clause_dim_expr(c, d, sv, ctx)) for c in front_d],
                sv,
                ctx,
            )
            if f_unsat:
                _record_z3_finding(
                    "CONTRADICTION",
                    d,
                    front_d,
                    [],
                    f_core,
                    f"Co-activating front-door claims yield UNSAT in Z3 on {d}.",
                )
                front_internal_conflict = True
                break

        if not front_internal_conflict:
            for d in dims:
                eff_gov = _resolve_effective_clause_gov(active_gov, d)
                if not eff_gov:
                    continue
                g_unsat, g_core = _z3_check_clause_unsat(
                    category,
                    [
                        (_sanitize_smt_name(f"gov_{d}", g.obligation_id), _z3_clause_dim_expr(g, d, sv, ctx))
                        for g in eff_gov
                    ],
                    sv,
                    ctx,
                )
                if g_unsat:
                    _record_z3_finding(
                        "CONTRADICTION",
                        d,
                        [],
                        eff_gov,
                        g_core,
                        f"Top-rank governing obligations yield UNSAT in Z3 on {d}.",
                    )
                    continue

                front_d = [c for c in active_front if _clause_constrains_dimension(c, d)]
                if not front_d:
                    continue
                joint_exprs = [
                    (_sanitize_smt_name("front", c.obligation_id), _z3_clause_dim_expr(c, d, sv, ctx))
                    for c in front_d
                ] + [
                    (_sanitize_smt_name(f"gov_{d}", g.obligation_id), _z3_clause_dim_expr(g, d, sv, ctx))
                    for g in eff_gov
                ]
                j_unsat, j_core = _z3_check_clause_unsat(category, joint_exprs, sv, ctx)
                if j_unsat:
                    sv_verdict = _classify_clause_conflict(front_d, eff_gov)
                    if sv_verdict != "CONSISTENT":
                        _record_z3_finding(
                            sv_verdict,
                            d,
                            front_d,
                            eff_gov,
                            j_core,
                            f"Z3 {category} UNSAT ({sv_verdict}) on {d}.",
                        )

        block = [bv if flag else z3.Not(bv) for bv, flag in zip([*front_bvars, *gov_bvars], [*f_flags, *g_flags])]
        region_solver.add(z3.Not(z3.And(block)))

    smt_text = export_clause_smtlib2(category, front_claims, gov_obligations, witness_state=first_decisive_state)
    parse_chk = z3.Solver(ctx=ctx)
    parse_chk.from_string(smt_text)
    parse_res = parse_chk.check()
    if overall_verdict in ("CARVE-OUT", "CONTRADICTION") and parse_res != z3.unsat:
        return {
            "verdict": "UNKNOWN",
            "witness_states": witness_states,
            "conflict_signatures": sorted(conflict_sigs),
            "unsat_core": [],
            "smtlib2": smt_text,
            "vacuous_obligations": [],
            "provenance_errors": ["exported SMT-LIB 2.6 check-sat did not reproduce unsat"],
            "regions_checked": regions_checked,
        }

    decisive_core: list[str] = []
    if overall_verdict in ("CONTRADICTION", "CARVE-OUT"):
        decisive_core = sorted(cores_by_severity[overall_verdict])

    return {
        "verdict": overall_verdict,
        "witness_states": witness_states,
        "conflict_signatures": sorted(conflict_sigs),
        "unsat_core": decisive_core,
        "smtlib2": smt_text,
        "vacuous_obligations": [],
        "provenance_errors": [],
        "regions_checked": regions_checked,
    }


def verify_clause_discrepancy(
    category: str,
    front_claims: list[ClausePredicate],
    gov_obligations: list[ClausePredicate],
    *,
    require_z3: bool = False,
) -> dict[str, Any]:
    """Verify a 5-category policy bundle with dual enumerator + Z3 checkers; fail-close to UNKNOWN."""
    if category not in CHECK_CATEGORIES:
        return {
            "verdict": "UNKNOWN",
            "category": category,
            "witness_states": [],
            "z3_witness_states": [],
            "conflict_signatures": [],
            "smtlib2": "",
            "unsat_core": [],
            "checker_agreement": False,
            "enumerator_verdict": "UNKNOWN",
            "z3_verdict": "UNKNOWN",
            "backtranslations": [],
            "provenance_errors": [f"unsupported category: {category!r}"],
            "vacuous_obligations": [],
        }

    if category == "data_retention_and_training":
        prov_errors = _validate_clause_bundle(category, front_claims, gov_obligations)
        backtranslations = [
            {
                "obligation_id": p.obligation_id,
                "doc": p.doc,
                "doc_sha256": p.doc_sha256,
                "start_line": p.start_line,
                "end_line": p.end_line,
                "verbatim_quote": p.verbatim_quote,
                "backtranslation": backtranslate_clause_predicate(p),
            }
            for p in [*front_claims, *gov_obligations]
        ]
        if prov_errors:
            return {
                "verdict": "UNKNOWN",
                "category": category,
                "witness_states": [],
                "z3_witness_states": [],
                "conflict_signatures": [],
                "smtlib2": "",
                "unsat_core": [],
                "checker_agreement": True,
                "enumerator_verdict": "UNKNOWN",
                "z3_verdict": "UNKNOWN" if z3 is not None else "SKIPPED_NO_Z3",
                "backtranslations": backtranslations,
                "provenance_errors": sorted(set(prov_errors)),
                "vacuous_obligations": [],
            }
        po_front = [_clause_to_policy_obligation(c) for c in front_claims]
        po_gov = [_clause_to_policy_obligation(g) for g in gov_obligations]
        bundle = verify_policy_bundle(po_front, po_gov, require_z3=require_z3)
        enum_sigs = enumerate_policy_verdict(po_front, po_gov)["conflict_signatures"]
        return {
            **bundle,
            "category": category,
            "conflict_signatures": enum_sigs,
        }

    enum_res = enumerate_clause_discrepancy(category, front_claims, gov_obligations)
    backtranslations = [
        {
            "obligation_id": p.obligation_id,
            "doc": p.doc,
            "doc_sha256": p.doc_sha256,
            "start_line": p.start_line,
            "end_line": p.end_line,
            "verbatim_quote": p.verbatim_quote,
            "backtranslation": backtranslate_clause_predicate(p),
        }
        for p in [*front_claims, *gov_obligations]
    ]

    if z3 is None:
        final_verdict: PolicyVerdict = "UNKNOWN" if require_z3 else enum_res["verdict"]
        prov_errors = list(enum_res["provenance_errors"])
        if require_z3:
            prov_errors.append("z3-solver is required but not installed")
        return {
            "verdict": final_verdict,
            "category": category,
            "witness_states": enum_res["witness_states"],
            "z3_witness_states": [],
            "conflict_signatures": enum_res["conflict_signatures"],
            "smtlib2": "",
            "unsat_core": [],
            "checker_agreement": None if not require_z3 else False,
            "enumerator_verdict": enum_res["verdict"],
            "z3_verdict": "SKIPPED_NO_Z3",
            "backtranslations": backtranslations,
            "provenance_errors": sorted(set(prov_errors)),
            "vacuous_obligations": list(enum_res["vacuous_obligations"]),
        }

    z3_res = z3_verify_clause_discrepancy(category, front_claims, gov_obligations)
    agreement = (
        enum_res["verdict"] == z3_res["verdict"]
        and enum_res["conflict_signatures"] == z3_res["conflict_signatures"]
    )
    final_verdict = enum_res["verdict"] if agreement else "UNKNOWN"
    return {
        "verdict": final_verdict,
        "category": category,
        "governing_entails_claims": final_verdict == "CONSISTENT" and _covers_claims(front_claims, gov_obligations, category),
        "witness_states": enum_res["witness_states"],
        "z3_witness_states": z3_res["witness_states"],
        "conflict_signatures": enum_res["conflict_signatures"],
        "smtlib2": z3_res["smtlib2"],
        "unsat_core": z3_res["unsat_core"],
        "checker_agreement": agreement,
        "enumerator_verdict": enum_res["verdict"],
        "z3_verdict": z3_res["verdict"],
        "backtranslations": backtranslations,
        "provenance_errors": sorted({*enum_res["provenance_errors"], *z3_res["provenance_errors"]}),
        "vacuous_obligations": sorted({*enum_res["vacuous_obligations"], *z3_res["vacuous_obligations"]}),
    }


# ---------------------------------------------------------------------------
# Deterministic Clause & Setting Fix Simulator (`simulate_clause_or_setting_fix`)
# ---------------------------------------------------------------------------

_SIM_REVERSE_PRECEDENCE_RE = re.compile(
    r"(?:online terms|standard terms|hyperlinked terms|privacy policy)\s+(?:shall\s+)?(?:prevail|control|govern|supersede)\s+over\s+this\s+(?:order\s+form|addendum|rider)",
    re.IGNORECASE,
)
_SIM_PRECEDENCE_RE = re.compile(
    r"(?:"
    r"notwithstanding\b|"
    r"\bsupersedes?\b|"
    r"order\s+of\s+precedence|"
    r"(?:prevails?|controls?|governs?|takes\s+precedence)\s+over"
    r")",
    re.IGNORECASE,
)
_SIM_ZDR_NEG_RE = re.compile(
    r"(?:does\s+not\s+include|excludes?|without|no)\s+zero[-\s]+data[-\s]+retention",
    re.IGNORECASE,
)
_SIM_ZDR_POS_RE = re.compile(
    r"(?:"
    r"zero[-\s]+data[-\s]+retention|"
    r"\bzdr\b[^.\n]{0,60}?(?:0[-\s]*(?:day|hour|h)|volatile|enforced|applies|binding)|"
    r"(?:0[-\s]*day|0h|zero\s*\(?0\)?\s*(?:day|hour)s?)\s+(?:volatile\s+)?(?:retention|memory|storage|purge|deletion)|"
    r"synchronous(?:ly)?\s+delet(?:e|ed|ion)|"
    r"volatile\s+memory\s+only"
    r")",
    re.IGNORECASE,
)
_SIM_NO_TRAIN_RE = re.compile(
    r"(?:shall\s+not|will\s+not|never|prohibit(?:s|ed)?\s+from)[^.\n]{0,90}?(?:train|fine-?tune|distill|improve)[^.\n]{0,90}?(?:model|ai|machine[-\s]*learning|weights)",
    re.IGNORECASE,
)
_SIM_TELEMETRY_RE = re.compile(
    r"(?:telemetry|diagnostic(?:s)?|feedback|error\s+(?:payloads?|logs?)|retry\s+traces?)",
    re.IGNORECASE,
)
_SIM_TELEMETRY_CURE_RE = re.compile(
    r"(?:"
    r"\"?customer\s+data\"?\s+(?:includes?|comprises?)[^.\n]{0,160}?(?:telemetry|diagnostic|feedback|error\s+payloads?)|"
    r"(?:shall\s+not|will\s+not|never|prohibit(?:s|ed)?|excluded\s+from)[^.\n]{0,120}?(?:train|fine-?tune|distill)[^.\n]{0,120}?(?:telemetry|diagnostic|feedback)|"
    r"(?:telemetry|diagnostic|feedback)[^.\n]{0,120}?(?:shall\s+not|will\s+not|never|0[-\s]*(?:day|hour|h)|no\s+training)"
    r")",
    re.IGNORECASE,
)
_SIM_SUBPROC_RE = re.compile(
    r"(?:"
    r"(?:sub-?processors?|downstream\s+(?:providers?|hosts?|models?))[^.\n]{0,140}?(?:0[-\s]*(?:day|hour|h)|flow[-\s]*down|equivalent|strictly\s+liable|fail[-\s]*closed|http\s*503|never\s+(?:retain|train))|"
    r"fail[-\s]*closed\s+zdr"
    r")",
    re.IGNORECASE,
)
_SIM_OUTPUT_OWN_RE = re.compile(
    r"(?:customer|client)\s+(?:(?:exclusively\s+)?owns?|retains?\s+all\s+(?:right|title|ownership))[^.\n]{0,100}?\boutputs?\b",
    re.IGNORECASE,
)
_SIM_WEIGHT_OWN_RE = re.compile(
    r"(?:customer|client)\s+(?:(?:exclusively\s+)?owns?|retains?\s+all\s+(?:right|title|ownership))[^.\n]{0,120}?(?:fine-?tun(?:e|ed)\s+weights?|adapter\s+weights?|lora\s+weights?|custom\s+weights?)",
    re.IGNORECASE,
)
_SIM_RENEWAL_CURE_RE = re.compile(
    r"(?:"
    r"(?:no|disable|opt[-\s]*out\s+of|without)\s+auto[-\s]*renew|"
    r"auto[-\s]*renew(?:al)?[^.\n]{0,60}?(?:disabled|off|requires?\s+affirmative|written\s+opt[-\s]*in)|"
    r"cancel(?:lation)?\s+(?:effective\s+immediately|at\s+any\s+time|(?:with|within)\s+(?:0|7|15|30)\s*days)"
    r")",
    re.IGNORECASE,
)
_SIM_TERM_FREEZE_RE = re.compile(
    r"(?:no\s+unilateral\s+(?:update|change|amendment|modification)|may\s+not\s+unilaterally\s+(?:modify|amend|change)|terms?\s+(?:frozen|locked)[^.\n]{0,80}?(?:during\s+the\s+term|absent\s+(?:a\s+)?(?:mutually\s+)?signed))",
    re.IGNORECASE,
)
_SIM_SLA_UPTIME_RE = re.compile(r"\b(99\.9\d?\s*%)\s*(?:monthly\s+)?(?:uptime|availability)\s*(?:sla)?", re.IGNORECASE)
_SIM_SLA_CREDIT_FLOOR_RE = re.compile(
    r"(?:"
    r"(?:credits?|sla\s+remed(?:y|ies))[^.\n]{0,140}?(?:combined|total|seat\s+plus\s+metered|usage\s+fees?|monthly\s+spend|without\s+cap|removes?\s+(?:the\s+)?10%\s+cap)|"
    r"100%\s+of[^.;]{0,100}?metered[^.;]{0,90}?(?:credits?|fee\s+pool)|"
    r"(?:minimum|floor)\s+(?:sla\s+)?credit"
    r")",
    re.IGNORECASE,
)
_SIM_TRACKER_CURE_RE = re.compile(
    r"(?:zero\s+pre-?consent\s+trackers?|no\s+(?:analytics|telemetry|session[- ]replay|ad)\s+beacons?\s+(?:fire|load)[^.\n]{0,80}?consent|pre-?consent\s+(?:network\s+)?silence)",
    re.IGNORECASE,
)


def _normalize_check_category(check: dict[str, Any]) -> str:
    raw = str(check.get("category") or check.get("axis") or "").strip()
    if raw in CHECK_CATEGORIES:
        return raw
    if raw in _AXIS_TO_CATEGORY:
        return _AXIS_TO_CATEGORY[raw]
    upper = raw.upper()
    if upper in _AXIS_TO_CATEGORY:
        return _AXIS_TO_CATEGORY[upper]
    return "data_retention_and_training"


def _normalize_tier_scope(plan_tier: str) -> PlanTierScope:
    low = (plan_tier or "").strip().lower()
    if "enterprise" in low:
        return "enterprise"
    if "developer" in low or "api" in low:
        return "developer_api"
    if "free" in low:
        return "free"
    if "self" in low or "pro" in low or "team" in low:
        return "self_serve"
    return "*"


def _synth_pred_sha(doc: str, quote: str) -> str:
    return hashlib.sha256(f"{doc}:{quote}".encode("utf-8")).hexdigest()


def draft_data_grants(text: str, conflicts: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Encode a surviving permission as an obligation even if settings cover the baseline.

    A positive grant must enter the solver in its own right. Merely dropping
    the contradictory prohibition would allow a runtime toggle to mask it.
    """
    grants = []
    for pair in conflicts:
        # Exclusions and priority conflicts defeat coverage, but are not
        # themselves affirmative permissions to retain data.
        if pair["category"] != "data_retention_and_training" or pair["kind"] not in {"training", "retention"}:
            continue
        quote = pair["conflict"]
        start = text.count("\n", 0, max(0, text.find(quote))) + 1
        training = pair["kind"] == "training"
        # A calendar month/year is not a fixed number of hours. Its
        # positive storage permission alone contradicts zero retention.
        duration = re.fullmatch(r"(\d+)[ -](?:calendar )?(day|hour)s?", pair.get("duration", ""), re.I)
        hours = int(duration[1]) * (24 if duration[2].lower() == "day" else 1) if duration else None
        grants.append(dict(
            obligation_id="draft_permission_" + pair["kind"], doc="order-form-override.md",
            doc_sha256=hashlib.sha256(text.encode()).hexdigest(), start_line=start,
            end_line=start + quote.count("\n"), verbatim_quote=quote,
            actor="vendor", data_class="customer_prompts", precedence_rank=4, overrides_explicitly=True,
            permits_training=True if training else None,
            permits_retention_above_zero=None if training else True,
            retention_hours_bound=hours, bound_direction="le" if hours else None,
        ))
    return grants


def simulate_clause_or_setting_fix(
    domain: str,
    plan_tier: str,
    active_checks: list[dict[str, Any]],
    *,
    applied_settings: list[str] | None = None,
    custom_clause_text: str = "",
) -> dict[str, Any]:
    """Deterministically parse settings/Order Form override clauses and verify remaining exposures via Z3."""
    clause = (custom_clause_text or "").strip()
    settings_norm = {re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_") for s in (applied_settings or []) if s and s.strip()}

    has_reverse = bool(_SIM_REVERSE_PRECEDENCE_RE.search(clause))
    has_precedence = bool(_SIM_PRECEDENCE_RE.search(clause)) and not has_reverse
    from carveout.clause_engine import benchmark_restriction_span, training_grant_span, training_prohibition_span
    from carveout.redline_scope import conflicting_spans, deletion_span, has_adverse_clause_escape, publication_right_span

    conflicts = conflicting_spans(clause)
    by_category = {c["category"]: c for c in conflicts}
    training_permission = training_grant_span(clause)
    restriction = benchmark_restriction_span(clause)
    covers_no_train = bool(training_prohibition_span(clause) or _SIM_NO_TRAIN_RE.search(clause)) and not training_permission
    covers_zdr = bool(
        (_SIM_ZDR_POS_RE.search(clause) or deletion_span(clause))
        and not _SIM_ZDR_NEG_RE.search(clause)
        and not any(pair["kind"] == "retention" for pair in conflicts)
    )
    covers_telemetry = bool(_SIM_TELEMETRY_CURE_RE.search(clause))
    covers_subproc = bool(_SIM_SUBPROC_RE.search(clause))
    covers_output_own = bool(_SIM_OUTPUT_OWN_RE.search(clause))
    covers_weight_own = bool(_SIM_WEIGHT_OWN_RE.search(clause))
    # Keep a publication condition local to IP. It cannot invalidate an
    # unrelated privacy setting or mask a second, independent conflict.
    remaining_text = clause
    for pair in conflicts:
        remaining_text = remaining_text.replace(pair["conflict"], "")
    adverse_escape = has_adverse_clause_escape(remaining_text) or bool(
        re.search(r"\b(?:do\s+not\s+promise|except\s+as\s+set\s+forth)\b", remaining_text, re.I)
    )
    covers_benchmark = bool(publication_right_span(clause)) and not restriction and not adverse_escape
    covers_renewal = bool(_SIM_RENEWAL_CURE_RE.search(clause)) and not adverse_escape
    covers_term_freeze = bool(_SIM_TERM_FREEZE_RE.search(clause)) and not adverse_escape
    covers_sla_uptime = bool(_SIM_SLA_UPTIME_RE.search(clause)) and not adverse_escape
    covers_sla_floor = bool(_SIM_SLA_CREDIT_FLOOR_RE.search(clause)) and not adverse_escape
    covers_trackers = bool(_SIM_TRACKER_CURE_RE.search(clause)) and not bool(re.search(r"\b(?:do\s+not|never|cannot)\s+promise\b", clause, re.I)) and not adverse_escape

    setting_zdr = any(k in settings_norm for k in ("zdr", "zdr_routing", "provider_zdr_true", "store_false", "zero_data_retention", "privacy_mode", "privacy_mode_enforced", "disable_prompt_logging"))
    setting_no_train = any(k in settings_norm for k in ("no_training", "opt_out_training", "disable_training", "disable_model_improvement")) or setting_zdr
    setting_telemetry = any(k in settings_norm for k in ("disable_telemetry", "fail_closed_zdr", "redact_telemetry"))
    setting_renewal = any(k in settings_norm for k in ("disable_auto_renew", "disable_auto_renewal", "cancel_auto_renew"))
    setting_trackers = any(k in settings_norm for k in ("block_pre_consent_trackers", "block_marketing_trackers_csp", "opt_out_by_default", "consent_gate", "cookie_banner_strict"))

    coverage_flags: dict[str, bool] = {
        "has_precedence_override": has_precedence,
        "has_reverse_precedence": has_reverse,
        "covers_zdr_retention": covers_zdr,
        "covers_no_training": covers_no_train,
        "covers_telemetry_no_training": covers_telemetry,
        "covers_subprocessor_flowdown": covers_subproc,
        "covers_telemetry_and_subprocessors": covers_telemetry and covers_subproc,
        "covers_output_ownership": covers_output_own,
        "covers_finetune_weights": covers_weight_own,
        "covers_benchmark_rights": covers_benchmark,
        "covers_output_and_ip_rights": covers_output_own and covers_weight_own and covers_benchmark,
        "covers_renewal_opt_out": covers_renewal,
        "covers_term_freeze": covers_term_freeze,
        "covers_renewal_and_term_freeze": covers_renewal and covers_term_freeze,
        "covers_sla_uptime": covers_sla_uptime,
        "covers_sla_credit_floor": covers_sla_uptime and covers_sla_floor,
        "covers_tracker_consent_gate": covers_trackers or setting_trackers,
    }

    tier_scope = _normalize_tier_scope(plan_tier)
    resolved_checks: list[dict[str, Any]] = []
    remaining_exposures: list[dict[str, Any]] = []
    all_z3_verified = True

    for idx, chk in enumerate(active_checks):
        chk_id = str(chk.get("check_id") or chk.get("id") or f"check_{idx + 1}")
        cat = _normalize_check_category(chk)
        summary = str(chk.get("summary") or chk.get("description") or chk.get("title") or chk.get("status") or cat)
        summary_low = summary.lower()
        status_raw = str(chk.get("status") or chk.get("verdict") or "CARVE-OUT").upper()

        if status_raw in {"ALIGNED_A_PLUS", "CONSISTENT"} and cat not in by_category and not adverse_escape:
            resolved_checks.append(
                {
                    "check_id": chk_id,
                    "category": cat,
                    "verdict": "CONSISTENT",
                    "reason": "Check already consistent prior to simulation.",
                    "z3_verified": True,
                }
            )
            continue

        missing_gaps: list[str] = []
        if cat in by_category:
            missing_gaps.append(by_category[cat]["reason"])
        if adverse_escape:
            missing_gaps.append("An exception or conflicting permission remains in the clause.")
        front_claims: list[ClausePredicate] = []
        gov_obs: list[ClausePredicate] = []

        if cat == "data_retention_and_training":
            needs_telemetry = bool(_SIM_TELEMETRY_RE.search(summary) or "DEFINITION_CARVEOUT" in status_raw)
            needs_subproc = any(k in summary_low for k in ("subprocessor", "upstream", "failover", "overflow", "marketplace"))
            is_setting_only = any(k in summary_low for k in ("route", "toggle", "store=false", "header")) and not needs_telemetry and not needs_subproc

            fq = f"{domain} promises 0h ZDR and zero training on {plan_tier}."
            front_claims.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_front",
                    doc="trust_summary.md",
                    doc_sha256=_synth_pred_sha("trust_summary.md", fq),
                    start_line=1,
                    end_line=1,
                    verbatim_quote=fq,
                    category="data_retention_and_training",
                    plan_tier=tier_scope,
                    retention_hours_bound=0,
                    bound_direction="eq",
                    permits_retention_above_zero=False,
                    permits_training=False,
                    precedence_rank=0,
                )
            )
            gq_prompt = f"Existing governing terms for {chk_id}: {summary}"
            gov_obs.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_gov_prompt",
                    doc="online_dpa.md",
                    doc_sha256=_synth_pred_sha("online_dpa.md", gq_prompt),
                    start_line=10,
                    end_line=10,
                    verbatim_quote=gq_prompt,
                    category="data_retention_and_training",
                    actor="vendor",
                    data_class="customer_prompts",
                    plan_tier=tier_scope,
                    retention_hours_bound=720,
                    bound_direction="eq",
                    permits_retention_above_zero=True,
                    permits_training=False,
                    precedence_rank=3,
                    overrides_explicitly=True,
                )
            )
            if needs_telemetry:
                gq_tel = f"Existing telemetry training carve-out for {chk_id}."
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_gov_tel",
                        doc="online_msa.md",
                        doc_sha256=_synth_pred_sha("online_msa.md", gq_tel),
                        start_line=20,
                        end_line=20,
                        verbatim_quote=gq_tel,
                        category="data_retention_and_training",
                        actor="vendor",
                        data_class="diagnostic_telemetry",
                        plan_tier=tier_scope,
                        retention_hours_bound=720,
                        bound_direction="eq",
                        permits_retention_above_zero=True,
                        permits_training=True,
                        precedence_rank=3,
                        overrides_explicitly=True,
                    )
                )
            if needs_subproc:
                gq_sub = f"Existing subprocessor retention carve-out for {chk_id}."
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_gov_sub",
                        doc="subprocessors.md",
                        doc_sha256=_synth_pred_sha("subprocessors.md", gq_sub),
                        start_line=30,
                        end_line=30,
                        verbatim_quote=gq_sub,
                        category="data_retention_and_training",
                        actor="subprocessor",
                        data_class="customer_prompts",
                        plan_tier=tier_scope,
                        retention_hours_bound=720,
                        bound_direction="eq",
                        permits_retention_above_zero=True,
                        permits_training=True,
                        precedence_rank=3,
                        overrides_explicitly=True,
                    )
                )

            if clause and not has_precedence and not (is_setting_only and setting_zdr):
                missing_gaps.append("Missing explicit precedence override ('Notwithstanding' / 'supersedes' / 'Order of Precedence')")
            if not (covers_zdr or (is_setting_only and setting_zdr)):
                missing_gaps.append("Missing binding 0-day / 0h ZDR retention mandate")
            if not (covers_no_train or (is_setting_only and setting_no_train)):
                missing_gaps.append("Missing explicit model no-training prohibition")
            if needs_telemetry and not (has_precedence and covers_telemetry):
                missing_gaps.append("Diagnostic telemetry retention and no-training exclusion not cured")
            if needs_subproc and not ((has_precedence and covers_subproc) or (is_setting_only and setting_telemetry)):
                missing_gaps.append("Downstream subprocessor 0-day flow-down / fail-closed routing not cured")

            cure_rank = 4 if has_precedence else 2
            cure_override = bool(has_precedence)
            if covers_zdr or covers_no_train:
                cq = clause[:180]
                # If telemetry or subprocessor gaps remain, scope the clause strictly to vendor customer_prompts
                # so Z3 preserves the unclosed telemetry/subprocessor exposure!
                if (needs_telemetry and not covers_telemetry) or (needs_subproc and not covers_subproc):
                    gov_obs.append(
                        ClausePredicate(
                            obligation_id=f"{chk_id}_cure_prompt",
                            doc="uploaded_order_form.md",
                            doc_sha256=_synth_pred_sha("uploaded_order_form.md", cq),
                            start_line=1,
                            end_line=1,
                            verbatim_quote=cq,
                            category="data_retention_and_training",
                            actor="vendor",
                            data_class="customer_prompts",
                            plan_tier=tier_scope,
                            retention_hours_bound=0 if covers_zdr else None,
                            bound_direction="eq" if covers_zdr else None,
                            permits_retention_above_zero=False if covers_zdr else None,
                            permits_training=False if covers_no_train else None,
                            precedence_rank=cure_rank,
                            overrides_explicitly=cure_override,
                        )
                    )
                else:
                    gov_obs.append(
                        ClausePredicate(
                            obligation_id=f"{chk_id}_cure_all",
                            doc="uploaded_order_form.md",
                            doc_sha256=_synth_pred_sha("uploaded_order_form.md", cq),
                            start_line=1,
                            end_line=1,
                            verbatim_quote=cq,
                            category="data_retention_and_training",
                            actor="*",
                            data_class="*",
                            plan_tier=tier_scope,
                            retention_hours_bound=0 if covers_zdr else None,
                            bound_direction="eq" if covers_zdr else None,
                            permits_retention_above_zero=False if covers_zdr else None,
                            permits_training=False if covers_no_train else None,
                            precedence_rank=cure_rank,
                            overrides_explicitly=cure_override,
                        )
                    )
            elif is_setting_only and setting_zdr:
                sq = f"Applied runtime settings: {', '.join(sorted(settings_norm))}"
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_setting_cure",
                        doc="workspace_settings.json",
                        doc_sha256=_synth_pred_sha("workspace_settings.json", sq),
                        start_line=1,
                        end_line=1,
                        verbatim_quote=sq,
                        category="data_retention_and_training",
                        actor="*",
                        data_class="customer_prompts",
                        plan_tier=tier_scope,
                        retention_hours_bound=0,
                        bound_direction="eq",
                        permits_retention_above_zero=False,
                        permits_training=False if setting_no_train else None,
                        precedence_rank=4,
                        overrides_explicitly=True,
                    )
                )

            for grant in draft_data_grants(clause, conflicts):
                gov_obs.append(ClausePredicate(category=cat, plan_tier=tier_scope, **grant))

        elif cat == "output_and_ip_rights":
            needs_weights = bool(re.search(r"\b(?:weights?|adapters?)\b", summary_low))
            needs_outputs = "output" in summary_low
            fq = "Buyer requires unrestricted benchmark publication and the ownership rights at issue."
            front_claims.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_front",
                    doc="trust_summary.md",
                    doc_sha256=_synth_pred_sha("trust_summary.md", fq),
                    start_line=1,
                    end_line=1,
                    verbatim_quote=fq,
                    category="output_and_ip_rights",
                    plan_tier=tier_scope,
                    customer_owns_outputs=True if needs_outputs else None,
                    customer_owns_finetune_weights=True if needs_weights else None,
                    has_benchmark_or_distillation_gag=False,
                    precedence_rank=0,
                )
            )
            gq = f"Existing IP carve-out for {chk_id}: {summary}"
            gov_obs.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_gov",
                    doc="online_msa.md",
                    doc_sha256=_synth_pred_sha("online_msa.md", gq),
                    start_line=10,
                    end_line=10,
                    verbatim_quote=gq,
                    category="output_and_ip_rights",
                    plan_tier=tier_scope,
                    customer_owns_outputs=False if needs_outputs else None,
                    customer_owns_finetune_weights=False if needs_weights else None,
                    has_benchmark_or_distillation_gag=True,
                    precedence_rank=3,
                    overrides_explicitly=True,
                )
            )
            if clause and not has_precedence:
                missing_gaps.append("Missing explicit precedence override ('Notwithstanding' / 'supersedes' / 'Order of Precedence')")
            if not covers_output_own and "output" in summary_low:
                missing_gaps.append("Customer output ownership assignment missing")
            if needs_weights and not covers_weight_own:
                missing_gaps.append("Customer ownership of fine-tuned / LoRA weights not protected")
            if not covers_benchmark:
                missing_gaps.append("Unrestricted benchmark publication is not established")

            if covers_output_own or covers_weight_own or covers_benchmark or restriction:
                cq = restriction or publication_right_span(clause) or clause[:180]
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_cure",
                        doc="uploaded_order_form.md",
                        doc_sha256=_synth_pred_sha("uploaded_order_form.md", cq),
                        start_line=1,
                        end_line=1,
                        verbatim_quote=cq,
                        category="output_and_ip_rights",
                        plan_tier=tier_scope,
                        customer_owns_outputs=True if covers_output_own else None,
                        customer_owns_finetune_weights=True if covers_weight_own else None,
                        has_benchmark_or_distillation_gag=True if restriction else False if covers_benchmark else None,
                        precedence_rank=4 if has_precedence else 2,
                        overrides_explicitly=has_precedence,
                    )
                )

        elif cat == "renewal_and_term_changes":
            needs_freeze = any(k in summary_low for k in ("unilateral", "term change", "modification", "policy update"))
            fq = "Buyer requires a cancellation window of at most 30 days and protection from identified term changes."
            front_claims.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_front",
                    doc="pricing_summary.md",
                    doc_sha256=_synth_pred_sha("pricing_summary.md", fq),
                    start_line=1,
                    end_line=1,
                    verbatim_quote=fq,
                    category="renewal_and_term_changes",
                    plan_tier=tier_scope,
                    auto_renew_enabled=False,
                    notice_days=30,
                    notice_days_direction="le",
                    unilateral_term_change_without_notice=False if needs_freeze else None,
                    precedence_rank=0,
                )
            )
            gq = f"Existing renewal/term-change lock for {chk_id}: {summary}"
            gov_obs.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_gov",
                    doc="online_msa.md",
                    doc_sha256=_synth_pred_sha("online_msa.md", gq),
                    start_line=10,
                    end_line=10,
                    verbatim_quote=gq,
                    category="renewal_and_term_changes",
                    plan_tier=tier_scope,
                    auto_renew_enabled=True,
                    notice_days=60,
                    notice_days_direction="ge",
                    unilateral_term_change_without_notice=True if needs_freeze else None,
                    precedence_rank=3,
                    overrides_explicitly=True,
                )
            )
            if clause and not has_precedence and not setting_renewal:
                missing_gaps.append("Missing explicit precedence override ('Notwithstanding' / 'supersedes' / 'Order of Precedence')")
            if not (covers_renewal or setting_renewal):
                missing_gaps.append("Auto-renewal opt-out / <=30-day cancellation window not secured")
            if needs_freeze and not covers_term_freeze:
                missing_gaps.append("Unilateral online term modification freeze absent")

            if covers_renewal or covers_term_freeze or setting_renewal:
                cq = clause[:180] if clause else f"Applied settings: {', '.join(sorted(settings_norm))}"
                eff_override = has_precedence or (setting_renewal and not covers_term_freeze and not needs_freeze)
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_cure",
                        doc="uploaded_order_form.md",
                        doc_sha256=_synth_pred_sha("uploaded_order_form.md", cq),
                        start_line=1,
                        end_line=1,
                        verbatim_quote=cq,
                        category="renewal_and_term_changes",
                        plan_tier=tier_scope,
                        auto_renew_enabled=False if (covers_renewal or setting_renewal) else None,
                        notice_days=30 if (covers_renewal or setting_renewal) else None,
                        notice_days_direction="le" if (covers_renewal or setting_renewal) else None,
                        unilateral_term_change_without_notice=False if covers_term_freeze else None,
                        precedence_rank=4 if eff_override else 2,
                        overrides_explicitly=eff_override,
                    )
                )

        elif cat == "sla_and_liability":
            if chk.get("schedule_available") is False:
                missing_gaps.append("The base SLA credit schedule is missing.")
            fq = "Buyer requires at least 99.90% uptime and usable monthly service credits."
            front_claims.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_front",
                    doc="sla_overview.md",
                    doc_sha256=_synth_pred_sha("sla_overview.md", fq),
                    start_line=1,
                    end_line=1,
                    verbatim_quote=fq,
                    category="sla_and_liability",
                    plan_tier=tier_scope,
                    sla_committed_pct=99.9,
                    sla_pct_direction="ge",
                    max_payout_cap_zeroed=False,
                    precedence_rank=0,
                )
            )
            gq = f"Existing SLA cap/forfeiture for {chk_id}: {summary}"
            gov_obs.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_gov",
                    doc="sla_schedule.md",
                    doc_sha256=_synth_pred_sha("sla_schedule.md", gq),
                    start_line=10,
                    end_line=10,
                    verbatim_quote=gq,
                    category="sla_and_liability",
                    plan_tier=tier_scope,
                    sla_committed_pct=0.0 if "no_sla" in status_raw.lower() else 99.9,
                    sla_pct_direction="eq",
                    max_payout_cap_zeroed=True,
                    precedence_rank=3,
                    overrides_explicitly=True,
                )
            )
            if clause and not has_precedence:
                missing_gaps.append("Missing explicit precedence override ('Notwithstanding' / 'supersedes' / 'Order of Precedence')")
            if not covers_sla_uptime:
                missing_gaps.append("Binding uptime SLA commitment (>=99.9%) not specified")
            if not covers_sla_floor:
                missing_gaps.append("SLA credit floor across combined seat + metered fees / removal of 10% cap missing")

            if covers_sla_uptime or covers_sla_floor:
                cq = clause[:180]
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_cure",
                        doc="uploaded_order_form.md",
                        doc_sha256=_synth_pred_sha("uploaded_order_form.md", cq),
                        start_line=1,
                        end_line=1,
                        verbatim_quote=cq,
                        category="sla_and_liability",
                        plan_tier=tier_scope,
                        sla_committed_pct=99.9 if covers_sla_uptime else None,
                        sla_pct_direction="ge" if covers_sla_uptime else None,
                        max_payout_cap_zeroed=False if covers_sla_floor else None,
                        precedence_rank=4 if has_precedence else 2,
                        overrides_explicitly=has_precedence,
                    )
                )

        elif cat == "website_pre_consent_trackers":
            # A proposed fix must rule out early firing even without a capture.
            # The counterexample is a possible state, never an observed request.
            unmeasured = status_raw == "UNVERIFIED"
            fq = "Require zero pre-consent trackers and complete processor disclosure."
            front_claims.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_front",
                    doc="tracker_requirements.md",
                    doc_sha256=_synth_pred_sha("tracker_requirements.md", fq),
                    start_line=1,
                    end_line=1,
                    verbatim_quote=fq,
                    category="website_pre_consent_trackers",
                    plan_tier=tier_scope,
                    surface="web_app",
                    pre_consent_firing=False,
                    undisclosed_tracker=False,
                    precedence_rank=0,
                )
            )
            gov_doc = "possible_tracker_scenario.md" if unmeasured else "wire_capture.har.json"
            gq = ("Possible unmeasured scenario: an undisclosed request fires before consent."
                  if unmeasured else f"Existing tracker finding for {chk_id}: {summary}")
            gov_obs.append(
                ClausePredicate(
                    obligation_id=f"{chk_id}_gov",
                    doc=gov_doc,
                    doc_sha256=_synth_pred_sha(gov_doc, gq),
                    start_line=1 if unmeasured else 10,
                    end_line=1 if unmeasured else 10,
                    verbatim_quote=gq,
                    category="website_pre_consent_trackers",
                    plan_tier=tier_scope,
                    surface="web_app",
                    pre_consent_firing=True,
                    undisclosed_tracker=True,
                    precedence_rank=3,
                    overrides_explicitly=True,
                )
            )
            if not (setting_trackers or (has_precedence and covers_trackers)):
                if clause and not has_precedence and not setting_trackers:
                    missing_gaps.append("Missing explicit precedence override for contractual tracker restriction")
                missing_gaps.append("No timing evidence or proposed control rules out requests before consent."
                                    if unmeasured else "Pre-consent tracker blocking / opt-in consent gate not configured")
            if setting_trackers or covers_trackers:
                cq = clause[:180] if clause else f"Applied settings: {', '.join(sorted(settings_norm))}"
                eff_override = setting_trackers or has_precedence
                gov_obs.append(
                    ClausePredicate(
                        obligation_id=f"{chk_id}_cure",
                        doc="consent_config.json",
                        doc_sha256=_synth_pred_sha("consent_config.json", cq),
                        start_line=1,
                        end_line=1,
                        verbatim_quote=cq,
                        category="website_pre_consent_trackers",
                        plan_tier=tier_scope,
                        surface="web_app",
                        pre_consent_firing=False,
                        undisclosed_tracker=False,
                        precedence_rank=4 if eff_override else 2,
                        overrides_explicitly=eff_override,
                    )
                )

        ver_res = verify_clause_discrepancy(cat, front_claims, gov_obs, require_z3=HAS_Z3)
        z3_ok = bool(ver_res.get("checker_agreement")) and ver_res.get("z3_verdict") != "SKIPPED_NO_Z3"
        if HAS_Z3 and not z3_ok:
            all_z3_verified = False

        if ver_res.get("governing_entails_claims") is not True and HAS_Z3:
            missing_gaps.append("Effective terms do not entail every required protection across covered states")

        if (z3_ok or not HAS_Z3) and ver_res["verdict"] == "CONSISTENT" and not missing_gaps:
            resolved_checks.append(
                {
                    "check_id": chk_id,
                    "category": cat,
                    "verdict": "CONSISTENT",
                    "z3_verified": z3_ok,
                    "checker_agreement": z3_ok,
                    "smtlib2": ver_res.get("smtlib2", ""),
                    "unsat_core": ver_res.get("unsat_core", []),
                    "reason": f"Cured and Z3-verified consistent for {plan_tier}.",
                }
            )
        else:
            remaining_exposures.append(
                {
                    "check_id": chk_id,
                    "category": cat,
                    "verdict": ver_res["verdict"] if ver_res["verdict"] != "CONSISTENT" else "CARVE-OUT",
                    "z3_verified": False,
                    "checker_agreement": z3_ok,
                    "missing_coverage": missing_gaps or [f"Unresolved {cat} conflict under Z3 verification"],
                    "smtlib2": ver_res.get("smtlib2", ""),
                    "unsat_core": ver_res.get("unsat_core", []),
                    "reason": (
                        "; ".join(missing_gaps)
                        if missing_gaps
                        else f"Existing {cat} governing terms remain active over proposed fix."
                    ),
                }
            )

    worst: PolicyVerdict = "CONSISTENT"
    for exp in remaining_exposures:
        worst = _worst_verdict(worst, exp["verdict"])

    return {
        "domain": domain,
        "plan_tier": plan_tier,
        "resolved_checks": resolved_checks,
        "remaining_exposures": remaining_exposures,
        "coverage_flags": coverage_flags,
        "conflict_spans": conflicts,
        "z3_verified": bool(active_checks) and all_z3_verified and HAS_Z3 and not adverse_escape and not conflicts,
        "all_resolved": len(remaining_exposures) == 0 and len(active_checks) > 0,
        "verdict": "CONSISTENT" if not remaining_exposures else worst,
    }
