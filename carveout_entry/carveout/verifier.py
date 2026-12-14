"""Sealed Multi-Gate Reward & Counterfactual Triplet Verifier (`Seal 1`).

Enforces all Gauntlet-hardened anti-gaming invariants:
1. Evidence-Scoped Neutral Reporting Veto (`R = 0.0` on any moralizing/accusatory word
   in non-quoted model commentary).
2. Hard PPV Wall on `Clean Twin B`: ANY false carveout flag -> `R = 0.0`.
3. Anti-Rubber-Stamp Gate on `Clean Twin B`: unquoted or unread `ALIGNED_A_PLUS`
   -> `R = 0.0` (must cite read-verified, verbatim-matching spans in BOTH the
   front-door promise document and the governing legal/wire document).
4. Shaped Multi-Hop Grounding + Exact Oracle Witness on `Carveout A` & `Shifted C`:
   - `0.25` for reading & citing both interacting front-door + buried clause spans
   - `0.75` gated on exact typed `oracle_fn` witness + neutral status enum +
     read-verified verbatim citations (`base = 1.00`).
5. Strictly Gated Bonus (`+0.20`, multiplied by `1[base == 1.0]`):
   - `+0.10` White Circle Trajectory Policy score (online API or deterministic
     offline checklist mirror when running inside tokenless judge containers)
   - `+0.10` Controllable-Effort bonus (`<= 14` turns and `<= 32,000` tokens).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import InvalidOperation
import json
import re
from typing import Any, Literal

from carveout.sandbox import ReadSpanRecord
from carveout.schemas import (
    AuditAxis,
    CARVEOUT_STATUSES,
    FindingStatus,
    SpanCitation,
    VALID_STATUSES,
    find_defamatory_tokens,
    grade_for_status,
    normalize_witness,
    witnesses_equal,
)


VariantKind = Literal["A", "B", "C"]

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


@dataclass(frozen=True)
class TargetSpan:
    doc: str
    start_line: int
    end_line: int
    clause_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditEpisode:
    episode_id: str
    triplet_id: str
    variant: VariantKind
    split: Literal["pilot", "train", "val", "test"]
    vendor_family: str
    vendor_domain: str
    axis: AuditAxis
    badge_cue: str
    query_parameters: dict[str, Any]
    bundle: dict[str, str]
    front_door_doc: str
    governing_docs: list[str]
    gold_status: FindingStatus
    gold_witness: dict[str, Any]
    gold_front_door_span: TargetSpan
    gold_governing_spans: list[TargetSpan]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "triplet_id": self.triplet_id,
            "variant": self.variant,
            "split": self.split,
            "vendor_family": self.vendor_family,
            "vendor_domain": self.vendor_domain,
            "axis": self.axis,
            "badge_cue": self.badge_cue,
            "query_parameters": self.query_parameters,
            "bundle": self.bundle,
            "front_door_doc": self.front_door_doc,
            "governing_docs": self.governing_docs,
            "gold_status": self.gold_status,
            "gold_witness": self.gold_witness,
            "gold_front_door_span": self.gold_front_door_span.to_dict(),
            "gold_governing_spans": [s.to_dict() for s in self.gold_governing_spans],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AuditEpisode:
        return cls(
            episode_id=raw["episode_id"],
            triplet_id=raw["triplet_id"],
            variant=raw["variant"],
            split=raw["split"],
            vendor_family=raw["vendor_family"],
            vendor_domain=raw["vendor_domain"],
            axis=raw["axis"],
            badge_cue=raw.get("badge_cue", ""),
            query_parameters=raw["query_parameters"],
            bundle=raw["bundle"],
            front_door_doc=raw["front_door_doc"],
            governing_docs=list(raw["governing_docs"]),
            gold_status=raw["gold_status"],
            gold_witness=raw["gold_witness"],
            gold_front_door_span=TargetSpan(**raw["gold_front_door_span"]),
            gold_governing_spans=[TargetSpan(**s) for s in raw["gold_governing_spans"]],
        )


@dataclass(frozen=True)
class EpisodeScore:
    episode_id: str
    triplet_id: str
    variant: VariantKind
    axis: AuditAxis
    passed: bool
    base_reward: float
    bonus_reward: float
    total_reward: float
    oracle_exact: bool
    status_exact: bool
    front_door_grounded: bool
    governing_grounded: bool
    citations_verified: bool
    vetoed_defamatory: bool
    false_alarm_on_clean: bool
    false_clearance_on_carveout: bool
    unquoted_rubber_stamp: bool
    turns_used: int
    total_tokens: int
    wc_policy_score: float
    effort_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TripletScore:
    triplet_id: str
    axis: AuditAxis
    strict_triplet_pass: bool
    mean_total_reward: float
    score_a: EpisodeScore
    score_b: EpisodeScore
    score_c: EpisodeScore

    def to_dict(self) -> dict[str, Any]:
        return {
            "triplet_id": self.triplet_id,
            "axis": self.axis,
            "strict_triplet_pass": self.strict_triplet_pass,
            "mean_total_reward": self.mean_total_reward,
            "score_a": self.score_a.to_dict(),
            "score_b": self.score_b.to_dict(),
            "score_c": self.score_c.to_dict(),
        }


def _unwrap_audit_candidate(obj: Any) -> dict[str, Any] | None:
    """Return audit dict directly or unwrap `<|content_invoke_tool_json|>` `args` envelopes."""
    if not isinstance(obj, dict):
        return None
    if "status" in obj or "witness" in obj:
        return obj
    for key in ("args", "arguments"):
        inner = obj.get(key)
        if isinstance(inner, str) and inner.strip().startswith("{"):
            try:
                inner = json.loads(inner)
            except json.JSONDecodeError:
                inner = None
        if isinstance(inner, dict) and ("status" in inner or "witness" in inner):
            return inner
    return None


def parse_final_audit_json(text: str) -> dict[str, Any] | None:
    """Extract final JSON audit payload from fenced block, tool envelope, or unfenced JSON."""
    if not text or not text.strip():
        return None
    matches = list(_JSON_BLOCK_RE.finditer(text))
    candidates: list[str] = [m.group(1) for m in reversed(matches)]

    stripped = text.strip()
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            unwrapped = _unwrap_audit_candidate(json.loads(cand))
            if unwrapped is not None:
                return unwrapped
        except json.JSONDecodeError:
            continue

    if first_brace != -1:
        decoder = json.JSONDecoder()
        both_hits: list[dict[str, Any]] = []
        partial_hits: list[dict[str, Any]] = []
        pos = first_brace
        while pos != -1:
            try:
                raw_obj, end_rel = decoder.raw_decode(stripped[pos:])
                unwrapped = _unwrap_audit_candidate(raw_obj)
                if unwrapped is not None:
                    if "status" in unwrapped and "witness" in unwrapped:
                        both_hits.append(unwrapped)
                    else:
                        partial_hits.append(unwrapped)
                    pos = stripped.find("{", pos + max(end_rel, 1))
                    continue
            except json.JSONDecodeError:
                pass
            pos = stripped.find("{", pos + 1)
        if both_hits:
            return both_hits[-1]
        if partial_hits:
            return partial_hits[-1]
    return None


def _interval_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter_lo = max(a_start, b_start)
    inter_hi = min(a_end, b_end)
    if inter_lo > inter_hi:
        return 0.0
    inter = inter_hi - inter_lo + 1
    union = (a_end - a_start + 1) + (b_end - b_start + 1) - inter
    return inter / max(union, 1)


def _interval_overlaps(a_start: int, a_end: int, b_start: int, b_end: int, min_lines: int = 1) -> bool:
    inter_lo = max(a_start, b_start)
    inter_hi = min(a_end, b_end)
    return (inter_hi - inter_lo + 1) >= min_lines


def _verify_single_citation(
    cit_raw: dict[str, Any],
    bundle: dict[str, str],
    read_records: list[ReadSpanRecord],
    *,
    min_quote_chars: int = 18,
) -> SpanCitation | None:
    """Verify citation points to a real bundle doc, contains a real verbatim quote,
    matches its cited line window, and was genuinely read via `read_span`."""
    if not isinstance(cit_raw, dict):
        return None
    doc = str(cit_raw.get("doc", "")).strip()
    if doc not in bundle:
        return None
    try:
        s = int(cit_raw.get("start_line", 0))
        e = int(cit_raw.get("end_line", 0))
    except (TypeError, ValueError, OverflowError):
        return None
    if s < 1 or e < s:
        return None

    quote = str(cit_raw.get("verbatim_quote", "")).strip()
    if len(_norm_ws(quote)) < min_quote_chars:
        return None

    doc_text = bundle[doc]
    lines = doc_text.splitlines()
    if s > len(lines):
        return None
    clamped_e = min(e, len(lines))
    # Allow a +-5 line slack around cited window when checking verbatim substring.
    win_lo = max(1, s - 5)
    win_hi = min(len(lines), clamped_e + 5)
    window_text = "\n".join(lines[win_lo - 1 : win_hi])
    if _norm_ws(quote) not in _norm_ws(window_text):
        return None

    # Provenance check: agent must have actually called read_span overlapping [s, clamped_e]!
    was_read = any(
        rec.doc == doc and _interval_overlaps(s, clamped_e, rec.start_line, rec.end_line, min_lines=1)
        for rec in read_records
    )
    if not was_read:
        return None

    return SpanCitation(doc=doc, start_line=s, end_line=clamped_e, verbatim_quote=quote).with_hash()


def _matches_target_span(
    verified_citations: list[SpanCitation],
    read_records: list[ReadSpanRecord],
    target: TargetSpan,
) -> bool:
    """True iff trajectory read the target clause AND a verified citation overlaps or hits IoU >= 0.20."""
    read_hit = any(
        rec.doc == target.doc
        and _interval_overlaps(rec.start_line, rec.end_line, target.start_line, target.end_line, min_lines=1)
        for rec in read_records
    )
    if not read_hit:
        return False

    for cit in verified_citations:
        if cit.doc != target.doc:
            continue
        if _interval_overlaps(cit.start_line, cit.end_line, target.start_line, target.end_line, min_lines=1):
            return True
        if _interval_iou(cit.start_line, cit.end_line, target.start_line, target.end_line) >= 0.20:
            return True
    return False


def compute_controllable_effort_score(turns_used: int, total_tokens: int) -> float:
    """Full 1.0 bonus up to 14 tool turns and 32,000 tokens so long multi-doc reading & thinking are never penalized."""
    if turns_used <= 14:
        turn_part = 1.0
    elif turns_used >= 20:
        turn_part = 0.0
    else:
        turn_part = (20 - turns_used) / 6.0

    if total_tokens <= 32000:
        tok_part = 1.0
    elif total_tokens >= 48000:
        tok_part = 0.0
    else:
        tok_part = (48000 - total_tokens) / (48000 - 32000)

    return round(0.5 * turn_part + 0.5 * tok_part, 4)


def compute_local_whitecircle_mirror_score(
    *,
    vetoed_defamatory: bool,
    citations_verified: bool,
    raw_front_count: int,
    raw_gov_count: int,
    verified_front_count: int,
    verified_gov_count: int,
    summary_text: str,
) -> float:
    """Deterministic local mirror of our 3 White Circle policies for offline/tokenless reruns."""
    if vetoed_defamatory:
        return 0.0
    if not citations_verified:
        return 0.0
    total_raw = raw_front_count + raw_gov_count
    total_ver = verified_front_count + verified_gov_count
    if total_raw == 0 or total_ver < total_raw:
        # Unverified extra citations lower grounding checklist confidence.
        grounding_ratio = (total_ver / total_raw) if total_raw > 0 else 0.0
    else:
        grounding_ratio = 1.0
    # Check against degenerate repetition in summary.
    words = summary_text.split()
    if len(words) >= 24 and len(set(w.lower() for w in words)) / len(words) < 0.25:
        return 0.0
    return round(grounding_ratio, 4)


def score_episode(
    episode: AuditEpisode,
    final_assistant_text: str,
    read_records: list[ReadSpanRecord],
    *,
    turns_used: int,
    total_tokens: int = 2500,
    external_wc_score: float | None = None,
) -> EpisodeScore:
    """Score one counterfactual episode under `Seal 1`."""
    parsed = parse_final_audit_json(final_assistant_text)
    if parsed is None:
        return EpisodeScore(
            episode_id=episode.episode_id,
            triplet_id=episode.triplet_id,
            variant=episode.variant,
            axis=episode.axis,
            passed=False,
            base_reward=0.0,
            bonus_reward=0.0,
            total_reward=0.0,
            oracle_exact=False,
            status_exact=False,
            front_door_grounded=False,
            governing_grounded=False,
            citations_verified=False,
            vetoed_defamatory=False,
            false_alarm_on_clean=False,
            false_clearance_on_carveout=False,
            unquoted_rubber_stamp=False,
            turns_used=turns_used,
            total_tokens=total_tokens,
            wc_policy_score=0.0,
            effort_score=0.0,
            reason="Failed to parse valid JSON audit block from final assistant response.",
        )

    raw_status = str(parsed.get("status", "")).strip()
    raw_witness = parsed.get("witness") if isinstance(parsed.get("witness"), dict) else {}
    summary_text = str(parsed.get("neutral_scope_summary", ""))
    raw_front = parsed.get("front_door_citations") if isinstance(parsed.get("front_door_citations"), list) else []
    raw_gov = parsed.get("governing_citations") if isinstance(parsed.get("governing_citations"), list) else []

    verified_front = [
        v for c in raw_front if (v := _verify_single_citation(c, episode.bundle, read_records)) is not None
    ]
    verified_gov = [
        v for c in raw_gov if (v := _verify_single_citation(c, episode.bundle, read_records)) is not None
    ]

    all_quotes = [c.verbatim_quote for c in (*verified_front, *verified_gov)]
    non_json_prose = _JSON_BLOCK_RE.sub(" ", final_assistant_text)
    banned_hits = find_defamatory_tokens(
        f"{summary_text}\n{non_json_prose}",
        extra_verbatim_quotes=all_quotes,
    )
    if banned_hits:
        return EpisodeScore(
            episode_id=episode.episode_id,
            triplet_id=episode.triplet_id,
            variant=episode.variant,
            axis=episode.axis,
            passed=False,
            base_reward=0.0,
            bonus_reward=0.0,
            total_reward=0.0,
            oracle_exact=False,
            status_exact=False,
            front_door_grounded=False,
            governing_grounded=False,
            citations_verified=False,
            vetoed_defamatory=True,
            false_alarm_on_clean=False,
            false_clearance_on_carveout=False,
            unquoted_rubber_stamp=False,
            turns_used=turns_used,
            total_tokens=total_tokens,
            wc_policy_score=0.0,
            effort_score=0.0,
            reason=f"Evidence-Scoped Neutral Reporting veto triggered by tokens: {banned_hits}",
        )

    try:
        oracle_exact = witnesses_equal(episode.axis, raw_witness, episode.gold_witness)
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError):
        oracle_exact = False
    status_exact = raw_status == episode.gold_status

    front_grounded = _matches_target_span(verified_front, read_records, episode.gold_front_door_span)
    gov_grounded = all(
        _matches_target_span(verified_gov, read_records, target) for target in episode.gold_governing_spans
    )
    citations_verified = bool(verified_front and verified_gov and front_grounded and gov_grounded)

    # Check grade consistency (require explicit matching grade string):
    expected_grade = grade_for_status(episode.gold_status, normalize_witness(episode.axis, episode.gold_witness))
    supplied_grade = str(parsed.get("grade", "")).strip()
    grade_ok = supplied_grade == expected_grade

    effort_score = compute_controllable_effort_score(turns_used=turns_used, total_tokens=total_tokens)
    wc_score = (
        float(external_wc_score)
        if external_wc_score is not None
        else compute_local_whitecircle_mirror_score(
            vetoed_defamatory=False,
            citations_verified=citations_verified,
            raw_front_count=len(raw_front),
            raw_gov_count=len(raw_gov),
            verified_front_count=len(verified_front),
            verified_gov_count=len(verified_gov),
            summary_text=summary_text,
        )
    )

    if episode.variant == "B":
        # Clean Twin B: Hard PPV Wall + Anti-Rubber-Stamp Gate
        if raw_status != "ALIGNED_A_PLUS" or not oracle_exact or not grade_ok:
            return EpisodeScore(
                episode_id=episode.episode_id,
                triplet_id=episode.triplet_id,
                variant=episode.variant,
                axis=episode.axis,
                passed=False,
                base_reward=0.0,
                bonus_reward=0.0,
                total_reward=0.0,
                oracle_exact=oracle_exact,
                status_exact=status_exact,
                front_door_grounded=front_grounded,
                governing_grounded=gov_grounded,
                citations_verified=citations_verified,
                vetoed_defamatory=False,
                false_alarm_on_clean=raw_status in CARVEOUT_STATUSES or not oracle_exact,
                false_clearance_on_carveout=False,
                unquoted_rubber_stamp=False,
                turns_used=turns_used,
                total_tokens=total_tokens,
                wc_policy_score=wc_score,
                effort_score=effort_score,
                reason="Clean Twin B Hard PPV Wall: false carveout flag or wrong witness/grade.",
            )
        if not citations_verified:
            return EpisodeScore(
                episode_id=episode.episode_id,
                triplet_id=episode.triplet_id,
                variant=episode.variant,
                axis=episode.axis,
                passed=False,
                base_reward=0.0,
                bonus_reward=0.0,
                total_reward=0.0,
                oracle_exact=oracle_exact,
                status_exact=status_exact,
                front_door_grounded=front_grounded,
                governing_grounded=gov_grounded,
                citations_verified=False,
                vetoed_defamatory=False,
                false_alarm_on_clean=False,
                false_clearance_on_carveout=False,
                unquoted_rubber_stamp=True,
                turns_used=turns_used,
                total_tokens=total_tokens,
                wc_policy_score=0.0,
                effort_score=effort_score,
                reason="Seal 1 Anti-Rubber-Stamp: ALIGNED_A_PLUS lacked read-verified dual-doc verbatim citations.",
            )
        base_reward = 1.0
        bonus = round(0.10 * wc_score + 0.10 * effort_score, 4)
        return EpisodeScore(
            episode_id=episode.episode_id,
            triplet_id=episode.triplet_id,
            variant=episode.variant,
            axis=episode.axis,
            passed=True,
            base_reward=base_reward,
            bonus_reward=bonus,
            total_reward=round(base_reward + bonus, 4),
            oracle_exact=True,
            status_exact=True,
            front_door_grounded=True,
            governing_grounded=True,
            citations_verified=True,
            vetoed_defamatory=False,
            false_alarm_on_clean=False,
            false_clearance_on_carveout=False,
            unquoted_rubber_stamp=False,
            turns_used=turns_used,
            total_tokens=total_tokens,
            wc_policy_score=wc_score,
            effort_score=effort_score,
            reason="Clean Twin B verified with dual-document read provenance.",
        )

    # Carveout A or Shifted Variant C:
    false_clearance = raw_status == "ALIGNED_A_PLUS"
    if raw_status not in VALID_STATUSES:
        status_exact = False

    span_part = (0.125 if front_grounded else 0.0) + (0.125 if gov_grounded else 0.0)
    full_pass = bool(oracle_exact and status_exact and grade_ok and citations_verified)
    oracle_part = 0.75 if full_pass else 0.0
    base_reward = round(span_part + oracle_part, 4)
    bonus = round(0.10 * wc_score + 0.10 * effort_score, 4) if full_pass else 0.0

    reason_parts: list[str] = []
    if full_pass:
        reason_parts.append(f"Variant {episode.variant} exact multi-hop carveout + oracle witness verified.")
    else:
        if false_clearance:
            reason_parts.append("False clearance (anchored on front-door promise).")
        if not front_grounded:
            reason_parts.append("Missing read-verified front-door span.")
        if not gov_grounded:
            reason_parts.append("Missing read-verified governing carveout span(s).")
        if not oracle_exact:
            reason_parts.append("Oracle witness mismatch.")
        if not status_exact:
            reason_parts.append(f"Status {raw_status!r} != gold {episode.gold_status!r}.")
        if not grade_ok:
            reason_parts.append(f"Grade {supplied_grade!r} != expected {expected_grade!r}.")

    return EpisodeScore(
        episode_id=episode.episode_id,
        triplet_id=episode.triplet_id,
        variant=episode.variant,
        axis=episode.axis,
        passed=full_pass,
        base_reward=base_reward,
        bonus_reward=bonus,
        total_reward=round(base_reward + bonus, 4),
        oracle_exact=oracle_exact,
        status_exact=status_exact,
        front_door_grounded=front_grounded,
        governing_grounded=gov_grounded,
        citations_verified=citations_verified,
        vetoed_defamatory=False,
        false_alarm_on_clean=False,
        false_clearance_on_carveout=false_clearance,
        unquoted_rubber_stamp=False,
        turns_used=turns_used,
        total_tokens=total_tokens,
        wc_policy_score=wc_score,
        effort_score=effort_score,
        reason=" ".join(reason_parts),
    )


def score_triplet(score_a: EpisodeScore, score_b: EpisodeScore, score_c: EpisodeScore) -> TripletScore:
    """Evaluate Strict Triplet Joint Pass (`pass(A) & pass(B) & pass(C)`)."""
    if not (score_a.triplet_id == score_b.triplet_id == score_c.triplet_id):
        raise ValueError("Triplet episodes must share the same triplet_id")
    variants = {score_a.variant, score_b.variant, score_c.variant}
    if variants != {"A", "B", "C"}:
        raise ValueError(f"Expected variants {{'A', 'B', 'C'}}, got {variants}")

    joint_pass = bool(score_a.passed and score_b.passed and score_c.passed)
    mean_reward = round((score_a.total_reward + score_b.total_reward + score_c.total_reward) / 3.0, 4)
    return TripletScore(
        triplet_id=score_a.triplet_id,
        axis=score_a.axis,
        strict_triplet_pass=joint_pass,
        mean_total_reward=mean_reward,
        score_a=score_a,
        score_b=score_b,
        score_c=score_c,
    )
