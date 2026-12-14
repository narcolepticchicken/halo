"""Typed schemas for RedlineRL benchmark items and multi-gate verification verdicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


CLAUSE_FAMILIES: tuple[str, ...] = (
    "LIABILITY_CAP_AND_SUPERCAP",
    "AI_ZDR_AND_WEIGHTS_LICENSE",
    "DPA_SUBPROCESSOR_AND_BREACH",
    "MSA_AUTORENEWAL_AND_PRICE_ESCALATION",
    "NDA_RESIDUALS_AND_SURVIVAL",
)


@dataclass(frozen=True)
class RedlineClauseItem:
    """Single commercial contract clause redlining task with zero-leakage template metadata."""

    item_id: str
    split: str
    template_id: str
    variant_group: str
    family: str
    agreement_type: str
    section_header: str
    vendor_name: str
    vendor_short: str
    customer_name: str
    customer_short: str
    governing_law: str
    commercial_anchor: str
    defined_terms: list[str]
    immutable_anchors: list[str]
    playbook_rules: list[str]
    trap_descriptions: list[str]
    original_clause: str
    gold_surgical_redline: str
    gold_rationale: str
    naive_boilerplate_rewrite: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RedlineClauseItem:
        return cls(**raw)


@dataclass(frozen=True)
class GateResult:
    """Outcome of one deterministic verification gate."""

    passed: bool
    score: float
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationVerdict:
    """Complete 4-gate deterministic grading outcome for a candidate redline response."""

    item_id: str
    family: str
    strict_pass: bool
    shaped_reward: float
    word_edit_ratio: float
    json_valid: bool
    gate1_surgical_edit: GateResult
    gate2_context_preservation: GateResult
    gate3_trap_elimination: GateResult
    gate4_structural_integrity: GateResult
    extracted_redline: str
    extracted_rationale: str
    failure_codes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "family": self.family,
            "strict_pass": self.strict_pass,
            "shaped_reward": self.shaped_reward,
            "word_edit_ratio": self.word_edit_ratio,
            "json_valid": self.json_valid,
            "gate1_surgical_edit": self.gate1_surgical_edit.to_dict(),
            "gate2_context_preservation": self.gate2_context_preservation.to_dict(),
            "gate3_trap_elimination": self.gate3_trap_elimination.to_dict(),
            "gate4_structural_integrity": self.gate4_structural_integrity.to_dict(),
            "extracted_redline": self.extracted_redline,
            "extracted_rationale": self.extracted_rationale,
            "failure_codes": list(self.failure_codes),
        }


def save_items_jsonl(items: list[RedlineClauseItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item.to_dict(), ensure_ascii=True) for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_items_jsonl(path: Path) -> list[RedlineClauseItem]:
    items: list[RedlineClauseItem] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped:
            items.append(RedlineClauseItem.from_dict(json.loads(stripped)))
    return items
