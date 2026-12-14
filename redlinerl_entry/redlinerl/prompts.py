"""Prompt construction and assistant response parsing for RedlineRL (Ministral-3-8B-Instruct-2512)."""

from __future__ import annotations

import json
import re
from typing import Any

from redlinerl.schemas import RedlineClauseItem

SYSTEM_PROMPT = (
    "You are senior commercial technology counsel representing the customer/protected party in a "
    "contract negotiation. Perform a surgical redline of the quoted contract clause so that every "
    "Playbook Requirement holds while preserving the original clause structure, party names, "
    "section header, governing law, defined terms, and commercial figures. Edit only the defective "
    "spans (target 15% to 32% word-level edit distance; never copy the clause unchanged and never "
    "replace the clause with generic boilerplate). Return a single valid JSON object with exact "
    'keys "redlined_clause" and "rationale" and no markdown code fences.'
)


def build_redline_messages(item: RedlineClauseItem) -> list[dict[str, str]]:
    """Build the `[system, user]` message list fed to Ministral-3-8B and OfflineGRPOTrainer."""
    rules_block = "\n".join(f"  {idx}. {rule}" for idx, rule in enumerate(item.playbook_rules, start=1))
    anchors_block = ", ".join(f'"{a}"' for a in item.immutable_anchors)
    user_text = (
        f"Agreement Type: {item.agreement_type}\n"
        f"Counterparties: {item.vendor_name} ({item.vendor_short}) and {item.customer_name} ({item.customer_short})\n"
        f"Governing Law: {item.governing_law}\n"
        f"Immutable Deal Anchors (must appear verbatim in redlined_clause): {anchors_block}\n\n"
        f"Playbook Requirements (all three must hold simultaneously):\n{rules_block}\n\n"
        f"Original Clause:\n{item.original_clause}\n\n"
        "Instructions:\n"
        "- Rewrite only the defective phrases in Original Clause so all three Playbook Requirements are satisfied.\n"
        "- Keep every Immutable Deal Anchor verbatim and keep the word-level edit ratio between 0.12 and 0.38.\n"
        "- Output clean prose inside redlined_clause (no diff markers, strikethroughs, brackets, or placeholders).\n"
        '- Respond with one JSON object only: {"redlined_clause": "...", "rationale": "..."}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


_CHANNEL_SEGMENT_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=([A-Za-z0-9_.-]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|start\|>assistant|$)",
    flags=re.DOTALL,
)
_TEKKEN_THINK_RE = re.compile(r"\[THINK\](.*?)\[/THINK\](.*)", flags=re.DOTALL)


def parse_assistant_completion(raw_generated_text: str) -> tuple[str, str]:
    """Split a raw assistant completion into `(reasoning_content, user_content)`.

    Handles Tekken `[THINK]...[/THINK]{json}</s>`, multi-channel `to=self` / `to=user`
    segments, or plain unfenced JSON decoded with `skip_special_tokens=True`.
    """
    text = raw_generated_text or ""
    tekken_m = _TEKKEN_THINK_RE.search(text)
    if tekken_m:
        reasoning = tekken_m.group(1).strip()
        cleaned_tail = tekken_m.group(2).replace("</s>", "").strip()
        return reasoning, cleaned_tail

    matches = list(_CHANNEL_SEGMENT_RE.finditer(text))
    if matches:
        reasoning_parts: list[str] = []
        user_parts: list[str] = []
        for m in matches:
            recipient = m.group(1).strip().lower()
            body = m.group(2)
            if recipient == "self":
                reasoning_parts.append(body.strip())
            elif recipient == "user":
                user_parts.append(body.strip())
        reasoning = "\n".join(p for p in reasoning_parts if p)
        user_reply = "\n".join(p for p in user_parts if p)
        return reasoning, user_reply

    # Fallback if special tokens were stripped or model wrote raw text
    cleaned = text
    for tok in ("</s>", "<|eot|>", "<|eom|>", "<|end_of_text|>"):
        cleaned = cleaned.replace(tok, "")
    if "<|message|>" in cleaned:
        parts = cleaned.split("<|message|>")
        return "", parts[-1].strip()
    return "", cleaned.strip()


def extract_json_payload(user_content: str) -> tuple[dict[str, Any] | None, bool]:
    """Parse `{"redlined_clause": ..., "rationale": ...}` from visible assistant content.

    Returns `(payload_dict_or_none, strict_clean_json)`:
    - `strict_clean_json` is True only when the visible reply parses cleanly as a JSON object
      (allowing optional surrounding whitespace, or a single ```json ... ``` fence stripped cleanly,
      though Gate 4 requires zero markdown placeholder/fence residue inside `redlined_clause` and
      rewards clean unfenced JSON).
    """
    if not user_content or not user_content.strip():
        return None, False

    raw = user_content.strip()
    # Direct strict JSON parse first
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, True
    except json.JSONDecodeError:
        pass

    # Strip a single outer markdown fence if the base model emitted ```json ... ```
    # (returns strict_clean_json=False so Gate 4 always rejects markdown fences!)
    fenced = re.match(r"^```(?:json)?\s*(\{.*\})\s*```$", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed, False
        except json.JSONDecodeError:
            pass

    # Brace-balanced object extraction fallback (marked strict_clean_json=False if extra prose surrounded it)
    start = raw.find("{")
    if start == -1:
        return None, False

    depth = 0
    in_str = False
    esc = False
    end = -1
    for idx in range(start, len(raw)):
        ch = raw[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break

    if end != -1:
        candidate = raw[start:end]
        for attempt in (candidate, re.sub(r"(?<!\\)\n", " ", candidate)):
            try:
                parsed = json.loads(attempt)
                if isinstance(parsed, dict):
                    has_extra = bool(raw[:start].strip() or raw[end:].strip())
                    return parsed, (not has_extra and attempt == candidate)
            except json.JSONDecodeError:
                continue

    return None, False
