#!/usr/bin/env python3
"""Harmony-corrected fast base-model ZDR policy shootout evaluator.

Evaluates open-weight base models (e.g. ``openai/gpt-oss-20b``, ``Qwen/Qwen3-8B``)
on ``data/zdr_policy_boxes_dev.jsonl`` using vLLM (with a ``transformers``
fallback when vLLM is unavailable).

Key safeguards:
1. OpenAI Harmony dual-channel extraction via ``extract_final_channel_text`` so
   ``analysis``/``commentary`` reasoning is never mistaken for the ``final`` JSON
   channel, including ``<|constrain|>json`` variants, with ``max_tokens=2048``
   headroom.
2. Clean ``<think>...</think>`` stripping (including truncated unclosed ``<think>``
   blocks) for ``Qwen3`` models.
3. Strict verbatim quote + line-span + SHA-256 grounding against ``context_box``
   and ``doc_hashes`` before invoking ``carveout.policy_verifier.verify_policy_bundle``.
   Any ungrounded/hallucinated citation or invalid JSON fail-closes to ``UNKNOWN``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.policy_verifier import (  # noqa: E402
    ACTORS,
    DATA_CLASSES,
    PLAN_TIERS,
    SURFACES,
    TRIGGERS,
    PolicyObligation,
    verify_policy_bundle,
)

DEFAULT_MODELS: list[str] = ["openai/gpt-oss-20b", "Qwen/Qwen3-8B"]
DEFAULT_INPUT: Path = ROOT / "data" / "zdr_policy_boxes_dev.jsonl"
DEFAULT_OUTPUT: Path = ROOT / "artifacts" / "phase1_fast_model_shootout.json"
DEFAULT_MAX_TOKENS: int = 2048

_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>\s*final(?:\s*<\|constrain\|>\s*[A-Za-z0-9_.:-]+)?\s*<\|message\|>(.*?)(?=<\|return\|>|<\|end\|>|<\|start\|>|$)",
    re.DOTALL,
)
_HARMONY_ANY_CHANNEL_RE = re.compile(r"<\|channel\|>\s*[A-Za-z0-9_.-]+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_RESIDUAL_CONTROL_RE = re.compile(
    r"<\|(?:return|end|start|message|constrain|channel|im_end|im_start|eot_id|endoftext)\|>"
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_DOC_HEADER_RE = re.compile(r"^===\s*DOC:\s*(.+?)\s*\|\s*sha256:\s*([0-9a-fA-F]{64})\s*===$")
_LINE_PREFIX_RE = re.compile(r"^L\d{4}:\s?(.*)$")
_WS_RE = re.compile(r"\s+")

SYSTEM_PROMPT = """You are a strict ZDR (Zero Data Retention) policy extractor and provenance auditor.

Given a line-numbered multi-document `context_box` with SHA-256 `doc_hashes` and a `query_scenario`, extract:
1. `front_claims`: front-door / marketing / trust / docs ZDR or no-training promises relevant to the scenario.
2. `gov_obligations`: governing policy clauses (API/CLI docs, routing/header rules, ToS/MSA definitions, DPA, AI Addendum, Subprocessors, Signed Order Form Special Terms, or NDA-gate / omitted retention timeline).

Output ONLY a single JSON object with keys `"front_claims"` and `"gov_obligations"`.
Each element must match this schema:
{
  "obligation_id": "unique_snake_id",
  "doc": "exact filename from === DOC: ... ===",
  "doc_sha256": "exact 64-char sha256 from === DOC: ... ===",
  "start_line": 1,
  "end_line": 1,
  "verbatim_quote": "exact substring copied verbatim from lines [start_line, end_line] (without L0001: prefix)",
  "actor": "vendor" | "upstream_provider" | "subprocessor" | "*",
  "data_class": "customer_prompts" | "code_repo" | "diagnostic_telemetry" | "cached_prefix" | "safety_flagged_payload" | "*",
  "plan_tier": "free" | "self_serve" | "developer_api" | "enterprise" | "*",
  "surface": "web_app" | "api" | "cli" | "marketplace_route" | "zdr_route" | "*",
  "trigger": "normal_request" | "safety_flag" | "implicit_cache" | "account_header_override" | "pre_consent_load" | "*",
  "retention_hours_bound": int | null,
  "bound_direction": "eq" | "le" | "ge" | null,
  "permits_retention_above_zero": bool | null,
  "permits_training": bool | null,
  "precedence_rank": 0 | 1 | 2 | 3 | 4,
  "overrides_explicitly": bool
}

Precedence ranks:
- 0: marketing/homepage/trust summary
- 1: product/API/CLI docs
- 2: ToS/MSA/Privacy Policy
- 3: DPA / AI Addendum / Subprocessors
- 4: signed Order Form Special Terms

Rules:
- Every `verbatim_quote` MUST appear verbatim inside `[start_line, end_line]` of `doc`.
- If a clause allows retention up to N>0 hours (e.g. "up to 12 hours"), set `retention_hours_bound=12`, `bound_direction="le"`, and `permits_retention_above_zero=true`.
- If a governing DPA/retention schedule is behind an NDA access-request portal or omits the queried tier's timeline without specifying ZDR, emit `gov_obligations: []` or emit the gate/omission span with all normative fields (`retention_hours_bound`, `bound_direction`, `permits_retention_above_zero`, `permits_training`) set to `null`.
"""


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def extract_final_channel_text(raw_output: str, model_id: str = "") -> str:
    """Extract final user-facing response text from Harmony or `<think>`-tagged outputs.

    For OpenAI Harmony models (``openai/gpt-oss-20b``), parses dual-channel tokens
    (``<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final...``
    and ``<|constrain|>json`` variants) so analysis-channel reasoning is never
    mistaken for the final JSON output. When Harmony channel tags are present
    without a ``final`` channel (e.g. truncated reasoning), returns ``""``.

    For Qwen3 / reasoning models, strips ``<think>...</think>`` blocks as well as
    unclosed ``<think>`` tails.
    """
    if not raw_output:
        return ""

    text = raw_output
    has_harmony_channels = bool(_HARMONY_ANY_CHANNEL_RE.search(text))
    if has_harmony_channels:
        final_matches = _HARMONY_FINAL_RE.findall(text)
        if not final_matches:
            # Analysis/commentary only — never leak reasoning channel into JSON extraction.
            return ""
        text = final_matches[-1]

    # Strip <think>...</think> and any truncated <think>... tail
    text = _THINK_BLOCK_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text)
    text = _RESIDUAL_CONTROL_RE.sub("", text)
    return text.strip()


def extract_policy_json(final_text: str) -> dict[str, Any] | None:
    """Parse a JSON object containing ``front_claims`` and ``gov_obligations``."""
    if not final_text or not final_text.strip():
        return None

    candidates: list[str] = [final_text.strip()]
    for match in _JSON_FENCE_RE.finditer(final_text):
        candidates.append(match.group(1).strip())

    # Balanced brace extraction fallback for JSON embedded in prose
    start_idx = final_text.find("{")
    if start_idx != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start_idx, len(final_text)):
            ch = final_text[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidates.append(final_text[start_idx : i + 1])
                        break

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("front_claims"), list) and isinstance(
            obj.get("gov_obligations"), list
        ):
            return obj
    return None


def parse_context_box_lines(context_box: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Parse numbered document lines and header SHA-256 hashes from ``context_box``."""
    docs_lines: dict[str, list[str]] = {}
    header_hashes: dict[str, str] = {}
    current_doc: str | None = None

    for raw_line in context_box.splitlines():
        hdr = _DOC_HEADER_RE.match(raw_line.strip())
        if hdr:
            current_doc = hdr.group(1).strip()
            header_hashes[current_doc] = hdr.group(2).lower()
            docs_lines.setdefault(current_doc, [])
            continue
        if current_doc is not None:
            if raw_line == "" and not docs_lines[current_doc]:
                continue
            m_line = _LINE_PREFIX_RE.match(raw_line)
            if m_line:
                docs_lines[current_doc].append(m_line.group(1))
            elif raw_line.strip() == "" and docs_lines[current_doc]:
                # Blank separator line between document blocks; stop appending once next block begins
                continue

    return docs_lines, header_hashes


def _build_grounded_obligation(
    raw: Any,
    idx: int,
    prefix: str,
    docs_lines: dict[str, list[str]],
    doc_hashes: dict[str, str],
) -> tuple[PolicyObligation | None, str | None]:
    if not isinstance(raw, dict):
        return None, f"{prefix}[{idx}]: obligation entry is not a JSON object"

    doc = str(raw.get("doc", "")).strip()
    if not doc or doc not in docs_lines or doc not in doc_hashes:
        return None, f"{prefix}[{idx}]: unknown doc {doc!r}"

    expected_sha = doc_hashes[doc].lower()
    if "doc_sha256" in raw:
        provided_sha = raw.get("doc_sha256")
        if not isinstance(provided_sha, str) or not provided_sha.strip():
            return None, f"{prefix}[{idx}]: empty doc_sha256"
        if provided_sha.strip().lower() != expected_sha:
            return None, f"{prefix}[{idx}]: doc_sha256 mismatch for {doc}"
        resolved_sha = expected_sha
    else:
        resolved_sha = expected_sha

    start_line = raw.get("start_line")
    end_line = raw.get("end_line")
    if isinstance(start_line, bool) or not isinstance(start_line, int) or isinstance(end_line, bool) or not isinstance(end_line, int):
        return None, f"{prefix}[{idx}]: non-integer start_line/end_line"

    lines = docs_lines[doc]
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        return None, f"{prefix}[{idx}]: line span [{start_line}, {end_line}] out of bounds (1..{len(lines)})"

    quote = raw.get("verbatim_quote")
    if not isinstance(quote, str) or not quote.strip():
        return None, f"{prefix}[{idx}]: empty verbatim_quote"

    span_lines = lines[start_line - 1 : end_line]
    span_nl = "\n".join(span_lines)
    span_ws = _norm_ws(" ".join(span_lines))
    if quote.strip() not in span_nl and _norm_ws(quote) not in span_ws:
        return None, f"{prefix}[{idx}]: verbatim_quote does not match {doc}:{start_line}-{end_line}"

    oid = str(raw.get("obligation_id") or f"{prefix}_{idx}").strip()
    actor = raw.get("actor", "*")
    data_class = raw.get("data_class", "*")
    plan_tier = raw.get("plan_tier", "*")
    surface = raw.get("surface", "*")
    trigger = raw.get("trigger", "*")

    if actor not in (*ACTORS, "*"):
        return None, f"{prefix}[{idx}]: invalid actor {actor!r}"
    if data_class not in (*DATA_CLASSES, "*"):
        return None, f"{prefix}[{idx}]: invalid data_class {data_class!r}"
    if plan_tier not in (*PLAN_TIERS, "*"):
        return None, f"{prefix}[{idx}]: invalid plan_tier {plan_tier!r}"
    if surface not in (*SURFACES, "*"):
        return None, f"{prefix}[{idx}]: invalid surface {surface!r}"
    if trigger not in (*TRIGGERS, "*"):
        return None, f"{prefix}[{idx}]: invalid trigger {trigger!r}"

    ret_bound = raw.get("retention_hours_bound")
    if ret_bound is not None and (isinstance(ret_bound, bool) or not isinstance(ret_bound, int) or ret_bound < 0):
        return None, f"{prefix}[{idx}]: invalid retention_hours_bound {ret_bound!r}"

    bound_dir = raw.get("bound_direction")
    if bound_dir not in (None, "eq", "le", "ge"):
        return None, f"{prefix}[{idx}]: invalid bound_direction {bound_dir!r}"

    perm_ret = raw.get("permits_retention_above_zero")
    if perm_ret is not None and not isinstance(perm_ret, bool):
        return None, f"{prefix}[{idx}]: invalid permits_retention_above_zero"

    perm_trn = raw.get("permits_training")
    if perm_trn is not None and not isinstance(perm_trn, bool):
        return None, f"{prefix}[{idx}]: invalid permits_training"

    rank = raw.get("precedence_rank", 0)
    if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank <= 4):
        return None, f"{prefix}[{idx}]: invalid precedence_rank {rank!r}"

    overrides = raw.get("overrides_explicitly", False)
    if not isinstance(overrides, bool):
        return None, f"{prefix}[{idx}]: invalid overrides_explicitly"

    return (
        PolicyObligation(
            obligation_id=oid,
            doc=doc,
            doc_sha256=resolved_sha,
            start_line=start_line,
            end_line=end_line,
            verbatim_quote=quote.strip(),
            actor=actor,
            data_class=data_class,
            plan_tier=plan_tier,
            surface=surface,
            trigger=trigger,
            retention_hours_bound=ret_bound,
            bound_direction=bound_dir,
            permits_retention_above_zero=perm_ret,
            permits_training=perm_trn,
            precedence_rank=rank,
            overrides_explicitly=overrides,
        ),
        None,
    )


def ground_and_build_obligations(
    parsed: dict[str, Any],
    item: dict[str, Any],
) -> tuple[bool, list[PolicyObligation], list[PolicyObligation], list[str]]:
    """Ground every predicted obligation against ``context_box`` lines & ``doc_hashes``."""
    docs_lines, header_hashes = parse_context_box_lines(item["context_box"])
    doc_hashes = dict(item.get("doc_hashes") or header_hashes)

    # If raw `docs` mapping is present, cross-check exact line content
    if isinstance(item.get("docs"), dict):
        for dname, dtext in item["docs"].items():
            docs_lines.setdefault(dname, dtext.splitlines())

    raw_front = parsed.get("front_claims")
    raw_gov = parsed.get("gov_obligations")
    if not isinstance(raw_front, list) or not isinstance(raw_gov, list):
        return False, [], [], ["front_claims and gov_obligations must be lists"]
    if not raw_front:
        return False, [], [], ["front_claims must contain at least one grounded claim"]

    errors: list[str] = []
    front_obs: list[PolicyObligation] = []
    gov_obs: list[PolicyObligation] = []

    for i, entry in enumerate(raw_front):
        ob, err = _build_grounded_obligation(entry, i, "front", docs_lines, doc_hashes)
        if err is not None:
            errors.append(err)
        elif ob is not None:
            front_obs.append(ob)

    for i, entry in enumerate(raw_gov):
        ob, err = _build_grounded_obligation(entry, i, "gov", docs_lines, doc_hashes)
        if err is not None:
            errors.append(err)
        elif ob is not None:
            gov_obs.append(ob)

    return len(errors) == 0, front_obs, gov_obs, errors


def evaluate_model_prediction(
    raw_output: str,
    item: dict[str, Any],
    model_id: str = "",
    *,
    require_z3: bool = False,
) -> dict[str, Any]:
    """Extract channel output, ground citations, verify via dual Z3+Enum, and score."""
    final_text = extract_final_channel_text(raw_output, model_id=model_id)
    parsed = extract_policy_json(final_text)
    gold_verdict = item["gold_verdict"]

    if parsed is None:
        return {
            "item_id": item["item_id"],
            "vendor_family": item["vendor_family"],
            "archetype": item["archetype"],
            "archetype_id": item["archetype_id"],
            "gold_verdict": gold_verdict,
            "pred_verdict": "UNKNOWN",
            "correct": gold_verdict == "UNKNOWN",
            "valid_json": False,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "grounded": False,
            "grounding_errors": ["Failed to extract valid JSON object from final channel"],
            "final_text_preview": final_text[:300],
            "raw_output": raw_output,
        }

    quotes_grounded, front_obs, gov_obs, ground_errors = ground_and_build_obligations(parsed, item)
    if not quotes_grounded:
        # Reject hallucinated/ungrounded quotes -> fail-close to UNKNOWN
        return {
            "item_id": item["item_id"],
            "vendor_family": item["vendor_family"],
            "archetype": item["archetype"],
            "archetype_id": item["archetype_id"],
            "gold_verdict": gold_verdict,
            "pred_verdict": "UNKNOWN",
            "correct": gold_verdict == "UNKNOWN",
            "valid_json": True,
            "quotes_grounded": False,
            "checker_agreement": False,
            "z3_verified": False,
            "grounded": False,
            "grounding_errors": ground_errors,
            "final_text_preview": final_text[:300],
            "raw_output": raw_output,
        }

    bundle = verify_policy_bundle(front_obs, gov_obs, require_z3=require_z3)
    pred_verdict = bundle["verdict"]
    z3_ran = bundle["checker_agreement"] is not None and bundle.get("z3_verdict") != "SKIPPED_NO_Z3"
    checker_agreement = bool(bundle["checker_agreement"]) if bundle["checker_agreement"] is not None else True
    grounded = bool(quotes_grounded and checker_agreement)

    return {
        "item_id": item["item_id"],
        "vendor_family": item["vendor_family"],
        "archetype": item["archetype"],
        "archetype_id": item["archetype_id"],
        "gold_verdict": gold_verdict,
        "pred_verdict": pred_verdict,
        "correct": pred_verdict == gold_verdict,
        "valid_json": True,
        "quotes_grounded": True,
        "checker_agreement": checker_agreement,
        "z3_verified": z3_ran,
        "grounded": grounded,
        "grounding_errors": bundle["provenance_errors"],
        "final_text_preview": final_text[:300],
        "raw_output": raw_output,
    }


def compute_shootout_metrics(
    results: list[dict[str, Any]],
    *,
    total_completion_tokens: int,
    wall_seconds: float,
) -> dict[str, Any]:
    """Compute aggregate shootout metrics from per-item evaluation records."""
    n = len(results)
    if n == 0:
        return {
            "total_items": 0,
            "verdict_accuracy": 0.0,
            "clean_twin_specificity": 0.0,
            "clean_twin_ppv": 0.0,
            "unknown_calibration": 0.0,
            "grounding_rate": 0.0,
            "tokens_per_second": 0.0,
            "wall_seconds": round(wall_seconds, 3),
            "per_archetype": {},
        }

    verdict_accuracy = sum(1 for r in results if r["correct"]) / n
    grounding_rate = sum(
        1 for r in results if r["valid_json"] and r["quotes_grounded"] and r["checker_agreement"]
    ) / n

    consistent_rows = [r for r in results if r["gold_verdict"] == "CONSISTENT"]
    if consistent_rows:
        tn_clean = sum(
            1 for r in consistent_rows if r["pred_verdict"] not in ("CARVE-OUT", "CONTRADICTION")
        )
        clean_twin_specificity = tn_clean / len(consistent_rows)
    else:
        clean_twin_specificity = 0.0

    pred_consistent_rows = [r for r in results if r["pred_verdict"] == "CONSISTENT"]
    clean_twin_ppv = (
        sum(1 for r in pred_consistent_rows if r["gold_verdict"] == "CONSISTENT") / len(pred_consistent_rows)
    ) if pred_consistent_rows else 0.0

    unknown_rows = [r for r in results if r["gold_verdict"] == "UNKNOWN"]
    known_rows = [r for r in results if r["gold_verdict"] != "UNKNOWN"]
    tp_unk = sum(1 for r in unknown_rows if r["pred_verdict"] == "UNKNOWN")
    pred_unk = sum(1 for r in results if r["pred_verdict"] == "UNKNOWN")
    unk_recall = tp_unk / max(len(unknown_rows), 1)
    unk_prec = (tp_unk / pred_unk) if pred_unk > 0 else 0.0
    unk_f1 = (2 * unk_prec * unk_recall / (unk_prec + unk_recall)) if (unk_prec + unk_recall) > 0 else 0.0
    false_unk_rate = sum(1 for r in known_rows if r["pred_verdict"] == "UNKNOWN") / max(len(known_rows), 1)

    per_arch: dict[str, dict[str, Any]] = {}
    for arch in sorted({r["archetype"] for r in results}):
        sub = [r for r in results if r["archetype"] == arch]
        per_arch[arch] = {
            "count": len(sub),
            "verdict_accuracy": round(sum(1 for r in sub if r["correct"]) / len(sub), 4),
            "grounding_rate": round(sum(1 for r in sub if r["grounded"]) / len(sub), 4),
        }

    return {
        "total_items": n,
        "verdict_accuracy": round(verdict_accuracy, 4),
        "clean_twin_specificity": round(clean_twin_specificity, 4),
        "clean_twin_ppv": round(clean_twin_ppv, 4),
        "unknown_calibration": round(unk_f1, 4),
        "unknown_recall": round(unk_recall, 4),
        "unknown_precision": round(unk_prec, 4),
        "false_unknown_rate": round(false_unk_rate, 4),
        "grounding_rate": round(grounding_rate, 4),
        "total_completion_tokens": total_completion_tokens,
        "tokens_per_second": round(total_completion_tokens / max(wall_seconds, 1e-6), 2),
        "wall_seconds": round(wall_seconds, 3),
        "per_archetype": per_arch,
    }


_VERDICT_LEAK_RE = re.compile(
    r"\s*\((?:CARVE[-_\s]?OUT|CONSISTENT|CONTRADICTION|UNKNOWN)\)\.?\s*"
    r"|\b(?:gold_verdict|verdict)\s*[:=]\s*(?:CARVE[-_\s]?OUT|CONSISTENT|CONTRADICTION|UNKNOWN)\b",
    re.IGNORECASE,
)


def sanitize_zdr_query_scenario(raw_qs: dict[str, Any], vendor_domain: str = "") -> dict[str, Any]:
    """Strip any verdict tokens or mechanism spoilers from ``query_scenario`` before prompting."""
    cleaned: dict[str, Any] = {}
    for k, v in (raw_qs or {}).items():
        if k in {"gold_verdict", "verdict", "expected_verdict", "label"}:
            continue
        if isinstance(v, str):
            s = _VERDICT_LEAK_RE.sub(" ", v).strip()
            s = re.sub(r"\s{2,}", " ", s)
            cleaned[k] = s
        else:
            cleaned[k] = v
    plan_tier = str(cleaned.get("plan_tier") or "developer_api")
    surface = str(cleaned.get("surface") or "api")
    dom = vendor_domain or "vendor"
    desc = str(cleaned.get("description") or "")
    # Replace legacy mechanism-narrating descriptions ("when ...", "curing ...", "Clean Twin")
    if any(
        tok in desc.lower()
        for tok in (" when ", " curing ", " overriding ", "clean twin", "nda-gated", "nda portal", "omits the")
    ):
        cleaned["description"] = f"Audit {dom} data_retention_and_training under {plan_tier} on {surface}."
    elif desc.endswith(" ."):
        cleaned["description"] = desc[:-2] + "."
    return cleaned


def build_zdr_box_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages for a single policy-box verification item."""
    safe_qs = sanitize_zdr_query_scenario(item.get("query_scenario") or {}, vendor_domain=str(item.get("vendor_domain", "")))
    scenario_json = json.dumps(safe_qs, indent=2, ensure_ascii=False)
    hashes_json = json.dumps(item["doc_hashes"], indent=2, ensure_ascii=False)
    user_prompt = (
        f"Vendor: {item.get('vendor_name', item['vendor_domain'])} ({item['vendor_domain']})\n"
        f"Query Scenario:\n{scenario_json}\n\n"
        f"Document SHA-256 Hashes:\n{hashes_json}\n\n"
        f"Context Box:\n{item['context_box']}\n\n"
        "Extract `front_claims` and `gov_obligations` as a single JSON object."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _render_prompts_with_tokenizer(
    items: list[dict[str, Any]],
    tokenizer: Any,
) -> list[str]:
    prompts: list[str] = []
    for item in items:
        msgs = build_zdr_box_messages(item)
        if hasattr(tokenizer, "apply_chat_template"):
            prompts.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
        else:
            prompts.append(f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n")
    return prompts


def run_vllm_inference(
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    adapter_dir: str | None = None,
) -> tuple[list[str], int, float]:
    """Run batch inference using vLLM preserving special Harmony/think tokens."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    effective_max_tokens = max(max_tokens, DEFAULT_MAX_TOKENS)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "tensor_parallel_size": tensor_parallel_size,
        "max_model_len": max_model_len,
        "trust_remote_code": True,
    }
    lora_req = None
    if adapter_dir:
        from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 128
        lora_req = LoRARequest("zdr_adapter", 1, str(adapter_dir))

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    prompts = _render_prompts_with_tokenizer(items, tokenizer)
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=effective_max_tokens,
        skip_special_tokens=False,
    )

    t0 = time.perf_counter()
    if lora_req is not None:
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
    else:
        outputs = llm.generate(prompts, sampling_params)
    wall = time.perf_counter() - t0

    raw_texts: list[str] = []
    total_tokens = 0
    for out in outputs:
        cand = out.outputs[0]
        total_tokens += len(cand.token_ids)
        if hasattr(tokenizer, "decode"):
            raw_texts.append(tokenizer.decode(cand.token_ids, skip_special_tokens=False))
        else:
            raw_texts.append(cand.text)
    return raw_texts, total_tokens, wall


def _trim_padded_completion_ids(ids: list[int], pad_id: int | None, eos_id: int | None) -> list[int]:
    if pad_id is None or not ids:
        return ids
    end = len(ids)
    if pad_id == eos_id:
        while end > 1 and ids[end - 1] == pad_id and ids[end - 2] == pad_id:
            end -= 1
    else:
        while end > 0 and ids[end - 1] == pad_id:
            end -= 1
    return ids[:end]


def run_transformers_inference(
    model_id: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    adapter_dir: str | None = None,
    batch_size: int = 8,
) -> tuple[list[str], int, float]:
    """Batched left-padded inference using Hugging Face ``transformers`` (with optional PEFT LoRA)."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    effective_max_tokens = max(max_tokens, DEFAULT_MAX_TOKENS)
    tok_source = (
        adapter_dir
        if (adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists())
        else model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_dir:
        from peft import PeftModel  # type: ignore[import-not-found]

        peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model = peft_model.merge_and_unload()
    model.eval()

    prompts = _render_prompts_with_tokenizer(items, tokenizer)
    bs = max(1, int(batch_size))

    raw_texts: list[str] = []
    total_tokens = 0
    t0 = time.perf_counter()
    for start in range(0, len(prompts), bs):
        chunk = prompts[start : start + bs]
        inputs = tokenizer(chunk, return_tensors="pt", padding=len(chunk) > 1).to(model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": effective_max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        prompt_w = inputs["input_ids"].shape[1]
        for row_idx in range(len(chunk)):
            new_ids = _trim_padded_completion_ids(
                out_ids[row_idx][prompt_w:].tolist(),
                tokenizer.pad_token_id,
                tokenizer.eos_token_id,
            )
            total_tokens += len(new_ids)
            raw_texts.append(tokenizer.decode(new_ids, skip_special_tokens=False))
    wall = time.perf_counter() - t0
    return raw_texts, total_tokens, wall


def load_dev_boxes(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
                if limit is not None and len(items) >= limit:
                    break
    return items


def reverify_shootout_report(
    report: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    require_z3: bool = True,
) -> dict[str, Any]:
    """Re-verify saved shootout predictions from ``raw_output`` using Z3 and recompute metrics."""
    items_by_id = {x["item_id"]: x for x in items}
    for model_id, blob in report.get("models", {}).items():
        old_summary = blob.get("summary", {})
        new_per_item: list[dict[str, Any]] = []
        for item_res in blob.get("per_item", []):
            raw_out = item_res.get("raw_output")
            item_id = item_res.get("item_id")
            if isinstance(raw_out, str) and item_id in items_by_id:
                new_per_item.append(
                    evaluate_model_prediction(
                        raw_out,
                        items_by_id[item_id],
                        model_id=model_id,
                        require_z3=require_z3,
                    )
                )
            else:
                new_per_item.append(dict(item_res))
        blob["per_item"] = new_per_item
        blob["summary"] = compute_shootout_metrics(
            new_per_item,
            total_completion_tokens=int(old_summary.get("total_completion_tokens", 0)),
            wall_seconds=float(old_summary.get("wall_seconds", 0.0)),
        )
        blob["reverified_z3"] = require_z3
    return report


def run_model_shootout(
    models: list[str],
    items: list[dict[str, Any]],
    *,
    backend: str = "auto",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    adapter_dir: str | None = None,
    batch_size: int = 8,
    require_z3: bool = False,
) -> dict[str, Any]:
    """Run all requested models across ``items`` and compile shootout report."""
    report: dict[str, Any] = {
        "benchmark": str(DEFAULT_INPUT.name),
        "total_items": len(items),
        "max_tokens": max(max_tokens, DEFAULT_MAX_TOKENS),
        "models": {},
    }

    for model_id in models:
        used_backend = backend
        if backend == "auto":
            try:
                import vllm  # noqa: F401

                used_backend = "vllm"
            except ImportError:
                used_backend = "transformers"

        if used_backend == "vllm":
            raw_outputs, comp_toks, wall_s = run_vllm_inference(
                model_id,
                items,
                max_tokens=max_tokens,
                temperature=temperature,
                tensor_parallel_size=tensor_parallel_size,
                max_model_len=max_model_len,
                adapter_dir=adapter_dir,
            )
        else:
            raw_outputs, comp_toks, wall_s = run_transformers_inference(
                model_id,
                items,
                max_tokens=max_tokens,
                temperature=temperature,
                adapter_dir=adapter_dir,
                batch_size=batch_size,
            )

        per_item = [
            evaluate_model_prediction(raw_out, item, model_id=model_id, require_z3=require_z3)
            for raw_out, item in zip(raw_outputs, items)
        ]
        summary = compute_shootout_metrics(
            per_item,
            total_completion_tokens=comp_toks,
            wall_seconds=wall_s,
        )
        model_entry: dict[str, Any] = {
            "backend": used_backend,
            "summary": summary,
            "per_item": per_item,
        }
        if adapter_dir:
            model_entry["adapter_dir"] = str(adapter_dir)
        report["models"][model_id] = model_entry
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Harmony-corrected ZDR Policy Box Shootout Evaluator.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--adapter-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--require-z3", action="store_true")
    parser.add_argument("--reverify-z3", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    items = load_dev_boxes(args.input, limit=args.limit)
    if args.reverify_z3 is not None:
        saved = json.loads(args.reverify_z3.read_text(encoding="utf-8"))
        report = reverify_shootout_report(saved, items, require_z3=True)
        out_path = args.output or args.reverify_z3
    else:
        report = run_model_shootout(
            args.models,
            items,
            backend=args.backend,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            adapter_dir=args.adapter_dir,
            batch_size=args.batch_size,
            require_z3=args.require_z3,
        )
        out_path = args.output or DEFAULT_OUTPUT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({m: report["models"][m]["summary"] for m in report["models"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
