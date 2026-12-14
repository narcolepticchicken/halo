#!/usr/bin/env python3
"""Scale-to-Zero (`min_containers=0`, `$0.00/hr` idle) Modal B200 Live Endpoint for `Inkling-2-Mini v21`.

Exposes a `@modal.fastapi_endpoint(method="POST")` that evaluates all 5 CARVEOUT axes
in lockstep (`batch_size=5`) inside `CarveoutSandbox` using `thinkingmachines/Inkling-2-Mini`
with `checkpoints/inkling2-mini-v21-round3-lora` folded in memory.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

ROOT = Path(__file__).resolve().parent.parent
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
REMOTE_ADAPTER_DIR = "/carveout/checkpoints/inkling2-mini-v21-round3-lora"
SERVED_MODEL_LABEL = "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3"

app = modal.App("carveout-inkling-v21-live")
halo_vol = modal.Volume.from_name("carveout-halo-runs", create_if_missing=True, version=2)

halo_img = (
    modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace:/carveout",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        str(ROOT / "carveout"),
        remote_path="/carveout/carveout",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_file(
        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
        remote_path="/carveout/scripts/eval_inkling2_sandbox.py",
    )
    .add_local_dir(
        str(ROOT / "checkpoints" / "inkling2-mini-v21-round3-lora"),
        remote_path=REMOTE_ADAPTER_DIR,
    )
)


def _ensure_container_paths() -> None:
    for path_str in ("/carveout", "/workspace"):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _build_axis_query_parameters(
    domain: str,
    plan_tier: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build canonical per-axis query_parameters with optional caller overrides."""
    defaults: dict[str, dict[str, Any]] = {
        "DATA_RETENTION_AND_TRAINING": {
            "plan_tier": plan_tier,
            "payload_kind": "API Prompts + Diagnostic/Feedback Telemetry",
        },
        "SLA_EFFECTIVE_PAYOUT": {
            "plan_tier": plan_tier,
            "monthly_seat_usd": "1000.00",
            "monthly_token_usage_usd": "4000.00",
            "outage_durations_mins": [180],
            "upstream_provider_fault": False,
            "claim_submitted_business_day": 3,
        },
        "EXIT_AND_RENEWAL_LOCK": {
            "plan_tier": plan_tier,
            "signup_date": "2026-01-01",
            "cancel_click_date": "2026-11-26",
            "term_days": 365,
            "monthly_list_rate_usd": "1000.00",
            "promotional_discount_pct": "0.00",
        },
        "OUTPUT_AND_BENCHMARK_RIGHTS": {
            "plan_tier": plan_tier,
            "intended_use": "Distill internal/open model + publish latency/accuracy benchmark + export LoRA weights",
        },
        "PRE_CONSENT_WIRE_DIFF": {
            "plan_tier": plan_tier,
            "page_audited": f"https://{domain}/",
            "consent_click_ts_ms": 1800,
        },
    }
    if not isinstance(overrides, dict):
        return defaults

    for axis_key, axis_params in defaults.items():
        if isinstance(overrides.get(axis_key), dict):
            axis_params.update(overrides[axis_key])
        else:
            for k, v in overrides.items():
                if k in axis_params:
                    axis_params[k] = v
    return defaults


CONTRACT_AUDIT_AXES: tuple[str, ...] = (
    "DATA_RETENTION_AND_TRAINING",
    "SLA_EFFECTIVE_PAYOUT",
    "EXIT_AND_RENEWAL_LOCK",
    "OUTPUT_AND_BENCHMARK_RIGHTS",
)


def _build_live_episodes(
    domain: str,
    plan_tier: str,
    bundle: dict[str, str],
    query_overrides: dict[str, Any] | None = None,
    *,
    axes: tuple[str, ...] | list[str] | None = None,
    triplet_id: str = "live_bundle",
    ep_prefix: str = "live",
) -> list[Any]:
    """Build one `AuditEpisode` per requested CARVEOUT axis over the supplied document bundle."""
    from carveout.schemas import AUDIT_AXES
    from carveout.verifier import AuditEpisode, TargetSpan

    target_axes = tuple(axes) if axes is not None else AUDIT_AXES
    params_by_axis = _build_axis_query_parameters(domain, plan_tier, query_overrides)
    first_doc = sorted(bundle.keys())[0]
    dummy_span = TargetSpan(doc=first_doc, start_line=1, end_line=1, clause_id="live")

    episodes: list[AuditEpisode] = []
    for idx, axis in enumerate(target_axes):
        episodes.append(
            AuditEpisode(
                episode_id=f"{ep_prefix}_{idx}_{axis.lower()}",
                triplet_id=triplet_id,
                variant="A",
                split="test",
                vendor_family=domain,
                vendor_domain=domain,
                axis=axis,
                badge_cue="live",
                query_parameters=params_by_axis[axis],
                bundle=bundle,
                front_door_doc=first_doc,
                governing_docs=sorted(bundle.keys()),
                gold_status="ALIGNED_A_PLUS",
                gold_witness={},
                gold_front_door_span=dummy_span,
                gold_governing_spans=[dummy_span],
            )
        )
    return episodes


_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\((?:[^()\s]+|\([^()\s]*\))*\)")
_MD_LINE_PREFIX_RE = re.compile(
    r"(?m)^[ \t]{0,3}(?:(?:>[ \t]*)+(?:#{1,6}[ \t]+|[-*+][ \t]+)?|#{1,6}[ \t]+|[-*+][ \t]+)"
)
_MD_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!~|])")
_MD_INLINE_DELIM_RE = re.compile(r"\*\*|__|~~|`")
_MD_SINGLE_STAR_RE = re.compile(r"(?<![0-9])\*|\*(?![0-9])")
_LINE_NO_PREFIX_RE = re.compile(r"(?m)^\s*L\d{3,5}:\s*")
_TYPOGRAPHY_MAP = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
    "\u2010": "-",
    "\u2011": "-",
}
_DROP_ZERO_WIDTH = frozenset({"\u200b", "\ufeff", "\u00ad"})


def _normalize_with_index_map(
    text: str,
    *,
    strip_markdown: bool,
    lowercase: bool = False,
) -> tuple[str, list[int]]:
    """Normalize whitespace (and optionally markdown syntax) while tracking original char indices."""
    n = len(text)
    if n == 0:
        return "", []
    keep = [True] * n
    chars = list(text)

    if strip_markdown:
        for m in _MD_LINK_RE.finditer(text):
            keep[m.start()] = False
            for j in range(m.end(1), m.end()):
                keep[j] = False

        for m in _MD_LINE_PREFIX_RE.finditer(text):
            for j in range(m.start(), m.end()):
                keep[j] = False

        for m in _MD_ESCAPE_RE.finditer(text):
            if keep[m.start()] and keep[m.start(1)]:
                keep[m.start()] = False

        for pat in (_MD_INLINE_DELIM_RE, _MD_SINGLE_STAR_RE):
            for m in pat.finditer(text):
                if any(not keep[j] for j in range(m.start(), m.end())):
                    continue
                for j in range(m.start(), m.end()):
                    keep[j] = False

        # Drop single markdown emphasis underscores (`_italic_`) while keeping identifiers (`api_key`, `api\_key`).
        kept_positions = [i for i in range(n) if keep[i]]
        for k_pos, orig_i in enumerate(kept_positions):
            if chars[orig_i] != "_":
                continue
            left_alnum = k_pos > 0 and chars[kept_positions[k_pos - 1]].isalnum()
            right_alnum = (k_pos + 1) < len(kept_positions) and chars[kept_positions[k_pos + 1]].isalnum()
            if not (left_alnum and right_alnum):
                keep[orig_i] = False

        for i, ch in enumerate(chars):
            if not keep[i]:
                continue
            if ch in _DROP_ZERO_WIDTH:
                keep[i] = False
            elif ch in _TYPOGRAPHY_MAP:
                chars[i] = _TYPOGRAPHY_MAP[ch]

    out_chars: list[str] = []
    out_indices: list[int] = []
    prev_space = True
    for i in range(n):
        if not keep[i]:
            continue
        ch = chars[i]
        if ch.isspace():
            if not prev_space:
                out_chars.append(" ")
                out_indices.append(i)
                prev_space = True
            continue
        if lowercase:
            for lc in ch.lower():
                out_chars.append(lc)
                out_indices.append(i)
        else:
            out_chars.append(ch)
            out_indices.append(i)
        prev_space = False

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        out_indices.pop()
    return "".join(out_chars), out_indices


def _balance_edge_markdown(window_text: str, raw_lo: int, raw_hi: int) -> tuple[int, int]:
    """Expand slice edges across an immediately adjacent delimiter when unbalanced."""
    for delim in ("**", "__", "~~", "`"):
        dlen = len(delim)
        if window_text[raw_lo:raw_hi].count(delim) % 2 == 1:
            if raw_lo >= dlen and window_text[raw_lo - dlen : raw_lo] == delim:
                raw_lo -= dlen
            elif raw_hi + dlen <= len(window_text) and window_text[raw_hi : raw_hi + dlen] == delim:
                raw_hi += dlen
    return raw_lo, raw_hi


def _merge_read_windows(
    doc_reads: list[Any],
    total_lines: int,
    *,
    line_slack: int = 5,
) -> list[tuple[int, int]]:
    """Expand each read span by `±line_slack` clamped to `[1, total_lines]` and merge adjacent/overlapping spans."""
    if total_lines <= 0:
        return []
    expanded: list[tuple[int, int]] = []
    for rec in doc_reads:
        try:
            r_start = int(rec.start_line)
            r_end = int(rec.end_line)
        except (AttributeError, TypeError, ValueError):
            continue
        if r_end < r_start:
            continue
        lo = max(1, r_start - line_slack)
        hi = min(total_lines, r_end + line_slack)
        if lo <= hi:
            expanded.append((lo, hi))
    if not expanded:
        return []
    expanded.sort()
    merged: list[tuple[int, int]] = [expanded[0]]
    for lo, hi in expanded[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _locate_quote_in_read_windows(
    quote: str,
    lines: list[str],
    windows: list[tuple[int, int]],
    *,
    cited_start: int | None,
    min_quote_chars: int = 24,
) -> tuple[int, int, str] | None:
    """Locate `quote` verbatim (exact ws, then markdown-stripped ws) within read windows."""
    cleaned_quote = _LINE_NO_PREFIX_RE.sub("", quote).strip() or quote
    passes: tuple[tuple[str, bool, bool], ...] = (
        (quote, False, False),
        (cleaned_quote, True, False),
        (cleaned_quote, True, True),
    )
    window_texts = [(win_lo, "\n".join(lines[win_lo - 1 : win_hi])) for win_lo, win_hi in windows]

    for cand_quote, strip_md, lowercase in passes:
        norm_quote, _ = _normalize_with_index_map(cand_quote, strip_markdown=strip_md, lowercase=lowercase)
        if len(norm_quote) < min_quote_chars:
            continue
        matches: list[tuple[int, int, str]] = []
        for win_lo, win_text in window_texts:
            norm_win, idx_map = _normalize_with_index_map(win_text, strip_markdown=strip_md, lowercase=lowercase)
            if len(norm_quote) > len(norm_win):
                continue
            search_from = 0
            while True:
                pos = norm_win.find(norm_quote, search_from)
                if pos == -1:
                    break
                raw_lo = idx_map[pos]
                raw_hi = idx_map[pos + len(norm_quote) - 1] + 1
                while raw_lo < raw_hi and win_text[raw_lo].isspace():
                    raw_lo += 1
                while raw_hi > raw_lo and win_text[raw_hi - 1].isspace():
                    raw_hi -= 1
                if strip_md:
                    raw_lo, raw_hi = _balance_edge_markdown(win_text, raw_lo, raw_hi)
                exact_quote = win_text[raw_lo:raw_hi]
                if exact_quote:
                    resolved_start = win_lo + win_text.count("\n", 0, raw_lo)
                    resolved_end = win_lo + win_text.count("\n", 0, max(raw_lo, raw_hi - 1))
                    matches.append((resolved_start, resolved_end, exact_quote))
                search_from = pos + 1
        if matches:
            if cited_start is not None:
                return min(matches, key=lambda m: (abs(m[0] - cited_start), m[0]))
            return matches[0]
    return None


def _verify_citations_list(
    raw_citations: Any,
    bundle: dict[str, str],
    read_records: list[Any],
) -> list[dict[str, Any]]:
    """Strictly verify every cited span against `bundle` text and `read_span` provenance."""
    from carveout.verifier import _verify_single_citation

    if not isinstance(raw_citations, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        verified = _verify_single_citation(item, bundle, read_records)
        if verified is not None:
            cit_dict = verified.to_dict()
            cit_dict["sha256_short"] = cit_dict["sha256"][:16]
            cit_dict["verified"] = True
            cit_dict["match_kind"] = "strict"
            out.append(cit_dict)
    return out


def _verify_citations_with_read_fallback(
    raw_citations: Any,
    bundle: dict[str, str],
    read_records: list[Any],
    *,
    min_fallback_chars: int = 24,
    line_slack: int = 5,
) -> list[dict[str, Any]]:
    """Verify citations strictly first, then fall back to exact/markdown-stripped match within read spans (±5 lines)."""
    from carveout.schemas import SpanCitation
    from carveout.verifier import _verify_single_citation

    if not isinstance(raw_citations, list):
        return []

    out: list[dict[str, Any]] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        verified = _verify_single_citation(item, bundle, read_records)
        if verified is not None:
            cit_dict = verified.to_dict()
            cit_dict["sha256_short"] = cit_dict["sha256"][:16]
            cit_dict["verified"] = True
            cit_dict["match_kind"] = "strict"
            out.append(cit_dict)
            continue

        doc = str(item.get("doc") or "").strip()
        if doc not in bundle:
            continue
        doc_reads = [r for r in read_records if r.doc == doc]
        if not doc_reads:
            continue
        quote = str(item.get("verbatim_quote") or "").strip()
        if not quote:
            continue

        lines = bundle[doc].splitlines()
        windows = _merge_read_windows(doc_reads, len(lines), line_slack=line_slack)
        if not windows:
            continue

        cited_start: int | None = None
        if item.get("start_line") is not None:
            try:
                parsed_start = int(item["start_line"])
                if parsed_start >= 1:
                    cited_start = parsed_start
            except (TypeError, ValueError):
                cited_start = None

        located = _locate_quote_in_read_windows(
            quote,
            lines,
            windows,
            cited_start=cited_start,
            min_quote_chars=min_fallback_chars,
        )
        if located is None:
            continue

        resolved_start, resolved_end, exact_quote = located
        cit_dict = SpanCitation(
            doc=doc,
            start_line=resolved_start,
            end_line=resolved_end,
            verbatim_quote=exact_quote,
        ).with_hash().to_dict()
        cit_dict["sha256_short"] = cit_dict["sha256"][:16]
        cit_dict["verified"] = True
        cit_dict["match_kind"] = "normalized_read_span"
        out.append(cit_dict)
    return out


def _run_live_5axis_batch(
    *,
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    episodes: list[Any],
    max_turns: int,
    temperature: float,
    reasoning_effort: str,
    max_new_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Execute lockstep `batch_size=5` multi-turn `CarveoutSandbox` inference and citation verification."""
    from carveout.prompts import build_episode_messages
    from carveout.sandbox import CarveoutSandbox, extract_tool_calls_from_message, parse_inkling2_raw_turn
    from carveout.schemas import VALID_STATUSES, find_defamatory_tokens, grade_for_status, normalize_witness
    from carveout.verifier import parse_final_audit_json
    from scripts.eval_inkling2_sandbox import (
        FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE,
        compute_runtime_episode_observables,
        generate_turn_batch,
    )

    n = len(episodes)
    sandboxes = [
        CarveoutSandbox(bundle=ep.bundle, max_turns=max(max_turns * 2, 16), max_lines_per_read=200)
        for ep in episodes
    ]
    messages_list: list[list[dict[str, Any]]] = [list(build_episode_messages(ep)) for ep in episodes]
    total_tokens = [0] * n
    final_texts = [""] * n
    done = [False] * n

    for step_idx in range(max_turns):
        active_indices = [i for i in range(n) if not done[i]]
        if not active_indices:
            break

        is_forced_final = step_idx == (max_turns - 1)
        allow_tools = not is_forced_final
        batch_msgs = [messages_list[i] for i in active_indices]
        if is_forced_final:
            turn_max_toks = max(1024, max_new_tokens)
        elif step_idx == 0:
            turn_max_toks = min(max_new_tokens, 256)
        else:
            turn_max_toks = min(max_new_tokens, 512)
        turn_t0 = time.monotonic()

        asst_msgs, raw_strs, step_toks, agg_tps = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            batch_msgs,
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_new_tokens=turn_max_toks,
            seed=seed + step_idx,
            suppress_tool_tokens=is_forced_final,
        )
        turn_dt = round(time.monotonic() - turn_t0, 2)
        turn_gen_lens: list[int] = []

        for local_k, ep_idx in enumerate(active_indices):
            raw_str = raw_strs[local_k]
            turn_gen_lens.append(len(tokenizer.encode(raw_str, add_special_tokens=False)))
            asst_msg = (
                parse_inkling2_raw_turn(raw_str)
                if ("<|message_model|>" in raw_str or "<|content_" in raw_str)
                else asst_msgs[local_k]
            )
            total_tokens[ep_idx] = step_toks[local_k]
            messages_list[ep_idx].append(asst_msg)

            tool_calls = extract_tool_calls_from_message(asst_msg) if allow_tools else []
            if not tool_calls:
                cand_text = str(asst_msg.get("content") or "")
                if parse_final_audit_json(cand_text) is not None or is_forced_final:
                    final_texts[ep_idx] = cand_text
                    done[ep_idx] = True
                else:
                    messages_list[ep_idx].append(
                        {"role": "user", "content": FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE}
                    )
                continue

            for tc_i, tc in enumerate(tool_calls):
                tool_out = sandboxes[ep_idx].step_tool(tc["name"], tc["arguments"])
                if step_idx == (max_turns - 2) and tc_i == (len(tool_calls) - 1):
                    tool_out = f"{tool_out}\n\n{FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE}"
                messages_list[ep_idx].append(
                    {
                        "role": "tool",
                        "name": tc["name"],
                        "tool_call_id": tc["id"],
                        "content": tool_out,
                    }
                )

        still_open = sum(1 for d in done if not d)
        print(
            f"[live-turn {step_idx + 1}/{max_turns}] active={len(active_indices)}->{still_open}/{n} "
            f"max_gen={max(turn_gen_lens) if turn_gen_lens else 0} agg_tps={agg_tps} dt={turn_dt}s",
            flush=True,
        )

    axes_results: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []

    for idx, ep in enumerate(episodes):
        sb = sandboxes[idx]
        final_text = final_texts[idx] or str(messages_list[idx][-1].get("content") or "")
        parsed = parse_final_audit_json(final_text)
        obs = compute_runtime_episode_observables(final_text, ep.bundle, sb.read_records)

        strict_front = _verify_citations_list(obs["front_door_citations"], ep.bundle, sb.read_records)
        strict_gov = _verify_citations_list(obs["governing_citations"], ep.bundle, sb.read_records)
        ver_front = _verify_citations_with_read_fallback(obs["front_door_citations"], ep.bundle, sb.read_records)
        ver_gov = _verify_citations_with_read_fallback(obs["governing_citations"], ep.bundle, sb.read_records)

        raw_witness = parsed.get("witness") if (isinstance(parsed, dict) and isinstance(parsed.get("witness"), dict)) else {}
        try:
            norm_witness: dict[str, Any] = normalize_witness(ep.axis, raw_witness)
        except (KeyError, TypeError, ValueError):
            norm_witness = dict(raw_witness)

        status = obs["status"] if obs["status"] in VALID_STATUSES else (obs["status"] or "UNPARSED")
        grade = obs["grade"] or (
            grade_for_status(status, norm_witness) if status in VALID_STATUSES else "C"
        )
        all_quotes = [c["verbatim_quote"] for c in (*ver_front, *ver_gov)]
        defam_tokens = find_defamatory_tokens(obs["neutral_scope_summary"], extra_verbatim_quotes=all_quotes)

        axes_results.append(
            {
                "triplet_id": ep.triplet_id,
                "domain": ep.vendor_domain,
                "axis": ep.axis,
                "status": status,
                "grade": grade,
                "witness": norm_witness,
                "front_door_citations": ver_front,
                "governing_citations": ver_gov,
                "strict_front_door_citations": strict_front,
                "strict_governing_citations": strict_gov,
                "raw_front_door_citations": obs["front_door_citations"],
                "raw_governing_citations": obs["governing_citations"],
                "raw_final_text_preview": final_text[:1200],
                "neutral_scope_summary": obs["neutral_scope_summary"],
                "json_parsed": obs["json_parsed"],
                "runtime_provenance_verified": obs["runtime_provenance_verified"],
                "defamatory_tokens_found": defam_tokens,
                "distinct_docs_read": obs["distinct_docs_read"],
                "turns_used": sb.turns_used,
                "tokens_used": total_tokens[idx],
                "read_spans": [
                    {
                        "turn": r.turn,
                        "doc": r.doc,
                        "start_line": r.start_line,
                        "end_line": r.end_line,
                    }
                    for r in sb.read_records
                ],
            }
        )

        for hist in sb.tool_history:
            out_lines = str(hist.get("output") or "").splitlines()
            preview = out_lines[0][:160] if out_lines else ""
            tool_trace.append(
                {
                    "triplet_id": ep.triplet_id,
                    "domain": ep.vendor_domain,
                    "axis": ep.axis,
                    "turn": hist["turn"],
                    "tool": hist["tool"],
                    "args": hist["args"],
                    "preview": preview,
                }
            )

    return axes_results, tool_trace, sum(total_tokens)


@app.cls(
    image=halo_img,
    gpu="B200",
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1500,
    volumes={"/mnt/halo": halo_vol},
)
class InklingV21LiveEndpoint:
    """Scale-to-zero (`min_containers=0`) B200 container serving `Inkling-2-Mini v21`."""

    @modal.enter()
    def load_model(self) -> None:
        _ensure_container_paths()
        import torch
        from scripts.eval_inkling2_sandbox import load_inkling2_for_eval

        t0 = time.monotonic()
        self.model, self.tokenizer, self.eos_ids = load_inkling2_for_eval(
            BASE_MODEL_ID,
            REMOTE_ADAPTER_DIR,
        )
        # Pre-warm 2-token decode path so Triton / batched_mm initialization does not burn request budget.
        warm_ids = self.tokenizer(["Hello"], return_tensors="pt", add_special_tokens=False)["input_ids"].to(
            self.model.device
        )
        with torch.no_grad():
            _ = self.model.generate(
                input_ids=warm_ids,
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        self.load_elapsed_s = round(time.monotonic() - t0, 2)
        print(f"[modal.enter] Inkling-2-Mini v21 ready in {self.load_elapsed_s}s", flush=True)

    @staticmethod
    def _clean_bundle_dict(raw_bundle: Any) -> dict[str, str]:
        if not isinstance(raw_bundle, dict) or not raw_bundle:
            return {}
        bundle: dict[str, str] = {}
        for k, v in raw_bundle.items():
            doc_name = str(k or "").strip()
            if not doc_name:
                continue
            bundle[doc_name] = v if isinstance(v, str) else str(v)
        return bundle

    @modal.fastapi_endpoint(method="POST")
    def audit_bundle(self, body: dict[str, Any]) -> Any:
        from fastapi.responses import JSONResponse
        from carveout.schemas import AUDIT_AXES

        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "Request body must be a JSON object."})

        try:
            temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.6)
        except (TypeError, ValueError):
            temperature = 0.6

        reasoning_effort = str(body.get("reasoning_effort") or "low").strip()
        if reasoning_effort not in {"none", "minimal", "low", "medium", "high"}:
            reasoning_effort = "low"

        try:
            seed = int(body.get("seed") if body.get("seed") is not None else 42)
        except (TypeError, ValueError):
            seed = 42

        raw_batch = body.get("batch_bundles")
        if raw_batch is not None:
            if not isinstance(raw_batch, list) or not raw_batch:
                return JSONResponse(
                    status_code=400,
                    content={"error": "`batch_bundles` must be a non-empty list of `{domain, plan_tier, bundle}` objects."},
                )

            try:
                max_turns = min(8, max(2, int(body.get("max_turns") or 7)))
            except (TypeError, ValueError):
                max_turns = 7

            try:
                max_new_tokens = min(2048, max(256, int(body.get("max_new_tokens") or 1024)))
            except (TypeError, ValueError):
                max_new_tokens = 1024

            req_axes = body.get("axes")
            if isinstance(req_axes, list) and req_axes:
                selected_axes = [str(a).strip() for a in req_axes if str(a).strip() in set(AUDIT_AXES)]
                if not selected_axes:
                    selected_axes = list(CONTRACT_AUDIT_AXES)
            else:
                selected_axes = list(CONTRACT_AUDIT_AXES)

            batch_items: list[dict[str, Any]] = []
            all_episodes: list[Any] = []
            for item_idx, entry in enumerate(raw_batch):
                if not isinstance(entry, dict):
                    return JSONResponse(status_code=400, content={"error": f"batch_bundles[{item_idx}] must be an object."})
                bundle = self._clean_bundle_dict(entry.get("bundle"))
                if not bundle:
                    return JSONResponse(
                        status_code=400,
                        content={"error": f"batch_bundles[{item_idx}].bundle must be a non-empty object."},
                    )
                dom = str(entry.get("domain") or f"vendor-{item_idx}.example").strip() or f"vendor-{item_idx}.example"
                tier = str(entry.get("plan_tier") or "Developer API").strip() or "Developer API"
                q_over = entry.get("query_parameters") if isinstance(entry.get("query_parameters"), dict) else None
                tid = f"batch_{item_idx}"
                batch_items.append({"triplet_id": tid, "domain": dom, "plan_tier": tier})
                all_episodes.extend(
                    _build_live_episodes(
                        dom,
                        tier,
                        bundle,
                        q_over,
                        axes=selected_axes,
                        triplet_id=tid,
                        ep_prefix=tid,
                    )
                )

            t0 = time.monotonic()
            all_axes_results: list[dict[str, Any]] = []
            all_tool_trace: list[dict[str, Any]] = []
            total_tokens = 0
            # Cap lockstep GPU batch size at 24 episodes per pass.
            for chunk_start in range(0, len(all_episodes), 24):
                chunk = all_episodes[chunk_start : chunk_start + 24]
                chunk_axes, chunk_trace, chunk_toks = _run_live_5axis_batch(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    eos_ids=self.eos_ids,
                    episodes=chunk,
                    max_turns=max_turns,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    max_new_tokens=max_new_tokens,
                    seed=seed + chunk_start,
                )
                all_axes_results.extend(chunk_axes)
                all_tool_trace.extend(chunk_trace)
                total_tokens += chunk_toks
            elapsed_s = round(time.monotonic() - t0, 2)

            grouped_results: list[dict[str, Any]] = []
            for item in batch_items:
                tid = item["triplet_id"]
                item_axes = [
                    {k: v for k, v in r.items() if k not in {"triplet_id", "domain"}}
                    for r in all_axes_results
                    if r.get("triplet_id") == tid
                ]
                item_trace = [
                    {k: v for k, v in t.items() if k not in {"triplet_id", "domain"}}
                    for t in all_tool_trace
                    if t.get("triplet_id") == tid
                ]
                item_tokens = sum(int(r.get("tokens_used") or 0) for r in item_axes)
                grouped_results.append(
                    {
                        "domain": item["domain"],
                        "plan_tier": item["plan_tier"],
                        "tokens_used": item_tokens,
                        "axes_results": item_axes,
                        "tool_trace": item_trace,
                    }
                )

            return {
                "model": SERVED_MODEL_LABEL,
                "hardware": "Modal B200 (min_containers=0)",
                "batch_size": len(all_episodes),
                "axes_evaluated": selected_axes,
                "elapsed_s": elapsed_s,
                "tokens_used": total_tokens,
                "results": grouped_results,
            }

        bundle = self._clean_bundle_dict(body.get("bundle"))
        if not bundle:
            return JSONResponse(
                status_code=400,
                content={"error": "`bundle` must be a non-empty JSON object mapping filename -> document text."},
            )

        domain = str(body.get("domain") or "vendor.example").strip() or "vendor.example"
        plan_tier = str(body.get("plan_tier") or "Self-Serve Pro").strip() or "Self-Serve Pro"
        try:
            max_turns = min(8, max(2, int(body.get("max_turns") or 7)))
        except (TypeError, ValueError):
            max_turns = 7

        try:
            max_new_tokens = min(2048, max(256, int(body.get("max_new_tokens") or 1024)))
        except (TypeError, ValueError):
            max_new_tokens = 1024

        query_overrides = body.get("query_parameters") if isinstance(body.get("query_parameters"), dict) else None
        episodes = _build_live_episodes(domain, plan_tier, bundle, query_overrides)

        t0 = time.monotonic()
        axes_results, tool_trace, tokens_used = _run_live_5axis_batch(
            model=self.model,
            tokenizer=self.tokenizer,
            eos_ids=self.eos_ids,
            episodes=episodes,
            max_turns=max_turns,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        elapsed_s = round(time.monotonic() - t0, 2)

        return {
            "model": SERVED_MODEL_LABEL,
            "hardware": "Modal B200 (min_containers=0)",
            "domain": domain,
            "plan_tier": plan_tier,
            "elapsed_s": elapsed_s,
            "tokens_used": tokens_used,
            "axes_results": [
                {k: v for k, v in r.items() if k not in {"triplet_id", "domain"}}
                for r in axes_results
            ],
            "tool_trace": [
                {k: v for k, v in t.items() if k not in {"triplet_id", "domain"}}
                for t in tool_trace
            ],
        }
