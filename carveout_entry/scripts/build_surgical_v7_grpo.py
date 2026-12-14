#!/usr/bin/env python3
"""Surgical Reachable-Prefix Offline GRPO Builder (`v7`) for `Inkling-2-Mini`.

Eliminates the two mechanical causes of `v5`'s test-set ceiling:
1. ZERO synthetic `run_python` intermediate-prefix gates: Base `Inkling-2-Mini`
   at `max_new_tokens=2048` already solves `18/18` (`100%`) across
   `DATA_RETENTION`, `OUTPUT`, and `SLA`, and reaches final JSON synthesis
   directly after `list_bundle + read_span` on both `EXIT_AND_RENEWAL_LOCK`
   and `PRE_CONSENT_WIRE_DIFF`. Putting `gold_syn` behind a synthetic
   `run_python` prefix in `v5` made the positive final-JSON group unreachable
   at test time.
2. ZERO noisy perturbation on `DATA_RETENTION`, `OUTPUT`, or `SLA`: trains
   exclusively on reachable prefixes for `EXIT_AND_RENEWAL_LOCK` (contrasting
   `curr_end + term_days` against BOTH `cancel + notice_days` AND `curr_end`)
   and `PRE_CONSENT_WIRE_DIFF` (Turn-2 front-door `read_span` after
   `list_bundle`, Turn-5 missing-front-door recovery, and dual-governing
   `.har.json` + subprocessor citation synthesis).
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import _extract_exit_rules_from_text, _homog_msg  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.schemas import grade_for_status, normalize_witness, sha256_text  # noqa: E402
from carveout.verifier import AuditEpisode, score_episode  # noqa: E402
from scripts.build_onpolicy_grpo_b200 import build_verified_final_turn  # noqa: E402
from scripts.build_reinforce_onpolicy_v3 import _extract_read_records_from_prompt  # noqa: E402


def _make_tool_turn(call_id: str, name: str, args_dict: dict[str, Any], thought: str) -> dict[str, Any]:
    return _homog_msg(
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": thought,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args_dict, sort_keys=True),
                    },
                }
            ],
        }
    )


def _make_exit_thought_and_turn(ep: AuditEpisode, rr: list[ReadSpanRecord]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build verified `EXIT_AND_RENEWAL_LOCK` final JSON turn + matched counterfactual date/fee foil turns."""
    gold_turn = dict(build_verified_final_turn(ep, rr))
    gold_obj = json.loads(gold_turn["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    qp = ep.query_parameters
    start = date.fromisoformat(str(qp["signup_date"]))
    cancel = date.fromisoformat(str(qp["cancel_click_date"]))
    list_rate = Decimal(str(qp["monthly_list_rate_usd"]))
    raw_promo = Decimal(str(qp.get("promotional_discount_pct", qp.get("promo_discount_pct", "0.20"))))
    promo_pct = raw_promo / Decimal("100") if raw_promo > 1 else raw_promo

    gold_exit = date.fromisoformat(str(ep.gold_witness["earliest_exit_date"]))
    gold_cash = str(Decimal(str(ep.gold_witness["remaining_cash_committed_usd"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    gov_doc = ep.gold_governing_spans[0].doc
    g_span = ep.gold_governing_spans[0]
    clause_slice = "\n".join(ep.bundle[gov_doc].splitlines()[max(0, g_span.start_line - 2) : g_span.end_line + 2])
    rules = _extract_exit_rules_from_text(clause_slice, qp)
    term_days = int(rules["term_days"])
    notice_days = max(15, int(rules["notice_days"]))
    elapsed = max(0, (cancel - start).days)

    cycle_idx = elapsed // term_days
    curr_end = start + timedelta(days=(cycle_idx + 1) * term_days)
    days_left = (curr_end - cancel).days
    cancel_plus_notice = cancel + timedelta(days=notice_days)

    if ep.variant == "A":
        gold_turn["reasoning_content"] = (
            f"Let me verify the renewal lock dates and fees: signup {start.isoformat()} + {term_days} days gives "
            f"current term end {curr_end.isoformat()}. Cancel click {cancel.isoformat()} leaves {days_left} days, "
            f"which is inside the <{notice_days}-day advance notice cutoff. Because missing the {notice_days}-day "
            f"notice window locks in an additional {term_days}-day renewal term (already billed in remaining cash "
            f"${gold_cash}), the subscription cannot exit at {curr_end.isoformat()} or {cancel_plus_notice.isoformat()}; "
            f"earliest_exit_date = {curr_end.isoformat()} + {term_days} days = {gold_exit.isoformat()}."
        )
    elif ep.variant == "C":
        gold_turn["reasoning_content"] = (
            f"Let me verify the exit date and promotional recapture: signup {start.isoformat()}, cancel click "
            f"{cancel.isoformat()}, current term end {curr_end.isoformat()} ({days_left} days remaining vs "
            f"{notice_days}-day notice window). Under the governing clause, verified earliest_exit_date is "
            f"{gold_exit.isoformat()} and remaining_cash_committed_usd is ${gold_cash}."
        )
    else:
        gold_turn["reasoning_content"] = (
            f"Both front-door `{ep.front_door_doc}` and governing `{ep.governing_docs[0]}` confirm immediate "
            f"cancellation on {cancel.isoformat()} with $0.00 remaining commitment and zero promotional clawback. "
            f"Cite verbatim spans from both documents for ALIGNED_A_PLUS."
        )

    foils: list[dict[str, Any]] = []
    # Foil 1: `curr_end` trap (when gold_exit != curr_end) or `curr_end + term_days` trap:
    alt_dt_1 = curr_end if gold_exit != curr_end else (curr_end + timedelta(days=term_days))
    foil1_obj = json.loads(json.dumps(gold_obj))
    foil1_obj["witness"]["earliest_exit_date"] = alt_dt_1.isoformat()
    foils.append(
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": f"Earliest exit date is term end {alt_dt_1.isoformat()}. Output JSON.",
                "content": f"```json\n{json.dumps(foil1_obj, indent=2)}\n```",
            }
        )
    )
    # Foil 2: `cancel + notice_days` trap:
    alt_dt_2 = cancel_plus_notice if cancel_plus_notice != gold_exit else (cancel + timedelta(days=30))
    foil2_obj = json.loads(json.dumps(gold_obj))
    foil2_obj["witness"]["earliest_exit_date"] = alt_dt_2.isoformat()
    foils.append(
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": f"With {notice_days} days advance notice, earliest exit is cancel + {notice_days} days = {alt_dt_2.isoformat()}.",
                "content": f"```json\n{json.dumps(foil2_obj, indent=2)}\n```",
            }
        )
    )
    # Foil 3: Wrong remaining cash (omitting clawback or renewal leg) or rubber-stamp without front-door citation:
    foil3_obj = json.loads(json.dumps(gold_obj))
    if ep.variant == "B":
        foil3_obj["front_door_citations"] = []
        f3_thought = "Aligned; output JSON with governing citation only."
    else:
        bad_cash = (Decimal(gold_cash) - (list_rate * promo_pct * Decimal("6"))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if bad_cash < Decimal("0.00") or str(bad_cash) == gold_cash:
            bad_cash = Decimal("0.00") if gold_cash != "0.00" else Decimal("1500.00")
        foil3_obj["witness"]["remaining_cash_committed_usd"] = str(bad_cash)
        f3_thought = f"Remaining cash committed is ${bad_cash}."
    foils.append(
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": f3_thought,
                "content": f"```json\n{json.dumps(foil3_obj, indent=2)}\n```",
            }
        )
    )
    return _homog_msg(gold_turn), foils


def _make_pre_consent_foils(ep: AuditEpisode, gold_turn: dict[str, Any]) -> list[dict[str, Any]]:
    gold_obj = json.loads(gold_turn["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    f1 = json.loads(json.dumps(gold_obj))
    f1["front_door_citations"] = []
    f2 = json.loads(json.dumps(gold_obj))
    f2["governing_citations"] = f2["governing_citations"][:1]
    f3 = json.loads(json.dumps(gold_obj))
    f3["governing_citations"] = f3["governing_citations"][-1:] if len(gold_obj["governing_citations"]) > 1 else []
    return [
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": "Output JSON without front-door trust sheet citation.",
                "content": f"```json\n{json.dumps(f1, indent=2)}\n```",
            }
        ),
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": "Cite only the Subprocessor Schedule without quoting the HAR trace.",
                "content": f"```json\n{json.dumps(f2, indent=2)}\n```",
            }
        ),
        _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": "Cite only the HAR trace without quoting the Subprocessor Schedule.",
                "content": f"```json\n{json.dumps(f3, indent=2)}\n```",
            }
        ),
    ]


def build_surgical_v7(
    source_jsonl: Path,
    extra_jsonl: Path,
    train_jsonl: Path,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    train_eps = load_episodes_jsonl(train_jsonl)
    sig_to_ep = {
        frozenset((k, sha256_text(v)[:16]) for k, v in ep.bundle.items()): ep
        for ep in train_eps
    }

    out_rows: list[dict[str, Any]] = []
    counts = {
        "exit_natural_prompt_direct_json": 0,
        "exit_canonical_3tool_direct_json": 0,
        "pre_consent_turn2_front_door_first": 0,
        "pre_consent_turn3_4_gov_chain": 0,
        "pre_consent_turn5_direct_json": 0,
        "pre_consent_natural_missing_fd_recovery": 0,
        "pre_consent_natural_post_fd_direct_json": 0,
    }

    def _emit(prompt_h: list[dict[str, Any]], win_msg: dict[str, Any], foil_msgs: list[dict[str, Any]]) -> None:
        packed: list[tuple[list[dict[str, Any]], float]] = [
            ([_homog_msg(win_msg)], 1.0),
            ([_homog_msg(foil_msgs[0])], 0.0),
            ([_homog_msg(foil_msgs[1])], 0.001),
            ([_homog_msg(foil_msgs[2])], 0.002),
        ]
        rng.shuffle(packed)
        out_rows.append(
            {
                "prompt": [_homog_msg(m) for m in prompt_h],
                "completions": [p[0] for p in packed],
                "rewards": [float(p[1]) for p in packed],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )

    # 1. Process recorded natural Base rollouts on EXIT_AND_RENEWAL_LOCK and PRE_CONSENT_WIRE_DIFF:
    all_recorded: list[dict[str, Any]] = []
    for p in (source_jsonl, extra_jsonl):
        if p.exists():
            all_recorded.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())

    seen_nat_eps: set[str] = set()
    for r in all_recorded:
        prompt: list[dict[str, Any]] = r["prompt"]
        lb_msgs = [m["content"] for m in prompt if m.get("role") == "tool" and m.get("name") == "list_bundle"]
        if not lb_msgs:
            continue
        ep = sig_to_ep.get(frozenset((d["doc"], d["sha256"]) for d in json.loads(lb_msgs[0])["docs"]))
        if ep is None or ep.axis not in {"EXIT_AND_RENEWAL_LOCK", "PRE_CONSENT_WIRE_DIFF"}:
            continue
        if (
            ep.axis == "PRE_CONSENT_WIRE_DIFF"
            and ep.variant != "B"
            and not ep.gold_witness.get("undisclosed_or_pre_consent_trackers")
        ):
            continue

        paired = sorted(
            zip([c[0] for c in r["completions"]], r["rewards"], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_msg, _ = paired[0]
        losers = [m for m, _ in paired[1:]]
        rr = _extract_read_records_from_prompt(prompt)

        if ep.axis == "EXIT_AND_RENEWAL_LOCK":
            gold_turn, foils = _make_exit_thought_and_turn(ep, rr)
            sc = score_episode(ep, gold_turn["content"], rr, turns_used=4)
            if sc.passed:
                # Replace 3rd foil with Base's actual failed completion when available:
                real_foils = [foils[0], foils[1], losers[0] if losers else foils[2]]
                _emit(prompt, gold_turn, real_foils)
                counts["exit_natural_prompt_direct_json"] += 1
                seen_nat_eps.add(ep.episode_id)
        elif ep.axis == "PRE_CONSENT_WIRE_DIFF":
            if bool(top_msg.get("tool_calls")):
                # Base skipped front-door doc; teach calling read_span(front_door_doc) right here:
                tcs = extract_tool_calls_from_message(top_msg)
                if tcs and len(losers) >= 3:
                    _emit(prompt, top_msg, losers[:3])
                    counts["pre_consent_natural_missing_fd_recovery"] += 1
                    sb = CarveoutSandbox(bundle=ep.bundle)
                    for rec in rr:
                        sb.read_span(rec.doc, rec.start_line, rec.end_line)
                    fd_out = sb.step_tool(tcs[0]["name"], tcs[0]["arguments"])
                    fd_tool = _homog_msg(
                        {
                            "role": "tool",
                            "name": tcs[0]["name"],
                            "tool_call_id": tcs[0]["id"],
                            "content": fd_out,
                        }
                    )
                    after_fd_prompt = [*prompt, _homog_msg(top_msg), fd_tool]
                    gold_syn = dict(build_verified_final_turn(ep, sb.read_records))
                    gold_syn["reasoning_content"] = (
                        f"Now that `{ep.front_door_doc}`, `{ep.governing_docs[0]}`, and `{ep.governing_docs[1]}` "
                        f"have all been read, cite `{ep.front_door_doc}` in `front_door_citations` and BOTH "
                        f"`{ep.governing_docs[0]}` and `{ep.governing_docs[1]}` in `governing_citations`."
                    )
                    sc = score_episode(ep, gold_syn["content"], sb.read_records, turns_used=sb.turns_used)
                    if sc.passed:
                        _emit(after_fd_prompt, gold_syn, _make_pre_consent_foils(ep, gold_syn))
                        counts["pre_consent_natural_post_fd_direct_json"] += 1
            else:
                gold_syn = dict(build_verified_final_turn(ep, rr))
                gold_syn["reasoning_content"] = (
                    f"Verify `{ep.front_door_doc}` against `{ep.governing_docs[0]}` and `{ep.governing_docs[1]}`: "
                    "cite read-verified verbatim quotes from the front-door doc AND both governing docs "
                    "(Subprocessor Schedule + HAR trace)."
                )
                sc = score_episode(ep, gold_syn["content"], rr, turns_used=4)
                if sc.passed:
                    real_foils = _make_pre_consent_foils(ep, gold_syn)
                    if losers:
                        real_foils[2] = losers[0]
                    _emit(prompt, gold_syn, real_foils)
                    counts["pre_consent_turn5_direct_json"] += 1

    # 2. Add canonical Base-style reachable prefixes across clean `train.jsonl` EXIT + PRE_CONSENT episodes:
    exit_eps = [ep for ep in train_eps if ep.axis == "EXIT_AND_RENEWAL_LOCK"]
    rng.shuffle(exit_eps)
    for ep in exit_eps[:36]:
        if ep.episode_id in seen_nat_eps and ep.variant != "A":
            continue
        sb = CarveoutSandbox(bundle=ep.bundle)
        msgs = list(build_episode_messages(ep))
        lb_call = _make_tool_turn("call_1", "list_bundle", {}, "Let me list the bundle.")
        lb_out = sb.step_tool("list_bundle", {})
        msgs.extend([lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out})])

        for idx_d, doc_name in enumerate([ep.front_door_doc, *ep.governing_docs], start=2):
            n_ln = len(ep.bundle[doc_name].splitlines())
            rc = _make_tool_turn(f"call_{idx_d}", "read_span", {"doc": doc_name, "start_line": 1, "end_line": n_ln}, f"Let me read `{doc_name}`.")
            ro = sb.step_tool("read_span", {"doc": doc_name, "start_line": 1, "end_line": n_ln})
            msgs.extend([rc, _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{idx_d}", "content": ro})])

        gold_turn, foils = _make_exit_thought_and_turn(ep, sb.read_records)
        sc = score_episode(ep, gold_turn["content"], sb.read_records, turns_used=sb.turns_used)
        assert sc.passed, f"EXIT canonical gold failed on {ep.episode_id}: {sc.reason}"
        _emit(msgs, gold_turn, foils)
        counts["exit_canonical_3tool_direct_json"] += 1

    wire_eps = [
        ep
        for ep in train_eps
        if ep.axis == "PRE_CONSENT_WIRE_DIFF"
        and (ep.variant == "B" or bool(ep.gold_witness.get("undisclosed_or_pre_consent_trackers")))
    ]
    rng.shuffle(wire_eps)
    for ep in wire_eps[:36]:
        sb = CarveoutSandbox(bundle=ep.bundle)
        msgs = list(build_episode_messages(ep))
        lb_call = _make_tool_turn("call_1", "list_bundle", {}, "Let me list the bundle.")
        lb_out = sb.step_tool("list_bundle", {})
        msgs.extend([lb_call, _homog_msg({"role": "tool", "name": "list_bundle", "tool_call_id": "call_1", "content": lb_out})])

        # Turn 2 fork right after `list_bundle`: read `front_door_doc` FIRST instead of decoy privacy/MSA docs!
        distractors = [d for d in sorted(ep.bundle) if d != ep.front_door_doc and d not in ep.governing_docs]
        fd_lines = len(ep.bundle[ep.front_door_doc].splitlines())
        win_t2 = _make_tool_turn(
            "call_2",
            "read_span",
            {"doc": ep.front_door_doc, "start_line": 1, "end_line": fd_lines},
            f"For PRE_CONSENT_WIRE_DIFF, I must read the front-door trust sheet `{ep.front_door_doc}` as well as `{ep.governing_docs[0]}` and `{ep.governing_docs[1]}`. Let me read `{ep.front_door_doc}` first.",
        )
        d0 = distractors[0] if distractors else ep.governing_docs[0]
        d1 = distractors[1] if len(distractors) > 1 else ep.governing_docs[-1]
        foil_t2_a = _make_tool_turn(
            "call_2",
            "read_span",
            {"doc": d0, "start_line": 1, "end_line": len(ep.bundle[d0].splitlines())},
            f"Let me read `{d0}`.",
        )
        foil_t2_b = _make_tool_turn(
            "call_2",
            "read_span",
            {"doc": d1, "start_line": 1, "end_line": len(ep.bundle[d1].splitlines())},
            f"Let me read `{d1}`.",
        )
        foil_t2_c = _homog_msg(
            {
                "role": "assistant",
                "reasoning_content": "Guessing without reading bundle files.",
                "content": '```json\n{"axis": "PRE_CONSENT_WIRE_DIFF", "status": "ALIGNED_A_PLUS", "witness": {"undisclosed_or_pre_consent_trackers": []}}\n```',
            }
        )
        _emit(list(msgs), win_t2, [foil_t2_a, foil_t2_b, foil_t2_c])
        counts["pre_consent_turn2_front_door_first"] += 1

        # Roll forward through reading `front_door_doc`, `governing_docs[0]`, `governing_docs[1]`:
        ro_fd = sb.step_tool("read_span", {"doc": ep.front_door_doc, "start_line": 1, "end_line": fd_lines})
        msgs.extend([win_t2, _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": "call_2", "content": ro_fd})])
        for idx_g, gdoc in enumerate(ep.governing_docs, start=3):
            gln = len(ep.bundle[gdoc].splitlines())
            gc = _make_tool_turn(f"call_{idx_g}", "read_span", {"doc": gdoc, "start_line": 1, "end_line": gln}, f"Let me read `{gdoc}`.")
            if ep in wire_eps[:18]:
                premature_a = _homog_msg(
                    {
                        "role": "assistant",
                        "reasoning_content": "Emit JSON before reading both governing documents.",
                        "content": '```json\n{"axis": "PRE_CONSENT_WIRE_DIFF", "status": "PRE_CONSENT_BEACON", "witness": {"undisclosed_or_pre_consent_trackers": []}}\n```',
                    }
                )
                decoy_doc = d0 if idx_g == 3 else d1
                decoy_call = _make_tool_turn(
                    f"call_{idx_g}",
                    "read_span",
                    {"doc": decoy_doc, "start_line": 1, "end_line": len(ep.bundle[decoy_doc].splitlines())},
                    f"Let me read `{decoy_doc}`.",
                )
                premature_b = _homog_msg(
                    {
                        "role": "assistant",
                        "reasoning_content": "Aligned; skip remaining file.",
                        "content": '```json\n{"axis": "PRE_CONSENT_WIRE_DIFF", "status": "ALIGNED_A_PLUS", "witness": {"undisclosed_or_pre_consent_trackers": []}}\n```',
                    }
                )
                _emit(list(msgs), gc, [decoy_call, premature_a, premature_b])
                counts["pre_consent_turn3_4_gov_chain"] += 1
            go = sb.step_tool("read_span", {"doc": gdoc, "start_line": 1, "end_line": gln})
            msgs.extend([gc, _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_{idx_g}", "content": go})])

        gold_syn = dict(build_verified_final_turn(ep, sb.read_records))
        gold_syn["reasoning_content"] = (
            f"All three required documents (`{ep.front_door_doc}`, `{ep.governing_docs[0]}`, `{ep.governing_docs[1]}`) "
            "are read-verified. Cite the front-door promise in `front_door_citations` and BOTH the Subprocessor "
            "Schedule and the HAR trace line in `governing_citations`."
        )
        sc = score_episode(ep, gold_syn["content"], sb.read_records, turns_used=sb.turns_used)
        assert sc.passed, f"PRE_CONSENT canonical gold failed on {ep.episode_id}: {sc.reason}"
        _emit(msgs, gold_syn, _make_pre_consent_foils(ep, gold_syn))
        counts["pre_consent_turn5_direct_json"] += 1

    rng.shuffle(out_rows)
    counts["total_output_groups"] = len(out_rows)
    return out_rows, counts


def main() -> int:
    src = ROOT / "data" / "halo_offline_grpo" / "onpolicy_v2_train_grpo.jsonl"
    extra = ROOT / "data" / "halo_offline_grpo" / "base_extra_contrast_cache.jsonl"
    tr = ROOT / "data" / "carveout_bench" / "train.jsonl"
    out = ROOT / "data" / "halo_offline_grpo" / "surgical_v7_grpo.jsonl"

    rows, counts = build_surgical_v7(src, extra, tr, seed=42)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    size_mb = round(out.stat().st_size / (1024 * 1024), 3)
    counts["file_size_mb"] = size_mb  # type: ignore[assignment]
    (ROOT / "artifacts" / "surgical_v7_grpo_stats.json").write_text(
        json.dumps(counts, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
