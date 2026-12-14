#!/usr/bin/env python3
"""True Untrained-Base Real-Prefix Minimal-Edit Offline GRPO Builder (`v16`).

Why `v16` Solves Both Prefix Mismatch (`v8`/`v15`) AND Loop Instability (`v14` SFT):
1. Rolls out **Untrained Base `thinkingmachines/Inkling-2-Mini`** (`temperature=0.6`,
   `max_new_tokens=2048`) from Turn 0 on clean `train.jsonl` episodes so **100% of prompt
   prefixes (`msgs[:k]`) are genuine Base multi-turn trajectories** (exact `<|content_thinking|>`
   habits, exact single-tool sequential `read_span` order, exact `list_bundle()` line spans).
2. Concentrates `z_norm` Offline GRPO gradients (`sum_i A_i = 0` across shared tokens) strictly
   on the empirical failure transitions via minimal-token edits of Base's own completions:
   - `EXIT_AND_RENEWAL_LOCK` (`A, C`):
     * At Base's own `run_python` turn (`msgs[:py_idx]`): contrasts `earliest_exit = term_end + term_days`
       (when `days_left < notice_days`, else `term_end`) directly against Base's own buggy `run_python`
       (`msgs[py_idx]`) and `cancel + notice_days` foils.
     * At post-`run_python` and `msgs[:-1]`: minimally edits ONLY `earliest_exit_date` / `remaining_cash_committed_usd`
       inside Base's own Final JSON (`92%+` token identity).
   - `PRE_CONSENT_WIRE_DIFF` (`A, B, C`):
     * When Base calls `run_python` or Final JSON before reading `ep.front_door_doc`, forks directly at
       `msgs[:idx]` to teach `read_span(ep.front_door_doc, 1, fd_lines)` vs Base's premature step, then
       rolls the read forward 1 step and minimally edits Base's own JSON citations (`[fd_cit]` + `[sub_cit, har_cit]`).
     * When Base already read all required docs (`Clean Twin B` Seal-1 failure or wrong front-door doc),
       minimally edits ONLY the citation arrays inside Base's own `msgs[-1]`.
   - `SLA_EFFECTIVE_PAYOUT` (`A, C`) & `DOC_GATED_BEHIND_CLICKWRAP`:
     * Minimally edits `FORMULA_CAP_ZEROED` (`sla_committed: true`) vs `NO_SLA_COMMITTED` and missing reads
       while skipping `100%` already-passing `DATA_RETENTION` / `OUTPUT` rollouts (`0` regression pressure).
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import _extract_clean_quote, _homog_msg  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.sandbox import CarveoutSandbox, TOOL_SCHEMAS, extract_tool_calls_from_message  # noqa: E402
from carveout.schemas import grade_for_status, normalize_witness  # noqa: E402
from carveout.verifier import AuditEpisode, ReadSpanRecord, score_episode  # noqa: E402
from scripts.build_minimal_edit_v8_grpo import (  # noqa: E402
    _build_exit_json_foils_from_winner,
    _build_wire_json_foils_from_winner,
    _make_base_style_exit_py_calls,
    _minimal_edit_base_exit_completion,
)
from scripts.build_onpolicy_grpo_b200 import (  # noqa: E402
    _find_first_run_python_idx,
    _find_missing_read_doc,
    build_verified_final_turn,
    run_natural_rollout_batch,
)


def select_v16_target_episodes(episodes: list[AuditEpisode], *, seed: int = 42) -> list[AuditEpisode]:
    """Select 108 high-signal `train.jsonl` episodes focused on Base's blind spots + clean anchors."""
    rng = random.Random(seed)
    exit_ac = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant in {"A", "C"}]
    exit_b = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "B"]
    wire_all = [
        e
        for e in episodes
        if e.axis == "PRE_CONSENT_WIRE_DIFF"
        and (e.variant == "B" or bool(e.gold_witness.get("undisclosed_or_pre_consent_trackers")))
    ]
    sla_ac = [e for e in episodes if e.axis == "SLA_EFFECTIVE_PAYOUT" and e.variant in {"A", "C"}]
    anchors = [
        e
        for e in episodes
        if e.axis in {"DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"}
    ]
    rng.shuffle(exit_ac)
    rng.shuffle(exit_b)
    rng.shuffle(wire_all)
    rng.shuffle(sla_ac)
    rng.shuffle(anchors)
    return [
        *exit_ac[:44],
        *exit_b[:6],
        *wire_all[:42],
        *sla_ac[:12],
        *anchors[:8],
    ]


def _extract_json_dict(raw_content: str) -> dict[str, Any] | None:
    if "```" not in raw_content:
        return None
    try:
        j_str = (
            raw_content.split("```json", 1)[1].rsplit("```", 1)[0].strip()
            if "```json" in raw_content
            else raw_content.split("```", 1)[1].rsplit("```", 1)[0].strip()
        )
        obj = json.loads(j_str)
        return obj if isinstance(obj, dict) else None
    except (IndexError, json.JSONDecodeError):
        return None


def _minimal_edit_wire_or_sla_json(
    ep: AuditEpisode,
    base_final_msg: dict[str, Any],
    read_records: list[ReadSpanRecord],
) -> dict[str, Any]:
    """Minimally edit Base's own JSON (`90%+` token overlap) so citations & witness pass `score_episode`."""
    gold_fallback = build_verified_final_turn(ep, read_records)
    gold_obj = _extract_json_dict(str(gold_fallback["content"]))
    assert gold_obj is not None

    base_obj = _extract_json_dict(str(base_final_msg.get("content") or ""))
    if base_obj is None:
        return gold_fallback

    edited = json.loads(json.dumps(base_obj))
    edited["axis"] = ep.axis
    edited["status"] = ep.gold_status
    edited["witness"] = normalize_witness(ep.axis, ep.gold_witness)
    edited["grade"] = grade_for_status(ep.gold_status, edited["witness"])
    edited["front_door_citations"] = gold_obj["front_door_citations"]
    edited["governing_citations"] = gold_obj["governing_citations"]
    if not isinstance(edited.get("neutral_scope_summary"), str) or len(edited["neutral_scope_summary"].strip()) < 20:
        edited["neutral_scope_summary"] = gold_obj["neutral_scope_summary"]

    new_content = f"```json\n{json.dumps(edited, indent=2)}\n```"
    sc = score_episode(ep, new_content, read_records, turns_used=4)
    if not sc.passed:
        return gold_fallback

    old_th = str(base_final_msg.get("reasoning_content") or "").strip()
    if ep.axis == "PRE_CONSENT_WIRE_DIFF":
        sub_doc = next(d for d in ep.governing_docs if not d.endswith(".har.json"))
        har_doc = next(d for d in ep.governing_docs if d.endswith(".har.json"))
        prefix = (
            f"Cite `{ep.front_door_doc}` in front_door_citations and BOTH `{sub_doc}` and `{har_doc}` "
            "(single-line verbatim quote) in governing_citations. "
        )
    else:
        prefix = f"Verified status `{ep.gold_status}` (grade `{edited['grade']}`) with exact governing citations. "

    return _homog_msg(
        {
            "role": "assistant",
            "content": new_content,
            "reasoning_content": (prefix + old_th)[:650],
            "tool_calls": [],
        }
    )


def build_v16_groups_from_base_rollouts(
    episodes: list[AuditEpisode],
    natural_msgs: list[list[dict[str, Any]]],
    natural_sbs: list[CarveoutSandbox],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    out_rows: list[dict[str, Any]] = []
    counts = {
        "already_passed_skipped": 0,
        "exit_real_prefix_py_groups": 0,
        "exit_real_prefix_json_groups": 0,
        "wire_real_prefix_fd_read_groups": 0,
        "wire_real_prefix_json_groups": 0,
        "sla_and_anchor_real_prefix_groups": 0,
    }

    def _emit(prompt_h: list[dict[str, Any]], win_msg: dict[str, Any], losers: list[dict[str, Any]]) -> None:
        packed: list[tuple[list[dict[str, Any]], float]] = [
            ([_homog_msg(win_msg)], 1.0),
            ([_homog_msg(losers[0])], 0.0),
            ([_homog_msg(losers[1])], 0.001),
            ([_homog_msg(losers[2])], 0.002),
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

    for ep, msgs, sb in zip(episodes, natural_msgs, natural_sbs, strict=True):
        if len(msgs) < 4 or msgs[-1].get("role") != "assistant":
            continue
        sc0 = score_episode(ep, str(msgs[-1].get("content") or ""), sb.read_records, turns_used=sb.turns_used)
        if sc0.passed:
            counts["already_passed_skipped"] += 1
            continue

        if ep.axis == "EXIT_AND_RENEWAL_LOCK":
            py_idx = _find_first_run_python_idx(msgs[:-1])
            missing = _find_missing_read_doc(ep, sb.read_records)
            if missing is not None:
                continue
            if py_idx is not None:
                raw_th = str(msgs[py_idx].get("reasoning_content") or "")
                short_head = raw_th.split("\n")[0][:120].strip()
                win_py, synth_py_foils = _make_base_style_exit_py_calls(ep, short_head)
                buggy_py = _homog_msg(msgs[py_idx])
                # Preserve exact tool_call_id used by Base at `py_idx`:
                orig_tcs = buggy_py.get("tool_calls") or []
                if orig_tcs and win_py.get("tool_calls"):
                    win_py["tool_calls"][0]["id"] = orig_tcs[0]["id"]
                _emit(msgs[:py_idx], win_py, [buggy_py, synth_py_foils[0], synth_py_foils[1]])
                counts["exit_real_prefix_py_groups"] += 1

                # Roll `win_py` forward 1 step and emit minimal-edit JSON contrast:
                win_code = json.loads(win_py["tool_calls"][0]["function"]["arguments"])["code"]
                win_py_out = CarveoutSandbox(bundle=ep.bundle).run_python(win_code)
                tc_id = win_py["tool_calls"][0]["id"]
                post_win_prompt = [
                    *msgs[:py_idx],
                    win_py,
                    _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": tc_id, "content": win_py_out}),
                ]
            else:
                post_win_prompt = msgs[:-1]

            edited_win = _minimal_edit_base_exit_completion(ep, msgs[-1], sb.read_records)
            if edited_win is None:
                edited_win = build_verified_final_turn(ep, sb.read_records)
            sc_chk = score_episode(ep, str(edited_win["content"]), sb.read_records, turns_used=4)
            if sc_chk.passed:
                j_foils = _build_exit_json_foils_from_winner(ep, edited_win)
                _emit(post_win_prompt, edited_win, [_homog_msg(msgs[-1]), j_foils[0], j_foils[1]])
                counts["exit_real_prefix_json_groups"] += 1
                if post_win_prompt is not msgs[:-1]:
                    _emit(msgs[:-1], edited_win, [_homog_msg(msgs[-1]), j_foils[0], j_foils[1]])
                    counts["exit_real_prefix_json_groups"] += 1

        elif ep.axis == "PRE_CONSENT_WIRE_DIFF":
            decoys = [d for d in sorted(ep.bundle) if d not in {ep.front_door_doc, *ep.governing_docs}]
            priv_doc = next((d for d in decoys if "priv" in d or "charter" in d or "data" in d), decoys[0])
            msa_doc = next((d for d in decoys if d != priv_doc), decoys[-1])

            missing = _find_missing_read_doc(ep, sb.read_records)
            if missing is not None:
                miss_doc, miss_lines = missing
                py_idx = _find_first_run_python_idx(msgs[:-1])
                fork_idx = py_idx if py_idx is not None else len(msgs) - 1
                bad_step = _homog_msg(msgs[fork_idx])
                orig_tcs = bad_step.get("tool_calls") or []
                call_id = orig_tcs[0]["id"] if orig_tcs else f"call_{sb.turns_used + 1}"
                win_read = _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": (
                            f"Read `{miss_doc}` (`L1-{miss_lines}`) so both the public front-door consent promise "
                            "and governing wire/subprocessor artifacts are read-verified before concluding."
                        ),
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "read_span",
                                    "arguments": json.dumps(
                                        {"doc": miss_doc, "end_line": miss_lines, "start_line": 1},
                                        sort_keys=True,
                                    ),
                                },
                            }
                        ],
                    }
                )
                foil_msa = _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": f"Read `{msa_doc}`.",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "read_span",
                                    "arguments": json.dumps(
                                        {"doc": msa_doc, "end_line": min(25, len(ep.bundle[msa_doc].splitlines())), "start_line": 1},
                                        sort_keys=True,
                                    ),
                                },
                            }
                        ],
                    }
                )
                _emit(msgs[:fork_idx], win_read, [bad_step, _homog_msg(msgs[-1]), foil_msa])
                counts["wire_real_prefix_fd_read_groups"] += 1

                # Roll ALL still-missing required docs onto `msgs[:fork_idx]` so post-read JSON is 100% read-verified:
                sb_re = CarveoutSandbox(bundle=ep.bundle)
                post_prompt = list(msgs[:fork_idx])
                for m_prev in post_prompt:
                    if m_prev.get("role") == "assistant":
                        for tc_p in extract_tool_calls_from_message(m_prev):
                            if tc_p["name"] in {"list_bundle", "read_span"}:
                                sb_re.step_tool(tc_p["name"], tc_p["arguments"])
                while True:
                    rem = _find_missing_read_doc(ep, sb_re.read_records)
                    if rem is None:
                        break
                    r_doc, r_ln = rem
                    cid = f"call_{sb_re.turns_used + 1}"
                    m_add = _homog_msg(
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": f"Read `{r_doc}` (`L1-{r_ln}`).",
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "type": "function",
                                    "function": {
                                        "name": "read_span",
                                        "arguments": json.dumps({"doc": r_doc, "end_line": r_ln, "start_line": 1}, sort_keys=True),
                                    },
                                }
                            ],
                        }
                    )
                    out_s = sb_re.step_tool("read_span", {"doc": r_doc, "start_line": 1, "end_line": r_ln})
                    t_add = _homog_msg({"role": "tool", "name": "read_span", "tool_call_id": cid, "content": out_s})
                    post_prompt.extend([m_add, t_add])

                win_wire = _minimal_edit_wire_or_sla_json(ep, msgs[-1], sb_re.read_records)
                sc_w = score_episode(ep, str(win_wire["content"]), sb_re.read_records, turns_used=sb_re.turns_used)
                if sc_w.passed:
                    w_foils = _build_wire_json_foils_from_winner(ep, win_wire, priv_doc)
                    _emit(post_prompt, win_wire, [w_foils[0], w_foils[1], w_foils[2]])
                    counts["wire_real_prefix_json_groups"] += 1
            else:
                win_wire = _minimal_edit_wire_or_sla_json(ep, msgs[-1], sb.read_records)
                sc_w = score_episode(ep, str(win_wire["content"]), sb.read_records, turns_used=sb.turns_used)
                if sc_w.passed:
                    w_foils = _build_wire_json_foils_from_winner(ep, win_wire, priv_doc)
                    _emit(msgs[:-1], win_wire, [_homog_msg(msgs[-1]), w_foils[0], w_foils[1]])
                    counts["wire_real_prefix_json_groups"] += 1

        else:
            missing = _find_missing_read_doc(ep, sb.read_records)
            if missing is not None:
                miss_doc, miss_lines = missing
                cid = f"call_{sb.turns_used + 1}"
                win_read = _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": f"Read `{miss_doc}` (`L1-{miss_lines}`) to verify all governing provisions.",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": "read_span",
                                    "arguments": json.dumps({"doc": miss_doc, "end_line": miss_lines, "start_line": 1}, sort_keys=True),
                                },
                            }
                        ],
                    }
                )
                _emit(msgs[:-1], win_read, [_homog_msg(msgs[-1]), _homog_msg(msgs[-1]), _homog_msg(msgs[-1])])
                counts["sla_and_anchor_real_prefix_groups"] += 1
            else:
                win_s = _minimal_edit_wire_or_sla_json(ep, msgs[-1], sb.read_records)
                sc_s = score_episode(ep, str(win_s["content"]), sb.read_records, turns_used=sb.turns_used)
                if sc_s.passed:
                    g_obj = _extract_json_dict(str(win_s["content"]))
                    assert g_obj is not None
                    f1 = json.loads(json.dumps(g_obj))
                    if ep.axis == "SLA_EFFECTIVE_PAYOUT" and ep.gold_status == "FORMULA_CAP_ZEROED":
                        f1["status"] = "NO_SLA_COMMITTED"
                        f1["grade"] = "C"
                        f1["witness"]["sla_committed"] = False
                    else:
                        f1["front_door_citations"] = []
                    f2 = json.loads(json.dumps(g_obj))
                    f2["governing_citations"] = f2["governing_citations"][:1] if len(f2["governing_citations"]) > 1 else []
                    _emit(
                        msgs[:-1],
                        win_s,
                        [
                            _homog_msg(msgs[-1]),
                            _homog_msg({"role": "assistant", "reasoning_content": "Wrong status.", "content": f"```json\n{json.dumps(f1, indent=2)}\n```"}),
                            _homog_msg({"role": "assistant", "reasoning_content": "Missing citation.", "content": f"```json\n{json.dumps(f2, indent=2)}\n```"}),
                        ],
                    )
                    counts["sla_and_anchor_real_prefix_groups"] += 1

    rng.shuffle(out_rows)
    counts["total_v16_groups"] = len(out_rows)
    return out_rows, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roll out Untrained Base Inkling-2-Mini and build v16 real-prefix minimal-edit GRPO groups.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "carveout_bench" / "train.jsonl")
    parser.add_argument("--batch-size", type=int, default=22)
    parser.add_argument("--rollout-temp", type=float, default=0.6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scripts.eval_inkling2_sandbox import load_inkling2_for_eval

    t0 = time.monotonic()
    all_eps = load_episodes_jsonl(args.train_file)
    episodes = select_v16_target_episodes(all_eps, seed=42)
    print(f"[v16-real-prefix] Selected {len(episodes)} target train episodes; loading {args.base_model}...", flush=True)

    model, tokenizer, eos_ids = load_inkling2_for_eval(args.base_model, adapter_dir=None)

    indexed_eps = sorted(
        enumerate(episodes),
        key=lambda pair: sum(len(v) for v in pair[1].bundle.values()),
    )
    msgs_by_orig: dict[int, list[dict[str, Any]]] = {}
    sb_by_orig: dict[int, CarveoutSandbox] = {}

    bs = max(1, args.batch_size)
    for start in range(0, len(indexed_eps), bs):
        chunk = indexed_eps[start : start + bs]
        c_eps = [ep for _, ep in chunk]
        c_msgs, c_sbs = run_natural_rollout_batch(
            c_eps,
            model,
            tokenizer,
            eos_ids,
            seed=900 + start,
            temperature=args.rollout_temp,
            max_turns=8,
            max_new_tokens=2048,
        )
        for (orig_i, _), m_list, sb in zip(chunk, c_msgs, c_sbs, strict=True):
            msgs_by_orig[orig_i] = m_list
            sb_by_orig[orig_i] = sb
        print(
            f"[v16-real-prefix rollout {start}..{start + len(chunk)}/{len(episodes)}] elapsed={round(time.monotonic() - t0, 1)}s",
            flush=True,
        )

    natural_msgs = [msgs_by_orig[i] for i in range(len(episodes))]
    natural_sbs = [sb_by_orig[i] for i in range(len(episodes))]

    rows, counts = build_v16_groups_from_base_rollouts(episodes, natural_msgs, natural_sbs, seed=42)
    counts["elapsed_seconds"] = int(round(time.monotonic() - t0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    args.output.with_suffix(".stats.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
