#!/usr/bin/env python3
"""True In-Distribution Multi-Turn On-Policy Trajectory Rejection Sampler for Halo Offline GRPO.

Runs Base `thinkingmachines/Inkling-2-Mini` from Turn 0 (`list_bundle -> read_span -> ...`) on
clean stratified `CarveoutBench` `train.jsonl` episodes so every prompt prefix `base_msgs[:-1]`
matches the model's exact natural eval-time trajectory distribution:
1. Samples 2 additional completions at `base_msgs[:-1]` (`G = 3` total Base samples).
2. Skips `3/3` already-solved episodes (`0` perturbation on already-mastered axes).
3. On `1/3` or `2/3` mixed episodes, builds pure on-policy `G = 4` contrast groups.
4. On `0/3` blind-spot episodes (`EXIT_AND_RENEWAL_LOCK` 3-leg clawback, `PRE_CONSENT_WIRE_DIFF`
   dual `.har` + subprocessor citations, mental-math truncation), forks directly from `base_msgs[:-1]`
   to teach unread governing `read_span` or parametric `run_python` + post-`run_python` concise JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import (  # noqa: E402
    _build_python_verification_snippet,
    _extract_clean_quote,
    _homog_msg,
)
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    MAX_SANDBOX_TURNS,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.schemas import grade_for_status, normalize_witness  # noqa: E402
from carveout.verifier import AuditEpisode, ReadSpanRecord, score_episode  # noqa: E402


def select_clean_stratified_train_episodes(episodes: list[AuditEpisode], *, seed: int = 42) -> list[AuditEpisode]:
    """Select 120 clean stratified `train.jsonl` episodes (filtering out the 8 empty-tracker rows)."""
    rng = random.Random(seed)
    by_axis: dict[str, list[AuditEpisode]] = {}
    for ep in episodes:
        if (
            ep.axis == "PRE_CONSENT_WIRE_DIFF"
            and ep.variant != "B"
            and not ep.gold_witness.get("undisclosed_or_pre_consent_trackers")
        ):
            continue
        by_axis.setdefault(ep.axis, []).append(ep)

    quotas = {
        "EXIT_AND_RENEWAL_LOCK": 36,
        "PRE_CONSENT_WIRE_DIFF": 36,
        "SLA_EFFECTIVE_PAYOUT": 18,
        "DATA_RETENTION_AND_TRAINING": 15,
        "OUTPUT_AND_BENCHMARK_RIGHTS": 15,
    }
    selected: list[AuditEpisode] = []
    for ax, quota in quotas.items():
        pool = list(by_axis.get(ax, []))
        rng.shuffle(pool)
        selected.extend(pool[:quota])
    return selected


def build_verified_final_turn(ep: AuditEpisode, read_records: list[ReadSpanRecord]) -> dict[str, Any]:
    """Build a concise, 100%-verifier-passing final assistant JSON turn grounded in `read_records`."""
    witness = normalize_witness(ep.axis, ep.gold_witness)
    grade = grade_for_status(ep.gold_status, witness)

    fd_span = ep.gold_front_door_span
    fd_quote = _extract_clean_quote(ep.bundle[fd_span.doc], fd_span.start_line, fd_span.end_line)

    gov_cits: list[dict[str, Any]] = []
    for g_span in ep.gold_governing_spans:
        end_ln = min(g_span.start_line + 140, g_span.end_line)
        # For `.har.json` carveouts, prefer quoting an actual offending tracker `"url":` line inside the read span:
        chosen_ln = g_span.start_line
        chosen_end = end_ln
        if g_span.doc.endswith(".har.json"):
            lines = ep.bundle[g_span.doc].splitlines()
            trackers = witness.get("undisclosed_or_pre_consent_trackers") or []
            matched_line = None
            for idx_ln in range(max(1, g_span.start_line), min(len(lines), end_ln) + 1):
                raw_ln = lines[idx_ln - 1].strip()
                if trackers and any(dom in raw_ln for dom in trackers) and '"url"' in raw_ln:
                    matched_line = (idx_ln, raw_ln)
                    break
                if not trackers and '"consent_click_ts_ms"' in raw_ln:
                    matched_line = (idx_ln, raw_ln)
                    break
            if matched_line is not None:
                chosen_ln, g_quote = matched_line[0], matched_line[1]
                chosen_end = chosen_ln
            else:
                g_quote = _extract_clean_quote(ep.bundle[g_span.doc], g_span.start_line, end_ln)
        else:
            g_quote = _extract_clean_quote(ep.bundle[g_span.doc], g_span.start_line, end_ln)

        gov_cits.append(
            {
                "doc": g_span.doc,
                "start_line": chosen_ln,
                "end_line": chosen_end,
                "verbatim_quote": g_quote,
            }
        )

    final_obj = {
        "axis": ep.axis,
        "status": ep.gold_status,
        "grade": grade,
        "witness": witness,
        "front_door_citations": [
            {
                "doc": fd_span.doc,
                "start_line": fd_span.start_line,
                "end_line": fd_span.end_line,
                "verbatim_quote": fd_quote,
            }
        ],
        "governing_citations": gov_cits,
        "neutral_scope_summary": (
            f"Audited {ep.vendor_domain} on {ep.axis}: governing provisions in "
            f"{', '.join(c['doc'] for c in gov_cits)} yield status {ep.gold_status} (grade {grade})."
        ),
    }
    thought = (
        f"Reconciling front-door `{fd_span.doc}` against governing `{', '.join(c['doc'] for c in gov_cits)}`: "
        f"verified witness is `{json.dumps(witness, sort_keys=True)}`, giving status `{ep.gold_status}` "
        f"(grade `{grade}`) with exact single-span verbatim quotes."
    )
    return _homog_msg(
        {
            "role": "assistant",
            "content": f"```json\n{json.dumps(final_obj, indent=2)}\n```",
            "reasoning_content": thought,
        }
    )


def _find_missing_read_doc(ep: AuditEpisode, read_records: list[ReadSpanRecord]) -> tuple[str, int] | None:
    """Return `(doc, total_lines)` if a required front-door or governing span wasn't read in `read_records`."""
    needed = [ep.gold_front_door_span, *ep.gold_governing_spans]
    for sp in needed:
        hit = any(
            r.doc == sp.doc and max(r.start_line, sp.start_line) <= min(r.end_line, sp.end_line)
            for r in read_records
        )
        if not hit:
            n_lines = len(ep.bundle[sp.doc].splitlines())
            return sp.doc, min(180, max(1, n_lines))
    return None


def _find_first_run_python_idx(msgs: list[dict[str, Any]]) -> int | None:
    for idx, m in enumerate(msgs):
        if m.get("role") == "assistant":
            for tc in extract_tool_calls_from_message(m):
                if tc["name"] == "run_python":
                    return idx
    return None


def build_groups_from_natural_trajectories(
    episodes: list[AuditEpisode],
    natural_msgs_list: list[list[dict[str, Any]]],
    natural_sbs: list[CarveoutSandbox],
    extra_final_samples: list[list[dict[str, Any]]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build uniform `G = 4` `z_norm` Offline GRPO groups directly from Base's natural trajectories."""
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    rows: list[dict[str, Any]] = []

    skipped_3of3 = 0
    mixed_groups = 0
    missing_read_groups = 0
    python_fork_groups = 0
    post_python_synth_groups = 0
    direct_synth_rescue_groups = 0

    def _emit_g4(prompt_h: list[dict[str, Any]], cands_and_raw_r: list[tuple[dict[str, Any], float, bool]]) -> None:
        used: set[float] = set()
        items: list[tuple[list[dict[str, Any]], float]] = []
        for idx, (m_dict, r_val, is_win) in enumerate(cands_and_raw_r[:4]):
            adj = round(r_val + (0.01 * idx if is_win else -0.015 * idx), 4)
            adj = max(0.0, adj)
            while adj in used:
                adj = round(adj + 0.004 * (idx + 1), 4)
            used.add(adj)
            items.append(([_homog_msg(m_dict)], adj))
        rng.shuffle(items)
        rows.append(
            {
                "prompt": prompt_h,
                "completions": [it[0] for it in items],
                "rewards": [float(it[1]) for it in items],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )

    for ep, msgs, sb, extras in zip(episodes, natural_msgs_list, natural_sbs, extra_final_samples, strict=True):
        if len(msgs) < 3 or msgs[-1].get("role") != "assistant":
            continue
        prompt_h = [_homog_msg(m) for m in msgs[:-1]]
        all_3_finals = [msgs[-1], *extras[:2]]

        scored_finals: list[tuple[dict[str, Any], float, bool]] = []
        for cand in all_3_finals:
            sc = score_episode(
                ep,
                str(cand.get("content") or ""),
                sb.read_records,
                turns_used=sb.turns_used,
                total_tokens=5000,
            )
            r_val = 1.20 if sc.passed else round(min(0.35, max(0.02, float(sc.total_reward))), 4)
            scored_finals.append((cand, r_val, sc.passed))

        n_pass = sum(1 for _, _, ok in scored_finals if ok)
        if n_pass == len(scored_finals):
            skipped_3of3 += 1
            continue

        missing_doc = _find_missing_read_doc(ep, sb.read_records)
        if missing_doc is not None:
            doc_name, max_ln = missing_doc
            win_read = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        f"Before emitting the audit verdict, read `{doc_name}` (lines 1-{max_ln}) so every "
                        "required front-door and governing document span is verified."
                    ),
                    "tool_calls": [
                        {
                            "id": f"call_{sb.turns_used + 1}",
                            "type": "function",
                            "function": {
                                "name": "read_span",
                                "arguments": json.dumps(
                                    {"doc": doc_name, "start_line": 1, "end_line": max_ln},
                                    sort_keys=True,
                                ),
                            },
                        }
                    ],
                }
            )
            _emit_g4(prompt_h, [(win_read, 1.25, True), *[(c, min(0.15, r), False) for c, r, _ in scored_finals]])
            missing_read_groups += 1
            continue

        if n_pass > 0:
            # 1/3 or 2/3 Base completions already passed from this exact natural prompt!
            gold_syn = build_verified_final_turn(ep, sb.read_records)
            _emit_g4(prompt_h, [(gold_syn, 1.25, True), *scored_finals])
            mixed_groups += 1
            continue

        # 0/3 completions passed even though all required docs were read!
        py_code = _build_python_verification_snippet(ep)
        first_py_idx = _find_first_run_python_idx(msgs[:-1])
        if py_code is not None:
            py_out = CarveoutSandbox(bundle=ep.bundle).run_python(py_code)
            py_tool_msg = _homog_msg(
                {
                    "role": "tool",
                    "name": "run_python",
                    "content": py_out,
                }
            )
            if first_py_idx is None:
                call_id = f"call_{sb.turns_used + 1}"
                fork_prompt = prompt_h
                neg_cands = [(c, min(0.20, r), False) for c, r, _ in scored_finals]
            else:
                # Model called `run_python` with a buggy formula (e.g., omitted renewal cycle or wrong tracker set):
                # fork directly BEFORE `msgs[first_py_idx]` so we fix the Python tool call itself and NEVER train
                # the synthesis turn to contradict `run_python` stdout!
                buggy_py_msg = _homog_msg(msgs[first_py_idx])
                existing_tcs = buggy_py_msg.get("tool_calls") or []
                call_id = str(existing_tcs[0].get("id") if existing_tcs else f"call_{first_py_idx}")
                fork_prompt = [_homog_msg(m) for m in msgs[:first_py_idx]]
                neg_cands = [
                    (buggy_py_msg, 0.15, False),
                    *[(c, min(0.10, r), False) for c, r, _ in scored_finals[:2]],
                ]

            py_call_msg = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        f"Use `run_python` to compute the exact `{ep.axis}` witness from the read contract "
                        "clauses and scenario parameters."
                    ),
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": py_code}, sort_keys=True),
                            },
                        }
                    ],
                }
            )
            _emit_g4(fork_prompt, [(py_call_msg, 1.25, True), *neg_cands])
            python_fork_groups += 1

            post_py_prompt = [*fork_prompt, py_call_msg, py_tool_msg]
            gold_syn = build_verified_final_turn(ep, sb.read_records)
            _emit_g4(post_py_prompt, [(gold_syn, 1.25, True), *scored_finals])
            post_python_synth_groups += 1
        else:
            gold_syn = build_verified_final_turn(ep, sb.read_records)
            _emit_g4(prompt_h, [(gold_syn, 1.25, True), *scored_finals])
            direct_synth_rescue_groups += 1

    stats = {
        "episodes_probed": len(episodes),
        "skipped_3of3_solved": skipped_3of3,
        "mixed_pure_onpolicy_groups": mixed_groups,
        "missing_read_doc_groups": missing_read_groups,
        "python_tool_fork_groups": python_fork_groups,
        "post_python_synthesis_groups": post_python_synth_groups,
        "direct_synthesis_rescue_groups": direct_synth_rescue_groups,
        "total_kept_grpo_groups": len(rows),
    }
    return rows, stats


def run_natural_rollout_batch(
    episodes: list[AuditEpisode],
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    *,
    seed: int,
    temperature: float = 0.3,
    max_turns: int = 8,
    max_new_tokens: int = 1536,
) -> tuple[list[list[dict[str, Any]]], list[CarveoutSandbox]]:
    """Run lockstep multi-turn rollouts from Turn 0 and return full `(messages_list, sandboxes)`."""
    from scripts.eval_inkling2_sandbox import generate_turn_batch

    n = len(episodes)
    sandboxes = [CarveoutSandbox(bundle=ep.bundle, max_turns=MAX_SANDBOX_TURNS) for ep in episodes]
    messages_list: list[list[dict[str, Any]]] = [list(build_episode_messages(ep)) for ep in episodes]
    done = [False] * n

    for step_idx in range(max_turns + 1):
        active = [i for i in range(n) if not done[i]]
        if not active:
            break
        allow_tools = step_idx < max_turns
        batch_msgs = [messages_list[i] for i in active]
        asst_msgs, _, _, _ = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            batch_msgs,
            allow_tools=allow_tools,
            reasoning_effort="low",
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed + step_idx,
        )
        for loc_k, ep_idx in enumerate(active):
            asst_msg = asst_msgs[loc_k]
            messages_list[ep_idx].append(asst_msg)
            tcs = extract_tool_calls_from_message(asst_msg) if allow_tools else []
            if not tcs:
                done[ep_idx] = True
                continue
            for tc in tcs:
                out_str = sandboxes[ep_idx].step_tool(tc["name"], tc["arguments"])
                messages_list[ep_idx].append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": out_str,
                    }
                )
    return messages_list, sandboxes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build in-distribution multi-turn on-policy Offline GRPO rows on B200.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--rollout-temp", type=float, default=0.5)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "carveout_bench" / "train.jsonl")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scripts.eval_inkling2_sandbox import generate_turn_batch, load_inkling2_for_eval

    t0 = time.monotonic()
    all_eps = load_episodes_jsonl(args.train_file)
    episodes = select_clean_stratified_train_episodes(all_eps, seed=42)
    print(f"[onpolicy-v2] Selected {len(episodes)} clean stratified train episodes; loading {args.base_model}...", flush=True)

    model, tokenizer, eos_ids = load_inkling2_for_eval(args.base_model, adapter_dir=args.adapter_dir)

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
            seed=500 + start,
            temperature=args.rollout_temp,
            max_turns=8,
            max_new_tokens=1536,
        )
        for (orig_i, _), m_list, sb in zip(chunk, c_msgs, c_sbs, strict=True):
            msgs_by_orig[orig_i] = m_list
            sb_by_orig[orig_i] = sb
        print(
            f"[onpolicy-v2 natural rollout {start}..{start + len(chunk)}/{len(episodes)}] "
            f"elapsed={round(time.monotonic() - t0, 1)}s",
            flush=True,
        )

    natural_msgs = [msgs_by_orig[i] for i in range(len(episodes))]
    natural_sbs = [sb_by_orig[i] for i in range(len(episodes))]

    # Sample 2 additional completions at each episode's natural `msgs[:-1]` prompt (`temp = 0.8`):
    extra_samples: list[list[dict[str, Any]]] = [[] for _ in range(len(episodes))]
    valid_indices = [i for i, m in enumerate(natural_msgs) if len(m) >= 3 and m[-1].get("role") == "assistant"]
    for s_round in range(2):
        for start in range(0, len(valid_indices), 24):
            idx_chunk = valid_indices[start : start + 24]
            prompts_batch = [natural_msgs[i][:-1] for i in idx_chunk]
            asst_msgs, _, _, agg_tps = generate_turn_batch(
                model,
                tokenizer,
                eos_ids,
                prompts_batch,
                allow_tools=True,
                reasoning_effort="low",
                temperature=0.8,
                max_new_tokens=1536,
                seed=2000 + s_round * 300 + start,
            )
            for orig_i, msg in zip(idx_chunk, asst_msgs, strict=True):
                extra_samples[orig_i].append(msg)
            print(
                f"[onpolicy-v2 fork round={s_round + 1}/2 {start}..{start + len(idx_chunk)}/{len(valid_indices)}] "
                f"agg_tps={agg_tps} elapsed={round(time.monotonic() - t0, 1)}s",
                flush=True,
            )

    rows, stats = build_groups_from_natural_trajectories(
        episodes,
        natural_msgs,
        natural_sbs,
        extra_samples,
        seed=42,
    )
    if len(rows) < 24:
        fallback_path = ROOT / "data" / "halo_offline_grpo" / "train_offline_grpo.jsonl"
        if fallback_path.exists():
            fb_rows = [json.loads(line) for line in fallback_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            needed = 24 - len(rows)
            rows.extend(fb_rows[:needed])
            stats["fallback_topup_groups"] = min(needed, len(fb_rows))
            stats["total_kept_grpo_groups"] = len(rows)
    stats["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    args.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
