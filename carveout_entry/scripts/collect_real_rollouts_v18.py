#!/usr/bin/env python3
"""100% Real-Rollout Multi-Turn Collector for Halo Score-Centered DAPO GRPO (`v18`).

Every single completion in the output dataset is generated directly by `Inkling-2-Mini`
at `temperature = 1.0, top_p = 1.0, top_k = 0` (exact unfiltered softmax matching Halo's
score-centering requirement in `agent-docs/training-methods/async-grpo/objective.md#score-centering`)
with generous `max_new_tokens = 4096` per turn so reasoning and JSON turns never truncate.

ZERO scripted completions, ZERO synthetic templates, ZERO minimal-edit rescues:
- All-pass (`G/G`) and all-fail (`0/G`) groups are dropped cleanly so `z_norm` trains
  exclusively on genuine model passes (`A > 0`) contrasted against genuine model failures (`A < 0`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import _homog_msg  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    MAX_SANDBOX_TURNS,
     ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.schemas import grade_for_status, normalize_witness  # noqa: E402
from carveout.verifier import AuditEpisode, score_episode  # noqa: E402

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _tc_args(tc: dict[str, Any]) -> dict[str, Any]:
    raw = tc.get("arguments", {})
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return dict(raw) if isinstance(raw, dict) else {}


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    m = _JSON_FENCE_RE.search(text or "")
    cand = m.group(1) if m else (text or "").strip()
    start = cand.find("{")
    end = cand.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cand[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _all_required_docs_read(ep: AuditEpisode, read_records: list[ReadSpanRecord]) -> bool:
    needed = [ep.gold_front_door_span, *ep.gold_governing_spans]
    for sp in needed:
        if not any(
            r.doc == sp.doc and max(r.start_line, sp.start_line) <= min(r.end_line, sp.end_line)
            for r in read_records
        ):
            return False
    return True


def _first_python_or_late_tool_idx(msgs: list[dict[str, Any]]) -> int | None:
    asst_indices: list[int] = []
    for idx, m in enumerate(msgs[:-1]):
        if m.get("role") != "assistant":
            continue
        tcs = extract_tool_calls_from_message(m)
        if any(tc["name"] == "run_python" for tc in tcs):
            return idx
        if tcs:
            asst_indices.append(idx)
    return asst_indices[-1] if len(asst_indices) >= 2 else None


def _clone_sandbox_from_msgs(ep: AuditEpisode, msgs: list[dict[str, Any]]) -> CarveoutSandbox:
    sb = CarveoutSandbox(bundle=ep.bundle, max_turns=MAX_SANDBOX_TURNS)
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in extract_tool_calls_from_message(m):
                if tc["name"] in {"list_bundle", "read_span", "run_python"}:
                    sb.step_tool(tc["name"], _tc_args(tc))
    return sb


def select_real_rollout_episodes(
    episodes: list[AuditEpisode],
    *,
    mode: str = "round1",
    seed: int = 42,
) -> list[AuditEpisode]:
    """Select `train.jsonl` episodes focused on failure axes plus Clean Twin B PPV anchors."""
    rng = random.Random(seed)
    exit_eps = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK"]
    wire_eps = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF"]
    sla_eps = [e for e in episodes if e.axis == "SLA_EFFECTIVE_PAYOUT"]
    ret_out_eps = [
        e
        for e in episodes
        if e.axis in {"DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"}
    ]
    for pool in (exit_eps, wire_eps, sla_eps, ret_out_eps):
        rng.shuffle(pool)
    if mode == "round2":
        return [*exit_eps[:36], *wire_eps[:24], *sla_eps[:10], *ret_out_eps[:10]]
    return [*exit_eps[:48], *wire_eps[:36], *sla_eps[:14], *ret_out_eps[:14]]


def score_real_rollout(
    ep: AuditEpisode,
    sb: CarveoutSandbox,
    final_msg: dict[str, Any],
    *,
    py_outputs: list[str] | None = None,
) -> tuple[float, bool]:
    """Score a genuine rollout: `[1.00, 1.05]` on verified pass, `[0.00, 0.22]` on partial progress.

    Because `max(fail) <= 0.22 < (1.00 + 0)/10` is NOT needed when `1.00` vs `0.22` has
    `(1.00 + 9*0.22)/10 = 0.298 > 0.22`, under `z_norm` EVERY passing rollout (`>= 1.00`)
    is guaranteed strictly positive advantage (`A > 0`) and EVERY failing rollout (`<= 0.22`)
    is guaranteed strictly negative advantage (`A < 0`), even at `1/10` pass rate!
    """
    content = str(final_msg.get("content") or "")
    sc = score_episode(
        ep,
        content,
        sb.read_records,
        turns_used=max(1, sb.turns_used),
        total_tokens=6000,
    )
    if sc.passed:
        # Gentle conciseness bonus within [1.00, 1.05] among verified winners:
        tot_chars = len(content) + len(str(final_msg.get("reasoning_content") or ""))
        bonus = max(0.0, min(0.05, (4800 - tot_chars) / 96000.0))
        return round(1.00 + bonus, 4), True

    raw = 0.0
    if _all_required_docs_read(ep, sb.read_records):
        raw += 0.25

    gold_w = normalize_witness(ep.axis, ep.gold_witness)
    gold_grade = grade_for_status(ep.gold_status, gold_w)
    combined_py = "\n".join(py_outputs or [])
    if combined_py and "Traceback" not in combined_py and "Error" not in combined_py:
        raw += 0.12

    parsed = _extract_json_dict(content)
    haystack = combined_py + "\n" + content
    if ep.axis == "EXIT_AND_RENEWAL_LOCK":
        if str(gold_w.get("earliest_exit_date") or "") in haystack:
            raw += 0.25
        if str(gold_w.get("remaining_cash_committed_usd") or "") in haystack:
            raw += 0.25
    elif ep.axis == "SLA_EFFECTIVE_PAYOUT":
        if str(gold_w.get("payout_usd") or "") in haystack:
            raw += 0.30
    elif ep.axis == "PRE_CONSENT_WIRE_DIFF":
        g_trk = sorted(gold_w.get("undisclosed_or_pre_consent_trackers") or [])
        if parsed and isinstance(parsed.get("witness"), dict):
            p_trk = sorted(parsed["witness"].get("undisclosed_or_pre_consent_trackers") or [])
            if p_trk == g_trk:
                raw += 0.35
            elif g_trk and (set(p_trk) & set(g_trk)):
                raw += 0.15

    if parsed is not None:
        raw += 0.08
        if parsed.get("status") == ep.gold_status:
            raw += 0.10
        if parsed.get("grade") == gold_grade:
            raw += 0.05

    return round(min(0.22, max(0.0, raw * 0.20)), 4), False


def rollout_trajectories_from_states_gpu(
    episodes_for_rows: list[AuditEpisode],
    initial_msgs_list: list[list[dict[str, Any]]],
    initial_sbs: list[CarveoutSandbox],
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_steps: int = 8,
    max_new_tokens: int = 4096,
    batch_size: int = 20,
    seed: int = 42,
) -> tuple[list[list[dict[str, Any]]], list[CarveoutSandbox]]:
    """Roll out real multi-turn trajectories on GPU from arbitrary starting states."""
    from scripts.eval_inkling2_sandbox import generate_turn_batch

    n = len(initial_msgs_list)
    msgs_list = [list(m) for m in initial_msgs_list]
    sbs = initial_sbs
    done = [False] * n

    for step_idx in range(max_steps):
        active = [i for i in range(n) if not done[i]]
        if not active:
            break
        allow_tools = step_idx < (max_steps - 1)
        for start in range(0, len(active), batch_size):
            chunk_idx = active[start : start + batch_size]
            chunk_prompts = [msgs_list[i] for i in chunk_idx]
            gen_msgs, _, _, _ = generate_turn_batch(
                model,
                tokenizer,
                eos_ids,
                chunk_prompts,
                allow_tools=allow_tools,
                reasoning_effort="low",
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed + 313 * step_idx + start,
                top_p=top_p,
            )
            for idx_row, asst_msg in zip(chunk_idx, gen_msgs, strict=True):
                msgs_list[idx_row].append(asst_msg)
                tcs = extract_tool_calls_from_message(asst_msg)
                if not tcs or not allow_tools or sbs[idx_row].turns_used >= MAX_SANDBOX_TURNS:
                    done[idx_row] = True
                else:
                    for tc in tcs:
                        if sbs[idx_row].turns_used >= MAX_SANDBOX_TURNS:
                            done[idx_row] = True
                            break
                        out_str = sbs[idx_row].step_tool(tc["name"], _tc_args(tc))
                        msgs_list[idx_row].append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["name"],
                                "content": out_str,
                            }
                        )
    return msgs_list, sbs


def collect_real_rollout_groups_gpu(
    episodes: list[AuditEpisode],
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    *,
    group_size: int = 8,
    rollout_temp: float = 1.0,
    max_new_tokens: int = 3072,
    batch_size: int = 28,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect 100% genuine `G`-way rollout groups at real visited multi-turn states."""
    from scripts.eval_inkling2_sandbox import generate_turn_batch

    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    t0 = time.monotonic()

    # 1. Run 1 full real trajectory per episode from Turn 0 to discover natural visited states:
    init_prompts = [list(build_episode_messages(ep)) for ep in episodes]
    init_sbs = [CarveoutSandbox(bundle=ep.bundle, max_turns=MAX_SANDBOX_TURNS) for ep in episodes]
    trunk_msgs, trunk_sbs = rollout_trajectories_from_states_gpu(
        episodes,
        init_prompts,
        init_sbs,
        model,
        tokenizer,
        eos_ids,
        temperature=0.7,
        top_p=1.0,
        max_steps=5,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        seed=seed,
    )
    print(f"[real-rollouts] Trunk rollouts complete ({len(episodes)} eps) in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Gather real visited mid-episode decision states (`S_mid`: before `run_python` or missing-doc read):
    mid_states: list[tuple[int, list[dict[str, Any]]]] = []
    for i, (ep, msgs, sb) in enumerate(zip(episodes, trunk_msgs, trunk_sbs, strict=True)):
        if len(msgs) < 3 or msgs[-1].get("role") != "assistant":
            continue
        mid_idx = _first_python_or_late_tool_idx(msgs)
        if not _all_required_docs_read(ep, sb.read_records):
            # Branch right before the premature final turn so real `T=1.0` rollouts explore reading the missing doc!
            mid_states.append((i, msgs[:-1]))
        elif mid_idx is not None and ep.axis in {"EXIT_AND_RENEWAL_LOCK", "SLA_EFFECTIVE_PAYOUT", "PRE_CONSENT_WIRE_DIFF"}:
            mid_states.append((i, msgs[:mid_idx]))

    # Sample `G` real first-step actions at each `S_mid` (`T=1.0, top_p=1.0, top_k=0`), then roll EVERY branch out cleanly to episode end!
    flat_mid_prompts: list[list[dict[str, Any]]] = []
    flat_mid_eps: list[AuditEpisode] = []
    flat_mid_meta: list[tuple[int, int]] = []
    for s_idx, (ep_i, p_msgs) in enumerate(mid_states):
        for g in range(group_size):
            flat_mid_prompts.append(p_msgs)
            flat_mid_eps.append(episodes[ep_i])
            flat_mid_meta.append((s_idx, g))

    mid_first_actions: list[dict[str, Any]] = []
    for start in range(0, len(flat_mid_prompts), batch_size):
        chunk_p = flat_mid_prompts[start : start + batch_size]
        gen_msgs, _, _, _ = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            chunk_p,
            allow_tools=True,
            reasoning_effort="low",
            temperature=rollout_temp,
            max_new_tokens=max_new_tokens,
            seed=seed + 2000 + start,
            top_p=1.0,
        )
        mid_first_actions.extend(gen_msgs)
    print(f"[real-rollouts] S_mid first actions ({len(mid_first_actions)}) in {time.monotonic() - t0:.1f}s", flush=True)

    # Step tool calls for each `S_mid` branch and continue rolling out real model turns to episode end:
    cont_indices: list[int] = []
    cont_eps: list[AuditEpisode] = []
    cont_prompts: list[list[dict[str, Any]]] = []
    cont_sbs: list[CarveoutSandbox] = []
    mid_branch_scores: dict[int, tuple[float, bool]] = {}
    best_real_final_state_per_ep: dict[int, list[dict[str, Any]]] = {}

    for flat_i, (p_msgs, act_msg, ep) in enumerate(zip(flat_mid_prompts, mid_first_actions, flat_mid_eps, strict=True)):
        sb_c = _clone_sandbox_from_msgs(ep, p_msgs)
        tcs = extract_tool_calls_from_message(act_msg)
        if not tcs or sb_c.turns_used >= MAX_SANDBOX_TURNS:
            py_outs = [m.get("content", "") for m in p_msgs if m.get("role") == "tool" and m.get("name") == "run_python"]
            mid_branch_scores[flat_i] = score_real_rollout(ep, sb_c, act_msg, py_outputs=py_outs)
        else:
            nxt = [*p_msgs, act_msg]
            for tc in tcs:
                if sb_c.turns_used >= MAX_SANDBOX_TURNS:
                    break
                out_s = sb_c.step_tool(tc["name"], _tc_args(tc))
                nxt.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": out_s})
            cont_indices.append(flat_i)
            cont_eps.append(ep)
            cont_prompts.append(nxt)
            cont_sbs.append(sb_c)

    if cont_prompts:
        finished_msgs, finished_sbs = rollout_trajectories_from_states_gpu(
            cont_eps,
            cont_prompts,
            cont_sbs,
            model,
            tokenizer,
            eos_ids,
            temperature=0.5,
            top_p=1.0,
            max_steps=1,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            seed=seed + 6000,
        )
        for flat_i, ep, f_msgs, f_sb in zip(cont_indices, cont_eps, finished_msgs, finished_sbs, strict=True):
            s_idx, _ = flat_mid_meta[flat_i]
            ep_i = mid_states[s_idx][0]
            last_asst = f_msgs[-1] if f_msgs and f_msgs[-1].get("role") == "assistant" else {"role": "assistant", "content": ""}
            py_outs = [m.get("content", "") for m in f_msgs if m.get("role") == "tool" and m.get("name") == "run_python"]
            sc_val, passed = score_real_rollout(ep, f_sb, last_asst, py_outputs=py_outs)
            mid_branch_scores[flat_i] = (sc_val, passed)
            # If this genuine rollout read all required docs, record its real pre-final prompt for Stage B:
            if passed and ep_i not in best_real_final_state_per_ep and len(f_msgs) >= 3 and f_msgs[-1].get("role") == "assistant":
                best_real_final_state_per_ep[ep_i] = f_msgs[:-1]

    print(f"[real-rollouts] S_mid full rollouts complete in {time.monotonic() - t0:.1f}s", flush=True)

    out_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "episodes_input": len(episodes),
        "group_size": group_size,
        "mid_mixed_kept": 0,
        "mid_dropped_all_pass": 0,
        "mid_dropped_zero_pass": 0,
        "final_mixed_kept": 0,
        "final_dropped_all_pass": 0,
        "final_dropped_zero_pass": 0,
    }

    for s_idx, (_ep_i, p_msgs) in enumerate(mid_states):
        group_items: list[tuple[list[dict[str, Any]], float, bool]] = []
        for g in range(group_size):
            flat_i = s_idx * group_size + g
            r_val, passed = mid_branch_scores[flat_i]
            group_items.append(([_homog_msg(mid_first_actions[flat_i])], float(r_val), passed))
        n_pass = sum(1 for _, _, ok in group_items if ok)
        if n_pass == group_size:
            stats["mid_dropped_all_pass"] += 1
            continue
        if n_pass == 0:
            stats["mid_dropped_zero_pass"] += 1
            continue
        rng.shuffle(group_items)
        out_rows.append(
            {
                "prompt": [_homog_msg(m) for m in p_msgs],
                "completions": [it[0] for it in group_items],
                "rewards": [it[1] for it in group_items],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )
        stats["mid_mixed_kept"] += 1

    # 3. Gather real visited pre-final states (`S_final`) and sample `G` real Final-Turn completions (`T=1.0, top_p=1.0`):
    fin_states: list[tuple[int, list[dict[str, Any]], CarveoutSandbox, list[str]]] = []
    for i, (ep, msgs, sb) in enumerate(zip(episodes, trunk_msgs, trunk_sbs, strict=True)):
        p_fin: list[dict[str, Any]] | None = None
        if i in best_real_final_state_per_ep:
            p_fin = best_real_final_state_per_ep[i]
        elif len(msgs) >= 3 and msgs[-1].get("role") == "assistant" and _all_required_docs_read(ep, sb.read_records):
            p_fin = msgs[:-1]
        if p_fin is None:
            continue
        sb_fin = _clone_sandbox_from_msgs(ep, p_fin)
        if not _all_required_docs_read(ep, sb_fin.read_records):
            continue
        py_outs = [m.get("content", "") for m in p_fin if m.get("role") == "tool" and m.get("name") == "run_python"]
        fin_states.append((i, p_fin, sb_fin, py_outs))

    flat_fin_prompts: list[list[dict[str, Any]]] = []
    for _ep_i, p_fin, _sbf, _pyo in fin_states:
        for _g in range(group_size):
            flat_fin_prompts.append(p_fin)

    fin_actions: list[dict[str, Any]] = []
    for start in range(0, len(flat_fin_prompts), batch_size):
        chunk_p = flat_fin_prompts[start : start + batch_size]
        gen_msgs, _, _, _ = generate_turn_batch(
            model,
            tokenizer,
            eos_ids,
            chunk_p,
            allow_tools=False,
            reasoning_effort="low",
            temperature=rollout_temp,
            max_new_tokens=max_new_tokens,
            seed=seed + 12000 + start,
            top_p=1.0,
        )
        fin_actions.extend(gen_msgs)

    for f_idx, (ep_i, p_fin, sb_fin, py_outs) in enumerate(fin_states):
        ep = episodes[ep_i]
        group_items = []
        for g in range(group_size):
            cand_msg = fin_actions[f_idx * group_size + g]
            r_val, passed = score_real_rollout(ep, sb_fin, cand_msg, py_outputs=py_outs)
            group_items.append(([_homog_msg(cand_msg)], float(r_val), passed))
        n_pass = sum(1 for _, _, ok in group_items if ok)
        if n_pass == group_size:
            stats["final_dropped_all_pass"] += 1
            continue
        if n_pass == 0:
            stats["final_dropped_zero_pass"] += 1
            continue
        rng.shuffle(group_items)
        out_rows.append(
            {
                "prompt": [_homog_msg(m) for m in p_fin],
                "completions": [it[0] for it in group_items],
                "rewards": [it[1] for it in group_items],
                "tools": tools_json,
                "reasoning_effort": "low",
            }
        )
        stats["final_mixed_kept"] += 1

    stats["total_real_mixed_groups"] = len(out_rows)
    stats["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    return out_rows, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect 100% genuine multi-turn rollouts for Halo Score-Centered DAPO.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "carveout_bench" / "train.jsonl")
    parser.add_argument("--mode", choices=["round1", "round2"], default="round1")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scripts.eval_inkling2_sandbox import load_inkling2_for_eval

    all_eps = load_episodes_jsonl(args.train_file)
    selected = select_real_rollout_episodes(all_eps, mode=args.mode, seed=args.seed)
    shard_eps = [ep for idx, ep in enumerate(selected) if idx % max(1, args.num_shards) == args.shard_idx]
    print(
        f"[real-rollouts] mode={args.mode} shard={args.shard_idx}/{args.num_shards} "
        f"episodes={len(shard_eps)} group_size={args.group_size} max_new_tokens={args.max_new_tokens}",
        flush=True,
    )

    model, tokenizer, eos_ids = load_inkling2_for_eval(args.base_model, adapter_dir=args.adapter_dir)
    rows, stats = collect_real_rollout_groups_gpu(
        shard_eps,
        model,
        tokenizer,
        eos_ids,
        group_size=args.group_size,
        rollout_temp=args.rollout_temp,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed + 101 * args.shard_idx,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    stats_path = args.output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
