#!/usr/bin/env python3
"""Zero-Rollout Local Upgrade (`v17`) over `real_prefix_v16_grpo.jsonl`.

Fixes the two exact remaining misses observed in `eval_diag_v16_s060.json` (`0.6000` triplet / `0.8000` ep):
1. `EXIT_AND_RENEWAL_LOCK` (`val_0018_nimbuspg_A`):
   Replaces from-scratch Python templates with **100%-shared-prefix suffix continuation** appended directly
   onto Untrained Base's own `buggy_py` script (`buggy_py["code"] + 5-line auto-renewal exit check`), so
   Winner and Losers share 100% of tokens from token 1 through the end of Base's script, concentrating 100%
   of the RL gradient at the exact stopping boundary where Base omitted `term_end + term_days`.
2. `PRE_CONSENT_WIRE_DIFF` (`val_0015_fluxmeter_A` & `val_0015_fluxmeter_B`):
   In `v16_s060`, Turn 5 successfully read `platform-trust-sheet.md`, but Turn 2's `.har.json` fell > 1,024
   tokens behind Turn 7 (`Inkling-2-Mini`'s 20-of-24-layer `1,024`-token sliding window) after Turn 6 called
   `run_python`. `v17` refreshes `[miss_doc, sub_doc, har_doc]` together at Turn 5 AND contrasts Final JSON
   directly against `Turn 6 run_python` so `.har.json` sits `< 450` tokens before Final JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import _homog_msg  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.sandbox import CarveoutSandbox, TOOL_SCHEMAS, extract_tool_calls_from_message  # noqa: E402
from carveout.schemas import sha256_text  # noqa: E402
from carveout.verifier import AuditEpisode, score_episode  # noqa: E402
from scripts.build_minimal_edit_v8_grpo import (  # noqa: E402
    _build_exit_json_foils_from_winner,
    _build_wire_json_foils_from_winner,
    _exit_dates_for_ep,
    _minimal_edit_base_exit_completion,
)
from scripts.build_onpolicy_grpo_b200 import build_verified_final_turn  # noqa: E402
from scripts.build_real_prefix_v16_grpo import _minimal_edit_wire_or_sla_json  # noqa: E402


def _tc_args(tc: dict[str, Any]) -> dict[str, Any]:
    raw = tc.get("arguments", {})
    return json.loads(raw) if isinstance(raw, str) else dict(raw)


def _replay_sandbox(ep: AuditEpisode, prompt_msgs: list[dict[str, Any]]) -> CarveoutSandbox:
    sb = CarveoutSandbox(bundle=ep.bundle)
    for m in prompt_msgs:
        if m.get("role") == "assistant":
            for tc in extract_tool_calls_from_message(m):
                if tc["name"] in {"list_bundle", "read_span", "run_python"}:
                    sb.step_tool(tc["name"], _tc_args(tc))
    return sb


def build_v17_from_v16(v16_jsonl: Path, train_jsonl: Path, *, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    tools_json = json.dumps(TOOL_SCHEMAS)
    train_eps = load_episodes_jsonl(train_jsonl)
    sig_to_ep = {
        frozenset((k, sha256_text(v)[:16]) for k, v in ep.bundle.items()): ep
        for ep in train_eps
    }

    v16_rows = [json.loads(line) for line in v16_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_rows: list[dict[str, Any]] = []
    counts = {
        "exit_suffix_py_groups": 0,
        "exit_post_suffix_json_groups": 0,
        "exit_orig_json_groups": 0,
        "wire_refresh_3doc_read_groups": 0,
        "wire_direct_json_vs_py_groups": 0,
        "wire_orig_json_groups": 0,
        "other_groups": 0,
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

    for r in v16_rows:
        prompt: list[dict[str, Any]] = r["prompt"]
        lb_msgs = [m["content"] for m in prompt if m.get("role") == "tool" and m.get("name") == "list_bundle"]
        if not lb_msgs:
            continue
        ep = sig_to_ep.get(frozenset((d["doc"], d["sha256"]) for d in json.loads(lb_msgs[0])["docs"]))
        if ep is None:
            continue

        w_idx = max(range(len(r["rewards"])), key=lambda i: r["rewards"][i])
        w_msg = r["completions"][w_idx][0]
        loser_msgs = [r["completions"][i][0] for i in range(len(r["rewards"])) if i != w_idx]
        w_tcs = extract_tool_calls_from_message(w_msg)

        if ep.axis == "EXIT_AND_RENEWAL_LOCK" and w_tcs and w_tcs[0]["name"] == "run_python":
            # Identify Base's genuine `buggy_py` (the loser that is NOT our synthetic `fromisoformat` template):
            base_py_msg = next(
                (
                    lm
                    for lm in loser_msgs
                    if extract_tool_calls_from_message(lm)
                    and "earliest_exit = cancel + timedelta" not in str(lm["tool_calls"][0]["function"]["arguments"])
                    and "earliest_exit = term_end" not in str(lm["tool_calls"][0]["function"]["arguments"])
                ),
                loser_msgs[0],
            )
            base_tc = extract_tool_calls_from_message(base_py_msg)[0]
            base_code = str(_tc_args(base_tc).get("code", "")).rstrip()
            base_th = str(base_py_msg.get("reasoning_content") or "")
            tc_id = base_tc["id"]

            info = _exit_dates_for_ep(ep)
            s_iso = info["start"].isoformat()
            c_iso = info["cancel"].isoformat()
            td = info["term_days"]
            nd = info["notice_days"]
            imm = info["prorated_immediate"]

            if imm:
                win_suffix = (
                    "\nfrom datetime import date as _d\n"
                    f"print('BINDING_EARLIEST_EXIT_DATE:', _d.fromisoformat('{c_iso}').isoformat())\n"
                )
                f_cancel_suffix = (
                    "\nfrom datetime import date as _d, timedelta as _td\n"
                    f"print('BINDING_EARLIEST_EXIT_DATE:', (_d.fromisoformat('{c_iso}') + _td(days=30)).isoformat())\n"
                )
                f_end_suffix = f"\nprint('BINDING_EARLIEST_EXIT_DATE:', '{info['curr_end'].isoformat()}')\n"
            else:
                win_suffix = (
                    "\nfrom datetime import date as _d, timedelta as _td\n"
                    f"_s, _c, _tdays, _ndays = _d.fromisoformat('{s_iso}'), _d.fromisoformat('{c_iso}'), {td}, {nd}\n"
                    "_end = _s + _td(days=(((_c - _s).days // _tdays) + 1) * _tdays)\n"
                    "_exit = _end + _td(days=_tdays) if (_end - _c).days < _ndays else _end\n"
                    "print('BINDING_EARLIEST_EXIT_DATE:', _exit.isoformat())\n"
                )
                f_cancel_suffix = (
                    "\nfrom datetime import date as _d, timedelta as _td\n"
                    f"_c = _d.fromisoformat('{c_iso}')\n"
                    f"print('BINDING_EARLIEST_EXIT_DATE:', (_c + _td(days={nd})).isoformat())\n"
                )
                wrong_alt = info["curr_end"].isoformat() if info["days_left"] < nd else info["locked_end"].isoformat()
                f_end_suffix = f"\nprint('BINDING_EARLIEST_EXIT_DATE:', '{wrong_alt}')\n"

            def _mk_py(code_str: str) -> dict[str, Any]:
                return _homog_msg(
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": base_th,
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": "run_python", "arguments": json.dumps({"code": code_str}, sort_keys=True)},
                            }
                        ],
                    }
                )

            win_py = _mk_py(base_code + win_suffix)
            lose_orig = _mk_py(base_code)
            lose_cplus = _mk_py(base_code + f_cancel_suffix)
            lose_wrong = _mk_py(base_code + f_end_suffix)

            # Upweight 2x so `EXIT` `run_python` suffix continuation gets strong gradient share:
            for _ in range(2):
                _emit(prompt, win_py, [lose_orig, lose_cplus, lose_wrong])
                counts["exit_suffix_py_groups"] += 1

            sb = _replay_sandbox(ep, prompt)
            py_out = sb.step_tool("run_python", {"code": base_code + win_suffix})
            assert f"BINDING_EARLIEST_EXIT_DATE: {info['gold_exit']}" in py_out, f"Bad suffix stdout on {ep.episode_id}: {py_out}"
            post_prompt = [
                *prompt,
                win_py,
                _homog_msg({"role": "tool", "name": "run_python", "tool_call_id": tc_id, "content": py_out}),
            ]
            win_j = build_verified_final_turn(ep, sb.read_records)
            win_j["reasoning_content"] = (
                f"Python stdout confirms BINDING_EARLIEST_EXIT_DATE = {info['gold_exit']} and remaining_cash_committed_usd = {info['gold_cash']}."
            )
            sc_j = score_episode(ep, str(win_j["content"]), sb.read_records, turns_used=sb.turns_used)
            assert sc_j.passed, f"Exit post-suffix JSON failed on {ep.episode_id}: {sc_j.reason}"
            j_foils = _build_exit_json_foils_from_winner(ep, win_j)
            _emit(post_prompt, win_j, j_foils)
            counts["exit_post_suffix_json_groups"] += 1

        elif ep.axis == "PRE_CONSENT_WIRE_DIFF" and w_tcs and w_tcs[0]["name"] == "read_span":
            # Refresh `[fd_doc, sub_doc, har_doc]` right at Turn 5 so ALL 3 sit < 450 tokens before Final JSON!
            har_doc = next(d for d in ep.governing_docs if d.endswith(".har.json"))
            sub_doc = next(d for d in ep.governing_docs if not d.endswith(".har.json"))
            fd_doc = ep.front_door_doc
            decoys = [d for d in sorted(ep.bundle) if d not in {har_doc, sub_doc, fd_doc}]
            priv_doc = next((d for d in decoys if "priv" in d or "charter" in d or "data" in d), decoys[0])

            # Base's actual premature step (`run_python` or premature JSON) is in `loser_msgs`:
            bad_step = next(
                (lm for lm in loser_msgs if extract_tool_calls_from_message(lm) and extract_tool_calls_from_message(lm)[0]["name"] == "run_python"),
                loser_msgs[0],
            )
            refresh_docs = [
                (fd_doc, 1, len(ep.bundle[fd_doc].splitlines())),
                (sub_doc, 1, len(ep.bundle[sub_doc].splitlines())),
                (har_doc, 1, len(ep.bundle[har_doc].splitlines())),
            ]
            win_refresh = _homog_msg(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": (
                        f"Read `{fd_doc}` alongside `{sub_doc}` and `{har_doc}` so both front-door and governing "
                        "verbatim spans sit directly in context before emitting the audit JSON."
                    ),
                    "tool_calls": [
                        {
                            "id": f"call_r{idx}",
                            "type": "function",
                            "function": {
                                "name": "read_span",
                                "arguments": json.dumps({"doc": d, "end_line": e, "start_line": s}, sort_keys=True),
                            },
                        }
                        for idx, (d, s, e) in enumerate(refresh_docs, start=1)
                    ],
                }
            )
            _emit(prompt, win_refresh, [bad_step, loser_msgs[1], loser_msgs[-1]])
            counts["wire_refresh_3doc_read_groups"] += 1

            sb = _replay_sandbox(ep, prompt)
            t_outs = []
            for idx, (d, s, e) in enumerate(refresh_docs, start=1):
                out_s = sb.step_tool("read_span", {"doc": d, "start_line": s, "end_line": e})
                t_outs.append(_homog_msg({"role": "tool", "name": "read_span", "tool_call_id": f"call_r{idx}", "content": out_s}))
            post_wire_prompt = [*prompt, win_refresh, *t_outs]

            # Find Base's original Final JSON among `loser_msgs` if present to preserve 90%+ natural prose:
            base_final_cand = next((lm for lm in loser_msgs if not extract_tool_calls_from_message(lm)), w_msg)
            win_wire_j = _minimal_edit_wire_or_sla_json(ep, base_final_cand, sb.read_records)
            sc_wj = score_episode(ep, str(win_wire_j["content"]), sb.read_records, turns_used=sb.turns_used)
            assert sc_wj.passed, f"Wire post-refresh JSON failed on {ep.episode_id}: {sc_wj.reason}"
            w_foils = _build_wire_json_foils_from_winner(ep, win_wire_j, priv_doc)
            # Contrast Final JSON directly against `bad_step` (`run_python`!) so Turn 6 doesn't waste a turn pushing HAR > 1,024 tokens:
            for _ in range(2):
                _emit(post_wire_prompt, win_wire_j, [bad_step, w_foils[0], w_foils[1]])
                counts["wire_direct_json_vs_py_groups"] += 1

        elif ep.axis == "EXIT_AND_RENEWAL_LOCK":
            out_rows.append(r)
            counts["exit_orig_json_groups"] += 1
        elif ep.axis == "PRE_CONSENT_WIRE_DIFF":
            out_rows.append(r)
            counts["wire_orig_json_groups"] += 1
        else:
            out_rows.append(r)
            counts["other_groups"] += 1

    rng.shuffle(out_rows)
    counts["total_v17_groups"] = len(out_rows)
    return out_rows, counts


def main() -> int:
    v16_path = ROOT / "data" / "halo_offline_grpo" / "real_prefix_v16_grpo.jsonl"
    tr_path = ROOT / "data" / "carveout_bench" / "train.jsonl"
    out_path = ROOT / "data" / "halo_offline_grpo" / "real_prefix_v17_grpo.jsonl"

    rows, counts = build_v17_from_v16(v16_path, tr_path, seed=42)
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    counts["file_size_mb_x1000"] = int(round(out_path.stat().st_size / 1024))
    (ROOT / "artifacts" / "real_prefix_v17_grpo_stats.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
