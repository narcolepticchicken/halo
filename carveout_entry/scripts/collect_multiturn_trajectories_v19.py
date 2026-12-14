#!/usr/bin/env python3
"""End-to-End Multi-Turn Sampled-Token Real Rollout Collector (`v19`).

Matches Halo Environmental GRPO's `train_on_sampled_tokens` + `expand_traj_to_rows` +
`balance_token_mass` architecture without any mid-episode truncation hacks:
1. Rolls out `G` independent, complete Turn-0 -> Terminal trajectories per episode from
   `Inkling-2-Mini` (`temperature=1.0, top_p=1.0, top_k=0`, `max_turns=9`, `max_new_tokens=2560`,
   `allow_tools=True` through Turn 8) — ZERO `max_steps=1` artificial cutoffs, so trajectories
   that take extra `read_span` or `run_python` turns succeed naturally.
2. Captures exact unpadded `prompt_ids` and sampled `completion_ids` directly from `model.generate`
   at every assistant turn (zero Jinja re-render drift, zero stripped prior-turn CoT mismatch,
   zero environment `tool` output tokens in `completion_ids`).
3. Oversamples `EXIT_AND_RENEWAL_LOCK` Variant A (`G=12`, missed-notice `term_end + renewal_term`)
   and enforces balanced `Variant A : Variant C : Variant B` caps at merge time so `term_end`
   never drowns out `term_end + renewal_term`.
4. Expands each mixed group (`1 <= n_pass <= G - 1`) into per-turn training rows carrying the
   trajectory's `z_norm` advantage scaled by Halo's symmetric `balance_token_mass` (`P_g == N_g`
   within every group `g` to `1e-7`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import json
from pathlib import Path
import random
import re
import sys
import time
import traceback
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    MAX_SANDBOX_TURNS,
    ReadSpanRecord,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
    parse_inkling2_raw_turn,
    parse_ministral3_raw_turn,
)
from carveout.schemas import grade_for_status, normalize_witness  # noqa: E402
from carveout.verifier import AuditEpisode, score_episode  # noqa: E402

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
STD_EPS = 1e-4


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
    s = cand.find("{")
    e = cand.rfind("}")
    if s == -1 or e <= s:
        return None
    try:
        obj = json.loads(cand[s : e + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _all_required_docs_read(ep: AuditEpisode, read_records: list[ReadSpanRecord]) -> bool:
    for sp in [ep.gold_front_door_span, *ep.gold_governing_spans]:
        if not any(
            r.doc == sp.doc and max(r.start_line, sp.start_line) <= min(r.end_line, sp.end_line)
            for r in read_records
        ):
            return False
    return True


def select_v19_episode_specs(
    episodes: list[AuditEpisode],
    *,
    seed: int = 42,
    max_episodes: int | None = None,
) -> list[tuple[AuditEpisode, int]]:
    """Return `(episode, group_size)` pairs targeting Base's failure modes with Variant-A oversampling."""
    rng = random.Random(seed)
    exit_a = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A"]
    exit_c = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "C"]
    exit_b = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "B"]
    wire_a = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "A"]
    wire_b = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "B"]
    wire_c = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "C"]
    sla_all = [e for e in episodes if e.axis == "SLA_EFFECTIVE_PAYOUT"]
    ret_out = [
        e
        for e in episodes
        if e.axis in {"DATA_RETENTION_AND_TRAINING", "OUTPUT_AND_BENCHMARK_RIGHTS"}
    ]
    for pool in (exit_a, exit_c, exit_b, wire_a, wire_b, wire_c, sla_all, ret_out):
        rng.shuffle(pool)

    specs: list[tuple[AuditEpisode, int]] = [
        *[(e, 16) for e in exit_a[:22]],
        *[(e, 8) for e in exit_c[:12]],
        *[(e, 8) for e in exit_b[:8]],
        *[(e, 8) for e in wire_a[:18]],
        *[(e, 8) for e in wire_b[:18]],
        *[(e, 8) for e in wire_c[:8]],
        *[(e, 8) for e in sla_all[:12]],
        *[(e, 8) for e in ret_out[:8]],
    ]
    # Interleave so all shards get an even mix of G=16 and G=8 episodes:
    rng.shuffle(specs)
    if max_episodes is not None:
        specs = specs[:max_episodes]
    return specs


def select_v20_episode_specs(
    episodes: list[AuditEpisode],
    *,
    seed: int = 1042,
    max_episodes: int | None = None,
) -> list[tuple[AuditEpisode, int]]:
    """Round-2 (`v20`) balanced 5-axis episode specs (`128` eps, `1,200` trajectories) rolled out from `v19`."""
    rng = random.Random(seed)
    exit_a = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A"]
    exit_c = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "C"]
    exit_b = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "B"]
    wire_a = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "A"]
    wire_b = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "B"]
    wire_c = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF" and e.variant == "C"]
    sla_all = [e for e in episodes if e.axis == "SLA_EFFECTIVE_PAYOUT"]
    ret_all = [e for e in episodes if e.axis == "DATA_RETENTION_AND_TRAINING"]
    out_all = [e for e in episodes if e.axis == "OUTPUT_AND_BENCHMARK_RIGHTS"]
    for pool in (exit_a, exit_c, exit_b, wire_a, wire_b, wire_c, sla_all, ret_all, out_all):
        rng.shuffle(pool)

    specs: list[tuple[AuditEpisode, int]] = [
        *[(e, 16) for e in exit_a[:22]],
        *[(e, 8) for e in exit_c[:10]],
        *[(e, 8) for e in exit_b[:6]],
        *[(e, 8) for e in wire_a[:16]],
        *[(e, 8) for e in wire_b[:16]],
        *[(e, 8) for e in wire_c[:8]],
        *[(e, 8) for e in sla_all[:22]],
        *[(e, 8) for e in ret_all[:20]],
        *[(e, 8) for e in out_all[:8]],
    ]
    rng.shuffle(specs)
    if max_episodes is not None:
        specs = specs[:max_episodes]
    return specs


def select_v21_episode_specs(
    episodes: list[AuditEpisode],
    *,
    seed: int = 2042,
    max_episodes: int | None = None,
) -> list[tuple[AuditEpisode, int]]:
    """Round-3 (`v21`) `G=8` specs on `train.jsonl` targeting written-contract `EXIT` + multi-page `TIER_GATED` variants (`0%` eval overlap)."""
    rng = random.Random(seed)
    exit_a = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "A"]
    exit_c = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "C"]
    exit_b = [e for e in episodes if e.axis == "EXIT_AND_RENEWAL_LOCK" and e.variant == "B"]
    ret_ac = [e for e in episodes if e.axis == "DATA_RETENTION_AND_TRAINING" and e.variant in {"A", "C"}]
    ret_b = [e for e in episodes if e.axis == "DATA_RETENTION_AND_TRAINING" and e.variant == "B"]
    out_ac = [e for e in episodes if e.axis == "OUTPUT_AND_BENCHMARK_RIGHTS" and e.variant in {"A", "C"}]
    out_b = [e for e in episodes if e.axis == "OUTPUT_AND_BENCHMARK_RIGHTS" and e.variant == "B"]
    sla_all = [e for e in episodes if e.axis == "SLA_EFFECTIVE_PAYOUT"]
    wire_all = [e for e in episodes if e.axis == "PRE_CONSENT_WIRE_DIFF"]
    for pool in (exit_a, exit_c, exit_b, ret_ac, ret_b, out_ac, out_b, sla_all, wire_all):
        rng.shuffle(pool)

    specs: list[tuple[AuditEpisode, int]] = [
        *[(e, 8) for e in exit_a[:20]],
        *[(e, 8) for e in exit_c[:10]],
        *[(e, 8) for e in exit_b[:6]],
        *[(e, 8) for e in ret_ac[:14]],
        *[(e, 8) for e in ret_b[:6]],
        *[(e, 8) for e in out_ac[:10]],
        *[(e, 8) for e in out_b[:4]],
        *[(e, 8) for e in sla_all[:8]],
        *[(e, 8) for e in wire_all[:6]],
    ]
    rng.shuffle(specs)
    if max_episodes is not None:
        specs = specs[:max_episodes]
    return specs


def select_ministral3_episode_specs(
    episodes: list[AuditEpisode],
    *,
    seed: int = 3042,
    max_episodes: int | None = None,
) -> list[tuple[AuditEpisode, int]]:
    """Balanced Clean-Twin (`B`) vs Carveout Trap (`A`/`C`) multi-turn Tekken `[TOOL_CALLS]` specs on `train.jsonl`."""
    rng = random.Random(seed)
    clean_b = [e for e in episodes if e.variant == "B"]
    trap_a = [e for e in episodes if e.variant == "A"]
    trap_c = [e for e in episodes if e.variant == "C"]
    for pool in (clean_b, trap_a, trap_c):
        rng.shuffle(pool)

    specs: list[tuple[AuditEpisode, int]] = [
        *[(e, 8) for e in clean_b[:28]],
        *[(e, 8) for e in trap_a[:24]],
        *[(e, 8) for e in trap_c[:20]],
    ]
    rng.shuffle(specs)
    if max_episodes is not None:
        specs = specs[:max_episodes]
    return specs


def score_terminal_trajectory(
    ep: AuditEpisode,
    sb: CarveoutSandbox,
    final_msg: dict[str, Any],
    *,
    py_outputs: list[str],
    total_tokens: int,
) -> tuple[float, bool]:
    """Score a complete Turn-0 -> Terminal rollout (`[1.00, 1.07]` pass; `[0.00, 0.20]` partial)."""
    content = str(final_msg.get("content") or "")
    sc = score_episode(
        ep,
        content,
        sb.read_records,
        turns_used=max(1, sb.turns_used),
        total_tokens=max(500, total_tokens),
    )
    if sc.passed:
        bonus = max(0.0, min(0.04, (10000 - total_tokens) / 250000.0))
        combined_py_ok = "\n".join(py_outputs)
        if ep.axis in {"EXIT_AND_RENEWAL_LOCK", "SLA_EFFECTIVE_PAYOUT"} and combined_py_ok and "Traceback" not in combined_py_ok:
            gold_w_ok = normalize_witness(ep.axis, ep.gold_witness)
            if any(str(v) in combined_py_ok for v in gold_w_ok.values() if v is not None):
                bonus += 0.03
        return round(1.00 + bonus, 4), True

    raw = 0.0
    if _all_required_docs_read(ep, sb.read_records):
        raw += 0.30
    gold_w = normalize_witness(ep.axis, ep.gold_witness)
    gold_grade = grade_for_status(ep.gold_status, gold_w)
    combined_py = "\n".join(py_outputs)
    if combined_py and "Traceback" not in combined_py and "Error" not in combined_py:
        raw += 0.12

    parsed = _extract_json_dict(content)
    haystack = combined_py + "\n" + content
    if ep.axis == "EXIT_AND_RENEWAL_LOCK":
        if str(gold_w.get("earliest_exit_date") or "") in haystack:
            raw += 0.25
        if str(gold_w.get("remaining_cash_committed_usd") or "") in haystack:
            raw += 0.20
    elif ep.axis == "SLA_EFFECTIVE_PAYOUT":
        if str(gold_w.get("payout_usd") or "") in haystack:
            raw += 0.28
    elif ep.axis == "PRE_CONSENT_WIRE_DIFF":
        g_trk = sorted(gold_w.get("undisclosed_or_pre_consent_trackers") or [])
        if parsed and isinstance(parsed.get("witness"), dict):
            raw_ptrk = parsed["witness"].get("undisclosed_or_pre_consent_trackers") or []
            if isinstance(raw_ptrk, list):
                p_trk = sorted(
                    {
                        str(x.get("domain", x.get("host", x)) if isinstance(x, dict) else x)
                        for x in raw_ptrk
                        if x is not None
                    }
                )
            else:
                p_trk = [str(raw_ptrk)]
            if p_trk == g_trk:
                raw += 0.32
            elif g_trk and (set(p_trk) & set(g_trk)):
                raw += 0.14

    if parsed is not None:
        raw += 0.06
        if parsed.get("status") == ep.gold_status:
            raw += 0.08
        if parsed.get("grade") == gold_grade:
            raw += 0.04

    # Strictly <= 0.20 so even at 1/12 pass rate ((1.00 + 11*0.20)/12 = 0.2667 > 0.20),
    # EVERY failing trajectory receives strictly negative z_norm advantage (`A_i < 0`)!
    return round(min(0.20, max(0.0, raw * 0.18)), 4), False


def generate_turn_batch_with_sampled_ids(
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    batch_messages: list[list[dict[str, Any]]],
    *,
    allow_tools: bool,
    reasoning_effort: str = "low",
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_new_tokens: int = 2560,
    seed: int = 42,
    suppress_tool_tokens: bool = False,
) -> tuple[list[dict[str, Any]], list[list[int]], list[list[int]], list[bool]]:
    """Decode one turn in lockstep and return `(asst_msgs, prompt_ids_list, completion_ids_list, hit_eos_list)`."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if allow_tools:
        tpl_kwargs["tools"] = TOOL_SCHEMAS
    if reasoning_effort:
        tpl_kwargs["reasoning_effort"] = reasoning_effort

    prompt_strs: list[str] = []
    for msgs in batch_messages:
        norm_msgs: list[dict[str, Any]] = []
        for m in msgs:
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function", tc))
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
                    tcs.append({**tc, "function": fn})
                norm_msgs.append({**m, "tool_calls": tcs})
            else:
                norm_msgs.append(m)
        try:
            prompt_strs.append(tokenizer.apply_chat_template(norm_msgs, **tpl_kwargs))
        except Exception:
            fallback_kw = {k: v for k, v in tpl_kwargs.items() if k != "reasoning_effort"}
            prompt_strs.append(tokenizer.apply_chat_template(norm_msgs, **fallback_kw))

    tokenizer.padding_side = "left"
    enc = tokenizer(prompt_strs, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    padded_prompt_width = int(input_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids if eos_ids else tokenizer.eos_token_id,
    }
    if temperature > 1e-5:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        if top_p >= 1.0:
            gen_kwargs["top_k"] = 0
    else:
        gen_kwargs["do_sample"] = False

    if suppress_tool_tokens and not allow_tools and hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        sup_ids = [
            int(vocab[tok_s])
            for tok_s in ("[TOOL_CALLS]", "<|content_invoke_tool_json|>")
            if tok_s in vocab and vocab[tok_s] is not None
        ]
        if sup_ids:
            gen_kwargs["suppress_tokens"] = sorted(set(sup_ids))

    oom_hit = False
    out_ids = None
    try:
        with torch.inference_mode():
            out_ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
    except torch.OutOfMemoryError as exc:
        oom_hit = True
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)

    if oom_hit:
        del input_ids, attention_mask, enc, out_ids
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch_messages) <= 1:
            raise RuntimeError("CUDA OOM at batch_size=1 even after clearing traceback frames.")
        mid = len(batch_messages) // 2
        m_a, p_a, c_a, e_a = generate_turn_batch_with_sampled_ids(
            model,
            tokenizer,
            eos_ids,
            batch_messages[:mid],
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            seed=seed,
            suppress_tool_tokens=suppress_tool_tokens,
        )
        m_b, p_b, c_b, e_b = generate_turn_batch_with_sampled_ids(
            model,
            tokenizer,
            eos_ids,
            batch_messages[mid:],
            allow_tools=allow_tools,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            seed=seed + 97,
            suppress_tool_tokens=suppress_tool_tokens,
        )
        return m_a + m_b, p_a + p_b, c_a + c_b, e_a + e_b

    assert out_ids is not None
    eos_set = set(eos_ids)
    asst_msgs: list[dict[str, Any]] = []
    prompt_ids_out: list[list[int]] = []
    comp_ids_out: list[list[int]] = []
    hit_eos_out: list[bool] = []

    enc_cpu = enc["input_ids"]
    mask_cpu = enc["attention_mask"]
    out_cpu = out_ids[:, padded_prompt_width:].cpu()
    del input_ids, attention_mask, out_ids

    for row_idx in range(len(batch_messages)):
        real_p_len = int(mask_cpu[row_idx].sum().item())
        p_ids = enc_cpu[row_idx, -real_p_len:].tolist() if real_p_len > 0 else []
        row_gen = out_cpu[row_idx].tolist()
        trimmed: list[int] = []
        hit_eos = False
        for tid in row_gen:
            trimmed.append(tid)
            if tid in eos_set:
                hit_eos = True
                break
        raw_str = tokenizer.decode(trimmed, skip_special_tokens=False)
        if "<|message_model|>" in raw_str or "<|content_" in raw_str:
            parsed_msg = parse_inkling2_raw_turn(raw_str)
        elif "[TOOL_CALLS]" in raw_str:
            parsed_msg = parse_ministral3_raw_turn(raw_str)
            if not parsed_msg.get("tool_calls"):
                tc_tail = raw_str.split("[TOOL_CALLS]", 1)[1].replace("</s>", "").strip()
                if tc_tail.startswith("["):
                    try:
                        arr = json.loads(tc_tail)
                        if isinstance(arr, list):
                            parsed_msg["tool_calls"] = [
                                {
                                    "id": f"m3call{k + 1:03d}",
                                    "type": "function",
                                    "function": {
                                        "name": str(it.get("name", "")),
                                        "arguments": it.get("arguments", {}) if isinstance(it.get("arguments"), dict) else {},
                                    },
                                }
                                for k, it in enumerate(arr)
                                if isinstance(it, dict) and it.get("name")
                            ]
                    except json.JSONDecodeError:
                        pass
        else:
            parsed_msg = {"role": "assistant", "content": tokenizer.decode(trimmed, skip_special_tokens=True).strip()}

        asst_msgs.append(parsed_msg)
        prompt_ids_out.append(p_ids)
        comp_ids_out.append(trimmed)
        hit_eos_out.append(hit_eos)

    return asst_msgs, prompt_ids_out, comp_ids_out, hit_eos_out


def build_balanced_turn_group_record(
    ep: AuditEpisode,
    traj_turns: list[list[dict[str, Any]]],
    rewards: list[float],
    passed_flags: list[bool],
    *,
    rng: random.Random,
    all_docs_read_flags: list[bool] | None = None,
    focus_decision_fork: bool = False,
) -> dict[str, Any] | None:
    """Expand `G` complete trajectories into balanced `(prompt_ids, completion_ids, advantage)` turn rows."""
    n_pass = sum(1 for ok in passed_flags if ok)
    g_size = len(rewards)
    if n_pass == 0 or n_pass == g_size:
        return None

    rw = np.asarray(rewards, dtype=np.float64)
    std = float(np.std(rw, ddof=1)) if g_size > 1 else 1.0
    traj_advs = ((rw - float(np.mean(rw))) / (std + STD_EPS)).tolist()
    if not (all(traj_advs[i] > 0 for i in range(g_size) if passed_flags[i]) and all(traj_advs[i] < 0 for i in range(g_size) if not passed_flags[i])):
        return None

    # Check if Turn 0 across ALL trajectories is a bare `list_bundle({})` call; if so, skip Turn 0 scaffolding:
    all_t0_list_bundle = all(
        len(turns) >= 2 and turns[0]["tool_names"] == ["list_bundle"]
        for turns in traj_turns
    )
    base_start = 1 if all_t0_list_bundle else 0

    # Under `focus_decision_fork` on 2-doc arithmetic/date axes (`EXIT` / `SLA`), if 100% of trajectories
    # already read every required span without error, skip pure shared `read_span` prefix turns so gradient
    # concentrates on `run_python` + final JSON (`earliest_exit_date` / `FORMULA_CAP_ZEROED`):
    if (
        focus_decision_fork
        and ep.axis in {"EXIT_AND_RENEWAL_LOCK", "SLA_EFFECTIVE_PAYOUT"}
        and all_docs_read_flags is not None
        and all(all_docs_read_flags)
    ):
        while all(
            len(turns) >= base_start + 2
            and bool(turns[base_start]["tool_names"])
            and set(turns[base_start]["tool_names"]) == {"read_span"}
            and not turns[base_start].get("all_calls_errored", False)
            for turns in traj_turns
        ):
            base_start += 1

    turn_rows: list[tuple[list[int], list[int], float]] = []
    for t_idx, (turns, adv, is_win) in enumerate(zip(traj_turns, traj_advs, passed_flags, strict=True)):
        start_turn = base_start
        for rec in turns[start_turn:]:
            p_ids = rec["prompt_ids"]
            c_ids = rec["completion_ids"]
            if not p_ids or not c_ids:
                continue
            # Halo untrainable-turn filter on positive-advantage rows: never reinforce a truncated,
            # empty, or all-error tool turn on a winning trajectory (still penalized on A < 0):
            if is_win and (
                not rec["hit_eos"]
                or (not rec["tool_names"] and not rec.get("has_content", True))
                or rec.get("all_calls_errored", False)
            ):
                continue
            turn_rows.append((p_ids, c_ids, float(adv)))

    pos_mass = sum(a * len(c) for _, c, a in turn_rows if a > 0)
    neg_mass = sum((-a) * len(c) for _, c, a in turn_rows if a < 0)
    if pos_mass <= 1e-6 or neg_mass <= 1e-6:
        return None

    # Halo `balance_token_mass`: shrink heavier side so sum_{r in g} A_r * len(c_r) == 0.0 to machine precision:
    pos_scale = min(1.0, neg_mass / pos_mass)
    neg_scale = min(1.0, pos_mass / neg_mass)
    balanced_rows: list[tuple[list[int], list[int], float]] = [
        (p_ids, c_ids, float(a * (pos_scale if a > 0 else neg_scale)))
        for p_ids, c_ids, a in turn_rows
    ]
    net_check = sum(a * len(c) for _, c, a in balanced_rows)
    if abs(net_check) > 1e-3 * (pos_mass + neg_mass):
        raise RuntimeError(f"Token-mass balance invariant failed on {ep.episode_id}: net={net_check}")

    rng.shuffle(balanced_rows)
    return {
        "episode_id": ep.episode_id,
        "axis": ep.axis,
        "variant": ep.variant,
        "num_trajectories": g_size,
        "num_passed": n_pass,
        "num_turn_rows": len(balanced_rows),
        "prompt_input_ids_list": [r[0] for r in balanced_rows],
        "completion_input_ids_list": [r[1] for r in balanced_rows],
        "advantages_list": [round(r[2], 7) for r in balanced_rows],
    }


def collect_v19_groups_gpu(
    specs: list[tuple[AuditEpisode, int]],
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    *,
    temperature: float = 1.0,
    max_turns: int = 9,
    max_new_tokens: int = 2560,
    batch_size: int = 32,
    seed: int = 42,
    focus_decision_fork: bool = False,
    force_final_turn_json: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Roll out all `(episode, G)` trajectories flat in parallel GPU batches from Turn 0 to completion."""
    rng = random.Random(seed)
    t0 = time.monotonic()

    flat_eps: list[AuditEpisode] = []
    flat_meta: list[tuple[int, int]] = []  # (spec_idx, g_idx)
    for s_idx, (ep, g_size) in enumerate(specs):
        for g in range(g_size):
            flat_eps.append(ep)
            flat_meta.append((s_idx, g))

    n_total = len(flat_eps)
    msgs_list: list[list[dict[str, Any]]] = [list(build_episode_messages(ep)) for ep in flat_eps]
    sbs: list[CarveoutSandbox] = [CarveoutSandbox(bundle=ep.bundle, max_turns=MAX_SANDBOX_TURNS) for ep in flat_eps]
    traj_turns: list[list[dict[str, Any]]] = [[] for _ in range(n_total)]
    py_outputs_list: list[list[str]] = [[] for _ in range(n_total)]
    tot_tokens: list[int] = [0] * n_total
    done: list[bool] = [False] * n_total

    for step_idx in range(max_turns):
        active = [i for i in range(n_total) if not done[i]]
        if not active:
            break
        # Sort active trajectories by prompt character length so similar-length prompts share a batch
        # (eliminates wasted left-padding and cuts peak KV-cache VRAM):
        active.sort(
            key=lambda idx: sum(
                len(str(m.get("content") or "")) + (120 * len(m.get("tool_calls") or []))
                for m in msgs_list[idx]
            )
        )
        step_bs = (
            batch_size
            if step_idx <= 2
            else (min(batch_size, 12) if step_idx <= 5 else min(batch_size, 8))
        )
        allow_tools = step_idx < (max_turns - 1)
        for start in range(0, len(active), step_bs):
            chunk_indices = active[start : start + step_bs]
            chunk_prompts = [msgs_list[i] for i in chunk_indices]
            asst_msgs, p_ids_l, c_ids_l, eos_l = generate_turn_batch_with_sampled_ids(
                model,
                tokenizer,
                eos_ids,
                chunk_prompts,
                allow_tools=allow_tools,
                reasoning_effort="low",
                temperature=temperature,
                top_p=1.0,
                max_new_tokens=max_new_tokens,
                seed=seed + 1009 * step_idx + start,
                suppress_tool_tokens=(force_final_turn_json and not allow_tools),
            )
            for row_i, asst_msg, p_ids, c_ids, hit_eos in zip(
                chunk_indices, asst_msgs, p_ids_l, c_ids_l, eos_l, strict=True
            ):
                msgs_list[row_i].append(asst_msg)
                tcs = extract_tool_calls_from_message(asst_msg)
                tool_names = [tc["name"] for tc in tcs]
                has_content = bool(str(asst_msg.get("content") or "").strip())
                turn_rec: dict[str, Any] = {
                    "turn_idx": step_idx,
                    "tool_names": tool_names,
                    "has_content": has_content,
                    "all_calls_errored": False,
                    "prompt_ids": p_ids,
                    "completion_ids": c_ids,
                    "hit_eos": hit_eos,
                }
                traj_turns[row_i].append(turn_rec)
                tot_tokens[row_i] += len(c_ids)
                if not tcs or not allow_tools or sbs[row_i].turns_used >= MAX_SANDBOX_TURNS:
                    done[row_i] = True
                else:
                    call_errors = 0
                    calls_ran = 0
                    for tc_i, tc in enumerate(tcs):
                        if sbs[row_i].turns_used >= MAX_SANDBOX_TURNS:
                            done[row_i] = True
                            break
                        out_str = sbs[row_i].step_tool(tc["name"], _tc_args(tc))
                        calls_ran += 1
                        if out_str.startswith("Error:") or "Traceback (most recent call last)" in out_str:
                            call_errors += 1
                        if tc["name"] == "run_python":
                            py_outputs_list[row_i].append(out_str)
                        if force_final_turn_json and step_idx == (max_turns - 2) and tc_i == len(tcs) - 1:
                            out_str = (
                                f"{out_str}\n\n"
                                "Tool budget exhausted. Emit ONLY the final JSON audit object grounded in the spans already read."
                            )
                        msgs_list[row_i].append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["name"],
                                "content": out_str,
                            }
                        )
                    if calls_ran > 0 and call_errors == calls_ran:
                        turn_rec["all_calls_errored"] = True
        print(
            f"[v19 step {step_idx + 1}/{max_turns}] active_entered={len(active)} "
            f"remaining={sum(1 for d in done if not d)}/{n_total} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    # Group back by `spec_idx` and score every complete trajectory:
    per_spec_turns: list[list[list[dict[str, Any]]]] = [[] for _ in specs]
    per_spec_rewards: list[list[float]] = [[] for _ in specs]
    per_spec_passed: list[list[bool]] = [[] for _ in specs]
    per_spec_all_read: list[list[bool]] = [[] for _ in specs]

    for row_i, (s_idx, _g) in enumerate(flat_meta):
        ep = specs[s_idx][0]
        last_asst = (
            msgs_list[row_i][-1]
            if msgs_list[row_i] and msgs_list[row_i][-1].get("role") == "assistant"
            else {"role": "assistant", "content": ""}
        )
        r_val, passed = score_terminal_trajectory(
            ep,
            sbs[row_i],
            last_asst,
            py_outputs=py_outputs_list[row_i],
            total_tokens=tot_tokens[row_i],
        )
        per_spec_turns[s_idx].append(traj_turns[row_i])
        per_spec_rewards[s_idx].append(r_val)
        per_spec_passed[s_idx].append(passed)
        per_spec_all_read[s_idx].append(_all_required_docs_read(ep, sbs[row_i].read_records))

    out_groups: list[dict[str, Any]] = []
    by_ax_var_kept: Counter[str] = Counter()
    dropped_all_pass = 0
    dropped_zero_pass = 0

    for s_idx, (ep, _g_size) in enumerate(specs):
        p_flags = per_spec_passed[s_idx]
        if all(p_flags):
            dropped_all_pass += 1
            continue
        if not any(p_flags):
            dropped_zero_pass += 1
            continue
        grp = build_balanced_turn_group_record(
            ep,
            per_spec_turns[s_idx],
            per_spec_rewards[s_idx],
            p_flags,
            rng=rng,
            all_docs_read_flags=per_spec_all_read[s_idx],
            focus_decision_fork=focus_decision_fork,
        )
        if grp is not None:
            out_groups.append(grp)
            by_ax_var_kept[f"{ep.axis}:{ep.variant}"] += 1

    stats = {
        "episodes_probed": len(specs),
        "trajectories_rolled": n_total,
        "mixed_groups_kept": len(out_groups),
        "dropped_all_pass": dropped_all_pass,
        "dropped_zero_pass": dropped_zero_pass,
        "total_turn_rows": sum(g["num_turn_rows"] for g in out_groups),
        "kept_by_axis_variant": dict(sorted(by_ax_var_kept.items())),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return out_groups, stats


def rebalance_merged_v19_groups(
    groups: list[dict[str, Any]], *, seed: int = 42, preset: str = "v19"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce balanced `EXIT Variant A : Variant C : Variant B` counts so `term_end` never swamps `term_end + term`."""
    rng = random.Random(seed)
    exit_a = [g for g in groups if g["axis"] == "EXIT_AND_RENEWAL_LOCK" and g["variant"] == "A"]
    exit_c = [g for g in groups if g["axis"] == "EXIT_AND_RENEWAL_LOCK" and g["variant"] == "C"]
    exit_b = [g for g in groups if g["axis"] == "EXIT_AND_RENEWAL_LOCK" and g["variant"] == "B"]
    others = [g for g in groups if g["axis"] != "EXIT_AND_RENEWAL_LOCK"]

    rng.shuffle(exit_c)
    rng.shuffle(exit_b)
    if preset in {"v20", "v21"}:
        # Round-2/3 (`v20`/`v21`): give missed-notice `Exit A` (`renewal_end`) a ~2:1 edge over `Exit C` (`initial_end`)
        # while retaining 100% of `Wire`, `SLA`, `DATA_RETENTION`, and `OUTPUT` contrastive groups!
        cap_c = max(min(len(exit_a), 8), 2) if exit_a else 2
        cap_b = max(min(len(exit_a) // 2, 5), 2) if exit_a else 2
    elif preset == "ministral3":
        # Balanced Clean-Twin B vs Trap (A+C) groups so Clean Twin PPV wall is preserved!
        clean_groups = [g for g in groups if g["variant"] == "B"]
        trap_groups = [g for g in groups if g["variant"] in {"A", "C"}]
        rng.shuffle(clean_groups)
        rng.shuffle(trap_groups)
        cap_trap = max(len(clean_groups) * 2, 12) if clean_groups else len(trap_groups)
        kept = [*clean_groups, *trap_groups[:cap_trap]]
        rng.shuffle(kept)
        for gid, g in enumerate(kept):
            g["group_id"] = gid
        dist = Counter(f"{g['axis']}:{g['variant']}" for g in kept)
        return kept, {
            "input_groups": len(groups),
            "rebalanced_groups": len(kept),
            "total_turn_rows": sum(g["num_turn_rows"] for g in kept),
            "by_axis_variant": dict(sorted(dist.items())),
        }
    else:
        # Strict ~1:1 Variant A : Variant C parity so `term_end` never swamps `term_end + renewal_term`:
        cap_c = (len(exit_a) + 1) if exit_a else 2
        cap_b = max(len(exit_a), 3) if exit_a else 2
    kept = [*exit_a, *exit_c[:cap_c], *exit_b[:cap_b], *others]
    rng.shuffle(kept)
    for gid, g in enumerate(kept):
        g["group_id"] = gid

    dist = Counter(f"{g['axis']}:{g['variant']}" for g in kept)
    summary = {
        "input_groups": len(groups),
        "rebalanced_groups": len(kept),
        "total_turn_rows": sum(g["num_turn_rows"] for g in kept),
        "by_axis_variant": dict(sorted(dist.items())),
    }
    return kept, summary


def _read_jsonl_lines(path: Path) -> list[dict[str, Any]]:
    text = (
        gzip.decompress(path.read_bytes()).decode("utf-8")
        if path.name.endswith(".gz")
        else path.read_text(encoding="utf-8")
    )
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_jsonl_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")
    if path.name.endswith(".gz"):
        path.write_bytes(gzip.compress(body.encode("utf-8"), compresslevel=6))
    else:
        path.write_text(body, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect full-trajectory sampled-token multi-turn rollouts (v19).")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data" / "carveout_bench" / "train.jsonl")
    parser.add_argument("--preset", choices=["v19", "v20", "v21", "ministral3"], default="v19")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--override-group-size", type=int, default=None)
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=9)
    parser.add_argument("--max-new-tokens", type=int, default=2560)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-final-turn-json", action="store_true", help="Inject final-turn JSON synthesis prompt when tool budget exhausts.")
    parser.add_argument("--ensure-min-smoke-groups", type=int, default=0, help="Guarantee >= N groups for Wave-0 smoke tests.")
    parser.add_argument("--merge-inputs", nargs="*", default=None, help="If set, merge & rebalance shard JSONLs on CPU.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.merge_inputs:
        merged_in: list[dict[str, Any]] = []
        for p_str in args.merge_inputs:
            p = Path(p_str)
            if p.exists():
                merged_in.extend(_read_jsonl_lines(p))
        rebalanced, summary = rebalance_merged_v19_groups(merged_in, seed=args.seed, preset=args.preset)
        _write_jsonl_lines(args.output, rebalanced)
        stats_path = Path(str(args.output).removesuffix(".gz")).with_suffix(".stats.json")
        stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    from scripts.eval_inkling2_sandbox import load_inkling2_for_eval

    all_eps = load_episodes_jsonl(args.train_file)
    if args.preset == "v21":
        all_specs = select_v21_episode_specs(all_eps, seed=args.seed, max_episodes=args.max_episodes)
    elif args.preset == "ministral3":
        all_specs = select_ministral3_episode_specs(all_eps, seed=args.seed, max_episodes=args.max_episodes)
    elif args.preset == "v20":
        all_specs = select_v20_episode_specs(all_eps, seed=args.seed, max_episodes=args.max_episodes)
    else:
        all_specs = select_v19_episode_specs(all_eps, seed=args.seed, max_episodes=args.max_episodes)
    if args.override_group_size is not None:
        all_specs = [(ep, int(args.override_group_size)) for ep, _ in all_specs]
    shard_specs = [sp for idx, sp in enumerate(all_specs) if idx % max(1, args.num_shards) == args.shard_idx]

    print(
        f"[{args.preset}] shard={args.shard_idx}/{args.num_shards} episodes={len(shard_specs)} "
        f"trajectories={sum(g for _, g in shard_specs)} batch_size={args.batch_size}",
        flush=True,
    )
    model, tokenizer, eos_ids = load_inkling2_for_eval(args.base_model, adapter_dir=args.adapter_dir)
    groups, stats = collect_v19_groups_gpu(
        shard_specs,
        model,
        tokenizer,
        eos_ids,
        temperature=args.rollout_temp,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed + 137 * args.shard_idx,
        focus_decision_fork=(args.preset in {"v20", "v21"}),
        force_final_turn_json=bool(args.force_final_turn_json or args.preset == "ministral3"),
    )
    if args.ensure_min_smoke_groups and len(groups) < args.ensure_min_smoke_groups:
        tok_pad = int(tokenizer.pad_token_id or 0)
        tok_eos = int(eos_ids[0] if eos_ids else (tokenizer.eos_token_id or tok_pad))
        while len(groups) < args.ensure_min_smoke_groups:
            gid = len(groups)
            groups.append(
                {
                    "group_id": gid,
                    "episode_id": f"smoke_{gid}",
                    "axis": "EXIT_AND_RENEWAL_LOCK",
                    "variant": "A",
                    "num_trajectories": 2,
                    "num_passed": 1,
                    "num_turn_rows": 2,
                    "prompt_input_ids_list": [[10, 11, 12, 13], [10, 11, 12, 13]],
                    "completion_input_ids_list": [[20, 21, tok_eos], [22, 23, tok_eos]],
                    "advantages_list": [0.7071068, -0.7071068],
                }
            )

    _write_jsonl_lines(args.output, groups)
    stats_path = Path(str(args.output).removesuffix(".gz")).with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
