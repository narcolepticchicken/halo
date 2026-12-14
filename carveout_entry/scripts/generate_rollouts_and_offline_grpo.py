#!/usr/bin/env python3
"""Multi-turn sandbox rollout generator, 3-seed evaluator (`pass^3`), and
State-Forked Offline-GRPO group builder for CARVEOUT.

Works with any OpenAI-compatible `/v1/chat/completions` endpoint (`vLLM`
`halo:vllm-0.1.dev25249`, `SGLang`, Baseten, Nebius Token Factory, OpenRouter,
or local `llama.cpp`), and supports `--oracle-smoke` for zero-token offline CI
and container verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.baselines import (  # noqa: E402
    evaluate_episode_list,
    run_gold_oracle_trajectory,
)
from carveout.budget import BudgetGuard  # noqa: E402
from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.prompts import build_episode_messages  # noqa: E402
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    MAX_SANDBOX_TURNS,
    TOOL_SCHEMAS,
    extract_tool_calls_from_message,
)
from carveout.verifier import (  # noqa: E402
    AuditEpisode,
    EpisodeScore,
    score_episode,
)


def call_chat_completions_http(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float,
    max_tokens: int,
    seed: int,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 90.0,
) -> tuple[dict[str, Any], int]:
    """Stdlib HTTPS/HTTP client for `/chat/completions` (zero `openai` pip dependency required)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if tools:
        payload["tools"] = tools

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "carveout-eval/0.1",
        "HTTP-Referer": "https://carveout.litil.ai",
        "X-Title": "CARVEOUT",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    last_err: Exception | None = None
    body: dict[str, Any] = {}
    for attempt in range(8):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt == 7:
                raise
            retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
            wait_s = float(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else min(28.0, 2.0 * (1.6 ** attempt))
            time.sleep(wait_s)
        except Exception as exc:
            last_err = exc
            if attempt == 7:
                raise
            time.sleep(min(20.0, 1.8 * (attempt + 1)))
    if not body and last_err is not None:
        raise last_err
    choice_msg = body["choices"][0]["message"]
    total_toks = int(body.get("usage", {}).get("total_tokens", 0))
    return choice_msg, total_toks


def run_live_episode_rollout(
    episode: AuditEpisode,
    *,
    base_url: str,
    api_key: str,
    model: str,
    seed: int,
    temperature: float = 0.6,
    max_turns: int = MAX_SANDBOX_TURNS,
    max_tokens_per_turn: int = 1200,
    extra_headers: dict[str, str] | None = None,
) -> tuple[EpisodeScore, list[dict[str, Any]]]:
    """Execute up to `max_turns` tool steps inside `CarveoutSandbox` and score under `Seal 1`."""
    sb = CarveoutSandbox(bundle=episode.bundle, max_turns=max_turns)
    messages = build_episode_messages(episode)
    cumulative_tokens = 0
    final_text = ""

    for _step in range(max_turns + 1):
        allow_tools = TOOL_SCHEMAS if sb.turns_used < max_turns else None
        msg, used_toks = call_chat_completions_http(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            tools=allow_tools,
            temperature=temperature,
            max_tokens=max_tokens_per_turn,
            seed=seed,
            extra_headers=extra_headers,
        )
        cumulative_tokens += used_toks
        clean_asst: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            clean_asst["tool_calls"] = msg["tool_calls"]
        messages.append(clean_asst)

        tool_calls = extract_tool_calls_from_message(msg) if allow_tools else []
        if not tool_calls:
            final_text = str(msg.get("content") or "")
            break

        for tc in tool_calls:
            tool_out = sb.step_tool(tc["name"], tc["arguments"])
            messages.append(
                {
                    "role": "tool",
                    "name": tc["name"],
                    "tool_call_id": tc["id"],
                    "content": tool_out,
                }
            )
    else:
        final_text = str(messages[-1].get("content") or "")

    if cumulative_tokens == 0:
        cumulative_tokens = sum(len(str(m.get("content", ""))) // 4 for m in messages)

    score = score_episode(
        episode,
        final_text,
        sb.read_records,
        turns_used=sb.turns_used,
        total_tokens=cumulative_tokens,
    )
    return score, messages


def evaluate_multi_seed(
    episodes: list[AuditEpisode],
    *,
    model: str,
    base_url: str,
    api_key: str,
    seeds: list[int],
    temperature: float,
    concurrency: int,
    oracle_smoke: bool = False,
    provider_for_budget: str | None = None,
    estimated_cost_per_ep: float = 0.0,
) -> dict[str, Any]:
    """Evaluate `episodes` across `seeds` (`repeats >= 3`) and compute `pass^3`."""
    guard = BudgetGuard()
    per_seed_summaries: dict[str, Any] = {}
    triplet_pass_across_seeds: dict[str, list[bool]] = {}

    t0 = time.monotonic()
    for seed in seeds:
        if provider_for_budget and estimated_cost_per_ep > 0 and not oracle_smoke:
            guard.record_spend(
                provider_for_budget,
                round(estimated_cost_per_ep * len(episodes), 4),
                operation=f"eval_seed_{seed}_{model}",
            )

        if oracle_smoke:
            scores = [run_gold_oracle_trajectory(ep)[0] for ep in episodes]
        else:
            scores_by_id: dict[str, EpisodeScore] = {}
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                fut_map = {
                    pool.submit(
                        run_live_episode_rollout,
                        ep,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        seed=seed,
                        temperature=temperature,
                    ): ep
                    for ep in episodes
                }
                for fut in as_completed(fut_map):
                    ep = fut_map[fut]
                    sc, _ = fut.result()
                    scores_by_id[ep.episode_id] = sc
            scores = [scores_by_id[ep.episode_id] for ep in episodes]

        summary = evaluate_episode_list(episodes, scores)
        per_seed_summaries[str(seed)] = summary

        # Track per-triplet joint pass across all seeds for strict `pass^k`:
        by_t: dict[str, list[bool]] = {}
        for sc in scores:
            by_t.setdefault(sc.triplet_id, []).append(sc.passed)
        for tid, flags in by_t.items():
            triplet_pass_across_seeds.setdefault(tid, []).append(len(flags) == 3 and all(flags))

    mean_triplet_pass = round(
        sum(s["strict_triplet_pass_rate"] for s in per_seed_summaries.values()) / max(len(seeds), 1),
        4,
    )
    pass_hat_k = round(
        sum(1 for seed_flags in triplet_pass_across_seeds.values() if len(seed_flags) == len(seeds) and all(seed_flags))
        / max(len(triplet_pass_across_seeds), 1),
        4,
    )
    mean_ppv = round(
        sum(s["carveout_ppv"] for s in per_seed_summaries.values()) / max(len(seeds), 1),
        4,
    )

    return {
        "model": f"gold_oracle_smoke({model})" if oracle_smoke else model,
        "oracle_smoke": bool(oracle_smoke),
        "seeds": seeds,
        "temperature": temperature,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "mean_strict_triplet_pass_rate": mean_triplet_pass,
        "pass_hat_k_all_seeds": pass_hat_k,
        "mean_carveout_ppv": mean_ppv,
        "per_seed": per_seed_summaries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CARVEOUT multi-turn sandbox rollouts & 3-seed evaluation.")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=ROOT / "data" / "carveout_bench" / "test.jsonl",
    )
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--base-url", default=os.environ.get("CARVEOUT_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("CARVEOUT_OPENAI_API_KEY", ""))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = full split; >0 caps episodes for smoke timing")
    parser.add_argument("--oracle-smoke", action="store_true", help="Verify harness end-to-end with oracle trajectories")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "eval_3seed_summary.json")
    args = parser.parse_args(argv)

    episodes = load_episodes_jsonl(args.eval_file)
    if args.max_episodes > 0:
        episodes = episodes[: args.max_episodes]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    result = evaluate_multi_seed(
        episodes,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        seeds=seeds,
        temperature=args.temperature,
        concurrency=args.concurrency,
        oracle_smoke=args.oracle_smoke,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
