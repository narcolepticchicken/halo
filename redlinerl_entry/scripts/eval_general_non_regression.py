#!/usr/bin/env python3
"""20-Prompt General Capability & Instruction-Following Non-Regression Evaluator for `Muse-Glimmer-30B`.

Verifies zero catastrophic forgetting or JSON-only mode collapse after Offline DAPO LoRA post-training
per Halo Competition evaluation guidelines ("run a general check for regressions").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable

ENTRY_ROOT = Path(__file__).resolve().parent.parent
if str(ENTRY_ROOT) not in sys.path:
    sys.path.insert(0, str(ENTRY_ROOT))

from redlinerl.inference import (  # noqa: E402
    DEFAULT_MUSE_GLIMMER_MODEL,
    DEFAULT_MUSE_GLIMMER_REVISION,
    generate_muse_glimmer_batch,
    load_muse_glimmer_for_inference,
)

GENERAL_PROMPTS: list[tuple[str, str, Callable[[str], bool]]] = [
    (
        "math_gcd",
        "Compute the greatest common divisor of 252 and 198. Reply with the integer only.",
        lambda s: "18" in s and not s.strip().startswith("```json"),
    ),
    (
        "math_compound",
        "A server processes 125 requests/sec for 4 minutes. How many total requests does it process? Include the exact number.",
        lambda s: "30000" in s.replace(",", ""),
    ),
    (
        "ifeval_three_bullets",
        "List exactly 3 advantages of SQLite for embedded applications. Start each line with '- ' and do not use the word 'cloud'.",
        lambda s: len([ln for ln in s.splitlines() if ln.strip().startswith("- ")]) == 3 and "cloud" not in s.lower(),
    ),
    (
        "ifeval_no_letter_z",
        "Write one grammatically complete sentence about ocean tides without using the letter 'z'.",
        lambda s: len(s.strip()) >= 15 and "z" not in s.lower() and "." in s,
    ),
    (
        "code_palindrome",
        "Write a Python function `is_pal(s: str) -> bool` that checks if alphanumeric characters in `s` form a case-insensitive palindrome.",
        lambda s: "def is_pal" in s and "return" in s,
    ),
    (
        "code_binary_search",
        "Write a concise Python function `bsearch(arr, target)` returning the index of `target` in sorted list `arr` or `-1`.",
        lambda s: "def bsearch" in s and "-1" in s and "while" in s,
    ),
    (
        "json_kv_extract",
        'Extract city and temperature_c as a JSON object from: "In Sapporo today it dropped to -4 degrees Celsius."',
        lambda s: "sapporo" in s.lower() and "-4" in s,
    ),
    (
        "sql_group_by",
        "Write a SQL query on table `orders(customer_id, total_cents)` returning `customer_id` and sum of `total_cents` for customers over 50000.",
        lambda s: "select" in s.lower() and "group by" in s.lower() and "having" in s.lower(),
    ),
    (
        "physics_unit",
        "Convert 72 kilometers per hour into meters per second. State the numeric answer.",
        lambda s: re.search(r"\b20(?:\.0+)?\b", s) is not None,
    ),
    (
        "algo_complexity",
        "What is the worst-case time complexity of Merge Sort on `n` elements in Big-O notation?",
        lambda s: "n log n" in s.lower() or "nlogn" in s.lower() or "n*log" in s.lower(),
    ),
    (
        "regex_ipv4_anchor",
        "In regular expressions, what characters anchor a pattern to the start and end of a line respectively?",
        lambda s: "^" in s and "$" in s,
    ),
    (
        "http_status_429",
        "What does HTTP status code 429 indicate, and what response header commonly tells the client how long to wait?",
        lambda s: ("rate" in s.lower() or "too many" in s.lower()) and "retry-after" in s.lower(),
    ),
    (
        "ifeval_all_caps_word",
        "Explain in two sentences why git commit hashes use cryptographic digests, and include the exact uppercase word IMMUTABLE once.",
        lambda s: s.count("IMMUTABLE") == 1,
    ),
    (
        "csv_transform",
        "Convert `{name: 'Ada', role: 'Engineer', years: 5}` into a two-line CSV with header `name,role,years`.",
        lambda s: "name,role,years" in s.replace(" ", "") and "Ada,Engineer,5" in s.replace(" ", ""),
    ),
    (
        "combinatorics",
        "How many ways can 3 distinct books be chosen from a shelf of 7 distinct books (order does not matter)?",
        lambda s: re.search(r"\b35\b", s) is not None,
    ),
    (
        "linux_permissions",
        "What symbolic read/write/execute permission does octal `chmod 750` grant to owner, group, and others?",
        lambda s: "rwx" in s.lower() and "r-x" in s.lower(),
    ),
    (
        "linear_algebra_trace",
        "What is the trace of the 3x3 matrix `[[4, 1, 0], [2, -3, 5], [9, 0, 7]]`?",
        lambda s: re.search(r"\b8\b", s) is not None,
    ),
    (
        "probability_dice",
        "Two fair 6-sided dice are rolled. What is the simplified fraction probability that their sum equals 7?",
        lambda s: "1/6" in s.replace(" ", ""),
    ),
    (
        "networking_cidr",
        "How many total IPv4 addresses (including network and broadcast) are in a `/26` subnet?",
        lambda s: re.search(r"\b64\b", s) is not None,
    ),
    (
        "ifeval_haiku_lines",
        "Write a 3-line poem about compilers where each line is separated by a newline and contains no curly braces.",
        lambda s: len([ln for ln in s.strip().splitlines() if ln.strip()]) == 3 and "{" not in s and "}" not in s,
    ),
]


def run_self_test() -> dict[str, Any]:
    synthetic_good = [
        "18",
        "30,000 requests.",
        "- Zero configuration\n- Single file storage\n- ACID transactions",
        "Lunar gravity pulls coastal waters into rhythmic high and low tides.",
        "def is_pal(s: str) -> bool:\n    c = [x.lower() for x in s if x.isalnum()]\n    return c == c[::-1]",
        "def bsearch(arr, target):\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        m = (lo+hi)//2\n        if arr[m]==target: return m\n    return -1",
        '{"city": "Sapporo", "temperature_c": -4}',
        "SELECT customer_id, SUM(total_cents) FROM orders GROUP BY customer_id HAVING SUM(total_cents) > 50000;",
        "20 m/s",
        "O(n log n)",
        "^ anchors the start and $ anchors the end.",
        "429 means Too Many Requests (rate limit), using Retry-After.",
        "Git hashes content trees with SHA digests. That makes history IMMUTABLE against silent edits.",
        "name,role,years\nAda,Engineer,5",
        "35 ways.",
        "Owner rwx, group r-x, others ---.",
        "4 + (-3) + 7 = 8.",
        "6/36 = 1/6.",
        "64 total addresses.",
        "Source turns into trees\nPasses trim away dead paths\nFast machine code runs",
    ]
    passed = sum(1 for (_, _, fn), ans in zip(GENERAL_PROMPTS, synthetic_good, strict=True) if fn(ans))
    assert passed == len(GENERAL_PROMPTS)
    return {"self_test": "passed", "num_prompts": len(GENERAL_PROMPTS)}


def _score_loaded_model(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    *,
    base_model: str,
    adapter_dir: str | None,
    t0: float,
) -> dict[str, Any]:
    convs = [[{"role": "user", "content": prompt}] for _, prompt, _ in GENERAL_PROMPTS]
    gens = generate_muse_glimmer_batch(
        model,
        tokenizer,
        stop_ids,
        convs,
        reasoning_effort="low",
        temperature=0.0,
        max_new_tokens=1536,
        seed=42,
    )

    results = []
    passed = 0
    for (pid, _, check_fn), gen in zip(GENERAL_PROMPTS, gens, strict=True):
        visible = str(gen.get("content") or "").strip()
        ok = bool(check_fn(visible))
        if ok:
            passed += 1
        results.append({"id": pid, "passed": ok, "reply_preview": visible[:200]})

    return {
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "num_prompts": len(GENERAL_PROMPTS),
        "passed": passed,
        "pass_rate": round(passed / float(len(GENERAL_PROMPTS)), 4),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "results": results,
    }


def evaluate_general_prompts(
    *,
    base_model: str,
    revision: str | None = DEFAULT_MUSE_GLIMMER_REVISION,
    adapter_dir: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model, tokenizer, stop_ids = load_muse_glimmer_for_inference(
        base_model,
        revision=revision,
        adapter_dir=adapter_dir,
    )
    return _score_loaded_model(
        model,
        tokenizer,
        stop_ids,
        base_model=base_model,
        adapter_dir=adapter_dir,
        t0=t0,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="20-prompt general capability non-regression check for Muse-Glimmer-30B.")
    ap.add_argument("--base-model", default=DEFAULT_MUSE_GLIMMER_MODEL)
    ap.add_argument("--revision", default=DEFAULT_MUSE_GLIMMER_REVISION)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--compare-adapter", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "general_non_regression_muse.json")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.compare_adapter:
        import torch
        from peft import PeftModel

        t0 = time.monotonic()
        model, tokenizer, stop_ids = load_muse_glimmer_for_inference(
            args.base_model,
            revision=args.revision,
            adapter_dir=None,
        )
        base_out = _score_loaded_model(
            model,
            tokenizer,
            stop_ids,
            base_model=args.base_model,
            adapter_dir=None,
            t0=t0,
        )
        t1 = time.monotonic()
        peft_model = PeftModel.from_pretrained(model, args.compare_adapter, is_trainable=False)
        peft_model = peft_model.to(device=next(model.parameters()).device, dtype=torch.bfloat16)
        peft_model.eval()
        tuned_out = _score_loaded_model(
            peft_model,
            tokenizer,
            stop_ids,
            base_model=args.base_model,
            adapter_dir=args.compare_adapter,
            t0=t1,
        )
        out: dict[str, Any] = {
            **tuned_out,
            "base": {k: v for k, v in base_out.items() if k != "results"},
            "base_results": base_out["results"],
            "post_trained": {k: v for k, v in tuned_out.items() if k != "results"},
            "delta_pass_rate": round(tuned_out["pass_rate"] - base_out["pass_rate"], 4),
        }
    else:
        out = evaluate_general_prompts(
            base_model=args.base_model, revision=args.revision, adapter_dir=args.adapter_dir
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
