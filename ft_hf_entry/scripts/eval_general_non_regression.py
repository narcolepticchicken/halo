#!/usr/bin/env python3
"""20-Prompt General Capability & Instruction-Following Non-Regression Evaluator for `Qwen/Qwen3-8B`.

Verifies zero catastrophic forgetting or JSON-only mode collapse after two-stage Halo SFT + Offline
GRPO LoRA post-training (`narcolepticchicken/litil-clause-verifier-qwen3-8b`) per Halo Competition
evaluation guidelines ("run a general check for regressions").

Evaluates all 20 general prompts (math, general knowledge, constrained instruction following,
and tool/code/SQL/CSV/JSON formatting) using the standard Qwen3 chat template WITHOUT any
Carveout 5-axis system prompt or JSON schema, and applies `enable_thinking` identically across
Base `Qwen/Qwen3-8B` and Post-Trained LoRA for a strictly apples-to-apples comparison.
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

from scripts.eval_fast_zdr_shootout import extract_final_channel_text  # noqa: E402

DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-8B"
DEFAULT_QWEN3_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DEFAULT_QWEN3_ADAPTER = "narcolepticchicken/litil-clause-verifier-qwen3-8b"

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


def resolve_qwen3_stop_token_ids(tokenizer: Any) -> list[int]:
    """Return generation stop token IDs (`<|im_end|>`, `<|endoftext|>`, `eos_token_id`)."""
    stop_ids: list[int] = []
    for tok_name in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None) and tid not in stop_ids:
            stop_ids.append(tid)

    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos not in stop_ids:
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for tid in raw_eos:
            if isinstance(tid, int) and tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def load_qwen3_for_inference(
    model_name_or_path: str = DEFAULT_QWEN3_MODEL,
    *,
    revision: str | None = DEFAULT_QWEN3_REVISION,
    adapter_dir: str | None = None,
    attn_implementation: str = "sdpa",
    device: str = "cuda:0",
) -> tuple[Any, Any, list[int]]:
    """Load `Qwen/Qwen3-8B` (plus optional PEFT LoRA adapter) in BF16 on `device`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for Qwen3-8B inference, but torch.cuda.is_available() is False."
        )

    rev_kw: dict[str, Any] = {}
    if revision and not Path(model_name_or_path).exists():
        rev_kw["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True, **rev_kw)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
            **rev_kw,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            **rev_kw,
        )

    model = model.to(device)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
        model = model.to(device=device, dtype=torch.bfloat16)

    model.eval()
    stop_ids = resolve_qwen3_stop_token_ids(tokenizer)
    return model, tokenizer, stop_ids


def generate_qwen3_batch(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    conversations: list[list[dict[str, str]]],
    *,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run left-padded batched generation on Qwen3-8B using standard chat template."""
    import torch

    if not conversations:
        return []

    rendered_prompts = [
        tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for conv in conversations
    ]
    has_bos_text = bool(tokenizer.bos_token and rendered_prompts[0].startswith(tokenizer.bos_token))
    add_special = (not has_bos_text) if tokenizer.bos_token else False
    encoded = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
        add_special_tokens=add_special,
    )
    device = next(model.parameters()).device
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_width = input_ids.shape[1]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    do_sample = temperature > 1e-6
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": stop_ids,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )

    outputs: list[dict[str, Any]] = []
    stop_set = set(stop_ids)
    for row_idx in range(out_ids.shape[0]):
        new_token_ids = out_ids[row_idx, prompt_width:].tolist()
        trimmed_ids: list[int] = []
        for tid in new_token_ids:
            trimmed_ids.append(tid)
            if tid in stop_set:
                break
        content_ids = [tid for tid in trimmed_ids if tid not in stop_set and tid != tokenizer.pad_token_id]
        raw_decoded = tokenizer.decode(content_ids, skip_special_tokens=False)
        visible_text = extract_final_channel_text(raw_decoded, model_id=DEFAULT_QWEN3_MODEL)
        outputs.append(
            {
                "raw_completion": raw_decoded.strip(),
                "content": visible_text,
                "num_generated_tokens": len(trimmed_ids),
            }
        )
    return outputs


def _score_loaded_model(
    model: Any,
    tokenizer: Any,
    stop_ids: list[int],
    *,
    base_model: str,
    revision: str | None,
    adapter_dir: str | None,
    enable_thinking: bool,
    temperature: float,
    max_new_tokens: int,
    seed: int,
    t0: float,
) -> dict[str, Any]:
    convs = [[{"role": "user", "content": prompt}] for _, prompt, _ in GENERAL_PROMPTS]
    gens = generate_qwen3_batch(
        model,
        tokenizer,
        stop_ids,
        convs,
        enable_thinking=enable_thinking,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )

    results = []
    passed = 0
    for (pid, _, check_fn), gen in zip(GENERAL_PROMPTS, gens, strict=True):
        visible = str(gen.get("content") or "").strip()
        ok = bool(check_fn(visible))
        if ok:
            passed += 1
        results.append(
            {
                "id": pid,
                "passed": ok,
                "num_generated_tokens": int(gen.get("num_generated_tokens", 0)),
                "reply_preview": visible[:200],
            }
        )

    return {
        "base_model": base_model,
        "base_revision": revision,
        "adapter_dir": adapter_dir,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "num_prompts": len(GENERAL_PROMPTS),
        "passed": passed,
        "pass_rate": round(passed / float(len(GENERAL_PROMPTS)), 4),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "results": results,
    }


def evaluate_general_prompts(
    *,
    base_model: str = DEFAULT_QWEN3_MODEL,
    revision: str | None = DEFAULT_QWEN3_REVISION,
    adapter_dir: str | None = None,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model, tokenizer, stop_ids = load_qwen3_for_inference(
        base_model,
        revision=revision,
        adapter_dir=adapter_dir,
    )
    return _score_loaded_model(
        model,
        tokenizer,
        stop_ids,
        base_model=base_model,
        revision=revision,
        adapter_dir=adapter_dir,
        enable_thinking=enable_thinking,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        seed=seed,
        t0=t0,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="20-prompt general capability non-regression check for Qwen/Qwen3-8B.")
    ap.add_argument("--base-model", default=DEFAULT_QWEN3_MODEL)
    ap.add_argument("--revision", default=DEFAULT_QWEN3_REVISION)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--compare-adapter", default=None)
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable Qwen3 <think> mode identically across Base and Adapter (default: disabled for greedy T=0.0).",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "eval_general_qwen3_v4.json")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.compare_adapter:
        import torch
        from peft import PeftModel

        t0 = time.monotonic()
        model, tokenizer, stop_ids = load_qwen3_for_inference(
            args.base_model,
            revision=args.revision,
            adapter_dir=None,
        )
        base_out = _score_loaded_model(
            model,
            tokenizer,
            stop_ids,
            base_model=args.base_model,
            revision=args.revision,
            adapter_dir=None,
            enable_thinking=args.enable_thinking,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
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
            revision=args.revision,
            adapter_dir=args.compare_adapter,
            enable_thinking=args.enable_thinking,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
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
            base_model=args.base_model,
            revision=args.revision,
            adapter_dir=args.adapter_dir,
            enable_thinking=args.enable_thinking,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in {"results", "base_results"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
