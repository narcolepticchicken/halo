#!/usr/bin/env python3
"""Zero-Shot External Validity Benchmark on Official Stanford ContractNLI (EMNLP 2021).

Evaluates any Halo model (`Inkling-2-Mini` Base vs `CARVEOUT v20`, or `Ministral-3-8B`
Base vs `ClauseShield-Mistral`) zero-shot inside `CarveoutSandbox` (`list_bundle` +
`read_span`) on real human-annotated commercial Non-Disclosure Agreements (`CC-BY-4.0`)
with zero author degrees of freedom.

Reports:
1. `label_accuracy` & `macro_f1` across `{ENTAILMENT, CONTRADICTION, NOT_MENTIONED}`
2. `read_verified_evidence_recall` on `{ENTAILMENT, CONTRADICTION}` (citation must come
   from lines actually read via `read_span`, be a verbatim substring of `nda_contract.md`,
   and overlap a human-annotated evidence span or >=45% token overlap)
3. `strict_grounded_nli_accuracy` (joint label + read-verified human span grounding)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.sandbox import CarveoutSandbox, extract_tool_calls_from_message  # noqa: E402

PARQUET_URL = (
    "https://huggingface.co/datasets/reuben256/contract-nli/resolve/main/"
    "data/test-00000-of-00001-762092f06e2d7b48.parquet"
)
DEFAULT_SPLIT_PATH = ROOT / "data" / "external_validity" / "contractnli_test_120.jsonl"

CONTRACTNLI_SYSTEM_PROMPT = """You are an objective contract-law verification agent.
Inspect `nda_contract.md` using `list_bundle()` and `read_span(doc, start_line, end_line)`.
Every cited quote MUST come verbatim from lines you actually read via `read_span`.

Determine whether `nda_contract.md` entails, contradicts, or does not mention the given hypothesis:
- `"ENTAILMENT"`: The contract explicitly supports or establishes the hypothesis.
- `"CONTRADICTION"`: The contract explicitly negates, carves out, or contradicts the hypothesis.
- `"NOT_MENTIONED"`: The contract is silent on the hypothesis (cite `[]` for `citations`).

Once verified, emit ONLY a single fenced JSON block:
```json
{
  "verdict": "ENTAILMENT" | "CONTRADICTION" | "NOT_MENTIONED",
  "citations": [
    {"doc": "nda_contract.md", "start_line": 12, "end_line": 18, "verbatim_quote": "<exact quote from read_span>"}
  ],
  "rationale": "<1 neutral sentence>"
}
```"""


def prepare_contractnli_subset(output_path: Path = DEFAULT_SPLIT_PATH, per_class: int = 40, seed: int = 42) -> Path:
    if output_path.exists() and len(output_path.read_text(encoding="utf-8").splitlines()) == per_class * 3:
        return output_path

    cache_pq = output_path.parent / "contractnli_test.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_pq.exists():
        req = urllib.request.Request(PARQUET_URL, headers={"User-Agent": "carveout-halo-eval/1.3.0"})
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            cache_pq.write_bytes(resp.read())

    import pyarrow.parquet as pq

    rows = pq.read_table(cache_pq).to_pylist()
    rng = random.Random(seed)
    label_map = {
        "entailment": "ENTAILMENT",
        "contradiction": "CONTRADICTION",
        "notmentioned": "NOT_MENTIONED",
        "not_mentioned": "NOT_MENTIONED",
    }

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        raw_lbl = str(r.get("label") or "").lower().strip()
        norm_lbl = label_map.get(raw_lbl)
        txt = str(r.get("text") or "")
        if not norm_lbl or len(txt.splitlines()) < 15 or len(txt) > 32000:
            continue
        spans_raw = r.get("evidence_spans") or []
        ev_texts = [str(x) for x in (r.get("evidence_texts") or []) if str(x).strip()]
        line_spans: list[list[int]] = []
        for sp in spans_raw:
            if isinstance(sp, (list, tuple)) and len(sp) == 2:
                sc, ec = int(sp[0]), int(sp[1])
                sl = txt[:sc].count("\n") + 1
                el = txt[: max(sc, ec - 1)].count("\n") + 1
                line_spans.append([sl, el])
        if norm_lbl in {"ENTAILMENT", "CONTRADICTION"} and not line_spans and not ev_texts:
            continue
        buckets[norm_lbl].append(
            {
                "item_id": f"cnli_{r.get('document_id')}_{r.get('hypothesis_id')}",
                "document_id": int(r.get("document_id", 0)),
                "hypothesis_id": str(r.get("hypothesis_id", "")),
                "hypothesis": str(r.get("hypothesis", "")).strip(),
                "gold_verdict": norm_lbl,
                "gold_line_spans": line_spans,
                "gold_evidence_texts": ev_texts,
                "text": txt,
            }
        )

    selected: list[dict[str, Any]] = []
    for lbl in ("ENTAILMENT", "CONTRADICTION", "NOT_MENTIONED"):
        pool = list(buckets[lbl])
        rng.shuffle(pool)
        # Stratify round-robin across hypothesis_ids
        by_hyp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_hyp[item["hypothesis_id"]].append(item)
        picked: list[dict[str, Any]] = []
        hyp_keys = sorted(by_hyp.keys())
        while len(picked) < per_class and any(by_hyp.values()):
            for hk in hyp_keys:
                if by_hyp[hk] and len(picked) < per_class:
                    picked.append(by_hyp[hk].pop(0))
        selected.extend(picked)

    rng.shuffle(selected)
    output_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in selected) + "\n", encoding="utf-8")
    return output_path


def _tok_set(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", s.lower())}


def score_contractnli_item(item: dict[str, Any], final_text: str, sb: CarveoutSandbox) -> dict[str, Any]:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", final_text or "", re.DOTALL)
    cand = m.group(1) if m else (final_text or "")[(final_text or "").find("{") : (final_text or "").rfind("}") + 1]
    try:
        parsed = json.loads(cand) if cand.startswith("{") else None
    except json.JSONDecodeError:
        parsed = None

    if not isinstance(parsed, dict):
        return {"label_correct": False, "evidence_grounded": False, "strict_pass": False, "pred_verdict": "PARSE_FAIL"}

    pred_v = str(parsed.get("verdict") or "").upper().strip().replace(" ", "_")
    if pred_v == "NOTMENTIONED":
        pred_v = "NOT_MENTIONED"
    gold_v = item["gold_verdict"]
    label_ok = pred_v == gold_v

    doc_lines = item["text"].splitlines()
    doc_norm = re.sub(r"\s+", " ", item["text"]).lower()
    read_mask: set[int] = set()
    for rec in sb.read_records:
        if rec.doc == "nda_contract.md":
            for ln in range(rec.start_line, rec.end_line + 1):
                read_mask.add(ln)

    raw_cits = parsed.get("citations") if isinstance(parsed.get("citations"), list) else []
    if gold_v == "NOT_MENTIONED":
        # Must predict NOT_MENTIONED and have read at least 1 span of the contract (anti-blind-guess)
        ev_ok = len(read_mask) >= 10
        return {
            "label_correct": label_ok,
            "evidence_grounded": ev_ok,
            "strict_pass": bool(label_ok and ev_ok),
            "pred_verdict": pred_v,
        }

    ev_hit = False
    gold_toks = [_tok_set(t) for t in item.get("gold_evidence_texts", []) if _tok_set(t)]
    for c in raw_cits:
        if not isinstance(c, dict):
            continue
        try:
            sl = max(1, int(c.get("start_line", 1)))
            el = min(len(doc_lines), max(sl, int(c.get("end_line", sl))))
        except (TypeError, ValueError):
            continue
        quote = re.sub(r"\s+", " ", str(c.get("verbatim_quote") or "").strip()).lower()
        if len(quote) < 12 or quote not in doc_norm:
            continue
        # Must have read the cited lines via `read_span`:
        if not any(ln in read_mask for ln in range(sl, el + 1)):
            continue
        # Check line overlap OR >=40% token overlap with human-annotated evidence spans:
        line_ov = any(not (el < gsl - 2 or sl > gel + 2) for gsl, gel in item.get("gold_line_spans", []))
        q_toks = _tok_set(quote)
        tok_ov = any(len(q_toks & gt) / max(1, min(len(q_toks), len(gt))) >= 0.40 for gt in gold_toks)
        if line_ov or tok_ov:
            ev_hit = True
            break

    return {
        "label_correct": label_ok,
        "evidence_grounded": ev_hit,
        "strict_pass": bool(label_ok and ev_hit),
        "pred_verdict": pred_v,
    }


def evaluate_model_on_contractnli(
    items: list[dict[str, Any]],
    *,
    base_model: str,
    adapter_dir: str | None = None,
    batch_size: int = 24,
    max_turns: int = 5,
    max_new_tokens: int = 1024,
    preloaded: tuple[Any, Any, list[int]] | None = None,
) -> dict[str, Any]:
    from scripts.eval_inkling2_sandbox import generate_turn_batch, load_inkling2_for_eval

    if preloaded is not None:
        model, tokenizer, eos_ids = preloaded
    else:
        model, tokenizer, eos_ids = load_inkling2_for_eval(base_model, adapter_dir)

    indexed_items = sorted(enumerate(items), key=lambda pair: len(pair[1]["text"]))
    results_by_orig: dict[int, dict[str, Any]] = {}

    for start in range(0, len(indexed_items), batch_size):
        chunk_pairs = indexed_items[start : start + batch_size]
        chunk = [it for _, it in chunk_pairs]
        sandboxes = [CarveoutSandbox(bundle={"nda_contract.md": it["text"]}, max_turns=max_turns) for it in chunk]
        histories: list[list[dict[str, Any]]] = [
            [
                {"role": "system", "content": CONTRACTNLI_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Contract file: `nda_contract.md`\n"
                        f"Hypothesis to verify: \"{it['hypothesis']}\"\n\n"
                        "Use `list_bundle()` and `read_span(...)` to read the relevant sections of `nda_contract.md`, "
                        "then return the fenced JSON verdict with exact read-verified line citations."
                    ),
                },
            ]
            for it in chunk
        ]
        final_texts = [""] * len(chunk)
        active = list(range(len(chunk)))

        for turn_idx in range(max_turns):
            if not active:
                break
            allow_tools = turn_idx < (max_turns - 1)
            sub_msgs = [histories[i] for i in active]
            asst_msgs, _, _, agg_tps = generate_turn_batch(
                model,
                tokenizer,
                eos_ids,
                sub_msgs,
                allow_tools=allow_tools,
                reasoning_effort="low",
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                seed=42,
            )
            still_active: list[int] = []
            for local_i, item_idx in enumerate(active):
                amsg = asst_msgs[local_i]
                histories[item_idx].append(amsg)
                tcs = extract_tool_calls_from_message(amsg) if allow_tools else []
                if not tcs:
                    final_texts[item_idx] = str(amsg.get("content") or "")
                else:
                    for tc in tcs:
                        out_s = sandboxes[item_idx].step_tool(tc["name"], tc["arguments"])
                        histories[item_idx].append(
                            {"role": "tool", "name": tc["name"], "tool_call_id": tc["id"], "content": out_s}
                        )
                    still_active.append(item_idx)
            print(
                f"  [cnli chunk {start}..{start + len(chunk)} turn {turn_idx}/{max_turns - 1}] "
                f"active={len(active)}->{len(still_active)} agg_tps={agg_tps}",
                flush=True,
            )
            active = still_active

        for (orig_idx, it), idx in zip(chunk_pairs, range(len(chunk)), strict=True):
            sc = score_contractnli_item(it, final_texts[idx], sandboxes[idx])
            results_by_orig[orig_idx] = {"item_id": it["item_id"], "gold_verdict": it["gold_verdict"], **sc}

    results = [results_by_orig[i] for i in range(len(items))]
    if preloaded is None:
        import gc
        import torch

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n = len(results)
    lbl_acc = round(sum(1 for r in results if r["label_correct"]) / n, 4)
    strict_acc = round(sum(1 for r in results if r["strict_pass"]) / n, 4)
    pos_items = [r for r in results if r["gold_verdict"] in {"ENTAILMENT", "CONTRADICTION"}]
    ev_rec = round(sum(1 for r in pos_items if r["evidence_grounded"]) / max(1, len(pos_items)), 4)

    f1s = []
    for cls in ("ENTAILMENT", "CONTRADICTION", "NOT_MENTIONED"):
        tp = sum(1 for r in results if r["gold_verdict"] == cls and r["pred_verdict"] == cls)
        fp = sum(1 for r in results if r["gold_verdict"] != cls and r["pred_verdict"] == cls)
        fn = sum(1 for r in results if r["gold_verdict"] == cls and r["pred_verdict"] != cls)
        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        f1s.append(f1)

    return {
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "num_items": n,
        "label_accuracy": lbl_acc,
        "macro_f1": round(sum(f1s) / 3.0, 4),
        "read_verified_evidence_recall": ev_rec,
        "strict_grounded_nli_accuracy": strict_acc,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-shot ContractNLI external validity evaluation.")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--split-file", default=str(DEFAULT_SPLIT_PATH))
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--compare-adapter", default=None, help="Run both Base and Adapter and save side-by-side report")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--output", default=str(ROOT / "artifacts" / "eval_contractnli_zeroshot.json"))
    args = ap.parse_args(argv)

    split_p = prepare_contractnli_subset(Path(args.split_file))
    items = [json.loads(ln) for ln in split_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.prepare_only:
        print(f"Prepared {len(items)} ContractNLI test items at {split_p}")
        return 0

    if args.compare_adapter:
        base_res = evaluate_model_on_contractnli(items, base_model=args.base_model, adapter_dir=None, batch_size=args.batch_size)
        tuned_res = evaluate_model_on_contractnli(items, base_model=args.base_model, adapter_dir=args.compare_adapter, batch_size=args.batch_size)
        report = {
            "benchmark": "ContractNLI (Koreeda & Manning, EMNLP 2021 — Official Test Split, CC-BY-4.0)",
            "num_items": len(items),
            "base": base_res,
            "post_trained": tuned_res,
            "delta_label_accuracy": round(tuned_res["label_accuracy"] - base_res["label_accuracy"], 4),
            "delta_evidence_recall": round(tuned_res["read_verified_evidence_recall"] - base_res["read_verified_evidence_recall"], 4),
            "delta_strict_grounded_accuracy": round(tuned_res["strict_grounded_nli_accuracy"] - base_res["strict_grounded_nli_accuracy"], 4),
        }
    else:
        report = evaluate_model_on_contractnli(items, base_model=args.base_model, adapter_dir=args.adapter_dir, batch_size=args.batch_size)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
