#!/usr/bin/env python3
"""Compile deterministic RedlineRL train/val/test JSONL splits and manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from redlinerl.benchmark_generator import (  # noqa: E402
    build_split_manifest,
    generate_fresh_redlinerl_items,
    generate_redlinerl_splits,
)
from redlinerl.schemas import save_items_jsonl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate RedlineRL zero-leakage benchmark splits.")
    ap.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, default=ROOT / "data" / "redlinerl_bench")
    ap.add_argument("--fresh-seed", type=int, default=None, help="Generate brand-new unseen 4-gate verified RedlineRL clauses with this seed.")
    ap.add_argument("--fresh-out", type=Path, default=None, help="Output JSONL path for --fresh-seed.")
    ap.add_argument("--fresh-templates", type=int, default=6, help="Number of unseen 5-family templates for --fresh-seed (default: 6 = 30 clauses).")
    args = ap.parse_args(argv)

    if args.fresh_seed is not None:
        fresh_out = args.fresh_out or Path(f"/tmp/fresh_redlinerl_seed_{args.fresh_seed}.jsonl")
        fresh_items = generate_fresh_redlinerl_items(seed=args.fresh_seed, num_templates=args.fresh_templates)
        fresh_out.parent.mkdir(parents=True, exist_ok=True)
        save_items_jsonl(fresh_items, fresh_out)
        print(
            json.dumps(
                {
                    "benchmark": "RedlineRL-FreshHoldout",
                    "fresh_seed": args.fresh_seed,
                    "output_path": str(fresh_out),
                    "num_clauses": len(fresh_items),
                    "num_templates": args.fresh_templates,
                    "gold_oracle_4gate_verified": True,
                    "zero_overlap_with_train_val_test": True,
                },
                indent=2,
            )
        )
        return 0

    splits = generate_redlinerl_splits()
    manifest = build_split_manifest(splits)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, items in splits.items():
        save_items_jsonl(items, args.out_dir / f"{split_name}.jsonl")

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir), "manifest": manifest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
