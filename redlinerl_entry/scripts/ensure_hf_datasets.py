#!/usr/bin/env python3
"""Fetch RedlineRL benchmark and training JSONL splits from Hugging Face Hub into a scratch
directory outside the repository working tree.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

DEFAULT_DATA_REPO = "narcolepticchicken/litil-clause-redliner-ministral-data"

ARTIFACT_MAP: dict[str, str] = {
    "train": "redlinerl_bench/train.jsonl",
    "val": "redlinerl_bench/val.jsonl",
    "test": "redlinerl_bench/test.jsonl",
    "sft_v3": "halo_sft/redlinerl_ministral3_v3_sft_train.jsonl",
    "dapo_v3": "halo_offline_grpo/redlinerl_ministral3_v3_dapo.jsonl",
    "sft_v4": "halo_sft/redlinerl_ministral3_v4_sft_train.jsonl",
    "dapo_v4": "halo_offline_grpo/redlinerl_ministral3_v4_dapo.jsonl",
}


def ensure_artifacts(
    keys: list[str],
    *,
    repo_id: str,
    output_dir: Path,
) -> dict[str, str]:
    from huggingface_hub import get_token, hf_hub_download

    tok = os.environ.get("HF_TOKEN") or get_token()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, str] = {}

    for key in keys:
        rel_path = ARTIFACT_MAP.get(key, key)
        local_target = output_dir / rel_path
        if local_target.exists() and local_target.stat().st_size > 0:
            resolved[key] = str(local_target)
            continue
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rel_path,
                local_dir=str(output_dir),
                token=tok,
            )
        )
        if not downloaded.exists() or downloaded.stat().st_size == 0:
            raise FileNotFoundError(f"Failed to fetch {rel_path} from {repo_id}")
        if downloaded.resolve() != local_target.resolve():
            local_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, local_target)
        resolved[key] = str(local_target)
    return resolved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download RedlineRL JSONL splits from Hugging Face Hub into scratch.")
    ap.add_argument(
        "--repo-id",
        default=os.environ.get("REDLINERL_DATA_REPO", DEFAULT_DATA_REPO),
    )
    ap.add_argument(
        "--keys",
        default="train,val,test,sft_v3,dapo_v3",
        help="Comma-separated keys or relative Hub filenames to fetch.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "redlinerl_ministral3_hf_data",
    )
    ap.add_argument("--print-path-for", default="", help="If set, print only the local path for this key.")
    args = ap.parse_args(argv)

    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    resolved = ensure_artifacts(keys, repo_id=args.repo_id, output_dir=args.output_dir)
    if args.print_path_for:
        print(resolved[args.print_path_for])
    else:
        print(json.dumps(resolved, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
