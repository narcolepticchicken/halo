#!/usr/bin/env python3
"""Fail-closed Hugging Face Hub dataset hydration for CARVEOUT (`ft-hf`).

Hydrates `ft_hf_entry/data/` (or `--target-dir`) from
`narcolepticchicken/litil-clause-verifier-data` using `huggingface_hub.snapshot_download`
whenever full dataset splits are absent locally.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ENTRY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIR = ENTRY_ROOT / "data"
DEFAULT_REPO_ID = os.environ.get(
    "CARVEOUT_HF_DATA_REPO",
    "narcolepticchicken/litil-clause-verifier-data",
)

REQUIRED_BY_PROFILE: dict[str, tuple[str, ...]] = {
    "eval": (
        "policy_boxes_5axis_dev.jsonl",
        "policy_boxes_5axis_val.jsonl",
        "real_world_blind_5axis.jsonl",
        "public_vendor_url_pointers.json",
        "flagship_clean_bundles.json",
    ),
    "train": (
        "policy_boxes_5axis_train.jsonl",
        "halo_5axis_qwen3_v4/manifest.json",
        "halo_5axis_qwen3_v4/sft_train.jsonl",
        "halo_5axis_qwen3_v5/manifest.json",
        "halo_5axis_qwen3_v5/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v6/manifest.json",
        "halo_5axis_qwen3_v6/sft_train.jsonl",
        "halo_5axis_qwen3_v6/offline_grpo_train.jsonl",
    ),
    "all": (
        "policy_boxes_5axis_train.jsonl",
        "policy_boxes_5axis_val.jsonl",
        "policy_boxes_5axis_dev.jsonl",
        "real_world_blind_5axis.jsonl",
        "public_vendor_url_pointers.json",
        "flagship_clean_bundles.json",
        "halo_5axis_qwen3/sft_train.jsonl",
        "halo_5axis_qwen3/sft_val.jsonl",
        "halo_5axis_qwen3/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v4/manifest.json",
        "halo_5axis_qwen3_v4/items_train.jsonl",
        "halo_5axis_qwen3_v4/items_val.jsonl",
        "halo_5axis_qwen3_v4/sft_train.jsonl",
        "halo_5axis_qwen3_v4/sft_val.jsonl",
        "halo_5axis_qwen3_v4/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v4/smoke_synthetic_fixture.jsonl",
        "halo_5axis_qwen3_v5/manifest.json",
        "halo_5axis_qwen3_v5/items_train.jsonl",
        "halo_5axis_qwen3_v5/items_val.jsonl",
        "halo_5axis_qwen3_v5/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v5/whitecircle_qwen3_v5_rl_receipt.json",
        "halo_5axis_qwen3_v6/manifest.json",
        "halo_5axis_qwen3_v6/items_train.jsonl",
        "halo_5axis_qwen3_v6/items_val.jsonl",
        "halo_5axis_qwen3_v6/sft_train.jsonl",
        "halo_5axis_qwen3_v6/sft_val.jsonl",
        "halo_5axis_qwen3_v6/offline_grpo_train.jsonl",
        "zdr_policy_boxes_train.jsonl",
        "zdr_policy_boxes_val.jsonl",
        "zdr_policy_boxes_dev.jsonl",
        "halo_zdr_qwen3/sft_train.jsonl",
        "halo_zdr_qwen3/sft_val.jsonl",
        "halo_zdr_qwen3/offline_grpo_train.jsonl",
        "carveout_bench/manifest.json",
        "carveout_bench/train.jsonl",
        "carveout_bench/val.jsonl",
        "carveout_bench/test.jsonl",
    ),
}

ALLOW_PATTERNS_BY_PROFILE: dict[str, list[str]] = {
    "eval": [
        "policy_boxes_5axis_dev.jsonl",
        "policy_boxes_5axis_val.jsonl",
        "real_world_blind_5axis.jsonl",
        "public_vendor_url_pointers.json",
        "flagship_clean_bundles.json",
    ],
    "train": [
        "policy_boxes_5axis_train.jsonl",
        "halo_5axis_qwen3_v4/manifest.json",
        "halo_5axis_qwen3_v4/sft_train.jsonl",
        "halo_5axis_qwen3_v5/manifest.json",
        "halo_5axis_qwen3_v5/offline_grpo_train.jsonl",
        "halo_5axis_qwen3_v6/manifest.json",
        "halo_5axis_qwen3_v6/sft_train.jsonl",
        "halo_5axis_qwen3_v6/offline_grpo_train.jsonl",
    ],
    "all": [
        "policy_boxes_5axis_*.jsonl",
        "real_world_blind_5axis.jsonl",
        "public_vendor_url_pointers.json",
        "flagship_clean_bundles.json",
        "halo_5axis_qwen3/**",
        "halo_5axis_qwen3_v4/**",
        "halo_5axis_qwen3_v5/**",
        "halo_5axis_qwen3_v6/**",
        "zdr_policy_boxes_*.jsonl",
        "halo_zdr_qwen3/**",
        "carveout_bench/**",
    ],
}


def _missing_files(target_dir: Path, required: tuple[str, ...]) -> list[str]:
    missing: list[str] = []
    for rel in required:
        p = target_dir / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(rel)
    return missing


def ensure_hf_datasets(
    target_dir: Path = DEFAULT_TARGET_DIR,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    profile: str = "all",
    quiet: bool = False,
) -> dict[str, object]:
    if profile not in REQUIRED_BY_PROFILE:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(REQUIRED_BY_PROFILE)}")

    required = REQUIRED_BY_PROFILE[profile]
    missing_before = _missing_files(target_dir, required)
    if not missing_before:
        summary = {
            "repo_id": repo_id,
            "target_dir": str(target_dir),
            "profile": profile,
            "hydrated_from_hub": False,
            "verified_files": len(required),
        }
        if not quiet:
            print(json.dumps(summary), flush=True)
        return summary

    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=ALLOW_PATTERNS_BY_PROFILE[profile],
    )
    shutil.rmtree(target_dir / ".cache", ignore_errors=True)

    missing_after = _missing_files(target_dir, required)
    if missing_after:
        raise RuntimeError(
            f"Fail-closed: dataset hydration from '{repo_id}' into '{target_dir}' left missing/empty files: {missing_after}"
        )

    summary = {
        "repo_id": repo_id,
        "target_dir": str(target_dir),
        "profile": profile,
        "hydrated_from_hub": True,
        "downloaded_missing_count": len(missing_before),
        "verified_files": len(required),
    }
    if not quiet:
        print(json.dumps(summary), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hydrate ft-hf Qwen3 5-axis datasets from Hugging Face Hub.")
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--profile", choices=sorted(REQUIRED_BY_PROFILE), default="all")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        ensure_hf_datasets(
            args.target_dir.resolve(),
            repo_id=args.repo_id,
            profile=args.profile,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
