#!/usr/bin/env python3
"""Fail-closed Hugging Face Hub dataset hydration for CARVEOUT (`ft-inkling`).

Hydrates `carveout_entry/data/` (or `--target-dir`) from `narcolepticchicken/litil-clause-audit-data`
using `huggingface_hub.snapshot_download` whenever full dataset splits are not already on disk.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

CARVEOUT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIR = CARVEOUT_ROOT / "data"
DEFAULT_REPO_ID = os.environ.get("CARVEOUT_HF_DATASET_REPO", "narcolepticchicken/litil-clause-audit-data")

REQUIRED_BY_PROFILE: dict[str, tuple[str, ...]] = {
    "eval": (
        "carveout_bench/test.jsonl",
        "carveout_bench/val.jsonl",
        "carveout_bench/manifest.json",
        "real_world_transfer/eval.jsonl",
        "untouched_blind30_transfer/eval.jsonl",
        "external_validity/contractnli_test_120.jsonl",
        "flagship_clean_bundles.json",
    ),
    "train": (
        "carveout_bench/train.jsonl",
        "carveout_bench/val.jsonl",
        "halo_sft/train_sft_verified.jsonl",
        "halo_sft/val_sft_verified.jsonl",
        "halo_offline_grpo/train_offline_grpo.jsonl",
        "halo_offline_grpo/val_offline_grpo.jsonl",
        "halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz",
    ),
    "all": (
        "carveout_bench/train.jsonl",
        "carveout_bench/val.jsonl",
        "carveout_bench/test.jsonl",
        "carveout_bench/manifest.json",
        "halo_sft/train_sft_verified.jsonl",
        "halo_sft/val_sft_verified.jsonl",
        "halo_offline_grpo/train_offline_grpo.jsonl",
        "halo_offline_grpo/val_offline_grpo.jsonl",
        "halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz",
        "halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz",
        "real_world_transfer/eval.jsonl",
        "untouched_blind30_transfer/eval.jsonl",
        "external_validity/contractnli_test_120.jsonl",
        "external_validity/contractnli_test.parquet",
        "flagship_clean_bundles.json",
    ),
}

ALLOW_PATTERNS_BY_PROFILE: dict[str, list[str]] = {
    "eval": [
        "carveout_bench/test.jsonl",
        "carveout_bench/val.jsonl",
        "carveout_bench/manifest.json",
        "carveout_bench/README.md",
        "real_world_transfer/**",
        "untouched_blind30_transfer/**",
        "external_validity/contractnli_test_120.jsonl",
        "flagship_clean_bundles.json",
    ],
    "train": [
        "carveout_bench/train.jsonl",
        "carveout_bench/val.jsonl",
        "carveout_bench/manifest.json",
        "halo_sft/**",
        "halo_offline_grpo/**",
    ],
    "all": [
        "carveout_bench/**",
        "halo_sft/**",
        "halo_offline_grpo/**",
        "real_world_transfer/**",
        "untouched_blind30_transfer/**",
        "external_validity/**",
        "flagship_clean_bundles.json",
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
        hydrated_fb = target_dir / "flagship_clean_bundles.json"
        art_fb = CARVEOUT_ROOT / "artifacts" / "flagship_clean_bundles.json"
        if target_dir.resolve() == DEFAULT_TARGET_DIR.resolve() and hydrated_fb.is_file() and not art_fb.is_file():
            art_fb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hydrated_fb, art_fb)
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

    hydrated_fb = target_dir / "flagship_clean_bundles.json"
    art_fb = CARVEOUT_ROOT / "artifacts" / "flagship_clean_bundles.json"
    if target_dir.resolve() == DEFAULT_TARGET_DIR.resolve() and hydrated_fb.is_file() and not art_fb.is_file():
        art_fb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hydrated_fb, art_fb)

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
    parser = argparse.ArgumentParser(description="Hydrate CARVEOUT datasets from Hugging Face Hub.")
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
