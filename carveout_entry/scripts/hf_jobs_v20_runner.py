#!/usr/bin/env python3
"""Hugging Face Jobs Runner for Round-2 (`v20`) Iterative Multi-Turn Sampled-Token DAPO (`huggingface` grant).

Runs Halo's official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on Hugging Face Jobs
(`h200` / `h200x4` / `h200x8`, 141 GB H200s with 3-24 TB local NVMe) backed by the private bucket
`hf://buckets/narcolepticchicken/carveout-halo-v20` and guarded by `BudgetGuard` (`<= $115` of `$150` grant).

Stages:
  sync-bundle   Audit for secrets, tar compact CARVEOUT bundle + `v19` champion adapter, upload to private bucket
  smoke         1x `h200` (~4 min): verify `v20` rollout -> `merge_peft_adapters` -> `v20` DAPO -> `r=48` compose + load
  rollout-wave  2x `h200x8` (16 H200 shards in parallel): collect `1,200` Round-2 multi-turn rollouts from `v19`
  train         1x `h200`: merge 16 shards, fold `v19` on NVMe, train 3.0-epoch `v20` DAPO, stage `r=48` adapters
  eval-val      1x `h200x8`: side-by-side `Base`, `v19_ep3_100`, and all 4 `v20` `r=48` checkpoints on `val.jsonl`
  eval-test     1x `h200x8`: apples-to-apples 3-seed `test.jsonl` (`Base`, `v19`, `v20` winner) + Transfer + General
  inspect       Inspect status of one or more HF Job IDs
  logs          Fetch tail logs of an HF Job ID
  pull          Download `v20` dataset, telemetry, eval JSONs, and `r=48` checkpoints from private bucket
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tarfile
import tempfile
import time
from typing import Any

from huggingface_hub import (
    HfApi,
    Volume,
    cancel_job,
    fetch_job_logs,
    get_token,
    inspect_job,
    run_job,
)

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402
from scripts.outbound_security_audit import audit_directory  # noqa: E402


HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_BUCKET_ID = "narcolepticchicken/carveout-halo-v20"

FLAVOR_HOURLY_USD: dict[str, float] = {
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "h200x8": 40.00,
}

BUNDLE_INCLUDE_PATHS: tuple[str, ...] = (
    "pyproject.toml",
    "carveout",
    "configs",
    "data/carveout_bench",
    "data/real_world_transfer",
    "scripts",
    "tests",
    "checkpoints/inkling2-mini-v19-champion-lora",
)

BUNDLE_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    ".env",
    "__pycache__",
    ".pyc",
    ".pytest_cache",
    ".DS_Store",
    "halo-upstream",
)


def _require_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("Missing HF token. Run `hf auth login` first.")
    return tok


def _ensure_private_bucket(api: HfApi, bucket_id: str) -> None:
    api.create_bucket(bucket_id, private=True, exist_ok=True)
    info = api.bucket_info(bucket_id)
    if not info.private:
        raise RuntimeError(f"Refusing to use non-private HF bucket {bucket_id} before public release!")


def build_and_upload_bundle(bucket_id: str = DEFAULT_BUCKET_ID, *, dry_run: bool = False) -> dict[str, Any]:
    """Audit workspace for secret leaks, build compact `.tar.gz`, and upload to private HF bucket."""
    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Outbound security audit FAILED: {sec['violations']}")

    v19_dir = ROOT / "checkpoints" / "inkling2-mini-v19-champion-lora"
    if not (v19_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing Stage-1 v19 champion adapter in {v19_dir}")

    added_files: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "carveout_v20_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
            for rel in BUNDLE_INCLUDE_PATHS:
                src = ROOT / rel
                if not src.exists():
                    continue
                if src.is_file():
                    tf.add(src, arcname=rel)
                    added_files.append(rel)
                    continue
                for fpath in sorted(src.rglob("*")):
                    if not fpath.is_file():
                        continue
                    rel_str = fpath.relative_to(ROOT).as_posix()
                    if any(bad in rel_str for bad in BUNDLE_EXCLUDE_SUBSTRINGS):
                        continue
                    tf.add(fpath, arcname=rel_str)
                    added_files.append(rel_str)

        size_mb = round(tar_path.stat().st_size / (1024 * 1024), 2)
        summary = {
            "bucket_id": bucket_id,
            "remote_path": "bundle/carveout_v20_bundle.tar.gz",
            "file_count": len(added_files),
            "bundle_size_mb": size_mb,
            "dry_run": dry_run,
        }
        if not dry_run:
            api = HfApi(token=_require_hf_token())
            _ensure_private_bucket(api, bucket_id)
            api.batch_bucket_files(
                bucket_id,
                add=[(tar_path, "bundle/carveout_v20_bundle.tar.gz")],
            )
        return summary


def _bootstrap_shell_prefix() -> str:
    return (
        "set -euo pipefail; "
        "export HF_HOME=/tmp/hf; "
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; "
        "mkdir -p /tmp/hf /tmp/carveout /outputs/v20/shards /outputs/v20/adapters /outputs/v20/eval; "
        "tar -xzf /outputs/bundle/carveout_v20_bundle.tar.gz -C /tmp/carveout; "
        "ln -sfn /tmp/carveout /carveout; "
    )


def _prewarm_inkling2_shell() -> str:
    return (
        "python -c 'from huggingface_hub import snapshot_download; "
        "p = snapshot_download(\"thinkingmachines/Inkling-2-Mini\"); "
        "print(\"[prewarm] Inkling-2-Mini cached at\", p, flush=True)'; "
    )


def build_stage_job_specs(
    stage: str,
    *,
    num_shards: int = 16,
    winner_name: str = "v20_ep3_100",
) -> list[dict[str, Any]]:
    """Build deterministic HF Job specs with estimated hours and USD cost."""
    boot = _bootstrap_shell_prefix()
    prewarm = _prewarm_inkling2_shell()
    v19_champ = "/carveout/checkpoints/inkling2-mini-v19-champion-lora"

    if stage == "smoke":
        script = (
            boot
            + prewarm
            + f"CUDA_VISIBLE_DEVICES=0 python /carveout/scripts/collect_multiturn_trajectories_v19.py "
            f"--preset=v20 --adapter-dir={v19_champ} --max-episodes=2 --override-group-size=4 "
            "--rollout-temp=1.0 --max-turns=5 --max-new-tokens=1024 --batch-size=8 --seed=1042 "
            "--ensure-min-smoke-groups=2 --output=/tmp/v20_smoke.jsonl.gz; "
            f"CUDA_VISIBLE_DEVICES=0 python scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir={v19_champ} --output_dir=/tmp/v19_merged_bf16 --dtype=bfloat16 --device_map=cuda:0; "
            "sed 's|data/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz|/tmp/v20_smoke.jsonl.gz|' "
            "/carveout/configs/halo/offline_grpo_inkling2_mini_v20_round2_lora.yaml > /tmp/v20_smoke.yaml; "
            "CUDA_VISIBLE_DEVICES=0 python /carveout/scripts/halo_multiturn_dapo_train.py /tmp/v20_smoke.yaml "
            "--model_name_or_path=/tmp/v19_merged_bf16 --max_steps=2 --eval_strategy=no "
            "--save_strategy=steps --save_steps=2 --gradient_accumulation_steps=2 "
            "--output_dir=/tmp/v20_smoke_raw --overwrite_output_dir=true --report_to=none; "
            "python /carveout/scripts/stage_v19_checkpoints.py "
            "--raw-dir=/tmp/v20_smoke_raw --ep1-dir=/tmp/v20_s_ep1 --ep2-dir=/tmp/v20_s_ep2 "
            "--ep2-s075-dir=/tmp/v20_s_ep2_075 --ep3-dir=/tmp/v20_s_ep3 "
            f"--telemetry-out=/outputs/v20/eval/smoke_telemetry.json --compose-with-stage1-dir={v19_champ}; "
            "CUDA_VISIBLE_DEVICES=0 python /carveout/scripts/eval_inkling2_sandbox.py "
            "--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir=/tmp/v20_s_ep3 "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl --max-episodes=1 --seeds=42 "
            "--temperature=0.6 --max-new-tokens=1536 --output=/outputs/v20/eval/smoke_eval.json; "
            "echo '[SMOKE_OK] v20 end-to-end smoke preflight passed!'"
        )
        return [
            {
                "label": "carveout-v20-smoke",
                "flavor": "h200",
                "timeout": "25m",
                "estimated_hours": 0.14,
                "script": script,
            }
        ]

    if stage == "rollout-wave":
        if num_shards != 16:
            raise ValueError("rollout-wave expects num_shards=16 across 2x h200x8 nodes.")
        specs: list[dict[str, Any]] = []
        for node_idx, shard_range in enumerate((range(0, 8), range(8, 16))):
            worker_launches: list[str] = []
            for gpu_idx, s_idx in enumerate(shard_range):
                s_gz = f"/outputs/v20/shards/v20_s16_{s_idx}.jsonl.gz"
                s_log = f"/tmp/shard_{s_idx}.log"
                worker_launches.append(
                    f"(if [ ! -s {s_gz} ]; then "
                    f"CUDA_VISIBLE_DEVICES={gpu_idx} HF_HUB_OFFLINE=1 "
                    f"python /carveout/scripts/collect_multiturn_trajectories_v19.py "
                    f"--preset=v20 --adapter-dir={v19_champ} --shard-idx={s_idx} --num-shards=16 "
                    f"--rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=12 --seed=1042 "
                    f"--output={s_gz} > {s_log} 2>&1; "
                    f"fi) & PIDS+=($!); "
                )
            script = (
                boot
                + prewarm
                + "PIDS=(); "
                + "".join(worker_launches)
                + "FAIL=0; for pid in \"${PIDS[@]}\"; do wait \"$pid\" || FAIL=1; done; "
                + "for f in /tmp/shard_*.log; do [ -f \"$f\" ] && echo \"=== $f ===\" && tail -n 20 \"$f\"; done; "
                + "if [ \"$FAIL\" -ne 0 ]; then echo '[ERROR] One or more rollout shards failed'; exit 1; fi; "
                + f"echo '[ROLLOUT_NODE_{node_idx}_OK]'"
            )
            specs.append(
                {
                    "label": f"carveout-v20-rollouts-node{node_idx}",
                    "flavor": "h200x8",
                    "timeout": "2h",
                    "estimated_hours": 0.55,
                    "script": script,
                }
            )
        return specs

    if stage == "train":
        shard_inputs = " ".join(f"/outputs/v20/shards/v20_s16_{i}.jsonl.gz" for i in range(num_shards))
        merged_gz = "/outputs/v20/v20_round2_multiturn_sampled_grpo.jsonl.gz"
        val_candidates = [
            (0, "base_h200", ""),
            (1, "v19_ep3_100_h200", f"--adapter-dir={v19_champ}"),
            (2, "v20_ep1_100", "--adapter-dir=/outputs/v20/adapters/v20_ep1_100"),
            (3, "v20_ep2_s075", "--adapter-dir=/outputs/v20/adapters/v20_ep2_s075"),
            (4, "v20_ep2_100", "--adapter-dir=/outputs/v20/adapters/v20_ep2_100"),
            (5, "v20_ep3_100", "--adapter-dir=/outputs/v20/adapters/v20_ep3_100"),
        ]
        val_launches = [
            f"(CUDA_VISIBLE_DEVICES={gpu_idx} HF_HUB_OFFLINE=1 "
            f"python /carveout/scripts/eval_inkling2_sandbox.py "
            f"--base-model=thinkingmachines/Inkling-2-Mini {ad_arg} "
            f"--eval-file=/carveout/data/carveout_bench/val.jsonl "
            f"--batch-size=18 --max-new-tokens=2560 --seeds=42 --temperature=0.6 "
            f"--output=/outputs/v20/eval/eval_val_{tag}.json > /tmp/val_{tag}.log 2>&1) & PIDS+=($!); "
            for gpu_idx, tag, ad_arg in val_candidates
        ]
        script = (
            boot
            + prewarm
            + f"python /carveout/scripts/collect_multiturn_trajectories_v19.py "
            f"--preset=v20 --merge-inputs {shard_inputs} --seed=1042 --output={merged_gz}; "
            f"CUDA_VISIBLE_DEVICES=0 python scripts/after_training/merge_peft_adapters.py "
            f"--adapter_dir={v19_champ} --output_dir=/tmp/v19_merged_bf16 --dtype=bfloat16 --device_map=cuda:0; "
            f"sed 's|data/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz|{merged_gz}|' "
            "/carveout/configs/halo/offline_grpo_inkling2_mini_v20_round2_lora.yaml > /tmp/v20_dapo.yaml; "
            "rm -rf /tmp/v20_raw; "
            "torchrun --nproc_per_node=8 /carveout/scripts/halo_multiturn_dapo_train.py /tmp/v20_dapo.yaml "
            "--model_name_or_path=/tmp/v19_merged_bf16 --gradient_accumulation_steps=4 --test_size=0.12 "
            "--output_dir=/tmp/v20_raw --overwrite_output_dir=true --report_to=none; "
            "python /carveout/scripts/stage_v19_checkpoints.py "
            "--raw-dir=/tmp/v20_raw "
            "--ep1-dir=/outputs/v20/adapters/v20_ep1_100 "
            "--ep2-dir=/outputs/v20/adapters/v20_ep2_100 "
            "--ep2-s075-dir=/outputs/v20/adapters/v20_ep2_s075 "
            "--ep3-dir=/outputs/v20/adapters/v20_ep3_100 "
            "--telemetry-out=/outputs/v20/eval/eval_v20_dapo_telemetry.json "
            f"--compose-with-stage1-dir={v19_champ}; "
            "echo '[V20_TRAIN_OK] Starting immediate 6-GPU val.jsonl scoreboard...'; "
            "PIDS=(); "
            + "".join(val_launches)
            + "FAIL=0; for pid in \"${PIDS[@]}\"; do wait \"$pid\" || FAIL=1; done; "
            + "for f in /tmp/val_*.log; do [ -f \"$f\" ] && echo \"=== $f ===\" && tail -n 12 \"$f\"; done; "
            + "if [ \"$FAIL\" -ne 0 ]; then exit 1; fi; "
            + "python -c 'import glob, json; "
            "for p in sorted(glob.glob(\"/outputs/v20/eval/eval_val_*.json\")): "
            "  d=json.load(open(p)); "
            "  print(p.split(\"/\")[-1], \"ep=\", d[\"mean_episode_pass_rate\"], \"triplet=\", d[\"mean_strict_triplet_pass_rate\"])'; "
            + "echo '[V20_TRAIN_AND_VAL_OK]'"
        )
        return [
            {
                "label": "carveout-v20-train-and-val-h200x8",
                "flavor": "h200x8",
                "timeout": "3h",
                "estimated_hours": 0.75,
                "script": script,
            }
        ]

    if stage == "eval-val":
        candidates = [
            (0, "base_h200", ""),
            (1, "v19_ep3_100_h200", f"--adapter-dir={v19_champ}"),
            (2, "v20_ep1_100", "--adapter-dir=/outputs/v20/adapters/v20_ep1_100"),
            (3, "v20_ep2_s075", "--adapter-dir=/outputs/v20/adapters/v20_ep2_s075"),
            (4, "v20_ep2_100", "--adapter-dir=/outputs/v20/adapters/v20_ep2_100"),
            (5, "v20_ep3_100", "--adapter-dir=/outputs/v20/adapters/v20_ep3_100"),
        ]
        launches = []
        for gpu_idx, tag, ad_arg in candidates:
            out_json = f"/outputs/v20/eval/eval_val_{tag}.json"
            launches.append(
                f"(CUDA_VISIBLE_DEVICES={gpu_idx} HF_HUB_OFFLINE=1 "
                f"python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini {ad_arg} "
                f"--eval-file=/carveout/data/carveout_bench/val.jsonl "
                f"--batch-size=18 --max-new-tokens=2560 --seeds=42 --temperature=0.6 "
                f"--output={out_json} > /tmp/val_{tag}.log 2>&1) & PIDS+=($!); "
            )
        script = (
            boot
            + prewarm
            + "PIDS=(); "
            + "".join(launches)
            + "FAIL=0; for pid in \"${PIDS[@]}\"; do wait \"$pid\" || FAIL=1; done; "
            + "for f in /tmp/val_*.log; do [ -f \"$f\" ] && echo \"=== $f ===\" && tail -n 15 \"$f\"; done; "
            + "if [ \"$FAIL\" -ne 0 ]; then exit 1; fi; "
            + "python -c 'import glob, json; "
            "for p in sorted(glob.glob(\"/outputs/v20/eval/eval_val_*.json\")): "
            "  d=json.load(open(p)); "
            "  print(p.split(\"/\")[-1], \"ep=\", d[\"mean_episode_pass_rate\"], \"triplet=\", d[\"mean_strict_triplet_pass_rate\"])'; "
            + "echo '[V20_EVAL_VAL_OK]'"
        )
        return [
            {
                "label": "carveout-v20-eval-val",
                "flavor": "h200x8",
                "timeout": "45m",
                "estimated_hours": 0.22,
                "script": script,
            }
        ]

    if stage == "eval-test":
        win_dir = f"/outputs/v20/adapters/{winner_name}"
        tasks = [
            # GPUs 0, 1, 2: Base Seeds 42, 43, 44 (+ Base transfer & general on GPU 0/1 after test)
            (
                0,
                "base_s42",
                "CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini --eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=42 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_base_seed_42.json && "
                "CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini --eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=2560 --seeds=42,43,44 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_transfer_base_3seed.json",
            ),
            (
                1,
                "base_s43",
                "CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini --eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=43 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_base_seed_43.json && "
                "CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--output=/outputs/v20/eval/eval_h200_general_base.json",
            ),
            (
                2,
                "base_s44",
                "CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini --eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=44 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_base_seed_44.json",
            ),
            # GPUs 3, 4, 5: v20 Winner Seeds 42, 43, 44 (+ Transfer & General)
            (
                3,
                "v20_s42",
                f"CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={win_dir} "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=42 --temperature=0.6 "
                f"--output=/outputs/v20/eval/eval_h200_{winner_name}_seed_42.json && "
                f"CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={win_dir} "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=2560 --seeds=42,43,44 --temperature=0.6 "
                f"--output=/outputs/v20/eval/eval_h200_transfer_{winner_name}_3seed.json",
            ),
            (
                4,
                "v20_s43",
                f"CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={win_dir} "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=43 --temperature=0.6 "
                f"--output=/outputs/v20/eval/eval_h200_{winner_name}_seed_43.json && "
                f"CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_general_non_regression.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={win_dir} "
                f"--output=/outputs/v20/eval/eval_h200_general_{winner_name}.json",
            ),
            (
                5,
                "v20_s44",
                f"CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={win_dir} "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=44 --temperature=0.6 "
                f"--output=/outputs/v20/eval/eval_h200_{winner_name}_seed_44.json",
            ),
            # GPUs 6, 7: v19 Champion Seeds 42, 43, 44 on identical H200 hardware!
            (
                6,
                "v19_s42_43",
                f"CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={v19_champ} "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=42,43 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_v19_seed_42_43.json",
            ),
            (
                7,
                "v19_s44",
                f"CUDA_VISIBLE_DEVICES=7 HF_HUB_OFFLINE=1 python /carveout/scripts/eval_inkling2_sandbox.py "
                f"--base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={v19_champ} "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=2560 --seeds=44 --temperature=0.6 "
                "--output=/outputs/v20/eval/eval_h200_v19_seed_44.json",
            ),
        ]
        launches = [f"({cmd} > /tmp/test_{tag}.log 2>&1) & PIDS+=($!); " for _g, tag, cmd in tasks]
        agg_py = (
            "python -c '"
            "import json; from pathlib import Path\n"
            "def merge3(prefix, out_p):\n"
            "  parts=[json.loads(Path(f\"/outputs/v20/eval/{prefix}_seed_{s}.json\").read_text()) for s in (42,43,44)]\n"
            "  per={str(s): p[\"per_seed\"][str(s)] for s,p in zip((42,43,44), parts)}\n"
            "  common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[]))\n"
            "  nt=max(per[\"42\"][\"num_triplets\"],1)\n"
            "  out=dict(parts[0]); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per\n"
            "  out[\"eval_elapsed_seconds\"]=round(sum(p[\"eval_elapsed_seconds\"] for p in parts),2)\n"
            "  out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2)\n"
            "  out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4)\n"
            "  out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4)\n"
            "  out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4)\n"
            "  Path(out_p).write_text(json.dumps(out,indent=2)+\"\\n\")\n"
            "  print(out_p, \"ep=\", out[\"mean_episode_pass_rate\"], \"triplet=\", out[\"mean_strict_triplet_pass_rate\"])\n"
            "merge3(\"eval_h200_base\", \"/outputs/v20/eval/eval_h200_base_3seed.json\")\n"
            f"merge3(\"eval_h200_{winner_name}\", \"/outputs/v20/eval/eval_h200_{winner_name}_3seed.json\")\n"
            "p4243=json.loads(Path(\"/outputs/v20/eval/eval_h200_v19_seed_42_43.json\").read_text())\n"
            "p44=json.loads(Path(\"/outputs/v20/eval/eval_h200_v19_seed_44.json\").read_text())\n"
            "per={\"42\":p4243[\"per_seed\"][\"42\"],\"43\":p4243[\"per_seed\"][\"43\"],\"44\":p44[\"per_seed\"][\"44\"]}\n"
            "common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[]))\n"
            "nt=max(per[\"42\"][\"num_triplets\"],1)\n"
            "out=dict(p4243); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per\n"
            "out[\"eval_elapsed_seconds\"]=round(p4243[\"eval_elapsed_seconds\"]+p44[\"eval_elapsed_seconds\"],2)\n"
            "out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2)\n"
            "out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4)\n"
            "out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4)\n"
            "out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4)\n"
            "Path(\"/outputs/v20/eval/eval_h200_v19_3seed.json\").write_text(json.dumps(out,indent=2)+\"\\n\")\n"
            "print(\"/outputs/v20/eval/eval_h200_v19_3seed.json\", \"ep=\", out[\"mean_episode_pass_rate\"], \"triplet=\", out[\"mean_strict_triplet_pass_rate\"])\n"
            "'; "
        )
        script = (
            boot
            + prewarm
            + "PIDS=(); "
            + "".join(launches)
            + "FAIL=0; for pid in \"${PIDS[@]}\"; do wait \"$pid\" || FAIL=1; done; "
            + "for f in /tmp/test_*.log; do [ -f \"$f\" ] && echo \"=== $f ===\" && tail -n 15 \"$f\"; done; "
            + "if [ \"$FAIL\" -ne 0 ]; then exit 1; fi; "
            + agg_py
            + "echo '[V20_EVAL_TEST_OK]'"
        )
        return [
            {
                "label": f"carveout-v20-eval-test-{winner_name}",
                "flavor": "h200x8",
                "timeout": "2h",
                "estimated_hours": 0.45,
                "script": script,
            }
        ]

    raise ValueError(f"Unsupported stage: {stage}")


def submit_stage(
    stage: str,
    *,
    bucket_id: str = DEFAULT_BUCKET_ID,
    winner_name: str = "v20_ep3_100",
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    specs = build_stage_job_specs(stage, winner_name=winner_name)
    guard = BudgetGuard()
    total_est_usd = round(
        sum(sp["estimated_hours"] * FLAVOR_HOURLY_USD[sp["flavor"]] for sp in specs),
        2,
    )
    projected = guard.check_can_spend("huggingface", str(total_est_usd))

    results: list[dict[str, Any]] = []
    if dry_run:
        for sp in specs:
            est_usd = round(sp["estimated_hours"] * FLAVOR_HOURLY_USD[sp["flavor"]], 2)
            results.append(
                {
                    "dry_run": True,
                    "label": sp["label"],
                    "flavor": sp["flavor"],
                    "timeout": sp["timeout"],
                    "estimated_usd": est_usd,
                    "projected_hf_spend_usd": str(projected),
                    "image": HALO_HOPPER_IMAGE,
                    "bucket_id": bucket_id,
                }
            )
        return results

    hf_token = _require_hf_token()
    api = HfApi(token=hf_token)
    _ensure_private_bucket(api, bucket_id)

    for sp in specs:
        est_usd = round(sp["estimated_hours"] * FLAVOR_HOURLY_USD[sp["flavor"]], 2)
        job = run_job(
            image=HALO_HOPPER_IMAGE,
            command=["bash", "-lc", sp["script"]],
            flavor=sp["flavor"],
            timeout=sp["timeout"],
            env={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/tmp/hf",
                "CARVEOUT_STAGE": stage,
                "CARVEOUT_LABEL": sp["label"],
            },
            secrets={"HF_TOKEN": hf_token},
            volumes=[Volume(type="bucket", source=bucket_id, mount_path="/outputs")],
            token=hf_token,
        )
        guard.record_spend("huggingface", str(est_usd), operation=sp["label"], metadata={"job_id": job.id})
        results.append(
            {
                "job_id": job.id,
                "url": getattr(job, "url", None),
                "label": sp["label"],
                "flavor": sp["flavor"],
                "estimated_usd": est_usd,
            }
        )
    return results


def pull_bucket_prefix(
    bucket_id: str,
    *,
    remote_prefix: str = "v20",
    local_dir: Path = ROOT / "artifacts" / "hf_v20_pull",
) -> list[str]:
    hf_token = _require_hf_token()
    api = HfApi(token=hf_token)
    entries = list(api.list_bucket_tree(bucket_id, prefix=remote_prefix, recursive=True))
    pairs: list[tuple[str, Path]] = []
    downloaded: list[str] = []
    for item in entries:
        rpath = getattr(item, "path", None)
        if not rpath or getattr(item, "type", "") == "directory":
            continue
        if rpath.startswith("v20/shards/"):
            continue
        dst = local_dir / rpath
        dst.parent.mkdir(parents=True, exist_ok=True)
        pairs.append((rpath, dst))
        downloaded.append(rpath)
    if pairs:
        api.download_bucket_files(bucket_id, files=pairs)
    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CARVEOUT v20 Hugging Face Jobs Runner.")
    parser.add_argument(
        "--stage",
        choices=[
            "sync-bundle",
            "smoke",
            "rollout-wave",
            "train",
            "eval-val",
            "eval-test",
            "inspect",
            "wait",
            "logs",
            "cancel",
            "pull",
        ],
        required=True,
    )
    parser.add_argument("--bucket-id", default=DEFAULT_BUCKET_ID)
    parser.add_argument("--winner-name", default="v20_ep3_100")
    parser.add_argument("--job-ids", nargs="*", default=[])
    parser.add_argument("--tail", type=int, default=80)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "sync-bundle":
        res = build_and_upload_bundle(args.bucket_id, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if args.stage == "inspect":
        tok = _require_hf_token()
        out = []
        for jid in args.job_ids:
            info = inspect_job(job_id=jid, token=tok)
            st = getattr(info, "status", None)
            out.append(
                {
                    "job_id": info.id,
                    "stage": getattr(st, "stage", str(st)),
                    "message": getattr(st, "message", None),
                    "flavor": getattr(info, "flavor", None),
                    "created_at": str(getattr(info, "created_at", "")),
                }
            )
        print(json.dumps(out, indent=2))
        return 0

    if args.stage == "wait":
        tok = _require_hf_token()
        terminal = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED", "FAILED"}
        t0 = time.monotonic()
        while True:
            states: dict[str, str] = {}
            for jid in args.job_ids:
                for sub_jid in jid.split():
                    try:
                        info = inspect_job(job_id=sub_jid, token=tok)
                        st = getattr(info, "status", None)
                        states[sub_jid] = str(getattr(st, "stage", st))
                    except Exception as exc:
                        states[sub_jid] = f"TRANSIENT_ERR:{type(exc).__name__}"
            elapsed = round(time.monotonic() - t0, 1)
            print(f"[wait +{elapsed}s] {states}", flush=True)
            if states and all(s in terminal for s in states.values()):
                failed = [jid for jid, s in states.items() if s != "COMPLETED"]
                for sub_jid in states:
                    print(f"=== TAIL LOGS {sub_jid} ({states[sub_jid]}) ===", flush=True)
                    lines = list(fetch_job_logs(job_id=sub_jid, follow=False, tail=args.tail, token=tok))
                    print("".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines[-args.tail :]), end="", flush=True)
                return 1 if failed else 0
            time.sleep(25.0)

    if args.stage == "logs":
        tok = _require_hf_token()
        for jid in args.job_ids:
            print(f"=== LOGS {jid} ===")
            lines = list(fetch_job_logs(job_id=jid, follow=False, tail=args.tail, token=tok))
            print("".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines[-args.tail :]), end="")
        return 0

    if args.stage == "cancel":
        tok = _require_hf_token()
        for jid in args.job_ids:
            cancel_job(job_id=jid, token=tok)
            print(f"Cancelled {jid}")
        return 0

    if args.stage == "pull":
        pulled = pull_bucket_prefix(args.bucket_id)
        print(json.dumps({"downloaded_count": len(pulled), "files": pulled}, indent=2))
        return 0

    submitted = submit_stage(
        args.stage,
        bucket_id=args.bucket_id,
        winner_name=args.winner_name,
        dry_run=args.dry_run,
    )
    print(json.dumps(submitted, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
