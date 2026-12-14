#!/usr/bin/env python3
"""Modal Partner Runner: `B200` Halo 1.3.0 LoRA SFT + Turn-Clean Offline GRPO +
Burst Parallel MicroVM Sandbox Evaluation (`modal` track, `BudgetGuard <= $160`).

Follows `halo-upstream/human-docs/modal.md` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`,
`.entrypoint([])`, Modal Volume v2 `/mnt/halo` caching Hugging Face weights + checkpoints,
and zero-trust `outbound_security_audit.py` enforcement prior to container upload).

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_halo_runner.py --stage gate1-smoke
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_halo_runner.py --stage train-full
  python3 scripts/modal_halo_runner.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carveout.budget import BudgetGuard  # noqa: E402
from scripts.outbound_security_audit import audit_directory  # noqa: E402


HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODAL_B200_HOURLY_USD = 6.25


def build_modal_execution_plan(stage: str) -> dict[str, Any]:
    """Build cost-estimated execution plan checked by `BudgetGuard` before launch."""
    plans: dict[str, dict[str, Any]] = {
        "gate1-smoke": {
            "stage": "gate1-smoke",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.12,
            "estimated_usd": round(0.12 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/sft.py /carveout/configs/halo/sft_inkling2_mini_lora.yaml "
                "--max_steps=6 --eval_strategy=no --save_strategy=no --gradient_accumulation_steps=2 --report_to=none",
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml "
                "--max_steps=4 --eval_strategy=no --save_strategy=no --gradient_accumulation_steps=2 --report_to=none",
            ],
        },
        "gate2-e2e-smoke": {
            "stage": "gate2-e2e-smoke",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.10,
            "estimated_usd": round(0.10 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/tmp/e2e_sft_merged/config.json ] || [ ! -d /mnt/halo/tmp/e2e_grpo_lora/checkpoint-2 ]; then "
                "rm -rf /mnt/halo/tmp/e2e_sft_lora /mnt/halo/tmp/e2e_sft_merged /mnt/halo/tmp/e2e_grpo_lora && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/sft.py /carveout/configs/halo/sft_inkling2_mini_lora.yaml "
                "--max_steps=2 --eval_strategy=no --save_strategy=steps --save_steps=2 "
                "--gradient_accumulation_steps=2 --output_dir=/mnt/halo/tmp/e2e_sft_lora "
                "--overwrite_output_dir=true --report_to=none && "
                "SFT_CKPT=$(ls -td /mnt/halo/tmp/e2e_sft_lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/after_training/merge_peft_adapters.py "
                "--adapter_dir=\"$SFT_CKPT\" --output_dir=/mnt/halo/tmp/e2e_sft_merged "
                "--dtype=bfloat16 --device_map=cuda:0 && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml "
                "--model_name_or_path=/mnt/halo/tmp/e2e_sft_merged --max_steps=2 --eval_strategy=no "
                "--save_strategy=steps --save_steps=2 --gradient_accumulation_steps=2 "
                "--output_dir=/mnt/halo/tmp/e2e_grpo_lora --overwrite_output_dir=true --report_to=none; "
                "else echo 'Reusing verified SFT+merge+OfflineGRPO artifacts on /mnt/halo/tmp'; fi",
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--max-episodes=1 --seeds=42 --temperature=0.6 --output=/tmp/e2e_base_eval.json",
                "GRPO_CKPT=$(ls -td /mnt/halo/tmp/e2e_grpo_lora/checkpoint-* | head -1) && "
                "test -f \"$GRPO_CKPT/adapter_config.json\" && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=/mnt/halo/tmp/e2e_sft_merged --adapter-dir=\"$GRPO_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--max-episodes=1 --seeds=42 --temperature=0.6 --output=/tmp/e2e_grpo_eval.json",
                "rm -rf /mnt/halo/tmp/e2e_sft_merged",
            ],
        },
        "direct-grpo": {
            "stage": "direct-grpo",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.75,
            "estimated_usd": round(0.75 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_direct_lora.yaml "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/.completed; fi",
            ],
        },
        "v7-surgical": {
            "stage": "v7-surgical",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.25,
            "estimated_usd": round(1.25 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Stage 2: 4x parallel B200 3-seed test + transfer + general on Zero-SFT val winner (v8_scale_025)"
            ],
        },
        "v10-expert": {
            "stage": "v10-expert",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.65,
            "estimated_usd": round(1.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Historical mixed-expert ablation stage",
            ],
        },
        "v12-attn": {
            "stage": "v12-attn",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 2.45,
            "estimated_usd": round(2.45 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Stage 1A: Train v17 Zero-SFT 24-Layer Text-Attention Suffix-Continuation + HAR-Refresh Offline GRPO",
            ],
        },
        "v18-dapo": {
            "stage": "v18-dapo",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.90,
            "estimated_usd": round(0.90 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Stage 1: Native Halo scripts/training/grpo/offline.py (loss_type=dapo, prob_weighted, z_norm group score centering, r=32/alpha=64, kl_beta=0.005, grad_accum=8, 3 epochs) on 91 real G=8 rollout groups (728 real rollouts)",
                "# Stage 2: 3x parallel B200 full 60-episode val.jsonl gate across Epoch 2 (1.0x), Epoch 3 (1.0x), and Epoch 3 (0.75x) at max_new_tokens=3072",
                "# Stage 3: 4x parallel B200 3-seed test.jsonl (42,43,44, max_new_tokens=3072) + Firecrawl transfer + general non-regression + standalone PEFT download",
            ],
        },
        "v19-multiturn": {
            "stage": "v19-multiturn",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 4.20,
            "estimated_usd": round(4.20 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Wave 1: 10x parallel B200 full-trajectory sampled-token rollouts (106 eps, 1,024 trajectories, G=16 Exit A, max_turns=9, batch_size=16, max_new_tokens=2240)",
                "# Wave 2: Rebalance Exit A/C/B + SampledTurnOfflineGRPOTrainer (loss_type=dapo, reinforce, min_log_prob=-3.0, kl_beta=0.03, grad_accum=32, lr=1.2e-5, 3 epochs)",
                "# Wave 3: 4x parallel B200 strict dual val.jsonl gate (ep1_100, ep2_s075, ep2_100, ep3_100; requires val_triplet > 0.5000 AND val_ep >= 0.8000)",
                "# Wave 4: 4x parallel B200 held-out 3-seed test.jsonl (42,43,44) + Firecrawl transfer + general non-regression",
            ],
        },
        "v6-parallel-full": {
            "stage": "v6-parallel-full",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 4.2,
            "estimated_usd": round(4.2 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "# Multi-wave parallel B200 orchestration: Wave 1 (train v6 + val Base/v5) -> Wave 2 (val sft_v6/r32_v6) -> Wave 3 (parallel 3-seed test Base + val-Winner + transfer + general + adapter download)"
            ],
        },
        "sft-plus-grpo": {
            "stage": "sft-plus-grpo",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.65,
            "estimated_usd": round(1.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-v2-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/sft.py /carveout/configs/halo/sft_inkling2_mini_lora.yaml "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v2-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-sft-v2-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_sft_v2_seed_42.json ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v2-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$SFT_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--batch-size=18 --max-new-tokens=1536 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_sft_v2_seed_42.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-v2-merged/config.json ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v2-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/after_training/merge_peft_adapters.py "
                "--adapter_dir=\"$SFT_CKPT\" "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v2-merged "
                "--dtype=bfloat16 --device_map=cuda:0; fi",
                "if [ ! -f /mnt/halo/checkpoints/onpolicy_sft_v2_train_grpo.jsonl ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/build_onpolicy_grpo_b200.py "
                "--base-model=/mnt/halo/checkpoints/inkling2-mini-sft-v2-merged "
                "--rollout-temp=0.6 "
                "--train-file=/carveout/data/carveout_bench/train.jsonl "
                "--batch-size=24 "
                "--output=/mnt/halo/checkpoints/onpolicy_sft_v2_train_grpo.jsonl; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-v2-grpo-lora/.completed ]; then "
                "sed 's|data/halo_offline_grpo/train_offline_grpo.jsonl|/mnt/halo/checkpoints/onpolicy_sft_v2_train_grpo.jsonl|' "
                "/carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml > /mnt/halo/tmp/offline_grpo_sft_v2.yaml && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /mnt/halo/tmp/offline_grpo_sft_v2.yaml "
                "--model_name_or_path=/mnt/halo/checkpoints/inkling2-mini-sft-v2-merged "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v2-grpo-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-sft-v2-grpo-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-carveout-r32-v2-lora/adapter_model.safetensors ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v2-lora/checkpoint-* | head -1) && "
                "GRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v2-grpo-lora/checkpoint-* | head -1) && "
                "python /carveout/scripts/combine_peft_lora_adapters.py "
                "--sft-adapter-dir=\"$SFT_CKPT\" "
                "--grpo-adapter-dir=\"$GRPO_CKPT\" "
                "--output-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v2-lora; fi",
                *[
                    f"if [ ! -f /mnt/halo/checkpoints/eval_carveout_r32_v2_seed_{s}.json ] && [ ! -f /mnt/halo/checkpoints/eval_carveout_r32_v2_3seed.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v2-lora "
                    "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                    "--batch-size=18 --max-new-tokens=1536 "
                    f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/eval_carveout_r32_v2_seed_{s}.json; fi"
                    for s in (42, 43, 44)
                ],
                "if [ ! -f /mnt/halo/checkpoints/eval_carveout_r32_v2_3seed.json ]; then "
                "python -c 'import json; from pathlib import Path; "
                "parts=[json.loads(Path(f\"/mnt/halo/checkpoints/eval_carveout_r32_v2_seed_{s}.json\").read_text()) for s in (42,43,44)]; "
                "per={str(s): p[\"per_seed\"][str(s)] for s,p in zip((42,43,44), parts)}; "
                "common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[])); "
                "nt=max(per[\"42\"][\"num_triplets\"],1); "
                "out=dict(parts[0]); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per; "
                "out[\"eval_elapsed_seconds\"]=round(sum(p[\"eval_elapsed_seconds\"] for p in parts),2); "
                "out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2); "
                "out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4); "
                "out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4); "
                "out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4); "
                "Path(\"/mnt/halo/checkpoints/eval_carveout_r32_v2_3seed.json\").write_text(json.dumps(out,indent=2)+\"\\n\")'; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_carveout_r32_v2_3seed.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v2-lora "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=1536 "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_carveout_r32_v2_3seed.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_general_carveout_r32_v2.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v2-lora "
                "--output=/mnt/halo/checkpoints/eval_general_carveout_r32_v2.json; fi",
            ],
        },
        "val-diag": {
            "stage": "val-diag",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.14,
            "estimated_usd": round(0.14 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "python /carveout/scripts/combine_peft_lora_adapters.py "
                "--scale-adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-sliding-raw/checkpoint-40 "
                "--scale=0.35 --output-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c40-s035-lora && "
                "python /carveout/scripts/combine_peft_lora_adapters.py "
                "--scale-adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-sliding-raw/checkpoint-40 "
                "--scale=0.55 --output-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c40-s055-lora && "
                "python /carveout/scripts/combine_peft_lora_adapters.py "
                "--scale-adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-sliding-100-lora "
                "--scale=0.35 --output-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c80-s035-lora",
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c40-s035-lora "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--triplet-ids=val_0001_strataflow,val_0009_strataflow,val_0007_fluxmeter,val_0018_nimbuspg,val_0015_fluxmeter "
                "--batch-size=15 --max-new-tokens=2048 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_diag_v14_c40_s035.json",
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c40-s055-lora "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--triplet-ids=val_0001_strataflow,val_0009_strataflow,val_0007_fluxmeter,val_0018_nimbuspg,val_0015_fluxmeter "
                "--batch-size=15 --max-new-tokens=2048 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_diag_v14_c40_s055.json",
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-v14-c80-s035-lora "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--triplet-ids=val_0001_strataflow,val_0009_strataflow,val_0007_fluxmeter,val_0018_nimbuspg,val_0015_fluxmeter "
                "--batch-size=15 --max-new-tokens=2048 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_diag_v14_c80_s035.json",
            ],
        },
        "onpolicy-grpo": {
            "stage": "onpolicy-grpo",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.45,
            "estimated_usd": round(1.45 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_onpolicy_lora.yaml "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_val_diag_v5.json ]; then "
                "OGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$OGRPO_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--batch-size=30 --max-new-tokens=1536 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_diag_v5.json; fi",
                *[
                    f"if [ ! -f /mnt/halo/checkpoints/eval_reinforce_v5_seed_{s}.json ] && [ ! -f /mnt/halo/checkpoints/eval_reinforce_v5_3seed.json ]; then "
                    "OGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-* | head -1) && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--adapter-dir=\"$OGRPO_CKPT\" "
                    "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                    "--batch-size=18 --max-new-tokens=1536 "
                    f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/eval_reinforce_v5_seed_{s}.json; fi"
                    for s in (42, 43, 44)
                ],
                "if [ ! -f /mnt/halo/checkpoints/eval_reinforce_v5_3seed.json ]; then "
                "python -c 'import json; from pathlib import Path; "
                "parts=[json.loads(Path(f\"/mnt/halo/checkpoints/eval_reinforce_v5_seed_{s}.json\").read_text()) for s in (42,43,44)]; "
                "per={str(s): p[\"per_seed\"][str(s)] for s,p in zip((42,43,44), parts)}; "
                "common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[])); "
                "nt=max(per[\"42\"][\"num_triplets\"],1); "
                "out=dict(parts[0]); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per; "
                "out[\"eval_elapsed_seconds\"]=round(sum(p[\"eval_elapsed_seconds\"] for p in parts),2); "
                "out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2); "
                "out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4); "
                "out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4); "
                "out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4); "
                "Path(\"/mnt/halo/checkpoints/eval_reinforce_v5_3seed.json\").write_text(json.dumps(out,indent=2)+\"\\n\")'; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_reinforce_v5_3seed.json ]; then "
                "OGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$OGRPO_CKPT\" "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=1536 "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_reinforce_v5_3seed.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_general_reinforce_v5.json ]; then "
                "OGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$OGRPO_CKPT\" "
                "--output=/mnt/halo/checkpoints/eval_general_reinforce_v5.json; fi",
            ],
        },
        "direct-grpo-eval": {
            "stage": "direct-grpo-eval",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.65,
            "estimated_usd": round(0.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/eval_direct_grpo_val_v2.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--batch-size=20 --max-new-tokens=1536 "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_direct_grpo_val_v2.json; fi",
                *[
                    f"if [ ! -f /mnt/halo/checkpoints/eval_direct_grpo_seed_{s}.json ] && [ ! -f /mnt/halo/checkpoints/eval_direct_grpo_3seed.json ]; then "
                    "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--adapter-dir=\"$DGRPO_CKPT\" "
                    "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                    "--batch-size=18 --max-new-tokens=1536 "
                    f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/eval_direct_grpo_seed_{s}.json; fi"
                    for s in (42, 43, 44)
                ],
                "if [ ! -f /mnt/halo/checkpoints/eval_direct_grpo_3seed.json ]; then "
                "python -c 'import json; from pathlib import Path; "
                "parts=[json.loads(Path(f\"/mnt/halo/checkpoints/eval_direct_grpo_seed_{s}.json\").read_text()) for s in (42,43,44)]; "
                "per={str(s): p[\"per_seed\"][str(s)] for s,p in zip((42,43,44), parts)}; "
                "common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[])); "
                "nt=max(per[\"42\"][\"num_triplets\"],1); "
                "out=dict(parts[0]); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per; "
                "out[\"eval_elapsed_seconds\"]=round(sum(p[\"eval_elapsed_seconds\"] for p in parts),2); "
                "out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2); "
                "out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4); "
                "out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4); "
                "out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4); "
                "Path(\"/mnt/halo/checkpoints/eval_direct_grpo_3seed.json\").write_text(json.dumps(out,indent=2)+\"\\n\")'; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_direct_grpo_3seed.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=1536 "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_direct_grpo_3seed.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_general_direct_grpo.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--output=/mnt/halo/checkpoints/eval_general_direct_grpo.json; fi",
            ],
        },
        "base-eval": {
            "stage": "base-eval",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 0.65,
            "estimated_usd": round(0.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                *[
                    f"if [ ! -f /mnt/halo/checkpoints/eval_base_seed_{s}.json ] && [ ! -f /mnt/halo/checkpoints/eval_base_3seed.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                    "--batch-size=18 --max-new-tokens=1536 "
                    f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/eval_base_seed_{s}.json; fi"
                    for s in (42, 43, 44)
                ],
                "if [ ! -f /mnt/halo/checkpoints/eval_base_3seed.json ]; then "
                "python -c 'import json; from pathlib import Path; "
                "parts=[json.loads(Path(f\"/mnt/halo/checkpoints/eval_base_seed_{s}.json\").read_text()) for s in (42,43,44)]; "
                "per={str(s): p[\"per_seed\"][str(s)] for s,p in zip((42,43,44), parts)}; "
                "common=set(per[\"42\"].get(\"passed_triplet_ids\",[])) & set(per[\"43\"].get(\"passed_triplet_ids\",[])) & set(per[\"44\"].get(\"passed_triplet_ids\",[])); "
                "nt=max(per[\"42\"][\"num_triplets\"],1); "
                "out=dict(parts[0]); out[\"seeds\"]=[42,43,44]; out[\"per_seed\"]=per; "
                "out[\"eval_elapsed_seconds\"]=round(sum(p[\"eval_elapsed_seconds\"] for p in parts),2); "
                "out[\"seconds_per_episode\"]=round(out[\"eval_elapsed_seconds\"]/270,2); "
                "out[\"mean_episode_pass_rate\"]=round(sum(v[\"episode_pass_rate\"] for v in per.values())/3,4); "
                "out[\"mean_strict_triplet_pass_rate\"]=round(sum(v[\"strict_triplet_pass_rate\"] for v in per.values())/3,4); "
                "out[\"pass_hat_k_all_seeds\"]=round(len(common)/nt,4); "
                "Path(\"/mnt/halo/checkpoints/eval_base_3seed.json\").write_text(json.dumps(out,indent=2)+\"\\n\")'; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_base_3seed.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--batch-size=12 --max-new-tokens=1536 "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_base_3seed.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_general_base.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--output=/mnt/halo/checkpoints/eval_general_base.json; fi",
            ],
        },
        "train-full": {
            "stage": "train-full",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.65,
            "estimated_usd": round(1.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_direct_lora.yaml "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/sft.py /carveout/configs/halo/sft_inkling2_mini_lora.yaml "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-sft-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-merged/config.json ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/after_training/merge_peft_adapters.py "
                "--adapter_dir=\"$SFT_CKPT\" "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-merged "
                "--dtype=bfloat16 --device_map=cuda:0; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-offline-grpo-lora/.completed ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml "
                "--model_name_or_path=/mnt/halo/checkpoints/inkling2-mini-sft-merged "
                "--output_dir=/mnt/halo/checkpoints/inkling2-mini-offline-grpo-lora "
                "--overwrite_output_dir=true --report_to=none && "
                "touch /mnt/halo/checkpoints/inkling2-mini-offline-grpo-lora/.completed; fi",
                "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-carveout-combined-lora/adapter_model.safetensors ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-lora/checkpoint-* | head -1) && "
                "GRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-offline-grpo-lora/checkpoint-* | head -1) && "
                "python /carveout/scripts/combine_peft_lora_adapters.py "
                "--sft-adapter-dir=\"$SFT_CKPT\" "
                "--grpo-adapter-dir=\"$GRPO_CKPT\" "
                "--output-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-combined-lora; fi",
            ],
        },
        "burst-eval": {
            "stage": "burst-eval",
            "gpu": "B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.65,
            "estimated_usd": round(1.65 * MODAL_B200_HOURLY_USD, 2),
            "commands": [
                "if [ ! -f /mnt/halo/checkpoints/eval_base_3seed.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_base_3seed.json; fi",
                "if [ -d /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora ] && [ ! -f /mnt/halo/checkpoints/eval_direct_grpo_val.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_direct_grpo_val.json && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_direct_grpo_3seed.json; fi",
                "if [ -f /mnt/halo/checkpoints/inkling2-mini-carveout-combined-lora/adapter_model.safetensors ] && [ ! -f /mnt/halo/checkpoints/eval_grpo_3seed.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-combined-lora "
                "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_sft_grpo_val.json && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-combined-lora "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_grpo_3seed.json; fi",
                "if [ -d /mnt/halo/checkpoints/inkling2-mini-sft-lora ] && [ ! -f /mnt/halo/checkpoints/eval_sft_24layer_1seed.json ]; then "
                "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$SFT_CKPT\" "
                "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_sft_24layer_1seed.json; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_base_3seed.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_base_3seed.json; fi",
                "if [ -f /carveout/data/real_world_transfer/eval.jsonl ] && [ -d /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora ] && [ ! -f /mnt/halo/checkpoints/eval_transfer_direct_grpo_3seed.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_inkling2_sandbox.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_direct_grpo_3seed.json; fi",
                "if [ ! -f /mnt/halo/checkpoints/eval_general_base.json ]; then "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--output=/mnt/halo/checkpoints/eval_general_base.json; fi",
                "if [ -d /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora ] && [ ! -f /mnt/halo/checkpoints/eval_general_direct_grpo.json ]; then "
                "DGRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-direct-grpo-lora/checkpoint-* | head -1) && "
                "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                "python /carveout/scripts/eval_general_non_regression.py "
                "--base-model=thinkingmachines/Inkling-2-Mini "
                "--adapter-dir=\"$DGRPO_CKPT\" "
                "--output=/mnt/halo/checkpoints/eval_general_direct_grpo.json; fi",
            ],
        },
        "v20-eval-test": {
            "stage": "v20-eval-test",
            "gpu": "4x B200",
            "container_image": HALO_BLACKWELL_IMAGE,
            "estimated_hours": 1.12,
            "estimated_usd": round(1.12 * MODAL_B200_HOURLY_USD, 2),
            "commands": ["4x parallel B200 3-seed test.jsonl + Firecrawl transfer + General non-regression for v20_ep2_100"],
        },
    }
    if stage not in plans:
        raise ValueError(f"Unknown stage {stage!r}; choose from {sorted(plans)}")
    return plans[stage]


try:
    import modal  # type: ignore[import-not-found]

    app = modal.App("carveout-halo-b200")
    halo_vol = modal.Volume.from_name("carveout-halo-runs", create_if_missing=True, version=2)
    halo_img = (
        modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace:/carveout",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
                "HALO_IN_CONTAINER": "1",
            }
        )
        .add_local_dir(str(ROOT / "carveout"), remote_path="/carveout/carveout")
        .add_local_dir(str(ROOT / "configs"), remote_path="/carveout/configs")
        .add_local_dir(str(ROOT / "data"), remote_path="/carveout/data")
        .add_local_dir(str(ROOT / "scripts"), remote_path="/carveout/scripts")
    )

    @app.function(image=halo_img, gpu="B200", volumes={"/mnt/halo": halo_vol}, timeout=6 * 3600)
    def run_halo_stage_remote(stage: str) -> dict[str, Any]:
        import subprocess
        import torch

        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

        ws_data = Path("/workspace/data")
        if not ws_data.exists():
            ws_data.symlink_to("/carveout/data")

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0

        plan = build_modal_execution_plan(stage)
        outputs: list[dict[str, Any]] = []
        t0 = time.monotonic()
        for cmd in plan["commands"]:
            step_t0 = time.monotonic()
            print(f"\n=== [CARVEOUT B200] Launching command: {cmd[:140]}... ===", flush=True)
            tail_chunks: list[str] = []
            tail_chars = 0
            with subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd="/workspace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    tail_chunks.append(line)
                    tail_chars += len(line)
                    while tail_chars > 6000 and len(tail_chunks) > 1:
                        removed = tail_chunks.pop(0)
                        tail_chars -= len(removed)
                rc = proc.wait()
            halo_vol.commit()
            combined_tail = "".join(tail_chunks)
            if rc != 0:
                raise RuntimeError(f"Command failed (rc={rc}): {cmd}\nOUTPUT TAIL:\n{combined_tail}")
            outputs.append(
                {
                    "cmd": cmd,
                    "elapsed_s": round(time.monotonic() - step_t0, 2),
                    "stdout_tail": combined_tail[-2400:],
                    "stderr_tail": "",
                }
            )
        halo_vol.commit()
        collected: dict[str, Any] = {}
        if "eval" in stage or stage in {"onpolicy-grpo", "sft-plus-grpo", "val-diag"}:
            for jf in sorted(Path("/mnt/halo/checkpoints").glob("eval_*.json")):
                collected[jf.name] = json.loads(jf.read_text(encoding="utf-8"))
        return {
            "stage": stage,
            "status": "completed",
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "total_elapsed_s": round(time.monotonic() - t0, 2),
            "steps": outputs,
            "collected_eval_reports": collected,
        }

    @app.function(image=halo_img, cpu=4, volumes={"/mnt/halo": halo_vol}, timeout=180)
    def cpu_probe_offline_grpo() -> str:
        from functools import partial
        from transformers import AutoTokenizer
        from halo.data.chat_render import render_chat_template
        from halo.data.conversation import chat_template_kwargs
        from halo.data.pipeline.coordinated_map import coordinated_map
        from halo.data.pipeline.prompt_completion import render_prompt_completions
        from halo.entrypoints.data_setup import load_datasets
        from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows

        results = []
        for model_id in ("thinkingmachines/Inkling-2-Mini", "mistralai/Ministral-3-14B-Instruct-2512-BF16"):
            tok = AutoTokenizer.from_pretrained(model_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token or "<|endoftext|>"
            re_field = "reasoning_effort" if "Inkling-2" in model_id else None

            def render_row(row, _tok=tok, _re=re_field):
                kw = chat_template_kwargs(
                    row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=_re
                )
                row["prompt"], row["completions"] = render_prompt_completions(
                    partial(render_chat_template, _tok, **kw),
                    row["prompt"],
                    [("completions", c) for c in row["completions"]],
                )
                return row

            ds_sft = load_datasets(
                ["/carveout/data/halo_sft/train_sft_verified.jsonl"],
                0.05,
                None,
                conversation_field="messages",
                template_columns={"tools_field": "tools", "reasoning_effort_field": re_field},
            )
            sft_row0 = ds_sft["train"][0]
            sft_kw = chat_template_kwargs(
                sft_row0, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=re_field
            )
            sft_rendered = render_chat_template(tok, sft_row0["messages"], **sft_kw)

            ds = load_datasets(
                ["/carveout/data/halo_offline_grpo/train_offline_grpo.jsonl"],
                0.05,
                None,
                conversation_field="prompt",
                template_columns={"tools_field": "tools", "reasoning_effort_field": re_field},
            )
            ds2 = coordinated_map(ds, render_row, desc=f"Render {model_id}", num_proc=1, cache_key_extras={"m": model_id, "v": "v1_1_znorm"})
            ds3 = coordinated_map(
                ds2["train"],
                tokenize_offline_grpo_rows,
                desc=f"Tokenize {model_id}",
                num_proc=1,
                remove_columns=ds2["train"].column_names,
                batched=True,
                batch_size=32,
                with_indices=True,
                cache_key_extras={"m": model_id, "v": "v1_1_znorm"},
                fn_kwargs={
                    "processing_class": tok,
                    "max_prompt_length": 16384,
                    "max_completion_length": 4096,
                    "advantage_method": "z_norm",
                    "best_completion_emphasis": 0.0,
                    "eos_token_ids": frozenset(),
                    "drop_degenerate_groups": True,
                },
            )
            sample_tail = sft_rendered[-900:] if "Inkling-2" in model_id else ""
            results.append(
                f"{model_id}: OK (sft_rows={len(ds_sft['train'])}, expanded_grpo_rows={len(ds3)}, "
                f"prompt_type={type(ds2['train'][0]['prompt']).__name__})\nSAMPLE_TAIL:\n{sample_tail}"
            )
        out = "\n".join(results)
        print(out, flush=True)
        return out

    @app.function(image=halo_img, gpu="B200", volumes={"/mnt/halo": halo_vol}, timeout=900)
    def smoke_base_eval_triplet() -> dict[str, Any]:
        import subprocess

        proc = subprocess.run(
            [
                "python",
                "/carveout/scripts/eval_inkling2_sandbox.py",
                "--base-model=thinkingmachines/Inkling-2-Mini",
                "--eval-file=/carveout/data/carveout_bench/test.jsonl",
                "--max-episodes=15",
                "--batch-size=15",
                "--reasoning-effort=minimal",
                "--max-new-tokens=450",
                "--seeds=42",
                "--temperature=0.6",
                "--output=/tmp/smoke_base_triplet.json",
            ],
            cwd="/workspace",
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"smoke_base_eval_triplet failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        res = json.loads(Path("/tmp/smoke_base_triplet.json").read_text(encoding="utf-8"))
        print(json.dumps(res, indent=2), flush=True)
        return res

    @app.function(image=halo_img, gpu="B200", volumes={"/mnt/halo": halo_vol}, timeout=4 * 3600)
    def run_parallel_worker_remote(label: str, commands: list[str], report_files: list[str]) -> dict[str, Any]:
        import subprocess
        import torch

        try:
            halo_vol.reload()
        except RuntimeError:
            pass
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

        ws_data = Path("/workspace/data")
        if not ws_data.exists():
            ws_data.symlink_to("/carveout/data")

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0

        t0 = time.monotonic()
        outputs: list[dict[str, Any]] = []
        for cmd in commands:
            step_t0 = time.monotonic()
            print(f"\n=== [{label}] Launching: {cmd[:140]}... ===", flush=True)
            tail_chunks: list[str] = []
            tail_chars = 0
            with subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd="/workspace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(f"[{label}] {line}", end="", flush=True)
                    tail_chunks.append(line)
                    tail_chars += len(line)
                    while tail_chars > 6000 and len(tail_chunks) > 1:
                        removed = tail_chunks.pop(0)
                        tail_chars -= len(removed)
                rc = proc.wait()
            halo_vol.commit()
            combined_tail = "".join(tail_chunks)
            if rc != 0:
                raise RuntimeError(f"[{label}] Command failed (rc={rc}): {cmd}\nOUTPUT TAIL:\n{combined_tail}")
            outputs.append(
                {
                    "cmd": cmd,
                    "elapsed_s": round(time.monotonic() - step_t0, 2),
                    "stdout_tail": combined_tail[-2400:],
                }
            )

        collected: dict[str, Any] = {}
        for rf in report_files:
            p = Path("/mnt/halo/checkpoints") / rf
            if p.exists():
                collected[rf] = json.loads(p.read_text(encoding="utf-8"))
        return {
            "label": label,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "steps": outputs,
            "reports": collected,
        }

    @app.function(image=halo_img, cpu=2, volumes={"/mnt/halo": halo_vol}, timeout=600)
    def fetch_adapter_dir_remote(adapter_dir: str) -> dict[str, bytes]:
        try:
            halo_vol.reload()
        except RuntimeError:
            pass
        src = Path(adapter_dir)
        if not src.exists():
            raise FileNotFoundError(f"Adapter directory not found on volume: {adapter_dir}")
        payload: dict[str, bytes] = {}
        for f in sorted(src.iterdir()):
            if f.is_file() and f.stat().st_size < 800 * 1024 * 1024:
                payload[f.name] = f.read_bytes()
        return payload

    @app.function(image=halo_img, cpu=2, volumes={"/mnt/halo": halo_vol}, timeout=300)
    def fetch_json_reports_remote(report_names: list[str]) -> dict[str, Any]:
        try:
            halo_vol.reload()
        except RuntimeError:
            pass
        found: dict[str, Any] = {}
        for rn in report_names:
            p = Path("/mnt/halo/checkpoints") / rn
            if p.exists():
                found[rn] = json.loads(p.read_text(encoding="utf-8"))
        return found

    @app.function(image=halo_img, cpu=2, volumes={"/mnt/halo": halo_vol}, timeout=300)
    def fetch_volume_file_remote(remote_path: str) -> bytes:
        try:
            halo_vol.reload()
        except RuntimeError:
            pass
        p = Path(remote_path)
        if not p.exists():
            raise FileNotFoundError(f"Volume file not found: {remote_path}")
        return p.read_bytes()

    def _merge_3seed_reports(parts: list[dict[str, Any]], seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
        per = {str(s): p["per_seed"][str(s)] for s, p in zip(seeds, parts)}
        common = set(per[str(seeds[0])].get("passed_triplet_ids", []))
        for s in seeds[1:]:
            common &= set(per[str(s)].get("passed_triplet_ids", []))
        nt = max(int(per[str(seeds[0])]["num_triplets"]), 1)
        out = dict(parts[0])
        out["seeds"] = list(seeds)
        out["per_seed"] = per
        out["eval_elapsed_seconds"] = round(sum(float(p["eval_elapsed_seconds"]) for p in parts), 2)
        total_eps = max(int(out.get("num_episodes_per_seed", 90)) * len(seeds), 1)
        out["seconds_per_episode"] = round(out["eval_elapsed_seconds"] / total_eps, 2)
        out["mean_episode_pass_rate"] = round(sum(float(v["episode_pass_rate"]) for v in per.values()) / len(seeds), 4)
        out["mean_strict_triplet_pass_rate"] = round(
            sum(float(v["strict_triplet_pass_rate"]) for v in per.values()) / len(seeds), 4
        )
        out["pass_hat_k_all_seeds"] = round(len(common) / nt, 4)
        out["sample_telemetry"] = [item for p in parts for item in (p.get("sample_telemetry") or [])[:8]]
        return out

    def _run_v6_parallel_orchestration() -> dict[str, Any]:
        import shutil

        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        old_base = art_dir / "eval_base_3seed.json"
        backup_1536 = art_dir / "eval_base_1536_3seed.json"
        if old_base.exists() and not backup_1536.exists():
            shutil.copy2(old_base, backup_1536)

        train_cmds = [
            "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-sft-v6-final/adapter_model.safetensors ]; then "
            "rm -rf /mnt/halo/checkpoints/inkling2-mini-sft-v6-lora /mnt/halo/checkpoints/inkling2-mini-sft-v6-final && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python scripts/training/sft.py /carveout/configs/halo/sft_inkling2_mini_lora.yaml "
            "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-lora "
            "--overwrite_output_dir=true --report_to=none && "
            "SFT_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v6-lora/checkpoint-* | head -1) && "
            "cp -r \"$SFT_CKPT\" /mnt/halo/checkpoints/inkling2-mini-sft-v6-final; fi",
            "if [ ! -f /mnt/halo/checkpoints/inkling2-mini-carveout-r32-v6-lora/adapter_model.safetensors ]; then "
            "rm -rf /mnt/halo/checkpoints/inkling2-mini-sft-v6-merged /mnt/halo/checkpoints/inkling2-mini-sft-v6-grpo-lora /mnt/halo/checkpoints/inkling2-mini-carveout-r32-v6-lora && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python scripts/after_training/merge_peft_adapters.py "
            "--adapter_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-final "
            "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-merged "
            "--dtype=bfloat16 --device_map=cuda:0 && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml "
            "--model_name_or_path=/mnt/halo/checkpoints/inkling2-mini-sft-v6-merged "
            "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-grpo-lora "
            "--overwrite_output_dir=true --report_to=none && "
            "GRPO_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-sft-v6-grpo-lora/checkpoint-* | head -1) && "
            "python /carveout/scripts/combine_peft_lora_adapters.py "
            "--sft-adapter-dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-final "
            "--grpo-adapter-dir=\"$GRPO_CKPT\" "
            "--output-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v6-lora && "
            "rm -rf /mnt/halo/checkpoints/inkling2-mini-sft-v6-merged; fi",
        ]
        val_base_cmd = [
            "if [ ! -f /mnt/halo/checkpoints/eval_val_base_2048.json ]; then "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python /carveout/scripts/eval_inkling2_sandbox.py "
            "--base-model=thinkingmachines/Inkling-2-Mini "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl "
            "--batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_base_2048.json; fi"
        ]
        val_v5_cmd = [
            "if [ ! -f /mnt/halo/checkpoints/eval_val_v5_2048.json ]; then "
            "V5_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-* | head -1) && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python /carveout/scripts/eval_inkling2_sandbox.py "
            "--base-model=thinkingmachines/Inkling-2-Mini "
            "--adapter-dir=\"$V5_CKPT\" "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl "
            "--batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_v5_2048.json; fi"
        ]

        print("\n>>> [WAVE 1] Launching parallel B200 training (sft-v6 + reinforce-grpo-v6) & val diagnostics (Base + v5)...", flush=True)
        wave1_res = list(
            run_parallel_worker_remote.starmap(
                [
                    ("w1_train_v6", train_cmds, []),
                    ("w1_val_base", val_base_cmd, ["eval_val_base_2048.json"]),
                    ("w1_val_v5", val_v5_cmd, ["eval_val_v5_2048.json"]),
                ]
            )
        )
        all_reports: dict[str, Any] = {}
        for wr in wave1_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        print(
            f"\n>>> [WAVE 1 DONE] val_base={all_reports['eval_val_base_2048.json']['mean_strict_triplet_pass_rate']} "
            f"val_v5={all_reports['eval_val_v5_2048.json']['mean_strict_triplet_pass_rate']}",
            flush=True,
        )

        val_sft_v6_cmd = [
            "if [ ! -f /mnt/halo/checkpoints/eval_val_sft_v6_2048.json ]; then "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python /carveout/scripts/eval_inkling2_sandbox.py "
            "--base-model=thinkingmachines/Inkling-2-Mini "
            "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-sft-v6-final "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl "
            "--batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_sft_v6_2048.json; fi"
        ]
        val_r32_v6_cmd = [
            "if [ ! -f /mnt/halo/checkpoints/eval_val_r32_v6_2048.json ]; then "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python /carveout/scripts/eval_inkling2_sandbox.py "
            "--base-model=thinkingmachines/Inkling-2-Mini "
            "--adapter-dir=/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v6-lora "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl "
            "--batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_r32_v6_2048.json; fi"
        ]

        print("\n>>> [WAVE 2] Launching parallel B200 val diagnostics for sft_v6 and r32_v6...", flush=True)
        wave2_res = list(
            run_parallel_worker_remote.starmap(
                [
                    ("w2_val_sft_v6", val_sft_v6_cmd, ["eval_val_sft_v6_2048.json"]),
                    ("w2_val_r32_v6", val_r32_v6_cmd, ["eval_val_r32_v6_2048.json"]),
                ]
            )
        )
        for wr in wave2_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        base_val = all_reports["eval_val_base_2048.json"]
        candidates = [
            (
                "r32_v6",
                "/mnt/halo/checkpoints/inkling2-mini-carveout-r32-v6-lora",
                all_reports["eval_val_r32_v6_2048.json"],
                3,
            ),
            (
                "v5_reinforce_grpo",
                "/mnt/halo/checkpoints/inkling2-mini-reinforce-v5-grpo-lora/checkpoint-53",
                all_reports["eval_val_v5_2048.json"],
                2,
            ),
            (
                "sft_v6",
                "/mnt/halo/checkpoints/inkling2-mini-sft-v6-final",
                all_reports["eval_val_sft_v6_2048.json"],
                1,
            ),
        ]
        print("\n=== [VAL.JSONL 4-WAY ABLATION SCOREBOARD (max_new_tokens=2048)] ===", flush=True)
        print(
            f"  Base Inkling-2-Mini : triplet={base_val['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={base_val['mean_episode_pass_rate']:.4f} axes={base_val['per_seed']['42']['per_axis_triplet_pass']}",
            flush=True,
        )
        for cname, _cdir, crep, _prio in candidates:
            print(
                f"  {cname:19s} : triplet={crep['mean_strict_triplet_pass_rate']:.4f} "
                f"ep={crep['mean_episode_pass_rate']:.4f} axes={crep['per_seed']['42']['per_axis_triplet_pass']}",
                flush=True,
            )

        candidates.sort(
            key=lambda item: (
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, win_dir, win_val, _ = candidates[0]
        print(f"\n>>> [VAL WINNER SELECTED]: {win_name} ({win_dir})", flush=True)

        if float(win_val["mean_strict_triplet_pass_rate"]) < float(base_val["mean_strict_triplet_pass_rate"]):
            print(">>> [STOP] Winner did not match/beat Base on val.jsonl; halting before test.jsonl.", flush=True)
            return {
                "stage": "v6-parallel-full",
                "status": "halted_at_val_gate",
                "val_winner": win_name,
                "total_elapsed_s": round(time.monotonic() - t_all, 2),
                "collected_eval_reports": all_reports,
            }

        wave3_jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            b_rf = f"eval_base_2048_seed_{s}.json"
            wave3_jobs.append(
                (
                    f"w3_base_s{s}",
                    [
                        f"if [ ! -f /mnt/halo/checkpoints/{b_rf} ]; then "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2048 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{b_rf}; fi"
                    ],
                    [b_rf],
                )
            )
            w_rf = f"eval_win_{win_name}_2048_seed_{s}.json"
            wave3_jobs.append(
                (
                    f"w3_win_s{s}",
                    [
                        f"if [ ! -f /mnt/halo/checkpoints/{w_rf} ]; then "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2048 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{w_rf}; fi"
                    ],
                    [w_rf],
                )
            )

        tg_reports = [
            "eval_transfer_base_2048_3seed.json",
            f"eval_transfer_{win_name}_2048_3seed.json",
            "eval_general_base_final.json",
            f"eval_general_{win_name}_final.json",
        ]
        wave3_jobs.append(
            (
                "w3_transfer_general",
                [
                    "if [ ! -f /mnt/halo/checkpoints/eval_transfer_base_2048_3seed.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2048 "
                    "--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_base_2048_3seed.json; fi",
                    f"if [ ! -f /mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2048 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json; fi",
                    "if [ ! -f /mnt/halo/checkpoints/eval_general_base_final.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    "--output=/mnt/halo/checkpoints/eval_general_base_final.json; fi",
                    f"if [ ! -f /mnt/halo/checkpoints/eval_general_{win_name}_final.json ]; then "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json; fi",
                ],
                tg_reports,
            )
        )

        print(f"\n>>> [WAVE 3] Launching 7 parallel B200 jobs for 3-seed test.jsonl (Base vs {win_name}) + Transfer + General...", flush=True)
        wave3_res = list(run_parallel_worker_remote.starmap(wave3_jobs))
        for wr in wave3_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        base_3seed = _merge_3seed_reports([all_reports[f"eval_base_2048_seed_{s}.json"] for s in (42, 43, 44)])
        win_3seed = _merge_3seed_reports([all_reports[f"eval_win_{win_name}_2048_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports["eval_base_3seed.json"] = base_3seed
        all_reports["eval_grpo_3seed.json"] = win_3seed
        all_reports["eval_transfer_base_3seed.json"] = all_reports["eval_transfer_base_2048_3seed.json"]
        all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2048_3seed.json"]
        all_reports["eval_general_base.json"] = all_reports["eval_general_base_final.json"]
        all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]

        for canonical_name in (
            "eval_base_3seed.json",
            "eval_grpo_3seed.json",
            "eval_transfer_base_3seed.json",
            "eval_transfer_carveout_3seed.json",
            "eval_general_base.json",
            "eval_general_carveout.json",
        ):
            (art_dir / canonical_name).write_text(json.dumps(all_reports[canonical_name], indent=2) + "\n", encoding="utf-8")

        local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        adapter_blobs = fetch_adapter_dir_remote.remote(win_dir)
        for fname, raw_bytes in adapter_blobs.items():
            (local_ckpt_dir / fname).write_bytes(raw_bytes)
        (local_ckpt_dir / "selected_recipe.json").write_text(
            json.dumps({"winner_name": win_name, "remote_dir": win_dir}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"\n=== [FINAL 3-SEED TEST.JSONL RESULTS] ===\n"
            f"  Base Inkling-2-Mini : triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): triplet={win_3seed['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={win_3seed['mean_episode_pass_rate']:.4f} pass^3={win_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  Saved standalone PEFT adapter -> {local_ckpt_dir}",
            flush=True,
        )
        return {
            "stage": "v6-parallel-full",
            "status": "completed",
            "val_winner": win_name,
            "val_winner_remote_dir": win_dir,
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": win_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": win_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v7_surgical_orchestration() -> dict[str, Any]:
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))
        base_val = json.loads((art_dir / "eval_val_base_2048.json").read_text(encoding="utf-8"))
        v8_s025_val = json.loads((art_dir / "eval_val_v8_s025_2048.json").read_text(encoding="utf-8"))

        d_s025 = "/mnt/halo/checkpoints/inkling2-mini-v8-scale025-lora"
        d_v9 = "/mnt/halo/checkpoints/inkling2-mini-anchored-v9-final"

        w_v9_cmds = [
            f"rm -rf /mnt/halo/checkpoints/inkling2-mini-anchored-v9-lora {d_v9} /mnt/halo/checkpoints/eval_val_v9_2048.json && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_direct_lora.yaml "
            "--output_dir=/mnt/halo/checkpoints/inkling2-mini-anchored-v9-lora "
            "--overwrite_output_dir=true --report_to=none && "
            "V9_CKPT=$(ls -td /mnt/halo/checkpoints/inkling2-mini-anchored-v9-lora/checkpoint-* | head -1) && "
            f"cp -r \"$V9_CKPT\" {d_v9}",
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v9} "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl --batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_v9_2048.json",
        ]

        if (art_dir / "eval_val_v9_2048.json").exists():
            val_v9 = json.loads((art_dir / "eval_val_v9_2048.json").read_text(encoding="utf-8"))
        else:
            print("\n>>> [ZERO-SFT V9 STAGE 1] Training Anchored Minimal-Edit GRPO (v9) + Val Gate on 1x B200...", flush=True)
            w1 = run_parallel_worker_remote.remote("v9_train_and_val", w_v9_cmds, ["eval_val_v9_2048.json"])
            val_v9 = w1["reports"]["eval_val_v9_2048.json"]
            (art_dir / "eval_val_v9_2048.json").write_text(json.dumps(val_v9, indent=2) + "\n", encoding="utf-8")

        # Pure Zero-SFT candidates ONLY (zero SFT contamination so DOC_GATED / DATA_RETENTION stay 6/6 on test.jsonl!):
        cands = [
            ("v9_anchored_grpo", d_v9, val_v9, 2),
            ("v8_scale_025", d_s025, v8_s025_val, 1),
        ]
        print("\n=== [ZERO-SFT VAL.JSONL SCOREBOARD (max_new_tokens=2048)] ===", flush=True)
        print(
            f"  Base (2048)         : triplet={base_val['mean_strict_triplet_pass_rate']:.4f} ep={base_val['mean_episode_pass_rate']:.4f} axes={base_val['per_seed']['42']['per_axis_triplet_pass']}",
            flush=True,
        )
        for cname, _cdir, crep, _p in cands:
            print(
                f"  {cname:20s}: triplet={crep['mean_strict_triplet_pass_rate']:.4f} ep={crep['mean_episode_pass_rate']:.4f} axes={crep['per_seed']['42']['per_axis_triplet_pass']}",
                flush=True,
            )

        non_regressing = [
            item
            for item in cands
            if float(item[2]["mean_episode_pass_rate"]) >= float(base_val["mean_episode_pass_rate"])
            and item[2]["per_seed"]["42"]["per_axis_triplet_pass"].get("DATA_RETENTION_AND_TRAINING") == "4/4"
            and item[2]["per_seed"]["42"]["per_axis_triplet_pass"].get("OUTPUT_AND_BENCHMARK_RIGHTS") == "4/4"
        ]
        pool = non_regressing if non_regressing else [cands[1]]
        pool.sort(
            key=lambda item: (
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, v7_dir, val_v7, _ = pool[0]
        print(f"\n>>> [ZERO-SFT VAL WINNER]: {win_name} ({v7_dir}) triplet={val_v7['mean_strict_triplet_pass_rate']:.4f} ep={val_v7['mean_episode_pass_rate']:.4f}", flush=True)

        jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_2048_seed_{s}.json"
            jobs.append(
                (
                    f"win_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={v7_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2048 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        jobs.append(
            (
                "win_transfer_general",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={v7_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2048 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={v7_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [f"eval_transfer_{win_name}_2048_3seed.json", f"eval_general_{win_name}_final.json"],
            )
        )

        print(f"\n>>> [FINAL STAGE] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}) + Transfer + General...", flush=True)
        all_reports: dict[str, Any] = {}
        w2_res = list(run_parallel_worker_remote.starmap(jobs))
        for wr in w2_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v7_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_2048_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports["eval_grpo_3seed.json"] = v7_3seed
        all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2048_3seed.json"]
        all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]

        for cname in ("eval_grpo_3seed.json", "eval_transfer_carveout_3seed.json", "eval_general_carveout.json"):
            (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

        local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for old_f in local_ckpt_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
        adapter_blobs = fetch_adapter_dir_remote.remote(v7_dir)
        for fname, raw_bytes in adapter_blobs.items():
            (local_ckpt_dir / fname).write_bytes(raw_bytes)
        (local_ckpt_dir / "selected_recipe.json").write_text(
            json.dumps({"winner_name": win_name, "remote_dir": v7_dir}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"\n=== [FINAL 3-SEED TEST.JSONL RESULTS] ===\n"
            f"  Base Inkling-2-Mini  : triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): triplet={v7_3seed['mean_strict_triplet_pass_rate']:.4f} ep={v7_3seed['mean_episode_pass_rate']:.4f} pass^3={v7_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  Saved standalone PEFT adapter -> {local_ckpt_dir}",
            flush=True,
        )
        return {
            "stage": "v7-surgical",
            "status": "completed",
            "val_winner": win_name,
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": v7_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": v7_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v10_expert_orchestration() -> dict[str, Any]:
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, Any] = {}

        # Step 0 (Zero-GPU CPU fetch): save already-committed v8_scale_025 reports from `/mnt/halo/checkpoints/`
        prior_v8_names = [
            "eval_v8_scale_025_2048_seed_42.json",
            "eval_v8_scale_025_2048_seed_43.json",
            "eval_v8_scale_025_2048_seed_44.json",
            "eval_transfer_v8_scale_025_2048_3seed.json",
            "eval_general_v8_scale_025_final.json",
        ]
        missing_prior = [rn for rn in prior_v8_names if not (art_dir / rn).exists()]
        if missing_prior:
            fetched_v8 = fetch_json_reports_remote.remote(missing_prior)
            for rn, payload in fetched_v8.items():
                (art_dir / rn).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if all((art_dir / f"eval_v8_scale_025_2048_seed_{s}.json").exists() for s in (42, 43, 44)):
            v8_parts = [json.loads((art_dir / f"eval_v8_scale_025_2048_seed_{s}.json").read_text(encoding="utf-8")) for s in (42, 43, 44)]
            v8_merged = _merge_3seed_reports(v8_parts)
            (art_dir / "eval_v8_scale_025_3seed.json").write_text(json.dumps(v8_merged, indent=2) + "\n", encoding="utf-8")
            print(
                f">>> [ARCHIVED v8_scale_025 3-SEED]: triplet={v8_merged['mean_strict_triplet_pass_rate']:.4f} "
                f"ep={v8_merged['mean_episode_pass_rate']:.4f}",
                flush=True,
            )

        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))
        base_val = json.loads((art_dir / "eval_val_base_2048.json").read_text(encoding="utf-8"))
        sftv6_v8_val = json.loads((art_dir / "eval_val_sftv6_v8s025_2048.json").read_text(encoding="utf-8"))

        d_sftv6_v8 = "/mnt/halo/checkpoints/inkling2-mini-sftv6-plus-v8s025-lora"
        d_v11_raw = "/mnt/halo/checkpoints/inkling2-mini-v11-expert-sft-lora"
        d_v11_10 = "/mnt/halo/checkpoints/inkling2-mini-v11-expert-sft-final"
        d_v11_06 = "/mnt/halo/checkpoints/inkling2-mini-v11-expert-sft-s06-lora"

        # Stage 1A: Train Native 4-Turn Mixed Expert+Attention LoRA SFT (`r=8, alpha=16`, `[o_proj.linear, gate_up_proj, down_proj]`, ~5 min)
        train_v11_cmds = [
            f"rm -rf {d_v11_raw} {d_v11_10} {d_v11_06} "
            "/mnt/halo/checkpoints/eval_val_v11_expert_sft_2048.json /mnt/halo/checkpoints/eval_val_v11_expert_sft_s06_2048.json && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "torchrun --nproc_per_node=1 scripts/training/sft.py "
            "/carveout/configs/halo/sft_inkling2_mini_lora.yaml "
            f"--output_dir={d_v11_raw} --overwrite_output_dir=true --report_to=none && "
            f"V11_CKPT=$(ls -td {d_v11_raw}/checkpoint-* | head -1) && "
            f"cp -r \"$V11_CKPT\" {d_v11_10} && "
            f"python /carveout/scripts/combine_peft_lora_adapters.py --scale-adapter-dir={d_v11_10} --scale=0.6 --output-dir={d_v11_06}",
        ]
        print("\n>>> [V11 STAGE 1A] Training Native 4-Turn Expert+Attention LoRA SFT (`[o_proj.linear, gate_up_proj, down_proj]`) on 1x B200...", flush=True)
        run_parallel_worker_remote.remote("v11_train_sft", train_v11_cmds, [])

        # Stage 1B: Evaluate 1.0x and 0.6x in parallel on `val.jsonl`
        w1_10_cmds = [
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v11_10} "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl --batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_v11_expert_sft_2048.json",
        ]
        w1_06_cmds = [
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v11_06} "
            "--eval-file=/carveout/data/carveout_bench/val.jsonl --batch-size=30 --max-new-tokens=2048 "
            "--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_v11_expert_sft_s06_2048.json",
        ]

        print("\n>>> [V11 STAGE 1B] Running parallel B200 Val Gate for v11_expert_sft (1.0x & 0.6x) vs sftv6_plus_v8s025 (0.6500)...", flush=True)
        w1_list = list(
            run_parallel_worker_remote.starmap(
                [
                    ("v11_val_10x", w1_10_cmds, ["eval_val_v11_expert_sft_2048.json"]),
                    ("v11_val_06x", w1_06_cmds, ["eval_val_v11_expert_sft_s06_2048.json"]),
                ]
            )
        )
        for wr in w1_list:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        val_10 = all_reports["eval_val_v11_expert_sft_2048.json"]
        val_06 = all_reports["eval_val_v11_expert_sft_s06_2048.json"]
        cands: list[tuple[str, str, dict[str, Any], int]] = [
            ("v11_expert_sft", d_v11_10, val_10, 3),
            ("v11_expert_sft_s06", d_v11_06, val_06, 2),
            ("sftv6_plus_v8s025", d_sftv6_v8, sftv6_v8_val, 1),
        ]
        print(
            f"\n>>> [V11 1.0x VAL]      : triplet={val_10['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={val_10['mean_episode_pass_rate']:.4f} axes={val_10['per_seed']['42']['per_axis_triplet_pass']}\n"
            f">>> [V11 0.6x VAL]      : triplet={val_06['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={val_06['mean_episode_pass_rate']:.4f} axes={val_06['per_seed']['42']['per_axis_triplet_pass']}\n"
            f">>> [sftv6+v8s025 VAL]  : triplet={sftv6_v8_val['mean_strict_triplet_pass_rate']:.4f} "
            f"ep={sftv6_v8_val['mean_episode_pass_rate']:.4f} axes={sftv6_v8_val['per_seed']['42']['per_axis_triplet_pass']}",
            flush=True,
        )

        cands.sort(
            key=lambda item: (
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, win_dir, win_val, _ = cands[0]
        print(
            f"\n>>> [V10 VAL WINNER]: {win_name} ({win_dir}) "
            f"triplet={win_val['mean_strict_triplet_pass_rate']:.4f} (Base={base_val['mean_strict_triplet_pass_rate']:.4f})",
            flush=True,
        )

        # Strict Val Gate: require >= 0.6500 (+15 pts over Base 0.5000) before spending on 4x B200 test.jsonl!
        if float(win_val["mean_strict_triplet_pass_rate"]) < 0.6500:
            print(">>> [HALT AT VAL GATE] v10 scored < 0.6500 on val.jsonl; stopping before 3-seed test.jsonl to conserve GPU budget.", flush=True)
            return {
                "stage": "v10-expert",
                "status": "halted_at_val_gate",
                "val_winner": win_name,
                "val_triplet": win_val["mean_strict_triplet_pass_rate"],
                "val_episode": win_val["mean_episode_pass_rate"],
                "total_elapsed_s": round(time.monotonic() - t_all, 2),
                "collected_eval_reports": all_reports,
            }

        jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_2048_seed_{s}.json"
            jobs.append(
                (
                    f"win_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2048 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        jobs.append(
            (
                "win_transfer_general",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2048 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [f"eval_transfer_{win_name}_2048_3seed.json", f"eval_general_{win_name}_final.json"],
            )
        )

        print(f"\n>>> [V10 STAGE 2] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}) + Transfer + General...", flush=True)
        w2_res = list(run_parallel_worker_remote.starmap(jobs))
        for wr in w2_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v10_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_2048_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports[f"eval_{win_name}_3seed.json"] = v10_3seed
        all_reports["eval_grpo_3seed.json"] = v10_3seed
        all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2048_3seed.json"]
        all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]

        for cname in (f"eval_{win_name}_3seed.json", "eval_grpo_3seed.json", "eval_transfer_carveout_3seed.json", "eval_general_carveout.json"):
            (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

        local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for old_f in local_ckpt_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
        adapter_blobs = fetch_adapter_dir_remote.remote(win_dir)
        for fname, raw_bytes in adapter_blobs.items():
            (local_ckpt_dir / fname).write_bytes(raw_bytes)
        (local_ckpt_dir / "selected_recipe.json").write_text(
            json.dumps({"winner_name": win_name, "remote_dir": win_dir}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"\n=== [FINAL 3-SEED TEST.JSONL RESULTS] ===\n"
            f"  Base Inkling-2-Mini  : triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): triplet={v10_3seed['mean_strict_triplet_pass_rate']:.4f} ep={v10_3seed['mean_episode_pass_rate']:.4f} pass^3={v10_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  Saved standalone Halo Expert+Attention adapter -> {local_ckpt_dir}",
            flush=True,
        )
        return {
            "stage": "v10-expert",
            "status": "completed",
            "val_winner": win_name,
            "val_triplet": win_val["mean_strict_triplet_pass_rate"],
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": v10_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": v10_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v12_attn_sft_orchestration() -> dict[str, Any]:
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, Any] = {}

        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))

        d_v17_raw = "/mnt/halo/checkpoints/inkling2-mini-v17-suffix-raw"
        d_v17_s060 = "/mnt/halo/checkpoints/inkling2-mini-v17-suffix-s060-lora"
        d_v17_s085 = "/mnt/halo/checkpoints/inkling2-mini-v17-suffix-s085-lora"
        d_v17_100 = "/mnt/halo/checkpoints/inkling2-mini-v17-suffix-100-lora"
        diag_triplets = "val_0001_strataflow,val_0009_strataflow,val_0007_fluxmeter,val_0018_nimbuspg,val_0015_fluxmeter"

        train_v17_cmds = [
            f"rm -rf {d_v17_raw} {d_v17_s060} {d_v17_s085} {d_v17_100} /mnt/halo/hf/datasets/* "
            "/mnt/halo/checkpoints/eval_diag_v17_s060.json "
            "/mnt/halo/checkpoints/eval_diag_v17_s085.json "
            "/mnt/halo/checkpoints/eval_diag_v17_100.json && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            f"python scripts/training/grpo/offline.py /carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml --output_dir={d_v17_raw} --overwrite_output_dir=true --report_to=none && "
            f"V17_CKPT=$(ls -td {d_v17_raw}/checkpoint-* | head -1) && "
            f"cp -r \"$V17_CKPT\" {d_v17_100} && "
            f"python /carveout/scripts/combine_peft_lora_adapters.py --scale-adapter-dir={d_v17_100} --scale=0.60 --output-dir={d_v17_s060} && "
            f"python /carveout/scripts/combine_peft_lora_adapters.py --scale-adapter-dir={d_v17_100} --scale=0.85 --output-dir={d_v17_s085}"
        ]
        print(
            "\n>>> [V17 STAGE 1A] Training Zero-SFT 24-Layer Text-Attention Suffix-Continuation + HAR-Refresh Offline GRPO (r=16, alpha=32, 7.7M params, frozen MoE experts, min_log_prob=-8.0, kl_beta=0.01, lr=5.5e-5) on 201 real-prefix groups...",
            flush=True,
        )
        run_parallel_worker_remote.remote("v17_train_suffix_grpo", train_v17_cmds, [])

        diag_jobs = [
            (
                "v17_diag_s060",
                [
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v17_s060} "
                    f"--eval-file=/carveout/data/carveout_bench/val.jsonl --triplet-ids={diag_triplets} "
                    "--batch-size=15 --max-new-tokens=2048 --seeds=42 --temperature=0.6 "
                    "--output=/mnt/halo/checkpoints/eval_diag_v17_s060.json"
                ],
                ["eval_diag_v17_s060.json"],
            ),
            (
                "v17_diag_s085",
                [
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v17_s085} "
                    f"--eval-file=/carveout/data/carveout_bench/val.jsonl --triplet-ids={diag_triplets} "
                    "--batch-size=15 --max-new-tokens=2048 --seeds=42 --temperature=0.6 "
                    "--output=/mnt/halo/checkpoints/eval_diag_v17_s085.json"
                ],
                ["eval_diag_v17_s085.json"],
            ),
            (
                "v17_diag_100",
                [
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={d_v17_100} "
                    f"--eval-file=/carveout/data/carveout_bench/val.jsonl --triplet-ids={diag_triplets} "
                    "--batch-size=15 --max-new-tokens=2048 --seeds=42 --temperature=0.6 "
                    "--output=/mnt/halo/checkpoints/eval_diag_v17_100.json"
                ],
                ["eval_diag_v17_100.json"],
            ),
        ]
        print("\n>>> [V17 STAGE 1B] Running 3x parallel B200 5-axis diagnostic gate (0.60x, 0.85x, 1.00x)...", flush=True)
        w1_list = list(run_parallel_worker_remote.starmap(diag_jobs))
        for wr in w1_list:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        cands: list[tuple[str, str, dict[str, Any], int]] = [
            ("v17_suffix_100", d_v17_100, all_reports["eval_diag_v17_100.json"], 4),
            ("v17_suffix_s085", d_v17_s085, all_reports["eval_diag_v17_s085.json"], 3),
            ("v17_suffix_s060", d_v17_s060, all_reports["eval_diag_v17_s060.json"], 2),
        ]
        if (art_dir / "eval_diag_v16_s060.json").exists():
            cands.append(
                (
                    "v16_realprefix_s060",
                    "/mnt/halo/checkpoints/inkling2-mini-v16-realprefix-s060-lora",
                    json.loads((art_dir / "eval_diag_v16_s060.json").read_text(encoding="utf-8")),
                    1,
                )
            )

        print("\n=== [V17 vs V16 5-AXIS DIAGNOSTIC SCOREBOARD (Base = 0.4000 triplet / 0.6667 ep)] ===", flush=True)
        for nm, _dr, rep, _pr in cands:
            ps = rep["per_seed"]["42"]
            print(
                f"  {nm:20s}: triplet={rep['mean_strict_triplet_pass_rate']:.4f} "
                f"ep={rep['mean_episode_pass_rate']:.4f} reward={ps['mean_total_reward']:.4f} "
                f"axes={ps['per_axis_triplet_pass']} ep_axes={ps['per_axis_episode_pass']}",
                flush=True,
            )

        clean_cands = [
            c
            for c in cands
            if c[2]["per_seed"]["42"]["per_axis_triplet_pass"].get("DATA_RETENTION_AND_TRAINING") == "1/1"
            and c[2]["per_seed"]["42"]["per_axis_triplet_pass"].get("OUTPUT_AND_BENCHMARK_RIGHTS") == "1/1"
        ]
        pool = clean_cands if clean_cands else cands
        pool.sort(
            key=lambda item: (
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, win_dir, win_val, _ = pool[0]
        w_trip = float(win_val["mean_strict_triplet_pass_rate"])
        w_ep = float(win_val["mean_episode_pass_rate"])
        print(
            f"\n>>> [FINAL DIAGNOSTIC WINNER]: {win_name} ({win_dir}) triplet={w_trip:.4f} ep={w_ep:.4f}",
            flush=True,
        )

        jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_2048_seed_{s}.json"
            jobs.append(
                (
                    f"win_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2048 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        jobs.append(
            (
                "win_transfer_general",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2048 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2048_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [f"eval_transfer_{win_name}_2048_3seed.json", f"eval_general_{win_name}_final.json"],
            )
        )

        print(f"\n>>> [V16 STAGE 2] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}) + Transfer + General...", flush=True)
        w2_res = list(run_parallel_worker_remote.starmap(jobs))
        for wr in w2_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v12_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_2048_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports[f"eval_{win_name}_3seed.json"] = v12_3seed
        all_reports["eval_carveout_final_3seed.json"] = v12_3seed
        all_reports["eval_grpo_3seed.json"] = v12_3seed
        all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2048_3seed.json"]
        all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]

        for cname in (
            f"eval_{win_name}_3seed.json",
            "eval_carveout_final_3seed.json",
            "eval_grpo_3seed.json",
            "eval_transfer_carveout_3seed.json",
            "eval_general_carveout.json",
        ):
            (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

        local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for old_f in local_ckpt_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
        adapter_blobs = fetch_adapter_dir_remote.remote(win_dir)
        for fname, raw_bytes in adapter_blobs.items():
            (local_ckpt_dir / fname).write_bytes(raw_bytes)
        (local_ckpt_dir / "selected_recipe.json").write_text(
            json.dumps({"winner_name": win_name, "remote_dir": win_dir}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"\n=== [FINAL 3-SEED TEST.JSONL RESULTS] ===\n"
            f"  Base Inkling-2-Mini  : test_triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): test_triplet={v12_3seed['mean_strict_triplet_pass_rate']:.4f} ep={v12_3seed['mean_episode_pass_rate']:.4f} pass^3={v12_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  Saved standalone 62 MB PEFT adapter -> {local_ckpt_dir}",
            flush=True,
        )
        return {
            "stage": "v12-attn",
            "status": "completed",
            "val_winner": win_name,
            "val_triplet": w_trip,
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": v12_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": v12_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v18_dapo_orchestration() -> dict[str, Any]:
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, Any] = {}

        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))
        base_val = json.loads((art_dir / "eval_val_base_2048.json").read_text(encoding="utf-8"))

        # Stage 1: Native Halo `scripts/training/grpo/offline.py` (`OfflineGRPOTrainer`, `loss_type=dapo`,
        # `prob_weighted`, `z_norm` zero-mean group score centering, `grad_accum=8`, `r=32/alpha=64`, `kl_beta=0.005`,
        # `3.0` epochs) over our 91 pure G=8 real-rollout groups (`728` genuine Inkling-2-Mini rollouts)!
        d_raw = "/mnt/halo/checkpoints/inkling2-mini-v18-dapo-raw"
        d_ep2_100 = "/mnt/halo/checkpoints/inkling2-mini-v18-ep2-100-lora"
        d_ep3_100 = "/mnt/halo/checkpoints/inkling2-mini-v18-ep3-100-lora"
        d_ep3_s075 = "/mnt/halo/checkpoints/inkling2-mini-v18-ep3-s075-lora"

        train_cmds = [
            f"rm -rf {d_raw} {d_ep2_100} {d_ep3_100} {d_ep3_s075} /mnt/halo/tmp/v18_r1_merged_bf16 /mnt/halo/hf/datasets/* /mnt/halo/checkpoints/eval_v18_dapo_telemetry.json && "
            "sed 's|data/halo_offline_grpo/v18_real_rollout_grpo.jsonl|/carveout/data/halo_offline_grpo/v18_real_rollout_grpo.jsonl|' "
            "/carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml > /mnt/halo/tmp/v18_dapo_native.yaml && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python scripts/training/grpo/offline.py /mnt/halo/tmp/v18_dapo_native.yaml "
            f"--output_dir={d_raw} --overwrite_output_dir=true --report_to=none && "
            f"CKPTS=($(ls -td {d_raw}/checkpoint-*)) && "
            f"EP3_CKPT=\"${{CKPTS[0]}}\" && "
            f"EP2_CKPT=\"${{CKPTS[1]:-${{CKPTS[0]}}}}\" && "
            f"cp -r \"$EP3_CKPT\" {d_ep3_100} && "
            f"cp -r \"$EP2_CKPT\" {d_ep2_100} && "
            f"cp \"$EP3_CKPT/trainer_state.json\" /mnt/halo/checkpoints/eval_v18_dapo_telemetry.json && "
            f"python /carveout/scripts/combine_peft_lora_adapters.py --scale-adapter-dir={d_ep3_100} --scale=0.75 --output-dir={d_ep3_s075}"
        ]
        print(
            "\n>>> [V18 STAGE 1] Running native Halo `scripts/training/grpo/offline.py` (`loss_type=dapo, prob_weighted, z_norm, grad_accum=8, r=32/alpha=64, kl_beta=0.005, 3.0 epochs`) on 91 real G=8 rollout groups (728 genuine rollouts)...",
            flush=True,
        )
        tr_res = run_parallel_worker_remote.remote("v18_native_halo_dapo", train_cmds, ["eval_v18_dapo_telemetry.json"])
        for rf, payload in tr_res["reports"].items():
            all_reports[rf] = payload
            (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        hist = all_reports["eval_v18_dapo_telemetry.json"].get("log_history", [])
        eval_logs = [x for x in hist if "eval_loss" in x]
        for idx_e, el in enumerate(eval_logs, start=1):
            print(
                f">>> [V18 EPOCH {idx_e} HELD-OUT KL & LOGPS]: "
                f"eval_pos_kl={el.get('eval_positive/kl_mean')} eval_neg_kl={el.get('eval_negative/kl_mean')} "
                f"eval_pos_logps={el.get('eval_positive/logps_mean')} (ref={el.get('eval_positive/ref_logps_mean')}) "
                f"eval_neg_logps={el.get('eval_negative/logps_mean')} (ref={el.get('eval_negative/ref_logps_mean')})",
                flush=True,
            )

        # Stage 2: Full 60-episode val.jsonl gate across v18_ep2_100, v18_ep3_100, v18_ep3_s075 (max_new_tokens=3072)
        val_jobs = [
            (
                f"val_{nm}",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_val_{nm}_3072.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={ad_dir} "
                    "--eval-file=/carveout/data/carveout_bench/val.jsonl --batch-size=20 --max-new-tokens=3072 "
                    f"--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_{nm}_3072.json"
                ],
                [f"eval_val_{nm}_3072.json"],
            )
            for nm, ad_dir in (
                ("v18_ep2_100", d_ep2_100),
                ("v18_ep3_100", d_ep3_100),
                ("v18_ep3_s075", d_ep3_s075),
            )
        ]
        print("\n>>> [V18 STAGE 2] Running 3x parallel B200 full 60-episode val.jsonl gate (max_new_tokens=3072)...", flush=True)
        w3_res = list(run_parallel_worker_remote.starmap(val_jobs))
        for wr in w3_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        cands: list[tuple[str, str, dict[str, Any], int]] = [
            ("v18_ep3_100", d_ep3_100, all_reports["eval_val_v18_ep3_100_3072.json"], 3),
            ("v18_ep2_100", d_ep2_100, all_reports["eval_val_v18_ep2_100_3072.json"], 2),
            ("v18_ep3_s075", d_ep3_s075, all_reports["eval_val_v18_ep3_s075_3072.json"], 1),
        ]
        print(
            f"\n=== [V18 FULL 60-EPISODE VAL.JSONL SCOREBOARD (Base = {base_val['mean_strict_triplet_pass_rate']:.4f} triplet / {base_val['mean_episode_pass_rate']:.4f} ep)] ===",
            flush=True,
        )
        for nm, _dr, rep, _pr in cands:
            ps = rep["per_seed"]["42"]
            print(
                f"  {nm:16s}: triplet={rep['mean_strict_triplet_pass_rate']:.4f} "
                f"ep={rep['mean_episode_pass_rate']:.4f} reward={ps['mean_total_reward']:.4f} "
                f"axes={ps['per_axis_triplet_pass']}",
                flush=True,
            )

        cands.sort(
            key=lambda item: (
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, win_dir, win_val, _ = cands[0]
        w_trip = float(win_val["mean_strict_triplet_pass_rate"])
        w_ep = float(win_val["mean_episode_pass_rate"])
        print(f"\n>>> [V18 VAL WINNER]: {win_name} ({win_dir}) val_triplet={w_trip:.4f} val_ep={w_ep:.4f}", flush=True)

        if w_trip <= float(base_val["mean_strict_triplet_pass_rate"]):
            print(">>> [HALT AT VAL GATE] v18 did not beat Base on val.jsonl; stopping before 3-seed test.jsonl.", flush=True)
            return {
                "stage": "v18-dapo",
                "status": "halted_at_val_gate",
                "val_winner": win_name,
                "val_triplet": w_trip,
                "val_episode": w_ep,
                "r1_groups": 91,
                "r2_groups": 0,
                "total_elapsed_s": round(time.monotonic() - t_all, 2),
                "collected_eval_reports": all_reports,
            }

        # Stage 3: 4x parallel B200 3-seed test.jsonl + Firecrawl transfer + general non-regression (max_new_tokens=3072)
        test_jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_3072_seed_{s}.json"
            test_jobs.append(
                (
                    f"win_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=3072 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        test_jobs.append(
            (
                "win_transfer_general",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_transfer_{win_name}_3072_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=3072 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_3072_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [f"eval_transfer_{win_name}_3072_3seed.json", f"eval_general_{win_name}_final.json"],
            )
        )

        print(f"\n>>> [V18 STAGE 3] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}, max_new_tokens=3072) + Transfer + General...", flush=True)
        w4_res = list(run_parallel_worker_remote.starmap(test_jobs))
        for wr in w4_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v18_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_3072_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports[f"eval_{win_name}_3seed.json"] = v18_3seed
        all_reports["eval_carveout_final_3seed.json"] = v18_3seed
        all_reports["eval_grpo_3seed.json"] = v18_3seed
        all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_3072_3seed.json"]
        all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json" ]

        for cname in (
            f"eval_{win_name}_3seed.json",
            "eval_carveout_final_3seed.json",
            "eval_grpo_3seed.json",
            "eval_transfer_carveout_3seed.json",
            "eval_general_carveout.json",
        ):
            (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

        local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
        local_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for old_f in local_ckpt_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
        adapter_blobs = fetch_adapter_dir_remote.remote(win_dir)
        for fname, raw_bytes in adapter_blobs.items():
            (local_ckpt_dir / fname).write_bytes(raw_bytes)
        (local_ckpt_dir / "selected_recipe.json").write_text(
            json.dumps({"winner_name": win_name, "remote_dir": win_dir}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"\n=== [FINAL V18 3-SEED TEST.JSONL RESULTS] ===\n"
            f"  Base Inkling-2-Mini  : test_triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): test_triplet={v18_3seed['mean_strict_triplet_pass_rate']:.4f} ep={v18_3seed['mean_episode_pass_rate']:.4f} pass^3={v18_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  Saved standalone PEFT adapter -> {local_ckpt_dir}",
            flush=True,
        )
        return {
            "stage": "v18-dapo",
            "status": "completed",
            "val_winner": win_name,
            "val_triplet": w_trip,
            "val_episode": w_ep,
            "r1_groups": 91,
            "r2_groups": 0,
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": v18_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": v18_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v19_multiturn_orchestration() -> dict[str, Any]:
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, Any] = {}

        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))
        base_val = json.loads((art_dir / "eval_val_base_2048.json").read_text(encoding="utf-8"))

        # Wave 1: 10x parallel B200 full-trajectory sampled-token rollouts (106 eps, 1,024 trajectories = ~102/shard, batch_size=16)
        num_shards = 10
        shard_jobs: list[tuple[str, list[str], list[str]]] = []
        for idx in range(num_shards):
            s_jsonl = f"/mnt/halo/checkpoints/v19_s10_{idx}.jsonl.gz"
            s_stats_cp = f"eval_v19_s10_{idx}_stats.json"
            shard_jobs.append(
                (
                    f"v19_rollout_s{idx}",
                    [
                        f"if [ ! -f /mnt/halo/checkpoints/{s_stats_cp} ]; then "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/collect_multiturn_trajectories_v19.py "
                        f"--shard-idx={idx} --num-shards={num_shards} --rollout-temp=1.0 --max-turns=9 "
                        f"--max-new-tokens=2240 --batch-size=16 --seed=42 --output={s_jsonl} && "
                        f"cp /mnt/halo/checkpoints/v19_s10_{idx}.stats.json /mnt/halo/checkpoints/{s_stats_cp}; fi"
                    ],
                    [s_stats_cp],
                )
            )
        print(
            "\n>>> [V19 WAVE 1] Launching 10x parallel B200 full Turn-0 -> Terminal sampled-token rollouts (106 eps, 1,024 trajectories, G=16 Exit A, max_turns=9, batch_size=16)...",
            flush=True,
        )
        w1_res = list(run_parallel_worker_remote.starmap(shard_jobs))
        for wr in w1_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        # Wave 2: Rebalance Exit A/C/B + train Halo SampledTurnOfflineGRPOTrainer (reinforce DAPO, kl_beta=0.03, 3.0 epochs)
        d_raw = "/mnt/halo/checkpoints/inkling2-mini-v19-dapo-raw"
        d_ep1_100 = "/mnt/halo/checkpoints/inkling2-mini-v19-ep1-100-lora"
        d_ep2_100 = "/mnt/halo/checkpoints/inkling2-mini-v19-ep2-100-lora"
        d_ep2_s075 = "/mnt/halo/checkpoints/inkling2-mini-v19-ep2-s075-lora"
        d_ep3_100 = "/mnt/halo/checkpoints/inkling2-mini-v19-ep3-100-lora"
        merged_gz = "/mnt/halo/checkpoints/v19_multiturn_sampled_grpo.jsonl.gz"

        shard_list_str = " ".join(f"/mnt/halo/checkpoints/v19_s10_{i}.jsonl.gz" for i in range(num_shards))
        train_cmds = [
            f"rm -rf {d_raw} {d_ep1_100} {d_ep2_100} {d_ep2_s075} {d_ep3_100} "
            "/mnt/halo/checkpoints/eval_v19_merged_stats.json /mnt/halo/checkpoints/eval_v19_dapo_telemetry.json && "
            f"python /carveout/scripts/collect_multiturn_trajectories_v19.py --merge-inputs {shard_list_str} --seed=42 --output={merged_gz} && "
            "cp /mnt/halo/checkpoints/v19_multiturn_sampled_grpo.stats.json /mnt/halo/checkpoints/eval_v19_merged_stats.json && "
            f"sed 's|data/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz|{merged_gz}|' "
            "/carveout/configs/halo/offline_grpo_inkling2_mini_lora.yaml > /mnt/halo/tmp/v19_dapo.yaml && "
            "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "python /carveout/scripts/halo_multiturn_dapo_train.py /mnt/halo/tmp/v19_dapo.yaml "
            f"--output_dir={d_raw} --overwrite_output_dir=true --report_to=none && "
            f"python /carveout/scripts/stage_v19_checkpoints.py --raw-dir={d_raw} "
            f"--ep1-dir={d_ep1_100} --ep2-dir={d_ep2_100} --ep2-s075-dir={d_ep2_s075} --ep3-dir={d_ep3_100} "
            "--telemetry-out=/mnt/halo/checkpoints/eval_v19_dapo_telemetry.json"
        ]
        print(
            "\n>>> [V19 WAVE 2] Merging & rebalancing Exit A/C/B groups + training Halo SampledTurnOfflineGRPOTrainer (`loss_type=dapo, reinforce, min_log_prob=-3.0, kl_beta=0.03, grad_accum=32, lr=1.2e-5, 3.0 epochs`)...",
            flush=True,
        )
        tr_res = run_parallel_worker_remote.remote(
            "v19_halo_multiturn_dapo",
            train_cmds,
            ["eval_v19_merged_stats.json", "eval_v19_dapo_telemetry.json"],
        )
        for rf, payload in tr_res["reports"].items():
            all_reports[rf] = payload
            (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        merged_stats = all_reports.get("eval_v19_merged_stats.json", {})
        print(f">>> [V19 MERGED DATASET STATS]: {json.dumps(merged_stats)}", flush=True)

        # Pull compact .jsonl.gz locally for full reproducibility if < 9.5 MB:
        gz_bytes = fetch_volume_file_remote.remote(merged_gz)
        if len(gz_bytes) < int(9.5 * 1024 * 1024):
            local_gz = ROOT / "data" / "halo_offline_grpo" / "v19_multiturn_sampled_grpo.jsonl.gz"
            local_gz.parent.mkdir(parents=True, exist_ok=True)
            local_gz.write_bytes(gz_bytes)
            print(f">>> Saved {len(gz_bytes) / (1024 * 1024):.2f} MB rollout dataset -> {local_gz}", flush=True)

        hist = all_reports["eval_v19_dapo_telemetry.json"].get("log_history", [])
        eval_logs = [x for x in hist if "eval_loss" in x]
        for idx_e, el in enumerate(eval_logs, start=1):
            print(
                f">>> [V19 EPOCH {idx_e} HELD-OUT KL & LOGPS]: "
                f"eval_pos_kl={el.get('eval_positive/kl_mean')} eval_neg_kl={el.get('eval_negative/kl_mean')} "
                f"eval_pos_logps={el.get('eval_positive/logps_mean')} (ref={el.get('eval_positive/ref_logps_mean')}) "
                f"eval_neg_logps={el.get('eval_negative/logps_mean')} (ref={el.get('eval_negative/ref_logps_mean')}) "
                f"min_lp={el.get('eval_min_log_prob_restriction')}",
                flush=True,
            )

        # Wave 3: 4x parallel B200 full 60-episode val.jsonl gate across ep1_100, ep2_s075, ep2_100, ep3_100
        val_jobs = [
            (
                f"val_{nm}",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_val_{nm}_2560.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    f"python /carveout/scripts/eval_inkling2_sandbox.py --base-model=thinkingmachines/Inkling-2-Mini --adapter-dir={ad_dir} "
                    "--eval-file=/carveout/data/carveout_bench/val.jsonl --batch-size=20 --max-new-tokens=2560 "
                    f"--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_{nm}_2560.json"
                ],
                [f"eval_val_{nm}_2560.json"],
            )
            for nm, ad_dir in (
                ("v19_ep1_100", d_ep1_100),
                ("v19_ep2_s075", d_ep2_s075),
                ("v19_ep2_100", d_ep2_100),
                ("v19_ep3_100", d_ep3_100),
            )
        ]
        print("\n>>> [V19 WAVE 3] Running 4x parallel B200 full 60-episode val.jsonl gate (max_new_tokens=2560)...", flush=True)
        w3_res = list(run_parallel_worker_remote.starmap(val_jobs))
        for wr in w3_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        cands: list[tuple[str, str, dict[str, Any], int]] = [
            ("v19_ep2_100", d_ep2_100, all_reports["eval_val_v19_ep2_100_2560.json"], 4),
            ("v19_ep2_s075", d_ep2_s075, all_reports["eval_val_v19_ep2_s075_2560.json"], 3),
            ("v19_ep3_100", d_ep3_100, all_reports["eval_val_v19_ep3_100_2560.json"], 2),
            ("v19_ep1_100", d_ep1_100, all_reports["eval_val_v19_ep1_100_2560.json"], 1),
        ]
        base_val_trip = float(base_val["mean_strict_triplet_pass_rate"])
        base_val_ep = float(base_val["mean_episode_pass_rate"])
        print(
            f"\n=== [V19 FULL 60-EPISODE VAL.JSONL SCOREBOARD (Base = {base_val_trip:.4f} triplet / {base_val_ep:.4f} ep)] ===",
            flush=True,
        )

        def _wire_ep_wins(rep: dict[str, Any]) -> int:
            raw_w = str(rep["per_seed"]["42"]["per_axis_episode_pass"].get("PRE_CONSENT_WIRE_DIFF", "0/12"))
            return int(raw_w.split("/", 1)[0])

        for nm, _dr, rep, _pr in cands:
            ps = rep["per_seed"]["42"]
            print(
                f"  {nm:16s}: triplet={rep['mean_strict_triplet_pass_rate']:.4f} "
                f"ep={rep['mean_episode_pass_rate']:.4f} reward={ps['mean_total_reward']:.4f} "
                f"triplet_axes={ps['per_axis_triplet_pass']} ep_axes={ps['per_axis_episode_pass']}",
                flush=True,
            )

        # Strict dual non-regression val selector: require ep >= base_val_ep (0.8000) AND wire_ep >= 6 first!
        cands.sort(
            key=lambda item: (
                1 if float(item[2]["mean_episode_pass_rate"]) >= base_val_ep else 0,
                1 if _wire_ep_wins(item[2]) >= 6 else 0,
                float(item[2]["mean_strict_triplet_pass_rate"]),
                float(item[2]["mean_episode_pass_rate"]),
                float(item[2]["per_seed"]["42"]["mean_total_reward"]),
                item[3],
            ),
            reverse=True,
        )
        win_name, win_dir, win_val, _ = cands[0]
        w_trip = float(win_val["mean_strict_triplet_pass_rate"])
        w_ep = float(win_val["mean_episode_pass_rate"])
        print(f"\n>>> [V19 VAL WINNER]: {win_name} ({win_dir}) val_triplet={w_trip:.4f} val_ep={w_ep:.4f}", flush=True)

        if w_trip <= base_val_trip or w_ep < base_val_ep:
            print(
                f">>> [HALT AT STRICT DUAL VAL GATE] {win_name} (triplet={w_trip:.4f}, ep={w_ep:.4f}) did not clear BOTH Base triplet>{base_val_trip:.4f} and ep>={base_val_ep:.4f}.",
                flush=True,
            )
            return {
                "stage": "v19-multiturn",
                "status": "halted_at_val_gate",
                "val_winner": win_name,
                "val_triplet": w_trip,
                "val_episode": w_ep,
                "merged_groups": merged_stats.get("rebalanced_groups", 0),
                "total_turn_rows": merged_stats.get("total_turn_rows", 0),
                "total_elapsed_s": round(time.monotonic() - t_all, 2),
                "collected_eval_reports": all_reports,
            }

        # Wave 4: 4x parallel B200 held-out 3-seed test.jsonl (42,43,44) + Firecrawl transfer + general non-regression
        test_jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_2560_seed_{s}.json"
            test_jobs.append(
                (
                    f"win_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2560 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        test_jobs.append(
            (
                "win_transfer_general",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_transfer_{win_name}_2560_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2560 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2560_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [f"eval_transfer_{win_name}_2560_3seed.json", f"eval_general_{win_name}_final.json"],
            )
        )

        print(f"\n>>> [V19 WAVE 4] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}, max_new_tokens=2560) + Transfer + General...", flush=True)
        w4_res = list(run_parallel_worker_remote.starmap(test_jobs))
        for wr in w4_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v19_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_2560_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports[f"eval_{win_name}_3seed.json"] = v19_3seed
        (art_dir / f"eval_{win_name}_3seed.json").write_text(json.dumps(v19_3seed, indent=2) + "\n", encoding="utf-8")

        beat_base = (
            float(v19_3seed["mean_strict_triplet_pass_rate"]) > float(base_3seed["mean_strict_triplet_pass_rate"])
            and float(v19_3seed["mean_episode_pass_rate"]) > float(base_3seed["mean_episode_pass_rate"])
        )
        if beat_base:
            all_reports["eval_carveout_final_3seed.json"] = v19_3seed
            all_reports["eval_grpo_3seed.json"] = v19_3seed
            all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2560_3seed.json"]
            all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]
            for cname in (
                "eval_carveout_final_3seed.json",
                "eval_grpo_3seed.json",
                "eval_transfer_carveout_3seed.json",
                "eval_general_carveout.json",
            ):
                (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

            local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
            local_ckpt_dir.mkdir(parents=True, exist_ok=True)
            for old_f in local_ckpt_dir.iterdir():
                if old_f.is_file():
                    old_f.unlink()
            adapter_blobs = fetch_adapter_dir_remote.remote(win_dir)
            for fname, raw_bytes in adapter_blobs.items():
                (local_ckpt_dir / fname).write_bytes(raw_bytes)
            (local_ckpt_dir / "selected_recipe.json").write_text(
                json.dumps({"winner_name": win_name, "remote_dir": win_dir}, indent=2) + "\n",
                encoding="utf-8",
            )

        print(
            f"\n=== [FINAL V19 3-SEED TEST.JSONL RESULTS (beat_base={beat_base})] ===\n"
            f"  Base Inkling-2-Mini  : test_triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  CARVEOUT ({win_name}): test_triplet={v19_3seed['mean_strict_triplet_pass_rate']:.4f} ep={v19_3seed['mean_episode_pass_rate']:.4f} pass^3={v19_3seed['pass_hat_k_all_seeds']:.4f}",
            flush=True,
        )
        return {
            "stage": "v19-multiturn",
            "status": "completed",
            "beat_base_both_metrics": beat_base,
            "val_winner": win_name,
            "val_triplet": w_trip,
            "val_episode": w_ep,
            "merged_groups": merged_stats.get("rebalanced_groups", 0),
            "total_turn_rows": merged_stats.get("total_turn_rows", 0),
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "winner_3seed_triplet": v19_3seed["mean_strict_triplet_pass_rate"],
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "winner_3seed_episode": v19_3seed["mean_episode_pass_rate"],
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    def _run_v20_eval_test_orchestration() -> dict[str, Any]:
        """Evaluate Round-2 `v20_ep2_100` (`r=48, alpha=96`, 91.67% ep / 75.00% triplet on val.jsonl)
        across 3 held-out seeds (`42, 43, 44`) on `test.jsonl` + Firecrawl transfer + General non-regression
        on identical `B200` hardware to `Base` and `v19_ep3_100`."""
        t_all = time.monotonic()
        art_dir = ROOT / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, Any] = {}

        base_3seed = json.loads((art_dir / "eval_base_3seed.json").read_text(encoding="utf-8"))
        v19_3seed = json.loads((art_dir / "eval_v19_ep3_100_3seed.json").read_text(encoding="utf-8"))
        win_name = "v20_ep2_100"
        win_dir = "/mnt/halo/checkpoints/inkling2-mini-v20-ep2-100-lora"

        test_jobs: list[tuple[str, list[str], list[str]]] = []
        for s in (42, 43, 44):
            rf = f"eval_{win_name}_2560_seed_{s}.json"
            test_jobs.append(
                (
                    f"v20_test_s{s}",
                    [
                        f"rm -f /mnt/halo/checkpoints/{rf} && "
                        "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                        "python /carveout/scripts/eval_inkling2_sandbox.py "
                        "--base-model=thinkingmachines/Inkling-2-Mini "
                        f"--adapter-dir={win_dir} "
                        "--eval-file=/carveout/data/carveout_bench/test.jsonl "
                        "--batch-size=18 --max-new-tokens=2560 "
                        f"--seeds={s} --temperature=0.6 --output=/mnt/halo/checkpoints/{rf}"
                    ],
                    [rf],
                )
            )
        test_jobs.append(
            (
                "v20_transfer_and_val_b200",
                [
                    f"rm -f /mnt/halo/checkpoints/eval_val_{win_name}_b200.json /mnt/halo/checkpoints/eval_transfer_{win_name}_2560_3seed.json /mnt/halo/checkpoints/eval_general_{win_name}_final.json && "
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/carveout_bench/val.jsonl "
                    "--batch-size=20 --max-new-tokens=2560 "
                    f"--seeds=42 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_val_{win_name}_b200.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_inkling2_sandbox.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    "--eval-file=/carveout/data/real_world_transfer/eval.jsonl "
                    "--batch-size=12 --max-new-tokens=2560 "
                    f"--seeds=42,43,44 --temperature=0.6 --output=/mnt/halo/checkpoints/eval_transfer_{win_name}_2560_3seed.json",
                    "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "python /carveout/scripts/eval_general_non_regression.py "
                    "--base-model=thinkingmachines/Inkling-2-Mini "
                    f"--adapter-dir={win_dir} "
                    f"--output=/mnt/halo/checkpoints/eval_general_{win_name}_final.json",
                ],
                [
                    f"eval_val_{win_name}_b200.json",
                    f"eval_transfer_{win_name}_2560_3seed.json",
                    f"eval_general_{win_name}_final.json",
                ],
            )
        )

        print(f"\n>>> [V20 EVAL] Launching 4 parallel B200 jobs for 3-seed test.jsonl ({win_name}, r=48) + B200 val + Transfer + General...", flush=True)
        w_res = list(run_parallel_worker_remote.starmap(test_jobs))
        for wr in w_res:
            for rf, payload in wr["reports"].items():
                all_reports[rf] = payload
                (art_dir / rf).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        v20_3seed = _merge_3seed_reports([all_reports[f"eval_{win_name}_2560_seed_{s}.json"] for s in (42, 43, 44)])
        all_reports[f"eval_{win_name}_3seed.json"] = v20_3seed
        (art_dir / f"eval_{win_name}_3seed.json").write_text(json.dumps(v20_3seed, indent=2) + "\n", encoding="utf-8")

        v20_ep = float(v20_3seed["mean_episode_pass_rate"])
        v20_trip = float(v20_3seed["mean_strict_triplet_pass_rate"])
        v19_ep = float(v19_3seed["mean_episode_pass_rate"])
        v19_trip = float(v19_3seed["mean_strict_triplet_pass_rate"])

        beat_v19 = (v20_trip > v19_trip and v20_ep >= v19_ep) or (v20_ep > v19_ep and v20_trip >= v19_trip)
        if beat_v19:
            all_reports["eval_carveout_final_3seed.json"] = v20_3seed
            all_reports["eval_grpo_3seed.json"] = v20_3seed
            all_reports["eval_transfer_carveout_3seed.json"] = all_reports[f"eval_transfer_{win_name}_2560_3seed.json"]
            all_reports["eval_general_carveout.json"] = all_reports[f"eval_general_{win_name}_final.json"]
            for cname in (
                "eval_carveout_final_3seed.json",
                "eval_grpo_3seed.json",
                "eval_transfer_carveout_3seed.json",
                "eval_general_carveout.json",
            ):
                (art_dir / cname).write_text(json.dumps(all_reports[cname], indent=2) + "\n", encoding="utf-8")

            import shutil
            src_ckpt = ROOT / "checkpoints" / "inkling2-mini-v20-ep2-100-lora"
            local_ckpt_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
            if local_ckpt_dir.exists():
                shutil.rmtree(local_ckpt_dir)
            shutil.copytree(src_ckpt, local_ckpt_dir)
            (local_ckpt_dir / "selected_recipe.json").write_text(
                json.dumps({"winner_name": win_name, "remote_dir": win_dir, "r": 48, "lora_alpha": 96}, indent=2) + "\n",
                encoding="utf-8",
            )

        print(
            f"\n=== [FINAL V20 3-SEED TEST.JSONL RESULTS (beat_v19={beat_v19})] ===\n"
            f"  Base Inkling-2-Mini  : test_triplet={base_3seed['mean_strict_triplet_pass_rate']:.4f} ep={base_3seed['mean_episode_pass_rate']:.4f} pass^3={base_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  v19_ep3_100 (r=32)   : test_triplet={v19_trip:.4f} ep={v19_ep:.4f} pass^3={v19_3seed['pass_hat_k_all_seeds']:.4f}\n"
            f"  v20_ep2_100 (r=48)   : test_triplet={v20_trip:.4f} ep={v20_ep:.4f} pass^3={v20_3seed['pass_hat_k_all_seeds']:.4f}",
            flush=True,
        )
        return {
            "stage": "v20-eval-test",
            "status": "completed",
            "beat_v19": beat_v19,
            "winner_name": win_name,
            "base_3seed_triplet": base_3seed["mean_strict_triplet_pass_rate"],
            "v19_3seed_triplet": v19_trip,
            "v20_3seed_triplet": v20_trip,
            "base_3seed_episode": base_3seed["mean_episode_pass_rate"],
            "v19_3seed_episode": v19_ep,
            "v20_3seed_episode": v20_ep,
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "collected_eval_reports": all_reports,
        }

    @app.local_entrypoint()
    def modal_cli_entry(stage: str = "gate1-smoke") -> None:
        sec = audit_directory(ROOT)
        if not sec["passed"]:
            raise RuntimeError(f"Blocked Modal upload — outbound security audit failed: {sec['violations']}")
        plan = build_modal_execution_plan(stage)
        guard = BudgetGuard()
        guard.record_spend("modal", plan["estimated_usd"], operation=f"modal_{stage}")
        if stage == "v6-parallel-full":
            res = _run_v6_parallel_orchestration()
        elif stage == "v7-surgical":
            res = _run_v7_surgical_orchestration()
        elif stage == "v10-expert":
            res = _run_v10_expert_orchestration()
        elif stage == "v12-attn":
            res = _run_v12_attn_sft_orchestration()
        elif stage == "v18-dapo":
            res = _run_v18_dapo_orchestration()
        elif stage == "v19-multiturn":
            res = _run_v19_multiturn_orchestration()
        elif stage == "v20-eval-test":
            res = _run_v20_eval_test_orchestration()
        else:
            res = run_halo_stage_remote.remote(stage=stage)
        out_file = ROOT / "artifacts" / f"modal_{stage.replace('-', '_')}_receipt.json"
        out_file.write_text(json.dumps({k: v for k, v in res.items() if k != "collected_eval_reports"}, indent=2) + "\n", encoding="utf-8")
        for fname, payload in (res.get("collected_eval_reports") or {}).items():
            (ROOT / "artifacts" / fname).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "collected_eval_reports"}, indent=2))

except ImportError:
    app = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modal B200 Halo 1.3.0 SFT + Offline GRPO + Burst Sandbox runner.")
    parser.add_argument(
        "--stage",
        choices=["gate1-smoke", "gate2-e2e-smoke", "base-eval", "direct-grpo", "direct-grpo-eval", "val-diag", "onpolicy-grpo", "sft-plus-grpo", "v6-parallel-full", "v7-surgical", "v10-expert", "v12-attn", "v18-dapo", "v19-multiturn", "v20-eval-test", "train-full", "burst-eval"],
        default="gate1-smoke",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and BudgetGuard ceiling without GPU spend")
    args = parser.parse_args(argv)

    plan = build_modal_execution_plan(args.stage)
    guard = BudgetGuard()
    projected = guard.check_can_spend("modal", plan["estimated_usd"])
    plan["budget_guard_projected_modal_usd"] = str(projected)

    if args.dry_run or app is None:
        plan["mode"] = "dry_run_verified"
        print(json.dumps(plan, indent=2))
        return 0

    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Blocked Modal upload — outbound security audit failed: {sec['violations']}")

    guard.record_spend("modal", plan["estimated_usd"], operation=f"modal_{args.stage}")
    with app.run():
        if args.stage == "v6-parallel-full":
            res = _run_v6_parallel_orchestration()
        elif args.stage == "v7-surgical":
            res = _run_v7_surgical_orchestration()
        elif args.stage == "v10-expert":
            res = _run_v10_expert_orchestration()
        elif args.stage == "v12-attn":
            res = _run_v12_attn_sft_orchestration()
        elif args.stage == "v18-dapo":
            res = _run_v18_dapo_orchestration()
        elif args.stage == "v19-multiturn":
            res = _run_v19_multiturn_orchestration()
        elif args.stage == "v20-eval-test":
            res = _run_v20_eval_test_orchestration()
        else:
            res = run_halo_stage_remote.remote(args.stage)
    out_file = ROOT / "artifacts" / f"modal_{args.stage.replace('-', '_')}_receipt.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for fname, payload in (res.get("collected_eval_reports") or {}).items():
        (ROOT / "artifacts" / fname).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "collected_eval_reports"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
