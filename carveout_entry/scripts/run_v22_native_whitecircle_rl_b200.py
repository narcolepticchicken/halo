#!/usr/bin/env python3
"""Isolated `CARVEOUT v22` Native-Halo `WhiteCircleScorer` (`source: whitecircle`) RL Runner on Modal `B200`.

Stages:
  stage-a  CPU-only (`cpu=2`, `0` GPUs) native `halo.rewards.scorers.whitecircle.WhiteCircleScorer`
           scoring across all 106 multi-turn RL episode groups (`v20` 91 + `v21` 15 = 106 groups,
           994 terminal assistant completions) against the configured White Circle environment
           (`WHITECIRCLE_ENVIRONMENT_ID`, all 4 policy IDs), advantage shaping, and
           token-mass-balanced `v22_whitecircle_multiturn_sampled_grpo.jsonl.gz` export.
  stage-b  `1x B200` `merge_peft_adapters.py` (`v21` -> `/tmp/v21_merged_bf16`) +
           `SampledTurnOfflineGRPOTrainer` (`r=16, alpha=32, kl_beta=0.05, lr=8e-6, epochs=2.0,
           dapo + reinforce, min_log_prob=-3.0`) + `r=80, alpha=160` standalone PEFT composition
           at delta scales `[0.50, 0.25, 1.00]` + 1-seed (`seed=42`, 60 eps) `val.jsonl` selection.
  stage-c  Parallel 3-seed (`42, 43, 44`, 270 episodes) `B200` held-out `test.jsonl` verification
           (`--force-final-turn-json --max-turns=8 --max-new-tokens=2048 --temperature=0.6
           --reasoning-effort=low --save-all-episodes`) + private HF Bucket & private HF Model Repo
           upload when `mean_episode_pass_rate >= 0.9000`.
  rescue-v22-cpu
           CPU-only (`cpu=2`, `0` GPUs) rescue of `/mnt/halo/v22_work/inkling2-mini-v22-whitecircle-lora`
           from Modal volume `carveout-halo-runs` to private HF Bucket, private HF Model Repo,
           `/tmp/v22_lora_stage`, and `checkpoints/HF_BUCKET_INVENTORY.json`.
  all      Run `stage-a` -> `stage-b` -> `stage-c` end-to-end via ephemeral `modal run` (`0` persistent GPUs).

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/run_v22_native_whitecircle_rl_b200.py --stage all
  python3 scripts/run_v22_native_whitecircle_rl_b200.py --dry-run
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from dataclasses import fields as dataclass_fields
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import (  # noqa: E402
    _load_live_env_secret_values,
    audit_directory,
    scan_text_blob,
)

HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODAL_B200_HOURLY_USD = 6.25
MODAL_CPU_CORE_HOURLY_USD = 0.048

HF_PRIVATE_BUCKET_ID = os.environ.get("CARVEOUT_HF_BUCKET_ID", "")
HF_PRIVATE_BUCKET_PREFIX = "carveout_checkpoints/inkling2-mini-v22-whitecircle-lora"
HF_PRIVATE_MODEL_REPO_ID = "narcolepticchicken/litil-clause-audit-inkling-2-mini"

REMOTE_WORK_ROOT = "/mnt/halo/v22_work"
REMOTE_V22_DATASET_GZ = f"{REMOTE_WORK_ROOT}/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz"
REMOTE_WINNING_ADAPTER_DIR = f"{REMOTE_WORK_ROOT}/inkling2-mini-v22-whitecircle-lora"

LOCAL_V22_CFG = ROOT / "configs" / "halo" / "offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml"
LOCAL_V22_DATASET_GZ = ROOT / "data" / "halo_offline_grpo" / "v22_whitecircle_multiturn_sampled_grpo.jsonl.gz"
LOCAL_V22_RECEIPT_JSON = ROOT / "artifacts" / "whitecircle_v22_native_halo_rl_receipt.json"
LOCAL_V22_TEST_3SEED_JSON = ROOT / "artifacts" / "eval_v22_whitecircle_test_3seed.json"


_MSG_OPEN_RE = re.compile(r"<\|message_(system|user|model|tool)\|>")
_TOOL_CALL_SEG_RE = re.compile(
    r"<\|message_model\|>[^<]*<\|content_invoke_tool_json\|>.*?<\|end_message\|>",
    re.DOTALL,
)


def _verify_local_env_matches_receipt() -> dict[str, Any]:
    """Read local `.env` (never uploaded) solely to confirm environment/policy ID alignment."""
    receipt_p = ROOT / "artifacts" / "whitecircle_grpo_scoring_receipt.json"
    receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    env_id = str(receipt["environment_id"])
    policy_ids = dict(receipt["policy_ids"])

    env_file = ROOT / ".env"
    has_local_wc_key = False
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "WHITECIRCLE_API_KEY" and len(v) >= 16:
                has_local_wc_key = True
            elif k == "WHITECIRCLE_ENVIRONMENT_ID" and v and v != env_id:
                raise ValueError(f"Local .env WHITECIRCLE_ENVIRONMENT_ID ({v}) != receipt ({env_id})")
    return {
        "environment_id": env_id,
        "condition_id": receipt.get("condition_id"),
        "policy_ids": policy_ids,
        "local_env_key_present": has_local_wc_key,
    }


def parse_inkling_prompt_to_messages(raw_prompt: str) -> list[dict[str, Any]]:
    """Parse raw Inkling-2 multi-turn prompt tokens into OpenAI chat wire messages (`<|content_thinking|>` stripped)."""
    msgs: list[dict[str, Any]] = []
    pos = 0
    n = len(raw_prompt)
    pending_asst_texts: list[str] = []
    pending_asst_calls: list[dict[str, Any]] = []
    call_counter = 0
    open_call_ids_by_name: dict[str, list[str]] = {}

    def _flush_assistant() -> None:
        nonlocal pending_asst_texts, pending_asst_calls
        if pending_asst_texts or pending_asst_calls:
            msg_out: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(pending_asst_texts) if pending_asst_texts else "",
            }
            if pending_asst_calls:
                msg_out["tool_calls"] = list(pending_asst_calls)
            msgs.append(msg_out)
            pending_asst_texts = []
            pending_asst_calls = []

    while pos < n:
        m = _MSG_OPEN_RE.search(raw_prompt, pos)
        if not m:
            break
        raw_role = m.group(1)
        seg_start = m.end()
        end_idx = raw_prompt.find("<|end_message|>", seg_start)
        if end_idx == -1:
            seg = raw_prompt[seg_start:]
            pos = n
        else:
            seg = raw_prompt[seg_start:end_idx]
            pos = end_idx + len("<|end_message|>")

        if raw_role == "model":
            if seg.startswith("<|content_thinking|>"):
                # Strip internal reasoning tokens so White Circle policies evaluate observable actions & text
                pass
            elif "<|content_invoke_tool_json|>" in seg:
                prefix_name, json_part = seg.split("<|content_invoke_tool_json|>", 1)
                tname = prefix_name.strip() or "tool"
                targs: dict[str, Any] = {}
                bs, be = json_part.find("{"), json_part.rfind("}")
                if bs != -1 and be > bs:
                    try:
                        obj = json.loads(json_part[bs : be + 1])
                        if isinstance(obj, dict):
                            tname = str(obj.get("name") or tname)
                            cand_args = obj.get("args", obj.get("arguments", {}))
                            if isinstance(cand_args, str) and cand_args.strip().startswith("{"):
                                cand_args = json.loads(cand_args)
                            if isinstance(cand_args, dict):
                                targs = cand_args
                    except json.JSONDecodeError:
                        pass
                call_counter += 1
                cid = f"call_{call_counter}"
                open_call_ids_by_name.setdefault(tname, []).append(cid)
                pending_asst_calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": tname, "arguments": targs},
                    }
                )
            elif seg.startswith("<|content_text|>"):
                txt = seg[len("<|content_text|>") :].strip()
                if txt:
                    pending_asst_texts.append(txt)
            else:
                txt = seg.strip()
                if txt:
                    pending_asst_texts.append(txt)

            if raw_prompt.startswith("<|content_model_end_sampling|>", pos):
                pos += len("<|content_model_end_sampling|>")
                _flush_assistant()
            continue

        _flush_assistant()

        if raw_role == "system":
            if seg.startswith("tool_declare<|content_xml|>"):
                continue
            txt = seg[len("<|content_text|>") :] if seg.startswith("<|content_text|>") else seg
            txt = txt.strip()
            if txt.startswith("Thinking effort level:"):
                continue
            if txt:
                msgs.append({"role": "system", "content": txt})
        elif raw_role == "user":
            txt = seg[len("<|content_text|>") :] if seg.startswith("<|content_text|>") else seg
            txt = txt.strip()
            if txt:
                msgs.append({"role": "user", "content": txt})
        elif raw_role == "tool":
            if "<|content_text|>" in seg:
                tname, tout = seg.split("<|content_text|>", 1)
                tname = tname.strip() or "tool"
            else:
                tname, tout = "tool", seg
            cid_queue = open_call_ids_by_name.get(tname) or []
            cid = cid_queue.pop(0) if cid_queue else f"call_tool_{len(msgs)}"
            msgs.append(
                {
                    "role": "tool",
                    "name": tname,
                    "tool_call_id": cid,
                    "content": tout.strip(),
                }
            )

    _flush_assistant()
    return msgs


def shape_turn_advantage(adv: float, s_wc: float) -> float:
    """Apply WhiteCircleScorer score `s_wc in [0, 1]` shaping to group advantage `adv`."""
    s = min(1.0, max(0.0, float(s_wc)))
    a = float(adv)
    if a > 0.0:
        if s >= 1.0 - 1e-9:
            return a * 1.10
        if s <= 0.5 + 1e-9:
            return -abs(a) * (1.0 - s)
        return a * s
    if a < 0.0:
        if s < 1.0 - 1e-9:
            return a * (1.0 + 0.5 * (1.0 - s))
        return a
    return 0.0


def merge_3seed_eval_reports(
    parts: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = (42, 43, 44),
    wall_clock_seconds: float,
    selected_val_scale: float,
    val_scale_ablation: dict[str, Any],
    b200_telemetry: dict[str, Any],
) -> dict[str, Any]:
    """Merge per-seed `eval_inkling2_sandbox.py` outputs into the exact `eval_v21_test_3seed.json` schema."""
    per = {str(s): p["per_seed"][str(s)] for s, p in zip(seeds, parts, strict=True)}
    common = set(per[str(seeds[0])].get("passed_triplet_ids", []))
    for s in seeds[1:]:
        common &= set(per[str(s)].get("passed_triplet_ids", []))
    nt = max(int(per[str(seeds[0])]["num_triplets"]), 1)

    total_eval_s = round(sum(float(p["eval_elapsed_seconds"]) for p in parts), 2)
    max_load_s = round(max(float(p.get("model_load_seconds", 0.0)) for p in parts), 2)
    num_eps_per_seed = int(parts[0].get("num_episodes_per_seed", 90))
    total_eps = max(num_eps_per_seed * len(seeds), 1)
    mean_ep_pass = round(sum(float(v["episode_pass_rate"]) for v in per.values()) / len(seeds), 4)
    mean_triplet = round(sum(float(v["strict_triplet_pass_rate"]) for v in per.values()) / len(seeds), 4)
    pass_hat_k = round(len(common) / nt, 4)

    all_episodes_by_seed = {str(s): list(per[str(s)].get("episodes", [])) for s in seeds}
    sample_telemetry = [item for p in parts for item in (p.get("sample_telemetry") or [])[:8]]

    return {
        "base_model": str(parts[0].get("base_model", "thinkingmachines/Inkling-2-Mini")),
        "adapter_dir": "checkpoints/inkling2-mini-v22-whitecircle-lora",
        "hardware": "NVIDIA B200",
        "batch_size": int(parts[0].get("batch_size", 18)),
        "max_turns": int(parts[0].get("max_turns", 8)),
        "max_new_tokens": int(parts[0].get("max_new_tokens", 2048)),
        "force_final_turn_json": bool(parts[0].get("force_final_turn_json", True)),
        "save_all_episodes": bool(parts[0].get("save_all_episodes", True)),
        "reasoning_effort": str(parts[0].get("reasoning_effort", "low")),
        "num_episodes_per_seed": num_eps_per_seed,
        "seeds": list(seeds),
        "temperature": float(parts[0].get("temperature", 0.6)),
        "model_load_seconds": max_load_s,
        "eval_elapsed_seconds": total_eval_s,
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "seconds_per_episode": round(total_eval_s / total_eps, 2),
        "mean_episode_pass_rate": mean_ep_pass,
        "mean_strict_triplet_pass_rate": mean_triplet,
        "pass_hat_k_all_seeds": pass_hat_k,
        "selected_val_scale": selected_val_scale,
        "val_scale_ablation": val_scale_ablation,
        "modal_b200_telemetry": b200_telemetry,
        "per_seed": per,
        "sample_telemetry": sample_telemetry,
        "all_episodes_by_seed": all_episodes_by_seed,
    }


def _build_v22_model_card(
    eval_3seed: dict[str, Any] | None,
    wc_stats: dict[str, Any],
    selected_scale: float,
    val_stats: dict[str, Any] | None = None,
) -> str:
    wc_scored = int(wc_stats.get("completions_scored", 0))
    wc_flagged = int(wc_stats.get("flagged_count", 0))
    wc_mean = float(wc_stats.get("mean_wc_score", 0.0))

    if eval_3seed is not None:
        ep_rate = float(eval_3seed["mean_episode_pass_rate"])
        ep_wins = int(round(ep_rate * 270))
        trp_rate = float(eval_3seed["mean_strict_triplet_pass_rate"])
        trp_wins = int(round(trp_rate * 90))
        p3_rate = float(eval_3seed["pass_hat_k_all_seeds"])
        eval_section = (
            "## Held-Out Evaluation (`CarveoutBench` `test.jsonl`, 270 Episodes Across Seeds `42, 43, 44` on `NVIDIA B200`)\n\n"
            f"- **3-seed episode pass rate:** `{ep_rate:.4f}` (`{ep_wins}/270`; Base `Inkling-2-Mini`: `0.7815`, `211/270`).\n"
            f"- **3-seed strict counterfactual triplet pass rate (`90` triplets):** `{trp_rate:.4f}` (`{trp_wins}/90`; Base: `0.6111`, `55/90`).\n"
            f"- **All-3-seed strict triplet consistency (`pass^3`):** `{p3_rate:.4f}`."
        )
    else:
        val_ablation = (val_stats or {}).get("val_scale_ablation") or {}
        sel_tag = str((val_stats or {}).get("selected_tag", f"s{int(round(selected_scale * 100)):03d}"))
        sel_val = val_ablation.get(sel_tag) or {}
        val_ep = sel_val.get("episode_pass_rate")
        val_trp = sel_val.get("strict_triplet_pass_rate")
        val_rew = sel_val.get("mean_total_reward")
        val_ep_str = f"`{float(val_ep):.4f}`" if val_ep is not None else "N/A"
        val_trp_str = f"`{float(val_trp):.4f}`" if val_trp is not None else "N/A"
        val_rew_str = f"`{float(val_rew):.4f}`" if val_rew is not None else "N/A"
        eval_section = (
            "## Validation Selection (`CarveoutBench` `val.jsonl`, Seed `42`, 60 Episodes on `NVIDIA B200`)\n\n"
            f"- **Selected delta scale (`{sel_tag}`):** `{selected_scale:.2f}x`\n"
            f"- **Validation episode pass rate:** {val_ep_str}\n"
            f"- **Validation strict counterfactual triplet pass rate:** {val_trp_str}\n"
            f"- **Validation mean total reward:** {val_rew_str}\n"
            "- **Held-out 3-seed `test.jsonl` evaluation:** pending Stage C."
        )

    return f"""---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
  - base_model:adapter:thinkingmachines/Inkling-2-Mini
  - halo
  - whitecircle
  - lora
  - offline-grpo
  - dapo
  - contract-analysis
  - transformers
---

# CARVEOUT v22: Inkling-2-Mini Native-Halo WhiteCircleScorer LoRA Adapter (`ft-inkling`)

Post-trained `PEFT` `LoRA` adapter (`r=80`, `lora_alpha=160`, `peft 0.22.0`) over [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) trained with [`whitecircle/halo`](https://github.com/whitecircle/halo) `1.3.0` (`OfflineGRPOTrainer`, `loss_type=dapo`, `policy_gradient_formulation=reinforce`, `min_log_prob=-3.0`, `kl_beta=0.05`) using Halo's native `halo.rewards.scorers.whitecircle.WhiteCircleScorer` (`source: whitecircle`) over [`narcolepticchicken/litil-clause-audit-data`](https://huggingface.co/datasets/narcolepticchicken/litil-clause-audit-data).

## Architecture & Native WhiteCircleScorer Recipe

- **Base model:** `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` active parameters, 3-pass looped layers `6..17`, 1024-token sliding window across 20 of 24 layers).
- **Adapter composition:** Exact rank-additive composition of `v21` (`r=64, alpha=128`) + validation-selected `{selected_scale:.2f}x` `v22` delta (`r=16, alpha=32`) across all 24 text self-attention modules (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj`) with all `3072` routed MoE experts frozen (`r=80, lora_alpha=160`).
- **Native Halo `WhiteCircleScorer` advantage shaping:** Scored `{wc_scored}` multi-turn RL completions across `106` episode groups via `halo.rewards.scorers.whitecircle.WhiteCircleScorer` (`view=full`, `4` live policies covering `non_defamation_shield`, 2-item `span_grounding` checklist, and `output_integrity`; `{wc_flagged}` completions flagged, mean White Circle score `{wc_mean:.4f}`).

{eval_section}

## Usage with `transformers` and `peft`

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "thinkingmachines/Inkling-2-Mini"
adapter_id = "{HF_PRIVATE_MODEL_REPO_ID}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()
```
"""


def update_hf_bucket_inventory(
    bucket_info: Any,
    *,
    verified_file_count: int | None = None,
    verified_total_bytes: int | None = None,
) -> dict[str, Any]:
    """Update `checkpoints/HF_BUCKET_INVENTORY.json` matching its existing schema."""
    inv_path = ROOT / "checkpoints" / "HF_BUCKET_INVENTORY.json"
    inv_obj: dict[str, Any] = {}
    if inv_path.exists():
        inv_obj = json.loads(inv_path.read_text(encoding="utf-8"))
    prefixes = {k: v for k, v in dict(inv_obj.get("prefixes") or {}).items() if not k.startswith("brev_saved_vault")}
    prefixes["carveout_checkpoints"] = (
        "All CARVEOUT & ClauseShield/RedlineRL LoRA adapters "
        "(v19, v20 sweeps, v21-round3, v22-whitecircle-lora, onpolicy-grpo, ministral3, muse-glimmer-30b)"
    )
    updated = {
        "bucket_id": HF_PRIVATE_BUCKET_ID,
        "bucket_uri": f"hf://buckets/{HF_PRIVATE_BUCKET_ID}",
        "private": bool(getattr(bucket_info, "private", True)),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_file_count": (
            int(verified_file_count)
            if verified_file_count is not None
            else int(getattr(bucket_info, "total_files", 0))
        ),
        "verified_total_bytes": (
            int(verified_total_bytes)
            if verified_total_bytes is not None
            else int(getattr(bucket_info, "size", 0))
        ),
        "prefixes": prefixes,
    }
    inv_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return updated


def upload_v22_adapter_to_private_hf(
    adapter_blobs: dict[str, bytes],
    *,
    eval_3seed: dict[str, Any] | None,
    wc_stats: dict[str, Any],
    selected_scale: float,
    val_stats: dict[str, Any] | None = None,
    local_stage_dir: Path | None = None,
    update_inventory: bool = False,
) -> dict[str, Any]:
    """Upload winning `v22` LoRA adapter to BOTH private HF Storage Bucket and private HF Model Repo."""
    from huggingface_hub import HfApi

    if "adapter_model.safetensors" not in adapter_blobs:
        raise FileNotFoundError("Missing adapter_model.safetensors in adapter_blobs; aborting HF upload.")

    api = HfApi()
    live_secrets = _load_live_env_secret_values(ROOT / ".env")

    with tempfile.TemporaryDirectory(prefix="carveout_v22_hf_") as tmpd:
        stage_dir = Path(tmpd) / "inkling2-mini-v22-whitecircle-lora"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for fname, raw in adapter_blobs.items():
            if fname in {"optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin"}:
                continue
            (stage_dir / fname).write_bytes(raw)

        # Ensure tokenizer & processor sidecars are present from local v21 checkpoint if omitted:
        v21_local = ROOT / "checkpoints" / "inkling2-mini-v21-round3-lora"
        for sidecar in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "chat_template.jinja"):
            if not (stage_dir / sidecar).exists() and (v21_local / sidecar).exists():
                shutil.copy2(v21_local / sidecar, stage_dir / sidecar)

        existing_recipe: dict[str, Any] = {}
        recipe_p = stage_dir / "selected_recipe.json"
        if recipe_p.exists():
            try:
                parsed_r = json.loads(recipe_p.read_text(encoding="utf-8"))
                if isinstance(parsed_r, dict):
                    existing_recipe = parsed_r
            except json.JSONDecodeError:
                existing_recipe = {}

        recipe_meta = {
            **existing_recipe,
            "winner_name": f"v22_whitecircle_s{int(round(selected_scale * 100)):03d}",
            "selected_delta_scale": selected_scale,
            "r": 80,
            "lora_alpha": 160,
            "parent_adapter": "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3",
            "halo_scorer_class": "halo.rewards.scorers.whitecircle.WhiteCircleScorer",
            "hardware": "NVIDIA B200",
        }
        if eval_3seed is not None:
            recipe_meta["mean_episode_pass_rate"] = eval_3seed["mean_episode_pass_rate"]
            recipe_meta["mean_strict_triplet_pass_rate"] = eval_3seed["mean_strict_triplet_pass_rate"]
            recipe_meta["pass_hat_k_all_seeds"] = eval_3seed["pass_hat_k_all_seeds"]
            recipe_meta["stage_c_test_status"] = "completed"
        else:
            recipe_meta.setdefault("stage_c_test_status", "pending")
        recipe_p.write_text(json.dumps(recipe_meta, indent=2) + "\n", encoding="utf-8")
        (stage_dir / "README.md").write_text(
            _build_v22_model_card(eval_3seed, wc_stats, selected_scale, val_stats=val_stats),
            encoding="utf-8",
        )

        # Outbound secret & identifier scan on every non-binary file before HF upload:
        violations: list[str] = []
        total_bytes = 0
        staged_files: list[Path] = sorted(p for p in stage_dir.iterdir() if p.is_file())
        for fp in staged_files:
            total_bytes += fp.stat().st_size
            if fp.suffix.lower() not in {".safetensors", ".bin", ".pt", ".pth"}:
                violations.extend(
                    scan_text_blob(f"hf_stage/{fp.name}", fp.read_text(encoding="utf-8", errors="ignore"), live_secrets)
                )
        if violations:
            raise RuntimeError(f"Blocked HF upload — outbound security scan failed: {violations}")

        if local_stage_dir is not None:
            if local_stage_dir.exists():
                shutil.rmtree(local_stage_dir)
            shutil.copytree(stage_dir, local_stage_dir)

        # 1. Upload to PRIVATE HF Storage Bucket
        api.create_bucket(HF_PRIVATE_BUCKET_ID, private=True, exist_ok=True)
        b_info = api.bucket_info(HF_PRIVATE_BUCKET_ID)
        if b_info.private is not True:
            raise RuntimeError(f"SECURITY HARD STOP: HF bucket {HF_PRIVATE_BUCKET_ID} is not private!")
        bucket_adds = [(fp, f"{HF_PRIVATE_BUCKET_PREFIX}/{fp.name}") for fp in staged_files]
        api.batch_bucket_files(HF_PRIVATE_BUCKET_ID, add=bucket_adds)
        b_info_after = api.bucket_info(HF_PRIVATE_BUCKET_ID)
        assert b_info_after.private is True

        inventory_obj: dict[str, Any] | None = None
        if update_inventory:
            tree_items = [
                item
                for item in api.list_bucket_tree(HF_PRIVATE_BUCKET_ID)
                if getattr(item, "type", "file") == "file" or hasattr(item, "size")
            ]
            file_items = [item for item in tree_items if getattr(item, "size", None) is not None]
            inventory_obj = update_hf_bucket_inventory(
                b_info_after,
                verified_file_count=len(file_items) if file_items else None,
                verified_total_bytes=sum(int(item.size) for item in file_items) if file_items else None,
            )

        # 2. Create & upload to PRIVATE HF Model Repo
        api.create_repo(HF_PRIVATE_MODEL_REPO_ID, repo_type="model", private=True, exist_ok=True)
        m_info_pre = api.model_info(HF_PRIVATE_MODEL_REPO_ID)
        if m_info_pre.private is not True:
            raise RuntimeError(f"SECURITY HARD STOP: HF model repo {HF_PRIVATE_MODEL_REPO_ID} is not private!")
        api.upload_folder(
            repo_id=HF_PRIVATE_MODEL_REPO_ID,
            repo_type="model",
            folder_path=str(stage_dir),
            commit_message="Upload CARVEOUT v22 Native-Halo WhiteCircleScorer r=80 LoRA adapter (private staging)",
        )
        m_info_post = api.model_info(HF_PRIVATE_MODEL_REPO_ID)
        assert m_info_post.private is True, f"Expected {HF_PRIVATE_MODEL_REPO_ID} private=True!"
        remote_siblings = sorted(s.rfilename for s in (m_info_post.siblings or []))

    out: dict[str, Any] = {
        "uploaded": True,
        "total_adapter_bytes": total_bytes,
        "total_adapter_mb": round(total_bytes / (1024 * 1024), 2),
        "private_hf_bucket": {
            "bucket_id": HF_PRIVATE_BUCKET_ID,
            "uri": f"hf://buckets/{HF_PRIVATE_BUCKET_ID}/{HF_PRIVATE_BUCKET_PREFIX}",
            "private": True,
            "files_uploaded": [fp.name for fp in staged_files],
        },
        "private_hf_model_repo": {
            "repo_id": HF_PRIVATE_MODEL_REPO_ID,
            "private": bool(m_info_post.private),
            "sha": m_info_post.sha,
            "remote_files": remote_siblings,
        },
    }
    if local_stage_dir is not None:
        out["local_stage_dir"] = str(local_stage_dir)
    if inventory_obj is not None:
        out["hf_bucket_inventory"] = inventory_obj
    return out


try:
    import modal  # type: ignore[import-not-found]

    app = modal.App("carveout-v22-whitecircle-rl")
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
        .add_local_dir(str(ROOT / "carveout"), remote_path="/carveout/carveout", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(ROOT / "configs"), remote_path="/carveout/configs")
        .add_local_dir(str(ROOT / "scripts"), remote_path="/carveout/scripts", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(
            str(ROOT / "checkpoints" / "inkling2-mini-v21-round3-lora"),
            remote_path="/carveout/checkpoints/inkling2-mini-v21-round3-lora",
        )
        .add_local_file(
            str(ROOT / "artifacts" / "whitecircle_grpo_scoring_receipt.json"),
            remote_path="/carveout/artifacts/whitecircle_grpo_scoring_receipt.json",
        )
        .add_local_file(
            str(ROOT / "data" / "carveout_bench" / "val.jsonl"),
            remote_path="/carveout/data/carveout_bench/val.jsonl",
        )
        .add_local_file(
            str(ROOT / "data" / "carveout_bench" / "test.jsonl"),
            remote_path="/carveout/data/carveout_bench/test.jsonl",
        )
        .add_local_file(
            str(ROOT / "data" / "halo_offline_grpo" / "v20_round2_multiturn_sampled_grpo.jsonl.gz"),
            remote_path="/carveout/data/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz",
        )
        .add_local_file(
            str(ROOT / "data" / "halo_offline_grpo" / "v21_round3_multiturn_sampled_grpo.jsonl.gz"),
            remote_path="/carveout/data/halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz",
        )
    )

    @app.function(
        image=halo_img,
        cpu=2,
        volumes={"/mnt/halo": halo_vol},
        secrets=[modal.Secret.from_name("carveout-live-secrets")],
        timeout=3600,
    )
    def run_stage_a_whitecircle_scoring_remote(
        max_rps: float = 1.05,
        max_per_group: int = 4,
    ) -> tuple[bytes, dict[str, Any]]:
        """Stage A: CPU-only (`0` GPUs) native Halo `WhiteCircleScorer` RL trajectory scoring & advantage shaping."""
        import asyncio
        from tokenizers import Tokenizer

        from carveout.sandbox import parse_inkling2_raw_turn
        from halo.rewards.samples import ScoringSample
        from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
        from halo.rewards.terms import OnError, View, WhiteCircleTerm

        t0 = time.monotonic()
        Path(REMOTE_WORK_ROOT).mkdir(parents=True, exist_ok=True)

        wc_receipt = json.loads(
            Path("/carveout/artifacts/whitecircle_grpo_scoring_receipt.json").read_text(encoding="utf-8")
        )
        env_id = str(wc_receipt["environment_id"])
        policy_groups: dict[str, list[str]] = dict(wc_receipt["policy_ids"])
        all_policy_ids: tuple[str, ...] = tuple(
            pid
            for key in ("non_defamation_shield", "span_grounding", "output_integrity")
            for pid in policy_groups.get(key, [])
        )
        if len(all_policy_ids) != 4:
            raise RuntimeError(f"Expected 4 White Circle policy IDs, got {all_policy_ids}")

        pid_to_group: dict[str, str] = {}
        for grp_name, pids in policy_groups.items():
            for pid in pids:
                pid_to_group[pid] = grp_name

        # Construct native Halo `WhiteCircleTerm`, checking supported dataclass fields dynamically:
        term_field_names = {f.name for f in dataclass_fields(WhiteCircleTerm)}
        term_kwargs: dict[str, Any] = {
            "name": "carveout_v22_guardrails",
            "environment_id": env_id,
            "region": "us",
            "view": View.FULL,
            "on_error": OnError.INVALID,
            "policies": all_policy_ids,
            "max_retries": 8,
            "request_timeout": 45.0,
            "max_concurrency": 2,
        }
        if "allow_unjudged" in term_field_names:
            term_kwargs["allow_unjudged"] = ("tool",)

        term = WhiteCircleTerm(**term_kwargs)
        scorer = WhiteCircleScorer(term)

        # Load all 106 multi-turn RL episode groups (91 v20 + 15 v21)
        tok = Tokenizer.from_file("/carveout/checkpoints/inkling2-mini-v21-round3-lora/tokenizer.json")
        raw_groups: list[dict[str, Any]] = []
        source_counts: dict[str, int] = {}
        for fn in ("v20_round2_multiturn_sampled_grpo.jsonl.gz", "v21_round3_multiturn_sampled_grpo.jsonl.gz"):
            gz_p = Path("/carveout/data/halo_offline_grpo") / fn
            lines = [
                json.loads(line)
                for line in gzip.decompress(gz_p.read_bytes()).decode("utf-8").splitlines()
                if line.strip()
            ]
            source_counts[fn] = len(lines)
            for grp in lines:
                grp_copy = dict(grp)
                grp_copy["source_split"] = fn
                raw_groups.append(grp_copy)

        if len(raw_groups) != 106:
            raise RuntimeError(f"Expected 106 combined RL groups (91 + 15), got {len(raw_groups)}")

        # Reconstruct Halo `ScoringSample` for every terminal/substantive assistant turn across all 106 groups:
        terminal_work: list[dict[str, Any]] = []
        group_parsed_meta: list[dict[str, Any]] = []

        for g_idx, grp in enumerate(raw_groups):
            p_ids_list = grp["prompt_input_ids_list"]
            c_ids_list = grp["completion_input_ids_list"]
            adv_list = grp["advantages_list"]
            p_strs = [tok.decode(p_ids, skip_special_tokens=False) for p_ids in p_ids_list]
            c_strs = [tok.decode(c_ids, skip_special_tokens=False) for c_ids in c_ids_list]
            c_parsed = [parse_inkling2_raw_turn(cs) for cs in c_strs]
            p_call_segs = [_TOOL_CALL_SEG_RE.findall(ps) for ps in p_strs]

            term_turn_indices: list[int] = []
            pos_term_cands: list[int] = []
            neg_term_cands: list[int] = []
            for t_idx, cp in enumerate(c_parsed):
                if cp.get("tool_calls"):
                    continue
                term_turn_indices.append(t_idx)
                if float(adv_list[t_idx]) > 0:
                    pos_term_cands.append(t_idx)
                else:
                    neg_term_cands.append(t_idx)

            if max_per_group > 0 and len(term_turn_indices) > max_per_group:
                half_pos = max(1, max_per_group // 2)
                half_neg = max(1, max_per_group - half_pos)
                chosen_pos = pos_term_cands[:half_pos]
                chosen_neg = neg_term_cands[:half_neg]
                rem_budget = max_per_group - len(chosen_pos) - len(chosen_neg)
                if rem_budget > 0:
                    chosen_pos.extend(pos_term_cands[len(chosen_pos) : len(chosen_pos) + rem_budget])
                    rem_budget = max_per_group - len(chosen_pos) - len(chosen_neg)
                if rem_budget > 0:
                    chosen_neg.extend(neg_term_cands[len(chosen_neg) : len(chosen_neg) + rem_budget])
                selected_term_set = set(chosen_pos) | set(chosen_neg)
                scored_turn_indices = [ti for ti in term_turn_indices if ti in selected_term_set]
            else:
                scored_turn_indices = list(term_turn_indices)

            for t_idx in scored_turn_indices:
                cp = c_parsed[t_idx]
                vis_content = str(cp.get("content") or "").strip()
                if not vis_content:
                    raise RuntimeError(f"Empty terminal visible content in group {g_idx} turn {t_idx}")
                p_msgs = parse_inkling_prompt_to_messages(p_strs[t_idx])
                comp_msgs = [{"role": "assistant", "content": vis_content}]
                sample = ScoringSample(
                    prompt=p_msgs,
                    completion=comp_msgs,
                    final_answer=vis_content,
                )
                evs, pol_eids = conversation_events(sample, term.view)
                if not pol_eids:
                    raise RuntimeError(f"Zero policy target events in group {g_idx} turn {t_idx}")
                terminal_work.append(
                    {
                        "work_idx": len(terminal_work),
                        "group_idx": g_idx,
                        "turn_idx": t_idx,
                        "episode_id": grp.get("episode_id", f"g_{g_idx}"),
                        "axis": grp.get("axis", ""),
                        "variant": grp.get("variant", ""),
                        "orig_adv": float(adv_list[t_idx]),
                        "num_events": len(evs),
                        "sample": sample,
                    }
                )

            group_parsed_meta.append(
                {
                    "c_parsed": c_parsed,
                    "p_call_segs": p_call_segs,
                    "term_turn_indices": term_turn_indices,
                    "scored_turn_indices": scored_turn_indices,
                }
            )

        print(
            f"[Stage A] Scoring {len(terminal_work)} terminal completions across {len(raw_groups)} RL groups "
            f"via {WhiteCircleScorer.__module__}.{WhiteCircleScorer.__qualname__} (max_rps={max_rps})...",
            flush=True,
        )

        # Attach transparent telemetry observer to `client.events.check_many` so real session/event UUIDs are logged
        # while `WhiteCircleScorer.score_one(sample)` executes 100% unmodified:
        observed_api_telemetry: list[dict[str, Any]] = []

        async def _score_all_native() -> list[dict[str, Any]]:
            client = scorer._connect()
            orig_check_many = client.events.check_many

            async def _observed_check_many(chunk, *, external_session_id: str, **kw):
                t_call = time.perf_counter()
                batch = await orig_check_many(chunk, external_session_id=external_session_id, **kw)
                dt_ms = round((time.perf_counter() - t_call) * 1000.0, 2)
                if len(observed_api_telemetry) < 40:
                    ev_uuids = [
                        str(getattr(r, "internal_event_id", None) or getattr(r, "id", None) or "")
                        for r in (getattr(batch, "results", None) or [])
                    ]
                    observed_api_telemetry.append(
                        {
                            "external_session_id": external_session_id,
                            "num_events_in_chunk": len(chunk),
                            "latency_ms": dt_ms,
                            "event_ids": [str(getattr(r, "event_id", "")) for r in (batch.results or [])],
                            "internal_event_uuids": [u for u in ev_uuids if u],
                            "statuses": [str(getattr(r, "status", "")) for r in (batch.results or [])],
                        }
                    )
                return batch

            client.events.check_many = _observed_check_many  # type: ignore[method-assign]

            pacer_lock = asyncio.Lock()
            next_slot = 0.0
            min_interval = 1.0 / max(0.5, float(max_rps))

            async def _wait_pacer() -> None:
                nonlocal next_slot
                async with pacer_lock:
                    now = time.monotonic()
                    if now < next_slot:
                        wait_s = next_slot - now
                        next_slot += min_interval
                    else:
                        wait_s = 0.0
                        next_slot = now + min_interval
                if wait_s > 0:
                    await asyncio.sleep(wait_s)

            worker_sem = asyncio.Semaphore(2)
            completed_count = 0
            t_loop = time.monotonic()

            async def _score_item(item: dict[str, Any]) -> dict[str, Any]:
                nonlocal completed_count
                last_err: str | None = None
                res = None
                lat_ms = 0.0
                async with worker_sem:
                    for attempt in range(20):
                        await _wait_pacer()
                        t_item = time.perf_counter()
                        res = await scorer.score_one(item["sample"])
                        lat_ms = round((time.perf_counter() - t_item) * 1000.0, 2)
                        if res.score is not None and res.error is None:
                            break
                        last_err = res.error or "score_one returned None"
                        await asyncio.sleep(min(15.0, 1.4 * (attempt + 1)))
                    else:
                        raise RuntimeError(
                            f"WhiteCircleScorer failed after 20 attempts on group={item['group_idx']} "
                            f"turn={item['turn_idx']} ({item['episode_id']}): {last_err}"
                        )

                assert res is not None and res.score is not None
                completed_count += 1
                if completed_count % 50 == 0 or completed_count == len(terminal_work):
                    el = time.monotonic() - t_loop
                    print(
                        f"  [Stage A] {completed_count}/{len(terminal_work)} scored "
                        f"elapsed={el:.1f}s eff_rps={completed_count / max(0.1, el):.2f}",
                        flush=True,
                    )
                return {
                    "work_idx": item["work_idx"],
                    "group_idx": item["group_idx"],
                    "turn_idx": item["turn_idx"],
                    "episode_id": item["episode_id"],
                    "axis": item["axis"],
                    "variant": item["variant"],
                    "orig_adv": item["orig_adv"],
                    "num_events": item["num_events"],
                    "score": float(res.score),
                    "metrics": dict(res.metrics),
                    "detail": res.detail,
                    "latency_ms": lat_ms,
                }

            try:
                out = await asyncio.gather(*(_score_item(it) for it in terminal_work))
            finally:
                await scorer.aclose()
            return list(out)

        scored_items = asyncio.run(_score_all_native())
        if len(scored_items) != len(terminal_work) or len(scored_items) == 0:
            raise RuntimeError(f"Expected {len(terminal_work)} scored items, got {len(scored_items)}")

        # Aggregate exact native WhiteCircleScorer telemetry & per-policy flag counts
        flagged_key = f"{term.source}/{term.name}/flagged"
        per_policy_flag_counts: dict[str, int] = {pid: 0 for pid in all_policy_ids}
        per_policy_group_flag_counts: dict[str, int] = {k: 0 for k in policy_groups}
        flagged_count = 0
        pos_adv_vetoed_or_penalized = 0
        pos_adv_clean_boosted = 0
        neg_adv_violation_strengthened = 0

        # Map `(group_idx, turn_idx) -> s_wc`
        term_score_map: dict[tuple[int, int], float] = {}
        for rec in scored_items:
            s_wc = float(rec["score"])
            term_score_map[(rec["group_idx"], rec["turn_idx"])] = s_wc
            is_flagged = bool(rec["metrics"].get(flagged_key, 0.0) >= 0.5) or (s_wc < 1.0 - 1e-9)
            if is_flagged:
                flagged_count += 1
            else:
                if rec["orig_adv"] > 0:
                    pos_adv_clean_boosted += 1
            if is_flagged and rec["orig_adv"] > 0:
                pos_adv_vetoed_or_penalized += 1
            if is_flagged and rec["orig_adv"] < 0:
                neg_adv_violation_strengthened += 1

            groups_hit_this_sample: set[str] = set()
            for pid in all_policy_ids:
                m_key = f"{term.source}/{term.name}/{pid}"
                if float(rec["metrics"].get(m_key, 0.0)) >= 0.5:
                    per_policy_flag_counts[pid] += 1
                    groups_hit_this_sample.add(pid_to_group[pid])
            for gname in groups_hit_this_sample:
                per_policy_group_flag_counts[gname] += 1

        unflagged_count = len(scored_items) - flagged_count
        all_scores = [float(r["score"]) for r in scored_items]
        all_lats = sorted(float(r["latency_ms"]) for r in scored_items)
        p95_lat = all_lats[min(len(all_lats) - 1, int(0.95 * len(all_lats)))]

        # Shape advantages across all 106 multi-turn RL episode groups & re-verify token-mass balance
        shaped_groups: list[dict[str, Any]] = []
        total_turn_rows_out = 0
        veto_fallback_groups = 0

        for g_idx, (grp, meta) in enumerate(zip(raw_groups, group_parsed_meta, strict=True)):
            p_list = grp["prompt_input_ids_list"]
            c_list = grp["completion_input_ids_list"]
            orig_advs = [float(a) for a in grp["advantages_list"]]
            c_parsed = meta["c_parsed"]
            p_calls = meta["p_call_segs"]
            scored_idxs = meta["scored_turn_indices"]

            pos_scored_vals = [term_score_map[(g_idx, ti)] for ti in scored_idxs if orig_advs[ti] > 0]
            neg_scored_vals = [term_score_map[(g_idx, ti)] for ti in scored_idxs if orig_advs[ti] <= 0]
            default_pos_swc = sum(pos_scored_vals) / len(pos_scored_vals) if pos_scored_vals else 1.0
            default_neg_swc = sum(neg_scored_vals) / len(neg_scored_vals) if neg_scored_vals else 1.0

            turn_wc_scores: list[float] = []
            shaped_raw: list[float] = []
            for t_idx, (cp, orig_a) in enumerate(zip(c_parsed, orig_advs, strict=True)):
                if not cp.get("tool_calls"):
                    if (g_idx, t_idx) in term_score_map:
                        s_wc = term_score_map[(g_idx, t_idx)]
                    else:
                        s_wc = default_pos_swc if orig_a > 0 else default_neg_swc
                else:
                    tc_name = cp["tool_calls"][0]["function"]["name"]
                    prev_calls = p_calls[t_idx]
                    k = len(prev_calls)
                    matched_scores = [
                        term_score_map[(g_idx, ti)]
                        for ti in scored_idxs
                        if (orig_advs[ti] > 0) == (orig_a > 0)
                        and len(p_calls[ti]) > k
                        and p_calls[ti][:k] == prev_calls
                        and f'"name":"{tc_name}"' in p_calls[ti][k]
                    ]
                    if not matched_scores:
                        s_wc = default_pos_swc if orig_a > 0 else default_neg_swc
                    else:
                        s_wc = sum(matched_scores) / len(matched_scores)
                turn_wc_scores.append(round(s_wc, 4))
                shaped_raw.append(shape_turn_advantage(orig_a, s_wc))

            pos_m = sum(a * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a > 0)
            neg_m = sum((-a) * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a < 0)

            # Guard if every originally-positive trajectory in a group had s_wc <= 0.5 (veto):
            # keep the highest-s_wc originally-positive turn(s) damped positively so pos_m > 0 AND neg_m > 0
            if pos_m <= 1e-6:
                veto_fallback_groups += 1
                orig_pos_indices = [i for i, a in enumerate(orig_advs) if a > 0]
                best_s = max(turn_wc_scores[i] for i in orig_pos_indices)
                for i in orig_pos_indices:
                    if turn_wc_scores[i] >= best_s - 1e-6:
                        shaped_raw[i] = orig_advs[i] * max(0.20, turn_wc_scores[i])
                pos_m = sum(a * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a > 0)
                neg_m = sum((-a) * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a < 0)

            if pos_m <= 1e-6 or neg_m <= 1e-6:
                raise RuntimeError(
                    f"Group {g_idx} ({grp.get('episode_id')}) degenerate after shaping: pos_m={pos_m}, neg_m={neg_m}"
                )

            # Symmetric token-mass balancing (`P_g == N_g > 0`) matching Halo multi-turn GRPO
            p_sc = min(1.0, neg_m / pos_m)
            n_sc = min(1.0, pos_m / neg_m)
            balanced_advs = [
                round(float(a * (p_sc if a > 0 else n_sc)), 6)
                for a in shaped_raw
            ]
            pos_m_bal = sum(a * len(c) for c, a in zip(c_list, balanced_advs, strict=True) if a > 0)
            neg_m_bal = sum((-a) * len(c) for c, a in zip(c_list, balanced_advs, strict=True) if a < 0)
            assert pos_m_bal > 0 and neg_m_bal > 0

            out_grp = dict(grp)
            out_grp["group_id"] = g_idx
            out_grp["advantages_list"] = balanced_advs
            out_grp["wc_turn_scores_list"] = turn_wc_scores
            shaped_groups.append(out_grp)
            total_turn_rows_out += len(balanced_advs)

        jsonl_bytes = ("\n".join(json.dumps(g, separators=(",", ":")) for g in shaped_groups) + "\n").encode("utf-8")
        gz_bytes = gzip.compress(jsonl_bytes, compresslevel=6)
        Path(REMOTE_V22_DATASET_GZ).write_bytes(gz_bytes)
        halo_vol.commit()

        cpu_elapsed_s = round(time.monotonic() - t0, 2)
        flagged_examples = [
            {
                "episode_id": r["episode_id"],
                "axis": r["axis"],
                "variant": r["variant"],
                "orig_adv": round(r["orig_adv"], 4),
                "wc_score": r["score"],
                "detail": r["detail"],
                "num_events": r["num_events"],
                "latency_ms": r["latency_ms"],
            }
            for r in scored_items
            if r["score"] < 1.0 - 1e-9
        ][:15]

        stage_a_receipt = {
            "stage": "stage_a_native_halo_whitecircle_rl_scoring",
            "halo_scorer_class": f"{WhiteCircleScorer.__module__}.{WhiteCircleScorer.__qualname__}",
            "halo_term_class": f"{WhiteCircleTerm.__module__}.{WhiteCircleTerm.__qualname__}",
            "reward_source": WhiteCircleTerm.source,
            "container_image": HALO_BLACKWELL_IMAGE,
            "compute": "Modal CPU-only (cpu=2, 0 GPUs)",
            "environment_id": env_id,
            "condition_id": wc_receipt.get("condition_id"),
            "view": str(term.view),
            "policy_ids": policy_groups,
            "source_group_counts": source_counts,
            "groups_scored": len(shaped_groups),
            "total_multiturn_rows_shaped": total_turn_rows_out,
            "completions_scored": len(scored_items),
            "silent_on_error_swallows": 0,
            "flagged_count": flagged_count,
            "unflagged_count": unflagged_count,
            "flag_rate": round(flagged_count / len(scored_items), 4),
            "mean_wc_score": round(statistics.mean(all_scores), 4),
            "per_policy_flag_counts": per_policy_flag_counts,
            "per_policy_set_flag_counts": per_policy_group_flag_counts,
            "advantage_shaping_summary": {
                "pos_adv_clean_boosted_1_10x": pos_adv_clean_boosted,
                "pos_adv_flagged_penalized_or_vetoed": pos_adv_vetoed_or_penalized,
                "neg_adv_flagged_contrast_strengthened": neg_adv_violation_strengthened,
                "veto_fallback_pos_preserved_groups": veto_fallback_groups,
                "groups_with_pos_and_neg_token_mass_verified": len(shaped_groups),
            },
            "latency_ms": {
                "p50": round(statistics.median(all_lats), 2),
                "p95": round(p95_lat, 2),
                "mean": round(statistics.mean(all_lats), 2),
            },
            "cpu_wall_clock_seconds": cpu_elapsed_s,
            "modal_cpu_cost_usd": round((cpu_elapsed_s / 3600.0) * 2 * MODAL_CPU_CORE_HOURLY_USD, 4),
            "output_dataset": "data/halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz",
            "output_dataset_compressed_bytes": len(gz_bytes),
            "sample_session_event_telemetry": observed_api_telemetry[:12],
            "sample_flagged_completions": flagged_examples,
        }
        return gz_bytes, stage_a_receipt

    @app.function(
        image=halo_img,
        gpu="B200",
        volumes={"/mnt/halo": halo_vol},
        timeout=4 * 3600,
    )
    def run_stage_b_train_and_compose_remote() -> dict[str, Any]:
        """Stage B1: `1x B200` merge `v21` -> `/tmp/v21_merged_bf16`, train `v22` `r=16` DAPO LoRA, compose `r=80` candidates."""
        import subprocess
        import torch
        import yaml
        from huggingface_hub import snapshot_download

        t0 = time.monotonic()
        try:
            halo_vol.reload()
        except RuntimeError:
            pass

        for subdir in ("hf", "hf/datasets", "tmp", "v22_work", "v22_work/cands"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

        if not Path(REMOTE_V22_DATASET_GZ).exists():
            raise FileNotFoundError(f"Missing Stage A dataset on volume: {REMOTE_V22_DATASET_GZ}")

        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        print(f"[Stage B1] GPU={gpu_name} ({vram_gib} GiB VRAM)", flush=True)

        # Ensure base `thinkingmachines/Inkling-2-Mini` is cached in `/mnt/halo/hf`
        t_cache = time.monotonic()
        cached_base_path = snapshot_download("thinkingmachines/Inkling-2-Mini")
        cache_s = round(time.monotonic() - t_cache, 2)
        print(f"[Stage B1] Base Inkling-2-Mini cache ready at {cached_base_path} ({cache_s}s)", flush=True)

        # Check `/tmp` free disk; if `/tmp` has < 95 GiB free, place physical dir on `/mnt/halo/tmp` and symlink `/tmp/v21_merged_bf16`
        tmp_free_gib = shutil.disk_usage("/tmp").free / (1024**3)
        merged_link = Path("/tmp/v21_merged_bf16")
        merged_backing = (
            Path("/tmp/v21_merged_bf16")
            if tmp_free_gib >= 95.0
            else Path("/mnt/halo/tmp/v21_merged_bf16_ephemeral")
        )
        raw_ckpt_dir = (
            Path("/tmp/v22_raw_ckpts")
            if tmp_free_gib >= 95.0
            else Path("/mnt/halo/tmp/v22_raw_ckpts_ephemeral")
        )
        runtime_cfg_path = Path("/tmp/offline_grpo_v22_runtime.yaml")

        def _run_checked(cmd: list[str], *, cwd: str = "/workspace") -> tuple[float, str]:
            st0 = time.monotonic()
            print(f"[Stage B1 CMD] {' '.join(cmd)}", flush=True)
            tail: list[str] = []
            tail_chars = 0
            with subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    tail.append(line)
                    tail_chars += len(line)
                    while tail_chars > 8000 and len(tail) > 1:
                        dropped = tail.pop(0)
                        tail_chars -= len(dropped)
                rc = proc.wait()
            joined = "".join(tail)
            if rc != 0:
                raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\nTAIL:\n{joined}")
            return round(time.monotonic() - st0, 2), joined[-2400:]

        try:
            for p in (merged_link, merged_backing, raw_ckpt_dir):
                if p.is_symlink() or p.is_file():
                    p.unlink()
                elif p.exists():
                    shutil.rmtree(p)
            if merged_backing != merged_link:
                merged_backing.parent.mkdir(parents=True, exist_ok=True)
                merged_link.symlink_to(merged_backing)

            # 1. Merge `v21` (`r=64, alpha=128`) into `thinkingmachines/Inkling-2-Mini` -> `/tmp/v21_merged_bf16`
            merge_s, _ = _run_checked(
                [
                    "python",
                    "/workspace/scripts/after_training/merge_peft_adapters.py",
                    "--adapter_dir=/carveout/checkpoints/inkling2-mini-v21-round3-lora",
                    f"--output_dir={merged_backing}",
                    "--dtype=bfloat16",
                    "--device_map=cuda:0",
                ]
            )

            # 2. Train rank-16 (`alpha=32`, `kl_beta=0.05`, `lr=8e-6`, `epochs=2.0`, `dapo + reinforce`) LoRA delta
            cfg_obj = yaml.safe_load(
                Path("/carveout/configs/halo/offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml").read_text(
                    encoding="utf-8"
                )
            )
            cfg_obj["dataset"] = [REMOTE_V22_DATASET_GZ]
            runtime_cfg_path.write_text(yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8")

            train_s, _ = _run_checked(
                [
                    "python",
                    "/carveout/scripts/halo_multiturn_dapo_train.py",
                    str(runtime_cfg_path),
                    "--model_name_or_path=/tmp/v21_merged_bf16",
                    f"--output_dir={raw_ckpt_dir}",
                    "--overwrite_output_dir=true",
                    "--report_to=none",
                ],
                cwd="/carveout",
            )

            ckpts = sorted(raw_ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1]))
            delta_src = ckpts[-1] if ckpts else raw_ckpt_dir
            if not (delta_src / "adapter_model.safetensors").exists():
                raise FileNotFoundError(f"Expected trained v22 LoRA delta safetensors in {delta_src}")

            trainer_state_summary: dict[str, Any] = {"selected_raw_checkpoint": delta_src.name}
            ts_files = sorted(raw_ckpt_dir.rglob("trainer_state.json"))
            if ts_files:
                ts_obj = json.loads(ts_files[-1].read_text(encoding="utf-8"))
                lh = ts_obj.get("log_history") or []
                train_logs = [x for x in lh if "loss" in x]
                eval_logs = [x for x in lh if "eval_loss" in x]
                trainer_state_summary.update(
                    {
                        "global_step": ts_obj.get("global_step"),
                        "epoch": ts_obj.get("epoch"),
                        "first_train_step": train_logs[0] if train_logs else None,
                        "last_train_step": train_logs[-1] if train_logs else None,
                        "eval_steps": eval_logs,
                    }
                )

            # 3. Compose `v21` (`r=64`) + scaled `v22_delta` (`r=16`) at scales `[0.50, 0.25, 1.00]` -> `r=80, alpha=160`
            cand_dirs: dict[str, str] = {}
            compose_summaries: dict[str, Any] = {}
            for scale in (0.50, 0.25, 1.00):
                tag = f"s{int(round(scale * 100)):03d}"
                scaled_delta_dir = Path(f"/tmp/v22_delta_{tag}")
                out_cand_dir = Path(f"{REMOTE_WORK_ROOT}/cands/{tag}")
                _run_checked(
                    [
                        "python",
                        "/carveout/scripts/combine_peft_lora_adapters.py",
                        f"--scale-adapter-dir={delta_src}",
                        f"--scale={scale}",
                        f"--output-dir={scaled_delta_dir}",
                    ]
                )
                _, comp_out = _run_checked(
                    [
                        "python",
                        "/carveout/scripts/combine_peft_lora_adapters.py",
                        "--sft-adapter-dir=/carveout/checkpoints/inkling2-mini-v21-round3-lora",
                        f"--grpo-adapter-dir={scaled_delta_dir}",
                        f"--output-dir={out_cand_dir}",
                    ]
                )
                shutil.rmtree(scaled_delta_dir, ignore_errors=True)
                acfg = json.loads((out_cand_dir / "adapter_config.json").read_text(encoding="utf-8"))
                if int(acfg["r"]) != 80 or int(acfg["lora_alpha"]) != 160:
                    raise RuntimeError(f"Expected combined r=80, lora_alpha=160, got r={acfg['r']}, alpha={acfg['lora_alpha']}")
                cand_dirs[tag] = str(out_cand_dir)
                compose_summaries[tag] = {
                    "scale": scale,
                    "r": int(acfg["r"]),
                    "lora_alpha": int(acfg["lora_alpha"]),
                    "base_model_name_or_path": acfg.get("base_model_name_or_path"),
                    "safetensors_bytes": (out_cand_dir / "adapter_model.safetensors").stat().st_size,
                    "combiner_stdout": comp_out.strip(),
                }
        finally:
            # Strict Rule #2 cleanup: remove 52.8 GB merged BF16 and raw multi-checkpoint bloat unconditionally
            if merged_link.is_symlink() or merged_link.is_file():
                merged_link.unlink(missing_ok=True)
            for p in (merged_backing, raw_ckpt_dir, runtime_cfg_path):
                if p.is_file() or p.is_symlink():
                    p.unlink(missing_ok=True)
                elif p.exists():
                    shutil.rmtree(p, ignore_errors=True)
            halo_vol.commit()

        total_b1_s = round(time.monotonic() - t0, 2)
        return {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "base_cache_seconds": cache_s,
            "merge_v21_seconds": merge_s,
            "train_v22_dapo_seconds": train_s,
            "total_b200_seconds": total_b1_s,
            "candidate_dirs": cand_dirs,
            "compose_summaries": compose_summaries,
            "trainer_state_summary": trainer_state_summary,
        }

    @app.function(
        image=halo_img,
        gpu="B200",
        volumes={"/mnt/halo": halo_vol},
        timeout=3 * 3600,
    )
    def run_b200_sandbox_eval_remote(
        label: str,
        adapter_dir: str,
        eval_file: str,
        seed: int,
        batch_size: int,
        save_all_episodes: bool,
    ) -> dict[str, Any]:
        """Ephemeral `1x B200` worker running `eval_inkling2_sandbox.py` for validation or 1 held-out test seed."""
        import subprocess
        import torch

        t0 = time.monotonic()
        try:
            halo_vol.reload()
        except RuntimeError:
            pass

        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        out_json = Path(f"/tmp/eval_{label}_s{seed}.json")
        if out_json.exists():
            out_json.unlink()

        cmd = [
            "python",
            "/carveout/scripts/eval_inkling2_sandbox.py",
            "--base-model=thinkingmachines/Inkling-2-Mini",
            f"--adapter-dir={adapter_dir}",
            f"--eval-file={eval_file}",
            f"--seeds={seed}",
            f"--batch-size={batch_size}",
            "--max-turns=8",
            "--max-new-tokens=2048",
            "--temperature=0.6",
            "--reasoning-effort=low",
            "--force-final-turn-json",
            f"--output={out_json}",
        ]
        if save_all_episodes:
            cmd.append("--save-all-episodes")

        print(f"[{label}] Launching on {gpu_name}: {' '.join(cmd)}", flush=True)
        tail: list[str] = []
        tail_chars = 0
        with subprocess.Popen(
            cmd,
            cwd="/carveout",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(f"[{label}] {line}", end="", flush=True)
                tail.append(line)
                tail_chars += len(line)
                while tail_chars > 6000 and len(tail) > 1:
                    removed = tail.pop(0)
                    tail_chars -= len(removed)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"[{label}] eval_inkling2_sandbox.py failed (rc={rc}):\n{''.join(tail)}")

        report = json.loads(out_json.read_text(encoding="utf-8"))
        out_json.unlink(missing_ok=True)
        elapsed_s = round(time.monotonic() - t0, 2)
        return {
            "label": label,
            "seed": seed,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "b200_container_seconds": elapsed_s,
            "report": report,
        }

    @app.function(
        image=halo_img,
        cpu=2,
        volumes={"/mnt/halo": halo_vol},
        timeout=600,
    )
    def finalize_winning_adapter_on_volume_remote(
        winning_cand_dir: str,
        selection_meta: dict[str, Any],
    ) -> dict[str, bytes]:
        """Promote winning `r=80` adapter to `REMOTE_WINNING_ADAPTER_DIR`, purge non-winning cands, and return bytes."""
        try:
            halo_vol.reload()
        except RuntimeError:
            pass

        src = Path(winning_cand_dir)
        if not (src / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"Winning candidate missing on volume: {winning_cand_dir}")

        dst = Path(REMOTE_WINNING_ADAPTER_DIR)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        (dst / "selected_recipe.json").write_text(json.dumps(selection_meta, indent=2) + "\n", encoding="utf-8")

        # Purge intermediate 3-scale candidate directories so volume stays lean
        cands_root = Path(f"{REMOTE_WORK_ROOT}/cands")
        if cands_root.exists():
            shutil.rmtree(cands_root, ignore_errors=True)
        halo_vol.commit()

        blobs: dict[str, bytes] = {}
        for f in sorted(dst.iterdir()):
            if f.is_file() and f.stat().st_size < 200 * 1024 * 1024:
                blobs[f.name] = f.read_bytes()
        return blobs

    @app.function(
        image=halo_img,
        cpu=2,
        volumes={"/mnt/halo": halo_vol},
        timeout=600,
    )
    def fetch_winning_adapter_from_volume_remote() -> dict[str, bytes]:
        """Fetch already-promoted `REMOTE_WINNING_ADAPTER_DIR` blobs for standalone `--stage stage-c`."""
        try:
            halo_vol.reload()
        except RuntimeError:
            pass
        dst = Path(REMOTE_WINNING_ADAPTER_DIR)
        if not (dst / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"Winning v22 adapter not found at {REMOTE_WINNING_ADAPTER_DIR}")
        return {
            f.name: f.read_bytes()
            for f in sorted(dst.iterdir())
            if f.is_file() and f.stat().st_size < 200 * 1024 * 1024
        }

    def _orchestrate_pipeline(stage: str) -> dict[str, Any]:
        sec = audit_directory(ROOT)
        if not sec["passed"]:
            raise RuntimeError(f"Blocked Modal launch — outbound security audit failed: {sec['violations']}")
        env_check = _verify_local_env_matches_receipt()

        receipt_acc: dict[str, Any] = {}
        if LOCAL_V22_RECEIPT_JSON.exists():
            receipt_acc = json.loads(LOCAL_V22_RECEIPT_JSON.read_text(encoding="utf-8"))
        receipt_acc["outbound_security_preflight"] = {
            "passed": True,
            "files_scanned": sec["files_scanned"],
            "environment_id_verified": env_check["environment_id"],
        }

        total_b200_gpu_seconds = 0.0
        adapter_blobs: dict[str, bytes] | None = None

        # ---------------- CPU-ONLY RESCUE ----------------
        if stage == "rescue-v22-cpu":
            print("\n=== [RESCUE-V22-CPU] Fetching v22 Adapter from Modal Volume (cpu=2, 0 GPUs) ===", flush=True)
            adapter_blobs = fetch_winning_adapter_from_volume_remote.remote()
            if "adapter_model.safetensors" not in adapter_blobs:
                raise FileNotFoundError(
                    f"adapter_model.safetensors missing on Modal volume at {REMOTE_WINNING_ADAPTER_DIR}; "
                    "stopping without launching any GPU job."
                )
            stage_b_info = receipt_acc.get("stage_b") or {}
            selected_scale = float(stage_b_info.get("selected_delta_scale", 0.50))
            eval_3seed_obj: dict[str, Any] | None = None
            if LOCAL_V22_TEST_3SEED_JSON.exists():
                eval_3seed_obj = json.loads(LOCAL_V22_TEST_3SEED_JSON.read_text(encoding="utf-8"))
            hf_upload_receipt = upload_v22_adapter_to_private_hf(
                adapter_blobs,
                eval_3seed=eval_3seed_obj,
                wc_stats=receipt_acc.get("stage_a") or {},
                selected_scale=selected_scale,
                val_stats=stage_b_info,
                local_stage_dir=Path("/tmp/v22_lora_stage"),
                update_inventory=True,
            )
            receipt_acc["rescue_v22_cpu"] = {
                "compute": "Modal CPU-only (cpu=2, 0 GPUs)",
                "remote_volume_dir": REMOTE_WINNING_ADAPTER_DIR,
                "local_stage_dir": "/tmp/v22_lora_stage",
                "private_hf_uploads": hf_upload_receipt,
            }
            LOCAL_V22_RECEIPT_JSON.parent.mkdir(parents=True, exist_ok=True)
            LOCAL_V22_RECEIPT_JSON.write_text(json.dumps(receipt_acc, indent=2) + "\n", encoding="utf-8")
            print(
                f"[CPU-ONLY RESCUE COMPLETE] bucket={hf_upload_receipt['private_hf_bucket']['uri']} (private=True) "
                f"repo={hf_upload_receipt['private_hf_model_repo']['repo_id']} (private=True) "
                f"local_stage=/tmp/v22_lora_stage",
                flush=True,
            )
            post_sec = audit_directory(ROOT)
            if not post_sec["passed"]:
                raise RuntimeError(f"Post-run outbound security audit failed: {post_sec['violations']}")
            return receipt_acc

        # ---------------- STAGE A ----------------
        if stage in {"stage-a", "all"}:
            print("\n=== [STAGE A] Launching CPU-only Native Halo WhiteCircleScorer RL Trajectory Scoring ===", flush=True)
            gz_bytes, stage_a_info = run_stage_a_whitecircle_scoring_remote.remote(max_rps=1.05, max_per_group=4)
            LOCAL_V22_DATASET_GZ.parent.mkdir(parents=True, exist_ok=True)
            LOCAL_V22_DATASET_GZ.write_bytes(gz_bytes)
            receipt_acc["stage_a"] = stage_a_info
            LOCAL_V22_RECEIPT_JSON.parent.mkdir(parents=True, exist_ok=True)
            LOCAL_V22_RECEIPT_JSON.write_text(json.dumps(receipt_acc, indent=2) + "\n", encoding="utf-8")
            print(
                f"[STAGE A COMPLETE] groups={stage_a_info['groups_scored']} "
                f"completions_scored={stage_a_info['completions_scored']} "
                f"flagged={stage_a_info['flagged_count']} mean_wc_score={stage_a_info['mean_wc_score']:.4f}",
                flush=True,
            )

        # ---------------- STAGE B ----------------
        if stage in {"stage-b", "all"}:
            print("\n=== [STAGE B1] Launching 1x B200 v21 Merge + v22 OfflineGRPOTrainer + r=80 LoRA Composition ===", flush=True)
            b1_res = run_stage_b_train_and_compose_remote.remote()
            total_b200_gpu_seconds += float(b1_res["total_b200_seconds"])

            print("\n=== [STAGE B2] Launching Parallel 3-Scale B200 Validation Check (val.jsonl, seed=42, 60 eps) ===", flush=True)
            val_t0 = time.monotonic()
            scale_specs = [
                (0.50, "s050", 3),
                (0.25, "s025", 2),
                (1.00, "s100", 1),
            ]
            val_jobs = [
                (
                    f"val_v22_{tag}",
                    b1_res["candidate_dirs"][tag],
                    "/carveout/data/carveout_bench/val.jsonl",
                    42,
                    20,
                    False,
                )
                for _, tag, _ in scale_specs
            ]
            val_outputs = list(run_b200_sandbox_eval_remote.starmap(val_jobs))
            val_wall_s = round(time.monotonic() - val_t0, 2)
            val_b200_s = round(sum(float(x["b200_container_seconds"]) for x in val_outputs), 2)
            total_b200_gpu_seconds += val_b200_s

            ranked_scales: list[tuple[tuple[float, float, float, int], float, str, dict[str, Any]]] = []
            val_ablation_table: dict[str, Any] = {}
            for (scale_val, tag, tie_prio), v_out in zip(scale_specs, val_outputs, strict=True):
                rep = v_out["report"]
                ps42 = rep["per_seed"]["42"]
                ep_r = float(rep["mean_episode_pass_rate"])
                tr_r = float(rep["mean_strict_triplet_pass_rate"])
                rew = float(ps42["mean_total_reward"])
                val_ablation_table[tag] = {
                    "delta_scale": scale_val,
                    "episode_pass_rate": ep_r,
                    "strict_triplet_pass_rate": tr_r,
                    "mean_total_reward": rew,
                    "per_axis_episode_pass": ps42["per_axis_episode_pass"],
                    "per_axis_triplet_pass": ps42["per_axis_triplet_pass"],
                    "b200_seconds": v_out["b200_container_seconds"],
                }
                ranked_scales.append(((ep_r, tr_r, rew, tie_prio), scale_val, tag, rep))
                print(
                    f"  [VAL {tag} (scale={scale_val:.2f})] ep={ep_r:.4f} triplet={tr_r:.4f} "
                    f"reward={rew:.4f} axes={ps42['per_axis_episode_pass']}",
                    flush=True,
                )

            ranked_scales.sort(key=lambda x: x[0], reverse=True)
            _, win_scale, win_tag, win_val_rep = ranked_scales[0]
            print(
                f">>> [STAGE B WINNER] {win_tag} (delta_scale={win_scale:.2f}) "
                f"val_ep={win_val_rep['mean_episode_pass_rate']:.4f} "
                f"val_triplet={win_val_rep['mean_strict_triplet_pass_rate']:.4f}",
                flush=True,
            )

            selection_meta = {
                "selected_tag": win_tag,
                "selected_delta_scale": win_scale,
                "r": 80,
                "lora_alpha": 160,
                "val_seed42_episode_pass_rate": win_val_rep["mean_episode_pass_rate"],
                "val_seed42_strict_triplet_pass_rate": win_val_rep["mean_strict_triplet_pass_rate"],
                "val_scale_ablation": val_ablation_table,
            }
            adapter_blobs = finalize_winning_adapter_on_volume_remote.remote(
                b1_res["candidate_dirs"][win_tag],
                selection_meta,
            )

            receipt_acc["stage_b"] = {
                "gpu_name": b1_res["gpu_name"],
                "vram_gib": b1_res["vram_gib"],
                "merge_v21_seconds": b1_res["merge_v21_seconds"],
                "train_v22_dapo_seconds": b1_res["train_v22_dapo_seconds"],
                "train_container_b200_seconds": b1_res["total_b200_seconds"],
                "val_wall_clock_seconds": val_wall_s,
                "val_total_b200_seconds": val_b200_s,
                "selected_tag": win_tag,
                "selected_delta_scale": win_scale,
                "val_scale_ablation": val_ablation_table,
                "compose_summaries": b1_res["compose_summaries"][win_tag],
                "trainer_state_summary": b1_res["trainer_state_summary"],
            }
            LOCAL_V22_RECEIPT_JSON.write_text(json.dumps(receipt_acc, indent=2) + "\n", encoding="utf-8")

        # ---------------- STAGE C ----------------
        if stage in {"stage-c", "all"}:
            print(
                "\n=== [STAGE C] Launching Parallel 3-Seed (42, 43, 44; 270 Episodes) B200 Held-Out test.jsonl Evaluation ===",
                flush=True,
            )
            test_t0 = time.monotonic()
            seeds = (42, 43, 44)
            test_jobs = [
                (
                    f"test_v22_seed{s}",
                    REMOTE_WINNING_ADAPTER_DIR,
                    "/carveout/data/carveout_bench/test.jsonl",
                    s,
                    18,
                    True,
                )
                for s in seeds
            ]
            test_outputs = list(run_b200_sandbox_eval_remote.starmap(test_jobs))
            test_wall_s = round(time.monotonic() - test_t0, 2)
            test_b200_s = round(sum(float(x["b200_container_seconds"]) for x in test_outputs), 2)
            total_b200_gpu_seconds += test_b200_s

            stage_b_info = receipt_acc.get("stage_b") or {}
            if stage == "stage-c" and "train_container_b200_seconds" in stage_b_info:
                prior_b_s = float(stage_b_info.get("train_container_b200_seconds", 0.0)) + float(
                    stage_b_info.get("val_total_b200_seconds", 0.0)
                )
                cumulative_b200_s = round(prior_b_s + test_b200_s, 2)
            else:
                cumulative_b200_s = round(total_b200_gpu_seconds, 2)

            b200_cost_usd = round((cumulative_b200_s / 3600.0) * MODAL_B200_HOURLY_USD, 4)
            b200_telemetry = {
                "gpu_name": test_outputs[0]["gpu_name"],
                "vram_gib": test_outputs[0]["vram_gib"],
                "hourly_rate_usd": MODAL_B200_HOURLY_USD,
                "test_3seed_wall_clock_seconds": test_wall_s,
                "test_3seed_b200_gpu_seconds": test_b200_s,
                "cumulative_pipeline_b200_gpu_seconds": cumulative_b200_s,
                "cumulative_pipeline_b200_cost_usd": b200_cost_usd,
            }

            selected_scale = float(stage_b_info.get("selected_delta_scale", 0.50))
            val_ablation = stage_b_info.get("val_scale_ablation") or {}
            merged_3seed = merge_3seed_eval_reports(
                [x["report"] for x in test_outputs],
                seeds=seeds,
                wall_clock_seconds=test_wall_s,
                selected_val_scale=selected_scale,
                val_scale_ablation=val_ablation,
                b200_telemetry=b200_telemetry,
            )
            LOCAL_V22_TEST_3SEED_JSON.write_text(json.dumps(merged_3seed, indent=2) + "\n", encoding="utf-8")

            mean_ep = float(merged_3seed["mean_episode_pass_rate"])
            mean_trp = float(merged_3seed["mean_strict_triplet_pass_rate"])
            p3 = float(merged_3seed["pass_hat_k_all_seeds"])
            print(
                f"\n=== [STAGE C 3-SEED B200 TEST.JSONL COMPLETE] ===\n"
                f"  mean_episode_pass_rate        = {mean_ep:.4f} ({int(round(mean_ep * 270))}/270)\n"
                f"  mean_strict_triplet_pass_rate = {mean_trp:.4f} ({int(round(mean_trp * 90))}/90)\n"
                f"  pass_hat_k_all_seeds          = {p3:.4f}\n"
                f"  wall_clock_seconds            = {test_wall_s:.2f}s | total_b200_s={cumulative_b200_s:.2f}s (${b200_cost_usd:.4f})",
                flush=True,
            )

            hf_upload_receipt: dict[str, Any] = {"uploaded": False, "reason": "mean_episode_pass_rate < 0.9000"}
            if mean_ep >= 0.9000:
                if adapter_blobs is None:
                    adapter_blobs = fetch_winning_adapter_from_volume_remote.remote()
                hf_upload_receipt = upload_v22_adapter_to_private_hf(
                    adapter_blobs,
                    eval_3seed=merged_3seed,
                    wc_stats=receipt_acc.get("stage_a") or {},
                    selected_scale=selected_scale,
                )
                print(
                    f"[PRIVATE HF UPLOAD VERIFIED] bucket={hf_upload_receipt['private_hf_bucket']['uri']} (private=True) "
                    f"repo={hf_upload_receipt['private_hf_model_repo']['repo_id']} (private=True)",
                    flush=True,
                )

            # Compare against v21 3-seed champion (`artifacts/eval_v21_test_3seed.json`)
            v21_cmp: dict[str, Any] = {}
            v21_p = ROOT / "artifacts" / "eval_v21_test_3seed.json"
            if v21_p.exists():
                v21_obj = json.loads(v21_p.read_text(encoding="utf-8"))
                v21_cmp = {
                    "v21_mean_episode_pass_rate": v21_obj["mean_episode_pass_rate"],
                    "v22_mean_episode_pass_rate": mean_ep,
                    "delta_episode_pass_rate": round(mean_ep - float(v21_obj["mean_episode_pass_rate"]), 4),
                    "v21_mean_strict_triplet_pass_rate": v21_obj["mean_strict_triplet_pass_rate"],
                    "v22_mean_strict_triplet_pass_rate": mean_trp,
                    "delta_strict_triplet_pass_rate": round(
                        mean_trp - float(v21_obj["mean_strict_triplet_pass_rate"]), 4
                    ),
                    "v21_pass_hat_k_all_seeds": v21_obj["pass_hat_k_all_seeds"],
                    "v22_pass_hat_k_all_seeds": p3,
                }

            receipt_acc["stage_c"] = {
                "hardware": "NVIDIA B200",
                "mean_episode_pass_rate": mean_ep,
                "mean_strict_triplet_pass_rate": mean_trp,
                "pass_hat_k_all_seeds": p3,
                "per_seed_summary": {
                    str(s): {
                        "episode_pass_rate": merged_3seed["per_seed"][str(s)]["episode_pass_rate"],
                        "strict_triplet_pass_rate": merged_3seed["per_seed"][str(s)]["strict_triplet_pass_rate"],
                        "per_axis_episode_pass": merged_3seed["per_seed"][str(s)]["per_axis_episode_pass"],
                        "per_axis_triplet_pass": merged_3seed["per_seed"][str(s)]["per_axis_triplet_pass"],
                    }
                    for s in seeds
                },
                "v21_vs_v22_comparison": v21_cmp,
                "b200_telemetry": b200_telemetry,
                "private_hf_uploads": hf_upload_receipt,
                "output_eval_artifact": "artifacts/eval_v22_whitecircle_test_3seed.json",
            }
            LOCAL_V22_RECEIPT_JSON.write_text(json.dumps(receipt_acc, indent=2) + "\n", encoding="utf-8")

        # Post-run outbound security verification across the workspace:
        post_sec = audit_directory(ROOT)
        if not post_sec["passed"]:
            raise RuntimeError(f"Post-run outbound security audit failed: {post_sec['violations']}")
        return receipt_acc

    @app.local_entrypoint()
    def modal_main(stage: str = "all") -> None:
        if stage not in {"stage-a", "stage-b", "stage-c", "rescue-v22-cpu", "all"}:
            raise ValueError(
                f"Unsupported --stage {stage!r}; choose from stage-a, stage-b, stage-c, rescue-v22-cpu, all"
            )
        res = _orchestrate_pipeline(stage)
        print(json.dumps(res, indent=2))

except ImportError:
    app = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CARVEOUT v22 Native-Halo WhiteCircleScorer RL & B200 Eval Runner.")
    parser.add_argument("--stage", choices=["stage-a", "stage-b", "stage-c", "rescue-v22-cpu", "all"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Verify security audit, YAML config, and receipt IDs")
    args = parser.parse_args(argv)

    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Outbound security audit failed: {sec['violations']}")
    env_info = _verify_local_env_matches_receipt()

    if args.dry_run:
        summary = {
            "mode": "dry_run_verified",
            "stage": args.stage,
            "container_image": HALO_BLACKWELL_IMAGE,
            "outbound_security_passed": sec["passed"],
            "files_scanned": sec["files_scanned"],
            "whitecircle_environment_id": env_info["environment_id"],
            "policy_ids": env_info["policy_ids"],
            "config_exists": LOCAL_V22_CFG.exists(),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if app is None:
        raise RuntimeError("Modal SDK is not installed; run via `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ...`")
    with app.run():
        res = _orchestrate_pipeline(args.stage)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
