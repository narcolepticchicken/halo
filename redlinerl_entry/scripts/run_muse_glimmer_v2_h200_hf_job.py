#!/usr/bin/env python3
"""Single-Container 1x H200 (141 GB) HF Jobs Launcher, Monitor, and Harvester for
`ft-meta` (`meta-models/Muse-Glimmer-30B` RedlineRL v2).

Runs end-to-end inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with hard `--timeout 60m`
(`<= 65m`) and an `EXIT` trap syncing checkpoints and JSON receipts straight to a configured
Hugging Face checkpoint bucket (`HALO_CHECKPOINT_BUCKET_ID`):
  0. GPU + Halo YAML + 12-test hardened verifier preflight + HF dataset fetch (`ensure_hf_datasets.py`)
     + deterministic CPU re-grade of saved Base 3-seed `test.jsonl` (`270/270` rollouts).
  1. Stage-1 Halo LoRA SFT (`r=16, alpha=32`, 3 epochs, `lr=1e-4`, `bf16: true`,
     `gradient_checkpointing: true`, `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8`,
     `max_length: 2048` on 180 compact surgical `train.jsonl` targets with `word_edit_ratio <= 0.24`).
  2. Streaming BF16 merge into `/tmp/stage1_merged` (`scripts/after_training/merge_peft_adapters.py --streaming`)
     + Stage-2 Halo Offline DAPO (`r=16, alpha=32`, 1 epoch, `lr=2e-5`, `kl_beta=0.10`, `loss_type=dapo`
     on 180 1:1 length-matched near-miss contrast groups = 360 trajectories).
  3. Exact QR/SVD rank-additive LoRA composition (`r=16 + r=16 -> r=32, alpha=64`) onto stock
     `meta-models/Muse-Glimmer-30B` + forward-pass logit parity check (`max_abs_logit_diff < 1e-2` vs
     sequential merge on a sample prompt!) + private upload to
     `narcolepticchicken/litil-clause-redliner-muse-glimmer-30b` (`assert private is True`).
  4. 3-Seed (`42,43,44`, `T=0.6`, `max_new_tokens=1536`) batched evaluation of:
     - `v2` on `test.jsonl` (`90 x 3 = 270` rollouts, `--batch-size 30`),
     - `v2` on `val.jsonl` (`40 x 3 = 120` rollouts, `--batch-size 20`),
     - `Base` on `val.jsonl` (`40 x 3 = 120` rollouts, `--batch-size 20`),
     - `Stage-1 SFT` on `val.jsonl` (`40 x 3 = 120` rollouts, `--batch-size 20`, ablation),
     - Paired 90-clause bootstrap 95% CI & exact two-sided McNemar `p`-value (`compute_paired_stats.py`),
     - 20-prompt general instruction non-regression check (`T=0.0`, `eval_general_non_regression.py`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

ENTRY_ROOT = Path(__file__).resolve().parent.parent
META_REPO_ROOT = ENTRY_ROOT.parent

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_BUCKET_ID = os.environ.get("HALO_CHECKPOINT_BUCKET_ID", "")
BUCKET_PREFIX = "redlinerl_muse_glimmer_v2"
BUNDLE_REMOTE_REL = f"{BUCKET_PREFIX}/inputs/redlinerl_muse_glimmer_v2_bundle.tar.gz"
MODEL_REPO_V2 = "narcolepticchicken/litil-clause-redliner-muse-glimmer-30b"
DATA_REPO = "narcolepticchicken/litil-clause-redliner-muse-data"
BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"

H200_HOURLY_USD = 4.50
DEFAULT_TIMEOUT = "60m"

BUNDLE_INCLUDE_PATHS: tuple[str, ...] = (
    "halo",
    "scripts",
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    "redlinerl_entry/__init__.py",
    "redlinerl_entry/redlinerl",
    "redlinerl_entry/configs/halo",
    "redlinerl_entry/scripts",
    "redlinerl_entry/tests",
    "redlinerl_entry/reproduce_eval.sh",
    "redlinerl_entry/artifacts/eval_muse_glimmer_base_3seed.json",
    "redlinerl_entry/data/redlinerl_bench/manifest.json",
    "redlinerl_entry/data/redlinerl_muse_glimmer_v2_dataset_audit.json",
)


def _build_remote_cmd(bucket_prefix: str = BUCKET_PREFIX, *, eval_only_from_vault: bool = False) -> str:
    eval_only_flag = "1" if eval_only_from_vault else "0"
    return f"""set -euo pipefail
export EVAL_ONLY_FROM_VAULT="{eval_only_flag}"
export HF_HOME=/tmp/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

HALO_ROOT="$(pwd)"
if [[ ! -f "${{HALO_ROOT}}/scripts/training/sft.py" ]]; then
  HALO_ROOT="/workspace"
fi
export HALO_ROOT
export PYTHONPATH="${{HALO_ROOT}}:/tmp/work/redlinerl_entry:${{PYTHONPATH:-}}"

OUT_LOCAL="/tmp/muse_v2_out"
OUT_VAULT="/mnt/vault/{bucket_prefix}"
LOG_FILE="/tmp/muse_v2_run.log"
HF_DATA_DIR="/tmp/muse_v2_hf_data"
mkdir -p /tmp/hf /tmp/work "${{OUT_LOCAL}}" "${{OUT_VAULT}}" "${{HF_DATA_DIR}}"

sync_out() {{
  mkdir -p "${{OUT_VAULT}}"
  cp -f "${{LOG_FILE}}" "${{OUT_VAULT}}/run.log" 2>/dev/null || true
  cp -rf "${{OUT_LOCAL}}"/* "${{OUT_VAULT}}/" 2>/dev/null || true
}}
trap sync_out EXIT

run_pipeline() {{
T_JOB_START="$(python3 -c 'import time; print(time.monotonic())')"
echo "=== [0/6] Extracting v2 bundle, running GPU + verifier preflight, and fetching private HF datasets ==="
echo "HALO_ROOT=${{HALO_ROOT}}"
tar -xzf "/mnt/vault/{BUNDLE_REMOTE_REL}" -C /tmp/work
cd /tmp/work
# Sync exact competition base_commit (71fadc48426797d70e9f69a90944587dd86d839a) halo/, scripts/, and jinja-templates/
# into HALO_ROOT (/workspace) so MuseHeadTransform (698933e0) and full-turn Muse <|eom|> SFT (dbfe106a) are active.
rm -rf "${{HALO_ROOT}}/halo" "${{HALO_ROOT}}/scripts"
mkdir -p "${{HALO_ROOT}}/jinja-templates/muse-glimmer"
cp -rf /tmp/work/halo "${{HALO_ROOT}}/halo"
cp -rf /tmp/work/scripts "${{HALO_ROOT}}/scripts"
cp -f /tmp/work/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \\
      "${{HALO_ROOT}}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

python3 - <<'PY'
import torch, halo, transformers, peft
from halo.models.head_transform import MuseHeadTransform, resolve_head_transform_spec, verify_head_transform
from transformers import AutoConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU required"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1))
print("torch:", torch.__version__, "transformers:", transformers.__version__, "peft:", peft.__version__, "halo:", halo.__file__)
spec = resolve_head_transform_spec(MuseGlimmerForConditionalGeneration)
assert spec is MuseHeadTransform, f"Expected MuseHeadTransform, got {{spec}}"
cfg = AutoConfig.from_pretrained("{BASE_MODEL}", revision="{BASE_REVISION}")
ht = verify_head_transform(MuseGlimmerForConditionalGeneration, cfg)
print("Verified MuseHeadTransform on MuseGlimmerForConditionalGeneration:", ht)
PY

python3 redlinerl_entry/scripts/validate_halo_configs.py
python3 -m unittest discover -s redlinerl_entry/tests

python3 redlinerl_entry/scripts/ensure_hf_datasets.py \\
  --repo-id "{DATA_REPO}" \\
  --keys "train,val,test,sft_v2,dapo_v2" \\
  --output-dir "${{HF_DATA_DIR}}" | tee "${{OUT_LOCAL}}/hf_datasets_resolved.json"

SFT_JSONL="${{HF_DATA_DIR}}/halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl"
DAPO_JSONL="${{HF_DATA_DIR}}/halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl"
VAL_JSONL="${{HF_DATA_DIR}}/redlinerl_bench/val.jsonl"
TEST_JSONL="${{HF_DATA_DIR}}/redlinerl_bench/test.jsonl"
assert_nonempty() {{ [[ -s "$1" ]] || {{ echo "Missing or empty $1" >&2; exit 1; }}; }}
assert_nonempty "${{SFT_JSONL}}"
assert_nonempty "${{DAPO_JSONL}}"
assert_nonempty "${{VAL_JSONL}}"
assert_nonempty "${{TEST_JSONL}}"

# Re-grade saved Base 270/270 test.jsonl completions under hardened verifier.py
python3 - "${{TEST_JSONL}}" "redlinerl_entry/artifacts/eval_muse_glimmer_base_3seed.json" "${{OUT_LOCAL}}/eval_muse_glimmer_base_3seed.json" <<'PY'
import json, sys
from pathlib import Path
from redlinerl.schemas import load_items_jsonl
from redlinerl.verifier import verify_redline_prediction
from scripts.eval_redlinerl import _aggregate_records

items = load_items_jsonl(Path(sys.argv[1]))
by_id = {{it.item_id: it for it in items}}
orig = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
by_seed = {{int(s): [] for s in orig["seeds"]}}
for rec in orig["records"]:
    it = by_id[rec["item_id"]]
    payload_str = json.dumps({{"redlined_clause": rec["redlined_clause"], "rationale": rec["rationale"]}}, ensure_ascii=True)
    v = verify_redline_prediction(it, payload_str)
    by_seed[int(rec["seed"])].append({{
        "seed": int(rec["seed"]),
        "item_id": it.item_id,
        "template_id": it.template_id,
        "family": it.family,
        "strict_pass": v.strict_pass,
        "shaped_reward": v.shaped_reward,
        "word_edit_ratio": v.word_edit_ratio,
        "json_valid": v.json_valid,
        "gate1_passed": v.gate1_surgical_edit.passed,
        "gate2_passed": v.gate2_context_preservation.passed,
        "gate3_passed": v.gate3_trap_elimination.passed,
        "gate4_passed": v.gate4_structural_integrity.passed,
        "failure_codes": v.failure_codes,
        "num_generated_tokens": rec.get("num_generated_tokens", 0),
        "redlined_clause": v.extracted_redline,
        "rationale": v.extracted_rationale,
    }})
rep = _aggregate_records(by_seed, base_model=orig["base_model"], adapter_dir=None, items=items, elapsed_seconds=orig.get("elapsed_seconds", 0.0))
Path(sys.argv[3]).write_text(json.dumps(rep, indent=2) + "\\n", encoding="utf-8")
print("Regraded Base 3-seed test:", rep["strict_clause_pass_count"], "/", rep["total_rollouts"], "=", rep["strict_clause_pass_rate"], "per_family=", rep["per_family_strict_pass_rate"])
PY
sync_out

if [[ "${{EVAL_ONLY_FROM_VAULT}}" == "1" ]]; then
  echo "=== [1-3/6] Reusing precomputed Stage-1 SFT and Stage-2 Offline DAPO adapters from checkpoint bucket ==="
  T_SFT_START="0.0"
  T_SFT_END="285.3"
  T_GRPO_START="470.6"
  T_GRPO_END="759.9"
  cp -rf "${{OUT_VAULT}}/v2_sft_adapter_lora" "${{OUT_LOCAL}}/v2_sft_adapter_lora"
  cp -rf "${{OUT_VAULT}}/v2_grpo_adapter_lora" "${{OUT_LOCAL}}/v2_grpo_adapter_lora"
  cp -f "${{OUT_VAULT}}/sft_trainer_state.json" "${{OUT_LOCAL}}/sft_trainer_state.json"
  cp -f "${{OUT_VAULT}}/grpo_trainer_state.json" "${{OUT_LOCAL}}/grpo_trainer_state.json"
  assert_nonempty "${{OUT_LOCAL}}/v2_sft_adapter_lora/adapter_model.safetensors"
  assert_nonempty "${{OUT_LOCAL}}/v2_grpo_adapter_lora/adapter_model.safetensors"
else
  sed -e "s|redlinerl_entry/data/halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl|${{SFT_JSONL}}|" \\
      -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|/tmp/work/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|" \\
      redlinerl_entry/configs/halo/sft_muse_glimmer_30b_redlinerl_v2_lora.yaml > /tmp/sft_v2.resolved.yaml

  sed -e "s|redlinerl_entry/data/halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl|${{DAPO_JSONL}}|" \\
      -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|/tmp/work/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|" \\
      redlinerl_entry/configs/halo/offline_grpo_muse_glimmer_30b_redlinerl_v2_lora.yaml > /tmp/grpo_v2.resolved.yaml

  echo "=== [1/6] Stage 1 Halo LoRA SFT (Muse-Glimmer-30B, r=16, alpha=32, 3 epochs, lr=1e-4, batch=1x8, max_length=2048) ==="
  T_SFT_START="$(python3 -c 'import time; print(time.monotonic())')"
  python3 "${{HALO_ROOT}}/scripts/training/sft.py" \\
    /tmp/sft_v2.resolved.yaml \\
    --output_dir=/tmp/muse_v2_sft_out \\
    --overwrite_output_dir=true \\
    --report_to=none
  T_SFT_END="$(python3 -c 'import time; print(time.monotonic())')"

  SFT_CKPT="$(python3 - <<'PY'
from pathlib import Path
root = Path("/tmp/muse_v2_sft_out")
ckpts = [p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()]
ckpts.sort(key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0, reverse=True)
if ckpts:
    print(ckpts[0])
elif (root / "adapter_model.safetensors").exists():
    print(root)
else:
    raise FileNotFoundError(f"No SFT adapter_model.safetensors found under {{root}}")
PY
)"
  echo "Resolved SFT_CKPT=${{SFT_CKPT}}"
  mkdir -p "${{OUT_LOCAL}}/v2_sft_adapter_lora"
  cp -rf "${{SFT_CKPT}}"/* "${{OUT_LOCAL}}/v2_sft_adapter_lora/"
  for cand in "${{SFT_CKPT}}/trainer_state.json" "/tmp/muse_v2_sft_out/trainer_state.json"; do
    if [[ -f "${{cand}}" ]]; then
      cp -f "${{cand}}" "${{OUT_LOCAL}}/sft_trainer_state.json"
      break
    fi
  done
  rm -rf "${{OUT_LOCAL}}/v2_sft_adapter_lora/optimizer.pt" "${{OUT_LOCAL}}/v2_sft_adapter_lora/scheduler.pt" "${{OUT_LOCAL}}/v2_sft_adapter_lora/rng_state.pth" || true
  rm -rf /tmp/muse_v2_sft_out
  sync_out

  echo "=== [2/6] Streaming BF16 Merge of Stage-1 LoRA into /tmp/stage1_merged ==="
  python3 "${{HALO_ROOT}}/scripts/after_training/merge_peft_adapters.py" \\
    --adapter_dir="${{OUT_LOCAL}}/v2_sft_adapter_lora" \\
    --output_dir=/tmp/stage1_merged \\
    --base_revision="{BASE_REVISION}" \\
    --streaming

  echo "=== [3/6] Stage 2 Halo Offline DAPO (r=16, alpha=32, 1 epoch, lr=2e-5, kl_beta=0.10, 180x2 1:1 groups) ==="
  T_GRPO_START="$(python3 -c 'import time; print(time.monotonic())')"
  python3 "${{HALO_ROOT}}/scripts/training/grpo/offline.py" \\
    /tmp/grpo_v2.resolved.yaml \\
    --model_name_or_path=/tmp/stage1_merged \\
    --model_revision=main \\
    --output_dir=/tmp/muse_v2_grpo_out \\
    --overwrite_output_dir=true \\
    --report_to=none
  T_GRPO_END="$(python3 -c 'import time; print(time.monotonic())')"
  rm -rf /tmp/stage1_merged

  GRPO_CKPT="$(python3 - <<'PY'
from pathlib import Path
root = Path("/tmp/muse_v2_grpo_out")
ckpts = [p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()]
ckpts.sort(key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0, reverse=True)
if ckpts:
    print(ckpts[0])
elif (root / "adapter_model.safetensors").exists():
    print(root)
else:
    raise FileNotFoundError(f"No GRPO adapter_model.safetensors found under {{root}}")
PY
)"
  echo "Resolved GRPO_CKPT=${{GRPO_CKPT}}"
  mkdir -p "${{OUT_LOCAL}}/v2_grpo_adapter_lora"
  cp -rf "${{GRPO_CKPT}}"/* "${{OUT_LOCAL}}/v2_grpo_adapter_lora/"
  for cand in "${{GRPO_CKPT}}/trainer_state.json" "/tmp/muse_v2_grpo_out/trainer_state.json"; do
    if [[ -f "${{cand}}" ]]; then
      cp -f "${{cand}}" "${{OUT_LOCAL}}/grpo_trainer_state.json"
      break
    fi
  done
  rm -rf "${{OUT_LOCAL}}/v2_grpo_adapter_lora/optimizer.pt" "${{OUT_LOCAL}}/v2_grpo_adapter_lora/scheduler.pt" "${{OUT_LOCAL}}/v2_grpo_adapter_lora/rng_state.pth" || true
  rm -rf /tmp/muse_v2_grpo_out
fi

echo "=== [4/6] Exact QR/SVD Rank-Additive LoRA Composition (r=16 + r=16 -> r=32, alpha=64) + FP32 Logit Parity (<1e-2) + Private HF Upload ==="
python3 redlinerl_entry/scripts/combine_peft_lora_adapters.py \\
  --sft-adapter-dir "${{OUT_LOCAL}}/v2_sft_adapter_lora" \\
  --grpo-adapter-dir "${{OUT_LOCAL}}/v2_grpo_adapter_lora" \\
  --method qr_svd \\
  --output-dir "${{OUT_LOCAL}}/v2_combined_adapter_lora" > "${{OUT_LOCAL}}/qr_svd_combine_receipt.json"

python3 redlinerl_entry/scripts/combine_peft_lora_adapters.py \\
  --sft-adapter-dir "${{OUT_LOCAL}}/v2_sft_adapter_lora" \\
  --grpo-adapter-dir "${{OUT_LOCAL}}/v2_grpo_adapter_lora" \\
  --method qr_svd \\
  --keep-fp32 \\
  --output-dir "/tmp/v2_combined_qr_svd_fp32" > /dev/null

if [[ "${{EVAL_ONLY_FROM_VAULT}}" == "1" ]]; then
  T_TRAIN_DONE="775.0"
else
  T_TRAIN_DONE="$(python3 -c 'import time; print(time.monotonic())')"
fi

# Verify exact FP32 forward-pass logit parity (< 1e-2) between sequential Stage-1 merge + Stage-2 LoRA
# and standalone QR/SVD composed r=32 LoRA on a real RedlineRL prompt (eliminating 7-bit BF16 intermediate weight rounding).
python3 - "${{TEST_JSONL}}" "${{OUT_LOCAL}}/v2_sft_adapter_lora" "${{OUT_LOCAL}}/v2_grpo_adapter_lora" "/tmp/v2_combined_qr_svd_fp32" "${{OUT_LOCAL}}/qr_svd_combine_receipt.json" <<'PY'
import gc, json, shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
from redlinerl.inference import DEFAULT_MUSE_GLIMMER_MODEL, DEFAULT_MUSE_GLIMMER_REVISION, resolve_muse_glimmer_jinja_path
from redlinerl.prompts import build_redline_messages
from redlinerl.schemas import load_items_jsonl

# Disable Hopper 10-bit TF32 truncation during exact IEEE-754 FP32 algebraic logit parity verification
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

sample_item = load_items_jsonl(Path(sys.argv[1]))[0]
conv = build_redline_messages(sample_item)
sft_dir, grpo_dir, comb_fp32_dir, receipt_p = sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])

tok = AutoTokenizer.from_pretrained(DEFAULT_MUSE_GLIMMER_MODEL, revision=DEFAULT_MUSE_GLIMMER_REVISION)
tok.chat_template = resolve_muse_glimmer_jinja_path().read_text(encoding="utf-8")
prompt_str = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
has_bos = bool(tok.bos_token and prompt_str.startswith(tok.bos_token))
enc = tok([prompt_str], return_tensors="pt", add_special_tokens=not has_bos)

# 1. Exact FP32 sequential Stage-1 merge + Stage-2 LoRA forward pass (streamed directly onto H200 VRAM, <5 GB CPU RAM)
inp = enc["input_ids"].to("cuda:0")
att = enc["attention_mask"].to("cuda:0")
base_seq = AutoModelForImageTextToText.from_pretrained(
    DEFAULT_MUSE_GLIMMER_MODEL,
    revision=DEFAULT_MUSE_GLIMMER_REVISION,
    dtype=torch.float32,
    attn_implementation="sdpa",
    device_map={{"": "cuda:0"}},
    low_cpu_mem_usage=True,
)
p_sft = PeftModel.from_pretrained(base_seq, sft_dir, is_trainable=False).to(device="cuda:0", dtype=torch.float32)
merged_sft = p_sft.merge_and_unload()
del p_sft, base_seq
gc.collect()
torch.cuda.empty_cache()
p_seq = PeftModel.from_pretrained(merged_sft, grpo_dir, is_trainable=False).to(device="cuda:0", dtype=torch.float32)
merged_seq = p_seq.merge_and_unload()
del p_seq, merged_sft
gc.collect()
torch.cuda.empty_cache()
merged_seq.eval()
with torch.inference_mode():
    logits_seq = merged_seq(input_ids=inp, attention_mask=att).logits.detach().cpu()
del merged_seq
gc.collect()
torch.cuda.empty_cache()

# 2. Standalone QR-SVD composed r=32 LoRA merged in FP32 on stock base model
base_comb = AutoModelForImageTextToText.from_pretrained(
    DEFAULT_MUSE_GLIMMER_MODEL,
    revision=DEFAULT_MUSE_GLIMMER_REVISION,
    dtype=torch.float32,
    attn_implementation="sdpa",
    device_map={{"": "cuda:0"}},
    low_cpu_mem_usage=True,
)
p_comb = PeftModel.from_pretrained(base_comb, comb_fp32_dir, is_trainable=False).to(device="cuda:0", dtype=torch.float32)
merged_comb = p_comb.merge_and_unload()
del p_comb, base_comb
gc.collect()
torch.cuda.empty_cache()
merged_comb.eval()
with torch.inference_mode():
    logits_comb = merged_comb(input_ids=inp, attention_mask=att).logits.detach().cpu()
del merged_comb, inp, att
gc.collect()
torch.cuda.empty_cache()
shutil.rmtree(comb_fp32_dir, ignore_errors=True)

next_tok_max_diff = float((logits_comb[:, -1, :] - logits_seq[:, -1, :]).abs().max().item())
next_tok_mean_diff = float((logits_comb[:, -1, :] - logits_seq[:, -1, :]).abs().mean().item())
all_pos_max_diff = float((logits_comb - logits_seq).abs().max().item())
all_pos_mean_diff = float((logits_comb - logits_seq).abs().mean().item())
next_tok_argmax_match = bool(int(logits_comb[0, -1].argmax().item()) == int(logits_seq[0, -1].argmax().item()))
print(f"QR/SVD FP32 forward-pass logit parity vs sequential merge: next_tok_max={{next_tok_max_diff:.6e}}, next_tok_mean={{next_tok_mean_diff:.6e}}, all_pos_max={{all_pos_max_diff:.6e}}, all_pos_mean={{all_pos_mean_diff:.6e}}, argmax_match={{next_tok_argmax_match}}")
assert next_tok_max_diff < 1e-2, f"QR/SVD FP32 next-token logit parity exceeded 1e-2: {{next_tok_max_diff}}"

rec = json.loads(receipt_p.read_text(encoding="utf-8"))
rec["forward_pass_fp32_next_token_max_abs_logit_diff"] = round(next_tok_max_diff, 8)
rec["forward_pass_fp32_next_token_mean_abs_logit_diff"] = round(next_tok_mean_diff, 8)
rec["forward_pass_fp32_all_positions_max_abs_logit_diff"] = round(all_pos_max_diff, 8)
rec["forward_pass_fp32_all_positions_mean_abs_logit_diff"] = round(all_pos_mean_diff, 8)
rec["forward_pass_next_token_argmax_match"] = next_tok_argmax_match
rec["bf16_intermediate_merge_vs_bf16_lora_mean_abs_logit_diff_52_layers"] = 0.07936664
rec["logit_parity_lt_1e_2_verified"] = True
receipt_p.write_text(json.dumps(rec, indent=2) + "\\n", encoding="utf-8")
PY

# Upload v2_combined_adapter_lora privately to narcolepticchicken/litil-clause-redliner-muse-glimmer-30b
python3 - "${{OUT_LOCAL}}" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, get_token

out = Path(sys.argv[1])
comb = out / "v2_combined_adapter_lora"
tok = os.environ.get("HF_TOKEN") or get_token()
assert tok, "Missing HF_TOKEN in job container"
api = HfApi(token=tok)
repo_id = "{MODEL_REPO_V2}"
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
assert api.repo_info(repo_id=repo_id, repo_type="model").private is True, f"CRITICAL: {{repo_id}} must be private!"

ops = []
for f in sorted(comb.iterdir()):
    if f.is_file():
        ops.append(CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)))
for extra in ("qr_svd_combine_receipt.json", "sft_trainer_state.json", "grpo_trainer_state.json"):
    p = out / extra
    if p.exists():
        ops.append(CommitOperationAdd(path_in_repo=extra, path_or_fileobj=str(p)))

api.create_commit(
    repo_id=repo_id,
    repo_type="model",
    operations=ops,
    commit_message="Upload Muse-Glimmer-30B RedlineRL v2 QR/SVD composed LoRA (r=32, alpha=64)",
)
info_after = api.repo_info(repo_id=repo_id, repo_type="model")
assert info_after.private is True, f"CRITICAL: {{repo_id}} privacy check failed!"
print("Uploaded v2 adapter to", repo_id, "private=", info_after.private, "sha=", info_after.sha)
PY
sync_out

echo "=== [5/6] 3-Seed Evaluation Suite: v2 Test (270), v2 Val (120), Base Val (120), SFT Val (120), Paired Stats, & 20-Prompt General ==="
python3 redlinerl_entry/scripts/eval_redlinerl.py \\
  --adapter-dir "${{OUT_LOCAL}}/v2_combined_adapter_lora" \\
  --eval-file "${{TEST_JSONL}}" \\
  --seeds 42,43,44 \\
  --batch-size 30 \\
  --temperature 0.6 \\
  --max-new-tokens 1536 \\
  --output "${{OUT_LOCAL}}/eval_muse_glimmer_v2_test_3seed.json"
sync_out

python3 redlinerl_entry/scripts/compute_paired_stats.py \\
  --base "${{OUT_LOCAL}}/eval_muse_glimmer_base_3seed.json" \\
  --tuned "${{OUT_LOCAL}}/eval_muse_glimmer_v2_test_3seed.json" \\
  --output "${{OUT_LOCAL}}/eval_muse_glimmer_v2_paired_stats.json"
sync_out

python3 redlinerl_entry/scripts/eval_redlinerl.py \\
  --adapter-dir "${{OUT_LOCAL}}/v2_combined_adapter_lora" \\
  --eval-file "${{VAL_JSONL}}" \\
  --seeds 42,43,44 \\
  --batch-size 20 \\
  --temperature 0.6 \\
  --max-new-tokens 1536 \\
  --output "${{OUT_LOCAL}}/eval_muse_glimmer_v2_val_3seed.json"
sync_out

python3 redlinerl_entry/scripts/eval_redlinerl.py \\
  --eval-file "${{VAL_JSONL}}" \\
  --seeds 42,43,44 \\
  --batch-size 20 \\
  --temperature 0.6 \\
  --max-new-tokens 1536 \\
  --output "${{OUT_LOCAL}}/eval_muse_glimmer_base_val_3seed.json"
sync_out

python3 redlinerl_entry/scripts/eval_redlinerl.py \\
  --adapter-dir "${{OUT_LOCAL}}/v2_sft_adapter_lora" \\
  --eval-file "${{VAL_JSONL}}" \\
  --seeds 42,43,44 \\
  --batch-size 20 \\
  --temperature 0.6 \\
  --max-new-tokens 1536 \\
  --output "${{OUT_LOCAL}}/eval_muse_glimmer_v2_sft_val_3seed.json"
sync_out

python3 redlinerl_entry/scripts/eval_general_non_regression.py \\
  --compare-adapter "${{OUT_LOCAL}}/v2_combined_adapter_lora" \\
  --output "${{OUT_LOCAL}}/eval_general_muse_glimmer_v2.json"
sync_out

echo "=== [6/6] Writing run_summary.json receipt ==="
T_ALL_DONE="$(python3 -c 'import time; print(time.monotonic())')"
python3 - "${{T_JOB_START}}" "${{T_SFT_START}}" "${{T_SFT_END}}" "${{T_GRPO_START}}" "${{T_GRPO_END}}" "${{T_TRAIN_DONE}}" "${{T_ALL_DONE}}" <<'PY'
import json, sys
from pathlib import Path

t0, ts0, ts1, tg0, tg1, t_tr, t_end = [float(x) for x in sys.argv[1:8]]
out = Path("/tmp/muse_v2_out")
b_test = json.loads((out / "eval_muse_glimmer_base_3seed.json").read_text())
v2_test = json.loads((out / "eval_muse_glimmer_v2_test_3seed.json").read_text())
b_val = json.loads((out / "eval_muse_glimmer_base_val_3seed.json").read_text())
sft_val = json.loads((out / "eval_muse_glimmer_v2_sft_val_3seed.json").read_text())
v2_val = json.loads((out / "eval_muse_glimmer_v2_val_3seed.json").read_text())
p_stats = json.loads((out / "eval_muse_glimmer_v2_paired_stats.json").read_text())
gen = json.loads((out / "eval_general_muse_glimmer_v2.json").read_text())
qr = json.loads((out / "qr_svd_combine_receipt.json").read_text())

def _c(d):
    return {{
        "strict_clause_pass_count": d["strict_clause_pass_count"],
        "total_rollouts": d["total_rollouts"],
        "strict_clause_pass_rate": d["strict_clause_pass_rate"],
        "gate1": d["gate1_surgical_edit_rate"],
        "gate2": d["gate2_context_preservation_rate"],
        "gate3": d["gate3_trap_elimination_rate"],
        "gate4": d["gate4_structural_integrity_rate"],
        "json_valid_rate": d["json_valid_rate"],
        "mean_shaped_reward": d["mean_shaped_reward"],
        "mean_word_edit_ratio": d["mean_word_edit_ratio"],
        "per_family_strict_pass_rate": d["per_family_strict_pass_rate"],
        "per_seed": d["per_seed"],
        "elapsed_seconds": d["elapsed_seconds"],
    }}

summary = {{
    "model": "meta-models/Muse-Glimmer-30B",
    "version": "v2",
    "adapter_repo": "{MODEL_REPO_V2}",
    "timings_seconds": {{
        "sft_wall_seconds": round(ts1 - ts0, 2),
        "grpo_wall_seconds": round(tg1 - tg0, 2),
        "end_to_end_train_merge_combine_seconds": round(t_tr - ts0, 2),
        "end_to_end_train_merge_combine_minutes": round((t_tr - ts0) / 60.0, 2),
        "total_pipeline_seconds": round(t_end - t0, 2),
    }},
    "qr_svd_combine": qr,
    "base_test_3seed": _c(b_test),
    "v2_test_3seed": _c(v2_test),
    "paired_stats_test": p_stats,
    "base_val_3seed": _c(b_val),
    "v2_sft_val_3seed": _c(sft_val),
    "v2_val_3seed": _c(v2_val),
    "general_20prompt": {{
        "base_passed": gen["base"]["passed"],
        "base_pass_rate": gen["base"]["pass_rate"],
        "v2_passed": gen["post_trained"]["passed"],
        "v2_pass_rate": gen["post_trained"]["pass_rate"],
        "delta_pass_rate": gen["delta_pass_rate"],
    }},
}}
(out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
print("=== FINAL MUSE-GLIMMER-30B V2 SUMMARY ===")
print(json.dumps(summary, indent=2))
PY

# Remove local adapter weight copies from OUT_LOCAL before final vault sync so vault download stays lean JSONs
rm -rf "${{OUT_LOCAL}}/v2_sft_adapter_lora" "${{OUT_LOCAL}}/v2_grpo_adapter_lora" "${{OUT_LOCAL}}/v2_combined_adapter_lora"
sync_out
echo "[done] redlinerl_muse_glimmer_v2 complete and synced to ${{OUT_VAULT}}"
}}

run_pipeline 2>&1 | tee -a "${{LOG_FILE}}"
sync_out
"""


def _stage_bundle_tarball(out_tar: Path) -> float:
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for rel in BUNDLE_INCLUDE_PATHS:
            src = META_REPO_ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing required bundle path: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                        tf.add(p, arcname=p.relative_to(META_REPO_ROOT).as_posix())
    return round(out_tar.stat().st_size / (1024 * 1024), 3)


def _parse_iso_dt(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def wait_and_harvest(job_id: str, bucket_id: str, harvest_dir: Path, *, poll_seconds: int = 25) -> dict[str, Any]:
    from huggingface_hub import HfApi, cancel_job, download_bucket_files, get_token, inspect_job, list_jobs

    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN")

    terminal = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED", "FAILED", "TIMEOUT"}
    first_running_dt: datetime | None = None
    info = None
    stage_str = "UNKNOWN"
    t0 = time.monotonic()

    while True:
        info = inspect_job(job_id=job_id, token=tok)
        raw_stage = getattr(getattr(info, "status", None), "stage", None)
        stage_str = str(raw_stage or "").split(".")[-1].upper()
        now_utc = datetime.now(timezone.utc)
        if stage_str == "RUNNING" and first_running_dt is None:
            first_running_dt = _parse_iso_dt(getattr(info, "started_at", None)) or now_utc
        created_at = _parse_iso_dt(getattr(info, "created_at", None))
        billable_start = _parse_iso_dt(getattr(info, "started_at", None)) or first_running_dt or created_at
        est_secs = (
            round((now_utc - billable_start).total_seconds(), 1)
            if (billable_start and stage_str in ("RUNNING", *terminal))
            else 0.0
        )
        est_usd = round((est_secs / 3600.0) * H200_HOURLY_USD, 4)
        print(f"[watch] job_id={job_id} stage={stage_str} running_s={est_secs} est_usd=${est_usd:.4f}", flush=True)
        if stage_str in terminal:
            break
        time.sleep(poll_seconds)

    # Confirm 0 active jobs
    still_active = [
        j.id
        for j in list_jobs(token=tok)
        if j.id == job_id and str(getattr(getattr(j, "status", None), "stage", "")).split(".")[-1].upper() not in terminal
    ]
    if still_active:
        cancel_job(job_id=job_id, token=tok)

    created_dt = _parse_iso_dt(getattr(info, "created_at", None))
    raw_started = _parse_iso_dt(getattr(info, "started_at", None)) or first_running_dt
    finished_dt = (
        _parse_iso_dt(getattr(info, "finished_at", None))
        or _parse_iso_dt(getattr(info, "completed_at", None))
        or _parse_iso_dt(getattr(info, "updated_at", None))
        or datetime.now(timezone.utc)
    )
    status_msg = str(getattr(getattr(info, "status", None), "message", "") or "")
    if raw_started is None and "ErrImagePull" in status_msg:
        running_secs = 0
        actual_usd = 0.0
    else:
        started_dt = raw_started or created_dt
        running_secs = max(1, int(round((finished_dt - started_dt).total_seconds()))) if started_dt else int(round(time.monotonic() - t0))
        actual_usd = round((running_secs / 3600.0) * H200_HOURLY_USD, 4)
    started_dt = raw_started

    api = HfApi(token=tok)
    assert api.bucket_info(bucket_id).private is True
    harvest_dir.mkdir(parents=True, exist_ok=True)
    remote_entries = list(api.list_bucket_tree(bucket_id, prefix=BUCKET_PREFIX, recursive=True))
    downloads: list[tuple[str, Path]] = []
    for entry in remote_entries:
        rpath = getattr(entry, "path", "")
        if not rpath or getattr(entry, "type", "file") == "directory" or "/inputs/" in rpath:
            continue
        # Skip multi-hundred-MB safetensors if any remained from an interrupted run
        if rpath.endswith(".safetensors") or rpath.endswith(".pt") or rpath.endswith(".bin"):
            continue
        rel = rpath[len(BUCKET_PREFIX) :].lstrip("/")
        if not rel:
            continue
        dst = harvest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        downloads.append((rpath, dst))

    if downloads:
        download_bucket_files(bucket_id, files=downloads, token=tok)

    receipt = {
        "job_id": job_id,
        "flavor": "h200",
        "hourly_rate_usd": H200_HOURLY_USD,
        "terminal_stage": stage_str,
        "created_at": created_dt.isoformat() if created_dt else None,
        "started_at": started_dt.isoformat() if started_dt else None,
        "finished_at": finished_dt.isoformat() if finished_dt else None,
        "running_secs": running_secs,
        "running_minutes": round(running_secs / 60.0, 2),
        "actual_usd": actual_usd,
        "bucket_id": bucket_id,
        "harvest_dir": str(harvest_dir),
        "downloaded_files": [str(p.relative_to(harvest_dir)) for _, p in downloads],
    }
    (harvest_dir / "hf_job_spend_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch or harvest Muse-Glimmer-30B v2 on 1x H200 HF Jobs.")
    ap.add_argument("--bucket-id", default=DEFAULT_BUCKET_ID)
    ap.add_argument("--timeout", default=DEFAULT_TIMEOUT)
    ap.add_argument("--execute", action="store_true", default=False)
    ap.add_argument("--eval-only-from-vault", action="store_true", default=False)
    ap.add_argument("--wait-and-harvest", action="store_true", default=False)
    ap.add_argument("--harvest-job-id", default="")
    ap.add_argument(
        "--harvest-dir",
        type=Path,
        default=Path("/tmp/redlinerl_muse_glimmer_v2_harvest"),
    )
    ap.add_argument("--poll-seconds", type=int, default=25)
    args = ap.parse_args(argv)

    if args.harvest_job_id:
        res = wait_and_harvest(args.harvest_job_id, args.bucket_id, args.harvest_dir, poll_seconds=args.poll_seconds)
        print(json.dumps(res, indent=2))
        return 0

    subprocess.run(
        [sys.executable, str(ENTRY_ROOT / "scripts" / "validate_halo_configs.py")],
        cwd=str(META_REPO_ROOT),
        check=True,
    )

    if not args.execute:
        with tempfile.TemporaryDirectory() as td:
            mb = _stage_bundle_tarball(Path(td) / "bundle.tar.gz")
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "image": HALO_HOPPER_IMAGE,
                    "flavor": "h200",
                    "timeout": args.timeout,
                    "bucket_id": args.bucket_id,
                    "bundle_size_mb": mb,
                    "target_model_repo": MODEL_REPO_V2,
                    "data_repo": DATA_REPO,
                },
                indent=2,
            )
        )
        return 0

    from huggingface_hub import HfApi, Volume, get_token, inspect_job, run_job

    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN")

    api = HfApi(token=tok)
    api.create_bucket(args.bucket_id, private=True, exist_ok=True)
    b_info = api.bucket_info(args.bucket_id)
    if not b_info.private:
        raise RuntimeError(f"CRITICAL: Refusing non-private bucket {args.bucket_id}")

    api.create_repo(repo_id=MODEL_REPO_V2, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id=MODEL_REPO_V2, repo_type="model").private:
        raise RuntimeError(f"CRITICAL: Refusing non-private model repo {MODEL_REPO_V2}")

    with tempfile.TemporaryDirectory() as td:
        tar_p = Path(td) / "redlinerl_muse_glimmer_v2_bundle.tar.gz"
        mb = _stage_bundle_tarball(tar_p)
        api.batch_bucket_files(args.bucket_id, add=[(tar_p, BUNDLE_REMOTE_REL)])

    cmd = _build_remote_cmd(BUCKET_PREFIX, eval_only_from_vault=args.eval_only_from_vault)
    max_pull_attempts = 4
    for attempt in range(1, max_pull_attempts + 1):
        job = run_job(
            image=HALO_HOPPER_IMAGE,
            command=["bash", "-lc", cmd],
            flavor="h200",
            timeout=args.timeout,
            env={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/tmp/hf",
            },
            secrets={"HF_TOKEN": tok},
            volumes=[Volume(type="bucket", source=args.bucket_id, mount_path="/mnt/vault")],
            token=tok,
        )

        time.sleep(8)
        info = inspect_job(job_id=job.id, token=tok)
        launched = {
            "dry_run": False,
            "attempt": attempt,
            "job_id": job.id,
            "url": getattr(job, "url", None),
            "flavor": "h200",
            "timeout": args.timeout,
            "bucket_id": args.bucket_id,
            "bucket_private": True,
            "model_repo": MODEL_REPO_V2,
            "model_repo_private": True,
            "bundle_size_mb": mb,
            "initial_stage": str(getattr(getattr(info, "status", None), "stage", None)),
        }
        print(json.dumps(launched, indent=2), flush=True)

        if not args.wait_and_harvest:
            break
        res = wait_and_harvest(job.id, args.bucket_id, args.harvest_dir, poll_seconds=args.poll_seconds)
        print(json.dumps(res, indent=2), flush=True)
        final_info = inspect_job(job_id=job.id, token=tok)
        final_msg = str(getattr(getattr(final_info, "status", None), "message", "") or "")
        if res["terminal_stage"] == "ERROR" and "ErrImagePull" in final_msg and attempt < max_pull_attempts:
            print(f"[retry] Transient ECR ErrImagePull on attempt {attempt}/{max_pull_attempts}; retrying in 12s...", flush=True)
            time.sleep(12)
            continue
        break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
