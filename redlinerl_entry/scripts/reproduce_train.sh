#!/usr/bin/env bash
# End-to-end `meta-models/Muse-Glimmer-30B` (`ft-meta`) RedlineRL v2 two-stage training pipeline:
#   0. Automatic dataset resolution via `ensure_hf_datasets.py` from `narcolepticchicken/litil-clause-redliner-muse-data`
#      into `${TRAIN_OUT}/hf_data` (or deterministic leak-free regeneration from `train.jsonl` if offline)
#   1. Stage-1 Compact Surgical LoRA SFT (`scripts/training/sft.py`, LoRA r=16, alpha=32, 3 epochs, lr=1.0e-4, bf16)
#   2. Streaming BF16 adapter merge (`scripts/after_training/merge_peft_adapters.py --streaming`)
#   3. Stage-2 Conservative-KL 1:1 Length-Matched Near-Miss Offline DAPO (`scripts/training/grpo/offline.py`,
#      LoRA r=16, alpha=32, kl_beta=0.10, lr=2.0e-5, 1.0 epoch)
#   4. Exact QR/SVD rank-additive LoRA composition (`combine_peft_lora_adapters.py --method qr_svd` -> r=32, alpha=64)
#   5. Optional full 3-seed (42,43,44) evaluation sweep (`REDLINERL_RUN_FULL_EVAL=1`).
# Writes all training checkpoints and temporary files strictly outside the repository tree
# (${TMPDIR:-/tmp}) per Halo Competition repository rules.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HALO_ROOT="${HALO_ROOT:-$(cd "${ENTRY_ROOT}/.." && pwd)}"
if [[ ! -f "${HALO_ROOT}/scripts/training/grpo/offline.py" ]]; then
  HALO_ROOT="/workspace"
fi

TRAIN_OUT="${REDLINERL_TRAIN_OUT:-${TMPDIR:-/tmp}/redlinerl_muse_glimmer_v2_train}"
DATA_REPO="${REDLINERL_DATA_REPO:-narcolepticchicken/litil-clause-redliner-muse-data}"
TRAIN_SEED="${REDLINERL_TRAIN_SEED:-}"
DRY_RUN="${REDLINERL_TRAIN_DRY_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) TRAIN_SEED="$2"; shift 2 ;;
    --seed=*) TRAIN_SEED="${1#*=}"; shift ;;
    --out-dir|--output-dir) TRAIN_OUT="$2"; shift 2 ;;
    --out-dir=*|--output-dir=*) TRAIN_OUT="${1#*=}"; shift ;;
    --data-repo|--train-data-repo) DATA_REPO="$2"; shift 2 ;;
    --data-repo=*|--train-data-repo=*) DATA_REPO="${1#*=}"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help)
      sed -n '2,/^set -euo pipefail/s/^# \{0,1\}//p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

apply_yaml_seed_override() {
  local yaml_path="$1"
  local seed_val="$2"
  if [[ -z "${seed_val}" ]]; then
    return 0
  fi
  python3 - "${yaml_path}" "${seed_val}" <<'PY'
from pathlib import Path
import re
import sys

p = Path(sys.argv[1])
seed_val = int(sys.argv[2])
txt = p.read_text(encoding="utf-8")
if re.search(r"^seed\s*:", txt, flags=re.M):
    txt = re.sub(r"^seed\s*:.*$", f"seed: {seed_val}", txt, flags=re.M)
else:
    txt = txt.rstrip() + f"\nseed: {seed_val}\n"
p.write_text(txt, encoding="utf-8")
PY
}

HF_DATA_DIR="${TRAIN_OUT}/hf_data"
mkdir -p "${TRAIN_OUT}" "${HF_DATA_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${HALO_ROOT}:${ENTRY_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

TPL_PATH="${HALO_ROOT}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
if [[ ! -f "${TPL_PATH}" && -f "${ENTRY_ROOT}/../jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" ]]; then
  TPL_PATH="${ENTRY_ROOT}/../jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[Preflight] Validating ft-meta Halo 1.3.0 YAML recipes (seed=${TRAIN_SEED:-42}, out=${TRAIN_OUT})..."
  python3 "${ENTRY_ROOT}/scripts/validate_halo_configs.py" > "${TRAIN_OUT}/halo_config_validation.json"
  sed -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|${TPL_PATH}|" \
      "${ENTRY_ROOT}/configs/halo/sft_muse_glimmer_30b_redlinerl_v2_lora.yaml" > "${TRAIN_OUT}/sft_v2.resolved.yaml"
  sed -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|${TPL_PATH}|" \
      "${ENTRY_ROOT}/configs/halo/offline_grpo_muse_glimmer_30b_redlinerl_v2_lora.yaml" > "${TRAIN_OUT}/grpo_v2.resolved.yaml"
  apply_yaml_seed_override "${TRAIN_OUT}/sft_v2.resolved.yaml" "${TRAIN_SEED}"
  apply_yaml_seed_override "${TRAIN_OUT}/grpo_v2.resolved.yaml" "${TRAIN_SEED}"
  echo "[Preflight OK] Ready for Muse-Glimmer-30B v2 training -> ${TRAIN_OUT}"
  echo "FINAL_ADAPTER_DIR=${TRAIN_OUT}/v2_combined_adapter_lora"
  exit 0
fi

SFT_DATA="${REDLINERL_SFT_DATA:-${ENTRY_ROOT}/data/halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl}"
DAPO_DATA="${REDLINERL_DAPO_DATA:-${ENTRY_ROOT}/data/halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl}"
VAL_DATA="${ENTRY_ROOT}/data/redlinerl_bench/val.jsonl"
TEST_DATA="${ENTRY_ROOT}/data/redlinerl_bench/test.jsonl"

if [[ ! -f "${SFT_DATA}" || ! -f "${DAPO_DATA}" || ! -f "${VAL_DATA}" || ! -f "${TEST_DATA}" ]]; then
  echo "[0/5] Fetching leak-free Muse-Glimmer-30B v2 training & benchmark splits via ensure_hf_datasets.py..."
  if python3 "${ENTRY_ROOT}/scripts/ensure_hf_datasets.py" \
       --repo-id "${DATA_REPO}" \
       --keys "train,val,test,sft_v2,dapo_v2" \
       --output-dir "${HF_DATA_DIR}" >/dev/null; then
    SFT_DATA="${HF_DATA_DIR}/halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl"
    DAPO_DATA="${HF_DATA_DIR}/halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl"
    VAL_DATA="${HF_DATA_DIR}/redlinerl_bench/val.jsonl"
    TEST_DATA="${HF_DATA_DIR}/redlinerl_bench/test.jsonl"
  else
    echo "[0/5] Hub fetch unavailable; regenerating leak-free v2 SFT & DAPO splits into ${TRAIN_OUT}..."
    python3 "${ENTRY_ROOT}/scripts/build_benchmark.py" --output-dir "${HF_DATA_DIR}/redlinerl_bench"
    VAL_DATA="${HF_DATA_DIR}/redlinerl_bench/val.jsonl"
    TEST_DATA="${HF_DATA_DIR}/redlinerl_bench/test.jsonl"
    python3 "${ENTRY_ROOT}/scripts/build_muse_glimmer_v2_sft_and_dapo.py" \
      --train-jsonl "${HF_DATA_DIR}/redlinerl_bench/train.jsonl" \
      --val-jsonl "${VAL_DATA}" \
      --test-jsonl "${TEST_DATA}" \
      --sft-output "${TRAIN_OUT}/redlinerl_muse_glimmer_v2_sft_train.jsonl" \
      --dapo-output "${TRAIN_OUT}/redlinerl_muse_glimmer_v2_dapo.jsonl" \
      --audit-output "${TRAIN_OUT}/redlinerl_muse_glimmer_v2_dataset_audit.json"
    SFT_DATA="${TRAIN_OUT}/redlinerl_muse_glimmer_v2_sft_train.jsonl"
    DAPO_DATA="${TRAIN_OUT}/redlinerl_muse_glimmer_v2_dapo.jsonl"
  fi
fi

sed -e "s|redlinerl_entry/data/halo_sft/redlinerl_muse_glimmer_v2_sft_train.jsonl|${SFT_DATA}|" \
    -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|${TPL_PATH}|" \
    "${ENTRY_ROOT}/configs/halo/sft_muse_glimmer_30b_redlinerl_v2_lora.yaml" > "${TRAIN_OUT}/sft_v2.resolved.yaml"
apply_yaml_seed_override "${TRAIN_OUT}/sft_v2.resolved.yaml" "${TRAIN_SEED}"

sed -e "s|redlinerl_entry/data/halo_offline_grpo/redlinerl_muse_glimmer_v2_dapo.jsonl|${DAPO_DATA}|" \
    -e "s|jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja|${TPL_PATH}|" \
    "${ENTRY_ROOT}/configs/halo/offline_grpo_muse_glimmer_30b_redlinerl_v2_lora.yaml" > "${TRAIN_OUT}/grpo_v2.resolved.yaml"
apply_yaml_seed_override "${TRAIN_OUT}/grpo_v2.resolved.yaml" "${TRAIN_SEED}"

SEED_CLI_ARGS=()
if [[ -n "${TRAIN_SEED}" ]]; then
  SEED_CLI_ARGS=(--seed="${TRAIN_SEED}")
fi

echo "[1/5] Stage 1: Halo 1.3.0 Compact Surgical SFT Warmup (Muse-Glimmer-30B LoRA r=16, alpha=32, 3 epochs, lr=1e-4)..."
python3 "${HALO_ROOT}/scripts/training/sft.py" \
  "${TRAIN_OUT}/sft_v2.resolved.yaml" \
  "${SEED_CLI_ARGS[@]}" \
  --output_dir="${TRAIN_OUT}/sft_out" \
  --overwrite_output_dir=true \
  --report_to=none

SFT_CKPT="$(python3 - "${TRAIN_OUT}/sft_out" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
ckpts = sorted(
    [p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
    key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    reverse=True,
)
print(ckpts[0] if ckpts else root)
PY
)"

echo "[2/5] Streaming BF16 Merge of Stage-1 LoRA into ${TRAIN_OUT}/stage1_merged..."
python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir="${SFT_CKPT}" \
  --output_dir="${TRAIN_OUT}/stage1_merged" \
  --base_revision=1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --streaming

echo "[3/5] Stage 2: Halo 1.3.0 Conservative-KL 1:1 Near-Miss Offline DAPO (r=16, alpha=32, kl_beta=0.10, lr=2e-5, 1 epoch)..."
python3 "${HALO_ROOT}/scripts/training/grpo/offline.py" \
  "${TRAIN_OUT}/grpo_v2.resolved.yaml" \
  "${SEED_CLI_ARGS[@]}" \
  --model_name_or_path="${TRAIN_OUT}/stage1_merged" \
  --model_revision=main \
  --output_dir="${TRAIN_OUT}/grpo_out" \
  --overwrite_output_dir=true \
  --report_to=none

GRPO_CKPT="$(python3 - "${TRAIN_OUT}/grpo_out" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
ckpts = sorted(
    [p for p in root.glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()],
    key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    reverse=True,
)
print(ckpts[0] if ckpts else root)
PY
)"
rm -rf "${TRAIN_OUT}/stage1_merged"

EXPORT_DIR="${TRAIN_OUT}/v2_combined_adapter_lora"
echo "[4/5] Exact QR/SVD Rank-Additive LoRA Composition (r=16 + r=16 -> r=32, alpha=64) -> ${EXPORT_DIR}..."
python3 "${ENTRY_ROOT}/scripts/combine_peft_lora_adapters.py" \
  --sft-adapter-dir "${SFT_CKPT}" \
  --grpo-adapter-dir "${GRPO_CKPT}" \
  --method qr_svd \
  --base-model-id "meta-models/Muse-Glimmer-30B" \
  --output-dir "${EXPORT_DIR}"
echo "FINAL_ADAPTER_DIR=${EXPORT_DIR}"

if [[ "${REDLINERL_RUN_FULL_EVAL:-0}" == "1" ]]; then
  echo "[5/5] Running full 3-seed (42,43,44) val & test evaluations + 20-prompt general check..."
  python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
    --adapter-dir "${EXPORT_DIR}" \
    --eval-file "${VAL_DATA}" \
    --seeds "42,43,44" \
    --batch-size 20 \
    --output "${TRAIN_OUT}/eval_muse_glimmer_v2_val_3seed.json"

  python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
    --adapter-dir "${EXPORT_DIR}" \
    --eval-file "${TEST_DATA}" \
    --seeds "42,43,44" \
    --batch-size 30 \
    --output "${TRAIN_OUT}/eval_muse_glimmer_v2_test_3seed.json"

  python3 "${ENTRY_ROOT}/scripts/eval_general_non_regression.py" \
    --compare-adapter "${EXPORT_DIR}" \
    --output "${TRAIN_OUT}/eval_general_muse_glimmer_v2.json"
else
  echo "[5/5] Training complete. Set REDLINERL_RUN_FULL_EVAL=1 to run the full 3-seed evaluation sweep automatically."
fi
