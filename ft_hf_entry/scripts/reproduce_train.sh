#!/usr/bin/env bash
# End-to-end Halo 1.3.0 training pipeline for `Qwen/Qwen3-8B` (`ft-hf` 5-category v6 leak-free verifier).
# Runs Stage 1 SFT (3 epochs, BF16 LoRA r=64, alpha=128, max_length=8192) ->
# Stage 1b BF16 base merge onto `Qwen/Qwen3-8B` (`--base_revision=b968826d9c46dd6066d109eabc6255188de91218`) ->
# Stage 2 Offline GRPO v6 (2 epochs, dapo + reinforce + z_norm, kl_beta=0.06, lr=1.2e-5, LoRA r=16, alpha=32) ->
# Stage 3 exact rank-additive block-matrix `torch.cat` combination into standalone r=80, alpha=160 PEFT adapter.
# Downloads `sft_train.jsonl` and `offline_grpo_train.jsonl` from `narcolepticchicken/litil-clause-verifier-data`
# into ${WORK_DIR}/data if absent locally, fails closed (`exit 1`) on any missing split, and writes all
# checkpoints/outputs strictly outside the repository tree.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTRY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HALO_ROOT="${HALO_ROOT:-$(cd "${ENTRY_ROOT}/.." && pwd)}"
if [[ ! -f "${HALO_ROOT}/scripts/training/sft.py" ]]; then
  HALO_ROOT="/workspace"
fi

WORK_DIR="${CARVEOUT_HF_TRAIN_OUT:-${TMPDIR:-/tmp}/carveout_ft_hf_train}"
TRAIN_DATA_REPO="${CARVEOUT_HF_TRAIN_DATA_REPO:-narcolepticchicken/litil-clause-verifier-data}"
TRAIN_SEED="${CARVEOUT_HF_TRAIN_SEED:-}"
DRY_RUN="${CARVEOUT_HF_TRAIN_DRY_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) TRAIN_SEED="$2"; shift 2 ;;
    --seed=*) TRAIN_SEED="${1#*=}"; shift ;;
    --out-dir|--output-dir) WORK_DIR="$2"; shift 2 ;;
    --out-dir=*|--output-dir=*) WORK_DIR="${1#*=}"; shift ;;
    --train-data-repo) TRAIN_DATA_REPO="$2"; shift 2 ;;
    --train-data-repo=*) TRAIN_DATA_REPO="${1#*=}"; shift ;;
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

SFT_OUT="${WORK_DIR}/sft_v6_lora"
SFT_MERGED="${WORK_DIR}/sft_v6_merged_bf16"
GRPO_OUT="${WORK_DIR}/grpo_v6_lora"
COMBINED_OUT="${WORK_DIR}/carveout-qwen3-8b-v6-lora"
mkdir -p "${WORK_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${HALO_ROOT}:${ENTRY_ROOT}:${PYTHONPATH:-}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[Preflight] Validating ft-hf Halo 1.3.0 YAML recipes (seed=${TRAIN_SEED:-42}, out=${WORK_DIR})..."
  python3 "${ENTRY_ROOT}/scripts/validate_halo_configs.py" > "${WORK_DIR}/halo_config_validation.json"
  cp "${ENTRY_ROOT}/configs/halo/sft_qwen3_8b_5axis_v6_lora.yaml" "${WORK_DIR}/sft_qwen3_8b_5axis_v6_lora.resolved.yaml"
  cp "${ENTRY_ROOT}/configs/halo/offline_grpo_qwen3_8b_5axis_v6_lora.yaml" "${WORK_DIR}/offline_grpo_qwen3_8b_5axis_v6_lora.resolved.yaml"
  apply_yaml_seed_override "${WORK_DIR}/sft_qwen3_8b_5axis_v6_lora.resolved.yaml" "${TRAIN_SEED}"
  apply_yaml_seed_override "${WORK_DIR}/offline_grpo_qwen3_8b_5axis_v6_lora.resolved.yaml" "${TRAIN_SEED}"
  echo "[Preflight OK] Ready for Qwen3-8B v6 training -> ${WORK_DIR}"
  echo "FINAL_ADAPTER_DIR=${COMBINED_OUT}"
  exit 0
fi

if [[ -n "${CARVEOUT_FT_HF_DATA_DIR:-}" ]]; then
  FT_HF_DATA_TARGET="${CARVEOUT_FT_HF_DATA_DIR}"
elif [[ -f "${ENTRY_ROOT}/data/halo_5axis_qwen3_v6/sft_train.jsonl" && -f "${ENTRY_ROOT}/data/halo_5axis_qwen3_v6/offline_grpo_train.jsonl" ]]; then
  FT_HF_DATA_TARGET="${ENTRY_ROOT}/data"
else
  FT_HF_DATA_TARGET="${WORK_DIR}/data"
fi
if [[ ! -f "${FT_HF_DATA_TARGET}/halo_5axis_qwen3_v6/sft_train.jsonl" || ! -f "${FT_HF_DATA_TARGET}/halo_5axis_qwen3_v6/offline_grpo_train.jsonl" ]]; then
  echo "[Data] Hydrating ft-hf training splits from ${TRAIN_DATA_REPO} into ${FT_HF_DATA_TARGET}..."
  python3 "${ENTRY_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${FT_HF_DATA_TARGET}" --repo-id "${TRAIN_DATA_REPO}" --profile train
fi

resolve_train_jsonl() {
  local local_path="$1"
  local primary_remote="$2"
  local fallback_remote="${3:-}"
  if [[ -f "${local_path}" && -s "${local_path}" ]]; then
    echo "${local_path}"
    return 0
  fi
  python3 - "${TRAIN_DATA_REPO}" "${WORK_DIR}/data" "${primary_remote}" "${fallback_remote}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download

repo_id, dest_dir, primary_fn, fallback_fn = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
Path(dest_dir).mkdir(parents=True, exist_ok=True)
last_err = None
for remote_fn in (primary_fn, fallback_fn):
    if not remote_fn:
        continue
    try:
        resolved = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=remote_fn, local_dir=dest_dir))
        if resolved.is_file() and resolved.stat().st_size > 0:
            print(str(resolved))
            raise SystemExit(0)
    except Exception as exc:
        last_err = exc
raise RuntimeError(f"Fail-closed: unable to download '{primary_fn}' from dataset '{repo_id}': {last_err}")
PY
}

SFT_DATA="$(resolve_train_jsonl "${FT_HF_DATA_TARGET}/halo_5axis_qwen3_v6/sft_train.jsonl" "halo_5axis_qwen3_v6/sft_train.jsonl" "sft_train.jsonl")"
GRPO_DATA="$(resolve_train_jsonl "${FT_HF_DATA_TARGET}/halo_5axis_qwen3_v6/offline_grpo_train.jsonl" "halo_5axis_qwen3_v6/offline_grpo_train.jsonl" "offline_grpo_train.jsonl")"

sed "s|data/halo_5axis_qwen3_v6/sft_train.jsonl|${SFT_DATA}|" \
  "${ENTRY_ROOT}/configs/halo/sft_qwen3_8b_5axis_v6_lora.yaml" > "${WORK_DIR}/sft_qwen3_8b_5axis_v6_lora.resolved.yaml"
apply_yaml_seed_override "${WORK_DIR}/sft_qwen3_8b_5axis_v6_lora.resolved.yaml" "${TRAIN_SEED}"

sed "s|data/halo_5axis_qwen3_v6/offline_grpo_train.jsonl|${GRPO_DATA}|" \
  "${ENTRY_ROOT}/configs/halo/offline_grpo_qwen3_8b_5axis_v6_lora.yaml" > "${WORK_DIR}/offline_grpo_qwen3_8b_5axis_v6_lora.resolved.yaml"
apply_yaml_seed_override "${WORK_DIR}/offline_grpo_qwen3_8b_5axis_v6_lora.resolved.yaml" "${TRAIN_SEED}"

SEED_CLI_ARGS=()
if [[ -n "${TRAIN_SEED}" ]]; then
  SEED_CLI_ARGS=(--seed="${TRAIN_SEED}")
fi

echo "[1/4] Stage 1: Halo 1.3.0 SFT v6 (3 epochs, r=64, alpha=128, max_length=8192) -> ${SFT_OUT}..."
python3 "${HALO_ROOT}/scripts/training/sft.py" \
  "${WORK_DIR}/sft_qwen3_8b_5axis_v6_lora.resolved.yaml" \
  "${SEED_CLI_ARGS[@]}" \
  --output_dir="${SFT_OUT}" \
  --overwrite_output_dir=true \
  --report_to=none

SFT_CKPT="$(python3 -c "from pathlib import Path; c = sorted(Path('${SFT_OUT}').glob('checkpoint-*'), key=lambda p: p.stat().st_mtime, reverse=True); print(c[0] if c else '${SFT_OUT}')")"

echo "[2/4] Stage 1b: Merging SFT LoRA into BF16 base weights (revision b968826d9c46dd6066d109eabc6255188de91218) -> ${SFT_MERGED}..."
python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir="${SFT_CKPT}" \
  --output_dir="${SFT_MERGED}" \
  --base_revision=b968826d9c46dd6066d109eabc6255188de91218 \
  --dtype=bfloat16 \
  --device_map=cuda:0

echo "[3/4] Stage 2: Halo 1.3.0 Offline GRPO v6 (2 epochs, dapo + reinforce + z_norm, kl_beta=0.06, lr=1.2e-5, r=16, alpha=32) -> ${GRPO_OUT}..."
python3 "${HALO_ROOT}/scripts/training/grpo/offline.py" \
  "${WORK_DIR}/offline_grpo_qwen3_8b_5axis_v6_lora.resolved.yaml" \
  "${SEED_CLI_ARGS[@]}" \
  --model_name_or_path="${SFT_MERGED}" \
  --output_dir="${GRPO_OUT}" \
  --overwrite_output_dir=true \
  --report_to=none

GRPO_CKPT="$(python3 -c "from pathlib import Path; c = sorted(Path('${GRPO_OUT}').glob('checkpoint-*'), key=lambda p: p.stat().st_mtime, reverse=True); print(c[0] if c else '${GRPO_OUT}')")"

echo "[4/4] Combining SFT (r=64, alpha=128) + GRPO (r=16, alpha=32) LoRA into standalone r=80, alpha=160 adapter -> ${COMBINED_OUT}..."
python3 "${ENTRY_ROOT}/scripts/combine_peft_lora_adapters.py" \
  --sft-adapter-dir "${SFT_CKPT}" \
  --grpo-adapter-dir "${GRPO_CKPT}" \
  --base-model-id "Qwen/Qwen3-8B" \
  --output-dir "${COMBINED_OUT}"
rm -rf "${SFT_MERGED}"
echo "[Done] Standalone r=80, alpha=160 Qwen3-8B v6 LoRA adapter written to ${COMBINED_OUT}"
echo "FINAL_ADAPTER_DIR=${COMBINED_OUT}"
