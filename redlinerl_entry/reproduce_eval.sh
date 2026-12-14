#!/usr/bin/env bash
# Reproduction script for White Circle Halo Competition judges (track: ft-mistral).
# Evaluates Base `mistralai/Ministral-3-8B-Instruct-2512-BF16` and Post-Trained `RedlineRL-Ministral-8B` v4 LoRA adapter
# on held-out unseen-template `RedlineRL` clauses.
#
# CLI flags & `--flag=value` aliases (CLI flags take precedence over env vars, then defaults):
#   --full                                        Evaluate full 90-item held-out test split across 3 seeds (42,43,44)
#   --model / --base-model <id_or_path>           Base model ID OR PEFT LoRA adapter repo/path (auto-detected!)
#   --revision / --base-revision <sha>            Base model revision SHA (env: REDLINERL_EVAL_REVISION)
#   --adapter / --adapter-dir / --adapter-repo / --checkpoint <id_or_path>
#                                                 PEFT LoRA adapter repo ID or local path (env: REDLINERL_EVAL_ADAPTER)
#   --seed / --seeds <csv>                        Comma-separated evaluation seed(s) (env: REDLINERL_EVAL_SEEDS)
#   --fresh-seed <int>                            Synthesize unseen 4-gate verified RedlineRL holdout clauses (Judge Step 2)
#   --eval-file <path>                            JSONL split path to evaluate (env: REDLINERL_EVAL_FILE; default: test.jsonl)
#   --max-items <int>                             Items to evaluate; 0 = full split (env: REDLINERL_EVAL_MAX_ITEMS)
#   --batch-size <int>                            Inference batch size (env: REDLINERL_EVAL_BATCH_SIZE; default: 45)
#   --out-dir / --output-dir <path>               Output directory outside repo tree (default: ${TMPDIR:-/tmp}/redlinerl_ministral3_reproduce)
#   --oracle-smoke                                Force CPU deterministic baseline + gold oracle smoke verification
#   --base-only                                   Evaluate Base model only (explicit opt-out of adapter evaluation)
#
# Fails closed (`exit 1`) in GPU mode if the v4 adapter cannot be resolved locally or from Hugging Face Hub.
# Writes all outputs strictly outside the repository tree (${TMPDIR:-/tmp}).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/redlinerl_entry/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}/redlinerl_entry"
else
  ENTRY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

CLI_FULL=0
CLI_ORACLE_SMOKE=0
CLI_BASE_ONLY=0
SKIP_BASE=0
CLI_MODEL=""
CLI_MODEL_EXPLICIT=0
CLI_REVISION=""
CLI_ADAPTER=""
CLI_ADAPTER_EXPLICIT=0
CLI_SEEDS=""
CLI_EVAL_FILE=""
CLI_FRESH_SEED="${REDLINERL_FRESH_SEED:-}"
CLI_FRESH_TEMPLATES="${REDLINERL_FRESH_TEMPLATES:-6}"
CLI_MAX_ITEMS=""
CLI_BATCH_SIZE=""
CLI_OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full)
      CLI_FULL=1
      shift
      ;;
    --oracle-smoke|--cpu-smoke|--cpu-oracle|--cpu-preflight)
      CLI_ORACLE_SMOKE=1
      shift
      ;;
    --base-only)
      CLI_BASE_ONLY=1
      shift
      ;;
    --model|--base-model)
      CLI_MODEL="$2"
      CLI_MODEL_EXPLICIT=1
      shift 2
      ;;
    --model=*|--base-model=*)
      CLI_MODEL="${1#*=}"
      CLI_MODEL_EXPLICIT=1
      shift
      ;;
    --revision|--base-revision)
      CLI_REVISION="$2"
      shift 2
      ;;
    --revision=*|--base-revision=*)
      CLI_REVISION="${1#*=}"
      shift
      ;;
    --adapter|--adapter-dir|--adapter-repo|--checkpoint)
      CLI_ADAPTER="$2"
      CLI_ADAPTER_EXPLICIT=1
      shift 2
      ;;
    --adapter=*|--adapter-dir=*|--adapter-repo=*|--checkpoint=*)
      CLI_ADAPTER="${1#*=}"
      CLI_ADAPTER_EXPLICIT=1
      shift
      ;;
    --seeds|--seed)
      CLI_SEEDS="$2"
      shift 2
      ;;
    --seeds=*|--seed=*)
      CLI_SEEDS="${1#*=}"
      shift
      ;;
    --fresh-seed)
      CLI_FRESH_SEED="$2"
      shift 2
      ;;
    --fresh-seed=*)
      CLI_FRESH_SEED="${1#*=}"
      shift
      ;;
    --fresh-templates)
      CLI_FRESH_TEMPLATES="$2"
      shift 2
      ;;
    --fresh-templates=*)
      CLI_FRESH_TEMPLATES="${1#*=}"
      shift
      ;;
    --eval-file)
      CLI_EVAL_FILE="$2"
      shift 2
      ;;
    --eval-file=*)
      CLI_EVAL_FILE="${1#*=}"
      shift
      ;;
    --max-items)
      CLI_MAX_ITEMS="$2"
      shift 2
      ;;
    --max-items=*)
      CLI_MAX_ITEMS="${1#*=}"
      shift
      ;;
    --batch-size)
      CLI_BATCH_SIZE="$2"
      shift 2
      ;;
    --batch-size=*)
      CLI_BATCH_SIZE="${1#*=}"
      shift
      ;;
    --out-dir|--output-dir)
      CLI_OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*|--output-dir=*)
      CLI_OUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      sed -n '2,/^set -euo pipefail/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

DEFAULT_SEEDS="42"
DEFAULT_MAX_ITEMS="30"
if [[ "${CLI_FULL}" == "1" ]]; then
  DEFAULT_SEEDS="42,43,44"
  DEFAULT_MAX_ITEMS="0"
fi

OUT_DIR="${CLI_OUT_DIR:-${TMPDIR:-/tmp}/redlinerl_ministral3_reproduce}"
mkdir -p "${OUT_DIR}"

HALO_ROOT="$(cd "${ENTRY_ROOT}/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${HALO_ROOT}:${ENTRY_ROOT}:/workspace:${PYTHONPATH:-}"

PINNED_BASE_MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
PINNED_BASE_REV="fb3313d27dd71163eb24636a1845883489b542f2"
MODEL_TARGET="${CLI_MODEL:-${REDLINERL_EVAL_MODEL:-${PINNED_BASE_MODEL}}}"
MODEL_REV="${CLI_REVISION:-${REDLINERL_EVAL_REVISION:-${PINNED_BASE_REV}}}"
ADAPTER_TARGET="${CLI_ADAPTER:-${REDLINERL_EVAL_ADAPTER:-}}"

if [[ "${ADAPTER_TARGET}" == "none" || "${ADAPTER_TARGET}" == "NONE" ]]; then
  CLI_BASE_ONLY=1
  ADAPTER_TARGET=""
fi

# Smart --model <X> PEFT LoRA vs Base auto-detection
if [[ "${CLI_MODEL_EXPLICIT}" == "1" ]]; then
  MODEL_DETECT_JSON="$(python3 - "${MODEL_TARGET}" "${PINNED_BASE_MODEL}" <<'PY'
import json
from pathlib import Path
import re
import sys

raw_target, pinned_base = sys.argv[1], sys.argv[2]

def sanitize_base(base_val: str | None) -> str:
    b = (base_val or "").strip()
    if not b:
        return pinned_base
    if b.startswith(("/", ".")) or "/tmp/" in b or "merged" in b.lower():
        if Path(b).is_dir() and (Path(b) / "config.json").is_file():
            return b
        return pinned_base
    return b

p = Path(raw_target)
cand_dirs = [
    p,
    p / "v4_combined_adapter_lora",
    p / "v3_combined_adapter_lora",
    p / "ministral3-8b-redlinerl-lora",
]
if p.is_dir():
    ckpts = sorted(
        [c for c in p.glob("checkpoint-*") if (c / "adapter_config.json").is_file()],
        key=lambda c: int(c.name.split("-")[-1]) if c.name.split("-")[-1].isdigit() else 0,
        reverse=True,
    )
    cand_dirs.extend(ckpts)

for d in cand_dirs:
    cfg_p = d / "adapter_config.json"
    if d.is_dir() and cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        print(json.dumps({
            "kind": "lora",
            "base_model": sanitize_base(cfg.get("base_model_name_or_path")),
            "adapter_target": str(d),
        }))
        raise SystemExit(0)

if raw_target != pinned_base and not p.exists() and re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", raw_target):
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
        try:
            cfg_file = Path(hf_hub_download(repo_id=raw_target, repo_type="model", filename="adapter_config.json"))
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            print(json.dumps({
                "kind": "lora",
                "base_model": sanitize_base(cfg.get("base_model_name_or_path")),
                "adapter_target": raw_target,
            }))
            raise SystemExit(0)
        except EntryNotFoundError:
            pass
        except RepositoryNotFoundError as exc:
            raise SystemExit(f"ERROR: Hugging Face model repository not found or inaccessible: {raw_target} ({exc})")
    except SystemExit:
        raise
    except Exception:
        pass

print(json.dumps({"kind": "base", "base_model": raw_target, "adapter_target": ""}))
PY
)"
  DETECT_KIND="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["kind"])' "${MODEL_DETECT_JSON}")"
  if [[ "${DETECT_KIND}" == "lora" ]]; then
    MODEL_TARGET="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["base_model"])' "${MODEL_DETECT_JSON}")"
    if [[ "${CLI_ADAPTER_EXPLICIT}" != "1" ]]; then
      ADAPTER_TARGET="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["adapter_target"])' "${MODEL_DETECT_JSON}")"
    fi
    SKIP_BASE=1
    echo "[Model Routing] Detected PEFT LoRA checkpoint on --model -> base=${MODEL_TARGET}, adapter=${ADAPTER_TARGET} (adapter-only pass)."
  elif [[ "${CLI_ADAPTER_EXPLICIT}" != "1" && "${CLI_BASE_ONLY}" != "1" ]]; then
    CLI_BASE_ONLY=1
    ADAPTER_TARGET=""
    echo "[Model Routing] Detected base model on --model without --adapter -> base=${MODEL_TARGET} (base-only pass)."
  fi
fi

if [[ "${MODEL_TARGET}" != "${PINNED_BASE_MODEL}" && -z "${CLI_REVISION}" ]]; then
  MODEL_REV="main"
fi

if [[ -n "${CLI_FRESH_SEED}" ]]; then
  FRESH_EVAL_PATH="${OUT_DIR}/fresh_redlinerl_seed_${CLI_FRESH_SEED}.jsonl"
  echo "[Fresh Holdout] Synthesizing unseen 4-gate verified RedlineRL clauses (fresh_seed=${CLI_FRESH_SEED}, templates=${CLI_FRESH_TEMPLATES}) -> ${FRESH_EVAL_PATH}..."
  python3 "${ENTRY_ROOT}/scripts/build_benchmark.py" \
    --fresh-seed "${CLI_FRESH_SEED}" \
    --fresh-templates "${CLI_FRESH_TEMPLATES}" \
    --fresh-out "${FRESH_EVAL_PATH}" > "${OUT_DIR}/fresh_holdout_manifest.json"
  CLI_EVAL_FILE="${FRESH_EVAL_PATH}"
fi

EVAL_FILE="${CLI_EVAL_FILE:-${REDLINERL_EVAL_FILE:-${ENTRY_ROOT}/data/redlinerl_bench/test.jsonl}}"
EVAL_SEEDS="${CLI_SEEDS:-${REDLINERL_EVAL_SEEDS:-${DEFAULT_SEEDS}}}"
MAX_ITEMS="${CLI_MAX_ITEMS:-${REDLINERL_EVAL_MAX_ITEMS:-${DEFAULT_MAX_ITEMS}}}"
DATA_REPO="${REDLINERL_DATA_REPO:-narcolepticchicken/litil-clause-redliner-ministral-data}"

if [[ ! -f "${EVAL_FILE}" ]]; then
  SPLIT_BASENAME="$(basename "${EVAL_FILE}")"
  echo "[0/4] Local eval file ${EVAL_FILE} not found locally; fetching redlinerl_bench/${SPLIT_BASENAME} via ensure_hf_datasets.py..."
  if EVAL_FETCHED="$(python3 "${ENTRY_ROOT}/scripts/ensure_hf_datasets.py" \
       --repo-id "${DATA_REPO}" \
       --keys "redlinerl_bench/${SPLIT_BASENAME}" \
       --output-dir "${OUT_DIR}/hf_data" \
       --print-path-for "redlinerl_bench/${SPLIT_BASENAME}" 2>/dev/null)" && [[ -f "${EVAL_FETCHED}" ]]; then
    EVAL_FILE="${EVAL_FETCHED}"
  elif [[ "${CLI_ORACLE_SMOKE}" == "1" && -f "${ENTRY_ROOT}/data/redlinerl_bench/smoke_synthetic_fixture.jsonl" ]]; then
    echo "[0/4] Offline --oracle-smoke mode: falling back to committed 5-row smoke_synthetic_fixture.jsonl..."
    EVAL_FILE="${ENTRY_ROOT}/data/redlinerl_bench/smoke_synthetic_fixture.jsonl"
  else
    echo "ERROR: Failed to resolve or download evaluation JSONL split (${SPLIT_BASENAME}) from ${DATA_REPO}." >&2
    exit 1
  fi
fi

echo "[1/4] Validating Halo 1.3.0 SFT & OfflineGRPO YAML recipes..."
python3 "${ENTRY_ROOT}/scripts/validate_halo_configs.py" > "${OUT_DIR}/halo_config_validation.json"

echo "[2/4] Verifying zero-leakage split invariants and 4-gate negation-polarity verifier unit tests..."
python3 -m unittest discover -s "${ENTRY_ROOT}/tests" > "${OUT_DIR}/verifier_unit_tests.txt" 2>&1

if [[ "${CLI_ORACLE_SMOKE}" == "0" ]] && python3 -c "import torch, halo; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  BATCH_SZ="${CLI_BATCH_SIZE:-${REDLINERL_EVAL_BATCH_SIZE:-45}}"
  MAX_NEW_TOK="${REDLINERL_EVAL_MAX_NEW_TOKENS:-1024}"
  MULTI_GPU_FLAG=""
  if [[ "${REDLINERL_AUTO_MULTI_GPU:-1}" == "1" ]]; then
    MULTI_GPU_FLAG="--auto-multi-gpu"
  fi

  TRAIN_OUT_DEFAULT="${REDLINERL_TRAIN_OUT:-${TMPDIR:-/tmp}/redlinerl_ministral3_v4_train}"

  if [[ "${CLI_BASE_ONLY}" == "0" ]]; then
    if [[ -z "${ADAPTER_TARGET}" ]]; then
      if [[ -f "${TRAIN_OUT_DEFAULT}/v4_combined_adapter_lora/adapter_model.safetensors" ]]; then
        ADAPTER_TARGET="${TRAIN_OUT_DEFAULT}/v4_combined_adapter_lora"
      elif [[ -f "/tmp/redlinerl_ministral3_v4_train/v4_combined_adapter_lora/adapter_model.safetensors" ]]; then
        ADAPTER_TARGET="/tmp/redlinerl_ministral3_v4_train/v4_combined_adapter_lora"
      elif [[ -f "${TRAIN_OUT_DEFAULT}/v3_combined_adapter_lora/adapter_model.safetensors" ]]; then
        ADAPTER_TARGET="${TRAIN_OUT_DEFAULT}/v3_combined_adapter_lora"
      elif [[ -f "${ENTRY_ROOT}/checkpoints/ministral3-8b-redlinerl-lora/adapter_model.safetensors" ]]; then
        ADAPTER_TARGET="${ENTRY_ROOT}/checkpoints/ministral3-8b-redlinerl-lora"
      elif [[ -f "/mnt/halo/checkpoints/ministral3-8b-redlinerl-lora/adapter_model.safetensors" ]]; then
        ADAPTER_TARGET="/mnt/halo/checkpoints/ministral3-8b-redlinerl-lora"
      elif python3 -c "import os; from huggingface_hub import get_token, model_info; model_info('narcolepticchicken/litil-clause-redliner-ministral-8b', token=os.environ.get('HF_TOKEN') or get_token())" >/dev/null 2>&1; then
        ADAPTER_TARGET="narcolepticchicken/litil-clause-redliner-ministral-8b"
      fi
    else
      # Validate explicit local path or Hub repo ID upfront so we fail closed before spending GPU cycles
      if [[ -d "${ADAPTER_TARGET}" ]]; then
        if [[ -f "${ADAPTER_TARGET}/v4_combined_adapter_lora/adapter_model.safetensors" ]]; then
          ADAPTER_TARGET="${ADAPTER_TARGET}/v4_combined_adapter_lora"
        elif [[ ! -f "${ADAPTER_TARGET}/adapter_model.safetensors" ]]; then
          echo "ERROR: Local adapter directory '${ADAPTER_TARGET}' is missing adapter_model.safetensors." >&2
          exit 1
        fi
      elif ! python3 - "${ADAPTER_TARGET}" <<'PY' >/dev/null 2>&1
import os, sys
from pathlib import Path
from huggingface_hub import get_token, model_info
target = sys.argv[1]
if Path(target).exists():
    raise SystemExit(0 if (Path(target) / "adapter_model.safetensors").exists() else 1)
tok = os.environ.get("HF_TOKEN") or get_token()
model_info(target, token=tok)
PY
      then
        echo "ERROR: Could not resolve adapter '${ADAPTER_TARGET}' locally or on Hugging Face Hub (check path or HF_TOKEN)." >&2
        exit 1
      fi
    fi

    if [[ -z "${ADAPTER_TARGET}" ]]; then
      echo "ERROR: Could not resolve RedlineRL v4 LoRA adapter at '${TRAIN_OUT_DEFAULT}/v4_combined_adapter_lora' or Hub repo 'narcolepticchicken/litil-clause-redliner-ministral-8b'. Run scripts/reproduce_train.sh first, pass --adapter-dir / --adapter-repo, or export HF_TOKEN." >&2
      exit 1
    fi
  fi

  if [[ "${SKIP_BASE}" != "1" ]]; then
    echo "[3/4] Evaluating Base ${MODEL_TARGET} (eval_file=${EVAL_FILE}, max_items=${MAX_ITEMS}, seeds=${EVAL_SEEDS}) -> ${OUT_DIR}/eval_ministral3_base.json..."
    python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
      --base-model "${MODEL_TARGET}" \
      --revision "${MODEL_REV}" \
      --eval-file "${EVAL_FILE}" \
      --max-items "${MAX_ITEMS}" \
      --batch-size "${BATCH_SZ}" \
      --max-new-tokens "${MAX_NEW_TOK}" \
      --seeds "${EVAL_SEEDS}" \
      --temperature 0.6 \
      ${MULTI_GPU_FLAG} \
      --output "${OUT_DIR}/eval_ministral3_base.json"
  else
    echo "[3/4] Skipping Base pass (--model pointed directly to PEFT LoRA adapter)."
  fi

  if [[ "${CLI_BASE_ONLY}" == "0" ]]; then
    echo "[4/4] Evaluating Post-Trained RedlineRL-Ministral-8B v4 Adapter (${ADAPTER_TARGET}) -> ${OUT_DIR}/eval_redlinerl_ministral3.json..."
    python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
      --base-model "${MODEL_TARGET}" \
      --revision "${MODEL_REV}" \
      --adapter-dir "${ADAPTER_TARGET}" \
      --eval-file "${EVAL_FILE}" \
      --max-items "${MAX_ITEMS}" \
      --batch-size "${BATCH_SZ}" \
      --max-new-tokens "${MAX_NEW_TOK}" \
      --seeds "${EVAL_SEEDS}" \
      --temperature 0.6 \
      ${MULTI_GPU_FLAG} \
      --output "${OUT_DIR}/eval_redlinerl_ministral3.json"
  else
    echo "[4/4] --base-only requested; skipping post-trained adapter evaluation."
  fi
elif [[ "${CLI_ORACLE_SMOKE}" == "0" ]]; then
  echo "ERROR: Fail-closed abort — GPU model evaluation requires a working CUDA GPU and Halo runtime (pass --oracle-smoke for explicit CPU oracle preflight)." >&2
  exit 1
else
  echo "[3/4] Host CPU preflight (--oracle-smoke): verifying baseline & oracle separation -> ${OUT_DIR}/eval_oracle_smoke.json..."
  python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
    --eval-file "${EVAL_FILE}" \
    --max-items "${MAX_ITEMS}" \
    --seeds "${EVAL_SEEDS}" \
    --oracle-smoke \
    --output "${OUT_DIR}/eval_oracle_smoke.json"
  echo "[4/4] Verifying 20-prompt general non-regression suite -> ${OUT_DIR}/general_self_test.json..."
  python3 "${ENTRY_ROOT}/scripts/eval_general_non_regression.py" --self-test > "${OUT_DIR}/general_self_test.json"
fi
