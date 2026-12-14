#!/usr/bin/env bash
# Evaluation reproduction script for White Circle Halo Competition judges (track: ft-meta).
# Evaluates Base `meta-models/Muse-Glimmer-30B` and Post-Trained `narcolepticchicken/litil-clause-redliner-muse-glimmer-30b`
# LoRA adapter on held-out unseen-template `RedlineRL` clauses (`REDLINERL_EVAL_MAX_ITEMS=30`,
# `REDLINERL_EVAL_SEEDS=42` by default for quick checks; pass `--full` as in `finetune.eval_command`
# to default to `REDLINERL_EVAL_MAX_ITEMS=0` and `REDLINERL_EVAL_SEEDS=42,43,44` without clobbering
# caller environment exports or CLI flags).
# Downloads missing evaluation JSONLs from `narcolepticchicken/litil-clause-redliner-muse-data` into ${OUT_DIR}
# and writes all outputs strictly outside the repository tree (${TMPDIR:-/tmp}).
#
# Judge Environment & CLI Overrides:
#   REDLINERL_EVAL_MODEL     / --model, --base-model <repo_or_path> (auto-detects PEFT LoRA vs base!)
#   REDLINERL_EVAL_ADAPTER   / --adapter, --adapter-dir, --adapter-repo, --checkpoint <dir_or_repo|none>
#   REDLINERL_EVAL_SEEDS     / --seed, --seeds <csv_seeds>
#   REDLINERL_FRESH_SEED     / --fresh-seed <int> (Judge Step 2 unseen holdout generator)
#   REDLINERL_EVAL_MAX_ITEMS / --max-items <int>
#   REDLINERL_EVAL_FILE      / --eval-file <jsonl_path>
#   REDLINERL_DATA_REPO      / --eval-data-repo <hf_repo>
#   --out-dir, --output-dir <path>
#   --full                   Default max-items=0 and seeds=42,43,44 unless env/CLI overrides are set
#   --base-only              Evaluate only Base model (skip adapter pass)
#   --oracle-smoke           Run deterministic CPU oracle/baseline check without CUDA
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/redlinerl_entry/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}/redlinerl_entry"
else
  ENTRY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

OUT_DIR="${REDLINERL_EVAL_OUT_DIR:-${TMPDIR:-/tmp}/redlinerl_reproduce}"
TRAIN_OUT_DIR="${REDLINERL_TRAIN_OUT:-${TMPDIR:-/tmp}/redlinerl_muse_glimmer_v2_train}"
mkdir -p "${OUT_DIR}"

HALO_ROOT="$(cd "${ENTRY_ROOT}/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${HALO_ROOT}:${ENTRY_ROOT}:/workspace:${PYTHONPATH:-}"

FULL_MODE=0
BASE_ONLY=0
SKIP_BASE=0
ORACLE_SMOKE="${REDLINERL_ORACLE_SMOKE:-0}"
CLI_MODEL=""
CLI_MODEL_EXPLICIT=0
CLI_REV=""
CLI_ADAPTER=""
CLI_ADAPTER_EXPLICIT=0
CLI_ADAPTER_REPO=""
CLI_DATA_REPO=""
CLI_EVAL_FILE=""
CLI_FRESH_SEED="${REDLINERL_FRESH_SEED:-}"
CLI_FRESH_TEMPLATES="${REDLINERL_FRESH_TEMPLATES:-6}"
CLI_SEEDS=""
CLI_MAX_ITEMS=""
CLI_BATCH_SZ=""
CLI_MAX_NEW_TOK=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) FULL_MODE=1; shift ;;
    --base-only) BASE_ONLY=1; shift ;;
    --oracle-smoke|--cpu-smoke|--cpu-oracle|--cpu-preflight) ORACLE_SMOKE=1; shift ;;
    --model|--base-model) CLI_MODEL="$2"; CLI_MODEL_EXPLICIT=1; shift 2 ;;
    --model=*|--base-model=*) CLI_MODEL="${1#*=}"; CLI_MODEL_EXPLICIT=1; shift ;;
    --revision|--base-revision) CLI_REV="$2"; shift 2 ;;
    --revision=*|--base-revision=*) CLI_REV="${1#*=}"; shift ;;
    --adapter|--adapter-dir|--checkpoint) CLI_ADAPTER="$2"; CLI_ADAPTER_EXPLICIT=1; shift 2 ;;
    --adapter=*|--adapter-dir=*|--checkpoint=*) CLI_ADAPTER="${1#*=}"; CLI_ADAPTER_EXPLICIT=1; shift ;;
    --adapter-repo) CLI_ADAPTER_REPO="$2"; CLI_ADAPTER_EXPLICIT=1; shift 2 ;;
    --adapter-repo=*) CLI_ADAPTER_REPO="${1#*=}"; CLI_ADAPTER_EXPLICIT=1; shift ;;
    --eval-data-repo) CLI_DATA_REPO="$2"; shift 2 ;;
    --eval-data-repo=*) CLI_DATA_REPO="${1#*=}"; shift ;;
    --eval-file) CLI_EVAL_FILE="$2"; shift 2 ;;
    --eval-file=*) CLI_EVAL_FILE="${1#*=}"; shift ;;
    --fresh-seed) CLI_FRESH_SEED="$2"; shift 2 ;;
    --fresh-seed=*) CLI_FRESH_SEED="${1#*=}"; shift ;;
    --fresh-templates) CLI_FRESH_TEMPLATES="$2"; shift 2 ;;
    --fresh-templates=*) CLI_FRESH_TEMPLATES="${1#*=}"; shift ;;
    --seeds|--seed) CLI_SEEDS="$2"; shift 2 ;;
    --seeds=*|--seed=*) CLI_SEEDS="${1#*=}"; shift ;;
    --max-items) CLI_MAX_ITEMS="$2"; shift 2 ;;
    --max-items=*) CLI_MAX_ITEMS="${1#*=}"; shift ;;
    --batch-size) CLI_BATCH_SZ="$2"; shift 2 ;;
    --batch-size=*) CLI_BATCH_SZ="${1#*=}"; shift ;;
    --max-new-tokens) CLI_MAX_NEW_TOK="$2"; shift 2 ;;
    --max-new-tokens=*) CLI_MAX_NEW_TOK="${1#*=}"; shift ;;
    --out-dir|--output-dir) OUT_DIR="$2"; mkdir -p "${OUT_DIR}"; shift 2 ;;
    --out-dir=*|--output-dir=*) OUT_DIR="${1#*=}"; mkdir -p "${OUT_DIR}"; shift ;;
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

if [[ "${FULL_MODE}" == "1" ]]; then
  DEFAULT_SEEDS="42,43,44"
  DEFAULT_MAX_ITEMS="0"
else
  DEFAULT_SEEDS="42"
  DEFAULT_MAX_ITEMS="30"
fi

PINNED_BASE_MODEL="meta-models/Muse-Glimmer-30B"
PINNED_BASE_REV="1297fd7dfeac4598948a5d15886968435c81c2b7"
MODEL_TARGET="${CLI_MODEL:-${REDLINERL_EVAL_MODEL:-${PINNED_BASE_MODEL}}}"
MODEL_REV="${CLI_REV:-${REDLINERL_EVAL_REVISION:-${PINNED_BASE_REV}}}"
EVAL_SEEDS="${CLI_SEEDS:-${REDLINERL_EVAL_SEEDS:-${DEFAULT_SEEDS}}}"
MAX_ITEMS="${CLI_MAX_ITEMS:-${REDLINERL_EVAL_MAX_ITEMS:-${DEFAULT_MAX_ITEMS}}}"
BATCH_SZ="${CLI_BATCH_SZ:-${REDLINERL_EVAL_BATCH_SIZE:-30}}"
MAX_NEW_TOK="${CLI_MAX_NEW_TOK:-${REDLINERL_EVAL_MAX_NEW_TOKENS:-1536}}"
ADAPTER_TARGET="${CLI_ADAPTER:-${REDLINERL_EVAL_ADAPTER:-}}"
ADAPTER_REPO="${CLI_ADAPTER_REPO:-${REDLINERL_ADAPTER_REPO:-narcolepticchicken/litil-clause-redliner-muse-glimmer-30b}}"
EVAL_DATA_REPO="${CLI_DATA_REPO:-${REDLINERL_DATA_REPO:-narcolepticchicken/litil-clause-redliner-muse-data}}"
EXPLICIT_EVAL_FILE="${CLI_EVAL_FILE:-${REDLINERL_EVAL_FILE:-}}"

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
    p / "v2_combined_adapter_lora",
    p / "muse-glimmer-30b-redlinerl-lora",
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
  elif [[ "${CLI_ADAPTER_EXPLICIT}" != "1" && "${BASE_ONLY}" != "1" ]]; then
    BASE_ONLY=1
    ADAPTER_TARGET=""
    echo "[Model Routing] Detected base model on --model without --adapter -> base=${MODEL_TARGET} (base-only pass)."
  fi
fi

if [[ "${MODEL_TARGET}" != "${PINNED_BASE_MODEL}" && -z "${CLI_REV}" ]]; then
  MODEL_REV="main"
fi

if [[ -n "${CLI_FRESH_SEED}" ]]; then
  FRESH_EVAL_PATH="${OUT_DIR}/fresh_redlinerl_seed_${CLI_FRESH_SEED}.jsonl"
  echo "[Fresh Holdout] Synthesizing unseen 4-gate verified RedlineRL clauses (fresh_seed=${CLI_FRESH_SEED}, templates=${CLI_FRESH_TEMPLATES}) -> ${FRESH_EVAL_PATH}..."
  python3 "${ENTRY_ROOT}/scripts/build_benchmark.py" \
    --fresh-seed "${CLI_FRESH_SEED}" \
    --fresh-templates "${CLI_FRESH_TEMPLATES}" \
    --fresh-out "${FRESH_EVAL_PATH}" > "${OUT_DIR}/fresh_holdout_manifest.json"
  EXPLICIT_EVAL_FILE="${FRESH_EVAL_PATH}"
fi

EVAL_FILE="${EXPLICIT_EVAL_FILE:-${ENTRY_ROOT}/data/redlinerl_bench/test.jsonl}"

if [[ "${ADAPTER_TARGET}" == "none" || "${ADAPTER_TARGET}" == "NONE" ]]; then
  BASE_ONLY=1
  ADAPTER_TARGET=""
fi

if [[ -n "${EXPLICIT_EVAL_FILE}" && ! -f "${EXPLICIT_EVAL_FILE}" ]]; then
  echo "ERROR: Explicit evaluation file does not exist: ${EXPLICIT_EVAL_FILE}" >&2
  exit 1
fi

if [[ ! -f "${EVAL_FILE}" ]]; then
  SPLIT_BASENAME="$(basename "${EVAL_FILE}")"
  echo "[0/4] Local eval file ${EVAL_FILE} not found locally; fetching redlinerl_bench/${SPLIT_BASENAME} via ensure_hf_datasets.py..."
  if RESOLVED_TEST="$(python3 "${ENTRY_ROOT}/scripts/ensure_hf_datasets.py" \
       --repo-id "${EVAL_DATA_REPO}" \
       --keys "redlinerl_bench/${SPLIT_BASENAME}" \
       --output-dir "${OUT_DIR}/eval_data" \
       --print-path-for "redlinerl_bench/${SPLIT_BASENAME}" 2>/dev/null)" && [[ -f "${RESOLVED_TEST}" ]]; then
    EVAL_FILE="${RESOLVED_TEST}"
  elif [[ "${ORACLE_SMOKE}" == "1" && -f "${ENTRY_ROOT}/data/redlinerl_bench/smoke_synthetic_fixture.jsonl" ]]; then
    echo "[0/4] Offline --oracle-smoke mode: falling back to committed 5-row smoke_synthetic_fixture.jsonl..."
    EVAL_FILE="${ENTRY_ROOT}/data/redlinerl_bench/smoke_synthetic_fixture.jsonl"
  else
    echo "ERROR: Evaluation split not found locally (${EVAL_FILE}) or on Hugging Face Hub (${EVAL_DATA_REPO}). Failing closed." >&2
    exit 1
  fi
fi

echo "[1/4] Validating Halo 1.3.0 OfflineGRPO YAML recipe..."
python3 "${ENTRY_ROOT}/scripts/validate_halo_configs.py" > "${OUT_DIR}/halo_config_validation.json"

echo "[2/4] Verifying zero-leakage split invariants and 4-gate verifier unit tests..."
python3 -m unittest discover -s "${ENTRY_ROOT}/tests" > "${OUT_DIR}/verifier_unit_tests.txt" 2>&1

resolve_adapter_dir() {
  local target="$1"
  local repo_fallback="$2"
  if [[ -n "${target}" ]]; then
    if [[ -d "${target}" && -f "${target}/adapter_model.safetensors" ]]; then
      echo "${target}"
      return 0
    elif [[ -d "${target}" && -f "${target}/v2_combined_adapter_lora/adapter_model.safetensors" ]]; then
      echo "${target}/v2_combined_adapter_lora"
      return 0
    elif [[ -d "${target}" && -f "${target}/muse-glimmer-30b-redlinerl-lora/adapter_model.safetensors" ]]; then
      echo "${target}/muse-glimmer-30b-redlinerl-lora"
      return 0
    elif [[ "${target}" != /* && "${target}" != .* && "${target}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
      python3 - "${target}" "${OUT_DIR}/checkpoints/${target//\//__}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
Path(dest).parent.mkdir(parents=True, exist_ok=True)
resolved = Path(snapshot_download(repo_id=repo_id, repo_type="model", local_dir=dest))
if not (resolved / "adapter_model.safetensors").is_file():
    raise RuntimeError(f"Missing adapter_model.safetensors in {resolved}")
print(str(resolved))
PY
      return $?
    fi
    return 1
  fi

  local cand
  for cand in \
    "${TRAIN_OUT_DIR}/v2_combined_adapter_lora" \
    "/tmp/muse_v2_out/v2_combined_adapter_lora" \
    "${TRAIN_OUT_DIR}/muse-glimmer-30b-redlinerl-lora" \
    "${ENTRY_ROOT}/checkpoints/muse-glimmer-30b-redlinerl-lora"; do
    if [[ -f "${cand}/adapter_model.safetensors" ]]; then
      echo "${cand}"
      return 0
    fi
  done

  python3 - "${repo_fallback}" "${OUT_DIR}/checkpoints/litil-clause-redliner-muse-glimmer-30b" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
Path(dest).parent.mkdir(parents=True, exist_ok=True)
resolved = Path(snapshot_download(repo_id=repo_id, repo_type="model", local_dir=dest))
if not (resolved / "adapter_model.safetensors").is_file():
    raise RuntimeError(f"Missing adapter_model.safetensors in {resolved}")
print(str(resolved))
PY
}

if [[ "${ORACLE_SMOKE}" == "1" ]]; then
  echo "[3/4] Deterministic CPU oracle & baseline verification (--oracle-smoke, max_items=${MAX_ITEMS}, seeds=${EVAL_SEEDS}) -> ${OUT_DIR}/eval_oracle_smoke.json..."
  python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
    --eval-file "${EVAL_FILE}" \
    --max-items "${MAX_ITEMS}" \
    --seeds "${EVAL_SEEDS}" \
    --oracle-smoke \
    --output "${OUT_DIR}/eval_oracle_smoke.json"
  echo "[4/4] Verifying 20-prompt general non-regression suite -> ${OUT_DIR}/general_self_test.json..."
  python3 "${ENTRY_ROOT}/scripts/eval_general_non_regression.py" --self-test > "${OUT_DIR}/general_self_test.json"
  exit 0
fi

if python3 -c "import torch, halo; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  RESOLVED_ADAPTER=""
  if [[ "${BASE_ONLY}" != "1" ]]; then
    if ! RESOLVED_ADAPTER="$(resolve_adapter_dir "${ADAPTER_TARGET}" "${ADAPTER_REPO}")"; then
      echo "ERROR: Post-trained RedlineRL adapter (${ADAPTER_TARGET:-${ADAPTER_REPO}}) not found locally and could not be downloaded from Hugging Face Hub. Failing closed (pass --base-only or --oracle-smoke to skip adapter)." >&2
      exit 1
    fi
  fi

  MULTI_GPU_FLAG=""
  if [[ "${REDLINERL_AUTO_MULTI_GPU:-1}" == "1" ]]; then
    MULTI_GPU_FLAG="--auto-multi-gpu"
  fi

  if [[ "${SKIP_BASE}" != "1" ]]; then
    echo "[3/4] Evaluating Base ${MODEL_TARGET} (max_items=${MAX_ITEMS}, seeds=${EVAL_SEEDS}) -> ${OUT_DIR}/eval_muse_glimmer_base.json..."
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
      --output "${OUT_DIR}/eval_muse_glimmer_base.json"
  else
    echo "[3/4] Skipping Base pass (--model pointed directly to PEFT LoRA adapter)."
  fi

  if [[ "${BASE_ONLY}" != "1" ]]; then
    echo "[4/4] Evaluating Post-Trained RedlineRL-Glimmer-30B Adapter (${RESOLVED_ADAPTER}) -> ${OUT_DIR}/eval_redlinerl_muse_glimmer.json..."
    python3 "${ENTRY_ROOT}/scripts/eval_redlinerl.py" \
      --base-model "${MODEL_TARGET}" \
      --revision "${MODEL_REV}" \
      --adapter-dir "${RESOLVED_ADAPTER}" \
      --eval-file "${EVAL_FILE}" \
      --max-items "${MAX_ITEMS}" \
      --batch-size "${BATCH_SZ}" \
      --max-new-tokens "${MAX_NEW_TOK}" \
      --seeds "${EVAL_SEEDS}" \
      --temperature 0.6 \
      ${MULTI_GPU_FLAG} \
      --output "${OUT_DIR}/eval_redlinerl_muse_glimmer.json"
  else
    echo "[4/4] Skipped adapter pass (--base-only)."
  fi
else
  echo "ERROR: CUDA GPU and Halo runtime are required to evaluate ${MODEL_TARGET} (pass --oracle-smoke for host CPU oracle preflight). Failing closed." >&2
  exit 1
fi
