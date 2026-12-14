#!/usr/bin/env bash
# Evaluation reproduction script for White Circle Halo Competition judges (track: ft-hf).
# Bootstraps pinned z3-solver==4.13.3.0 inside clean Halo 1.3.0 containers if absent (Discord FAQ #84),
# validates Halo 1.3.0 YAML recipes, runs formal Z3 + enumerator 5-axis verifier and contest audit
# guard unit tests, verifies crawled real-vendor policy pairs with Z3, and (when CUDA is present and
# --cpu-preflight was not passed) evaluates Base `Qwen/Qwen3-8B` vs Post-Trained
# `narcolepticchicken/litil-clause-verifier-qwen3-8b` across `real_world_blind`, `dev`, and `val`
# with `--seeds 42,43,44 --temperature 0.6 --require-z3` in a single cached model load per side.
#
# Resolves missing evaluation JSONLs/bundles from `narcolepticchicken/litil-clause-verifier-data`
# (with FAQ #95 public URL pointer rebuild fallback via `scripts/rebuild_from_public_urls.py`),
# fails closed (`exit 1`) if any required dataset or adapter cannot be loaded (never silently skips
# adapter evaluation unless `--base-only` or `--cpu-preflight` was explicitly requested), and writes
# all outputs strictly outside the repository tree (${TMPDIR:-/tmp}).
#
# Judge CLI & Environment Overrides (Discord FAQ #82 — supports both `--flag val` and `--flag=val`):
#   --base-model / --model <repo_or_path>       Base model ID/path OR PEFT LoRA adapter dir/repo (auto-detected!)
#   --adapter-dir / --adapter / --checkpoint    Local LoRA directory OR HF Hub repo ID (`owner/repo`)
#   --adapter-repo <hf_repo_id>                 HF Hub LoRA adapter repo (default: narcolepticchicken/litil-clause-verifier-qwen3-8b)
#   --seed / --seeds <csv_seeds>                Comma-separated evaluation seed(s) (default: 42,43,44)
#   --fresh-seed <int>                          Generate brand-new unseen Z3-verified 5-category holdout items (Judge Step 2)
#   --eval-file <jsonl_path>                    Evaluate a single specific JSONL split
#   --eval-data-repo <hf_repo_id>               HF Hub evaluation dataset repo (default: narcolepticchicken/litil-clause-verifier-data)
#   --temperature <float>                       Sampling temperature (default: 0.6)
#   --backend <auto|vllm|transformers>          Inference backend (default: auto)
#   --batch-size <int> / --max-tokens <int> / --tensor-parallel-size <int> / --max-model-len <int>
#   --dev-file / --val-file / --blind-file / --bundles-file / --out-dir / --output-dir
#   --full                                      Require full GPU evaluation (fail closed if no GPU)
#   --base-only                                 Explicitly evaluate Base model only (skip post-trained adapter)
#   --cpu-preflight                             Run CPU config/verifier/Z3 preflight only (exit 0 without GPU)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/ft_hf_entry/scripts" ]]; then
  ENTRY_ROOT="${SCRIPT_DIR}/ft_hf_entry"
else
  ENTRY_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

OUT_DIR="${CARVEOUT_HF_OUT_DIR:-${TMPDIR:-/tmp}/carveout_ft_hf_reproduce}"
mkdir -p "${OUT_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${ENTRY_ROOT}:${PYTHONPATH:-}"

PINNED_BASE_MODEL="Qwen/Qwen3-8B"
BASE_MODEL="${CARVEOUT_HF_BASE_MODEL:-${PINNED_BASE_MODEL}}"
BACKEND="${CARVEOUT_HF_BACKEND:-auto}"
EVAL_SEEDS="${CARVEOUT_HF_SEEDS:-42,43,44}"
EVAL_TEMP="${CARVEOUT_HF_TEMPERATURE:-0.6}"
BATCH_SZ="${CARVEOUT_HF_BATCH_SIZE:-32}"
MAX_TOK="${CARVEOUT_HF_MAX_TOKENS:-2048}"
TENSOR_PARALLEL="${CARVEOUT_HF_TP_SIZE:-1}"
MAX_MODEL_LEN="${CARVEOUT_HF_MAX_MODEL_LEN:-16384}"
ADAPTER_TARGET="${CARVEOUT_HF_ADAPTER_DIR:-}"
ADAPTER_REPO="${CARVEOUT_HF_ADAPTER_REPO:-narcolepticchicken/litil-clause-verifier-qwen3-8b}"
EVAL_DATA_REPO="${CARVEOUT_HF_EVAL_DATA_REPO:-narcolepticchicken/litil-clause-verifier-data}"
SPLIT_DEV="${CARVEOUT_HF_DEV_FILE:-${ENTRY_ROOT}/data/policy_boxes_5axis_dev.jsonl}"
SPLIT_VAL="${CARVEOUT_HF_VAL_FILE:-${ENTRY_ROOT}/data/policy_boxes_5axis_val.jsonl}"
SPLIT_BLIND="${CARVEOUT_HF_BLIND_FILE:-${ENTRY_ROOT}/data/real_world_blind_5axis.jsonl}"
BUNDLES_FILE="${CARVEOUT_HF_BUNDLES_FILE:-${ENTRY_ROOT}/artifacts/flagship_clean_bundles.json}"
POINTERS_FILE="${ENTRY_ROOT}/data/public_vendor_url_pointers.json"
SINGLE_EVAL_FILE="${CARVEOUT_HF_EVAL_FILE:-}"
FRESH_SEED="${CARVEOUT_HF_FRESH_SEED:-}"
FRESH_ITEMS_PER_CAT="${CARVEOUT_HF_FRESH_ITEMS_PER_CAT:-12}"
BASE_ONLY="${CARVEOUT_HF_BASE_ONLY:-0}"
SKIP_BASE=0
CLI_MODEL_EXPLICIT=0
CPU_PREFLIGHT_ONLY=0
FULL_GPU_REQUIRED=0
EXPLICIT_ADAPTER_REQUESTED=0
if [[ -n "${ADAPTER_TARGET}" ]]; then
  EXPLICIT_ADAPTER_REQUESTED=1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-model|--model) BASE_MODEL="$2"; CLI_MODEL_EXPLICIT=1; shift 2 ;;
    --base-model=*|--model=*) BASE_MODEL="${1#*=}"; CLI_MODEL_EXPLICIT=1; shift ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --backend=*) BACKEND="${1#*=}"; shift ;;
    --seeds|--seed) EVAL_SEEDS="$2"; shift 2 ;;
    --seeds=*|--seed=*) EVAL_SEEDS="${1#*=}"; shift ;;
    --fresh-seed) FRESH_SEED="$2"; shift 2 ;;
    --fresh-seed=*) FRESH_SEED="${1#*=}"; shift ;;
    --fresh-items-per-cat|--items-per-cat) FRESH_ITEMS_PER_CAT="$2"; shift 2 ;;
    --fresh-items-per-cat=*|--items-per-cat=*) FRESH_ITEMS_PER_CAT="${1#*=}"; shift ;;
    --eval-file) SINGLE_EVAL_FILE="$2"; shift 2 ;;
    --eval-file=*) SINGLE_EVAL_FILE="${1#*=}"; shift ;;
    --temperature) EVAL_TEMP="$2"; shift 2 ;;
    --temperature=*) EVAL_TEMP="${1#*=}"; shift ;;
    --batch-size) BATCH_SZ="$2"; shift 2 ;;
    --batch-size=*) BATCH_SZ="${1#*=}"; shift ;;
    --max-tokens) MAX_TOK="$2"; shift 2 ;;
    --max-tokens=*) MAX_TOK="${1#*=}"; shift ;;
    --tensor-parallel-size) TENSOR_PARALLEL="$2"; shift 2 ;;
    --tensor-parallel-size=*) TENSOR_PARALLEL="${1#*=}"; shift ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-model-len=*) MAX_MODEL_LEN="${1#*=}"; shift ;;
    --adapter-dir|--adapter|--checkpoint) ADAPTER_TARGET="$2"; EXPLICIT_ADAPTER_REQUESTED=1; shift 2 ;;
    --adapter-dir=*|--adapter=*|--checkpoint=*) ADAPTER_TARGET="${1#*=}"; EXPLICIT_ADAPTER_REQUESTED=1; shift ;;
    --adapter-repo) ADAPTER_REPO="$2"; EXPLICIT_ADAPTER_REQUESTED=1; shift 2 ;;
    --adapter-repo=*) ADAPTER_REPO="${1#*=}"; EXPLICIT_ADAPTER_REQUESTED=1; shift ;;
    --eval-data-repo) EVAL_DATA_REPO="$2"; shift 2 ;;
    --eval-data-repo=*) EVAL_DATA_REPO="${1#*=}"; shift ;;
    --dev-file) SPLIT_DEV="$2"; shift 2 ;;
    --dev-file=*) SPLIT_DEV="${1#*=}"; shift ;;
    --val-file) SPLIT_VAL="$2"; shift 2 ;;
    --val-file=*) SPLIT_VAL="${1#*=}"; shift ;;
    --blind-file) SPLIT_BLIND="$2"; shift 2 ;;
    --blind-file=*) SPLIT_BLIND="${1#*=}"; shift ;;
    --bundles-file) BUNDLES_FILE="$2"; shift 2 ;;
    --bundles-file=*) BUNDLES_FILE="${1#*=}"; shift ;;
    --out-dir|--output-dir) OUT_DIR="$2"; mkdir -p "${OUT_DIR}"; shift 2 ;;
    --out-dir=*|--output-dir=*) OUT_DIR="${1#*=}"; mkdir -p "${OUT_DIR}"; shift ;;
    --full) FULL_GPU_REQUIRED=1; shift ;;
    --require-z3) shift ;;
    --base-only) BASE_ONLY=1; shift ;;
    --cpu-preflight|--cpu-oracle|--oracle-smoke) CPU_PREFLIGHT_ONLY=1; shift ;;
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

# Idempotent pinned z3-solver bootstrap for clean public.ecr.aws/whitecircle/halo:hopper-1.3.0 image (Discord FAQ #84)
if ! python3 -c "import z3" >/dev/null 2>&1; then
  python3 -m pip install -q "z3-solver==4.13.3.0"
fi

if [[ "${ADAPTER_TARGET}" == "none" || "${ADAPTER_TARGET}" == "NONE" ]]; then
  BASE_ONLY=1
  ADAPTER_TARGET=""
fi

# Discord FAQ #82 smart --model <X> PEFT LoRA vs Base auto-detection
if [[ "${CLI_MODEL_EXPLICIT}" == "1" ]]; then
  MODEL_DETECT_JSON="$(python3 - "${BASE_MODEL}" "${PINNED_BASE_MODEL}" <<'PY'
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
    p / "carveout-qwen3-8b-v6-lora",
    p / "carveout-qwen3-8b-v5-lora",
    p / "carveout-qwen3-8b-v4-lora",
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
    BASE_MODEL="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["base_model"])' "${MODEL_DETECT_JSON}")"
    if [[ "${EXPLICIT_ADAPTER_REQUESTED}" != "1" ]]; then
      ADAPTER_TARGET="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["adapter_target"])' "${MODEL_DETECT_JSON}")"
      EXPLICIT_ADAPTER_REQUESTED=1
    fi
    SKIP_BASE=1
    echo "[Model Routing] Detected PEFT LoRA checkpoint on --model -> base=${BASE_MODEL}, adapter=${ADAPTER_TARGET} (adapter-only pass)."
  elif [[ "${EXPLICIT_ADAPTER_REQUESTED}" != "1" && "${BASE_ONLY}" != "1" ]]; then
    BASE_ONLY=1
    echo "[Model Routing] Detected base model on --model without --adapter -> base=${BASE_MODEL} (base-only pass)."
  fi
fi

if [[ -n "${FRESH_SEED}" ]]; then
  FRESH_EVAL_PATH="${OUT_DIR}/fresh_5axis_seed_${FRESH_SEED}.jsonl"
  echo "[Fresh Holdout] Generating unseen Z3-verified 5-category policy boxes (fresh_seed=${FRESH_SEED}, items_per_cat=${FRESH_ITEMS_PER_CAT}) -> ${FRESH_EVAL_PATH}..."
  python3 "${ENTRY_ROOT}/scripts/build_5axis_policy_boxes.py" \
    --fresh-seed "${FRESH_SEED}" \
    --items-per-cat "${FRESH_ITEMS_PER_CAT}" \
    --fresh-out "${FRESH_EVAL_PATH}" > "${OUT_DIR}/fresh_holdout_manifest.json"
  SINGLE_EVAL_FILE="${FRESH_EVAL_PATH}"
fi

download_hf_adapter_repo() {
  local repo_id="$1"
  local dest_dir="$2"
  python3 - "${repo_id}" "${dest_dir}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
Path(dest).parent.mkdir(parents=True, exist_ok=True)
resolved = Path(snapshot_download(repo_id=repo_id, repo_type="model", local_dir=dest))
if not (resolved / "adapter_model.safetensors").is_file():
    raise RuntimeError(f"Missing adapter_model.safetensors in downloaded repo {repo_id}")
print(str(resolved))
PY
}

resolve_adapter_target() {
  if [[ -n "${ADAPTER_TARGET}" ]]; then
    if [[ -d "${ADAPTER_TARGET}" ]]; then
      if [[ -f "${ADAPTER_TARGET}/adapter_model.safetensors" ]]; then
        echo "${ADAPTER_TARGET}"
        return 0
      fi
      local sub_cand
      for sub_cand in \
        "${ADAPTER_TARGET}/carveout-qwen3-8b-v6-lora" \
        "${ADAPTER_TARGET}/carveout-qwen3-8b-v5-lora"; do
        if [[ -f "${sub_cand}/adapter_model.safetensors" ]]; then
          echo "${sub_cand}"
          return 0
        fi
      done
      echo "ERROR: Local adapter directory '${ADAPTER_TARGET}' is missing adapter_model.safetensors." >&2
      return 1
    fi
    # Support HF Hub repo ID (`owner/repo`) passed to `--adapter-dir` or `--adapter`
    if [[ "${ADAPTER_TARGET}" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ && ! -e "${ADAPTER_TARGET}" ]]; then
      local slug="${ADAPTER_TARGET//\//__}"
      download_hf_adapter_repo "${ADAPTER_TARGET}" "${OUT_DIR}/checkpoints/${slug}"
      return $?
    fi
    echo "ERROR: Adapter target '${ADAPTER_TARGET}' is neither a valid local directory nor an HF repo ID (owner/repo)." >&2
    return 1
  fi

  local local_ckpt="${ENTRY_ROOT}/checkpoints/carveout-qwen3-8b-v6-lora"
  if [[ -f "${local_ckpt}/adapter_model.safetensors" ]]; then
    echo "${local_ckpt}"
    return 0
  fi

  download_hf_adapter_repo "${ADAPTER_REPO}" "${OUT_DIR}/checkpoints/carveout-qwen3-8b-v6-lora"
}

# Fail-fast validation before running test suites if --full or explicit --adapter* was passed
HAS_CUDA_INFER=0
if python3 -c "import importlib.util, torch; assert torch.cuda.is_available(); assert importlib.util.find_spec('vllm') or (importlib.util.find_spec('transformers') and importlib.util.find_spec('peft'))" >/dev/null 2>&1; then
  HAS_CUDA_INFER=1
fi

if [[ "${FULL_GPU_REQUIRED}" == "1" && "${HAS_CUDA_INFER}" != "1" && "${CPU_PREFLIGHT_ONLY}" != "1" ]]; then
  echo "ERROR: Fail-closed abort — --full requires a CUDA GPU with vllm or transformers+peft, none detected (pass --cpu-preflight for CPU preflight)." >&2
  exit 1
fi

PREVALIDATED_ADAPTER=""
if [[ "${EXPLICIT_ADAPTER_REQUESTED}" == "1" && "${BASE_ONLY}" != "1" ]]; then
  PREVALIDATED_ADAPTER="$(resolve_adapter_target)"
fi

if [[ -n "${CARVEOUT_FT_HF_DATA_DIR:-}" ]]; then
  FT_HF_DATA_TARGET="${CARVEOUT_FT_HF_DATA_DIR}"
elif [[ -f "${SPLIT_DEV}" && -f "${SPLIT_VAL}" && -f "${POINTERS_FILE}" ]]; then
  FT_HF_DATA_TARGET="${ENTRY_ROOT}/data"
else
  FT_HF_DATA_TARGET="${OUT_DIR}/eval_data"
fi
if [[ ! -f "${SPLIT_DEV}" || ! -f "${SPLIT_VAL}" || ! -f "${POINTERS_FILE}" ]]; then
  echo "[Data] Hydrating ft-hf evaluation splits from ${EVAL_DATA_REPO} into ${FT_HF_DATA_TARGET}..."
  python3 "${ENTRY_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${FT_HF_DATA_TARGET}" --repo-id "${EVAL_DATA_REPO}" --profile eval
  if [[ ! -f "${SPLIT_DEV}" && -f "${FT_HF_DATA_TARGET}/policy_boxes_5axis_dev.jsonl" ]]; then
    SPLIT_DEV="${FT_HF_DATA_TARGET}/policy_boxes_5axis_dev.jsonl"
  fi
  if [[ ! -f "${SPLIT_VAL}" && -f "${FT_HF_DATA_TARGET}/policy_boxes_5axis_val.jsonl" ]]; then
    SPLIT_VAL="${FT_HF_DATA_TARGET}/policy_boxes_5axis_val.jsonl"
  fi
  if [[ ! -f "${SPLIT_BLIND}" && -f "${FT_HF_DATA_TARGET}/real_world_blind_5axis.jsonl" ]]; then
    SPLIT_BLIND="${FT_HF_DATA_TARGET}/real_world_blind_5axis.jsonl"
  fi
  if [[ ! -f "${POINTERS_FILE}" && -f "${FT_HF_DATA_TARGET}/public_vendor_url_pointers.json" ]]; then
    POINTERS_FILE="${FT_HF_DATA_TARGET}/public_vendor_url_pointers.json"
  fi
  if [[ ! -f "${BUNDLES_FILE}" && -f "${FT_HF_DATA_TARGET}/flagship_clean_bundles.json" ]]; then
    BUNDLES_FILE="${FT_HF_DATA_TARGET}/flagship_clean_bundles.json"
  fi
fi

resolve_eval_data_file() {
  local local_candidate="$1"
  local primary_remote="$2"
  local fallback_remote="$3"
  local rebuild_kind="${4:-}"

  if [[ -f "${local_candidate}" && -s "${local_candidate}" ]]; then
    echo "${local_candidate}"
    return 0
  fi

  local downloaded=""
  downloaded="$(python3 - "${EVAL_DATA_REPO}" "${OUT_DIR}/eval_data" "${primary_remote}" "${fallback_remote}" <<'PY' 2>/dev/null || true
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download

repo_id, dest_dir, primary_fn, fallback_fn = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
Path(dest_dir).mkdir(parents=True, exist_ok=True)
for remote_fn in (primary_fn, fallback_fn):
    if not remote_fn:
        continue
    try:
        p = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=remote_fn, local_dir=dest_dir))
        if p.is_file() and p.stat().st_size > 0:
            print(str(p))
            raise SystemExit(0)
    except Exception:
        continue
raise SystemExit(1)
PY
)"
  if [[ -n "${downloaded}" && -f "${downloaded}" ]]; then
    echo "${downloaded}"
    return 0
  fi

  if [[ -n "${rebuild_kind}" && -f "${POINTERS_FILE}" ]]; then
    local rebuilt_out="${OUT_DIR}/eval_data/${primary_remote}"
    if [[ "${rebuild_kind}" == "bundles" ]]; then
      if python3 "${ENTRY_ROOT}/scripts/rebuild_from_public_urls.py" \
        --pointers "${POINTERS_FILE}" \
        --rebuild-bundles "${rebuilt_out}" \
        --hf-dataset-repo "${EVAL_DATA_REPO}" \
        --fetch-live >/dev/null 2>&1 && [[ -s "${rebuilt_out}" ]]; then
        echo "${rebuilt_out}"
        return 0
      fi
    elif [[ "${rebuild_kind}" == "blind" ]]; then
      if python3 "${ENTRY_ROOT}/scripts/rebuild_from_public_urls.py" \
        --pointers "${POINTERS_FILE}" \
        --rebuild-blind "${rebuilt_out}" \
        --hf-dataset-repo "${EVAL_DATA_REPO}" \
        --fetch-live >/dev/null 2>&1 && [[ -s "${rebuilt_out}" ]]; then
        echo "${rebuilt_out}"
        return 0
      fi
    fi
  fi

  echo "ERROR: Fail-closed abort — required evaluation file '${primary_remote}' could not be loaded from '${local_candidate}', HF dataset '${EVAL_DATA_REPO}', or FAQ #95 URL rebuild." >&2
  return 1
}

SPLIT_DEV="$(resolve_eval_data_file "${SPLIT_DEV}" "policy_boxes_5axis_dev.jsonl" "dev.jsonl")"
SPLIT_VAL="$(resolve_eval_data_file "${SPLIT_VAL}" "policy_boxes_5axis_val.jsonl" "val.jsonl")"

echo "[1/4] Validating Halo 1.3.0 YAML configs -> ${OUT_DIR}/halo_config_validation.json..."
python3 "${ENTRY_ROOT}/scripts/validate_halo_configs.py" > "${OUT_DIR}/halo_config_validation.json"

if [[ "${CARVEOUT_HF_SKIP_INNER_TESTS:-0}" != "1" ]]; then
  echo "[2/4] Running formal Z3, 5-axis verifier, and contest audit guard unit tests..."
  TEST_FILES=(
    "${ENTRY_ROOT}/tests/test_5axis_verifier_and_dataset.py"
    "${ENTRY_ROOT}/tests/test_policy_verifier_mutations.py"
  )
  for opt_test in \
    "test_5axis_multiseed_harness.py" \
    "test_qwen3_v4_line_resolver.py" \
    "test_general_non_regression.py" \
    "test_contest_audit_guards.py"; do
    if [[ -f "${ENTRY_ROOT}/tests/${opt_test}" ]]; then
      TEST_FILES+=("${ENTRY_ROOT}/tests/${opt_test}")
    fi
  done

  if python3 -m pytest --version >/dev/null 2>&1; then
    CARVEOUT_HF_SKIP_INNER_TESTS=1 python3 -m pytest -p no:cacheprovider "${TEST_FILES[@]}" -q > "${OUT_DIR}/verifier_unit_tests.txt"
  else
    CARVEOUT_HF_SKIP_INNER_TESTS=1 python3 -m unittest discover -s "${ENTRY_ROOT}/tests" -p "test_policy_verifier_mutations.py" > "${OUT_DIR}/verifier_unit_tests.txt" 2>&1
  fi
  python3 "${ENTRY_ROOT}/scripts/eval_general_non_regression.py" --self-test > "${OUT_DIR}/general_self_test.json"
fi

echo "[3/4] Running Z3 real-vendor verification on flagship crawled bundles..."
BUNDLES_FILE="$(resolve_eval_data_file "${BUNDLES_FILE}" "flagship_clean_bundles.json" "" "bundles")"
python3 "${ENTRY_ROOT}/scripts/eval_5axis_qwen3.py" \
  --score-real-vendors "${BUNDLES_FILE}" \
  --output "${OUT_DIR}/real_vendors_qwen3_v6_z3.json" \
  --require-z3 > "${OUT_DIR}/real_vendors_z3_summary.json"

run_cached_three_splits() {
  local label_tag="$1"
  local adapter_arg="${2:-}"
  python3 - "${ENTRY_ROOT}" "${BASE_MODEL}" "${BACKEND}" "${EVAL_SEEDS}" "${EVAL_TEMP}" "${BATCH_SZ}" "${MAX_TOK}" "${TENSOR_PARALLEL}" "${MAX_MODEL_LEN}" "${SPLIT_BLIND}" "${SPLIT_DEV}" "${SPLIT_VAL}" "${OUT_DIR}" "${label_tag}" "${adapter_arg}" "${SINGLE_EVAL_FILE}" <<'PY'
import json
from pathlib import Path
import sys

entry_root = Path(sys.argv[1])
if str(entry_root) not in sys.path:
    sys.path.insert(0, str(entry_root))

from scripts.eval_5axis_qwen3 import (
    _model_cache_scope,
    load_dev_boxes,
    parse_seeds_arg,
    run_5axis_eval,
)

base_model = sys.argv[2]
backend = sys.argv[3]
seeds = parse_seeds_arg(sys.argv[4])
temperature = float(sys.argv[5])
batch_size = int(sys.argv[6])
max_tokens = int(sys.argv[7])
tp_size = int(sys.argv[8])
max_model_len = int(sys.argv[9])
blind_p = Path(sys.argv[10])
dev_p = Path(sys.argv[11])
val_p = Path(sys.argv[12])
out_dir = Path(sys.argv[13])
label_tag = sys.argv[14]
adapter_dir = sys.argv[15] or None
single_eval = sys.argv[16] or None

if single_eval:
    single_p = Path(single_eval)
    splits = [("custom_holdout", single_p, out_dir / f"eval_qwen3_{label_tag}_custom_3seed.json")]
else:
    splits = [
        ("real_world_blind", blind_p, out_dir / f"eval_qwen3_{label_tag}_blind_3seed.json"),
        ("dev", dev_p, out_dir / f"eval_qwen3_{label_tag}_dev_3seed.json"),
        ("val", val_p, out_dir / f"eval_qwen3_{label_tag}_val_3seed.json"),
    ]

with _model_cache_scope():
    for split_name, split_path, out_json in splits:
        items = load_dev_boxes(split_path)
        rep = run_5axis_eval(
            [base_model],
            items,
            backend=backend,
            max_tokens=max_tokens,
            temperature=temperature,
            tensor_parallel_size=tp_size,
            max_model_len=max_model_len,
            adapter_dir=adapter_dir,
            batch_size=batch_size,
            require_z3=True,
            seeds=seeds,
            split_name=split_name,
            benchmark_name=split_path.name,
        )
        out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        ms = rep["models"][base_model].get("multi_seed_summary") or rep["models"][base_model]["summary"]
        acc = ms["verdict_accuracy"]["mean"] if isinstance(ms.get("verdict_accuracy"), dict) else ms.get("verdict_accuracy")
        grd = ms["grounded_pass_rate"]["mean"] if isinstance(ms.get("grounded_pass_rate"), dict) else ms.get("grounded_pass_rate")
        print(f"  [{label_tag}] {split_name}: verdict_accuracy={acc:.4f}, grounded_pass_rate={grd:.4f} -> {out_json}", flush=True)
PY
}

if [[ "${CPU_PREFLIGHT_ONLY}" == "1" ]]; then
  if [[ -n "${PREVALIDATED_ADAPTER}" ]]; then
    echo "Validated adapter target: ${PREVALIDATED_ADAPTER}"
  fi
  echo "[4/4] CPU preflight complete (--cpu-preflight). Summary written to ${OUT_DIR}."
  exit 0
fi

if [[ "${HAS_CUDA_INFER}" == "1" ]]; then
  if [[ -z "${SINGLE_EVAL_FILE}" ]]; then
    SPLIT_BLIND="$(resolve_eval_data_file "${SPLIT_BLIND}" "real_world_blind_5axis.jsonl" "real_world_blind.jsonl" "blind")"
  elif [[ ! -f "${SINGLE_EVAL_FILE}" ]]; then
    echo "ERROR: Fail-closed abort — explicit --eval-file '${SINGLE_EVAL_FILE}' does not exist." >&2
    exit 1
  fi

  RESOLVED_ADAPTER="${PREVALIDATED_ADAPTER}"
  if [[ "${BASE_ONLY}" != "1" ]]; then
    if [[ -z "${RESOLVED_ADAPTER}" ]]; then
      RESOLVED_ADAPTER="$(resolve_adapter_target)" || true
    fi
    if [[ -z "${RESOLVED_ADAPTER}" || ! -f "${RESOLVED_ADAPTER}/adapter_model.safetensors" ]]; then
      echo "ERROR: Fail-closed abort — post-trained LoRA adapter could not be resolved (target='${ADAPTER_TARGET:-${ADAPTER_REPO}}'). Pass --base-only to run Base evaluation without an adapter." >&2
      exit 1
    fi
  fi

  if [[ "${SKIP_BASE}" != "1" ]]; then
    echo "[4/4] CUDA detected (backend=${BACKEND}, seeds=${EVAL_SEEDS}, T=${EVAL_TEMP}): evaluating Base ${BASE_MODEL}..."
    run_cached_three_splits "base" ""
  else
    echo "[4/4] Skipping Base pass (--model pointed directly to PEFT LoRA adapter)."
  fi

  if [[ "${BASE_ONLY}" != "1" ]]; then
    echo "Evaluating Post-Trained Adapter (${RESOLVED_ADAPTER}) (seeds=${EVAL_SEEDS}, T=${EVAL_TEMP})..."
    run_cached_three_splits "v6" "${RESOLVED_ADAPTER}"
    if [[ -z "${SINGLE_EVAL_FILE}" ]]; then
      echo "Scoring 52 crawled real-vendor bundles with Post-Trained Adapter (${RESOLVED_ADAPTER})..."
      python3 "${ENTRY_ROOT}/scripts/eval_5axis_qwen3.py" \
        --score-real-vendors "${BUNDLES_FILE}" \
        --adapter-dir "${RESOLVED_ADAPTER}" \
        --output "${OUT_DIR}/real_vendors_qwen3_v6_z3.json" \
        --require-z3 > "${OUT_DIR}/real_vendors_z3_summary.json"
      echo "Running 20-prompt general capability non-regression check (Base vs Adapter) -> ${OUT_DIR}/eval_general_qwen3_v6.json..."
      python3 "${ENTRY_ROOT}/scripts/eval_general_non_regression.py" \
        --base-model "${BASE_MODEL}" \
        --compare-adapter "${RESOLVED_ADAPTER}" \
        --output "${OUT_DIR}/eval_general_qwen3_v6.json"
    fi
  fi
elif [[ "${FULL_GPU_REQUIRED}" == "1" ]]; then
  echo "ERROR: Fail-closed abort — --full requires a working CUDA GPU runtime (pass --cpu-preflight for CPU Z3 preflight)." >&2
  exit 1
else
  if [[ -n "${PREVALIDATED_ADAPTER}" ]]; then
    echo "Validated explicit adapter target: ${PREVALIDATED_ADAPTER}"
  fi
  echo "[4/4] CPU preflight complete (no CUDA GPU attached). Summary written to ${OUT_DIR}."
fi
