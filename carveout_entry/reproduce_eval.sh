#!/usr/bin/env bash
# Tokenless evaluation reproduction script for White Circle Halo Competition judges (`finetune.eval_command`).
# Evaluates BOTH Base `thinkingmachines/Inkling-2-Mini` and Post-Trained `CARVEOUT` LoRA (`narcolepticchicken/litil-clause-audit-inkling-2-mini`)
# via either CLI flags (`--model`, `--adapter`, `--seed`/`--seeds`, `--fresh-seed`, `--eval-file`, `--max-episodes`, `--max-turns`, `--out-dir`/`--output-dir`)
# or environment variables (`CARVEOUT_EVAL_MODEL`, `CARVEOUT_EVAL_ADAPTER`, `CARVEOUT_EVAL_SEEDS`,
# `CARVEOUT_EVAL_FILE`, `CARVEOUT_EVAL_MAX_EPISODES`, `CARVEOUT_EVAL_MAX_TURNS`).
# When `--model <X>` is passed explicitly (Discord FAQ #82), auto-detects whether `<X>` is a PEFT LoRA
# adapter (local dir or HF Hub repo with `adapter_config.json`) vs a base model and evaluates ONLY `<X>`.
# Pass `--fresh-seed <INT>` (Judge Step 2) to synthesize unseen holdout episodes into `${OUT_DIR}/fresh_carveout_seed_<INT>.jsonl`.
# Defaults to `CARVEOUT_EVAL_MAX_EPISODES=0` (full 90-episode split), `CARVEOUT_EVAL_SEEDS=42,43,44`,
# and `CARVEOUT_EVAL_MAX_TURNS=8` matching the `v22` 8-turn evaluation protocol; pass `--max-episodes 30 --seeds 42`
# for the fast 30-episode smoke slice. On multi-GPU hosts (`torch.cuda.device_count() >= 2`), automatically
# shards episodes evenly across `min(NGPUS, 8)` GPUs in `${OUT_DIR}/shards/` and merges byte-identical aggregate
# metrics into `${OUT_DIR}/eval_base.json` / `${OUT_DIR}/eval_carveout.json` (pass `--no-auto-shard` for 1-GPU mode).
# Writes all outputs strictly under `${TMPDIR:-/tmp}`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/scripts" ]]; then
  CARVEOUT_ROOT="${SCRIPT_DIR}"
elif [[ -d "${SCRIPT_DIR}/carveout_entry/scripts" ]]; then
  CARVEOUT_ROOT="${SCRIPT_DIR}/carveout_entry"
else
  CARVEOUT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

OUT_DIR="${CARVEOUT_EVAL_OUT_DIR:-${TMPDIR:-/tmp}/carveout_reproduce}"
TRAIN_OUT_DIR="${CARVEOUT_TRAIN_OUT:-${TMPDIR:-/tmp}/carveout_train}"
PINNED_BASE_MODEL="thinkingmachines/Inkling-2-Mini"
MODEL_TARGET="${CARVEOUT_EVAL_MODEL:-${PINNED_BASE_MODEL}}"
ADAPTER_OVERRIDE="${CARVEOUT_EVAL_ADAPTER:-}"
EVAL_SEEDS="${CARVEOUT_EVAL_SEEDS:-42,43,44}"
MAX_EPS="${CARVEOUT_EVAL_MAX_EPISODES:-0}"
MAX_TURNS="${CARVEOUT_EVAL_MAX_TURNS:-8}"
BATCH_SZ="${CARVEOUT_EVAL_BATCH_SIZE:-18}"
MAX_NEW_TOK="${CARVEOUT_EVAL_MAX_NEW_TOKENS:-2048}"
EVAL_FILE_OVERRIDE="${CARVEOUT_EVAL_FILE:-}"
FRESH_SEED="${CARVEOUT_FRESH_SEED:-}"
FRESH_TRIPLETS="${CARVEOUT_FRESH_TRIPLETS:-10}"
VERIFY_Z3="${CARVEOUT_REQUIRE_Z3:-0}"
ALLOW_CPU_ORACLE="${CARVEOUT_ALLOW_CPU_ORACLE:-0}"
NO_AUTO_SHARD="${CARVEOUT_NO_AUTO_SHARD:-0}"
NUM_SHARDS_OVERRIDE="${CARVEOUT_EVAL_NUM_SHARDS:-}"
CLI_MODEL_EXPLICIT=0
CLI_ADAPTER_EXPLICIT=0
SKIP_BASE=0
BASE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--base-model) MODEL_TARGET="$2"; CLI_MODEL_EXPLICIT=1; shift 2 ;;
    --model=*|--base-model=*) MODEL_TARGET="${1#*=}"; CLI_MODEL_EXPLICIT=1; shift ;;
    --adapter|--adapter-dir|--adapter-repo|--checkpoint) ADAPTER_OVERRIDE="$2"; CLI_ADAPTER_EXPLICIT=1; shift 2 ;;
    --adapter=*|--adapter-dir=*|--adapter-repo=*|--checkpoint=*) ADAPTER_OVERRIDE="${1#*=}"; CLI_ADAPTER_EXPLICIT=1; shift ;;
    --seeds|--seed) EVAL_SEEDS="$2"; shift 2 ;;
    --seeds=*|--seed=*) EVAL_SEEDS="${1#*=}"; shift ;;
    --fresh-seed) FRESH_SEED="$2"; shift 2 ;;
    --fresh-seed=*) FRESH_SEED="${1#*=}"; shift ;;
    --fresh-triplets) FRESH_TRIPLETS="$2"; shift 2 ;;
    --fresh-triplets=*) FRESH_TRIPLETS="${1#*=}"; shift ;;
    --max-episodes) MAX_EPS="$2"; shift 2 ;;
    --max-episodes=*) MAX_EPS="${1#*=}"; shift ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --max-turns=*) MAX_TURNS="${1#*=}"; shift ;;
    --batch-size) BATCH_SZ="$2"; shift 2 ;;
    --batch-size=*) BATCH_SZ="${1#*=}"; shift ;;
    --max-new-tokens) MAX_NEW_TOK="$2"; shift 2 ;;
    --max-new-tokens=*) MAX_NEW_TOK="${1#*=}"; shift ;;
    --eval-file) EVAL_FILE_OVERRIDE="$2"; shift 2 ;;
    --eval-file=*) EVAL_FILE_OVERRIDE="${1#*=}"; shift ;;
    --out-dir|--output-dir) OUT_DIR="$2"; shift 2 ;;
    --out-dir=*|--output-dir=*) OUT_DIR="${1#*=}"; shift ;;
    --base-only) BASE_ONLY="1"; ADAPTER_OVERRIDE="none"; shift ;;
    --no-auto-shard) NO_AUTO_SHARD="1"; shift ;;
    --num-shards) NUM_SHARDS_OVERRIDE="$2"; shift 2 ;;
    --num-shards=*) NUM_SHARDS_OVERRIDE="${1#*=}"; shift ;;
    --verify-z3|--require-z3) VERIFY_Z3="1"; shift ;;
    --cpu-oracle) ALLOW_CPU_ORACLE="1"; shift ;;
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

mkdir -p "${OUT_DIR}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CARVEOUT_ROOT}:/workspace:${PYTHONPATH:-}"

# Discord FAQ #82 smart --model <X> PEFT LoRA vs Base auto-detection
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
    p / "inkling2-mini-v22-whitecircle-lora",
    p / "v21_r64_lora",
    p / "v20_r48_lora",
    p / "inkling2-mini-carveout-lora",
    p / "inkling2-mini-carveout-combined-lora",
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
      ADAPTER_OVERRIDE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["adapter_target"])' "${MODEL_DETECT_JSON}")"
    fi
    SKIP_BASE=1
    echo "[Model Routing] Detected PEFT LoRA checkpoint on --model -> base=${MODEL_TARGET}, adapter=${ADAPTER_OVERRIDE} (adapter-only pass)."
  elif [[ "${CLI_ADAPTER_EXPLICIT}" != "1" && "${BASE_ONLY}" != "1" ]]; then
    ADAPTER_OVERRIDE="none"
    BASE_ONLY=1
    echo "[Model Routing] Detected base model on --model without --adapter -> base=${MODEL_TARGET} (base-only pass)."
  fi
fi

export CARVEOUT_EVAL_MODEL="${MODEL_TARGET}"
export CARVEOUT_EVAL_ADAPTER="${ADAPTER_OVERRIDE}"
export CARVEOUT_EVAL_SEEDS="${EVAL_SEEDS}"
export CARVEOUT_EVAL_MAX_EPISODES="${MAX_EPS}"
export CARVEOUT_EVAL_MAX_TURNS="${MAX_TURNS}"

if [[ -n "${FRESH_SEED}" ]]; then
  FRESH_EVAL_PATH="${OUT_DIR}/fresh_carveout_seed_${FRESH_SEED}.jsonl"
  echo "[Fresh Holdout] Synthesizing unseen CarveoutBench triplets (fresh_seed=${FRESH_SEED}, triplets=${FRESH_TRIPLETS}) -> ${FRESH_EVAL_PATH}..."
  python3 -m carveout.dataset.compiler \
    --fresh-seed "${FRESH_SEED}" \
    --fresh-triplets "${FRESH_TRIPLETS}" \
    --fresh-out "${FRESH_EVAL_PATH}" > "${OUT_DIR}/fresh_holdout_manifest.json"
  EVAL_FILE_OVERRIDE="${FRESH_EVAL_PATH}"
fi

if [[ "${VERIFY_Z3}" == "1" ]]; then
  if ! python3 -c "import z3" >/dev/null 2>&1; then
    python3 -m pip install -q "z3-solver==4.13.3.0"
  fi
fi

DEFAULT_HF_ADAPTER_REPO="${CARVEOUT_HF_ADAPTER_REPO:-narcolepticchicken/litil-clause-audit-inkling-2-mini}"

echo "[1/3] Validating Halo 1.3.0 YAML recipes..."
python3 "${CARVEOUT_ROOT}/scripts/validate_halo_configs.py" > "${OUT_DIR}/halo_config_validation.json"

download_hf_adapter_snapshot() {
  local repo_id="$1"
  local dest_dir="$2"
  python3 - "${repo_id}" "${dest_dir}" <<'PY'
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
dest_dir = Path(sys.argv[2])
dest_dir.parent.mkdir(parents=True, exist_ok=True)
resolved = Path(snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(dest_dir)))
if not (resolved / "adapter_model.safetensors").is_file():
    raise RuntimeError(f"Downloaded {repo_id} to {resolved}, but adapter_model.safetensors is absent.")
print(str(resolved))
PY
}

resolve_adapter_target() {
  local target="${CARVEOUT_EVAL_ADAPTER:-}"
  if [[ -n "${target}" ]]; then
    if [[ "${target}" == "__MISSING__" ]]; then
      return 1
    elif [[ "${target}" == "none" || "${target}" == "NONE" ]]; then
      echo "none"
      return 0
    elif [[ -d "${target}" && -f "${target}/adapter_model.safetensors" ]]; then
      echo "${target}"
      return 0
    elif [[ -d "${target}" ]]; then
      local sub_cand
      for sub_cand in \
        "${target}/inkling2-mini-v22-whitecircle-lora" \
        "${target}/v21_r64_lora" \
        "${target}/v20_r48_lora"; do
        if [[ -f "${sub_cand}/adapter_model.safetensors" ]]; then
          echo "${sub_cand}"
          return 0
        fi
      done
    elif [[ -f "${TRAIN_OUT_DIR}/${target}/adapter_model.safetensors" ]]; then
      echo "${TRAIN_OUT_DIR}/${target}"
      return 0
    elif [[ "${target}" != /* && "${target}" != .* && "${target}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
      local custom_dl="${OUT_DIR}/checkpoints/${target//\//__}"
      if download_hf_adapter_snapshot "${target}" "${custom_dl}"; then
        return 0
      fi
    fi
    return 1
  fi

  if [[ -f "${TRAIN_OUT_DIR}/inkling2-mini-v22-whitecircle-lora/adapter_model.safetensors" ]]; then
    echo "${TRAIN_OUT_DIR}/inkling2-mini-v22-whitecircle-lora"
    return 0
  elif [[ -f "${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v22-whitecircle-lora/adapter_model.safetensors" ]]; then
    echo "${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v22-whitecircle-lora"
    return 0
  fi

  local hf_dl="${OUT_DIR}/checkpoints/inkling2-mini-v22-whitecircle-lora"
  if download_hf_adapter_snapshot "${DEFAULT_HF_ADAPTER_REPO}" "${hf_dl}"; then
    return 0
  fi
  return 1
}

resolve_eval_file() {
  local data_target="${CARVEOUT_DATA_TARGET:-${CARVEOUT_ROOT}/data}"
  if [[ -n "${EVAL_FILE_OVERRIDE}" ]]; then
    if [[ -f "${EVAL_FILE_OVERRIDE}" ]]; then
      echo "${EVAL_FILE_OVERRIDE}"
      return 0
    fi
    local stripped="${EVAL_FILE_OVERRIDE#carveout_entry/data/}"
    stripped="${stripped#data/}"
    if [[ -f "${data_target}/${stripped}" ]]; then
      echo "${data_target}/${stripped}"
      return 0
    fi
    local dl_override_dir="${OUT_DIR}/data"
    if [[ -f "${dl_override_dir}/${stripped}" ]]; then
      echo "${dl_override_dir}/${stripped}"
      return 0
    fi
    if python3 "${CARVEOUT_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${dl_override_dir}" --profile eval --quiet >/dev/null 2>&1; then
      if [[ -f "${dl_override_dir}/${stripped}" ]]; then
        echo "${dl_override_dir}/${stripped}"
        return 0
      fi
    fi
    return 1
  fi
  local local_eval="${data_target}/carveout_bench/test.jsonl"
  if [[ -f "${local_eval}" ]]; then
    echo "${local_eval}"
    return 0
  fi
  local dl_eval_dir="${OUT_DIR}/data"
  if python3 "${CARVEOUT_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${dl_eval_dir}" --profile eval --quiet >/dev/null 2>&1; then
    if [[ -f "${dl_eval_dir}/carveout_bench/test.jsonl" ]]; then
      echo "${dl_eval_dir}/carveout_bench/test.jsonl"
      return 0
    fi
  fi
  return 1
}

if [[ "${CARVEOUT_FORCE_ADAPTER_CHECK:-0}" == "1" ]]; then
  if ! ADAPTER_TARGET="$(resolve_adapter_target)"; then
    echo "ERROR: Post-trained CARVEOUT adapter not found locally (${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v22-whitecircle-lora) and unreachable on Hugging Face Hub (${CARVEOUT_EVAL_ADAPTER:-${DEFAULT_HF_ADAPTER_REPO}}). Failing closed." >&2
    exit 1
  fi
fi

HAS_CUDA_HALO=0
if python3 -c "import torch, halo; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  HAS_CUDA_HALO=1
fi

if [[ "${HAS_CUDA_HALO}" != "1" && "${ALLOW_CPU_ORACLE}" != "1" ]]; then
  echo "ERROR: CUDA GPU and Halo runtime are required to evaluate ${MODEL_TARGET} (pass --cpu-oracle or CARVEOUT_ALLOW_CPU_ORACLE=1 for host CPU oracle preflight only). Failing closed." >&2
  exit 1
fi

if [[ -n "${CARVEOUT_DATA_DIR:-}" ]]; then
  CARVEOUT_DATA_TARGET="${CARVEOUT_DATA_DIR}"
elif [[ -f "${CARVEOUT_ROOT}/data/carveout_bench/test.jsonl" ]]; then
  CARVEOUT_DATA_TARGET="${CARVEOUT_ROOT}/data"
else
  CARVEOUT_DATA_TARGET="${OUT_DIR}/data"
fi
if [[ -z "${EVAL_FILE_OVERRIDE}" && ! -f "${CARVEOUT_DATA_TARGET}/carveout_bench/test.jsonl" ]]; then
  echo "[Data] Hydrating CARVEOUT evaluation splits from Hugging Face Hub into ${CARVEOUT_DATA_TARGET}..."
  python3 "${CARVEOUT_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${CARVEOUT_DATA_TARGET}" --profile eval
fi

if ! EVAL_FILE_TARGET="$(resolve_eval_file)"; then
  echo "ERROR: CarveoutBench test.jsonl not found locally or on Hugging Face Hub (narcolepticchicken/litil-clause-audit-data). Failing closed." >&2
  exit 1
fi

if [[ "${HAS_CUDA_HALO}" == "1" ]]; then
  if ! ADAPTER_TARGET="$(resolve_adapter_target)"; then
    echo "ERROR: Post-trained CARVEOUT adapter not found locally (${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v22-whitecircle-lora) and could not be downloaded from Hugging Face Hub (${CARVEOUT_EVAL_ADAPTER:-${DEFAULT_HF_ADAPTER_REPO}}) via snapshot_download. Failing closed." >&2
    exit 1
  fi

  NGPUS="$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)"
  if [[ -n "${NUM_SHARDS_OVERRIDE}" ]]; then
    TARGET_SHARDS="${NUM_SHARDS_OVERRIDE}"
  else
    TARGET_SHARDS="${NGPUS}"
  fi
  if (( TARGET_SHARDS > 8 )); then
    TARGET_SHARDS=8
  fi

  GPU_IDS=()
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a RAW_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
    for gid in "${RAW_GPU_IDS[@]}"; do
      gid_trimmed="${gid//[[:space:]]/}"
      if [[ -n "${gid_trimmed}" ]]; then
        GPU_IDS+=("${gid_trimmed}")
      fi
    done
  fi
  if (( ${#GPU_IDS[@]} == 0 )); then
    for (( g = 0; g < (NGPUS > 0 ? NGPUS : 1); g++ )); do
      GPU_IDS+=("${g}")
    done
  fi

  run_sandbox_eval_pass() {
    local pass_tag="$1"
    local adapter_arg="$2"
    local out_json="$3"

    local extra_adapter_flags=()
    if [[ -n "${adapter_arg}" ]]; then
      extra_adapter_flags=(--adapter-dir "${adapter_arg}")
    fi

    if [[ "${NO_AUTO_SHARD}" != "1" ]] && (( TARGET_SHARDS >= 2 )); then
      local pass_shard_dir="${OUT_DIR}/shards/${pass_tag}"
      rm -rf "${pass_shard_dir}"
      mkdir -p "${pass_shard_dir}"

      local split_json
      split_json="$(python3 "${CARVEOUT_ROOT}/scripts/eval_inkling2_sandbox.py" \
        --eval-file "${EVAL_FILE_TARGET}" \
        --max-episodes "${MAX_EPS}" \
        --num-shards "${TARGET_SHARDS}" \
        --split-shards-dir "${pass_shard_dir}")"
      local actual_shards
      actual_shards="$(python3 -c 'import json,sys; print(int(json.loads(sys.argv[1])["num_shards"]))' "${split_json}")"

      if (( actual_shards >= 2 )); then
        echo "  [Multi-GPU Auto-Shard] Parallelizing ${pass_tag} evaluation across ${actual_shards} GPUs (${pass_shard_dir})..."
        local pids=()
        local shard_outputs=()
        local i gpu_slot shard_in shard_out shard_log
        for (( i = 0; i < actual_shards; i++ )); do
          gpu_slot="${GPU_IDS[$(( i % ${#GPU_IDS[@]} ))]}"
          shard_in="${pass_shard_dir}/episodes_shard_${i}.jsonl"
          shard_out="${pass_shard_dir}/shard_${i}.json"
          shard_log="${pass_shard_dir}/shard_${i}.log"
          shard_outputs+=("${shard_out}")
          CUDA_VISIBLE_DEVICES="${gpu_slot}" python3 "${CARVEOUT_ROOT}/scripts/eval_inkling2_sandbox.py" \
            --base-model "${MODEL_TARGET}" \
            ${extra_adapter_flags[@]+"${extra_adapter_flags[@]}"} \
            --eval-file "${shard_in}" \
            --max-episodes 0 \
            --max-turns "${MAX_TURNS}" \
            --batch-size "${BATCH_SZ}" \
            --max-new-tokens "${MAX_NEW_TOK}" \
            --force-final-turn-json \
            --save-episode-scores \
            --seeds "${EVAL_SEEDS}" \
            --temperature 0.6 \
            --output "${shard_out}" > "${shard_log}" 2>&1 &
          pids+=("$!")
        done

        local failed_shard=-1
        for (( i = 0; i < ${#pids[@]}; i++ )); do
          if ! wait "${pids[$i]}"; then
            failed_shard="$i"
            break
          fi
        done

        if (( failed_shard >= 0 )); then
          echo "ERROR: Multi-GPU shard ${failed_shard} exited non-zero during ${pass_tag} pass. Log tail (${pass_shard_dir}/shard_${failed_shard}.log):" >&2
          tail -n 60 "${pass_shard_dir}/shard_${failed_shard}.log" >&2 || true
          for pid in "${pids[@]}"; do
            kill "${pid}" 2>/dev/null || true
          done
          wait 2>/dev/null || true
          exit 1
        fi

        for (( i = 0; i < actual_shards; i++ )); do
          if [[ ! -s "${shard_outputs[$i]}" ]]; then
            echo "ERROR: Multi-GPU shard ${i} did not produce output ${shard_outputs[$i]}. Failing closed." >&2
            exit 1
          fi
        done

        echo "  [Multi-GPU Auto-Shard] Merging ${actual_shards} shard outputs into ${out_json}..."
        python3 "${CARVEOUT_ROOT}/scripts/eval_inkling2_sandbox.py" \
          --eval-file "${EVAL_FILE_TARGET}" \
          --max-episodes "${MAX_EPS}" \
          --seeds "${EVAL_SEEDS}" \
          --merge-shards "${shard_outputs[@]}" \
          --output "${out_json}"
        return 0
      fi
    fi

    python3 "${CARVEOUT_ROOT}/scripts/eval_inkling2_sandbox.py" \
      --base-model "${MODEL_TARGET}" \
      ${extra_adapter_flags[@]+"${extra_adapter_flags[@]}"} \
      --eval-file "${EVAL_FILE_TARGET}" \
      --max-episodes "${MAX_EPS}" \
      --max-turns "${MAX_TURNS}" \
      --batch-size "${BATCH_SZ}" \
      --max-new-tokens "${MAX_NEW_TOK}" \
      --force-final-turn-json \
      --seeds "${EVAL_SEEDS}" \
      --temperature 0.6 \
      --output "${out_json}"
  }

  if [[ "${SKIP_BASE}" != "1" ]]; then
    echo "[2/3] Evaluating Base ${MODEL_TARGET} (max_episodes=${MAX_EPS}, max_turns=${MAX_TURNS}, batch_size=${BATCH_SZ}, max_new_tokens=${MAX_NEW_TOK}, seeds=${EVAL_SEEDS}) -> ${OUT_DIR}/eval_base.json..."
    run_sandbox_eval_pass "base" "" "${OUT_DIR}/eval_base.json"
  else
    echo "[2/3] Skipping Base pass (--model pointed directly to PEFT LoRA adapter)."
  fi

  if [[ "${ADAPTER_TARGET}" != "none" ]]; then
    echo "[3/3] Evaluating Post-Trained CARVEOUT Adapter (${ADAPTER_TARGET}) -> ${OUT_DIR}/eval_carveout.json..."
    run_sandbox_eval_pass "carveout" "${ADAPTER_TARGET}" "${OUT_DIR}/eval_carveout.json"
  else
    echo "[3/3] Skipping adapter evaluation (--adapter=none)."
  fi
elif [[ "${ALLOW_CPU_ORACLE}" == "1" ]]; then
  echo "[2/3] Host CPU preflight (--cpu-oracle): verifying 3-seed sandbox oracle (model=${MODEL_TARGET}, seeds=${EVAL_SEEDS}, max_episodes=${MAX_EPS}) -> ${OUT_DIR}/eval_3seed_oracle.json..."
  python3 "${CARVEOUT_ROOT}/scripts/generate_rollouts_and_offline_grpo.py" \
    --eval-file "${EVAL_FILE_TARGET}" \
    --max-episodes "${MAX_EPS}" \
    --seeds "${EVAL_SEEDS}" \
    --oracle-smoke \
    --output "${OUT_DIR}/eval_3seed_oracle.json"
else
  echo "ERROR: CUDA GPU and Halo runtime are required to evaluate ${MODEL_TARGET} (pass --cpu-oracle or CARVEOUT_ALLOW_CPU_ORACLE=1 for host CPU oracle preflight only). Failing closed." >&2
  exit 1
fi
