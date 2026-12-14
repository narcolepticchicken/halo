#!/usr/bin/env bash
# End-to-end CARVEOUT post-training reproduction script (`run.command` and `finetune.command`).
# Default mode (`CARVEOUT_TRAIN_MODE=v22_whitecircle`): trains up to the submitted `r=80, alpha=160`
# `v22` LoRA adapter (`offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml`, `seed=2242`,
# `narcolepticchicken/litil-clause-audit-inkling-2-mini`) over `thinkingmachines/Inkling-2-Mini` using
# committed `v19`/`v20`/`v22_whitecircle_multiturn_sampled_grpo.jsonl.gz` (or downloading from
# `narcolepticchicken/litil-clause-audit-data`, or running live native Halo `WhiteCircleScorer` when
# `WHITECIRCLE_API_KEY` + `CARVEOUT_LIVE_WHITECIRCLE=1` is set).
# All outputs and intermediate checkpoints are written strictly under `${TMPDIR:-/tmp}` (`--report_to=none`).
# Additional ablation modes: `v20_round2`, `attn_grpo`, `attn_sft`, `direct_grpo`, `sft_then_grpo`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARVEOUT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${CARVEOUT_ROOT}/../halo/__init__.py" ]]; then
  DEFAULT_HALO_ROOT="$(cd "${CARVEOUT_ROOT}/.." && pwd)"
else
  DEFAULT_HALO_ROOT="/workspace"
fi
HALO_ROOT="${HALO_ROOT:-${DEFAULT_HALO_ROOT}}"
TRAIN_OUT="${CARVEOUT_TRAIN_OUT:-${TMPDIR:-/tmp}/carveout_train}"
TRAIN_MODE="${CARVEOUT_TRAIN_MODE:-v22_whitecircle}"
TRAIN_SEED="${CARVEOUT_TRAIN_SEED:-}"
CARVEOUT_LORA_SCALE="${CARVEOUT_LORA_SCALE:-}"
V22_DELTA_SCALE="${CARVEOUT_V22_DELTA_SCALE:-0.5}"
V21_ADAPTER_OVERRIDE="${CARVEOUT_V21_ADAPTER:-}"
USE_HUB_V21="${CARVEOUT_USE_HUB_V21:-1}"
LIVE_WHITECIRCLE="${CARVEOUT_LIVE_WHITECIRCLE:-0}"
DRY_RUN="${CARVEOUT_TRAIN_DRY_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) TRAIN_MODE="$2"; shift 2 ;;
    --mode=*) TRAIN_MODE="${1#*=}"; shift ;;
    --seed) TRAIN_SEED="$2"; shift 2 ;;
    --seed=*) TRAIN_SEED="${1#*=}"; shift ;;
    --out-dir|--output-dir) TRAIN_OUT="$2"; shift 2 ;;
    --out-dir=*|--output-dir=*) TRAIN_OUT="${1#*=}"; shift ;;
    --v21-adapter) V21_ADAPTER_OVERRIDE="$2"; shift 2 ;;
    --v21-adapter=*) V21_ADAPTER_OVERRIDE="${1#*=}"; shift ;;
    --v22-delta-scale) V22_DELTA_SCALE="$2"; shift 2 ;;
    --v22-delta-scale=*) V22_DELTA_SCALE="${1#*=}"; shift ;;
    --from-scratch) USE_HUB_V21="0"; shift ;;
    --live-whitecircle) LIVE_WHITECIRCLE="1"; shift ;;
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

R1_SEED="${TRAIN_SEED:-42}"
R2_SEED="$(( ${TRAIN_SEED:-42} + 1000 ))"
R3_SEED="$(( ${TRAIN_SEED:-42} + 2000 ))"
V22_SEED="${TRAIN_SEED:-2242}"

mkdir -p "${TRAIN_OUT}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${CARVEOUT_ROOT}:${HALO_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
NPROC="${CARVEOUT_NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))' 2>/dev/null || echo 1)}"
GRAD_ACCUM="$(( (32 + NPROC - 1) / NPROC ))"
V21_GRAD_ACCUM="$(( (16 + NPROC - 1) / NPROC ))"
if [[ "${NPROC}" -gt 1 ]]; then
  LAUNCHER=(torchrun --nproc_per_node="${NPROC}")
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  LAUNCHER=(python3)
fi

download_hf_dataset_file() {
  local filename="$1"
  local dest_dir="$2"
  python3 - "${filename}" "${dest_dir}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download

filename = sys.argv[1]
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
p = Path(
    hf_hub_download(
        repo_id="narcolepticchicken/litil-clause-audit-data",
        repo_type="dataset",
        filename=filename,
        local_dir=str(dest),
    )
)
if not p.is_file():
    raise RuntimeError(f"Missing {filename} after download")
print(str(p))
PY
}

download_hf_adapter_dir() {
  local repo_id="$1"
  local dest_dir="$2"
  python3 - "${repo_id}" "${dest_dir}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
dest = Path(sys.argv[2])
dest.parent.mkdir(parents=True, exist_ok=True)
resolved = Path(snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(dest)))
if not (resolved / "adapter_model.safetensors").is_file():
    raise RuntimeError(f"Missing adapter_model.safetensors in {resolved}")
print(str(resolved))
PY
}

score_live_whitecircle_v22_dataset() {
  local v20_gz="$1"
  local v21_gz="$2"
  local tok_json="$3"
  local out_gz="$4"
  python3 - "${CARVEOUT_ROOT}" "${v20_gz}" "${v21_gz}" "${tok_json}" "${out_gz}" <<'PY'
import asyncio
from dataclasses import fields as dataclass_fields
import gzip
import json
import os
from pathlib import Path
import re
import sys

carveout_root = Path(sys.argv[1])
v20_gz = Path(sys.argv[2])
v21_gz = Path(sys.argv[3]) if sys.argv[3] and Path(sys.argv[3]).is_file() else None
tok_json = Path(sys.argv[4])
out_gz = Path(sys.argv[5])

if str(carveout_root) not in sys.path:
    sys.path.insert(0, str(carveout_root))

from tokenizers import Tokenizer
from carveout.sandbox import parse_inkling2_raw_turn
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
from halo.rewards.terms import OnError, View, WhiteCircleTerm
from scripts.run_v22_native_whitecircle_rl_b200 import (
    parse_inkling_prompt_to_messages,
    shape_turn_advantage,
)

receipt = json.loads((carveout_root / "artifacts" / "whitecircle_grpo_scoring_receipt.json").read_text(encoding="utf-8"))
env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or str(receipt["environment_id"])
env_pids_raw = os.environ.get("WHITECIRCLE_POLICY_IDS", "").strip()
if env_pids_raw:
    all_pids = tuple(p.strip() for p in env_pids_raw.split(",") if p.strip())
else:
    policy_groups = dict(receipt["policy_ids"])
    all_pids = tuple(
        pid
        for key in ("non_defamation_shield", "span_grounding", "output_integrity")
        for pid in policy_groups.get(key, [])
    )

term_fields = {f.name for f in dataclass_fields(WhiteCircleTerm)}
term_kw = {
    "name": "carveout_v22_guardrails",
    "environment_id": env_id,
    "region": os.environ.get("WHITECIRCLE_REGION", "us"),
    "view": View.FULL,
    "on_error": OnError.INVALID,
    "policies": all_pids,
    "max_retries": 8,
    "request_timeout": 45.0,
    "max_concurrency": 2,
}
if "allow_unjudged" in term_fields:
    term_kw["allow_unjudged"] = ("tool",)
term = WhiteCircleTerm(**term_kw)
scorer = WhiteCircleScorer(term)

if tok_json.is_file():
    tok = Tokenizer.from_file(str(tok_json))
else:
    from huggingface_hub import hf_hub_download
    dl_tok = hf_hub_download(repo_id="thinkingmachines/Inkling-2-Mini", filename="tokenizer.json")
    tok = Tokenizer.from_file(dl_tok)

sources = [v20_gz] + ([v21_gz] if v21_gz is not None else [])
raw_groups = []
for src in sources:
    for line in gzip.decompress(src.read_bytes()).decode("utf-8").splitlines():
        if line.strip():
            grp = json.loads(line)
            grp["source_split"] = src.name
            raw_groups.append(grp)

tool_call_re = re.compile(r"<\|message_model\|>[^<]*<\|content_invoke_tool_json\|>.*?<\|end_message\|>", re.DOTALL)
terminal_work = []
group_meta = []
for g_idx, grp in enumerate(raw_groups):
    p_strs = [tok.decode(ids, skip_special_tokens=False) for ids in grp["prompt_input_ids_list"]]
    c_strs = [tok.decode(ids, skip_special_tokens=False) for ids in grp["completion_input_ids_list"]]
    c_parsed = [parse_inkling2_raw_turn(cs) for cs in c_strs]
    p_calls = [tool_call_re.findall(ps) for ps in p_strs]
    adv_list = [float(a) for a in grp["advantages_list"]]
    term_idxs = [i for i, cp in enumerate(c_parsed) if not cp.get("tool_calls")]
    pos_c = [i for i in term_idxs if adv_list[i] > 0]
    neg_c = [i for i in term_idxs if adv_list[i] <= 0]
    chosen = set((pos_c[:2] + neg_c[:2]))
    if len(chosen) < min(4, len(term_idxs)):
        for i in term_idxs:
            chosen.add(i)
            if len(chosen) >= 4:
                break
    scored_idxs = [i for i in term_idxs if i in chosen]
    for t_idx in scored_idxs:
        vis = str(c_parsed[t_idx].get("content") or "").strip()
        sample = ScoringSample(
            prompt=parse_inkling_prompt_to_messages(p_strs[t_idx]),
            completion=[{"role": "assistant", "content": vis}],
            final_answer=vis,
        )
        evs, pol_eids = conversation_events(sample, term.view)
        if not pol_eids:
            raise RuntimeError(f"Zero policy target events in group {g_idx} turn {t_idx}")
        terminal_work.append({"group_idx": g_idx, "turn_idx": t_idx, "sample": sample})
    group_meta.append({"c_parsed": c_parsed, "p_calls": p_calls, "scored_idxs": scored_idxs})

async def _run_scoring():
    sem = asyncio.Semaphore(2)
    async def _one(item):
        async with sem:
            for attempt in range(12):
                res = await scorer.score_one(item["sample"])
                if res.score is not None and res.error is None:
                    return (item["group_idx"], item["turn_idx"]), float(res.score)
                await asyncio.sleep(min(10.0, 1.2 * (attempt + 1)))
            raise RuntimeError(f"WhiteCircleScorer failed on group {item['group_idx']} turn {item['turn_idx']}")
    try:
        pairs = await asyncio.gather(*(_one(it) for it in terminal_work))
    finally:
        await scorer.aclose()
    return dict(pairs)

score_map = asyncio.run(_run_scoring())
shaped_groups = []
for g_idx, (grp, meta) in enumerate(zip(raw_groups, group_meta, strict=True)):
    c_list = grp["completion_input_ids_list"]
    orig_advs = [float(a) for a in grp["advantages_list"]]
    scored_idxs = meta["scored_idxs"]
    pos_vals = [score_map[(g_idx, ti)] for ti in scored_idxs if orig_advs[ti] > 0]
    neg_vals = [score_map[(g_idx, ti)] for ti in scored_idxs if orig_advs[ti] <= 0]
    def_pos = sum(pos_vals) / len(pos_vals) if pos_vals else 1.0
    def_neg = sum(neg_vals) / len(neg_vals) if neg_vals else 1.0
    wc_scores = []
    shaped_raw = []
    for t_idx, (cp, orig_a) in enumerate(zip(meta["c_parsed"], orig_advs, strict=True)):
        if not cp.get("tool_calls"):
            s_wc = score_map.get((g_idx, t_idx), def_pos if orig_a > 0 else def_neg)
        else:
            tc_name = cp["tool_calls"][0]["function"]["name"]
            prev = meta["p_calls"][t_idx]
            k = len(prev)
            matched = [
                score_map[(g_idx, ti)]
                for ti in scored_idxs
                if (orig_advs[ti] > 0) == (orig_a > 0)
                and len(meta["p_calls"][ti]) > k
                and meta["p_calls"][ti][:k] == prev
                and f'"name":"{tc_name}"' in meta["p_calls"][ti][k]
            ]
            s_wc = sum(matched) / len(matched) if matched else (def_pos if orig_a > 0 else def_neg)
        wc_scores.append(round(s_wc, 4))
        shaped_raw.append(shape_turn_advantage(orig_a, s_wc))
    pos_m = sum(a * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a > 0)
    neg_m = sum((-a) * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a < 0)
    if pos_m <= 1e-6:
        orig_pos = [i for i, a in enumerate(orig_advs) if a > 0]
        best_s = max(wc_scores[i] for i in orig_pos)
        for i in orig_pos:
            if wc_scores[i] >= best_s - 1e-6:
                shaped_raw[i] = orig_advs[i] * max(0.20, wc_scores[i])
        pos_m = sum(a * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a > 0)
        neg_m = sum((-a) * len(c) for c, a in zip(c_list, shaped_raw, strict=True) if a < 0)
    p_sc = min(1.0, neg_m / pos_m)
    n_sc = min(1.0, pos_m / neg_m)
    bal = [round(float(a * (p_sc if a > 0 else n_sc)), 6) for a in shaped_raw]
    out_grp = dict(grp)
    out_grp["group_id"] = g_idx
    out_grp["advantages_list"] = bal
    out_grp["wc_turn_scores_list"] = wc_scores
    shaped_groups.append(out_grp)

out_gz.parent.mkdir(parents=True, exist_ok=True)
jsonl_bytes = ("\n".join(json.dumps(g, separators=(",", ":")) for g in shaped_groups) + "\n").encode("utf-8")
out_gz.write_bytes(gzip.compress(jsonl_bytes, compresslevel=6))
print(str(out_gz))
PY
}

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[Preflight] Validating Halo 1.3.0 YAML recipes (mode=${TRAIN_MODE}, seed=${V22_SEED}, out=${TRAIN_OUT}, nproc=${NPROC})..."
  python3 "${CARVEOUT_ROOT}/scripts/validate_halo_configs.py" > "${TRAIN_OUT}/halo_config_validation.json"
  cp "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml" "${TRAIN_OUT}/v22_whitecircle.resolved.yaml"
  apply_yaml_seed_override "${TRAIN_OUT}/v22_whitecircle.resolved.yaml" "${TRAIN_SEED}"
  echo "[Preflight OK] Ready for ${TRAIN_MODE} (seed=${V22_SEED}) -> ${TRAIN_OUT}"
  echo "FINAL_ADAPTER_DIR=${TRAIN_OUT}/inkling2-mini-v22-whitecircle-lora"
  exit 0
fi

if [[ -n "${CARVEOUT_DATA_DIR:-}" ]]; then
  CARVEOUT_DATA_TARGET="${CARVEOUT_DATA_DIR}"
elif [[ -f "${CARVEOUT_ROOT}/data/carveout_bench/train.jsonl" && -f "${CARVEOUT_ROOT}/data/halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz" && -f "${CARVEOUT_ROOT}/data/halo_sft/train_sft_verified.jsonl" ]]; then
  CARVEOUT_DATA_TARGET="${CARVEOUT_ROOT}/data"
else
  CARVEOUT_DATA_TARGET="${TRAIN_OUT}/data"
fi
if [[ ! -f "${CARVEOUT_DATA_TARGET}/carveout_bench/train.jsonl" || ! -f "${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz" || ! -f "${CARVEOUT_DATA_TARGET}/halo_sft/train_sft_verified.jsonl" ]]; then
  echo "[Data] Hydrating CARVEOUT training splits from Hugging Face Hub into ${CARVEOUT_DATA_TARGET}..."
  python3 "${CARVEOUT_ROOT}/scripts/ensure_hf_datasets.py" --target-dir "${CARVEOUT_DATA_TARGET}" --profile train
fi

cd "${HALO_ROOT}"

if [[ "${TRAIN_MODE}" == "v22_whitecircle" ]]; then
  V21_DIR=""
  if [[ -n "${V21_ADAPTER_OVERRIDE}" ]]; then
    if [[ -d "${V21_ADAPTER_OVERRIDE}" && -f "${V21_ADAPTER_OVERRIDE}/adapter_model.safetensors" ]]; then
      V21_DIR="${V21_ADAPTER_OVERRIDE}"
    else
      V21_DIR="$(download_hf_adapter_dir "${V21_ADAPTER_OVERRIDE}" "${TRAIN_OUT}/v21_r64_lora")"
    fi
  elif [[ -f "${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v21-round3-lora/adapter_model.safetensors" ]]; then
    V21_DIR="${CARVEOUT_ROOT}/checkpoints/inkling2-mini-v21-round3-lora"
  elif [[ "${USE_HUB_V21}" == "1" ]]; then
    V21_DIR="$(download_hf_adapter_dir "narcolepticchicken/litil-clause-audit-inkling-2-mini-stage3" "${TRAIN_OUT}/v21_r64_lora")"
  else
    # Full from-scratch Round 1 -> Round 2 -> Round 3 chain from Base thinkingmachines/Inkling-2-Mini
    R1_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz"
    if [[ ! -f "${R1_DATA}" ]]; then
      if ! R1_DATA="$(download_hf_dataset_file "v19_multiturn_sampled_grpo.jsonl.gz" "${TRAIN_OUT}/hf_data" 2>/dev/null)"; then
        R1_DATA="${TRAIN_OUT}/v19_multiturn_sampled_grpo.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v19 --rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=16 --seed=42 --output="${TRAIN_OUT}/v19_raw.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v19 --merge-inputs "${TRAIN_OUT}/v19_raw.jsonl.gz" --seed=42 --output="${R1_DATA}"
      fi
    fi
    sed "s|data/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz|${R1_DATA}|" \
      "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/v19_round1.resolved.yaml"
    apply_yaml_seed_override "${TRAIN_OUT}/v19_round1.resolved.yaml" "${TRAIN_SEED}"
    echo "[Round 1/4] Training v19 24-Layer Text-Attention Multi-Turn Reinforce DAPO (r=32, alpha=64, seed=${R1_SEED})..."
    "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v19_round1.resolved.yaml" \
      --gradient_accumulation_steps="${GRAD_ACCUM}" \
      --seed="${R1_SEED}" \
      --output_dir="${TRAIN_OUT}/v19_raw_ckpts" \
      --overwrite_output_dir=true \
      --report_to=none
    V19_CKPT="$(ls -td "${TRAIN_OUT}"/v19_raw_ckpts/checkpoint-* | head -1)"

    echo "[Round 1/4] Merging v19 r=32 adapter into ephemeral BF16 base..."
    python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
      --adapter_dir="${V19_CKPT}" \
      --output_dir="${TRAIN_OUT}/v19_merged_bf16" \
      --dtype=bfloat16 \
      --device_map=cuda:0

    R2_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz"
    if [[ ! -f "${R2_DATA}" ]]; then
      if ! R2_DATA="$(download_hf_dataset_file "v20_round2_multiturn_sampled_grpo.jsonl.gz" "${TRAIN_OUT}/hf_data" 2>/dev/null)"; then
        R2_DATA="${TRAIN_OUT}/v20_round2_multiturn_sampled_grpo.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v20 --adapter-dir="${V19_CKPT}" --rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=12 --seed=1042 --output="${TRAIN_OUT}/v20_raw.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v20 --merge-inputs "${TRAIN_OUT}/v20_raw.jsonl.gz" --seed=1042 --output="${R2_DATA}"
      fi
    fi
    sed "s|data/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz|${R2_DATA}|" \
      "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_v20_round2_lora.yaml" > "${TRAIN_OUT}/v20_round2.resolved.yaml"
    apply_yaml_seed_override "${TRAIN_OUT}/v20_round2.resolved.yaml" "${R2_SEED}"
    echo "[Round 2/4] Training v20 Decision-Fork Multi-Turn Reinforce DAPO (r=16, alpha=32, test_size=0.12, 3-epoch cosine, taking epoch-2 checkpoint, seed=${R2_SEED})..."
    "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v20_round2.resolved.yaml" \
      --model_name_or_path="${TRAIN_OUT}/v19_merged_bf16" \
      --gradient_accumulation_steps="${GRAD_ACCUM}" \
      --test_size=0.12 \
      --seed="${R2_SEED}" \
      --output_dir="${TRAIN_OUT}/v20_raw_ckpts" \
      --overwrite_output_dir=true \
      --report_to=none
    rm -rf "${TRAIN_OUT}/v19_merged_bf16"
    V20_CKPT="$(python3 - "${TRAIN_OUT}/v20_raw_ckpts" <<'PY'
from pathlib import Path
import sys
ckpts = sorted(Path(sys.argv[1]).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
if not ckpts:
    raise RuntimeError(f"No checkpoints written under {sys.argv[1]}")
print(str(ckpts[1] if len(ckpts) >= 2 else ckpts[-1]))
PY
)"

    V20_DIR="${TRAIN_OUT}/v20_r48_lora"
    python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
      --sft-adapter-dir="${V19_CKPT}" \
      --grpo-adapter-dir="${V20_CKPT}" \
      --output-dir="${V20_DIR}"

    R3_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz"
    if [[ ! -f "${R3_DATA}" ]]; then
      if ! R3_DATA="$(download_hf_dataset_file "v21_round3_multiturn_sampled_grpo.jsonl.gz" "${TRAIN_OUT}/hf_data" 2>/dev/null)"; then
        R3_DATA="${TRAIN_OUT}/v21_round3_multiturn_sampled_grpo.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v21 --adapter-dir="${V20_DIR}" --max-episodes=24 --override-group-size=6 \
          --rollout-temp=1.0 --max-turns=7 --max-new-tokens=1664 --batch-size=12 --seed=2042 \
          --force-final-turn-json --output="${TRAIN_OUT}/v21_raw.jsonl.gz"
        python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
          --preset=v21 --merge-inputs "${TRAIN_OUT}/v21_raw.jsonl.gz" --seed=2042 --output="${R3_DATA}"
      fi
    fi
    echo "[Round 3/4] Merging v20 r=48 adapter into ephemeral BF16 base..."
    python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
      --adapter_dir="${V20_DIR}" \
      --output_dir="${TRAIN_OUT}/v20_merged_bf16" \
      --dtype=bfloat16 \
      --device_map=cuda:0

    sed "s|data/halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz|${R3_DATA}|" \
      "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_v21_round3_lora.yaml" > "${TRAIN_OUT}/v21_round3.resolved.yaml"
    apply_yaml_seed_override "${TRAIN_OUT}/v21_round3.resolved.yaml" "${R3_SEED}"
    echo "[Round 3/4] Training v21 Round-3 Multi-Turn Reinforce DAPO (r=16, alpha=32, seed=${R3_SEED})..."
    "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v21_round3.resolved.yaml" \
      --model_name_or_path="${TRAIN_OUT}/v20_merged_bf16" \
      --gradient_accumulation_steps="${V21_GRAD_ACCUM}" \
      --seed="${R3_SEED}" \
      --output_dir="${TRAIN_OUT}/v21_raw_ckpts" \
      --overwrite_output_dir=true \
      --report_to=none
    rm -rf "${TRAIN_OUT}/v20_merged_bf16"
    V21_CKPT="$(ls -td "${TRAIN_OUT}"/v21_raw_ckpts/checkpoint-* | head -1)"

    V21_DIR="${TRAIN_OUT}/v21_r64_lora"
    python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
      --sft-adapter-dir="${V20_DIR}" \
      --grpo-adapter-dir="${V21_CKPT}" \
      --output-dir="${V21_DIR}"
  fi

  R4_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz"
  if [[ "${LIVE_WHITECIRCLE}" == "1" && -n "${WHITECIRCLE_API_KEY:-}" ]]; then
    echo "[Round 4/4] Running live native Halo WhiteCircleScorer trajectory scoring into ${TRAIN_OUT}..."
    SRC_V20_GZ="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz"
    SRC_V21_GZ="${R3_DATA:-${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v21_round3_multiturn_sampled_grpo.jsonl.gz}"
    R4_DATA="$(score_live_whitecircle_v22_dataset "${SRC_V20_GZ}" "${SRC_V21_GZ}" "${V21_DIR}/tokenizer.json" "${TRAIN_OUT}/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz")"
  elif [[ ! -f "${R4_DATA}" ]]; then
    R4_DATA="$(download_hf_dataset_file "v22_whitecircle_multiturn_sampled_grpo.jsonl.gz" "${TRAIN_OUT}/hf_data")"
  fi

  echo "[Round 4/4] Merging v21 r=64 adapter (${V21_DIR}) into ephemeral BF16 base..."
  python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir="${V21_DIR}" \
    --output_dir="${TRAIN_OUT}/v21_merged_bf16" \
    --dtype=bfloat16 \
    --device_map=cuda:0

  sed "s|data/halo_offline_grpo/v22_whitecircle_multiturn_sampled_grpo.jsonl.gz|${R4_DATA}|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_v22_whitecircle_lora.yaml" > "${TRAIN_OUT}/v22_whitecircle.resolved.yaml"
  apply_yaml_seed_override "${TRAIN_OUT}/v22_whitecircle.resolved.yaml" "${TRAIN_SEED}"
  echo "[Round 4/4] Training v22 Native-Halo WhiteCircleScorer Multi-Turn Reinforce DAPO (r=16, alpha=32, kl_beta=0.05, lr=8e-6, 2 epochs, seed=${V22_SEED})..."
  "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v22_whitecircle.resolved.yaml" \
    --model_name_or_path="${TRAIN_OUT}/v21_merged_bf16" \
    --gradient_accumulation_steps="${GRAD_ACCUM}" \
    --seed="${V22_SEED}" \
    --output_dir="${TRAIN_OUT}/v22_raw_ckpts" \
    --overwrite_output_dir=true \
    --report_to=none
  rm -rf "${TRAIN_OUT}/v21_merged_bf16"
  V22_CKPT="$(ls -td "${TRAIN_OUT}"/v22_raw_ckpts/checkpoint-* | head -1)"

  echo "[Round 4/4] Composing standalone r=80, alpha=160 PEFT LoRA adapter (delta_scale=${V22_DELTA_SCALE}) over thinkingmachines/Inkling-2-Mini..."
  python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
    --scale-adapter-dir="${V22_CKPT}" \
    --scale="${V22_DELTA_SCALE}" \
    --base-model-id="thinkingmachines/Inkling-2-Mini" \
    --output-dir="${TRAIN_OUT}/v22_delta_scaled"
  python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
    --sft-adapter-dir="${V21_DIR}" \
    --grpo-adapter-dir="${TRAIN_OUT}/v22_delta_scaled" \
    --base-model-id="thinkingmachines/Inkling-2-Mini" \
    --output-dir="${TRAIN_OUT}/inkling2-mini-v22-whitecircle-lora"
  rm -rf "${TRAIN_OUT}/v22_delta_scaled"
  echo "[Done] Standalone r=80, alpha=160 v22 LoRA adapter written to ${TRAIN_OUT}/inkling2-mini-v22-whitecircle-lora"
  echo "FINAL_ADAPTER_DIR=${TRAIN_OUT}/inkling2-mini-v22-whitecircle-lora"
elif [[ "${TRAIN_MODE}" == "v20_round2" ]]; then
  R1_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz"
  if [[ ! -f "${R1_DATA}" ]]; then
    R1_DATA="${TRAIN_OUT}/v19_multiturn_sampled_grpo.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --preset=v19 --rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=16 --seed=42 --output="${TRAIN_OUT}/v19_raw.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --preset=v19 --merge-inputs "${TRAIN_OUT}/v19_raw.jsonl.gz" --seed=42 --output="${R1_DATA}"
  fi
  sed "s|data/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz|${R1_DATA}|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/v19_round1.resolved.yaml"
  echo "[1/4] Round 1 (v19): Halo Zero-SFT 24-Layer Text-Attention Multi-Turn Reinforce DAPO (r=32, alpha=64, kl_beta=0.03, nproc=${NPROC}, grad_accum=${GRAD_ACCUM})..."
  "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v19_round1.resolved.yaml" \
    --gradient_accumulation_steps="${GRAD_ACCUM}" \
    --output_dir="${TRAIN_OUT}/v19_raw_ckpts" \
    --overwrite_output_dir=true \
    --report_to=none
  V19_CKPT="$(ls -td "${TRAIN_OUT}"/v19_raw_ckpts/checkpoint-* | head -1)"

  echo "[2/4] Folding Round-1 r=32 adapter into M_v19 BF16 reference base..."
  python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir="${V19_CKPT}" \
    --output_dir="${TRAIN_OUT}/v19_merged_bf16" \
    --dtype=bfloat16 \
    --device_map=cuda:0

  R2_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz"
  if [[ ! -f "${R2_DATA}" ]]; then
    R2_DATA="${TRAIN_OUT}/v20_round2_multiturn_sampled_grpo.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --preset=v20 --adapter-dir="${V19_CKPT}" --rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=12 --seed=1042 --output="${TRAIN_OUT}/v20_raw.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --preset=v20 --merge-inputs "${TRAIN_OUT}/v20_raw.jsonl.gz" --seed=1042 --output="${R2_DATA}"
  fi
  sed "s|data/halo_offline_grpo/v20_round2_multiturn_sampled_grpo.jsonl.gz|${R2_DATA}|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_v20_round2_lora.yaml" > "${TRAIN_OUT}/v20_round2.resolved.yaml"
  echo "[3/4] Round 2 (v20): Halo Decision-Fork Multi-Turn Reinforce DAPO on M_v19 (r=16, alpha=32, kl_beta=0.04, 2 epochs, seed=1042, nproc=${NPROC}, grad_accum=${GRAD_ACCUM})..."
  "${LAUNCHER[@]}" "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/v20_round2.resolved.yaml" \
    --model_name_or_path="${TRAIN_OUT}/v19_merged_bf16" \
    --gradient_accumulation_steps="${GRAD_ACCUM}" \
    --num_train_epochs=2.0 \
    --seed=1042 \
    --output_dir="${TRAIN_OUT}/v20_raw_ckpts" \
    --overwrite_output_dir=true \
    --report_to=none
  rm -rf "${TRAIN_OUT}/v19_merged_bf16"
  V20_CKPT="$(ls -td "${TRAIN_OUT}"/v20_raw_ckpts/checkpoint-* | head -1)"

  echo "[4/4] Exact Rank-48 (alpha=96) PEFT LoRA Composition over thinkingmachines/Inkling-2-Mini..."
  python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
    --sft-adapter-dir="${V19_CKPT}" \
    --grpo-adapter-dir="${V20_CKPT}" \
    --output-dir="${TRAIN_OUT}/inkling2-mini-carveout-lora"
elif [[ "${TRAIN_MODE}" == "attn_grpo" ]]; then
  GRPO_DATA="${CARVEOUT_DATA_TARGET}/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz"
  if [[ ! -f "${GRPO_DATA}" ]]; then
    GRPO_DATA="${TRAIN_OUT}/v19_multiturn_sampled_grpo.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --rollout-temp=1.0 --max-turns=9 --max-new-tokens=2560 --batch-size=32 --seed=42 --output="${TRAIN_OUT}/v19_raw.jsonl.gz"
    python3 "${CARVEOUT_ROOT}/scripts/collect_multiturn_trajectories_v19.py" \
      --merge-inputs "${TRAIN_OUT}/v19_raw.jsonl.gz" --seed=42 --output="${GRPO_DATA}"
  fi
  sed "s|data/halo_offline_grpo/v19_multiturn_sampled_grpo.jsonl.gz|${GRPO_DATA}|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/offline_grpo_attn.resolved.yaml"
  echo "[1/1] Halo Zero-SFT 24-Layer Text-Attention Multi-Turn Sampled-Token Reinforce DAPO GRPO (r=32, alpha=64, frozen MoE experts) on Base Inkling-2-Mini..."
  python3 "${CARVEOUT_ROOT}/scripts/halo_multiturn_dapo_train.py" "${TRAIN_OUT}/offline_grpo_attn.resolved.yaml" \
    --output_dir="${TRAIN_OUT}/inkling2-mini-carveout-lora" \
    --overwrite_output_dir=true \
    --report_to=none
  if [[ -n "${CARVEOUT_LORA_SCALE:-}" ]]; then
    RAW_CKPT="$(ls -td "${TRAIN_OUT}"/inkling2-mini-carveout-lora/checkpoint-* | head -1)"
    python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
      --scale-adapter-dir="${RAW_CKPT}" \
      --scale="${CARVEOUT_LORA_SCALE}" \
      --output-dir="${TRAIN_OUT}/inkling2-mini-carveout-scaled-lora"
  fi
elif [[ "${TRAIN_MODE}" == "attn_sft" ]]; then
  SFT_DATA="${CARVEOUT_DATA_TARGET}/halo_sft/train_sft_verified.jsonl"
  if [[ ! -f "${SFT_DATA}" ]]; then
    SFT_DATA="${TRAIN_OUT}/train_sft_verified.jsonl"
    python3 "${CARVEOUT_ROOT}/scripts/build_native_4turn_sft.py" --out-train="${SFT_DATA}" --out-val="${TRAIN_OUT}/val_sft_verified.jsonl"
  fi
  sed "s|data/halo_sft/train_sft_verified.jsonl|${SFT_DATA}|" \
    "${CARVEOUT_ROOT}/configs/halo/sft_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/sft_inkling2_mini_lora.resolved.yaml"
  echo "[1/1] Halo 24-Layer Text-Attention LoRA SFT (r=16, alpha=32, frozen MoE experts) on Base Inkling-2-Mini..."
  python3 "${HALO_ROOT}/scripts/training/sft.py" "${TRAIN_OUT}/sft_inkling2_mini_lora.resolved.yaml" \
    --output_dir="${TRAIN_OUT}/inkling2-mini-carveout-lora" \
    --overwrite_output_dir=true \
    --report_to=none
  if [[ -n "${CARVEOUT_LORA_SCALE:-}" ]]; then
    RAW_CKPT="$(ls -td "${TRAIN_OUT}"/inkling2-mini-carveout-lora/checkpoint-* | head -1)"
    python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
      --scale-adapter-dir="${RAW_CKPT}" \
      --scale="${CARVEOUT_LORA_SCALE}" \
      --output-dir="${TRAIN_OUT}/inkling2-mini-carveout-scaled-lora"
  fi
elif [[ "${TRAIN_MODE}" == "direct_grpo" ]]; then
  sed "s|data/halo_offline_grpo/minimal_edit_v8_grpo.jsonl|${CARVEOUT_DATA_TARGET}/halo_offline_grpo/minimal_edit_v8_grpo.jsonl|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_direct_lora.yaml" > "${TRAIN_OUT}/direct_grpo.resolved.yaml"
  echo "[1/1] Halo Mixed Expert+Attention Offline GRPO Ablation on Base Inkling-2-Mini..."
  torchrun --nproc_per_node=1 "${HALO_ROOT}/scripts/training/grpo/offline.py" "${TRAIN_OUT}/direct_grpo.resolved.yaml" \
    --output_dir="${TRAIN_OUT}/inkling2-mini-direct-grpo-lora" \
    --overwrite_output_dir=true \
    --report_to=none
else
  sed "s|data/halo_sft/train_sft_verified.jsonl|${CARVEOUT_DATA_TARGET}/halo_sft/train_sft_verified.jsonl|" \
    "${CARVEOUT_ROOT}/configs/halo/sft_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/sft_inkling2_mini_lora.resolved.yaml"
  echo "[1/4] Stage 1: 24-Layer Text-Attention LoRA SFT on thinkingmachines/Inkling-2-Mini..."
  python3 "${HALO_ROOT}/scripts/training/sft.py" "${TRAIN_OUT}/sft_inkling2_mini_lora.resolved.yaml" \
    --output_dir="${TRAIN_OUT}/sft_lora" \
    --overwrite_output_dir=true \
    --report_to=none

  SFT_CKPT="$(ls -td "${TRAIN_OUT}"/sft_lora/checkpoint-* | head -1)"

  echo "[2/4] Stage 2: Folding Stage-1 SFT LoRA into standalone BF16 base..."
  python3 "${HALO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir="${SFT_CKPT}" \
    --output_dir="${TRAIN_OUT}/sft_merged_bf16" \
    --dtype=bfloat16 \
    --device_map=cuda:0

  sed "s|data/halo_offline_grpo/onpolicy_v5_reinforce_grpo.jsonl|${CARVEOUT_DATA_TARGET}/halo_offline_grpo/onpolicy_v5_reinforce_grpo.jsonl|" \
    "${CARVEOUT_ROOT}/configs/halo/offline_grpo_inkling2_mini_lora.yaml" > "${TRAIN_OUT}/offline_grpo.resolved.yaml"
  echo "[3/4] Stage 3: Multi-Turn Step-Forked, Turn-Clean Offline GRPO (z_norm + kl_beta=0.04)..."
  python3 "${HALO_ROOT}/scripts/training/grpo/offline.py" "${TRAIN_OUT}/offline_grpo.resolved.yaml" \
    --model_name_or_path="${TRAIN_OUT}/sft_merged_bf16" \
    --output_dir="${TRAIN_OUT}/offline_grpo_lora" \
    --overwrite_output_dir=true \
    --report_to=none
  rm -rf "${TRAIN_OUT}/sft_merged_bf16"

  GRPO_CKPT="$(ls -td "${TRAIN_OUT}"/offline_grpo_lora/checkpoint-* | head -1)"

  echo "[4/4] Stage 4: Exact Rank-32 LoRA Composition over thinkingmachines/Inkling-2-Mini..."
  python3 "${CARVEOUT_ROOT}/scripts/combine_peft_lora_adapters.py" \
    --sft-adapter-dir="${SFT_CKPT}" \
    --grpo-adapter-dir="${GRPO_CKPT}" \
    --output-dir="${TRAIN_OUT}/inkling2-mini-carveout-combined-lora"
fi
