#!/usr/bin/env python3
"""Consolidated `1x B200` Modal Validity & `ClauseShield-Mistral` Post-Training Runner.

Runs all 4 post-training & external-validity deliverables on `1x B200`
(`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, mounting `carveout-halo-runs` at `/mnt/halo`,
with atomic per-stage checkpointing on `/mnt/halo` and leaving `0` running containers):

1. Stage 3 (`ft-mistral` `ClauseShield-Mistral` 1-GPU BF16 LoRA Offline DAPO Training):
   `torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/offline.py` on
   `configs/halo/offline_grpo_ministral3_8b_clauseshield_lora.yaml` &
   `data/halo_offline_grpo/redlinerl_ministral3_dapo.jsonl` -> exports `< 60 MB` BF16
   PEFT adapter to `checkpoints/clauseshield-ministral3-8b-dapo-lora/`.
2. Stage 4 (`ft-mistral` Base vs `ClauseShield-Mistral` 3-Seed `CarveoutBench` `test.jsonl`
   + Zero-Shot `ContractNLI` + General Non-Regression):
   -> `artifacts/eval_ministral3_base_3seed.json`,
      `artifacts/eval_clauseshield_ministral3_3seed.json`,
      `artifacts/eval_contractnli_ministral3.json`,
      `artifacts/eval_general_ministral3.json`.
3. Stage 1 (`ft-inkling` Clean `CarveoutRealWeb` 3-Seed Eval, `30` eps x seeds `42,43,44`
   at `max_new_tokens=2560`): Base `thinkingmachines/Inkling-2-Mini` vs `CARVEOUT` (`v20`)
   -> `artifacts/eval_transfer_base_3seed.json` & `artifacts/eval_transfer_carveout_3seed.json`.
4. Stage 2 (`ft-inkling` Zero-Shot Stanford `ContractNLI` External Validity, `120` official
   EMNLP NDA items): Base vs `CARVEOUT` (`v20`) -> `artifacts/eval_contractnli_inkling2.json`.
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
ESTIMATED_HOURS = 0.36  # 21.6 min cap -> $2.25
ESTIMATED_USD = round(ESTIMATED_HOURS * MODAL_B200_HOURLY_USD, 2)


def build_consolidated_plan() -> dict[str, Any]:
    return {
        "runner": "modal_validity_and_mistral_runner",
        "gpu": "1x B200",
        "container_image": HALO_BLACKWELL_IMAGE,
        "volume": "carveout-halo-runs:/mnt/halo",
        "estimated_minutes": round(ESTIMATED_HOURS * 60.0, 1),
        "estimated_usd": ESTIMATED_USD,
        "stages": [
            "Stage 3: ft-mistral ClauseShield-Mistral 1-GPU BF16 LoRA Offline DAPO training (torchrun --nproc_per_node=1)",
            "Stage 4: ft-mistral Base vs ClauseShield-Mistral 3-seed test.jsonl + ContractNLI + General",
            "Stage 1: ft-inkling Clean CarveoutRealWeb 3-seed eval (30 eps x seeds 42,43,44, max_new_tokens=2560)",
            "Stage 2: ft-inkling Zero-Shot Stanford ContractNLI (120 official EMNLP test items)",
        ],
    }


try:
    import modal  # type: ignore[import-not-found]

    app = modal.App("carveout-validity-and-mistral-b200")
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
        .add_local_dir(str(ROOT / "scripts"), remote_path="/carveout/scripts")
        .add_local_dir(str(ROOT / "data" / "carveout_bench"), remote_path="/carveout/data/carveout_bench")
        .add_local_dir(str(ROOT / "data" / "real_world_transfer"), remote_path="/carveout/data/real_world_transfer")
        .add_local_dir(str(ROOT / "data" / "external_validity"), remote_path="/carveout/data/external_validity")
        .add_local_file(
            str(ROOT / "data" / "halo_offline_grpo" / "redlinerl_ministral3_dapo.jsonl"),
            remote_path="/carveout/data/halo_offline_grpo/redlinerl_ministral3_dapo.jsonl",
        )
        .add_local_file(
            str(ROOT / "checkpoints" / "inkling2-mini-carveout-lora" / "adapter_config.json"),
            remote_path="/carveout/checkpoints/inkling2-mini-carveout-lora/adapter_config.json",
        )
        .add_local_file(
            str(ROOT / "checkpoints" / "inkling2-mini-carveout-lora" / "adapter_model.safetensors"),
            remote_path="/carveout/checkpoints/inkling2-mini-carveout-lora/adapter_model.safetensors",
        )
    )

    @app.function(image=halo_img, gpu="B200", volumes={"/mnt/halo": halo_vol}, timeout=3600)
    def run_all_four_stages_remote() -> dict[str, Any]:
        import gc
        import shutil
        import subprocess
        import torch
        from safetensors.torch import load_file, save_file

        if "/carveout" not in sys.path:
            sys.path.insert(0, "/carveout")
        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")

        from carveout.dataset.compiler import load_episodes_jsonl
        from scripts.eval_contractnli_zeroshot import evaluate_model_on_contractnli
        from scripts.eval_general_non_regression import evaluate_general_prompts
        from scripts.eval_inkling2_sandbox import (
            evaluate_sandbox_split,
            fold_halo_adapter_in_memory,
            load_inkling2_for_eval,
        )

        t_session0 = time.monotonic()
        for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "checkpoints/validity_and_mistral_reports"):
            Path(f"/mnt/halo/{sub}").mkdir(parents=True, exist_ok=True)

        report_store = Path("/mnt/halo/checkpoints/validity_and_mistral_reports")
        reports: dict[str, Any] = {}
        stage_timings: dict[str, float] = {}

        def _save_rep(name: str, payload: dict[str, Any]) -> None:
            reports[name] = payload
            (report_store / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        def _load_cached_rep(name: str) -> dict[str, Any] | None:
            p = report_store / name
            if p.exists():
                obj = json.loads(p.read_text(encoding="utf-8"))
                reports[name] = obj
                return obj
            return None

        rw_episodes = load_episodes_jsonl(Path("/carveout/data/real_world_transfer/eval.jsonl"))
        test_episodes = load_episodes_jsonl(Path("/carveout/data/carveout_bench/test.jsonl"))
        cnli_items = [
            json.loads(ln)
            for ln in Path("/carveout/data/external_validity/contractnli_test_120.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(rw_episodes) == 30, f"Expected 30 CarveoutRealWeb episodes, got {len(rw_episodes)}"
        assert len(test_episodes) == 90, f"Expected 90 CarveoutBench test episodes, got {len(test_episodes)}"
        assert len(cnli_items) == 120, f"Expected 120 ContractNLI items, got {len(cnli_items)}"

        # =====================================================================
        # STAGE 3: ClauseShield-Mistral 1-GPU BF16 LoRA Offline DAPO Training
        # =====================================================================
        t0 = time.monotonic()
        raw_train_out = Path("/mnt/halo/checkpoints/clauseshield-ministral3-8b-dapo-lora-raw")
        export_adapter_dir = Path("/mnt/halo/checkpoints/clauseshield-ministral3-8b-dapo-lora")
        cached_train_tel = _load_cached_rep("eval_clauseshield_ministral3_train_telemetry.json")
        if cached_train_tel is not None and (export_adapter_dir / "adapter_model.safetensors").exists():
            stage_timings["stage3_ministral3_train_s"] = float(cached_train_tel.get("train_wall_seconds", 0.0))
            print(
                f"\n=== [STAGE 3] Reusing verified ClauseShield-Mistral BF16 adapter on /mnt/halo "
                f"({cached_train_tel.get('adapter_size_mb')} MB, {cached_train_tel.get('adapter_total_params')} params) ===",
                flush=True,
            )
        else:
            if raw_train_out.exists():
                shutil.rmtree(raw_train_out)
            if export_adapter_dir.exists():
                shutil.rmtree(export_adapter_dir)

            train_cmd = [
                "torchrun",
                "--nproc_per_node=1",
                "/workspace/scripts/training/grpo/offline.py",
                "/carveout/configs/halo/offline_grpo_ministral3_8b_clauseshield_lora.yaml",
                f"--output_dir={raw_train_out}",
                "--overwrite_output_dir=true",
                "--report_to=none",
            ]
            print(f"\n=== [STAGE 3] Training ClauseShield-Mistral via Halo Offline GRPO ===\n  cmd: {' '.join(train_cmd)}", flush=True)
            train_proc = subprocess.Popen(
                train_cmd,
                cwd="/carveout",
                env={**os.environ, "PYTHONPATH": "/workspace:/carveout"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert train_proc.stdout is not None
            for line in train_proc.stdout:
                print(line, end="", flush=True)
            train_rc = train_proc.wait()
            if train_rc != 0:
                raise RuntimeError(f"Stage 3 ClauseShield-Mistral training failed (rc={train_rc})")

            if (raw_train_out / "adapter_config.json").exists():
                ckpt_src = raw_train_out
            else:
                ckpts = sorted(
                    raw_train_out.glob("checkpoint-*"),
                    key=lambda p: int(p.name.rsplit("-", 1)[-1]),
                )
                if not ckpts:
                    raise RuntimeError(f"No checkpoint-* directory produced under {raw_train_out}")
                ckpt_src = ckpts[-1]

            export_adapter_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt_src / "adapter_config.json", export_adapter_dir / "adapter_config.json")
            raw_st = load_file(str(ckpt_src / "adapter_model.safetensors"))
            bf16_st = {
                k: (v.to(dtype=torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous())
                for k, v in raw_st.items()
            }
            save_file(bf16_st, str(export_adapter_dir / "adapter_model.safetensors"))

            trainer_state_obj: dict[str, Any] = {}
            if (ckpt_src / "trainer_state.json").exists():
                shutil.copy2(ckpt_src / "trainer_state.json", export_adapter_dir / "trainer_state.json")
                trainer_state_obj = json.loads((ckpt_src / "trainer_state.json").read_text(encoding="utf-8"))

            adapter_bytes_mb = round((export_adapter_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
            if adapter_bytes_mb >= 60.0:
                raise RuntimeError(f"ClauseShield-Mistral adapter size {adapter_bytes_mb} MB >= 60 MB cap!")

            stage_timings["stage3_ministral3_train_s"] = round(time.monotonic() - t0, 2)
            train_telemetry = {
                "model_name_or_path": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                "config": "configs/halo/offline_grpo_ministral3_8b_clauseshield_lora.yaml",
                "dataset": "data/halo_offline_grpo/redlinerl_ministral3_dapo.jsonl",
                "checkpoint_source": ckpt_src.name,
                "adapter_num_tensors": len(bf16_st),
                "adapter_total_params": int(sum(v.numel() for v in bf16_st.values())),
                "adapter_size_mb": adapter_bytes_mb,
                "train_wall_seconds": stage_timings["stage3_ministral3_train_s"],
                "global_step": trainer_state_obj.get("global_step"),
                "log_history": trainer_state_obj.get("log_history", []),
            }
            _save_rep("eval_clauseshield_ministral3_train_telemetry.json", train_telemetry)
            halo_vol.commit()

        # =====================================================================
        # STAGE 4: Ministral-3-8B Base vs ClauseShield-Mistral (Incremental Resume)
        # =====================================================================
        m3_id = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
        m3_base_3seed = _load_cached_rep("eval_ministral3_base_3seed.json")
        gen_m3_base = _load_cached_rep("eval_general_ministral3_base.json")
        m3_tuned_3seed = _load_cached_rep("eval_clauseshield_ministral3_3seed.json")
        cnli_m3_report = _load_cached_rep("eval_contractnli_ministral3.json")
        gen_m3_report = _load_cached_rep("eval_general_ministral3.json")

        need_m3_base = (m3_base_3seed is None) or (gen_m3_base is None) or (cnli_m3_report is None)
        need_m3_tuned = (m3_tuned_3seed is None) or (cnli_m3_report is None) or (gen_m3_report is None)

        if need_m3_base or need_m3_tuned:
            print(f"\n=== [STAGE 4] Loading {m3_id} (need_base={need_m3_base}, need_tuned={need_m3_tuned}) ===", flush=True)
            t_m3_load = time.monotonic()
            m3_model, m3_tok, m3_eos = load_inkling2_for_eval(m3_id, None)
            m3_load_s = round(time.monotonic() - t_m3_load, 2)

            if m3_base_3seed is None:
                t0 = time.monotonic()
                m3_base_3seed = evaluate_sandbox_split(
                    test_episodes,
                    base_model=m3_id,
                    adapter_dir=None,
                    seeds=[42, 43, 44],
                    temperature=0.6,
                    reasoning_effort="low",
                    batch_size=135,
                    max_turns=6,
                    max_new_tokens=2048,
                    preloaded=(m3_model, m3_tok, m3_eos),
                )
                m3_base_3seed["model_load_seconds"] = m3_load_s
                _save_rep("eval_ministral3_base_3seed.json", m3_base_3seed)
                stage_timings["stage4a_m3_base_test_s"] = round(time.monotonic() - t0, 2)
                halo_vol.commit()

            cnli_m3_base = cnli_m3_report["base"] if cnli_m3_report is not None else None
            if cnli_m3_base is None:
                cnli_m3_base = evaluate_model_on_contractnli(
                    cnli_items,
                    base_model=m3_id,
                    adapter_dir=None,
                    batch_size=120,
                    max_turns=4,
                    max_new_tokens=1024,
                    preloaded=(m3_model, m3_tok, m3_eos),
                )
            if gen_m3_base is None:
                gen_m3_base = evaluate_general_prompts(
                    base_model=m3_id,
                    adapter_dir=None,
                    preloaded=(m3_model, m3_tok, m3_eos),
                )
                _save_rep("eval_general_ministral3_base.json", gen_m3_base)
                halo_vol.commit()

            if need_m3_tuned:
                print("\n>>> Folding ClauseShield-Mistral LoRA into Ministral-3-8B in-memory...", flush=True)
                t_m3_fold = time.monotonic()
                m3_model = fold_halo_adapter_in_memory(m3_model, export_adapter_dir)
                m3_fold_s = round(time.monotonic() - t_m3_fold, 2)

                if m3_tuned_3seed is None:
                    t0 = time.monotonic()
                    m3_tuned_3seed = evaluate_sandbox_split(
                        test_episodes,
                        base_model=m3_id,
                        adapter_dir="checkpoints/clauseshield-ministral3-8b-dapo-lora",
                        seeds=[42, 43, 44],
                        temperature=0.6,
                        reasoning_effort="low",
                        batch_size=135,
                        max_turns=6,
                        max_new_tokens=2048,
                        preloaded=(m3_model, m3_tok, m3_eos),
                    )
                    m3_tuned_3seed["model_load_seconds"] = m3_fold_s
                    _save_rep("eval_clauseshield_ministral3_3seed.json", m3_tuned_3seed)
                    stage_timings["stage4b_m3_tuned_test_s"] = round(time.monotonic() - t0, 2)
                    halo_vol.commit()

                if cnli_m3_report is None:
                    cnli_m3_tuned = evaluate_model_on_contractnli(
                        cnli_items,
                        base_model=m3_id,
                        adapter_dir="checkpoints/clauseshield-ministral3-8b-dapo-lora",
                        batch_size=120,
                        max_turns=4,
                        max_new_tokens=1024,
                        preloaded=(m3_model, m3_tok, m3_eos),
                    )
                    assert cnli_m3_base is not None
                    cnli_m3_report = {
                        "benchmark": "ContractNLI (Koreeda & Manning, EMNLP 2021 — Official Test Split, CC-BY-4.0)",
                        "num_items": len(cnli_items),
                        "base": cnli_m3_base,
                        "post_trained": cnli_m3_tuned,
                        "delta_label_accuracy": round(cnli_m3_tuned["label_accuracy"] - cnli_m3_base["label_accuracy"], 4),
                        "delta_macro_f1": round(cnli_m3_tuned["macro_f1"] - cnli_m3_base["macro_f1"], 4),
                        "delta_evidence_recall": round(
                            cnli_m3_tuned["read_verified_evidence_recall"] - cnli_m3_base["read_verified_evidence_recall"], 4
                        ),
                        "delta_strict_grounded_accuracy": round(
                            cnli_m3_tuned["strict_grounded_nli_accuracy"] - cnli_m3_base["strict_grounded_nli_accuracy"], 4
                        ),
                    }
                    _save_rep("eval_contractnli_ministral3.json", cnli_m3_report)
                    halo_vol.commit()

                if gen_m3_report is None:
                    t0 = time.monotonic()
                    print("\n>>> [Stage 4B-General] Running 20-prompt General Non-Regression on ClauseShield-Mistral...", flush=True)
                    gen_m3_tuned = evaluate_general_prompts(
                        base_model=m3_id,
                        adapter_dir="checkpoints/clauseshield-ministral3-8b-dapo-lora",
                        preloaded=(m3_model, m3_tok, m3_eos),
                    )
                    assert gen_m3_base is not None
                    gen_m3_report = {
                        **gen_m3_tuned,
                        "base": {k: v for k, v in gen_m3_base.items() if k != "results"},
                        "post_trained": {k: v for k, v in gen_m3_tuned.items() if k != "results"},
                        "delta_pass_rate": round(gen_m3_tuned["pass_rate"] - gen_m3_base["pass_rate"], 4),
                    }
                    _save_rep("eval_general_ministral3.json", gen_m3_report)
                    stage_timings["stage4b_m3_tuned_gen_s"] = round(time.monotonic() - t0, 2)
                    print(
                        f"[Stage 4 DONE] Ministral-3 General: pass_rate {gen_m3_base['pass_rate']} -> {gen_m3_tuned['pass_rate']}",
                        flush=True,
                    )
                    halo_vol.commit()

            del m3_model, m3_tok
            gc.collect()
            torch.cuda.empty_cache()

        # =====================================================================
        # STAGES 1 & 2: Inkling-2-Mini Base vs CARVEOUT v20 (1 load + in-place fold)
        # =====================================================================
        transfer_base = _load_cached_rep("eval_transfer_base_3seed.json")
        cnli_ink_base_cached = _load_cached_rep("eval_contractnli_inkling2_base.json")
        transfer_carveout = _load_cached_rep("eval_transfer_carveout_3seed.json")
        cnli_ink_report = _load_cached_rep("eval_contractnli_inkling2.json")

        need_ink_base = (transfer_base is None) or (cnli_ink_base_cached is None and cnli_ink_report is None)
        need_ink_tuned = (transfer_carveout is None) or (cnli_ink_report is None)

        if need_ink_base or need_ink_tuned:
            print("\n=== [STAGE 1+2] Loading thinkingmachines/Inkling-2-Mini Base once ===", flush=True)
            t_ink_load = time.monotonic()
            ink_model, ink_tok, ink_eos = load_inkling2_for_eval("thinkingmachines/Inkling-2-Mini", None)
            ink_load_s = round(time.monotonic() - t_ink_load, 2)
            print(f"Loaded Inkling-2-Mini Base in {ink_load_s}s", flush=True)

            if transfer_base is None:
                t0 = time.monotonic()
                print("\n>>> [Stage 1A] Evaluating Base Inkling-2-Mini on CarveoutRealWeb (30 eps x 3 seeds = 90 lockstep)...", flush=True)
                transfer_base = evaluate_sandbox_split(
                    rw_episodes,
                    base_model="thinkingmachines/Inkling-2-Mini",
                    adapter_dir=None,
                    seeds=[42, 43, 44],
                    temperature=0.6,
                    reasoning_effort="low",
                    batch_size=90,
                    max_turns=6,
                    max_new_tokens=2560,
                    preloaded=(ink_model, ink_tok, ink_eos),
                )
                transfer_base["model_load_seconds"] = ink_load_s
                _save_rep("eval_transfer_base_3seed.json", transfer_base)
                stage_timings["stage1a_transfer_base_s"] = round(time.monotonic() - t0, 2)
                halo_vol.commit()

            cnli_ink_base = (
                cnli_ink_report["base"]
                if cnli_ink_report is not None
                else cnli_ink_base_cached
            )
            if cnli_ink_base is None:
                t0 = time.monotonic()
                print("\n>>> [Stage 2A] Evaluating Base Inkling-2-Mini on Zero-Shot ContractNLI (120 items)...", flush=True)
                cnli_ink_base = evaluate_model_on_contractnli(
                    cnli_items,
                    base_model="thinkingmachines/Inkling-2-Mini",
                    adapter_dir=None,
                    batch_size=120,
                    max_turns=4,
                    max_new_tokens=1024,
                    preloaded=(ink_model, ink_tok, ink_eos),
                )
                _save_rep("eval_contractnli_inkling2_base.json", cnli_ink_base)
                stage_timings["stage2a_cnli_ink_base_s"] = round(time.monotonic() - t0, 2)
                print(f"[Stage 2A DONE] Base ContractNLI: {cnli_ink_base}", flush=True)
                halo_vol.commit()

            if need_ink_tuned:
                print("\n>>> Folding checkpoints/inkling2-mini-carveout-lora (v20, r=48) into Inkling-2-Mini in-memory...", flush=True)
                t_fold = time.monotonic()
                ink_adapter_path = "/carveout/checkpoints/inkling2-mini-carveout-lora"
                ink_model = fold_halo_adapter_in_memory(ink_model, ink_adapter_path)
                ink_fold_s = round(time.monotonic() - t_fold, 2)

                if transfer_carveout is None:
                    t0 = time.monotonic()
                    print("\n>>> [Stage 1B] Evaluating CARVEOUT v20 on CarveoutRealWeb (30 eps x 3 seeds = 90 lockstep)...", flush=True)
                    transfer_carveout = evaluate_sandbox_split(
                        rw_episodes,
                        base_model="thinkingmachines/Inkling-2-Mini",
                        adapter_dir="checkpoints/inkling2-mini-carveout-lora",
                        seeds=[42, 43, 44],
                        temperature=0.6,
                        reasoning_effort="low",
                        batch_size=90,
                        max_turns=6,
                        max_new_tokens=2560,
                        preloaded=(ink_model, ink_tok, ink_eos),
                    )
                    transfer_carveout["model_load_seconds"] = ink_fold_s
                    _save_rep("eval_transfer_carveout_3seed.json", transfer_carveout)
                    stage_timings["stage1b_transfer_carveout_s"] = round(time.monotonic() - t0, 2)
                    halo_vol.commit()

                if cnli_ink_report is None:
                    t0 = time.monotonic()
                    print("\n>>> [Stage 2B] Evaluating CARVEOUT v20 on Zero-Shot ContractNLI (120 items)...", flush=True)
                    cnli_ink_tuned = evaluate_model_on_contractnli(
                        cnli_items,
                        base_model="thinkingmachines/Inkling-2-Mini",
                        adapter_dir="checkpoints/inkling2-mini-carveout-lora",
                        batch_size=120,
                        max_turns=4,
                        max_new_tokens=1024,
                        preloaded=(ink_model, ink_tok, ink_eos),
                    )
                    stage_timings["stage2b_cnli_ink_tuned_s"] = round(time.monotonic() - t0, 2)
                    assert cnli_ink_base is not None
                    cnli_ink_report = {
                        "benchmark": "ContractNLI (Koreeda & Manning, EMNLP 2021 — Official Test Split, CC-BY-4.0)",
                        "num_items": len(cnli_items),
                        "base": cnli_ink_base,
                        "post_trained": cnli_ink_tuned,
                        "delta_label_accuracy": round(cnli_ink_tuned["label_accuracy"] - cnli_ink_base["label_accuracy"], 4),
                        "delta_macro_f1": round(cnli_ink_tuned["macro_f1"] - cnli_ink_base["macro_f1"], 4),
                        "delta_evidence_recall": round(
                            cnli_ink_tuned["read_verified_evidence_recall"] - cnli_ink_base["read_verified_evidence_recall"], 4
                        ),
                        "delta_strict_grounded_accuracy": round(
                            cnli_ink_tuned["strict_grounded_nli_accuracy"] - cnli_ink_base["strict_grounded_nli_accuracy"], 4
                        ),
                    }
                    _save_rep("eval_contractnli_inkling2.json", cnli_ink_report)
                    print(f"[Stage 2 DONE] Inkling-2 ContractNLI summary: {json.dumps(cnli_ink_report)}", flush=True)
                    halo_vol.commit()

        total_gpu_s = round(time.monotonic() - t_session0, 2)
        stage_timings["total_gpu_seconds"] = total_gpu_s
        stage_timings["total_gpu_minutes"] = round(total_gpu_s / 60.0, 2)
        stage_timings["measured_modal_usd"] = round((total_gpu_s / 3600.0) * MODAL_B200_HOURLY_USD, 4)

        halo_vol.commit()

        adapter_files: dict[str, bytes] = {
            "adapter_config.json": (export_adapter_dir / "adapter_config.json").read_bytes(),
            "adapter_model.safetensors": (export_adapter_dir / "adapter_model.safetensors").read_bytes(),
        }
        if (export_adapter_dir / "trainer_state.json").exists():
            adapter_files["trainer_state.json"] = (export_adapter_dir / "trainer_state.json").read_bytes()

        return {
            "status": "completed",
            "gpu": torch.cuda.get_device_name(0),
            "stage_timings": stage_timings,
            "reports": reports,
            "adapter_files": adapter_files,
        }

except ImportError:
    app = None


def _load_modal_env_from_dotenv() -> None:
    """Populate MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from local gitignored `.env` if unset in shell."""
    env_p = ROOT / ".env"
    if not env_p.exists():
        return
    for raw in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'").strip('"')
        if k in {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} and k not in os.environ and v:
            os.environ[k] = v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Consolidated 1x B200 Validity + ClauseShield-Mistral Modal runner.")
    parser.add_argument("--dry-run", action="store_true", help="Verify security audit + BudgetGuard plan without GPU spend")
    args = parser.parse_args(argv)

    plan = build_consolidated_plan()
    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Blocked Modal upload — outbound security audit failed: {sec['violations']}")

    guard = BudgetGuard()
    projected = guard.check_can_spend("modal", plan["estimated_usd"])
    plan["budget_guard_projected_modal_usd"] = str(projected)

    if args.dry_run or app is None:
        plan["mode"] = "dry_run_verified"
        print(json.dumps(plan, indent=2))
        return 0

    _load_modal_env_from_dotenv()
    guard.record_spend("modal", plan["estimated_usd"], operation="modal_consolidated_validity_and_mistral_b200")

    with modal.enable_output(), app.run():
        res = run_all_four_stages_remote.remote()

    art_dir = ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    for fname, payload in res["reports"].items():
        if fname == "eval_contractnli_inkling2_base.json":
            continue
        (art_dir / fname).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    local_ckpt = ROOT / "checkpoints" / "clauseshield-ministral3-8b-dapo-lora"
    local_ckpt.mkdir(parents=True, exist_ok=True)
    for fname, raw_bytes in res["adapter_files"].items():
        (local_ckpt / fname).write_bytes(raw_bytes)

    receipt = {
        "status": res["status"],
        "gpu": res["gpu"],
        "stage_timings": res["stage_timings"],
        "saved_artifacts": sorted(k for k in res["reports"].keys() if k != "eval_contractnli_inkling2_base.json"),
        "saved_adapter_dir": "checkpoints/clauseshield-ministral3-8b-dapo-lora",
        "adapter_size_mb": round((local_ckpt / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
    }
    (art_dir / "modal_validity_and_mistral_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
