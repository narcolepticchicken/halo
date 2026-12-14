#!/usr/bin/env python3
"""Package CARVEOUT + Turnkey Google Colab Pro+ (A100 80GB / H100 80GB) Notebook.

Creates:
1. `notebooks/Carveout_Halo_Colab_Runner.ipynb` — disconnect-safe Colab notebook
   modeled on a standard `MyDrive/` workflow: mounts Google Drive, unpacks
   `carveout-colab-bundle.tar.gz`, clones `whitecircle/halo` (`competition`
   commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`), auto-sizes `max_length`
   to the detected GPU (`A100 80GB` vs `H100 80GB` / `B200`), runs:
     - Stage 1: Gate-1 Smoke (20 SFT + 5 Offline GRPO steps)
     - Stage 2: Full `Inkling-2-Mini` 1-GPU LoRA SFT (3 epochs) + `6-of-24`
       Looped-Layer LoRA ablation (`layers 6..11`)
     - Stage 3: Turn-Clean State-Forked Offline GRPO (`use_chunked_grpo_logprobs: true`)
     - Stage 4: 3-Seed Counterfactual Triplet Eval (`seeds 42, 43, 44`) + Drive sync
2. `dist/carveout-colab-bundle.tar.gz` — compact self-contained archive ready to
   drop into `MyDrive/carveout-halo-colab/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.outbound_security_audit import audit_directory  # noqa: E402

HALO_BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in source.strip("\n").splitlines()],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in source.strip("\n").splitlines()],
    }


def build_colab_notebook() -> dict:
    cells = [
        _md_cell(
            f"""# CARVEOUT — Halo 1.3.0 Single-GPU Colab Pro+ Training & 3-Seed Eval Suite
**Primary Model:** `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` active looped MoE, `EP1` 1-GPU LoRA)  
**Gate-1 Fallback Toggle:** Set `MODEL_LANE = "ministral3_14b"` for `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`ft-mistral`)  
**Pinned Upstream Halo Commit:** `{HALO_BASE_COMMIT}` (`whitecircle/halo` branch `competition`)

### Recommended Colab Runtime
- **1× H100 80 GB** or **1× A100 80 GB** (Colab Pro+ High-RAM).  
- On **80 GB cards**, this notebook automatically sets `--max_length=7168` (`100%` of CarveoutBench rows fit since `max = 6577` tokens; `>92 GB` cards run `10240` for 2-row packing).
- Only lightweight PEFT LoRA adapters (`~35–90 MB`) and JSON evaluation receipts sync to `MyDrive/carveout-halo-colab/` so Colab disconnects lose nothing."""
        ),
        _code_cell(
            """# Cell 1: Mount Google Drive, check GPU VRAM, and select training lane
import os, subprocess, torch
from pathlib import Path

MODEL_LANE = "inkling2_mini"   # "inkling2_mini" (ft-inkling) or "ministral3_14b" (ft-mistral fallback)
RUN_6LAYER_LOOP_ABLATION = True

try:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/carveout-halo-colab")
except ImportError:
    DRIVE_ROOT = Path("/tmp/carveout-halo-colab")

DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
CKPT_ROOT = DRIVE_ROOT / "checkpoints"
CKPT_ROOT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "Select an A100 80GB or H100 80GB GPU runtime in Colab!"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
SFT_MAX_LEN = 10240 if vram_gb >= 92.0 else 7168
print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB) -> SFT_MAX_LEN={SFT_MAX_LEN}, MODEL_LANE={MODEL_LANE}")"""
        ),
        _code_cell(
            f"""# Cell 2: Unpack CARVEOUT bundle & clone pinned whitecircle/halo competition branch
import shutil, subprocess

WORK = Path("/content/work")
WORK.mkdir(parents=True, exist_ok=True)
CARVEOUT_DIR = WORK / "carveout"
HALO_DIR = WORK / "halo"

bundle_tar = DRIVE_ROOT / "carveout-colab-bundle.tar.gz"
assert bundle_tar.exists(), f"Upload dist/carveout-colab-bundle.tar.gz to {{bundle_tar}} first!"

if CARVEOUT_DIR.exists():
    shutil.rmtree(CARVEOUT_DIR)
CARVEOUT_DIR.mkdir(parents=True)
subprocess.run(["tar", "-xzf", str(bundle_tar), "-C", str(CARVEOUT_DIR)], check=True)

if not HALO_DIR.exists():
    subprocess.run(
        ["git", "clone", "--branch", "competition", "https://github.com/whitecircle/halo.git", str(HALO_DIR)],
        check=True,
    )
subprocess.run(["git", "-C", str(HALO_DIR), "checkout", "{HALO_BASE_COMMIT}"], check=True)

# Symlink /content/work/halo/data -> /content/work/carveout/data (Halo 1.3.0 forbids --dataset CLI overrides):
halo_data_link = HALO_DIR / "data"
if not halo_data_link.exists():
    halo_data_link.symlink_to(CARVEOUT_DIR / "data")

# Install Halo's pinned requirements into Colab runtime:
subprocess.run(["pip", "install", "-q", "-e", str(HALO_DIR)], check=True)
print("CARVEOUT & Halo 1.3.0 ready.")"""
        ),
        _code_cell(
            """# Cell 3: Verify CarveoutBench dataset, Seal-1 verifier, and Halo YAML schemas before GPU spend
subprocess.run(["python3", "scripts/validate_halo_configs.py"], cwd=str(CARVEOUT_DIR), check=True)
subprocess.run(["python3", "scripts/run_baselines.py"], cwd=str(CARVEOUT_DIR), check=True)"""
        ),
        _code_cell(
            """# Cell 4: Gate-1 Smoke Check (20 SFT steps + 5 Turn-Clean Offline GRPO steps)
env = {
    **os.environ,
    "CUDA_VISIBLE_DEVICES": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
sft_cfg = (
    CARVEOUT_DIR / "configs/halo/sft_inkling2_mini_lora.yaml"
    if MODEL_LANE == "inkling2_mini"
    else CARVEOUT_DIR / "configs/halo/sft_ministral3_14b_lora.yaml"
)
grpo_cfg = (
    CARVEOUT_DIR / "configs/halo/offline_grpo_inkling2_mini_lora.yaml"
    if MODEL_LANE == "inkling2_mini"
    else CARVEOUT_DIR / "configs/halo/offline_grpo_ministral3_14b_lora.yaml"
)

subprocess.run(
    [
        "python3", "scripts/training/sft.py", str(sft_cfg),
        f"--max_length={SFT_MAX_LEN}",
        "--max_steps=20",
        "--eval_strategy=no",
        "--save_strategy=no",
        "--report_to=none",
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)
subprocess.run(
    [
        "python3", "scripts/training/grpo/offline.py", str(grpo_cfg),
        "--max_steps=5",
        "--eval_strategy=no",
        "--save_strategy=no",
        "--report_to=none",
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)
print("Gate-1 SFT + Offline GRPO smoke PASSED!")"""
        ),
        _code_cell(
            """# Cell 5: Full Halo 1.3.0 LoRA SFT (3 Epochs) + Optional 6-of-24 Looped-Core Ablation
sft_out = CKPT_ROOT / f"carveout-{MODEL_LANE}-sft-lora"
subprocess.run(
    [
        "python3", "scripts/training/sft.py", str(sft_cfg),
        f"--max_length={SFT_MAX_LEN}",
        f"--output_dir={sft_out}",
        "--overwrite_output_dir=true",
        "--report_to=none",
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)

if MODEL_LANE == "inkling2_mini" and RUN_6LAYER_LOOP_ABLATION:
    ablation_cfg = CARVEOUT_DIR / "configs/halo/sft_inkling2_mini_6layer_loop_ablation.yaml"
    ablation_out = CKPT_ROOT / "carveout-inkling2-mini-6layer-loop-ablation"
    subprocess.run(
        [
            "python3", "scripts/training/sft.py", str(ablation_cfg),
            f"--max_length={SFT_MAX_LEN}",
            f"--output_dir={ablation_out}",
            "--overwrite_output_dir=true",
            "--report_to=none",
        ],
        cwd=str(HALO_DIR),
        env=env,
        check=True,
    )"""
        ),
        _code_cell(
            """# Cell 6: Merge SFT Adapter -> Halo 1.3.0 Turn-Clean Offline GRPO -> Combined Rank-32 LoRA
sft_ckpts = sorted(sft_out.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime, reverse=True)
assert sft_ckpts, f"No checkpoint-* found in {sft_out}"
sft_merged = Path("/content/work/sft_merged_bf16")
subprocess.run(
    [
        "python3", "scripts/after_training/merge_peft_adapters.py",
        f"--adapter_dir={sft_ckpts[0]}",
        f"--output_dir={sft_merged}",
        "--dtype=bfloat16",
        "--device_map=cuda:0",
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)

grpo_out = CKPT_ROOT / f"carveout-{MODEL_LANE}-offline-grpo-lora"
subprocess.run(
    [
        "python3", "scripts/training/grpo/offline.py", str(grpo_cfg),
        f"--model_name_or_path={sft_merged}",
        f"--output_dir={grpo_out}",
        "--overwrite_output_dir=true",
        "--report_to=none",
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)

grpo_ckpts = sorted(grpo_out.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime, reverse=True)
combined_lora = CKPT_ROOT / f"carveout-{MODEL_LANE}-combined-lora"
subprocess.run(
    [
        "python3", str(CARVEOUT_DIR / "scripts/combine_peft_lora_adapters.py"),
        "--sft-adapter-dir", str(sft_ckpts[0]),
        "--grpo-adapter-dir", str(grpo_ckpts[0]),
        "--output-dir", str(combined_lora),
    ],
    cwd=str(HALO_DIR),
    env=env,
    check=True,
)
print(f"Saved combined standalone LoRA adapter to Google Drive: {combined_lora}")"""
        ),
        _code_cell(
            """# Cell 7: Run Batched 3-Seed Counterfactual Triplet Eval (`seeds 42, 43, 44`) on Base vs CARVEOUT
for tag, extra_args in [
    ("base", []),
    ("carveout_grpo", ["--adapter-dir", str(combined_lora)]),
]:
    out_json = DRIVE_ROOT / f"eval_{tag}_3seed.json"
    subprocess.run(
        [
            "python3", str(CARVEOUT_DIR / "scripts/eval_inkling2_sandbox.py"),
            "--base-model", "thinkingmachines/Inkling-2-Mini",
            *extra_args,
            "--eval-file", str(CARVEOUT_DIR / "data/carveout_bench/test.jsonl"),
            "--seeds", "42,43,44",
            "--temperature", "0.6",
            "--output", str(out_json),
        ],
        cwd=str(HALO_DIR),
        env=env,
        check=True,
    )
    print(f"Saved {tag} 3-seed evaluation receipt -> {out_json}")"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def package_colab_bundle() -> dict:
    nb_path = ROOT / "notebooks" / "Carveout_Halo_Colab_Runner.ipynb"
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(build_colab_notebook(), indent=2) + "\n", encoding="utf-8")

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    tar_path = dist_dir / "carveout-colab-bundle.tar.gz"

    include_paths = [
        "pyproject.toml",
        "LICENSE",
        "README.md",
        ".env.example",
        "carveout",
        "configs",
        "scripts",
        "tests",
        "web",
        "competition_overlay",
        "artifacts",
        "data/carveout_bench",
        "data/halo_sft",
        "data/halo_offline_grpo",
        "data/real_world_transfer",
    ]
    def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if "__pycache__" in ti.name or "autoresearch_wave3_hil" in ti.name:
            return None
        if ti.name.endswith(("_master.mp4", "_master.webm")):
            return None
        return ti

    with tarfile.open(tar_path, "w:gz") as tar:
        for rel in include_paths:
            src = ROOT / rel
            if src.exists():
                tar.add(src, arcname=rel, filter=_tar_filter)

    sec_report = audit_directory(ROOT)
    if not sec_report["passed"]:
        raise RuntimeError(f"Outbound security audit FAILED on Colab bundle: {sec_report['violations']}")

    return {
        "notebook": f"notebooks/{nb_path.name}",
        "bundle_tar_gz": f"dist/{tar_path.name}",
        "bundle_size_mb": round(tar_path.stat().st_size / (1024 * 1024), 3),
        "security_audit_passed": True,
    }


def main() -> int:
    info = package_colab_bundle()
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
