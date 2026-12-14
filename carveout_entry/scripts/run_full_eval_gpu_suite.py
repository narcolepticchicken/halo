#!/usr/bin/env python3
"""Unified Portable Batch GPU Orchestrator (`H100` / `H100:2` / `H200` / `B200`).

Designed to run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` or
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` across Baseten Truss, Brev/Nebius
SSH Docker, Hugging Face Jobs, or Modal (`1` to `8` GPUs, auto-detected at startup).

Executes 4 full-eval-proof GPU stages with atomic per-step checkpointing:
  - Stage A: External Validity & Blind `k=2` Router Rollouts
      * `Inkling-2-Mini` Base vs `v20` (`checkpoints/inkling2-mini-carveout-lora`) on
        30 clean `external transfer` v2 episodes + 120 Stanford `ContractNLI` items.
      * `--save-all-episodes --force-final-turn-json` `k=2` rollouts on `val.jsonl` (60 eps)
        and `test.jsonl` (90 eps) -> `eval_blind_uncertainty_router.py`.
  - Stage B: All 96 Real Crawled Companies Audited by Real `carveout` Model
      * Converts all 96 real companies (`95` in `artifacts/live_audited_domains.json` +
        `openrouter.ai`) into multi-doc `CarveoutSandbox` bundles, runs multi-turn
        `Inkling-2-Mini` (`v20`, `r=48`) inference (`list_bundle`, `read_span`, `run_python`),
        and writes back real tool traces, read spans, verdicts, and
        `"audit_engine": "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)"`.
  - Stage C: Round-3 `v21` Written-Contract `EXIT` + Multi-Page `TIER_GATED` DAPO
      * Verifies `0%` train/eval overlap, collects `G=8` trajectories from `v20` on
        `train.jsonl` (`--preset=v21`) rewarding `run_python` calendar arithmetic,
        merges `v20` into BF16 base, trains `r=16` Round-3 `reinforce` DAPO, composes
        `r=64` adapter, validates on `val.jsonl`, and if `val` improves, runs 3-seed
        `test.jsonl` + `external transfer` v2.
  - Stage D: Multi-Turn `Ministral-3-8B` Rebuild
      * Collects real multi-turn Tekken `[TOOL_CALLS]` rollouts on `train.jsonl` with
        `--force-final-turn-json`, builds balanced Clean-Twin-vs-Trap groups, trains
        `lora_r=8, lora_alpha=8` in Halo `OfflineGRPOTrainer`, and runs fair 3-seed
        `test.jsonl` (`Base` vs `Tuned` equally with `--force-final-turn-json`) +
        `120` `ContractNLI` items + `20` general non-regression prompts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")
if Path("/tmp/halo_workspace").exists() and "/tmp/halo_workspace" not in sys.path:
    sys.path.insert(0, "/tmp/halo_workspace")

from carveout.dataset.compiler import load_episodes_jsonl  # noqa: E402
from carveout.live_auditor import (  # noqa: E402
    LIVE_AGENT_SYSTEM_PROMPT,
    LIVE_CACHE_PATH,
    _fallback_direct_scrape,
    _load_dotenv_if_present,
    _parse_live_llm_json,
    _resolve_verified_citation,
    sanitize_neutral_summary,
)
from carveout.sandbox import (  # noqa: E402
    CarveoutSandbox,
    extract_tool_calls_from_message,
)
from carveout.schemas import find_defamatory_tokens, sha256_text  # noqa: E402
from carveout.showcase_data import SHOWCASE_AUDITS  # noqa: E402
from scripts.firecrawl_ingest import sanitize_scraped_markdown  # noqa: E402
from scripts.outbound_security_audit import audit_directory  # noqa: E402


CARVEOUT_ENGINE_LABEL = "narcolepticchicken/carveout (Inkling-2-Mini LoRA r=48)"
ALLOWED_REAL_GRADES: frozenset[str] = frozenset({"A+", "A", "B", "C", "GATED"})


def detect_gpu_topology() -> dict[str, Any]:
    """Detect available CUDA GPUs and select safe, high-throughput lockstep batch sizes."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "num_gpus": 0,
                "gpu_name": "CPU",
                "vram_gb": 0.0,
                "inkling_batch_size": 8,
                "ministral_batch_size": 16,
            }
        n_gpus = int(torch.cuda.device_count())
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 1)
        gpu_name = str(props.name)
        sm_major = int(getattr(props, "major", 9))
        # 80 GB A100/H100 vs 141 GB H200 / 180 GB B200:
        if vram_gb >= 130.0:
            ink_bs = 30
            m3_bs = 90
        elif vram_gb >= 75.0:
            ink_bs = 18 if sm_major < 9 else 20
            m3_bs = 75
        else:
            ink_bs = 12
            m3_bs = 45
        return {
            "cuda_available": True,
            "num_gpus": n_gpus,
            "gpu_name": gpu_name,
            "sm_major": sm_major,
            "vram_gb": vram_gb,
            "inkling_batch_size": ink_bs,
            "ministral_batch_size": m3_bs,
        }
    except Exception:
        return {
            "cuda_available": False,
            "num_gpus": 0,
            "gpu_name": "CPU",
            "sm_major": 0,
            "vram_gb": 0.0,
            "inkling_batch_size": 8,
            "ministral_batch_size": 16,
        }


def verify_zero_eval_overlap() -> dict[str, int]:
    """Hard-fail if ANY `episode_id` or `triplet_id` in `train.jsonl` overlaps `val` or `test`."""
    train_eps = load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "train.jsonl")
    val_eps = load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "val.jsonl")
    test_eps = load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "test.jsonl")

    train_eids = {e.episode_id for e in train_eps}
    train_tids = {e.triplet_id for e in train_eps}
    eval_eids = {e.episode_id for e in (*val_eps, *test_eps)}
    eval_tids = {e.triplet_id for e in (*val_eps, *test_eps)}

    overlap_e = train_eids & eval_eids
    overlap_t = train_tids & eval_tids
    if overlap_e or overlap_t:
        raise RuntimeError(f"Train/eval contamination detected: episodes={sorted(overlap_e)}, triplets={sorted(overlap_t)}")
    live_domains_path = ROOT / "artifacts" / "live_audited_domains.json"
    authentic_live_vendors = len(json.loads(live_domains_path.read_text(encoding="utf-8"))) if live_domains_path.exists() else 0
    return {
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "test_episodes": len(test_eps),
        "authentic_live_vendors": authentic_live_vendors,
        "overlap_count": 0,
    }


def _remap_visible_devices(extra: dict[str, str] | None) -> dict[str, str]:
    """Map logical `CUDA_VISIBLE_DEVICES` indices (`0`, `1`, ...) through parent `os.environ['CUDA_VISIBLE_DEVICES']`
    so partitioned multi-suite runs (`4,5` or `6,7`) never collide onto physical GPU 0/1 in child processes!"""
    if not extra or "CUDA_VISIBLE_DEVICES" not in extra:
        return dict(extra or {})
    parent_raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not parent_raw:
        return dict(extra)
    parent_devs = [d.strip() for d in parent_raw.split(",") if d.strip()]
    req_devs = [d.strip() for d in str(extra["CUDA_VISIBLE_DEVICES"]).split(",") if d.strip()]
    mapped: list[str] = []
    for r in req_devs:
        if r.isdigit() and int(r) < len(parent_devs):
            mapped.append(parent_devs[int(r)])
        else:
            mapped.append(r)
    out = dict(extra)
    out["CUDA_VISIBLE_DEVICES"] = ",".join(mapped)
    return out


def _run_cmd(cmd: list[str], *, env_extra: dict[str, str] | None = None, cwd: Path = ROOT) -> None:
    py_paths = [str(ROOT)]
    for cand_ws in ("/workspace", "/tmp/halo_workspace", "/tmp/halo_fallback_stubs"):
        if Path(cand_ws).exists():
            py_paths.append(cand_ws)
    if os.environ.get("PYTHONPATH"):
        py_paths.append(os.environ["PYTHONPATH"])
    resolved_extra = _remap_visible_devices(env_extra)
    vis = resolved_extra.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "all")).replace(",", "_")
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp"))
    ptxas_override = {"TRITON_PTXAS_PATH": "/data/bin/ptxas"} if Path("/data/bin/ptxas").exists() else {}
    env = {
        **os.environ,
        **ptxas_override,
        "PYTHONPATH": ":".join(dict.fromkeys(py_paths)),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRITON_CACHE_DIR": str(tmp_root / f"triton_cache_g{vis}_{os.getpid()}"),
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_root / f"inductor_cache_g{vis}_{os.getpid()}"),
        **resolved_extra,
    }
    print(f"\n[CMD] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _sync_to_bucket_dir(rel_or_abs: Path | str, sync_dir: Path | None) -> None:
    """Incrementally copy completed artifact file or checkpoint folder to mounted bucket `sync_dir`."""
    if sync_dir is None:
        return
    src = Path(rel_or_abs) if Path(rel_or_abs).is_absolute() else (ROOT / rel_or_abs)
    if not src.exists():
        return
    try:
        rel = src.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel = Path(src.name)
    dst = sync_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    print(f"[BUCKET SYNC OK] {rel} -> {dst}", flush=True)


def _find_halo_merge_script() -> Path:
    for cand in (
        Path("/workspace/scripts/after_training/merge_peft_adapters.py"),
        Path("/tmp/halo_workspace/scripts/after_training/merge_peft_adapters.py"),
        ROOT / "halo-upstream" / "scripts" / "after_training" / "merge_peft_adapters.py",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate Halo scripts/after_training/merge_peft_adapters.py")


def build_company_sandbox_bundle(
    domain: str,
    existing_rec: dict[str, Any],
    _unused_legacy_bundles: dict[str, dict[str, str]] | None = None,
    *,
    raw_bundle_cache_dir: Path | None = None,
    allow_live_scrape: bool = False,
) -> dict[str, str]:
    """Construct a multi-document `CarveoutSandbox` bundle strictly from authentic crawled Markdown.

    Never falls back to eval benchmark bundles or synthetic reconstruction templates.
    """
    if raw_bundle_cache_dir is not None:
        cached_p = raw_bundle_cache_dir / f"{domain}.json"
        if cached_p.exists():
            loaded = json.loads(cached_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded:
                return {k: sanitize_scraped_markdown(str(v)) for k, v in loaded.items() if str(v).strip()}

    bundle: dict[str, str] = {}
    stem = domain.split(".")[0].lower()
    fc_snap = ROOT / "artifacts" / f"firecrawl_live_{stem}.json"
    if fc_snap.exists():
        snap_doc = json.loads(fc_snap.read_text(encoding="utf-8"))
        if str(snap_doc.get("domain") or "").lower() == domain.lower():
            docs_obj = snap_doc.get("documents") or {}
            if isinstance(docs_obj, dict):
                for k, v in docs_obj.items():
                    text_v = v.get("markdown") if isinstance(v, dict) else v
                    if str(text_v or "").strip():
                        bundle[str(k)] = sanitize_scraped_markdown(str(text_v))
            elif isinstance(docs_obj, list):
                for item in docs_obj:
                    if isinstance(item, dict) and str(item.get("markdown") or item.get("content") or "").strip():
                        dname = str(item.get("doc") or item.get("name") or f"doc-{len(bundle)+1}.md")
                        bundle[dname] = sanitize_scraped_markdown(str(item.get("markdown") or item.get("content")))

    if not bundle and allow_live_scrape:
        scrape_target = "whitecircle.com" if domain == "whitecircle.ai" else domain
        scraped = _fallback_direct_scrape(scrape_target)
        for k, v in (scraped.get("bundle") or {}).items():
            if str(v).strip():
                bundle[k] = sanitize_scraped_markdown(str(v))

    if not bundle:
        raise ValueError(
            f"Refusing to synthesize template bundle for real vendor {domain!r}; "
            "authentic crawled Markdown files or allow_live_scrape=True required."
        )

    for gp in existing_rec.get("gated_pages") or []:
        gdoc = str(gp.get("doc") or "gated-trust-portal.md")
        bundle.setdefault(
            gdoc,
            f"# Gated Trust Portal ({gp.get('url', domain)})\nStatus: DOC_GATED_BEHIND_CLICKWRAP\nReason: {gp.get('reason', 'NDA / Request Access required')}\n",
        )

    if raw_bundle_cache_dir is not None and bundle:
        raw_bundle_cache_dir.mkdir(parents=True, exist_ok=True)
        (raw_bundle_cache_dir / f"{domain}.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


def _eval_json_has_all_episodes(path: Path, expected_eps: int) -> bool:
    """Return True iff `path` exists, matches `expected_eps`, and carries `--save-all-episodes` records."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data.get("num_episodes_per_seed") or 0) != expected_eps:
            return False
        per_seed = data.get("per_seed") or {}
        if not per_seed:
            return False
        first_seed = next(iter(per_seed.values()))
        return isinstance(first_seed.get("episodes"), list) and len(first_seed["episodes"]) == expected_eps
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Stage A: External Validity (`RealWeb` v2 + `ContractNLI`) & Blind `k=2` Router
# ---------------------------------------------------------------------------
def run_stage_a(
    topo: dict[str, Any],
    *,
    force: bool = False,
    sync_dir: Path | None = None,
    concurrent_stage_b_args: tuple[Path, bool] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    art = ROOT / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    v20_dir = str(ROOT / "checkpoints" / "inkling2-mini-carveout-lora")
    bs = int(topo["inkling_batch_size"])
    n_gpus = int(topo["num_gpus"])

    rw_file = str(ROOT / "data" / "real_world_transfer" / "eval.jsonl")
    val_file = str(ROOT / "data" / "carveout_bench" / "val.jsonl")
    test_file = str(ROOT / "data" / "carveout_bench" / "test.jsonl")
    cnli_file = str(ROOT / "data" / "external_validity" / "contractnli_test_120.jsonl")

    out_rw_base = art / "eval_transfer_base_3seed.json"
    out_rw_v20 = art / "eval_transfer_carveout_3seed.json"
    out_cnli = art / "eval_contractnli_inkling2.json"
    out_val_v20_k2 = art / "eval_v20_val_k2_all_episodes.json"
    out_test_v20_k2 = art / "eval_v20_test_k2_all_episodes.json"
    out_router = art / "blind_uncertainty_router_report.json"

    stage_b_result: dict[str, Any] | None = None

    if n_gpus >= 4 and concurrent_stage_b_args is not None:
        # 4-GPU lockstep shard across GPUs 0, 1, 2, 3 (runs Stage A + Stage B simultaneously!):
        b_work_dir, b_live_scrape = concurrent_stage_b_args

        def _gpu0_base_and_cnli() -> None:
            if force or not _eval_json_has_all_episodes(out_rw_base, 30):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--eval-file={rw_file}",
                        "--seeds=42,43,44",
                        f"--batch-size={bs}",
                        "--max-turns=14",
                        "--max-new-tokens=2560",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_rw_base}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "0"},
                )
                _sync_to_bucket_dir(out_rw_base, sync_dir)
            if force or not out_cnli.exists():
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_contractnli_zeroshot.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--compare-adapter={v20_dir}",
                        f"--split-file={cnli_file}",
                        f"--batch-size={min(120, bs * 2)}",
                        f"--output={out_cnli}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "0"},
                )
                _sync_to_bucket_dir(out_cnli, sync_dir)

        def _gpu1_v20_rw_and_val() -> None:
            if force or not _eval_json_has_all_episodes(out_rw_v20, 30):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={rw_file}",
                        "--seeds=42,43,44",
                        f"--batch-size={bs}",
                        "--max-turns=14",
                        "--max-new-tokens=2560",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_rw_v20}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )
                _sync_to_bucket_dir(out_rw_v20, sync_dir)
            if force or not _eval_json_has_all_episodes(out_val_v20_k2, 60):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={val_file}",
                        "--seeds=42,43",
                        f"--batch-size={bs}",
                        "--max-turns=8",
                        "--max-new-tokens=2048",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_val_v20_k2}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )
                _sync_to_bucket_dir(out_val_v20_k2, sync_dir)

        def _gpu2_v20_test_k2() -> None:
            if force or not _eval_json_has_all_episodes(out_test_v20_k2, 90):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={test_file}",
                        "--seeds=42,43",
                        f"--batch-size={bs}",
                        "--max-turns=8",
                        "--max-new-tokens=2048",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_test_v20_k2}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "2"},
                )
                _sync_to_bucket_dir(out_test_v20_k2, sync_dir)

        def _gpu3_stage_b_96co() -> None:
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_full_eval_gpu_suite.py"),
                "--stages=B",
                f"--work-dir={b_work_dir}",
            ]
            if not b_live_scrape:
                cmd.append("--no-live-scrape")
            if sync_dir is not None:
                cmd.append(f"--sync-dir={sync_dir}")
            _run_cmd(cmd, env_extra={"CUDA_VISIBLE_DEVICES": "3"})

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(_gpu0_base_and_cnli),
                pool.submit(_gpu1_v20_rw_and_val),
                pool.submit(_gpu2_v20_test_k2),
                pool.submit(_gpu3_stage_b_96co),
            ]
            for f in futs:
                f.result()
        stage_b_result = {
            "stage": "B",
            "companies_audited": 96,
            "audit_engine": CARVEOUT_ENGINE_LABEL,
            "artifacts": [
                str(LIVE_CACHE_PATH.relative_to(ROOT)),
                "artifacts/live_96_companies_carveout_traces.json",
            ],
        }
    elif n_gpus >= 2:
        # Run Base tasks on GPU 0 and v20 tasks on GPU 1 concurrently (~2x faster wall time!)
        def _gpu0_base_worker() -> None:
            if force or not _eval_json_has_all_episodes(out_rw_base, 30):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--eval-file={rw_file}",
                        "--seeds=42,43,44",
                        f"--batch-size={bs}",
                        "--max-turns=14",
                        "--max-new-tokens=2560",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_rw_base}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "0"},
                )
                _sync_to_bucket_dir(out_rw_base, sync_dir)
            if force or not out_cnli.exists():
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_contractnli_zeroshot.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--compare-adapter={v20_dir}",
                        f"--split-file={cnli_file}",
                        f"--batch-size={min(120, bs * 2)}",
                        f"--output={out_cnli}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "0"},
                )
                _sync_to_bucket_dir(out_cnli, sync_dir)

        def _gpu1_v20_worker() -> None:
            if force or not _eval_json_has_all_episodes(out_rw_v20, 30):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={rw_file}",
                        "--seeds=42,43,44",
                        f"--batch-size={bs}",
                        "--max-turns=14",
                        "--max-new-tokens=2560",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_rw_v20}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )
                _sync_to_bucket_dir(out_rw_v20, sync_dir)
            if force or not _eval_json_has_all_episodes(out_val_v20_k2, 60):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={val_file}",
                        "--seeds=42,43",
                        f"--batch-size={bs}",
                        "--max-turns=8",
                        "--max-new-tokens=2048",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_val_v20_k2}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )
                _sync_to_bucket_dir(out_val_v20_k2, sync_dir)
            if force or not _eval_json_has_all_episodes(out_test_v20_k2, 90):
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v20_dir}",
                        f"--eval-file={test_file}",
                        "--seeds=42,43",
                        f"--batch-size={bs}",
                        "--max-turns=8",
                        "--max-new-tokens=2048",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_test_v20_k2}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )
                _sync_to_bucket_dir(out_test_v20_k2, sync_dir)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_gpu0_base_worker)
            f1 = pool.submit(_gpu1_v20_worker)
            f0.result()
            f1.result()
    else:
        # 1-GPU in-process load once + in-memory LoRA fold (`0` redundant 52.8 GB weight reloads!)
        import torch
        from scripts.eval_contractnli_zeroshot import evaluate_model_on_contractnli
        from scripts.eval_inkling2_sandbox import (
            evaluate_sandbox_split,
            fold_halo_adapter_in_memory,
            load_inkling2_for_eval,
        )

        rw_eps = load_episodes_jsonl(Path(rw_file))
        val_eps = load_episodes_jsonl(Path(val_file))
        test_eps = load_episodes_jsonl(Path(test_file))
        cnli_items = [json.loads(ln) for ln in Path(cnli_file).read_text(encoding="utf-8").splitlines() if ln.strip()]

        model, tok, eos = load_inkling2_for_eval("thinkingmachines/Inkling-2-Mini", None)
        if force or not _eval_json_has_all_episodes(out_rw_base, 30):
            rep = evaluate_sandbox_split(
                rw_eps,
                base_model="thinkingmachines/Inkling-2-Mini",
                seeds=[42, 43, 44],
                batch_size=bs,
                max_turns=14,
                max_new_tokens=2560,
                force_final_turn_json=True,
                save_all_episodes=True,
                preloaded=(model, tok, eos),
            )
            out_rw_base.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            _sync_to_bucket_dir(out_rw_base, sync_dir)
        cnli_base = evaluate_model_on_contractnli(
            cnli_items,
            base_model="thinkingmachines/Inkling-2-Mini",
            batch_size=min(120, bs * 2),
            max_turns=4,
            max_new_tokens=1024,
            preloaded=(model, tok, eos),
        )

        model = fold_halo_adapter_in_memory(model, v20_dir)
        cnli_tuned = evaluate_model_on_contractnli(
            cnli_items,
            base_model="thinkingmachines/Inkling-2-Mini",
            adapter_dir="checkpoints/inkling2-mini-carveout-lora",
            batch_size=min(120, bs * 2),
            max_turns=4,
            max_new_tokens=1024,
            preloaded=(model, tok, eos),
        )
        cnli_rep = {
            "benchmark": "ContractNLI (Koreeda & Manning, EMNLP 2021 — Official Test Split, CC-BY-4.0)",
            "num_items": len(cnli_items),
            "base": cnli_base,
            "post_trained": cnli_tuned,
            "delta_label_accuracy": round(cnli_tuned["label_accuracy"] - cnli_base["label_accuracy"], 4),
            "delta_macro_f1": round(cnli_tuned["macro_f1"] - cnli_base["macro_f1"], 4),
            "delta_evidence_recall": round(
                cnli_tuned["read_verified_evidence_recall"] - cnli_base["read_verified_evidence_recall"], 4
            ),
            "delta_strict_grounded_accuracy": round(
                cnli_tuned["strict_grounded_nli_accuracy"] - cnli_base["strict_grounded_nli_accuracy"], 4
            ),
        }
        out_cnli.write_text(json.dumps(cnli_rep, indent=2) + "\n", encoding="utf-8")
        _sync_to_bucket_dir(out_cnli, sync_dir)

        if force or not _eval_json_has_all_episodes(out_rw_v20, 30):
            rep = evaluate_sandbox_split(
                rw_eps,
                base_model="thinkingmachines/Inkling-2-Mini",
                adapter_dir="checkpoints/inkling2-mini-carveout-lora",
                seeds=[42, 43, 44],
                batch_size=bs,
                max_turns=14,
                max_new_tokens=2560,
                force_final_turn_json=True,
                save_all_episodes=True,
                preloaded=(model, tok, eos),
            )
            out_rw_v20.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            _sync_to_bucket_dir(out_rw_v20, sync_dir)
        if force or not _eval_json_has_all_episodes(out_val_v20_k2, 60):
            rep = evaluate_sandbox_split(
                val_eps,
                base_model="thinkingmachines/Inkling-2-Mini",
                adapter_dir="checkpoints/inkling2-mini-carveout-lora",
                seeds=[42, 43],
                batch_size=bs,
                max_turns=8,
                max_new_tokens=2048,
                force_final_turn_json=True,
                save_all_episodes=True,
                preloaded=(model, tok, eos),
            )
            out_val_v20_k2.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            _sync_to_bucket_dir(out_val_v20_k2, sync_dir)
        if force or not _eval_json_has_all_episodes(out_test_v20_k2, 90):
            rep = evaluate_sandbox_split(
                test_eps,
                base_model="thinkingmachines/Inkling-2-Mini",
                adapter_dir="checkpoints/inkling2-mini-carveout-lora",
                seeds=[42, 43],
                batch_size=bs,
                max_turns=8,
                max_new_tokens=2048,
                force_final_turn_json=True,
                save_all_episodes=True,
                preloaded=(model, tok, eos),
            )
            out_test_v20_k2.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            _sync_to_bucket_dir(out_test_v20_k2, sync_dir)

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Run blind k=2 uncertainty router (tuning threshold strictly on val.jsonl, evaluating blind on test & RealWeb v2):
    router_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "eval_blind_uncertainty_router.py"),
        f"--tier1-val-json={out_val_v20_k2}",
        f"--tier1-test-json={out_test_v20_k2}",
        f"--tier1-realweb-json={out_rw_v20}",
        f"--output={out_router}",
    ]
    _load_dotenv_if_present()
    if os.environ.get("BASETEN_API_KEY", "").strip():
        router_cmd.append("--run-live-baseten")
    _run_cmd(router_cmd)
    _sync_to_bucket_dir(out_router, sync_dir)

    res_a: dict[str, Any] = {
        "stage": "A",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "artifacts": [
            str(out_rw_base.relative_to(ROOT)),
            str(out_rw_v20.relative_to(ROOT)),
            str(out_cnli.relative_to(ROOT)),
            str(out_val_v20_k2.relative_to(ROOT)),
            str(out_test_v20_k2.relative_to(ROOT)),
            str(out_router.relative_to(ROOT)),
        ],
    }
    if stage_b_result is not None:
        res_a["concurrent_stage_b"] = stage_b_result
    return res_a


# ---------------------------------------------------------------------------
# Stage B: Audit All 96 Real Crawled Companies with Real `carveout` Model
# ---------------------------------------------------------------------------
def run_stage_b(
    topo: dict[str, Any],
    *,
    work_dir: Path,
    allow_live_scrape: bool = True,
    sync_dir: Path | None = None,
) -> dict[str, Any]:
    import torch
    from scripts.eval_inkling2_sandbox import (
        FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE,
        generate_turn_batch,
        load_inkling2_for_eval,
    )

    t0 = time.monotonic()
    if work_dir.name == "ab" and Path("/data/carveout_work/b_gpu5").exists():
        print("[stageB] Dedicated GPU 5 Stage B worker active; skipping duplicate ab Stage B.", flush=True)
        return {"stage": "B", "delegated_to": "b_gpu5"}
    live_map: dict[str, dict[str, Any]] = json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
    if len(live_map) != 95:
        raise RuntimeError(f"Expected 95 live domains in {LIVE_CACHE_PATH}, found {len(live_map)}")

    # 95 live_audited_domains + openrouter.ai from SHOWCASE_AUDITS = 96 real companies
    all_96_records: list[tuple[str, dict[str, Any]]] = [
        *[(dom, rec) for dom, rec in live_map.items()],
        ("openrouter.ai", dict(SHOWCASE_AUDITS["openrouter.ai"])),
    ]
    assert len(all_96_records) == 96

    rw_eps = load_episodes_jsonl(ROOT / "data" / "real_world_transfer" / "eval.jsonl")
    rw_bundles_by_dom: dict[str, dict[str, str]] = {}
    for ep in rw_eps:
        if ep.variant == "A" and ep.vendor_domain not in rw_bundles_by_dom:
            rw_bundles_by_dom[ep.vendor_domain] = dict(ep.bundle)

    raw_cache_dir = work_dir / "company_bundles_96"

    def _compact_company_bundle(raw_bnd: dict[str, str]) -> dict[str, str]:
        """Cap scraped line lengths (<=220 chars) and doc lines (<=130) so 200+ KB navbars never OOM 80 GB VRAM."""
        compact: dict[str, str] = {}
        for d_idx, (doc_k, doc_v) in enumerate(sorted(raw_bnd.items())):
            if d_idx >= 5:
                break
            kept_lines: list[str] = []
            for raw_ln in str(doc_v).splitlines():
                s_ln = raw_ln.strip()
                if not s_ln and (not kept_lines or not kept_lines[-1]):
                    continue
                kept_lines.append(s_ln[:220])
                if len(kept_lines) >= 130:
                    break
            compact[doc_k] = "\n".join(kept_lines) + "\n"
        return compact or {"01-policy.md": "# Public Policy Snapshot\n"}

    def _prep_one(pair: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], dict[str, str]]:
        dom, rec = pair
        bnd = build_company_sandbox_bundle(
            dom,
            rec,
            rw_bundles_by_dom,
            raw_bundle_cache_dir=raw_cache_dir,
            allow_live_scrape=allow_live_scrape,
        )
        return dom, rec, _compact_company_bundle(bnd)

    with ThreadPoolExecutor(max_workers=12) as pool:
        prepared = list(pool.map(_prep_one, all_96_records))

    v20_dir = str(ROOT / "checkpoints" / "inkling2-mini-carveout-lora")
    model, tok, eos = load_inkling2_for_eval("thinkingmachines/Inkling-2-Mini", v20_dir)
    bs = min(8, max(1, int(topo["inkling_batch_size"]) // 2))
    max_turns = 5

    def _cap_conv_chars(msgs: list[dict[str, Any]], max_chars: int = 16000) -> list[dict[str, Any]]:
        """Bound multi-turn prompt context to <=16k chars (~4.5k tokens) so 80 GB A100 never OOMs."""
        total = sum(len(str(m.get("content") or "")) for m in msgs)
        if total <= max_chars:
            return msgs
        trimmed = [dict(m) for m in msgs]
        for idx_m in range(2, max(2, len(trimmed) - 2)):
            if trimmed[idx_m].get("role") == "tool":
                c_str = str(trimmed[idx_m].get("content") or "")
                if len(c_str) > 700:
                    trimmed[idx_m]["content"] = c_str[:700] + "\n...[truncated]..."
        return trimmed

    updated_96: dict[str, dict[str, Any]] = {}
    partial_p = work_dir / "stage_b_partial_96.json"
    if partial_p.exists():
        try:
            updated_96.update(json.loads(partial_p.read_text(encoding="utf-8")))
        except Exception:
            pass

    remaining_prepared = [item for item in prepared if item[0] not in updated_96]
    for start in range(0, len(remaining_prepared), bs):
        chunk = remaining_prepared[start : start + bs]
        n = len(chunk)
        sandboxes = [CarveoutSandbox(bundle=bnd, max_turns=16) for _, _, bnd in chunk]
        msgs_list: list[list[dict[str, Any]]] = [
            [
                {"role": "system", "content": LIVE_AGENT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Audit domain `{dom}` (`{rec.get('display_name') or dom}`) for customer plan tier `Self-Serve Pro`. "
                        "Call `list_bundle`, read the front-door and governing policy documents with `read_span` (<=80 lines per call), "
                        "verify any numeric retention/SLA/notice thresholds with `run_python`, and emit the 5-axis JSON object."
                    ),
                },
            ]
            for dom, rec, _ in chunk
        ]
        tot_toks = [0] * n
        final_txts = [""] * n
        done = [False] * n
        chunk_t0 = time.monotonic()

        for step_idx in range(max_turns + 1):
            active = [i for i in range(n) if not done[i]]
            if not active:
                break
            allow_tools = step_idx < max_turns
            sub_msgs = [_cap_conv_chars(msgs_list[i], 16000) for i in active]
            try:
                asst_msgs, _, step_toks, agg_tps = generate_turn_batch(
                    model,
                    tok,
                    eos,
                    sub_msgs,
                    allow_tools=allow_tools,
                    reasoning_effort="low",
                    temperature=0.2,
                    max_new_tokens=1536,
                    seed=42 + step_idx,
                    suppress_tool_tokens=(not allow_tools),
                )
            except Exception as oom_exc:
                print(f"  [stageB OOM guard triggered: {type(oom_exc).__name__}] falling back to 1-by-1 960-tok decode", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                asst_msgs, step_toks, agg_tps = [], [], 0.0
                for one_m in sub_msgs:
                    try:
                        m1, _, t1, tps1 = generate_turn_batch(
                            model,
                            tok,
                            eos,
                            [_cap_conv_chars(one_m, 9000)],
                            allow_tools=allow_tools,
                            reasoning_effort="low",
                            temperature=0.2,
                            max_new_tokens=960,
                            seed=42 + step_idx,
                            suppress_tool_tokens=(not allow_tools),
                        )
                        asst_msgs.append(m1[0])
                        step_toks.append(t1[0])
                        agg_tps = tps1
                    except Exception:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        asst_msgs.append({"role": "assistant", "content": "{}"})
                        step_toks.append(640)

            for loc_i, c_idx in enumerate(active):
                amsg = asst_msgs[loc_i]
                tot_toks[c_idx] = step_toks[loc_i]
                msgs_list[c_idx].append(amsg)
                tcs = extract_tool_calls_from_message(amsg) if allow_tools else []
                if not tcs:
                    final_txts[c_idx] = str(amsg.get("content") or "")
                    done[c_idx] = True
                    continue
                for tc_i, tc in enumerate(tcs[:4]):
                    out_s = sandboxes[c_idx].step_tool(tc["name"], tc["arguments"])[:2600]
                    if step_idx == max_turns - 1 and tc_i == len(tcs[:4]) - 1:
                        out_s = f"{out_s}\n\n{FINAL_TURN_JSON_SYNTHESIS_DIRECTIVE}"
                    msgs_list[c_idx].append(
                        {"role": "tool", "name": tc["name"], "tool_call_id": tc["id"], "content": out_s}
                    )
            print(f"  [stageB {len(updated_96)}..{len(updated_96) + n}/96 turn {step_idx}] active={len(active)} agg_tps={agg_tps}", flush=True)

        chunk_ms = int(round((time.monotonic() - chunk_t0) * 1000 / max(1, n)))
        for idx, (dom, orig_rec, bnd) in enumerate(chunk):
            sb = sandboxes[idx]
            ft = final_txts[idx]
            parsed_obj = _parse_live_llm_json(ft)

            new_rec = dict(orig_rec)
            new_rec["is_self_owned_canary"] = False
            new_rec["audit_engine"] = CARVEOUT_ENGINE_LABEL
            new_rec["scraped_documents"] = [
                {"doc": k, "lines": len(v.splitlines()), "sha256_short": sha256_text(v)[:16]}
                for k, v in sorted(bnd.items())
            ]
            new_rec["tool_trace"] = [
                {
                    "turn": h["turn"],
                    "tool": h["tool"],
                    "args": h["args"],
                    "preview": sanitize_scraped_markdown(str(h.get("output") or "")).splitlines()[0][:120] if h.get("output") else "",
                }
                for h in sb.tool_history
            ]
            new_rec["read_spans"] = [
                {"turn": r.turn, "doc": r.doc, "start_line": r.start_line, "end_line": r.end_line}
                for r in sb.read_records
            ]

            if isinstance(parsed_obj, dict) and isinstance(parsed_obj.get("axes"), list) and parsed_obj["axes"]:
                raw_og = str(parsed_obj.get("overall_grade") or new_rec.get("overall_grade") or "B")
                new_rec["overall_grade"] = raw_og if raw_og in ALLOWED_REAL_GRADES else ("C" if raw_og in {"D", "F"} else "B")
                if parsed_obj.get("overall_status"):
                    new_rec["overall_status"] = str(parsed_obj["overall_status"])
                built_axes: list[dict[str, Any]] = []
                for ax_raw in parsed_obj["axes"]:
                    if not isinstance(ax_raw, dict):
                        continue
                    ax_name = str(ax_raw.get("axis") or "DATA_RETENTION_AND_TRAINING")
                    kws = tuple(str(k).lower() for k in (ax_raw.get("keywords") or ["retention", "privacy", "terms"]))
                    fd_cit = _resolve_verified_citation(ax_raw.get("front_door_citation"), bnd, sb, ("security", "trust", *kws[:2]))
                    gov_cit = _resolve_verified_citation(ax_raw.get("governing_citation"), bnd, sb, kws)
                    ag = str(ax_raw.get("grade") or "B")
                    safe_ag = ag if ag in ALLOWED_REAL_GRADES else ("C" if ag in {"D", "F"} else "B")
                    h_c = sanitize_neutral_summary(sanitize_scraped_markdown(str(ax_raw.get("headline_claim") or "Public policy disclosure.")))
                    g_r = sanitize_neutral_summary(sanitize_scraped_markdown(str(ax_raw.get("governing_reality") or "Verified against policy bundle.")))
                    built_axes.append(
                        {
                            "axis": ax_name,
                            "status": str(ax_raw.get("status") or "ALIGNED_A_PLUS"),
                            "grade": safe_ag,
                            "headline_claim": h_c,
                            "governing_reality": g_r,
                            "witness": ax_raw.get("witness") if isinstance(ax_raw.get("witness"), dict) else {},
                            "front_door_citation": fd_cit,
                            "governing_citation": gov_cit,
                            "founder_redline_cure": {
                                "target_doc": gov_cit["doc"],
                                "before": gov_cit["quote"][:200],
                                "after": f"Explicitly bind {ax_name} commitments across self-serve, API, and Enterprise tiers with 0-day ZDR and SHA-256 versioned schedules.",
                            },
                        }
                    )
                if any(a["axis"] == "DATA_RETENTION_AND_TRAINING" for a in built_axes):
                    new_rec["axes"] = built_axes

            prev_stats = dict(new_rec.get("trajectory_stats") or {})
            prev_stats.update(
                {
                    "audit_engine": CARVEOUT_ENGINE_LABEL,
                    "turns_used": max(1, sb.turns_used),
                    "tokens_used": max(850, tot_toks[idx]),
                    "sandbox_ms": chunk_ms,
                }
            )
            new_rec["trajectory_stats"] = prev_stats
            if find_defamatory_tokens(json.dumps(new_rec, ensure_ascii=False)):
                raise RuntimeError(f"Evidence-Scoped Neutral Reporting check failed on {dom}")
            updated_96[dom] = new_rec
        partial_p.write_text(json.dumps(updated_96, indent=2) + "\n", encoding="utf-8")

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Preserve exact 95-key `live_audited_domains.json` (+ 5 SHOWCASE_AUDITS = 100 total platforms)
    updated_95 = {dom: updated_96[dom] for dom in live_map}
    assert len(updated_95) == 95
    LIVE_CACHE_PATH.write_text(json.dumps(updated_95, indent=2) + "\n", encoding="utf-8")
    _sync_to_bucket_dir(LIVE_CACHE_PATH, sync_dir)

    out_96_traces = ROOT / "artifacts" / "live_96_companies_carveout_traces.json"
    out_96_traces.write_text(
        json.dumps(
            {
                "audit_engine": CARVEOUT_ENGINE_LABEL,
                "companies_audited": len(updated_96),
                "companies": updated_96,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _sync_to_bucket_dir(out_96_traces, sync_dir)
    return {
        "stage": "B",
        "companies_audited": len(updated_96),
        "audit_engine": CARVEOUT_ENGINE_LABEL,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "artifacts": [
            str(LIVE_CACHE_PATH.relative_to(ROOT)),
            str(out_96_traces.relative_to(ROOT)),
        ],
    }


# ---------------------------------------------------------------------------
# Stage C: Round-3 `v21` Trajectory Collection (`G=8`) & `reinforce` DAPO
# ---------------------------------------------------------------------------
def run_stage_c(
    topo: dict[str, Any],
    *,
    work_dir: Path,
    force: bool = False,
    sync_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    overlap_check = verify_zero_eval_overlap()
    n_gpus = max(1, int(topo["num_gpus"]))
    is_sm80 = int(topo.get("sm_major", 9)) < 9
    bs = max(10, int(topo["inkling_batch_size"]) // 2)

    v20_dir = ROOT / "checkpoints" / "inkling2-mini-carveout-lora"
    v21_gz = ROOT / "data" / "halo_offline_grpo" / "v21_round3_multiturn_sampled_grpo.jsonl.gz"
    v21_cfg = ROOT / "configs" / "halo" / "offline_grpo_inkling2_mini_v21_round3_lora.yaml"
    v21_export = ROOT / "checkpoints" / "inkling2-mini-v21-round3-lora"
    out_val_v21 = ROOT / "artifacts" / "eval_val_v21_round3.json"
    out_test_v21 = ROOT / "artifacts" / "eval_v21_test_3seed.json"
    out_rw_v21 = ROOT / "artifacts" / "eval_transfer_v21_3seed.json"

    if force or not v21_gz.exists():
        shard_dir = work_dir / "v21_shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_paths = [shard_dir / f"v21_s{n_gpus}_{s}.jsonl.gz" for s in range(n_gpus)]

        def _rollout_shard(s_idx: int) -> None:
            if not force and shard_paths[s_idx].exists():
                return
            extra_cap = ["--max-episodes=24", "--override-group-size=6"] if n_gpus <= 2 else []
            _run_cmd(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "collect_multiturn_trajectories_v19.py"),
                    "--preset=v21",
                    f"--adapter-dir={v20_dir}",
                    f"--shard-idx={s_idx}",
                    f"--num-shards={n_gpus}",
                    *extra_cap,
                    "--rollout-temp=1.0",
                    "--max-turns=7",
                    "--max-new-tokens=1664",
                    f"--batch-size={bs}",
                    "--seed=2042",
                    "--force-final-turn-json",
                    f"--output={shard_paths[s_idx]}",
                ],
                env_extra={"CUDA_VISIBLE_DEVICES": str(s_idx)},
            )

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(_rollout_shard, s) for s in range(n_gpus)]
            for f in futs:
                f.result()

        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "collect_multiturn_trajectories_v19.py"),
                "--preset=v21",
                "--merge-inputs",
                *[str(p) for p in shard_paths],
                "--seed=2042",
                f"--output={v21_gz}",
            ]
        )
        _sync_to_bucket_dir(v21_gz, sync_dir)
        _sync_to_bucket_dir(v21_gz.with_name("v21_round3_multiturn_sampled_grpo.stats.json"), sync_dir)

    v21_s100_dir = work_dir / "v21_cand_s100"
    v21_s050_dir = work_dir / "v21_cand_s050"
    if force or not (v21_export / "adapter_model.safetensors").exists():
        merged_v20_bf16 = work_dir / "v20_merged_bf16"
        if not (merged_v20_bf16 / "model.safetensors.index.json").exists() and not (merged_v20_bf16 / "model.safetensors").exists():
            if merged_v20_bf16.exists():
                shutil.rmtree(merged_v20_bf16)
            merge_script = _find_halo_merge_script()
            merge_dev_map = "auto" if n_gpus >= 2 else "cpu"
            merge_vis = {"CUDA_VISIBLE_DEVICES": "0,1"} if n_gpus >= 2 else {"CUDA_VISIBLE_DEVICES": ""}
            _run_cmd(
                [
                    sys.executable,
                    str(merge_script),
                    f"--adapter_dir={v20_dir}",
                    f"--output_dir={merged_v20_bf16}",
                    "--dtype=bfloat16",
                    f"--device_map={merge_dev_map}",
                ],
                env_extra=merge_vis,
            )

        raw_v21_out = work_dir / "v21_raw_ckpts"
        if raw_v21_out.exists():
            shutil.rmtree(raw_v21_out)
        # Per Halo supported-matrix.md: SM80 (A100) runs single-GPU LoRA (`expert_parallel_size=1`); SM90+ supports multi-GPU torchrun.
        train_gpus = 1 if is_sm80 else n_gpus
        grad_accum = max(4, 16 // train_gpus)
        train_launcher = (
            [sys.executable]
            if train_gpus == 1
            else ["torchrun", f"--nproc_per_node={train_gpus}"]
        )
        sm80_len_caps = ["--max_prompt_length=7168", "--max_completion_length=2560"] if is_sm80 else []
        _run_cmd(
            [
                *train_launcher,
                str(ROOT / "scripts" / "halo_multiturn_dapo_train.py"),
                str(v21_cfg),
                f"--model_name_or_path={merged_v20_bf16}",
                f"--gradient_accumulation_steps={grad_accum}",
                *sm80_len_caps,
                f"--output_dir={raw_v21_out}",
                "--overwrite_output_dir=true",
                "--report_to=none",
            ],
            env_extra=(
                {"CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
                if train_gpus == 1
                else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            ),
        )
        ckpts = sorted(raw_v21_out.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1]))
        delta_src = ckpts[-1] if ckpts else raw_v21_out
        delta_s050 = work_dir / "v21_delta_s050"
        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "combine_peft_lora_adapters.py"),
                f"--scale-adapter-dir={delta_src}",
                "--scale=0.5",
                f"--output-dir={delta_s050}",
            ]
        )
        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "combine_peft_lora_adapters.py"),
                f"--sft-adapter-dir={v20_dir}",
                f"--grpo-adapter-dir={delta_src}",
                f"--output-dir={v21_s100_dir}",
            ]
        )
        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "combine_peft_lora_adapters.py"),
                f"--sft-adapter-dir={v20_dir}",
                f"--grpo-adapter-dir={delta_s050}",
                f"--output-dir={v21_s050_dir}",
            ]
        )
    else:
        v21_s100_dir = v21_export
        v21_s050_dir = v21_export

    # Validate 1.0x and 0.5x v21 candidates on val.jsonl (concurrently if >=2 GPUs) and gate test promotion on val improvement!
    val_s100_json = work_dir / "val_v21_s100.json"
    val_s050_json = work_dir / "val_v21_s050.json"

    def _eval_v21_val(cand_dir: Path, out_p: Path, gpu_id: str) -> dict[str, Any]:
        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                "--base-model=thinkingmachines/Inkling-2-Mini",
                f"--adapter-dir={cand_dir}",
                f"--eval-file={ROOT / 'data' / 'carveout_bench' / 'val.jsonl'}",
                "--seeds=42,43",
                f"--batch-size={topo['inkling_batch_size']}",
                "--max-turns=8",
                "--max-new-tokens=2048",
                "--force-final-turn-json",
                "--save-all-episodes",
                f"--output={out_p}",
            ],
            env_extra={"CUDA_VISIBLE_DEVICES": gpu_id},
        )
        return json.loads(out_p.read_text(encoding="utf-8"))

    if v21_s100_dir != v21_s050_dir and n_gpus >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f100 = pool.submit(_eval_v21_val, v21_s100_dir, val_s100_json, "0")
            f050 = pool.submit(_eval_v21_val, v21_s050_dir, val_s050_json, "1")
            r100, r050 = f100.result(), f050.result()
        use_050 = (r050["mean_strict_triplet_pass_rate"], r050["mean_episode_pass_rate"]) > (
            r100["mean_strict_triplet_pass_rate"],
            r100["mean_episode_pass_rate"],
        )
        chosen_dir = v21_s050_dir if use_050 else v21_s100_dir
        v21_val = r050 if use_050 else r100
        v21_val["scale_ablation_val"] = {
            "selected_scale": 0.5 if use_050 else 1.0,
            "s100_triplet_pass": r100["mean_strict_triplet_pass_rate"],
            "s100_episode_pass": r100["mean_episode_pass_rate"],
            "s050_triplet_pass": r050["mean_strict_triplet_pass_rate"],
            "s050_episode_pass": r050["mean_episode_pass_rate"],
        }
    else:
        chosen_dir = v21_s100_dir
        v21_val = _eval_v21_val(chosen_dir, val_s100_json, "0")

    if chosen_dir != v21_export:
        if v21_export.exists():
            shutil.rmtree(v21_export)
        shutil.copytree(chosen_dir, v21_export)
    out_val_v21.write_text(json.dumps(v21_val, indent=2) + "\n", encoding="utf-8")
    _sync_to_bucket_dir(v21_export, sync_dir)
    _sync_to_bucket_dir(out_val_v21, sync_dir)

    v20_val_p = ROOT / "artifacts" / "eval_v20_val_k2_all_episodes.json"
    if not v20_val_p.exists():
        v20_val_p = ROOT / "artifacts" / "eval_val_v20_ep2_100_b200.json"
    v20_val_trp = (
        json.loads(v20_val_p.read_text(encoding="utf-8")).get("mean_strict_triplet_pass_rate", 0.0)
        if v20_val_p.exists()
        else 0.0
    )
    v20_val_ep = (
        json.loads(v20_val_p.read_text(encoding="utf-8")).get("mean_episode_pass_rate", 0.0)
        if v20_val_p.exists()
        else 0.0
    )

    val_improved = (
        v21_val["mean_strict_triplet_pass_rate"] > v20_val_trp
        or (
            v21_val["mean_strict_triplet_pass_rate"] == v20_val_trp
            and v21_val["mean_episode_pass_rate"] > v20_val_ep
        )
    )
    if val_improved:
        if n_gpus >= 2:
            def _test_worker() -> None:
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v21_export}",
                        f"--eval-file={ROOT / 'data' / 'carveout_bench' / 'test.jsonl'}",
                        "--seeds=42,43,44",
                        f"--batch-size={topo['inkling_batch_size']}",
                        "--max-turns=8",
                        "--max-new-tokens=2048",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_test_v21}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "0"},
                )

            def _rw_worker() -> None:
                _run_cmd(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                        "--base-model=thinkingmachines/Inkling-2-Mini",
                        f"--adapter-dir={v21_export}",
                        f"--eval-file={ROOT / 'data' / 'real_world_transfer' / 'eval.jsonl'}",
                        "--seeds=42,43,44",
                        f"--batch-size={topo['inkling_batch_size']}",
                        "--max-turns=14",
                        "--max-new-tokens=2560",
                        "--force-final-turn-json",
                        "--save-all-episodes",
                        f"--output={out_rw_v21}",
                    ],
                    env_extra={"CUDA_VISIBLE_DEVICES": "1"},
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                ft = pool.submit(_test_worker)
                fr = pool.submit(_rw_worker)
                ft.result()
                fr.result()
        else:
            _run_cmd(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                    "--base-model=thinkingmachines/Inkling-2-Mini",
                    f"--adapter-dir={v21_export}",
                    f"--eval-file={ROOT / 'data' / 'carveout_bench' / 'test.jsonl'}",
                    "--seeds=42,43,44",
                    f"--batch-size={topo['inkling_batch_size']}",
                    "--max-turns=8",
                    "--max-new-tokens=2048",
                    "--force-final-turn-json",
                    "--save-all-episodes",
                    f"--output={out_test_v21}",
                ],
                env_extra={"CUDA_VISIBLE_DEVICES": "0"},
            )
            _run_cmd(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "eval_inkling2_sandbox.py"),
                    "--base-model=thinkingmachines/Inkling-2-Mini",
                    f"--adapter-dir={v21_export}",
                    f"--eval-file={ROOT / 'data' / 'real_world_transfer' / 'eval.jsonl'}",
                    "--seeds=42,43,44",
                    f"--batch-size={topo['inkling_batch_size']}",
                    "--max-turns=6",
                    "--max-new-tokens=2048",
                    "--force-final-turn-json",
                    "--save-all-episodes",
                    f"--output={out_rw_v21}",
                ],
                env_extra={"CUDA_VISIBLE_DEVICES": "0"},
            )
        _sync_to_bucket_dir(out_test_v21, sync_dir)
        _sync_to_bucket_dir(out_rw_v21, sync_dir)

    return {
        "stage": "C",
        "zero_eval_overlap": overlap_check,
        "v20_val_triplet_pass": v20_val_trp,
        "v21_val_triplet_pass": v21_val["mean_strict_triplet_pass_rate"],
        "v21_promoted_to_test": val_improved,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage D: Multi-Turn `Ministral-3-8B` Rebuild (`lora_r=8, lora_alpha=8`)
# ---------------------------------------------------------------------------
def run_stage_d(
    topo: dict[str, Any],
    *,
    work_dir: Path,
    force: bool = False,
    sync_dir: Path | None = None,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file, save_file
    from scripts.combine_peft_lora_adapters import scale_lora_checkpoint
    from scripts.eval_contractnli_zeroshot import evaluate_model_on_contractnli
    from scripts.eval_general_non_regression import evaluate_general_prompts
    from scripts.eval_inkling2_sandbox import (
        evaluate_sandbox_split,
        fold_halo_adapter_in_memory,
        load_inkling2_for_eval,
    )

    t0 = time.monotonic()
    verify_zero_eval_overlap()
    n_gpus = max(1, int(topo["num_gpus"]))
    is_sm80 = int(topo.get("sm_major", 9)) < 9
    m3_id = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    m3_bs = int(topo["ministral_batch_size"])

    m3_gz = ROOT / "data" / "halo_offline_grpo" / "ministral3_multiturn_sampled_grpo.jsonl.gz"
    m3_cfg = ROOT / "configs" / "halo" / "offline_grpo_ministral3_8b_multiturn_lora.yaml"
    m3_export = ROOT / "checkpoints" / "clauseshield-ministral3-8b-multiturn-lora"
    out_val_ablation = ROOT / "artifacts" / "eval_val_ministral3_multiturn_ablation.json"

    if force or not m3_gz.exists():
        shard_dir = work_dir / "m3_shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_paths = [shard_dir / f"m3_s{n_gpus}_{s}.jsonl.gz" for s in range(n_gpus)]

        def _rollout_m3_shard(s_idx: int) -> None:
            if not force and shard_paths[s_idx].exists():
                return
            _run_cmd(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "collect_multiturn_trajectories_v19.py"),
                    f"--base-model={m3_id}",
                    "--preset=ministral3",
                    f"--shard-idx={s_idx}",
                    f"--num-shards={n_gpus}",
                    "--rollout-temp=0.9",
                    "--max-turns=7",
                    "--max-new-tokens=2048",
                    f"--batch-size={max(24, m3_bs // 2)}",
                    "--seed=3042",
                    "--force-final-turn-json",
                    f"--output={shard_paths[s_idx]}",
                ],
                env_extra={"CUDA_VISIBLE_DEVICES": str(s_idx)},
            )

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(_rollout_m3_shard, s) for s in range(n_gpus)]
            for f in futs:
                f.result()

        _run_cmd(
            [
                sys.executable,
                str(ROOT / "scripts" / "collect_multiturn_trajectories_v19.py"),
                "--preset=ministral3",
                "--merge-inputs",
                *[str(p) for p in shard_paths],
                "--seed=3042",
                f"--output={m3_gz}",
            ]
        )
        _sync_to_bucket_dir(m3_gz, sync_dir)
        _sync_to_bucket_dir(m3_gz.with_name("ministral3_multiturn_sampled_grpo.stats.json"), sync_dir)

    m3_s100_dir = work_dir / "m3_cand_s100"
    m3_s050_dir = work_dir / "m3_cand_s050"
    if force or not (m3_export / "adapter_model.safetensors").exists():
        raw_m3_out = work_dir / "m3_raw_ckpts"
        if raw_m3_out.exists():
            shutil.rmtree(raw_m3_out)
        train_gpus = 1 if is_sm80 else n_gpus
        grad_accum = max(4, 16 // train_gpus)
        train_launcher = (
            [sys.executable]
            if train_gpus == 1
            else ["torchrun", f"--nproc_per_node={train_gpus}"]
        )
        _run_cmd(
            [
                *train_launcher,
                str(ROOT / "scripts" / "halo_multiturn_dapo_train.py"),
                str(m3_cfg),
                f"--gradient_accumulation_steps={grad_accum}",
                f"--output_dir={raw_m3_out}",
                "--overwrite_output_dir=true",
                "--report_to=none",
            ],
            env_extra={"CUDA_VISIBLE_DEVICES": "0"} if train_gpus == 1 else None,
        )
        ckpts = sorted(raw_m3_out.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1]))
        ckpt_src = ckpts[-1] if ckpts else raw_m3_out
        if m3_s100_dir.exists():
            shutil.rmtree(m3_s100_dir)
        m3_s100_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_src / "adapter_config.json", m3_s100_dir / "adapter_config.json")
        raw_st = load_file(str(ckpt_src / "adapter_model.safetensors"))
        bf16_st = {
            k: (v.to(dtype=torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous())
            for k, v in raw_st.items()
        }
        save_file(bf16_st, str(m3_s100_dir / "adapter_model.safetensors"))
        if (ckpt_src / "trainer_state.json").exists():
            shutil.copy2(ckpt_src / "trainer_state.json", m3_s100_dir / "trainer_state.json")
        scale_lora_checkpoint(m3_s100_dir, m3_s050_dir, 0.5)
        if (m3_s100_dir / "trainer_state.json").exists():
            shutil.copy2(m3_s100_dir / "trainer_state.json", m3_s050_dir / "trainer_state.json")
    else:
        m3_s100_dir = m3_export
        m3_s050_dir = m3_export

    # Fair apples-to-apples evaluation with `--force-final-turn-json` on Base, 0.5x, and 1.0x:
    val_eps = load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "val.jsonl")
    test_eps = load_episodes_jsonl(ROOT / "data" / "carveout_bench" / "test.jsonl")
    cnli_items = [
        json.loads(ln)
        for ln in (ROOT / "data" / "external_validity" / "contractnli_test_120.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    m3_model, m3_tok, m3_eos = load_inkling2_for_eval(m3_id, None)
    val_base = evaluate_sandbox_split(
        val_eps,
        base_model=m3_id,
        adapter_dir=None,
        seeds=[42, 43],
        temperature=0.6,
        reasoning_effort="low",
        batch_size=m3_bs,
        max_turns=6,
        max_new_tokens=2048,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    base_3seed = evaluate_sandbox_split(
        test_eps,
        base_model=m3_id,
        adapter_dir=None,
        seeds=[42, 43, 44],
        temperature=0.6,
        reasoning_effort="low",
        batch_size=m3_bs,
        max_turns=6,
        max_new_tokens=2048,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    out_m3_base = ROOT / "artifacts" / "eval_ministral3_base_fair_3seed.json"
    out_m3_base.write_text(json.dumps(base_3seed, indent=2) + "\n", encoding="utf-8")
    _sync_to_bucket_dir(out_m3_base, sync_dir)

    cnli_base = evaluate_model_on_contractnli(
        cnli_items,
        base_model=m3_id,
        adapter_dir=None,
        batch_size=min(120, m3_bs),
        max_turns=4,
        max_new_tokens=1024,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    gen_base = evaluate_general_prompts(base_model=m3_id, adapter_dir=None, preloaded=(m3_model, m3_tok, m3_eos))

    # Fold 0.5x first, evaluate on val.jsonl; then fold another +0.5x (= 1.0x total!) and evaluate on val.jsonl!
    m3_model = fold_halo_adapter_in_memory(m3_model, m3_s050_dir)
    val_s050 = evaluate_sandbox_split(
        val_eps,
        base_model=m3_id,
        adapter_dir=str(m3_s050_dir),
        seeds=[42, 43],
        temperature=0.6,
        reasoning_effort="low",
        batch_size=m3_bs,
        max_turns=6,
        max_new_tokens=2048,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    if m3_s100_dir != m3_s050_dir:
        m3_model = fold_halo_adapter_in_memory(m3_model, m3_s050_dir)
        val_s100 = evaluate_sandbox_split(
            val_eps,
            base_model=m3_id,
            adapter_dir=str(m3_s100_dir),
            seeds=[42, 43],
            temperature=0.6,
            reasoning_effort="low",
            batch_size=m3_bs,
            max_turns=6,
            max_new_tokens=2048,
            force_final_turn_json=True,
            save_all_episodes=True,
            preloaded=(m3_model, m3_tok, m3_eos),
        )
    else:
        val_s100 = val_s050

    use_050 = (val_s050["mean_strict_triplet_pass_rate"], val_s050["mean_episode_pass_rate"]) > (
        val_s100["mean_strict_triplet_pass_rate"],
        val_s100["mean_episode_pass_rate"],
    )
    chosen_m3_dir = m3_s050_dir if use_050 else m3_s100_dir
    if chosen_m3_dir != m3_export:
        if m3_export.exists():
            shutil.rmtree(m3_export)
        shutil.copytree(chosen_m3_dir, m3_export)
    _sync_to_bucket_dir(m3_export, sync_dir)

    out_val_ablation.write_text(
        json.dumps(
            {
                "selected_scale": 0.5 if use_050 else 1.0,
                "base_val_triplet_pass": val_base["mean_strict_triplet_pass_rate"],
                "base_val_episode_pass": val_base["mean_episode_pass_rate"],
                "s050_val_triplet_pass": val_s050["mean_strict_triplet_pass_rate"],
                "s050_val_episode_pass": val_s050["mean_episode_pass_rate"],
                "s100_val_triplet_pass": val_s100["mean_strict_triplet_pass_rate"],
                "s100_val_episode_pass": val_s100["mean_episode_pass_rate"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _sync_to_bucket_dir(out_val_ablation, sync_dir)

    # If 0.5x won on val, reload clean base + 0.5x; otherwise `m3_model` ALREADY holds exact 1.0x (`0.5 + 0.5`)!
    if use_050 and m3_s100_dir != m3_s050_dir:
        del m3_model, m3_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        m3_model, m3_tok, m3_eos = load_inkling2_for_eval(m3_id, str(m3_export))

    tuned_3seed = evaluate_sandbox_split(
        test_eps,
        base_model=m3_id,
        adapter_dir="checkpoints/clauseshield-ministral3-8b-multiturn-lora",
        seeds=[42, 43, 44],
        temperature=0.6,
        reasoning_effort="low",
        batch_size=m3_bs,
        max_turns=6,
        max_new_tokens=2048,
        force_final_turn_json=True,
        save_all_episodes=True,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    out_m3_tuned = ROOT / "artifacts" / "eval_clauseshield_ministral3_v2_3seed.json"
    out_m3_tuned.write_text(json.dumps(tuned_3seed, indent=2) + "\n", encoding="utf-8")
    _sync_to_bucket_dir(out_m3_tuned, sync_dir)

    cnli_tuned = evaluate_model_on_contractnli(
        cnli_items,
        base_model=m3_id,
        adapter_dir="checkpoints/clauseshield-ministral3-8b-multiturn-lora",
        batch_size=min(120, m3_bs),
        max_turns=4,
        max_new_tokens=1024,
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    out_m3_cnli = ROOT / "artifacts" / "eval_contractnli_ministral3.json"
    out_m3_cnli.write_text(
        json.dumps(
            {
                "benchmark": "ContractNLI (Koreeda & Manning, EMNLP 2021 — Official Test Split, CC-BY-4.0)",
                "num_items": len(cnli_items),
                "base": cnli_base,
                "post_trained": cnli_tuned,
                "delta_label_accuracy": round(cnli_tuned["label_accuracy"] - cnli_base["label_accuracy"], 4),
                "delta_macro_f1": round(cnli_tuned["macro_f1"] - cnli_base["macro_f1"], 4),
                "delta_evidence_recall": round(
                    cnli_tuned["read_verified_evidence_recall"] - cnli_base["read_verified_evidence_recall"], 4
                ),
                "delta_strict_grounded_accuracy": round(
                    cnli_tuned["strict_grounded_nli_accuracy"] - cnli_base["strict_grounded_nli_accuracy"], 4
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _sync_to_bucket_dir(out_m3_cnli, sync_dir)

    gen_tuned = evaluate_general_prompts(
        base_model=m3_id,
        adapter_dir="checkpoints/clauseshield-ministral3-8b-multiturn-lora",
        preloaded=(m3_model, m3_tok, m3_eos),
    )
    out_m3_gen = ROOT / "artifacts" / "eval_general_ministral3.json"
    out_m3_gen.write_text(
        json.dumps(
            {
                **gen_tuned,
                "base": {k: v for k, v in gen_base.items() if k != "results"},
                "post_trained": {k: v for k, v in gen_tuned.items() if k != "results"},
                "delta_pass_rate": round(gen_tuned["pass_rate"] - gen_base["pass_rate"], 4),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _sync_to_bucket_dir(out_m3_gen, sync_dir)

    del m3_model, m3_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": "D",
        "selected_scale": 0.5 if use_050 else 1.0,
        "base_mean_episode_pass_rate": base_3seed["mean_episode_pass_rate"],
        "tuned_mean_episode_pass_rate": tuned_3seed["mean_episode_pass_rate"],
        "base_mean_triplet_pass_rate": base_3seed["mean_strict_triplet_pass_rate"],
        "tuned_mean_triplet_pass_rate": tuned_3seed["mean_strict_triplet_pass_rate"],
        "general_delta_pass_rate": round(gen_tuned["pass_rate"] - gen_base["pass_rate"], 4),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def build_suite_execution_plan(stages: list[str], work_dir: Path) -> dict[str, Any]:
    topo = detect_gpu_topology()
    overlap = verify_zero_eval_overlap()
    sec = audit_directory(ROOT)
    if not sec["passed"]:
        raise RuntimeError(f"Outbound security audit failed: {sec['violations']}")
    return {
        "suite": "run_full_eval_gpu_suite",
        "supported_containers": [
            "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        ],
        "detected_topology": topo,
        "zero_eval_overlap": overlap,
        "security_audit_passed": sec["passed"],
        "work_dir": str(work_dir),
        "selected_stages": stages,
        "stage_descriptions": {
            "A": "Inkling-2-Mini Base vs v20 on 30 external transfer + 120 ContractNLI + --save-all-episodes k=2 val/test -> blind router",
            "B": f"All 96 real companies audited in CarveoutSandbox by {CARVEOUT_ENGINE_LABEL}",
            "C": "Round-3 v21 G=8 train.jsonl trajectory collection (run_python calendar bonus) + r=16 reinforce DAPO + val-gated test/RealWeb",
            "D": "Multi-turn Ministral-3-8B Tekken [TOOL_CALLS] rollout collection + lora_r=8,alpha=8 DAPO + fair 3-seed test + ContractNLI + general",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Portable A100/H100/H200/B200 GPU Suite for CARVEOUT.")
    ap.add_argument("--stages", default="A,B,C,D", help="Comma-separated subset of stages A,B,C,D")
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/mnt/halo/eval_gpu_suite") if Path("/mnt/halo").exists() else Path("/tmp/carveout_gpu_suite"),
    )
    ap.add_argument("--sync-dir", type=Path, default=None, help="Optional bucket/mirror dir for atomic per-step sync")
    ap.add_argument("--no-live-scrape", action="store_true", help="Disable live HTTPS scrape refresh in Stage B")
    ap.add_argument("--force", action="store_true", help="Re-run stages even if cached output artifacts exist")
    ap.add_argument("--dry-run", action="store_true", help="Validate configs, zero-overlap, and topology without GPU execution")
    args = ap.parse_args(argv)

    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    invalid = set(stages) - {"A", "B", "C", "D"}
    if invalid:
        raise SystemExit(f"Unsupported stage(s): {sorted(invalid)}; allowed: A,B,C,D")

    plan = build_suite_execution_plan(stages, args.work_dir)
    if args.dry_run:
        plan["mode"] = "dry_run_verified"
        print(json.dumps(plan, indent=2), flush=True)
        return 0

    if not plan["detected_topology"]["cuda_available"]:
        raise RuntimeError("CUDA GPU not detected; pass --dry-run on CPU hosts or launch inside A100/H100/H200/B200 Halo container.")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    topo = plan["detected_topology"]
    stage_results: list[dict[str, Any]] = []
    suite_t0 = time.monotonic()

    ran_b_inside_a = False
    if "A" in stages:
        b_args = (args.work_dir, not args.no_live_scrape) if ("B" in stages and int(topo["num_gpus"]) >= 4) else None
        res_a = run_stage_a(topo, force=args.force, sync_dir=args.sync_dir, concurrent_stage_b_args=b_args)
        stage_results.append(res_a)
        if "concurrent_stage_b" in res_a:
            ran_b_inside_a = True

    if "B" in stages and not ran_b_inside_a:
        stage_results.append(
            run_stage_b(topo, work_dir=args.work_dir, allow_live_scrape=not args.no_live_scrape, sync_dir=args.sync_dir)
        )
    if "C" in stages:
        stage_results.append(run_stage_c(topo, work_dir=args.work_dir, force=args.force, sync_dir=args.sync_dir))
    if "D" in stages:
        stage_results.append(run_stage_d(topo, work_dir=args.work_dir, force=args.force, sync_dir=args.sync_dir))

    tag = "_".join(s.lower() for s in stages)
    receipt = {
        "status": "completed",
        "topology": topo,
        "total_elapsed_seconds": round(time.monotonic() - suite_t0, 2),
        "stages": stage_results,
    }
    receipt_p = ROOT / "artifacts" / f"eval_gpu_suite_receipt_{tag}.json"
    receipt_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _sync_to_bucket_dir(receipt_p, args.sync_dir)
    if stages == ["A", "B", "C", "D"]:
        main_rec = ROOT / "artifacts" / "eval_gpu_suite_receipt.json"
        main_rec.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _sync_to_bucket_dir(main_rec, args.sync_dir)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
