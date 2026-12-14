#!/usr/bin/env python3
"""Numerically sort Halo `checkpoint-*` directories after `v19` training and stage Epoch 1/2/3 + 0.75x LoRAs."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage Epoch 1, Epoch 2, Epoch 2 (0.75x), and Epoch 3 LoRA checkpoints.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--ep1-dir", type=Path, required=True)
    parser.add_argument("--ep2-dir", type=Path, required=True)
    parser.add_argument("--ep2-s075-dir", type=Path, required=True)
    parser.add_argument("--ep3-dir", type=Path, required=True)
    parser.add_argument("--telemetry-out", type=Path, required=True)
    parser.add_argument(
        "--compose-with-stage1-dir",
        type=Path,
        default=None,
        help="Optional Stage-1 PEFT adapter (`v19`, r=32) to compose with each Stage-2 checkpoint (`v20`, r=16) into standalone Hub-ready r=48 adapters.",
    )
    args = parser.parse_args(argv)

    ckpts = sorted(
        (p for p in args.raw_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.rsplit("-", 1)[-1]),
    )
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint-* directories found under {args.raw_dir}")

    ep1_src = ckpts[0]
    ep2_src = ckpts[1] if len(ckpts) >= 2 else ckpts[-1]
    ep3_src = ckpts[-1]

    for dst, src in ((args.ep1_dir, ep1_src), (args.ep2_dir, ep2_src), (args.ep3_dir, ep3_src)):
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    ts_src = ep3_src / "trainer_state.json"
    if not ts_src.exists():
        raise FileNotFoundError(f"Missing trainer_state.json in {ep3_src}")
    args.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ts_src, args.telemetry_out)

    if args.ep2_s075_dir.exists():
        shutil.rmtree(args.ep2_s075_dir)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "combine_peft_lora_adapters.py"),
            f"--scale-adapter-dir={args.ep2_dir}",
            "--scale=0.75",
            f"--output-dir={args.ep2_s075_dir}",
        ],
        check=True,
    )
    if args.compose_with_stage1_dir is not None:
        for target_dir in (args.ep1_dir, args.ep2_dir, args.ep2_s075_dir, args.ep3_dir):
            tmp_stage2 = target_dir.with_name(target_dir.name + "_stage2_tmp")
            if tmp_stage2.exists():
                shutil.rmtree(tmp_stage2)
            shutil.move(str(target_dir), str(tmp_stage2))
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "combine_peft_lora_adapters.py"),
                    f"--sft-adapter-dir={args.compose_with_stage1_dir}",
                    f"--grpo-adapter-dir={tmp_stage2}",
                    f"--output-dir={target_dir}",
                ],
                check=True,
            )
            shutil.rmtree(tmp_stage2)
    print(
        f"[stage_v19_checkpoints] ep1={ep1_src.name} ep2={ep2_src.name} ep3={ep3_src.name} -> staged cleanly.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
