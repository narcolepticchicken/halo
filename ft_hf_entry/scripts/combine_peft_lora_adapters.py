#!/usr/bin/env python3
"""Exact Rank-Additive PEFT LoRA Combiner (`Stage 1 SFT LoRA + Stage 2 GRPO LoRA`).

When Stage 1 SFT trains a rank-`r1` LoRA adapter (`alpha1`) on `base_model`
(`W_sft = W_0 + (alpha1/r1) * B1 @ A1`) and Stage 2 Offline GRPO trains a
rank-`r2` LoRA adapter (`alpha2`) on `W_sft` targeting the identical linear
projections with equal scaling (`alpha1/r1 == alpha2/r2 == s`), the exact two-stage
weight update relative to `W_0` is:

    Delta W = s * (B1 @ A1 + B2 @ A2) = s * [B1, B2] @ [A1; A2]

This script concatenates `B_comb = cat([B1, B2], dim=1)` and
`A_comb = cat([A1, A2], dim=0)` via `torch.cat` with `r = r1 + r2` and
`alpha = s * (r1 + r2)`, verifying the exact block-matrix identity in FP32
(`max_fp32_relative_error <= 1e-5`) and preserving Stage 1's
`base_model_name_or_path` (e.g. `Qwen/Qwen3-8B` at its pinned revision) so the
combined PEFT LoRA checkpoint loads directly onto the base model with zero
rank-truncation error and without bundling redundant multi-MB tokenizer blobs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def _normalize_base_model_id(raw_base: str | None, canonical_base_model_id: str | None) -> str | None:
    val = (raw_base or "").strip()
    if canonical_base_model_id and (
        not val
        or val.startswith(("/", "."))
        or "/tmp/" in val
        or "merged" in val.lower()
    ):
        return canonical_base_model_id
    return val or canonical_base_model_id


def combine_lora_checkpoints(
    sft_adapter_dir: Path,
    grpo_adapter_dir: Path,
    output_dir: Path,
    *,
    base_model_id: str | None = "Qwen/Qwen3-8B",
) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((sft_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((grpo_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))

    r1, alpha1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, alpha2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    scale1 = alpha1 / r1
    scale2 = alpha2 / r2
    if abs(scale1 - scale2) > 1e-6:
        raise ValueError(f"LoRA scaling mismatch: Stage 1 alpha/r={scale1} vs Stage 2 alpha/r={scale2}")

    sd1 = load_file(str(sft_adapter_dir / "adapter_model.safetensors"))
    sd2 = load_file(str(grpo_adapter_dir / "adapter_model.safetensors"))
    if set(sd1.keys()) != set(sd2.keys()):
        only1 = sorted(set(sd1.keys()) - set(sd2.keys()))[:5]
        only2 = sorted(set(sd2.keys()) - set(sd1.keys()))[:5]
        raise ValueError(f"Adapter key mismatch between SFT and GRPO: only_sft={only1}, only_grpo={only2}")

    combined: dict[str, torch.Tensor] = {}
    a_keys = sorted(k for k in sd1 if ".lora_A." in k)
    max_rel_err = 0.0
    for a_key in a_keys:
        b_key = a_key.replace(".lora_A.", ".lora_B.")
        if b_key not in sd1:
            raise KeyError(f"Missing paired B matrix {b_key} for {a_key}")
        a1, b1 = sd1[a_key], sd1[b_key]
        a2, b2 = sd2[a_key], sd2[b_key]
        a_comb = torch.cat([a1, a2], dim=0).contiguous()
        b_comb = torch.cat([b1, b2], dim=1).contiguous()

        # Verify exact block-matrix identity in fp32:
        lhs = scale1 * (b_comb.float() @ a_comb.float())
        rhs = scale1 * (b1.float() @ a1.float()) + scale2 * (b2.float() @ a2.float())
        denom = rhs.abs().max().item() or 1.0
        rel_err = (lhs - rhs).abs().max().item() / denom
        max_rel_err = max(max_rel_err, rel_err)
        if rel_err > 1e-5:
            raise RuntimeError(f"Block-LoRA algebraic check failed on {a_key}: rel_err={rel_err}")

        combined[a_key] = a_comb
        combined[b_key] = b_comb

    # Copy any non-lora_A/B keys if identical, else raise:
    for k in sd1:
        if k not in combined:
            if not torch.equal(sd1[k], sd2[k]):
                raise ValueError(f"Unexpected differing non-LoRA key {k}")
            combined[k] = sd1[k]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-training, non-tokenizer provenance sidecars (README.md, etc.) from Stage 1;
    # omit redundant >10 MB tokenizer blobs so PEFT/Transformers loads tokenizer cleanly from base_model_name_or_path.
    skip_sidecars = {
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "training_args.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "chat_template.jinja",
    }
    for item in sft_adapter_dir.iterdir():
        if item.is_file() and item.name not in skip_sidecars:
            shutil.copy2(item, output_dir / item.name)

    r_comb = r1 + r2
    alpha_comb = round(scale1 * r_comb, 6)
    if alpha_comb.is_integer():
        alpha_comb = int(alpha_comb)
    out_cfg = dict(cfg1)
    out_cfg["r"] = r_comb
    out_cfg["lora_alpha"] = alpha_comb
    norm_base = _normalize_base_model_id(out_cfg.get("base_model_name_or_path"), base_model_id)
    if norm_base:
        out_cfg["base_model_name_or_path"] = norm_base

    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(combined, str(output_dir / "adapter_model.safetensors"))

    summary = {
        "base_model_name_or_path": out_cfg.get("base_model_name_or_path"),
        "r_sft": r1,
        "r_grpo": r2,
        "r_combined": r_comb,
        "lora_alpha_combined": alpha_comb,
        "num_adapted_projections": len(a_keys),
        "max_fp32_relative_error": max_rel_err,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, indent=2))
    return summary


def scale_lora_checkpoint(
    adapter_dir: Path,
    output_dir: Path,
    scale: float,
    *,
    base_model_id: str | None = "Qwen/Qwen3-8B",
) -> dict:
    """Multiply `lora_B` tensors by `scale` in fp32->orig_dtype so `Delta W_new = scale * Delta W`."""
    import torch
    from safetensors.torch import load_file, save_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    scaled: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".lora_B." in k or k.endswith(".lora_B"):
            scaled[k] = (v.float() * float(scale)).to(v.dtype).contiguous()
        else:
            scaled[k] = v.contiguous()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in adapter_dir.iterdir():
        if item.is_file() and item.name not in {
            "adapter_model.safetensors",
            "adapter_config.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "trainer_state.json",
            "training_args.bin",
        }:
            shutil.copy2(item, output_dir / item.name)
    norm_base = _normalize_base_model_id(cfg.get("base_model_name_or_path"), base_model_id)
    if norm_base:
        cfg["base_model_name_or_path"] = norm_base
    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(scaled, str(output_dir / "adapter_model.safetensors"))
    res = {"source": str(adapter_dir), "output_dir": str(output_dir), "scale": scale}
    print(json.dumps(res, indent=2))
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Scale or combine Stage 1 SFT + Stage 2 GRPO PEFT LoRA checkpoints.")
    parser.add_argument("--sft-adapter-dir", type=Path, default=None)
    parser.add_argument("--grpo-adapter-dir", type=Path, default=None)
    parser.add_argument("--scale-adapter-dir", type=Path, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--base-model-id", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.scale_adapter_dir is not None:
        scale_lora_checkpoint(args.scale_adapter_dir, args.output_dir, args.scale, base_model_id=args.base_model_id)
        return 0
    if args.sft_adapter_dir is None or args.grpo_adapter_dir is None:
        raise SystemExit("Pass either --scale-adapter-dir or both --sft-adapter-dir and --grpo-adapter-dir")
    combine_lora_checkpoints(args.sft_adapter_dir, args.grpo_adapter_dir, args.output_dir, base_model_id=args.base_model_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
