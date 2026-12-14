#!/usr/bin/env python3
"""Exact Rank-Additive PEFT LoRA Combiner (`Stage 1 SFT LoRA + Stage 2 GRPO LoRA`) for Ministral-3-8B.

When Stage 1 SFT trains a rank-`r1` LoRA adapter (`alpha1`) on `base_model`
(`W_sft = W_0 + (alpha1/r1) * B1 @ A1`) and Stage 2 Offline GRPO trains a
rank-`r2` LoRA adapter (`alpha2`) on `W_sft` targeting identical linear
projections with equal scaling (`alpha1/r1 == alpha2/r2 == s`), the exact two-stage
weight update relative to `W_0` is:

    Delta W = s * (B1 @ A1 + B2 @ A2) = s * [B1, B2] @ [A1; A2]

Concatenates `B_comb = cat([B1, B2], dim=1)` and `A_comb = cat([A1, A2], dim=0)`
with `r = r1 + r2` and `alpha = s * (r1 + r2)`, exporting compact BF16 safetensors
while preserving Stage 1's `base_model_name_or_path` and `revision`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


SKIP_SIDECARS = {
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "training_args.bin",
}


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
    export_bf16: bool = True,
    method: str = "qr_svd",
    base_model_id: str | None = "mistralai/Ministral-3-8B-Instruct-2512-BF16",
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

        target_dtype = torch.bfloat16 if export_bf16 else a1.dtype
        rhs_fp64 = scale1 * (b1.double() @ a1.double()) + scale2 * (b2.double() @ a2.double())

        if method == "qr_svd":
            b_cat = torch.cat([b1.double(), b2.double()], dim=1)
            a_cat = torch.cat([a1.double(), a2.double()], dim=0)
            q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
            core = r_b @ r_a.T
            u_s, sing, vh_s = torch.linalg.svd(core, full_matrices=False)
            sqrt_s = torch.sqrt(torch.clamp(sing, min=0.0))
            b_fp32 = ((q_b @ u_s) * sqrt_s.unsqueeze(0)).float()
            a_fp32 = (sqrt_s.unsqueeze(1) * (vh_s @ q_a.T)).float()
            # Verify exact FP64->FP32 QR/SVD identity before BF16 cast
            fp32_lhs = scale1 * (b_fp32.double() @ a_fp32.double())
            denom = rhs_fp64.abs().max().item() or 1.0
            rel_err = (fp32_lhs - rhs_fp64).abs().max().item() / denom
            if rel_err > 1e-4:
                raise RuntimeError(f"QR/SVD algebraic check failed on {a_key}: rel_err={rel_err}")
            a_comb = a_fp32.to(target_dtype).contiguous()
            b_comb = b_fp32.to(target_dtype).contiguous()
        else:
            a1_c = a1.to(target_dtype)
            b1_c = b1.to(target_dtype)
            a2_c = a2.to(target_dtype)
            b2_c = b2.to(target_dtype)
            a_comb = torch.cat([a1_c, a2_c], dim=0).contiguous()
            b_comb = torch.cat([b1_c, b2_c], dim=1).contiguous()
            lhs = scale1 * (b_comb.float() @ a_comb.float())
            rhs = scale1 * (b1_c.float() @ a1_c.float()) + scale2 * (b2_c.float() @ a2_c.float())
            denom = rhs.abs().max().item() or 1.0
            rel_err = (lhs - rhs).abs().max().item() / denom
            if rel_err > 1e-5:
                raise RuntimeError(f"Block-LoRA algebraic check failed on {a_key}: rel_err={rel_err}")

        max_rel_err = max(max_rel_err, rel_err)

        combined[a_key] = a_comb
        combined[b_key] = b_comb

    for k in sd1:
        if k not in combined:
            if not torch.equal(sd1[k], sd2[k]):
                raise ValueError(f"Unexpected differing non-LoRA key {k}")
            combined[k] = sd1[k].to(torch.bfloat16).contiguous() if (export_bf16 and sd1[k].is_floating_point()) else sd1[k].contiguous()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in sft_adapter_dir.iterdir():
        if item.is_file() and item.name not in SKIP_SIDECARS:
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

    size_mb = (output_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
    summary = {
        "base_model_name_or_path": out_cfg.get("base_model_name_or_path"),
        "revision": out_cfg.get("revision"),
        "r_sft": r1,
        "r_grpo": r2,
        "r_combined": r_comb,
        "lora_alpha_combined": alpha_comb,
        "num_adapted_projections": len(a_keys),
        "method": method,
        "export_bf16": export_bf16,
        "adapter_size_mb": round(size_mb, 2),
        "max_fp32_relative_error": max_rel_err,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine Stage 1 SFT + Stage 2 GRPO PEFT LoRA checkpoints.")
    parser.add_argument("--sft-adapter-dir", required=True, type=Path)
    parser.add_argument("--grpo-adapter-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--keep-fp32", action="store_true", default=False)
    parser.add_argument("--method", choices=("qr_svd", "concat"), default="qr_svd")
    parser.add_argument("--base-model-id", type=str, default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    args = parser.parse_args()
    combine_lora_checkpoints(
        args.sft_adapter_dir,
        args.grpo_adapter_dir,
        args.output_dir,
        export_bf16=not args.keep_fp32,
        method=args.method,
        base_model_id=args.base_model_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
