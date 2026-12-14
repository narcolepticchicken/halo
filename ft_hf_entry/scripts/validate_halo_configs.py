#!/usr/bin/env python3
"""Static + AST validator verifying every CARVEOUT Halo YAML config against
upstream `halo-upstream/halo/configs/*.py`, `trl`, and `transformers.TrainingArguments`.

Guarantees zero unknown YAML keys (`submission.yaml` L50: "Halo refuses a config
key no config declares") and enforces Halo 1.3.0's cross-field validation rules
even on machines without CUDA or `transformers 5.24.1`.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _resolve_upstream_configs_dir() -> Path:
    candidates: list[Path] = []
    env_halo = os.environ.get("HALO_ROOT", "").strip()
    if env_halo:
        candidates.append(Path(env_halo) / "halo" / "configs")
    candidates.extend(
        [
            ROOT.parent / "halo" / "configs",
            Path("/workspace/halo/configs"),
            ROOT / "halo-upstream" / "halo" / "configs",
        ]
    )
    try:
        import halo  # type: ignore[import-not-found]

        candidates.append(Path(halo.__file__).resolve().parent / "configs")
    except Exception:
        pass
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


UPSTREAM_CONFIGS_DIR = _resolve_upstream_configs_dir()


# Standard HuggingFace `TrainingArguments` + `trl.SFTConfig` + `trl.ModelConfig` fields
# referenced by Halo's SFT and OfflineGRPO trainers.
KNOWN_HF_AND_TRL_FIELDS: frozenset[str] = frozenset(
    {
        # ModelConfig (TRL)
        "model_name_or_path",
        "model_revision",
        "dtype",
        "torch_dtype",
        "trust_remote_code",
        "attn_implementation",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "lora_modules_to_save",
        "lora_task_type",
        "use_rslora",
        "use_dora",
        "load_in_8bit",
        "load_in_4bit",
        "bnb_4bit_quant_type",
        "use_bnb_nested_quant",
        # SFTConfig (TRL)
        "max_length",
        "packing",
        "padding_free",
        "use_liger_kernel",
        "dataset_num_proc",
        "eos_token",
        "pad_token",
        # TrainingArguments (Transformers)
        "output_dir",
        "overwrite_output_dir",
        "do_train",
        "do_eval",
        "eval_strategy",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "num_train_epochs",
        "max_steps",
        "lr_scheduler_type",
        "warmup_ratio",
        "warmup_steps",
        "logging_dir",
        "logging_strategy",
        "logging_first_step",
        "logging_steps",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "save_safetensors",
        "save_only_model",
        "seed",
        "data_seed",
        "bf16",
        "fp16",
        "dataloader_drop_last",
        "eval_steps",
        "dataloader_num_workers",
        "run_name",
        "disable_tqdm",
        "remove_unused_columns",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "report_to",
        "optim",
    }
)


def extract_halo_dataclass_fields(configs_dir: Path) -> set[str]:
    """Extract all `init != False` dataclass field names across `halo/configs/*.py` via AST."""
    discovered: set[str] = set()
    if not configs_dir.exists():
        return discovered

    for py_file in sorted(configs_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        field_name = stmt.target.id
                        if field_name.isupper() or field_name.startswith("_"):
                            continue
                        # Skip `field(..., init=False)` such as OfflineGRPOConfig.max_length!
                        is_init_false = False
                        if isinstance(stmt.value, ast.Call):
                            for kw in stmt.value.keywords:
                                if kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                                    is_init_false = True
                        if not is_init_false:
                            discovered.add(field_name)
    return discovered


def validate_single_halo_yaml(path: Path, allowed_sft: set[str], allowed_offline_grpo: set[str]) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected top-level YAML mapping")

    name = path.name
    if name == "whitecircle_offline_scoring.yaml":
        if "rewards" not in raw or not isinstance(raw["rewards"], list):
            raise ValueError(f"{path}: expected `rewards` list")
        for term in raw["rewards"]:
            if term.get("source") != "whitecircle" or "environment_id" not in term:
                raise ValueError(f"{path}: invalid whitecircle reward term {term}")
        return {"file": name, "kind": "reward_scoring", "keys": len(raw), "valid": True}

    is_offline_grpo = "offline_grpo" in name
    allowed = allowed_offline_grpo if is_offline_grpo else allowed_sft
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown Halo config keys {unknown}")

    # Cross-field Halo 1.3.0 validation invariants:
    if is_offline_grpo:
        if "max_length" in raw:
            raise ValueError(f"{path}: OfflineGRPOConfig declares max_length with init=False; use max_prompt_length/max_completion_length!")
        if raw.get("loss_type") not in {None, "grpo", "dapo", "dr_grpo"}:
            raise ValueError(f"{path}: invalid loss_type {raw.get('loss_type')!r}")
        if raw.get("policy_gradient_formulation") not in {None, "prob_weighted", "reinforce"}:
            raise ValueError(f"{path}: invalid policy_gradient_formulation {raw.get('policy_gradient_formulation')!r}")
        if raw.get("advantage_method") not in {
            None,
            "z_norm",
            "minmax",
            "quantile_norm",
            "quantile_uniform",
            "robust",
        }:
            raise ValueError(f"{path}: invalid advantage_method {raw.get('advantage_method')!r}")
        emp = raw.get("best_completion_emphasis", 0.0)
        if isinstance(emp, str):
            if emp != "auto":
                raise ValueError(f"{path}: best_completion_emphasis string must be 'auto', got {emp!r}")
        elif emp != 0.0 and not (emp > 1.0):
            raise ValueError(f"{path}: best_completion_emphasis float must be 0.0 or > 1.0, got {emp}")
        if raw.get("initial_min_log_prob") is not None and raw.get("min_log_prob") is None:
            raise ValueError(f"{path}: initial_min_log_prob requires min_log_prob")
        if raw.get("generate_eval_examples") is False and "num_eval_examples" in raw:
            raise ValueError(f"{path}: num_eval_examples is rejected when generate_eval_examples is false")
    else:
        if raw.get("train_on_completions_only", True) and not raw.get("assistant_message_template"):
            raise ValueError(f"{path}: SFT with train_on_completions_only requires assistant_message_template")

    if raw.get("moe_balancing") in {"none", "aux_loss"} and "router_balancing_rate" in raw:
        raise ValueError(f"{path}: router_balancing_rate rejected under moe_balancing={raw.get('moe_balancing')}")

    if "Inkling-2-Mini" in str(raw.get("model_name_or_path", "")):
        if raw.get("pad_token") != "<|endoftext|>":
            raise ValueError(f"{path}: Inkling-2-Mini requires pad_token: '<|endoftext|>'")
        if raw.get("use_peft") and isinstance(raw.get("lora_target_modules"), str):
            if ".linear" not in raw["lora_target_modules"]:
                raise ValueError(f"{path}: Halo 1.3.0 (transformers 5.24) requires `.linear` suffix on Inkling2 attention LoRA")

    return {
        "file": name,
        "kind": "offline_grpo" if is_offline_grpo else "sft",
        "keys": len(raw),
        "valid": True,
    }


def validate_all_halo_configs(halo_configs_dir: Path | None = None) -> list[dict[str, Any]]:
    target_dir = halo_configs_dir or (ROOT / "configs" / "halo")
    ast_fields = extract_halo_dataclass_fields(UPSTREAM_CONFIGS_DIR)
    all_fields = set(KNOWN_HF_AND_TRL_FIELDS) | ast_fields
    # OfflineGRPOConfig sets max_length(init=False), so remove max_length/packing from offline GRPO allowed set!
    offline_allowed = all_fields - {"max_length", "packing", "padding_free", "assistant_message_template", "conversation_field"}
    sft_allowed = all_fields

    results: list[dict[str, Any]] = []
    for yaml_path in sorted(target_dir.glob("*.yaml")):
        results.append(validate_single_halo_yaml(yaml_path, sft_allowed, offline_allowed))
    return results


def main() -> int:
    results = validate_all_halo_configs()
    print(json.dumps({"validated_configs": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
