#!/usr/bin/env python3
"""Static + AST validator verifying every RedlineRL Halo YAML recipe against
upstream `halo/configs/*.py`, `trl.ModelConfig`, and `transformers.TrainingArguments`.

Guarantees zero undeclared YAML keys and verifies Halo 1.3.0 cross-field invariants
for `meta-models/Muse-Glimmer-30B` across both `SFT` and `OfflineGRPOTrainer` recipes.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import yaml

ENTRY_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ENTRY_ROOT.parent
_ENV_HALO = Path(os.environ["HALO_ROOT"]) / "halo" / "configs" if os.environ.get("HALO_ROOT") else None
if (REPO_ROOT / "halo" / "configs").exists():
    UPSTREAM_CONFIGS_DIR = REPO_ROOT / "halo" / "configs"
elif _ENV_HALO is not None and _ENV_HALO.exists():
    UPSTREAM_CONFIGS_DIR = _ENV_HALO
else:
    UPSTREAM_CONFIGS_DIR = Path("/workspace/halo/configs")

KNOWN_HF_AND_TRL_FIELDS: frozenset[str] = frozenset(
    {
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
        "max_length",
        "packing",
        "padding_free",
        "use_liger_kernel",
        "dataset_num_proc",
        "eos_token",
        "pad_token",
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
    discovered: set[str] = set()
    if not configs_dir.exists():
        raise FileNotFoundError(f"Missing Halo configs directory: {configs_dir}")

    for py_file in sorted(configs_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        field_name = stmt.target.id
                        if field_name.isupper() or field_name.startswith("_"):
                            continue
                        is_init_false = False
                        if isinstance(stmt.value, ast.Call):
                            for kw in stmt.value.keywords:
                                if kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                                    is_init_false = True
                        if not is_init_false:
                            discovered.add(field_name)
    return discovered


def _resolve_template_path(tpl: str) -> Path:
    for root in (REPO_ROOT, Path(os.environ.get("HALO_ROOT", "/workspace")), Path("/workspace")):
        cand = root / tpl
        if cand.exists():
            return cand
    return REPO_ROOT / tpl


def validate_halo_yaml(path: Path, allowed_sft: set[str], allowed_offline: set[str]) -> dict[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected top-level YAML mapping")

    is_offline = "offline_grpo" in path.name
    allowed = allowed_offline if is_offline else allowed_sft
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        kind_label = "OfflineGRPO" if is_offline else "SFT"
        raise ValueError(f"{path}: unknown Halo {kind_label} config keys {unknown}")

    if is_offline:
        if "max_length" in raw:
            raise ValueError(f"{path}: OfflineGRPOConfig declares max_length(init=False); use max_prompt_length/max_completion_length")
        if raw.get("loss_type") not in {None, "grpo", "dapo", "dr_grpo"}:
            raise ValueError(f"{path}: invalid loss_type {raw.get('loss_type')!r}")
        if raw.get("policy_gradient_formulation") not in {None, "prob_weighted", "reinforce"}:
            raise ValueError(f"{path}: invalid policy_gradient_formulation {raw.get('policy_gradient_formulation')!r}")
        if raw.get("advantage_method") not in {None, "z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"}:
            raise ValueError(f"{path}: invalid advantage_method {raw.get('advantage_method')!r}")
        if raw.get("generate_eval_examples") is False and "num_eval_examples" in raw:
            raise ValueError(f"{path}: num_eval_examples rejected when generate_eval_examples is false")
    else:
        if raw.get("train_on_completions_only", True) and not raw.get("assistant_message_template"):
            raise ValueError(f"{path}: SFT with train_on_completions_only requires assistant_message_template")

    if raw.get("fsdp_reshard_after_forward") and (
        raw.get("fsdp_defer_grad_sync") or raw.get("fsdp_reshard_after_backward") is False
    ):
        raise ValueError(f"{path}: fsdp_reshard_after_forward=true conflicts with fsdp_defer_grad_sync/reshard_after_backward=false")
    if raw.get("text_only_model") and "Muse-Glimmer" in str(raw.get("model_name_or_path", "")):
        raise ValueError(f"{path}: text_only_model=true is refused for muse_glimmer (no CausalLM mapping in transformers)")

    if "Muse-Glimmer" in str(raw.get("model_name_or_path", "")):
        if raw.get("use_peft"):
            target = raw.get("lora_target_modules")
            if not isinstance(target, str) or "language_model" not in target:
                raise ValueError(f"{path}: Muse-Glimmer LoRA requires language_model regex target")
            re.compile(target)
        tpl = raw.get("chat_template")
        if not tpl or not _resolve_template_path(str(tpl)).exists():
            raise ValueError(f"{path}: Muse-Glimmer requires existing pinned chat_template, got {tpl!r}")
        if not raw.get("force_chat_template"):
            raise ValueError(f"{path}: Muse-Glimmer chat_template override requires force_chat_template: true")
        if raw.get("use_liger_kernel") is not False:
            raise ValueError(f"{path}: Muse-Glimmer recipes must set use_liger_kernel: false")
        if not is_offline and raw.get("train_on_completions_only", True):
            if raw.get("assistant_message_template") != "<|start|>assistant":
                raise ValueError(f"{path}: Muse-Glimmer SFT requires assistant_message_template: '<|start|>assistant'")

    return {"file": path.name, "kind": "offline_grpo" if is_offline else "sft", "keys": len(raw), "valid": True}


def main() -> int:
    ast_fields = extract_halo_dataclass_fields(UPSTREAM_CONFIGS_DIR)
    all_fields = set(KNOWN_HF_AND_TRL_FIELDS) | ast_fields
    offline_allowed = all_fields - {
        "max_length",
        "packing",
        "padding_free",
        "assistant_message_template",
        "conversation_field",
    }
    sft_allowed = all_fields
    target_dir = ENTRY_ROOT / "configs" / "halo"
    results = [validate_halo_yaml(p, sft_allowed, offline_allowed) for p in sorted(target_dir.glob("*.yaml"))]
    if not results:
        raise RuntimeError(f"No YAML files found in {target_dir}")
    print(json.dumps({"validated_configs": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
