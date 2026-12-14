#!/usr/bin/env python3
"""Halo 1.3.0 Multi-Turn Sampled-Token Offline GRPO Trainer Entrypoint (`v19`).

Uses Halo's native `OfflineGRPOTrainer` (`loss_type="dapo"`, `policy_gradient_formulation="reinforce"`,
`min_log_prob=-3.0`, live PEFT `kl_beta=0.015`) with two clean multi-turn properties matching Halo's
environmental GRPO (`train_on_sampled_tokens` + `expand_traj_to_rows`):
1. Consumes pre-tokenized sampled per-turn `(prompt_input_ids, completion_input_ids, group_id, group_size, advantage)`
   rows directly from `collect_multiturn_trajectories_v19.py` (splitting `train/eval` cleanly by episode `group_id`
   so turns from the same episode never leak across splits).
2. Shuffles complete episode groups as contiguous blocks (`ContiguousMultiGroupSampler`) rather than shuffling
   individual rows globally, keeping each group's token-mass-balanced (`P_g == N_g`) positive and negative turns
   together inside the optimizer step.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial
import gzip
import json
from pathlib import Path
import random

import datasets
from torch.utils.data import BatchSampler, DataLoader, Sampler
from transformers.trainer_utils import seed_worker

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.consensus import rank_min
from halo.runtime.ranks import get_global_world_size, is_global_main_process
import halo.trainers.grpo.offline.trainer as _halo_offline_mod
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.loop.dataloaders import resolve_data_seed
from halo.runtime.collectives import barrier


_ORIG_TOKENIZE_SPLITS = _halo_offline_mod.tokenize_offline_splits


def _passthrough_or_tokenize_splits(train_dataset, eval_dataset, *args, **kwargs):
    if train_dataset is not None and "prompt_input_ids" in train_dataset.column_names:
        return train_dataset, eval_dataset
    return _ORIG_TOKENIZE_SPLITS(train_dataset, eval_dataset, *args, **kwargs)


_halo_offline_mod.tokenize_offline_splits = _passthrough_or_tokenize_splits


class ContiguousMultiGroupSampler(Sampler):
    """Shuffles complete `group_id` blocks contiguously so balanced positive/negative turn rows stay together."""

    def __init__(self, group_ids: list[int], rank: int, world_size: int, shuffle: bool = True, seed: int = 0) -> None:
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0
        self._max_len: int | None = None
        groups_map: dict[int, list[int]] = defaultdict(list)
        for idx, gid in enumerate(group_ids):
            groups_map[int(gid)].append(idx)
        group_blocks = list(groups_map.values())
        if world_size > 1:
            group_blocks = group_blocks[rank::world_size]
        self._group_blocks = group_blocks

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def set_max_len(self, max_len: int) -> None:
        self._max_len = max_len

    def _ordered_indices(self, epoch_offset: int) -> list[int]:
        blocks = [list(b) for b in self._group_blocks]
        if self.shuffle:
            rng = random.Random(self.seed + epoch_offset)
            rng.shuffle(blocks)
        flat = [idx for b in blocks for idx in b]
        return flat[: self._max_len] if self._max_len is not None else flat

    def __iter__(self):
        return iter(self._ordered_indices(self._epoch + 1))

    def __len__(self) -> int:
        raw_len = sum(len(b) for b in self._group_blocks)
        return min(raw_len, self._max_len) if self._max_len is not None else raw_len


class SampledTurnOfflineGRPOTrainer(OfflineGRPOTrainer):
    """Halo `OfflineGRPOTrainer` using `ContiguousMultiGroupSampler` over exact sampled multi-turn token rows."""

    def _build_grouped_dataloader(self, dataset, group_ids, *, batch_size: int, shuffle: bool) -> DataLoader:
        dp_size, dp_rank = self.dp_shard_geometry()
        sampler = ContiguousMultiGroupSampler(
            group_ids=group_ids,
            rank=dp_rank,
            world_size=dp_size,
            shuffle=shuffle,
            seed=resolve_data_seed(self.args) if shuffle else 0,
        )
        if get_global_world_size() > 1:
            (min_batches,) = rank_min([len(sampler) // batch_size])
            if min_batches == 0:
                raise ValueError("ContiguousMultiGroupSampler left 0 full batches on smallest rank.")
            if min_batches * batch_size < len(sampler):
                sampler.set_max_len(min_batches * batch_size)
        dataset, params = self._loader_params(dataset, batch_size, "grouped")
        del params["batch_size"]
        params["batch_sampler"] = BatchSampler(sampler=sampler, batch_size=batch_size, drop_last=True)
        if self.args.dataloader_num_workers > 0:
            params["worker_init_fn"] = partial(seed_worker, num_workers=self.args.dataloader_num_workers, rank=dp_rank)
        return DataLoader(dataset, **params)


def load_and_expand_sampled_groups(
    dataset_paths: list[str],
    tokenizer,
    *,
    test_size: float,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    seed: int = 42,
) -> tuple[datasets.Dataset, datasets.Dataset | None]:
    """Load group-level `v19` JSONL, split by episode group, and expand into Halo's 5 tokenized columns."""
    raw_groups: list[dict] = []
    for p_str in dataset_paths:
        p = Path(p_str)
        text = (
            gzip.decompress(p.read_bytes()).decode("utf-8")
            if p.name.endswith(".gz")
            else p.read_text(encoding="utf-8")
        )
        raw_groups.extend(json.loads(line) for line in text.splitlines() if line.strip())
    if not raw_groups:
        raise ValueError(f"Empty dataset in {dataset_paths}")

    rng = random.Random(seed)
    indices = list(range(len(raw_groups)))
    rng.shuffle(indices)

    if test_size and test_size > 0 and len(indices) >= 2:
        n_eval = max(1, int(round(len(indices) * float(test_size))))
        eval_grp_idx = set(indices[:n_eval])
    else:
        eval_grp_idx = set()

    def _expand(subset_groups: list[dict]) -> datasets.Dataset:
        rows: list[dict] = []
        for local_gid, grp in enumerate(subset_groups):
            p_list = grp["prompt_input_ids_list"]
            c_list = grp["completion_input_ids_list"]
            a_list = grp["advantages_list"]
            if not (len(p_list) == len(c_list) == len(a_list)):
                raise ValueError(f"Mismatched turn list lengths in group {grp.get('episode_id')}")
            kept_triples: list[tuple[list[int], list[int], float]] = []
            for p_ids, c_ids, adv in zip(p_list, c_list, a_list, strict=True):
                # Keep exact unpadded `prompt_ids` as fed to `model.generate` and `eval_inkling2_sandbox.py`
                # so causal depthwise conv1d taps and relative-position biases align bit-for-bit at index 0.
                p_out = list(p_ids)
                c_out = list(c_ids)
                if is_bounded_length(max_prompt_length) and len(p_out) > int(max_prompt_length):
                    p_out = p_out[-int(max_prompt_length) :]
                if is_bounded_length(max_completion_length) and len(c_out) > int(max_completion_length):
                    c_out = c_out[: int(max_completion_length)]
                if p_out and c_out:
                    kept_triples.append((p_out, c_out, float(adv)))
            pos_m = sum(a * len(c) for _, c, a in kept_triples if a > 0)
            neg_m = sum((-a) * len(c) for _, c, a in kept_triples if a < 0)
            if pos_m <= 1e-6 or neg_m <= 1e-6:
                continue
            p_sc = min(1.0, neg_m / pos_m)
            n_sc = min(1.0, pos_m / neg_m)
            g_sz = len(kept_triples)
            for p_out, c_out, adv in kept_triples:
                rows.append(
                    {
                        "prompt_input_ids": p_out,
                        "completion_input_ids": c_out,
                        "group_id": int(local_gid),
                        "group_size": int(g_sz),
                        "advantage": float(adv * (p_sc if adv > 0 else n_sc)),
                    }
                )
        return datasets.Dataset.from_list(rows)

    train_groups = [raw_groups[i] for i in range(len(raw_groups)) if i not in eval_grp_idx]
    eval_groups = [raw_groups[i] for i in range(len(raw_groups)) if i in eval_grp_idx]
    train_ds = _expand(train_groups)
    eval_ds = _expand(eval_groups) if eval_groups else None
    if is_global_main_process():
        print(
            f"[v19 dataset] train_groups={len(train_groups)} ({len(train_ds)} turn rows), "
            f"eval_groups={len(eval_groups)} ({len(eval_ds) if eval_ds is not None else 0} turn rows)",
            flush=True,
        )
    return train_ds, eval_ds


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
):
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=False,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def main() -> None:
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo-multiturn-sampled",
        trainer_cls=SampledTurnOfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
    )
    log_model_info(model, tokenizer)

    ds_paths = [args.dataset] if isinstance(args.dataset, str) else list(args.dataset)
    train_dataset, eval_dataset = load_and_expand_sampled_groups(
        ds_paths,
        tokenizer,
        test_size=float(args.test_size or 0.0),
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
        seed=int(offline_grpo_config.seed),
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=None,
    )
    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = SampledTurnOfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=False),
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Multi-Turn Sampled-Token DAPO GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
