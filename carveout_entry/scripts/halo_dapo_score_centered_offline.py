#!/usr/bin/env python3
"""Halo 1.3.0 Score-Centered DAPO Offline GRPO Trainer Entrypoint (`arXiv:2609.20807`).

Subclasses Halo's `OfflineGRPOTrainer` using Halo's own primitives (`centered_logps`,
`ScoreCenteringMetrics`, `CompletionTerm`, `_scoring_with_candidates`, `clamp_ref_logps`,
`offline_loss`, and `WorldMetrics`) so rollouts sampled at `temperature = 1.0, top_p = 1.0`
from the frozen rollout/reference policy `q` train with:
1. Truncated-Importance-Sampled Score Centering (`weights="tis"`, `top_k=32`, `tis_clip=3.0`)
   from `halo.trainers.grpo.objective.score_centering.centered_logps`.
2. Step-wide `loss_type="dapo"` token normalization (`halo.trainers.grpo.objective.offline_loss`).
3. Live per-step KL & log-prob telemetry (`{positive,negative}/{kl,logps,ref_logps,pg_objective}_mean`)
   PLUS `score_centering/{active_frac,sampler_head_mass_mean,head_mass_mean,tail_ratio_mean,weight_mean,correction_mean}`
   flushed directly into `trainer_state.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import math

import torch
import torch.nn.functional as F

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.configs.grpo import ScoreCenteringWeights
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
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
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.trainers.grpo.logprob_scoring import CompletionTerm
from halo.trainers.grpo.objective.logratio import SAMPLER_CERTAIN_LOGPROB, clamp_ref_logps
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
)
from halo.trainers.grpo.objective.score_centering import centered_logps
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


@dataclass
class ScoreCenteredOfflineScriptArguments(OfflineGRPOScriptArguments):
    score_centering_top_k: int = field(
        default=32,
        metadata={"help": "Top-K sampler candidates per completion token for Halo score centering (0 disables)."},
    )
    score_centering_weights: ScoreCenteringWeights = field(
        default="tis",
        metadata={"help": "Score-centering importance weight mode ('tis', 'mis', or 'none')."},
    )
    score_centering_tis_clip: float = field(
        default=3.0,
        metadata={"help": "Upper clip c for truncated importance sampling in centered_logps."},
    )
    score_centering_mis_low: float = field(default=0.5)
    score_centering_mis_high: float = field(default=2.0)


class ScoreCenteredOfflineGRPOTrainer(OfflineGRPOTrainer):
    """Halo `OfflineGRPOTrainer` with `halo.trainers.grpo.objective.score_centering.centered_logps`."""

    def __init__(
        self,
        *args,
        score_centering_top_k: int = 32,
        score_centering_weights: ScoreCenteringWeights = "tis",
        score_centering_tis_clip: float = 3.0,
        score_centering_mis_low: float = 0.5,
        score_centering_mis_high: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.score_centering_top_k = int(score_centering_top_k)
        self.score_centering_weights: ScoreCenteringWeights = score_centering_weights
        self.score_centering_tis_clip = float(score_centering_tis_clip)
        self.score_centering_mis_low = float(score_centering_mis_low)
        self.score_centering_mis_high = float(score_centering_mis_high)
        if self.score_centering_top_k > 0 and not self._use_chunked_grpo_logprobs:
            raise ValueError("ScoreCenteredOfflineGRPOTrainer requires use_chunked_grpo_logprobs=True")

    def _score_sampler_reference_and_topk(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        completion_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 1 no-grad pass on the frozen rollout/reference policy `q` to get `(q_y, topk_ids, topk_logps)`."""
        bsz = input_ids.size(0)
        k = self.score_centering_top_k
        total_slots = bsz * logits_to_keep
        topk_ids_flat = torch.full((total_slots, k), -1, dtype=torch.int32, device=input_ids.device)
        topk_logps_flat = torch.full((total_slots, k), -math.inf, dtype=torch.float32, device=input_ids.device)
        inv_temp = 1.0 / float(self.temperature)

        def _capture_topk(head, student_inputs, flat_positions: torch.Tensor) -> torch.Tensor:
            n_pos = flat_positions.numel()
            first_col = torch.empty(n_pos, dtype=torch.float32, device=flat_positions.device)
            chunk = 256
            for s in range(0, n_pos, chunk):
                e = min(n_pos, s + chunk)
                sub_in = [x[s:e] for x in student_inputs]
                logits = head.project(*sub_in).float() * inv_temp
                log_q = F.log_softmax(logits, dim=-1)
                tk_lp, tk_id = torch.topk(log_q, k=min(k, log_q.size(-1)), dim=-1)
                pos_slice = flat_positions[s:e]
                topk_ids_flat[pos_slice, : tk_id.size(-1)] = tk_id.to(torch.int32)
                topk_logps_flat[pos_slice, : tk_lp.size(-1)] = tk_lp
                first_col[s:e] = tk_lp[:, 0]
            return first_col

        term = CompletionTerm(mask=completion_mask.bool(), score=_capture_topk)
        with torch.no_grad(), self._reference_policy() as reference, self._scoring_with_completion_term(term):
            ref_logps = self._get_per_token_logps(reference, input_ids, attention_mask, logits_to_keep)
        return (
            ref_logps,
            topk_ids_flat.view(bsz, logits_to_keep, k),
            topk_logps_flat.view(bsz, logits_to_keep, k),
        )

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        if self.parallelism_config.is_cp_mode or self.score_centering_top_k <= 0 or not model.training:
            return super()._compute_loss_inner(model, inputs, normalizer)

        input_ids, attention_mask, logits_to_keep = self._joined_rows(inputs)
        completion_mask = inputs["completion_attention_mask"]
        advantages = inputs["advantage"]

        if self._precompute_reference and REF_PER_TOKEN_LOGPS_COLUMN in inputs:
            raise ValueError("ScoreCenteredOfflineGRPOTrainer requires live PEFT reference scoring (use_peft: true)")

        ref_logps, topk_ids, topk_logps = self._score_sampler_reference_and_topk(
            input_ids, attention_mask, logits_to_keep, completion_mask
        )

        with self._scoring_with_candidates(topk_ids):
            scored = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        lp_y = scored[..., 0]
        lp_head = scored[..., 1:]
        loss_mask_bool = completion_mask.bool()
        head_mask = topk_ids >= 0
        active = (
            loss_mask_bool
            & torch.isfinite(ref_logps)
            & (ref_logps < SAMPLER_CERTAIN_LOGPROB)
            & head_mask.any(-1)
        )

        centered_flat, sc_metrics = centered_logps(
            lp_y.reshape(-1),
            lp_head.reshape(-1, self.score_centering_top_k),
            ref_logps.reshape(-1).to(lp_y.dtype),
            topk_logps.reshape(-1, self.score_centering_top_k).to(lp_y.dtype),
            head_mask.reshape(-1, self.score_centering_top_k),
            active.reshape(-1),
            weights=self.score_centering_weights,
            tis_clip=self.score_centering_tis_clip,
            mis_low=self.score_centering_mis_low,
            mis_high=self.score_centering_mis_high,
        )
        centered = centered_flat.view_as(lp_y)
        surrogate = lp_y.detach() + (centered - centered.detach())

        min_lp = self._live_min_log_prob
        clamped_surrogate = clamp_negative_advantage_logps(surrogate, advantages, min_lp)
        clamped_lp_y = clamp_negative_advantage_logps(lp_y, advantages, min_lp)

        pg_weights = (
            torch.exp(clamped_surrogate)
            if self.args.policy_gradient_formulation == "prob_weighted"
            else clamped_surrogate
        )
        pg_loss = -(pg_weights * advantages.unsqueeze(1))
        sample_values = {
            "logps": clamped_lp_y,
            "logps_unclamped": lp_y,
            "pg_objective": -pg_loss,
        }

        if self.beta != 0.0:
            ref_clamped = clamp_negative_advantage_logps(ref_logps, advantages, min_lp)
            ref_c, _ = clamp_ref_logps(ref_clamped, clamped_lp_y.detach())
            per_token_kl = torch.exp(ref_c - clamped_lp_y) - (ref_c - clamped_lp_y) - 1
            per_token_loss = pg_loss + self.beta * per_token_kl
            sample_values |= {
                "kl": per_token_kl,
                "ref_logps": ref_c,
                "ref_logps_unclamped": ref_logps,
            }
        else:
            per_token_loss = pg_loss

        loss = offline_loss(
            per_token_loss,
            completion_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )

        self._record_sign_metrics(sample_values, advantages, completion_mask)

        # Record Halo score-centering diagnostics onto train WorldMetrics so `log()` flushes them every step:
        world = self._sign_metrics["train"]
        active_flat = active.reshape(-1)
        count = active_flat.sum()
        world.fraction("score_centering/active_frac", count, loss_mask_bool.sum())
        world.fraction("score_centering/weight_zero_frac", (active_flat & (sc_metrics.weight == 0)).sum(), count)
        for name, val in sc_metrics.as_log_dict().items():
            world.fraction(
                f"score_centering/{name}_mean",
                torch.where(active_flat, val.double(), 0.0).sum(),
                count,
            )
        return loss


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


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
        ScoreCenteredOfflineScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo-score-centered",
        trainer_cls=ScoreCenteredOfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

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

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    ds_processed = coordinated_map(
        ds,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        **map_kwargs,
    )
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]
    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )
    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = ScoreCenteredOfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        score_centering_top_k=args.score_centering_top_k,
        score_centering_weights=args.score_centering_weights,
        score_centering_tis_clip=args.score_centering_tis_clip,
        score_centering_mis_low=args.score_centering_mis_low,
        score_centering_mis_high=args.score_centering_mis_high,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Score-Centered DAPO Offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
