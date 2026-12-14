"""GptOss family patches: active-token fused linear cross-entropy on ``GptOssForCausalLM`` with ``output_router_logits``
and ``router_aux_loss_coef`` preserved, plus load-time CUDA warmup."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.cache_utils import Cache
from transformers.utils.generic import can_return_tuple

from halo.kernels.linear_cross_entropy import fused_liger_head_ce_sum, linear_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GPT_OSS_PATCHED_ATTR = "_halo_gpt_oss_patched"
UPSTREAM_CAUSAL_LM_FORWARD = gpt_oss_modeling.GptOssForCausalLM.forward
# Bound the temporary fp32 router plane at 32 MiB, except when a single layer already exceeds it.
_ROUTER_AUX_ELEMENTS = 8 * 1024 * 1024


def _vectorized_load_balancing_loss(
    gate_logits: tuple[torch.Tensor, ...] | None,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Vectorized Switch-Transformer router aux loss matching ``gpt_oss_modeling.load_balancing_loss_func``."""
    if gate_logits is None or not isinstance(gate_logits, tuple) or len(gate_logits) == 0:
        return 0

    compute_device = gate_logits[0].device
    histc_dtype = torch.float32 if compute_device.type in ("cpu", "mps") else torch.int32
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    flat_mask = (
        None if attention_mask is None else attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)
    )
    if flat_mask is not None:
        total_rows = flat_mask.sum() * len(gate_logits)

    def _reduce_group(group: list[torch.Tensor]) -> None:
        nonlocal tokens_per_expert_sum, router_prob_sum, total_rows
        stacked = torch.stack(group, dim=0)
        g_layers, n_rows, _ = stacked.shape
        routing_weights = F.softmax(stacked, dim=-1)
        selected_experts = torch.topk(routing_weights.detach(), top_k, dim=-1).indices
        probs_f32 = routing_weights.float()

        if flat_mask is None:
            tokens_per_expert_sum = tokens_per_expert_sum + torch.histc(
                selected_experts.reshape(-1).to(histc_dtype),
                bins=num_experts,
                min=0,
                max=num_experts,
            )
            router_prob_sum = router_prob_sum + probs_f32.sum(dim=(0, 1))
            total_rows = total_rows + (g_layers * n_rows)
        else:
            # Each (layer, top-k slot) has its own histogram. Broadcast one mask across both axes.
            counts = flat_mask.new_zeros((g_layers, top_k, num_experts))
            counts.scatter_add_(2, selected_experts.transpose(1, 2), flat_mask.expand(g_layers, top_k, n_rows))
            tokens_per_expert_sum = tokens_per_expert_sum + counts.sum(dim=(0, 1))
            router_prob_sum = router_prob_sum + (probs_f32.sum(dim=0) * flat_mask.unsqueeze(-1)).sum(dim=0)

    group: list[torch.Tensor] = []
    group_sig: tuple[torch.Size, torch.dtype] | None = None
    for layer_gate in gate_logits:
        t = layer_gate.to(compute_device)
        sig = (t.shape, t.dtype)
        if group and (sig != group_sig or (len(group) + 1) * t.numel() > _ROUTER_AUX_ELEMENTS):
            _reduce_group(group)
            group = []
        group.append(t)
        group_sig = sig
    if group:
        _reduce_group(group)

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


def fused_head_ce_sum(
    head: nn.Linear, transform: HeadTransform, hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPT-OSS uses the plain, full-vocabulary head for Liger's frozen-weight loss."""
    if transform != IDENTITY_HEAD_TRANSFORM:
        raise ValueError("GPT-OSS fused cross-entropy requires an unscaled, full-vocabulary head.")
    weight, bias = head.weight, head.bias
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    return fused_liger_head_ce_sum(hidden, weight, targets, bias)


def _trainable_head_ce_sum(
    head: nn.Linear,
    active_hidden: torch.Tensor,
    active_targets: torch.Tensor,
    *,
    return_preds: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute summed FP32 cross-entropy over active tokens via striped linear cross-entropy."""
    return linear_cross_entropy_sum(
        active_hidden,
        head.weight,
        active_targets,
        head.bias,
        ignore_index=LABEL_IGNORE_INDEX,
        return_preds=return_preds,
    )


def warm_gpt_oss_head_kernels(model: nn.Module) -> None:
    """Compile the fused head cross-entropy kernel (frozen head) or striped linear CE kernels on CUDA."""
    if not torch.cuda.is_available():
        return
    with torch.inference_mode(False), torch.enable_grad():
        for module in model.modules():
            if not isinstance(module, gpt_oss_modeling.GptOssForCausalLM):
                continue
            head = module.lm_head
            if not (
                isinstance(head, nn.Linear)
                and type(head).forward is nn.Linear.forward
                and not hasattr(head, "base_layer")
            ):
                continue
            if head.weight.device.type != "cuda":
                continue
            hidden = torch.zeros((2, head.in_features), device=head.weight.device, dtype=head.weight.dtype)
            hidden.requires_grad_(True)
            targets = torch.zeros((2,), device=head.weight.device, dtype=torch.long)
            if not head.weight.requires_grad:
                ce_sum, _ = fused_head_ce_sum(
                    head,
                    IDENTITY_HEAD_TRANSFORM,
                    hidden,
                    targets,
                    frozen_head=True,
                )
                torch.autograd.grad(ce_sum, [hidden])
            else:
                grad_targets = [hidden, head.weight]
                if head.bias is not None:
                    grad_targets.append(head.bias)
                for return_preds in (True, False):
                    ce_sum, _ = linear_cross_entropy_sum(
                        hidden,
                        head.weight,
                        targets,
                        head.bias,
                        ignore_index=LABEL_IGNORE_INDEX,
                        return_preds=return_preds,
                    )
                    torch.autograd.grad(ce_sum, grad_targets)


@can_return_tuple
@takes_legacy_cache_names
def _gpt_oss_causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    output_router_logits: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs,
) -> LigerMoeCausalLMOutputWithPast:
    """``GptOssForCausalLM.forward`` with active-token compaction + fused CE when ``skip_logits`` is active."""
    skip_logits = bool(kwargs.pop("skip_logits", False))
    return_token_accuracy = kwargs.pop("return_token_accuracy", None)
    use_token_scaling = bool(kwargs.pop("use_token_scaling", False))
    shift_labels = kwargs.pop("shift_labels", None)
    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    active_token_indices = kwargs.pop("_active_token_indices", None)

    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )

    use_fused_ce = (
        skip_logits
        and labels is not None
        and not use_token_scaling
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and isinstance(self.lm_head, nn.Linear)
        and type(self.lm_head).forward is nn.Linear.forward
        and not hasattr(self.lm_head, "base_layer")
    )

    if use_fused_ce:
        # A CUDA nonzero waits for queued work. Resolve missing indices before launching the backbone.
        targets = labels[:, 1:] if shift_labels is None else shift_labels
        flat_targets = targets.reshape(-1)
        if shift_labels is None and active_token_indices is not None:
            valid_idx = active_token_indices.to(flat_targets.device, non_blocking=flat_targets.is_cuda)
        else:
            valid_idx = torch.nonzero(flat_targets != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
        active_targets = flat_targets.index_select(0, valid_idx)

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_router_logits=output_router_logits,
        **kwargs,
    )

    logits = None
    loss = None
    token_accuracy = None

    if use_fused_ce:
        hidden_states = outputs.last_hidden_state
        if valid_idx.shape[0] == 0:
            hidden = hidden_states[:, :-1, :] if shift_labels is None else hidden_states
            loss = hidden.float().sum() * 0.0
            if self.lm_head.weight.requires_grad:
                loss = loss + self.lm_head.weight[:1, :1].float().sum() * 0.0
            if self.lm_head.bias is not None and self.lm_head.bias.requires_grad:
                loss = loss + self.lm_head.bias[:1].float().sum() * 0.0
            if return_token_accuracy:
                token_accuracy = loss.new_zeros(())
        else:
            hidden_idx = valid_idx.to(hidden_states.device, non_blocking=hidden_states.is_cuda)
            if shift_labels is None and hidden_states.size(0) > 1:
                # Shifted labels omit one position per row. Skip it without copying the whole hidden plane.
                hidden_idx = hidden_idx + hidden_idx // (hidden_states.size(1) - 1)
            active_hidden = hidden_states.flatten(0, 1).index_select(0, hidden_idx)
            active_targets = active_targets.to(hidden_states.device, non_blocking=hidden_states.is_cuda)
            frozen_head = not self.lm_head.weight.requires_grad
            if active_hidden.is_cuda:
                if frozen_head:
                    ce_sum, predicted_tokens = fused_head_ce_sum(
                        self.lm_head,
                        IDENTITY_HEAD_TRANSFORM,
                        active_hidden,
                        active_targets,
                        frozen_head=True,
                    )
                else:
                    ce_sum, predicted_tokens = _trainable_head_ce_sum(
                        self.lm_head,
                        active_hidden,
                        active_targets,
                        return_preds=bool(return_token_accuracy),
                    )
                if return_token_accuracy and predicted_tokens is not None:
                    token_accuracy = (predicted_tokens == active_targets).float().mean()
            else:
                chunk_rows = logit_chunk_rows(self.lm_head.out_features)
                ce_sum = chunked_token_sum(
                    lambda h, t: cross_entropy_sum(self.lm_head(h), t),
                    active_hidden,
                    active_targets,
                    chunk_rows,
                )
                if return_token_accuracy:
                    with torch.no_grad():
                        correct = active_hidden.new_zeros((), dtype=torch.long)
                        for h_chunk, t_chunk in zip(
                            active_hidden.split(chunk_rows), active_targets.split(chunk_rows), strict=True
                        ):
                            correct = correct + (self.lm_head(h_chunk).argmax(dim=-1) == t_chunk).sum()
                        token_accuracy = correct.float() / active_targets.numel()

            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(device=ce_sum.device, dtype=ce_sum.dtype)
                    if torch.is_tensor(num_items_in_batch)
                    else num_items_in_batch
                )
            else:
                denom = active_targets.numel()
            loss = ce_sum / denom
    else:
        hidden_states = gpt_oss_modeling.slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        if labels is not None or shift_labels is not None:
            loss_kwargs = dict(kwargs)
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            if shift_labels is not None:
                loss_kwargs["shift_labels"] = shift_labels
            loss = self.loss_function(logits, labels, self.vocab_size, **loss_kwargs)
            if return_token_accuracy:
                with torch.no_grad():
                    shift_t = (shift_labels if shift_labels is not None else labels[:, 1:]).to(logits.device)
                    shift_p = logits if shift_labels is not None else logits[:, :-1, :]
                    mask = shift_t != LABEL_IGNORE_INDEX
                    valid_count = mask.sum()
                    token_accuracy = (
                        ((shift_p.argmax(dim=-1) == shift_t) & mask).sum().float() / valid_count
                        if valid_count > 0
                        else logits.new_zeros((), dtype=torch.float32)
                    )

    aux_loss = None
    if output_router_logits:
        aux_loss = _vectorized_load_balancing_loss(
            outputs.router_logits,
            self.num_experts,
            self.num_experts_per_tok,
            attention_mask,
        )
        if loss is not None and isinstance(aux_loss, torch.Tensor):
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

    return LigerMoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        token_accuracy=token_accuracy,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )


setattr(_gpt_oss_causal_lm_forward, _GPT_OSS_PATCHED_ATTR, True)


def apply_gpt_oss_patches() -> None:
    """Install active-token fused CE on ``GptOssForCausalLM`` and register its CUDA warmup. Idempotent."""
    register_kernel_warmup(warm_gpt_oss_head_kernels)
    causal_lm_cls = gpt_oss_modeling.GptOssForCausalLM
    if getattr(causal_lm_cls.forward, _GPT_OSS_PATCHED_ATTR, False):
        return
    if causal_lm_cls.forward is UPSTREAM_CAUSAL_LM_FORWARD:
        verify_upstream_parameters(
            causal_lm_cls.forward,
            (
                "self",
                "input_ids",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "labels",
                "use_cache",
                "output_router_logits",
                "logits_to_keep",
                "kwargs",
            ),
            "apply_gpt_oss_patches",
        )
    causal_lm_cls._supports_skip_logits = True
    causal_lm_cls._supports_active_token_indices = True
    patch_layer_forward(causal_lm_cls, _gpt_oss_causal_lm_forward)
    if is_global_main_process():
        logger.info("Patched GptOssForCausalLM.forward with active-token fused cross-entropy")
