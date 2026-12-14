"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import contextlib
import contextvars
import functools
import inspect
import logging
import math
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim
from halo.env import (
    nemotron_auto_checkpoint_relax_enabled,
    nemotron_fused_rms_norm_enabled,
    nemotron_scan_kernel_enabled,
)
from halo.hardware import current_device
from halo.kernels.causal_conv1d_frozen import (
    frozen_causal_conv1d_silu_btd,
    warm_frozen_causal_conv1d_kernels,
)
from halo.kernels.fused_add_rms_norm import fused_add_rms_norm, warm_add_rms_norm_kernels
from halo.kernels.gated_rms_norm import (
    gated_group_rms_norm,
    supports_fused_gated_group_rms_norm,
    warm_gated_rms_norm_kernels,
)
from halo.kernels.grouped_mm import warm_sm90_grouped_mm_kernels
from halo.kernels.head_logprobs import warm_frozen_head_logprobs_kernels
from halo.kernels.mamba_chunk_scan import MAX_SCAN_AUX_BYTES, mamba_grouped_chunk_scan, warm_mamba_chunk_scan_kernels
from halo.kernels.sigmoid_routing import supports_sigmoid_routing, warm_sigmoid_routing
from halo.kernels.squared_relu import is_squared_relu_activation, squared_relu, warm_squared_relu_kernels
from halo.kernels.varlen_flash_attention import (
    supports_hopper_fa3_varlen,
    supports_varlen_flash_attention,
    varlen_flash_attention,
)
from halo.log import warn_once
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import (
    resolve_cache_name,
    takes_legacy_cache_names,
    verify_upstream_parameters,
)
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
_VARLEN_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_skip_nemotron_masks: contextvars.ContextVar[bool] = contextvars.ContextVar("_skip_nemotron_masks", default=False)
_nemotron_mask_vetted: contextvars.ContextVar[bool] = contextvars.ContextVar("_nemotron_mask_vetted", default=False)
_relax_backbone: contextvars.ContextVar[nn.Module | None] = contextvars.ContextVar("_relax_backbone", default=None)
_checkpoint_warnings: set[str] = set()
_CHECKPOINT_RESERVE_BYTES = 18 * (1024**3)
_CHECKPOINT_SAFETY_FACTOR = 1.6
_LAYER_RELAX_PRIORITY = {
    "linear_attention": 0,
    "mamba": 0,
    "moe": 1,
    "mlp": 2,
    "full_attention": 3,
    "attention": 3,
}
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_APPLY_MASK_TO_PADDING_STATES = nemotron_modeling.apply_mask_to_padding_states
UPSTREAM_RMS_NORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_RMS_NORM_CLASS = nemotron_modeling.NemotronHRMSNorm
UPSTREAM_RMS_NORM_FORWARD = nemotron_modeling.NemotronHRMSNorm.forward
UPSTREAM_MLP_FORWARD = nemotron_modeling.NemotronHMLP.forward
_LINEAR_FORWARD = nn.Linear.forward
_LORA_FORWARD = LoraLinear.forward
_IDENTITY_FORWARD = nn.Identity.forward
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_ATTENTION_FORWARD = nemotron_modeling.NemotronHAttention.forward
UPSTREAM_MODEL_FORWARD = nemotron_modeling.NemotronHModel.forward
UPSTREAM_BLOCK_FORWARD = nemotron_modeling.NemotronHBlock.forward
UNWRAPPED_BLOCK_FORWARD = inspect.unwrap(UPSTREAM_BLOCK_FORWARD)
UPSTREAM_CREATE_CAUSAL_MASK = nemotron_modeling.create_causal_mask
UPSTREAM_CREATE_RECURRENT_MASK = nemotron_modeling.create_recurrent_attention_mask
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
_MODEL_CACHE_PARAM = resolve_cache_name(UPSTREAM_MODEL_FORWARD)
_ATTN_CACHE_PARAM = resolve_cache_name(UPSTREAM_ATTENTION_FORWARD)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan_eager(
    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _grouped_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    *,
    return_final_states: bool = True,
):
    """Per-group chunk scan on the IEEE-754 fp32 Triton kernels on CUDA, or the eager fp32 body on CPU or with the
    kernel switch off."""
    if hidden_states.is_cuda and nemotron_scan_kernel_enabled():
        return mamba_grouped_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            return_final_states=return_final_states,
        )
    return _grouped_chunk_scan_eager(
        hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
    )


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(
            hidden_batch, dt_batch, A, b_batch, c_batch, return_final_states=False, **scan_arguments
        )
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16. On CUDA with the Triton
    kernel enabled, ``seq_idx`` runs natively inside the chunk scan with zero host sync or document splitting."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        if seq_idx is not None and hidden_states.is_cuda and nemotron_scan_kernel_enabled():
            if initial_states is not None or return_final_states:
                layout = _row_layout(seq_idx)
                if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                    raise ValueError(
                        "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                        "training rows, which take none."
                    )
            output, final_state = mamba_grouped_chunk_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D,
                dt_bias,
                initial_states,
                dt_softplus,
                dt_limit,
                seq_idx=seq_idx,
                return_final_states=bool(return_final_states),
            )
            return (output, final_state) if return_final_states else output
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            initial_states=initial_states,
            return_final_states=bool(return_final_states),
            **scan_arguments,
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


@functools.wraps(nemotron_modeling.apply_mask_to_padding_states)
def _apply_mask_to_padding_states(hidden_states, attention_mask):
    """Use the backbone's broadcast mask or prepare a standalone mixer's 2-D mask."""
    if attention_mask is None:
        return hidden_states
    if attention_mask.ndim == 2:
        if hidden_states.is_cuda and attention_mask.dtype != hidden_states.dtype:
            attention_mask = attention_mask.to(hidden_states.dtype)
        attention_mask = attention_mask.unsqueeze(-1)
    if attention_mask.dtype == hidden_states.dtype:
        return hidden_states * attention_mask
    return (hidden_states * attention_mask).to(hidden_states.dtype)


def _patch_gated_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if (
            hidden_states.is_cuda
            and nemotron_scan_kernel_enabled()
            and supports_fused_gated_group_rms_norm(hidden_states.shape[-1], self.group_size)
        ):
            with torch.autocast(hidden_states.device.type, enabled=False):
                return gated_group_rms_norm(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)
        return original_forward(self, hidden_states, gate=gate)

    patch_layer_forward(norm_cls, forward)


def _has_call_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or module._compiled_call_impl is not None
        or "_hf_hook" in module.__dict__
    )


def _plain_call(module: nn.Module) -> bool:
    return (
        "forward" not in module.__dict__
        and "_call_impl" not in module.__dict__
        and not _has_call_hooks(module)
        and not nn.modules.module._has_any_global_hook()
    )


def _plain_linear(module: nn.Module) -> bool:
    return type(module) is nn.Linear and type(module).forward is _LINEAR_FORWARD and _plain_call(module)


def nemotron_projection(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Keep wrapped, compiled and hooked projections on the module call path."""
    if _plain_linear(proj):
        return F.linear(x, proj.weight, proj.bias)
    if type(proj) is nn.Identity and type(proj).forward is _IDENTITY_FORWARD and _plain_call(proj):
        return x
    return proj(x)


def nemotron_shared_expert(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if type(mlp) is nemotron_modeling.NemotronHMLP and _plain_call(mlp):
        return mlp.forward(x)
    return mlp(x)


def _patch_nemotron_mlp() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        if (
            x.is_cuda
            and nemotron_scan_kernel_enabled()
            and (not isinstance(self.act_fn, nn.Module) or _plain_call(self.act_fn))
        ):
            uses_relu2 = getattr(self, "_halo_squared_relu", None)
            if uses_relu2 is None:
                uses_relu2 = is_squared_relu_activation(self.act_fn)
                self._halo_squared_relu = uses_relu2
            if uses_relu2:
                up, down = self.up_proj, self.down_proj
                # Keep both GEMMs and the Triton activation in token space. A hooked projection sees the
                # original rank, and the activation reads its input dtype directly under autocast.
                if x.ndim == 3 and x.is_contiguous() and _plain_linear(up) and _plain_linear(down):
                    pre = F.linear(x.flatten(0, 1), up.weight, up.bias)
                    return F.linear(squared_relu(pre), down.weight, down.bias).view(*x.shape[:2], down.out_features)
                return nemotron_projection(down, squared_relu(nemotron_projection(up, x)))
        return original_forward(self, x)

    patch_layer_forward(mlp_cls, forward)


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward
    unwrapped_forward = inspect.unwrap(original_forward)

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)
        self._halo_cached_A: tuple[tuple[int, int, torch.device], torch.Tensor] | None = None

    def _fast_cuda_no_cache_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        hidden_states = _apply_mask_to_padding_states(hidden_states, attention_mask)
        projected_states = _fast_linear_or_lora(self.in_proj, hidden_states)

        a_log = self.A_log
        if not a_log.requires_grad and not a_log.is_inference():
            key = (a_log.data_ptr(), a_log._version, a_log.device)
            cached = getattr(self, "_halo_cached_A", None)
            if cached is not None and cached[0] == key:
                A = cached[1]
            else:
                A = -torch.exp(a_log.detach().float())
                self._halo_cached_A = (key, A)
        else:
            A = -torch.exp(a_log.float())

        gate, hidden_states_B_C, dt = projected_states.split(
            [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
        )
        conv_fn = nemotron_modeling.causal_conv1d_fn
        conv_w = self.conv1d.weight.squeeze(1)
        conv_b = self.conv1d.bias
        if (
            torch.is_grad_enabled()
            and hidden_states_B_C.requires_grad
            and not self.conv1d.weight.requires_grad
            and (conv_b is None or not conv_b.requires_grad)
            and self.conv_kernel_size == 4
            and self.activation in ("silu", "swish")
        ):
            hidden_states_B_C = frozen_causal_conv1d_silu_btd(
                hidden_states_B_C, conv_w, conv_b, kwargs.get("seq_idx"), conv_fn
            )
        else:
            hidden_states_B_C = conv_fn(
                hidden_states_B_C.transpose(1, 2),
                conv_w,
                conv_b,
                activation=self.activation,
                **kwargs,
            ).transpose(1, 2)

        hidden_states_B_C = _apply_mask_to_padding_states(hidden_states_B_C, attention_mask)
        norm_mod = self.norm
        direct_norm = (
            type(norm_mod) is nemotron_modeling.NemotronHRMSNormGated
            and _plain_call(norm_mod)
            and supports_fused_gated_group_rms_norm(self.intermediate_size, norm_mod.group_size)
        )
        with torch.autocast("cuda", enabled=False):
            scan, _ = mamba_grouped_chunk_scan(
                hidden_states_B_C,
                dt,
                A,
                None,
                None,
                self.chunk_size,
                self.D,
                self.dt_bias,
                initial_states=None,
                dt_softplus=True,
                dt_limit=self.time_step_limit,
                seq_idx=kwargs.get("seq_idx"),
                return_final_states=False,
                conv_layout=(self.n_groups, self.ssm_state_size),
            )
            scan_output = scan.view(batch_size, seq_len, self.intermediate_size)
            if direct_norm:
                normed = gated_group_rms_norm(
                    scan_output,
                    gate,
                    norm_mod.weight,
                    norm_mod.group_size,
                    norm_mod.variance_epsilon,
                    out_dtype=dtype,
                )
        if not direct_norm:
            normed = norm_mod(scan_output, gate).to(dtype)
        return _fast_linear_or_lora(self.out_proj, normed)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        # Strip varlen attention markers before forwarding **kwargs to Hub causal_conv1d_fn.
        for key in _VARLEN_KEYS:
            kwargs.pop(key, None)
        no_hook = getattr(self.conv1d, "_hf_hook", None) is None and "cache_params" not in kwargs
        if no_hook and args and len(args) <= 3:
            hs = args[0]
            cache_arg = args[1] if len(args) >= 2 else kwargs.get("cache")
            mask_arg = args[2] if len(args) >= 3 else kwargs.get("attention_mask")
            if (
                cache_arg is None
                and isinstance(hs, torch.Tensor)
                and hs.is_cuda
                and nemotron_scan_kernel_enabled()
                and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
                and nemotron_modeling.mamba2_split_conv1d_scan_combined is _no_fused_scan
                and nemotron_modeling.causal_conv1d_fn is not None
            ):
                rem_kwargs = {k: v for k, v in kwargs.items() if k not in ("cache", "attention_mask")}
                return _fast_cuda_no_cache_forward(self, hs, mask_arg, rem_kwargs)
        # Bypass upstream @force_accelerate_hooks("conv1d") + @deprecate_kwarg overhead when unused.
        if no_hook:
            return unwrapped_forward(self, *args, **kwargs)
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _has_varlen_kwargs(kwargs: dict) -> bool:
    return all(kwargs.get(key) is not None for key in _VARLEN_KEYS)


def _nemotron_head_dim(config) -> int:
    head_dim = getattr(config, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    num_heads = getattr(config, "num_attention_heads", None)
    return int(config.hidden_size) // int(num_heads) if num_heads else 0


def _wrap_nemotron_mask_fn(original_fn):
    @functools.wraps(original_fn)
    def wrapped(*args, **kwargs):
        if _skip_nemotron_masks.get():
            return None
        return original_fn(*args, **kwargs)

    return wrapped


def _effective_varlen_dtype(tensor: torch.Tensor | None) -> torch.dtype | None:
    if tensor is None:
        return None
    if tensor.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _supports_nemotron_varlen_attn(
    config,
    *,
    training: bool,
    attention_dropout: float,
    is_cuda: bool,
    dtype: torch.dtype | None,
    head_dim: int,
    attention_mask,
    cache,
) -> bool:
    dropout = 0.0 if not training else float(attention_dropout or 0.0)
    return (
        attention_mask is None
        and cache is None
        and dropout == 0.0
        and getattr(config, "_attn_implementation", None) == "sdpa"
        and is_cuda
        and dtype is not None
        and supports_varlen_flash_attention(dtype, head_dim)
    )


def _is_binary_lora_scale(scale: float) -> bool:
    """Scaling a bf16 value up by a power of two preserves its significand."""
    return scale >= 1 and math.frexp(scale)[0] == 0.5


def _frozen_lora_projection(x, weight, a, b, scale):
    # Use the same flat GEMMs during checkpoint forward and recomputation, even on strided rows.
    rows = x.reshape(-1, x.shape[-1])
    base = F.linear(rows, weight)
    hidden = F.linear(rows, a)
    delta = F.linear(hidden, b)
    # addmm would lose the bf16 rounding of the adapter product before the residual add.
    binary_scale = _is_binary_lora_scale(scale)
    if binary_scale:
        base.add_(delta, alpha=scale)
    else:
        base.add_(delta.mul_(scale))
    return base.view(*x.shape[:-1], weight.shape[0]), hidden, binary_scale


class _FrozenBaseLoRA(torch.autograd.Function):
    """One autograd node for a frozen projection and two trainable, biasless adapter matrices."""

    @staticmethod
    def forward(ctx, x, weight, a, b, scale):
        out, hidden, ctx.binary_scale = _frozen_lora_projection(x, weight, a, b, scale)
        ctx.save_for_backward(x, weight if ctx.needs_input_grad[0] else None, a, b, hidden)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight, a, b, hidden = ctx.saved_tensors
        rows = x.reshape(-1, x.shape[-1])
        if torch.is_grad_enabled():
            # An intermediate saved from Function.forward has no graph for a higher derivative.
            hidden = F.linear(rows, a)
        grad = dy.reshape(-1, dy.shape[-1])
        scale = ctx.scale
        if ctx.binary_scale and scale != 1.0 and grad.is_contiguous() and not torch.is_grad_enabled():
            # A binary shift commutes with the contraction in the normal range. Keep both
            # matmuls at unit alpha and scale two rank-width tensors in one CUDA launch.
            dh, scaled_hidden = torch._foreach_mul((grad @ b, hidden), scale)
            db = grad.t() @ scaled_hidden
        else:
            if scale == 1.0:
                # Preserve the dense layout a pointwise multiply gives a sliced or broadcast dy.
                scaled = grad if grad.is_contiguous() or grad.t().is_contiguous() else grad.clone()
            else:
                scaled = grad * scale
            dh = scaled @ b
            db = scaled.t() @ hidden
        da = dh.t() @ rows
        dx = None
        if weight is not None:
            dx = (grad @ weight).add_(dh @ a).view_as(x)
        return dx, None, da, db, None


def _fast_linear_or_lora(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Inline vanilla, single-adapter PEFT projections only while every call is unhooked."""
    if type(proj) is nn.Linear:
        return nemotron_projection(proj, x)
    if (
        type(proj) is not LoraLinear
        or type(proj).forward is not _LORA_FORWARD
        or not _plain_call(proj)
        or proj.merged
        or proj.disable_adapters
        or proj.fan_in_fan_out
        or len(proj.active_adapters) != 1
    ):
        return proj(x)
    adapter = proj.active_adapters[0]
    if adapter not in proj.lora_A or adapter in proj.lora_variant:
        return proj(x)
    dropout = proj.lora_dropout[adapter]
    base, lora_a, lora_b = proj.base_layer, proj.lora_A[adapter], proj.lora_B[adapter]
    if (
        type(dropout) is not nn.Identity
        or type(dropout).forward is not _IDENTITY_FORWARD
        or not _plain_call(dropout)
        or not _plain_linear(base)
        or not _plain_linear(lora_a)
        or not _plain_linear(lora_b)
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return proj(x)

    weight, a, b = base.weight, lora_a.weight, lora_b.weight
    scale = proj.scaling[adapter]
    if (
        x.is_cuda
        and x.ndim >= 2
        and type(x) is torch.Tensor
        and type(weight) is type(a) is type(b) is nn.Parameter
        and base.bias is None
        and not weight.requires_grad
        and a.requires_grad
        and b.requires_grad
        and x.dtype == weight.dtype == a.dtype == b.dtype == torch.bfloat16
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == x.dtype)
        and isinstance(scale, (int, float))
    ):
        if not torch.is_grad_enabled():
            return _frozen_lora_projection(x, weight, a, b, scale)[0]
        return _FrozenBaseLoRA.apply(x, weight, a, b, scale)

    result = F.linear(x, weight, base.bias)
    # Autocast would immediately round an fp32 copy back to the input dtype.
    xa = x
    if (
        x.dtype != a.dtype
        and proj.cast_input_dtype_enabled
        and not (
            a.dtype == torch.float32
            and torch.is_autocast_enabled(x.device.type)
            and x.dtype == torch.get_autocast_dtype(x.device.type)
        )
    ):
        xa = x.to(a.dtype)
    delta = F.linear(F.linear(xa, a), b)
    if (
        delta.dtype == result.dtype == torch.bfloat16
        and isinstance(scale, (int, float))
        and _is_binary_lora_scale(scale)
    ):
        return torch.add(result, delta, alpha=scale)
    out = result + delta * scale
    return out if out.dtype == result.dtype else out.to(result.dtype)


def _can_inline_nemotron_block(block: nn.Module) -> bool:
    return (
        type(block) is nemotron_modeling.NemotronHBlock
        and type(block).forward is UPSTREAM_BLOCK_FORWARD
        and "forward" not in block.__dict__
        and not block.gradient_checkpointing
        and getattr(block.mixer, "ep_size", 1) == 1
        and getattr(block.mixer, "expert_tp_size", 1) == 1
        and not _has_call_hooks(block)
    )


def _run_nemotron_block(
    block: nn.Module,
    hidden_states: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor:
    if _can_inline_nemotron_block(block) and not nn.modules.module._has_any_global_hook():
        return UNWRAPPED_BLOCK_FORWARD(
            block,
            hidden_states,
            cache=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **kwargs,
        )
    return block(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=None,
        use_cache=False,
        **kwargs,
    )


@functools.wraps(UPSTREAM_RMS_NORM_FORWARD)
def _nemotron_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """T5-style RMSNorm matching ``NemotronHRMSNorm`` via ``torch.nn.functional.rms_norm`` on CUDA when not Liger."""
    if not (hidden_states.is_cuda and nemotron_fused_rms_norm_enabled()):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    shape = (hidden_states.shape[-1],)
    if self.weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, self.weight.float(), self.variance_epsilon).type_as(
            hidden_states
        )
    return F.rms_norm(hidden_states, shape, self.weight, self.variance_epsilon)


def _is_plain_nemotron_norm(norm: nn.Module) -> bool:
    if type(norm) not in (UPSTREAM_RMS_NORM_CLASS, nemotron_modeling.NemotronHRMSNorm) or _has_call_hooks(norm):
        return False
    if type(norm.weight) not in (nn.Parameter, torch.Tensor) or norm.weight.dtype not in (
        torch.float32,
        torch.bfloat16,
    ):
        return False
    # Halo can install the same native norm on the class or bind it to an already loaded instance.
    forward = type(norm).forward
    if "forward" in norm.__dict__:
        bound = norm.forward
        if type(bound) is not functools.partial or bound.args != (norm,) or bound.keywords:
            return False
        forward = bound.func
    if forward is _nemotron_rms_norm_forward:
        return True
    return (
        getattr(forward, "_halo_native_rms_norm", None) is forward
        and getattr(norm, "native_rms_casting_mode", None) == "gemma"
        and getattr(norm, "with_scale", True)
    )


def _can_fuse_nemotron_backbone(self, hidden_states: torch.Tensor) -> bool:
    return (
        hidden_states.is_cuda
        and type(hidden_states) is torch.Tensor
        and hidden_states.dtype in (torch.float32, torch.bfloat16)
        and nemotron_fused_rms_norm_enabled()
        and not nn.modules.module._has_any_global_hook()
        and bool(self.layers)
        and _is_plain_nemotron_norm(self.norm_f)
        and all(_can_inline_nemotron_block(block) and _is_plain_nemotron_norm(block.norm) for block in self.layers)
    )


def _run_fused_nemotron_layers(self, hidden_states, start, masks, position_ids, kwargs):
    """Carry the pending mixer output into the next pre-norm. Only the first norm has no add."""
    mamba_mask = masks.get("linear_attention")
    if mamba_mask is not None and mamba_mask.ndim == 2 and not mamba_mask.requires_grad:
        mamba_mask = mamba_mask.to(_effective_varlen_dtype(hidden_states)).unsqueeze(-1)
    mixer_out = None
    for index in range(start, len(self.layers)):
        block = self.layers[index]
        norm = block.norm
        if mixer_out is None:
            x = norm(hidden_states.to(norm.weight.dtype))
        else:
            hidden_states, x = fused_add_rms_norm(hidden_states, mixer_out, norm.weight, norm.variance_epsilon)
        mixer = block.mixer
        if block.block_type == "linear_attention":
            mask = mamba_mask
            if mask is not None and (
                type(mixer) is not nemotron_modeling.NemotronHMamba2Mixer
                or "forward" in mixer.__dict__
                or _has_call_hooks(mixer)
                or mask.dtype != x.dtype
            ):
                mask = masks.get("linear_attention")
            mixer_out = mixer(x, cache=None, attention_mask=mask, **kwargs)
        elif block.block_type == "full_attention":
            mixer_out, _ = mixer(
                hidden_states=x,
                cache=None,
                attention_mask=masks.get("full_attention"),
                position_ids=position_ids,
                use_cache=False,
                **kwargs,
            )
        else:
            mixer_out = mixer(x)
    norm = self.norm_f
    return fused_add_rms_norm(hidden_states, mixer_out, norm.weight, norm.variance_epsilon, cast_input=False)[1]


def _can_fast_backbone_loop(self, cache, use_cache, kwargs: dict) -> bool:
    return (
        cache is None
        and not use_cache
        and "past_key_values" not in kwargs
        and not kwargs.get("output_hidden_states")
        and not kwargs.get("output_attentions")
        and not kwargs.get("output_router_logits")
        and kwargs.get("return_dict", True) is not False
        and getattr(self.config, "use_return_dict", True) is not False
    )


def _fast_nemotron_backbone_forward(
    self,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    skip_masks: bool,
    kwargs: dict,
):
    first_trainable = 0
    frozen_router = False
    emb_mod = self.embeddings
    emb_w = getattr(emb_mod, "weight", None)
    if (
        self.training
        and torch.is_grad_enabled()
        and input_ids is not None
        and inputs_embeds is None
        and emb_w is not None
        and not emb_w.requires_grad
        and not emb_mod._backward_hooks
        and not emb_mod._backward_pre_hooks
    ):
        first_trainable = next(
            (idx for idx, lyr in enumerate(self.layers) if any(p.requires_grad for p in lyr.parameters())),
            len(self.layers),
        )
        if first_trainable >= len(self.layers):
            first_trainable = 0
        # A frozen router still records load on a grad-enabled forward, even when the block skips recomputation.
        for idx in range(first_trainable):
            if hasattr(self.layers[idx].mixer, "balancing_biases"):
                first_trainable = idx
                frozen_router = True
                break

    with torch.no_grad() if first_trainable else contextlib.nullcontext():
        if inputs_embeds is None:
            inputs_embeds = emb_mod(input_ids)
        hidden_states = inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        if skip_masks:
            causal_mask_mapping = {}
        elif isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": nemotron_modeling.create_causal_mask(**mask_kwargs),
                "linear_attention": nemotron_modeling.create_recurrent_attention_mask(**mask_kwargs),
            }
        for idx in range(first_trainable):
            blk = self.layers[idx]
            hidden_states = _run_nemotron_block(
                blk,
                hidden_states,
                attention_mask=causal_mask_mapping.get(blk.block_type),
                position_ids=position_ids,
                kwargs=kwargs,
            )
    if first_trainable or frozen_router:
        hidden_states = hidden_states.detach()
        if frozen_router or getattr(self.layers[first_trainable], "gradient_checkpointing", False):
            hidden_states = hidden_states.requires_grad_(True)

    if _can_fuse_nemotron_backbone(self, hidden_states):
        hidden_states = _run_fused_nemotron_layers(
            self, hidden_states, first_trainable, causal_mask_mapping, position_ids, kwargs
        )
    else:
        for idx in range(first_trainable, len(self.layers)):
            blk = self.layers[idx]
            hidden_states = _run_nemotron_block(
                blk,
                hidden_states,
                attention_mask=causal_mask_mapping.get(blk.block_type),
                position_ids=position_ids,
                kwargs=kwargs,
            )
        hidden_states = self.norm_f(hidden_states)
    return nemotron_modeling.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_MODEL_FORWARD)
def _nemotron_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    inputs_embeds: torch.LongTensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
):
    tensor = input_ids if input_ids is not None else inputs_embeds
    probe = inputs_embeds if inputs_embeds is not None else getattr(self.embeddings, "weight", None)
    varlen = _has_varlen_kwargs(kwargs)
    skip_masks = (
        varlen
        and attention_mask is None
        and cache is None
        and getattr(self.config, "_attn_implementation", None) == "sdpa"
        and tensor is not None
        and tensor.is_cuda
        and probe is not None
        and _supports_nemotron_varlen_attn(
            self.config,
            training=self.training,
            attention_dropout=getattr(self.config, "attention_dropout", 0.0),
            is_cuda=probe.is_cuda,
            dtype=_effective_varlen_dtype(probe),
            head_dim=_nemotron_head_dim(self.config),
            attention_mask=attention_mask,
            cache=cache,
        )
    )
    valid_input = (input_ids is None) ^ (inputs_embeds is None)
    uncached = cache is None and not use_cache and "past_key_values" not in kwargs
    relax = (
        maybe_relax_nemotron_checkpointing(self, math.prod(tensor.shape[:2]))
        if valid_input and uncached
        else contextlib.nullcontext()
    )
    with relax:
        vetted_token = _nemotron_mask_vetted.set(True)
        skip_token = _skip_nemotron_masks.set(True) if skip_masks else None
        try:
            if valid_input and _can_fast_backbone_loop(self, cache, use_cache, kwargs):
                return _fast_nemotron_backbone_forward(
                    self,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    skip_masks=skip_masks,
                    kwargs=kwargs,
                )
            return UPSTREAM_MODEL_FORWARD(
                self,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                use_cache=use_cache,
                attention_mask=attention_mask,
                **{_MODEL_CACHE_PARAM: cache, **kwargs},
            )
        finally:
            if skip_token is not None:
                _skip_nemotron_masks.reset(skip_token)
            _nemotron_mask_vetted.reset(vetted_token)


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_ATTENTION_FORWARD)
def _nemotron_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    varlen = _has_varlen_kwargs(kwargs)
    dtype = _effective_varlen_dtype(hidden_states)
    can_varlen = _supports_nemotron_varlen_attn(
        self.config,
        training=self.training,
        attention_dropout=self.attention_dropout,
        is_cuda=hidden_states.is_cuda,
        dtype=dtype,
        head_dim=self.head_dim,
        attention_mask=attention_mask,
        cache=cache,
    )
    single = (
        not varlen
        and can_varlen
        and _nemotron_mask_vetted.get()
        and kwargs.get("seq_idx") is None
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] > 0
        and dtype is not None
        and supports_hopper_fa3_varlen(dtype, self.head_dim)
    )
    if can_varlen and (varlen or single):
        input_shape = hidden_states.shape[:-1]
        # FlashAttention consumes flat tokens. Each projection infers its own head count for GQA.
        shape = (math.prod(input_shape), -1, self.head_dim)
        query = _fast_linear_or_lora(self.q_proj, hidden_states).reshape(shape)
        key = _fast_linear_or_lora(self.k_proj, hidden_states).reshape(shape)
        value = _fast_linear_or_lora(self.v_proj, hidden_states).reshape(shape)
        if varlen:
            cu_q, cu_k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
            max_q, max_k = kwargs["max_length_q"], kwargs["max_length_k"]
        else:
            max_q = max_k = int(input_shape[1])
            # Construct the two boundaries on device without a blocking host copy.
            cu_q = cu_k = torch.arange(0, max_q + 1, max_q, dtype=torch.int32, device=hidden_states.device)
        attn_output = varlen_flash_attention(
            query, key, value, cu_q, cu_k, max_q, max_k, scale=self.scaling, is_causal=True
        )
        return _fast_linear_or_lora(self.o_proj, attn_output.reshape(*input_shape, -1).contiguous()), None
    if varlen and _skip_nemotron_masks.get() and attention_mask is None:
        raise RuntimeError(
            "Nemotron-H skipped causal mask creation for varlen attention, but varlen flash guards refused dispatch; "
            "refusing unmasked upstream fallback to prevent cross-document leaks."
        )
    return UPSTREAM_ATTENTION_FORWARD(
        self,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        **{_ATTN_CACHE_PARAM: cache, **kwargs},
    )


def estimate_nemotron_layer_activation_bytes(cfg, layer: nn.Module, n_tokens: int, *, dtype_bytes: int = 2) -> int:
    """Conservative per-layer activation memory estimate (bytes) for relaxing Nemotron-H gradient checkpointing."""
    if n_tokens <= 0:
        return 0
    dec = text_config(cfg)
    h = int(getattr(dec, "hidden_size", 2688))
    block_type = getattr(layer, "block_type", None) or "mlp"
    if block_type in ("linear_attention", "mamba"):
        n_heads = int(getattr(dec, "mamba_num_heads", 64))
        hd = int(getattr(dec, "mamba_head_dim", 64))
        n_groups = int(getattr(dec, "n_groups", 8))
        ssm_state = int(getattr(dec, "ssm_state_size", 128))
        chunk_size = max(1, int(getattr(dec, "chunk_size", 128)))
        inter = n_heads * hd
        conv_dim = inter + 2 * n_groups * ssm_state
        chunks = math.ceil(n_tokens / chunk_size)
        per_tok = (3 * h + 2 * conv_dim + 4 * inter) * dtype_bytes + (inter + 3 * n_heads) * 4
        raw = n_tokens * per_tok + chunks * n_heads * hd * ssm_state * 4
        # Bound the fp32 grouped scores and carried state projection retained by a frozen scan.
        padded_chunk = math.ceil(chunk_size / 32) * 32
        raw += min(MAX_SCAN_AUX_BYTES, (chunks * n_groups * padded_chunk**2 + n_tokens * inter) * 4)
    elif block_type == "moe":
        latent = int(getattr(dec, "moe_latent_size", None) or h)
        top_k = int(getattr(dec, "num_experts_per_tok", 1) or 1)
        moe_inter = int(getattr(dec, "moe_intermediate_size", None) or getattr(dec, "intermediate_size", h))
        shared_inter = int(getattr(dec, "moe_shared_expert_intermediate_size", 0) or 0)
        mixer = getattr(layer, "mixer", None)
        experts_trainable = any(
            getattr(p, "requires_grad", False)
            for attr in ("up_proj", "down_proj", "gate_up_proj")
            if (p := getattr(mixer, attr, None)) is not None
        )
        # Frozen expert weights skip saving mat_a in halo/kernels/grouped_mm.py.
        expert_factor = 2 if experts_trainable or getattr(mixer, "_expert_lora_attrs", None) else 1
        ep_size = getattr(mixer, "ep_size", 1)
        # All senders can select the same rank's experts. Shared projections only process the local input.
        routes = ep_size * min(top_k, getattr(mixer, "experts_per_rank", top_k))
        per_tok = (3 * h + expert_factor * routes * (latent + moe_inter) + 2 * shared_inter) * dtype_bytes
        return n_tokens * math.ceil(per_tok * _CHECKPOINT_SAFETY_FACTOR)
    elif block_type in ("full_attention", "attention"):
        nh = int(getattr(dec, "num_attention_heads", 32))
        nkv = int(getattr(dec, "num_key_value_heads", nh))
        hd = _nemotron_head_dim(dec) or (h // max(1, nh))
        per_tok = (3 * h + (2 * nh + 2 * nkv) * hd) * dtype_bytes + nh * 4
        raw = n_tokens * per_tok
    else:
        inter = int(getattr(dec, "intermediate_size", h))
        raw = n_tokens * (3 * h + 2 * inter) * dtype_bytes
    return int(raw * _CHECKPOINT_SAFETY_FACTOR)


def _plan_nemotron_checkpoint_relax_indices(
    free_bytes: int,
    layer_costs: list[tuple[int, int, int]],
    reserve_bytes: int = _CHECKPOINT_RESERVE_BYTES,
) -> tuple[int, ...]:
    """Greedily pick layer indices to un-checkpoint inside ``free_bytes - reserve_bytes``, prioritizing Mamba-2 then
    MoE/MLP then Attention (highest compute-per-activation-byte first)."""
    budget = free_bytes - reserve_bytes
    if budget <= 0 or not layer_costs:
        return ()
    chosen: list[int] = []
    for idx, _priority, cost in sorted(layer_costs, key=lambda item: (item[1], item[0])):
        if cost <= budget:
            chosen.append(idx)
            budget -= cost
    return tuple(sorted(chosen))


def _is_blocked_relax_param(param: nn.Parameter) -> bool:
    data = param.data
    if isinstance(data, DTensor):
        names = getattr(getattr(data, "device_mesh", None), "mesh_dim_names", ()) or ()
        return MeshDim.TP in names
    return hasattr(param, "_local_tensor") or type(data) is not torch.Tensor


def _resolve_static_relax_state(backbone: nn.Module) -> tuple[bool, torch.device, torch.dtype]:
    """Check for TP-sharded weights, unknown tensor subclasses, or stochastic layers independently of the budget."""
    first_param = next(backbone.parameters(), None)
    probe_device = first_param.device if first_param is not None else torch.device("cpu")
    probe_dtype = first_param.dtype if first_param is not None else torch.bfloat16
    blocked = any(_is_blocked_relax_param(p) for p in backbone.parameters()) or any(
        isinstance(mod, nn.Dropout) and mod.p > 0.0 for mod in backbone.modules()
    )
    return not blocked, probe_device, probe_dtype


def _resolve_nemotron_relax_indices(
    backbone: nn.Module,
    cfg,
    n_tokens: int,
    device: torch.device | None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None,
    reserve_bytes: int,
) -> tuple[int, ...]:
    """Collective under EP. Return the checkpoint indices that fit on every rank of the stage."""
    layers = backbone.layers
    active = tuple(i for i, layer in enumerate(layers) if getattr(layer, "gradient_checkpointing", False))
    world = get_global_world_size()
    if not active and world == 1:
        return ()
    cacheable = world == 1 and mem_info_fn is None and device is None
    cache_key = (len(layers), id(layers[0]), active, reserve_bytes) if layers else None
    if cacheable and cache_key is not None:
        cached = getattr(backbone, "_halo_relax_static_cache", None)
        if cached is not None and cached[0] == cache_key and 0 < n_tokens <= cached[1]:
            return active
    ep = next(
        (m for m in backbone.modules() if getattr(m, "ep_size", 1) > 1 or getattr(m, "expert_tp_size", 1) > 1),
        None,
    )
    if ep is None and not active:
        return ()
    if ep is not None:
        if getattr(ep, "expert_tp_size", 1) > 1 or world < ep.ep_size:
            return ()
        reduce_max = getattr(backbone, "_halo_checkpoint_rank_max", None)
        if reduce_max is None:
            if active:
                warn_once(
                    logger,
                    _checkpoint_warnings,
                    "unconfigured_ep",
                    "Retaining Nemotron EP checkpoints without a collective planner. "
                    "Call configure_nemotron_checkpointing(model) on all ranks during setup.",
                )
            return ()
    eligible, auto_device, dtype = _resolve_static_relax_state(backbone)
    dec = text_config(cfg)
    eligible = eligible and not (getattr(dec, "attention_dropout", 0.0) or getattr(dec, "hidden_dropout", 0.0))
    if not eligible and ep is None:
        return ()

    probe_device = device or auto_device
    budget = 0
    if eligible and active and n_tokens > 0:
        if mem_info_fn is not None:
            free_bytes, _ = mem_info_fn(probe_device)
            budget = max(0, free_bytes - reserve_bytes)
        elif probe_device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(probe_device)
            free_bytes += max(0, torch.cuda.memory_reserved(probe_device) - torch.cuda.memory_allocated(probe_device))
            budget = max(0, free_bytes - reserve_bytes)
    if not budget and ep is None:
        return ()

    priorities = [-1] * len(layers)
    costs = [0] * len(layers)
    for idx in active:
        layer = layers[idx]
        kind = getattr(layer, "block_type", None)
        priorities[idx] = _LAYER_RELAX_PRIORITY.get(kind, 2)
        if budget:
            # MoE prices are linear in the largest sender's token count. Other layers include per-chunk costs.
            tokens = 1 if ep is not None and kind == "moe" else n_tokens
            costs[idx] = estimate_nemotron_layer_activation_bytes(cfg, layer, tokens, dtype_bytes=dtype.itemsize)

    if ep is not None:
        group = getattr(getattr(ep, "ep_config", None), "dp_scope_group", None)
        # MIN(headroom), MAX(tokens, prices) and both extrema of the checkpoint layout in one int64 reduction.
        neg_budget, n_tokens, *agreed = reduce_max(
            [-budget, n_tokens, *priorities, *(-p for p in priorities), *costs], group=group
        )
        count = len(layers)
        if agreed[:count] != [-p for p in agreed[count : 2 * count]]:
            raise RuntimeError("Nemotron checkpoint flags or block priorities differ across expert ranks.")
        budget = -neg_budget
        costs = agreed[2 * count :]
        for idx in active:
            if getattr(layers[idx], "block_type", None) == "moe":
                costs[idx] *= n_tokens

    layer_costs = [(idx, priorities[idx], costs[idx]) for idx in active]
    chosen = _plan_nemotron_checkpoint_relax_indices(budget, layer_costs, reserve_bytes=0)
    if cacheable and probe_device.type == "cuda" and chosen == active and n_tokens > 0:
        total_cost = sum(costs)
        usable = budget * 3 // 4
        if 0 < total_cost <= usable:
            backbone._halo_relax_static_cache = (cache_key, usable // math.ceil(total_cost / n_tokens))
    return chosen


@contextlib.contextmanager
def maybe_relax_nemotron_checkpointing(
    unwrapped_model: nn.Module,
    n_tokens: int,
    *,
    device: torch.device | None = None,
    mem_info_fn: Callable[[torch.device], tuple[int, int]] | None = None,
    reserve_bytes: int = _CHECKPOINT_RESERVE_BYTES,
) -> Iterator[None]:
    """Collective under EP. Temporarily relax checkpoints for one training forward, including nested GRPO calls."""
    cfg = getattr(unwrapped_model, "config", None)
    if not (
        torch.is_grad_enabled()
        and model_type_matches(cfg, "nemotron_h")
        and unwrapped_model.training
        and nemotron_auto_checkpoint_relax_enabled()
        and not in_backward_pass()
        and active_recompute_scope() is None
    ):
        yield
        return
    backbone = unwrapped_model if hasattr(unwrapped_model, "layers") else hidden_state_backbone(unwrapped_model)
    if (
        _relax_backbone.get() is backbone
        or not getattr(backbone, "layers", None)
        or getattr(backbone, "_halo_checkpoint_managed", False)
    ):
        yield
        return

    token = _relax_backbone.set(backbone)
    relaxed = []
    try:
        indices = _resolve_nemotron_relax_indices(backbone, cfg, n_tokens, device, mem_info_fn, reserve_bytes)
        for idx in indices:
            layer = backbone.layers[idx]
            relaxed.append((layer, layer.gradient_checkpointing))
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, original in relaxed:
            layer.gradient_checkpointing = original
        _relax_backbone.reset(token)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _warm_device(weight: torch.Tensor) -> torch.device:
    # Some loaders finalize the host model before moving it to the rank's GPU.
    return weight.device if weight.is_cuda else current_device()


def _warm_model_experts(model: nn.Module) -> None:
    """Warm the live projections even for a depth cut without any Mamba layers."""
    if not torch.cuda.is_available():
        return
    routing = set()
    banks = set()
    activations = set()
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHTopkRouter):
            if supports_sigmoid_routing(module.num_group, module.norm_topk_prob, module.num_experts, module.top_k):
                routing.add((_warm_device(module.weight), module.num_experts, module.top_k))
        elif isinstance(module, nemotron_modeling.NemotronHMLP):
            up = module.up_proj.weight
            activations.add((_warm_device(up), up.shape[0], up.dtype))
        elif isinstance(module, nemotron_modeling.NemotronHExperts):
            up = module.up_proj
            experts, intermediate, hidden = up.shape
            banks.add((_warm_device(up), experts, hidden, intermediate, up.dtype))
        elif isinstance(getattr(module, "gate", None), nemotron_modeling.NemotronHTopkRouter):
            # Already sharded at load, with the bank in grouped GEMM layout.
            up = getattr(module, "up_proj", None)
            if isinstance(up, torch.Tensor) and up.ndim == 3:
                banks.add((_warm_device(up), *up.shape, up.dtype))
    for device, experts, top_k in sorted(routing, key=str):
        warm_sigmoid_routing(device, experts, top_k)
    if not nemotron_scan_kernel_enabled():
        return
    for device, experts, hidden, intermediate, dtype in sorted(banks, key=str):
        warm_sm90_grouped_mm_kernels(device, num_experts=experts, hidden_size=hidden, intermediate_size=intermediate)
        activations.add((device, intermediate, dtype))
    for device, width, dtype in sorted(activations, key=str):
        warm_squared_relu_kernels(device, widths=(width,), dtypes=tuple(dict.fromkeys((dtype, torch.bfloat16))))


def _warm_model_add_rms_norm(model: nn.Module) -> None:
    """Warm block and final norm layouts at the model's actual widths and parameter dtypes."""
    if not torch.cuda.is_available() or not nemotron_fused_rms_norm_enabled():
        return
    layouts = set()
    for backbone in model.modules():
        if not isinstance(backbone, nemotron_modeling.NemotronHModel):
            continue
        embedding = getattr(backbone.embeddings, "weight", None)
        if embedding is None:
            continue
        for module in backbone.modules():
            if _is_plain_nemotron_norm(module):
                layouts.add(
                    (
                        _warm_device(module.weight),
                        module.weight.numel(),
                        embedding.dtype,
                        module.weight.dtype,
                        module is backbone.norm_f,
                    )
                )
    for device, width, dtype, weight_dtype, final in sorted(layouts, key=str):
        warm_add_rms_norm_kernels(device, width, dtype, weight_dtype, final=final)


def _warm_model_frozen_head(model: nn.Module) -> None:
    """The output embedding may be frozen by adapters after the load-time warm-up."""
    if not torch.cuda.is_available():
        return
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHForCausalLM):
            head = module.get_output_embeddings()
            if isinstance(head, nn.Linear) and head.bias is None:
                embedding = getattr(module.get_input_embeddings(), "weight", head.weight)
                for dtype in dict.fromkeys((embedding.dtype, head.weight.dtype)):
                    if dtype in (torch.bfloat16, torch.float16, torch.float32):
                        warm_frozen_head_logprobs_kernels(_warm_device(head.weight), dtype)


def _warm_model_mamba_scan(model: nn.Module) -> None:
    """Compile the mixer kernels for the projection layouts present on ``model``."""
    if not torch.cuda.is_available() or not nemotron_scan_kernel_enabled():
        return
    layouts = {
        (
            _warm_device(module.in_proj.weight),
            module.in_proj.weight.dtype,
            type(module.in_proj) is nn.Linear,
            module.num_heads,
            module.head_dim,
            module.ssm_state_size,
            module.n_groups,
            module.chunk_size,
            module.D.dtype,
            module.dt_bias.dtype,
        )
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer)
    }
    for device, dtype, plain, heads, head_dim, state_size, groups, chunk_size, d_dtype, dt_bias_dtype in sorted(
        layouts, key=str
    ):
        # Autocast can run an fp32 master projection in bf16. A native bf16 projection feeds
        # its dtype directly to both the convolution and dt.
        dtypes = (dtype,) if plain else (dtype, torch.float32)
        if dtype == torch.float32:
            dtypes = (dtype, torch.bfloat16)
        warm_mamba_chunk_scan_kernels(
            device,
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            groups=groups,
            chunk_size=chunk_size,
            dtypes=dtypes,
            d_dtype=d_dtype,
            dt_bias_dtype=dt_bias_dtype,
            softplus_only=True,
            combined_input=True,
        )
        warm_gated_rms_norm_kernels(
            device,
            hidden_size=heads * head_dim,
            group_size=(heads * head_dim) // groups,
            weight_dtype=dtype,
        )
        warm_frozen_causal_conv1d_kernels(device, channels=heads * head_dim + 2 * groups * state_size)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.apply_mask_to_padding_states, ("hidden_states", "attention_mask"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward,
        ("self", "hidden_states", "attention_mask", _ATTN_CACHE_PARAM, "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHModel.forward,
        (
            "self",
            "input_ids",
            "inputs_embeds",
            "position_ids",
            _MODEL_CACHE_PARAM,
            "use_cache",
            "attention_mask",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHRMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    nemotron_modeling.apply_mask_to_padding_states = _apply_mask_to_padding_states
    nemotron_modeling.create_causal_mask = _wrap_nemotron_mask_fn(UPSTREAM_CREATE_CAUSAL_MASK)
    nemotron_modeling.create_recurrent_attention_mask = _wrap_nemotron_mask_fn(UPSTREAM_CREATE_RECURRENT_MASK)
    if getattr(nemotron_modeling.NemotronHRMSNorm, "_halo_liger_patched_role", None) is None:
        patch_layer_forward(nemotron_modeling.NemotronHRMSNorm, _nemotron_rms_norm_forward)
    _patch_gated_rms_norm()
    _patch_nemotron_mlp()
    _patch_mamba_mixer()
    if nemotron_modeling.NemotronHAttention.forward is not _nemotron_attention_forward:
        patch_layer_forward(nemotron_modeling.NemotronHAttention, _nemotron_attention_forward)
    if nemotron_modeling.NemotronHModel.forward is not _nemotron_model_forward:
        patch_layer_forward(nemotron_modeling.NemotronHModel, _nemotron_model_forward)
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(_warm_model_add_rms_norm)
    register_kernel_warmup(_warm_model_frozen_head)
    register_kernel_warmup(_warm_model_mamba_scan)
    register_kernel_warmup(_warm_model_experts)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
