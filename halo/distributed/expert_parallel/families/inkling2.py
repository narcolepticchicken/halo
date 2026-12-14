"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.grouped_mm import GROUPED_MM_STRIDE_ALIGNMENT_BYTES, frozen_fp8_grouped_mm, frozen_fp8_swiglu_down
from halo.kernels.lowp.frozen_fp8 import cast_fp8_rows, fp8_grouped_backend
from halo.kernels.softcapped_swiglu import _softcap_scalar, packed_softcapped_swiglu
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        # Only the patched SoftcappedSwiGLU opts in. Respect replacement latches,
        # unfused layouts, and the existing eager switch.
        if gate_up.is_cuda and gate_up.ndim == 2 and getattr(self._fused_glu_mul, "_halo_packed_glu", False):
            return packed_softcapped_swiglu(gate_up, self.act_fn.gate_softcap, self.act_fn.up_softcap)
        return super()._glu_combine_packed(gate_up)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling 2 Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

    def _frozen_fp8_down_from_gate_up(
        self, gate_up: torch.Tensor, offs: torch.Tensor, sorted_expert_ids: torch.Tensor
    ) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled() and getattr(self._fused_glu_mul, "_halo_packed_glu", False):
            return frozen_fp8_swiglu_down(
                gate_up,
                self.down_proj.mT,
                self.down_proj_row_scales,
                offs,
                sorted_expert_ids,
                _softcap_scalar(self.act_fn.gate_softcap),
                _softcap_scalar(self.act_fn.up_softcap),
            )
        return super()._frozen_fp8_down_from_gate_up(gate_up, offs, sorted_expert_ids)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            self._frozen_fp8
            and sorted_tokens.is_cuda
            and self._stores_fused_glu
            and fused_glu_enabled()
            and getattr(self._fused_glu_mul, "_halo_packed_glu", False)
        ):
            gate_up = frozen_fp8_grouped_mm(
                sorted_tokens, self.gate_up_proj.mT, self.gate_up_proj_row_scales, offs, sorted_expert_ids
            )
            return frozen_fp8_swiglu_down(
                gate_up,
                self.down_proj.mT,
                self.down_proj_row_scales,
                offs,
                sorted_expert_ids,
                _softcap_scalar(self.act_fn.gate_softcap),
                _softcap_scalar(self.act_fn.up_softcap),
            )
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def supports_frozen_fp8(self) -> bool:
        """Only ordinary frozen bf16 parameters on a single SM90+ / SM120 GPU can be repacked in place."""
        if (
            self._frozen_fp8
            or self.has_frozen_banks
            or self.ep_size != 1
            or self.expert_tp_size != 1
            or not self._use_grouped_mm
            or self.fp32_experts
            or self.has_expert_lora
            or (self._lowp is not None and self._lowp.enabled)
        ):
            return False
        return all(
            type(p) is nn.Parameter
            and not p.requires_grad
            and p.dtype == torch.bfloat16
            and p.is_cuda
            and torch.cuda.get_device_capability(p.device)[0] >= 9
            and all(dim % GROUPED_MM_STRIDE_ALIGNMENT_BYTES == 0 for dim in p.shape[1:])
            for p in (self.gate_up_proj, self.down_proj)
        )

    @torch.no_grad()
    def apply_frozen_fp8(self, *, warm: bool) -> None:
        """Preserve the logical [E,K,N] parameter views and release each bf16 bank as soon as it is encoded."""
        if self._frozen_fp8:
            return
        if not self.supports_frozen_fp8():
            raise ValueError("Rowwise FP8 requires frozen bf16 grouped experts on a single SM90+/SM120 device.")
        for name in ("gate_up_proj", "down_proj"):
            param = getattr(self, name)
            encoded, scales = cast_fp8_rows(param.mT)
            param.data = encoded.mT
            self.register_buffer(f"{name}_row_scales", scales, persistent=False)
        self._frozen_fp8 = True
        if warm:
            device = self.gate_up_proj.device
            self._expert_kernels_warmed = False
            self._warm_expert_kernels(device, torch.bfloat16, self.hidden_dim, self.top_k)
            if torch.cuda.get_device_capability(device) == (9, 0) and fp8_grouped_backend() in ("scaled_mm", "scaled_mm_fast"):
                rows = 2048
                x = torch.zeros((rows, self.down_proj.shape[1]), dtype=torch.bfloat16, device=device)
                ends = torch.full((1,), rows, dtype=torch.int32, device=device)
                ids = torch.zeros(rows, dtype=torch.long, device=device)
                frozen_fp8_grouped_mm(x, self.down_proj[:1].mT, self.down_proj_row_scales[:1], ends, ids)
        self._expert_kernels_warmed = True

    def start_gather_expert_state_dict(self, **kwargs):
        if self._frozen_fp8:
            raise ValueError("Rowwise FP8 experts reload from the release. Save the PEFT adapters separately.")
        return super().start_gather_expert_state_dict(**kwargs)


def install_inkling2_fp8_experts(model: nn.Module) -> int:
    """Pack each eligible physical layer once and warm one instance of each kernel shape before training."""
    if not env_flag("HALO_INKLING_FROZEN_FP8", default=True):
        return 0
    warmed = set()
    count = 0
    for layer in model.modules():
        if isinstance(layer, EPInkling2LoopMoELayer) and layer.supports_frozen_fp8():
            signature = (layer.gate_up_proj.device, layer.gate_up_proj.shape, layer.down_proj.shape, layer.top_k)
            layer.apply_frozen_fp8(warm=signature not in warmed)
            warmed.add(signature)
            count += 1
    return count
