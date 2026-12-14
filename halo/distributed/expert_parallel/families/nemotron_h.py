"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import nemotron_scan_kernel_enabled
from halo.kernels.grouped_mm import grouped_squared_relu_ffn
from halo.kernels.squared_relu import is_squared_relu_activation, squared_relu
from halo.models.families.nemotron_h import nemotron_projection, nemotron_shared_expert
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H
    _FUSED_SIGMOID_ROUTING = True

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        self._uses_squared_relu = is_squared_relu_activation(self.act_fn)
        self._cached_gate_fp32: tuple[tuple[int, int, torch.device], torch.Tensor] | None = None

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            # Batched grouped_mm calls _expert_activation once per layer; the per-expert loop calls it num_experts times.
            if (
                tokens.is_cuda
                and getattr(self, "_use_grouped_mm", False)
                and getattr(self, "_uses_squared_relu", False)
                and nemotron_scan_kernel_enabled()
            ):
                return squared_relu(tokens)
            return self.act_fn(tokens)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            sorted_tokens.is_cuda
            and output_dtype == torch.bfloat16
            and getattr(self, "_uses_squared_relu", False)
            and nemotron_scan_kernel_enabled()
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and (self._lowp is None or not self._lowp.enabled)
        ):
            up_w = self.up_proj if self.up_proj.dtype == output_dtype else self.up_proj.to(output_dtype)
            dn_w = self.down_proj if self.down_proj.dtype == output_dtype else self.down_proj.to(output_dtype)
            return grouped_squared_relu_ffn(sorted_tokens, up_w, dn_w, offs)
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        w = self.gate.weight
        if w.dtype == torch.float32:
            w_fp32 = w
        elif not w.requires_grad and not w.is_inference():
            key = (w.data_ptr(), w._version, w.device)
            cached = getattr(self, "_cached_gate_fp32", None)
            if cached is not None and cached[0] == key:
                w_fp32 = cached[1]
            else:
                w_fp32 = w.detach().float()
                self._cached_gate_fp32 = (key, w_fp32)
        else:
            w_fp32 = w.float()
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), w_fp32)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        latent = nemotron_projection(self.fc1_latent_proj, flat)
        routed = super()._dispatch_compute_combine(latent, experts, weights, input_dtype)
        return nemotron_projection(self.fc2_latent_proj, routed)

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return nemotron_shared_expert(getattr(self, self._shared_expert_attr), hidden_states)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
