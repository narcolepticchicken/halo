"""Single-stream replay of a fixed, uncheckpointed Muse Glimmer decoder span."""

from __future__ import annotations

import functools
import gc
import logging
import weakref
from itertools import groupby
from operator import attrgetter

import torch
from torch import nn
from torch._C._dynamo.guards import RootGuardManager
from torch._dynamo.guards import GuardManagerType
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag, env_non_negative_int
from halo.models.gradient_checkpointing_plan import SAC_NO_CHECKPOINT

logger = logging.getLogger(__name__)

MUSE_VARLEN_KEYS = frozenset(("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"))


def _longest_span(modes):
    spans = (list(group) for mode, group in groupby(range(len(modes)), modes.__getitem__) if mode == SAC_NO_CHECKPOINT)
    return max(spans, key=len, default=[])


def allows_muse_graph(tokens: int = 0, seq_len: int = 0) -> bool:
    """Apply the capture cutoff before reserving graph storage."""
    if not env_flag("HALO_MUSE_CUDAGRAPH", True):
        logger.info("Muse decoder graph disabled by HALO_MUSE_CUDAGRAPH.")
        return False
    limit = env_non_negative_int("HALO_MUSE_CUDAGRAPH_MAX_TOKENS", 2048)
    total = env_flag("HALO_MUSE_CUDAGRAPH_TOTAL_TOKENS", True)
    size = tokens if total else seq_len
    if limit and size > limit:
        logger.info(
            "Muse decoder graph skipped for %d tokens per %s (limit %d).", size, "batch" if total else "row", limit
        )
        return False
    return True


def uniform_muse_offsets(x, kwargs, *, attended=None):
    """Return the collator's Q/K offsets only for one full self-attention document per row."""
    if not MUSE_VARLEN_KEYS.issubset(kwargs):
        return None
    batch, length = x.shape[:2]
    if not all(type(kwargs[k]) is int and kwargs[k] == length for k in ("max_length_q", "max_length_k")):
        return None
    q, k = kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"]
    if not all(
        isinstance(t, torch.Tensor) and t.device == x.device and t.dtype == torch.int32 and t.shape == (batch + 1,)
        for t in (q, k)
    ):
        return None
    bounds = torch.arange(batch + 1, dtype=torch.int32, device=x.device) * length
    valid = q.eq(bounds).all()
    if k is not q:
        valid &= k.eq(bounds).all()
    if attended is not None:
        valid &= attended
    return (q, k) if valid else None


def _one_document(x, kwargs, attention_mask=None):
    # The flash mask factory discards all-attended masks. Check mask and both offsets with one host read.
    attended = None
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.device != x.device
            or attention_mask.shape != x.shape[:2]
        ):
            return None
        attended = attention_mask.eq(1).all()
    if not kwargs:
        return () if attended is None or attended else None
    return uniform_muse_offsets(x, kwargs, attended=attended) if kwargs.keys() == MUSE_VARLEN_KEYS else None


class _DecoderSpan(nn.Module):
    def __init__(self, backbone, span):
        super().__init__()
        self.layers = nn.ModuleList(backbone.layers[i] for i in span)
        self.rotary = tuple(bool(backbone.config.layer_rope_theta[i]) for i in span)

    def forward(self, hidden, cos, sin, *offsets):
        kwargs = {}
        if offsets:
            kwargs = {
                "cu_seq_lens_q": offsets[0],
                "cu_seq_lens_k": offsets[1],
                "max_length_q": hidden.size(1),
                "max_length_k": hidden.size(1),
            }
        for layer, rotary in zip(self.layers, self.rotary, strict=True):
            hidden = layer(hidden, position_embeddings=(cos, sin) if rotary else None, **kwargs)
        return hidden


def _capture(block, args, named):
    names, parameters = zip(*named, strict=True)
    count = len(args)

    def run(*inputs):
        weights = dict(zip(names, inputs[count:], strict=True))
        return torch.func.functional_call(block, weights, inputs[:count])

    device = args[0].device
    # Aliases share storage with optimizer parameters but have fresh AccumulateGrad nodes on the capture stream.
    # Load and SAC already warmed the kernels. PyTorch's optional eager warmup uses an unrelated stream.
    samples = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in args)
    aliases = tuple(p.detach().requires_grad_() for p in parameters)
    with (
        torch.random.fork_rng(devices=[device]),
        torch.autocast(
            "cuda", enabled=torch.is_autocast_enabled(), dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False
        ),
        torch.cuda.stream(torch.cuda.current_stream(device)),
    ):
        return torch.cuda.make_graphed_callables(
            run, (*samples, *aliases), num_warmup_iters=0, pool=torch.cuda.graph_pool_handle()
        )


def _guard_module(guard, module):
    """Let PyTorch watch the decoder's dictionaries as one subtree, including hook registries."""
    kind = GuardManagerType.GUARD_MANAGER
    attrs = guard.get_generic_dict_manager("", vars(module), kind)
    attrs.add_dict_version_guard(vars(module), [], None)
    for key in (
        "_modules",
        "_parameters",
        "_buffers",
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "scaling",
    ):
        value = vars(module).get(key)
        if not isinstance(value, dict):
            continue
        table = attrs.dict_getitem_manager(key, "", value, kind)
        if key == "_parameters" and value:
            # functional_call swaps aliases into this table at capture and then restores the originals.
            table.add_dict_length_check_guard(len(value), [], None)
            for name, param in value.items():
                child = table.dict_getitem_manager(name, "", param, kind)
                child.add_id_match_guard(id(param), [], None)
                child.mark_tag_safe()
        else:
            table.add_dict_version_guard(value, [], None)
            if key == "_modules":
                for name, submodule in value.items():
                    if submodule is not None:
                        _guard_module(table.dict_getitem_manager(name, "", submodule, kind), submodule)
        table.mark_tag_safe()
    attrs.mark_tag_safe()
    guard.mark_tag_safe()


class _LayoutGuard:
    """Guard the module tree by generation. Tensor storage and list edits can bypass dictionary writes."""

    def __init__(self, block, backbone):
        self.root = RootGuardManager()
        self.inputs = (block, backbone._modules, backbone.layers._modules)
        kind = GuardManagerType.GUARD_MANAGER
        self.tree = self.root.tuple_getitem_manager(0, "", block, kind)
        _guard_module(self.tree, block)
        for key, table in enumerate(self.inputs[1:], start=1):
            self.root.tuple_getitem_manager(key, "", table, kind).add_dict_version_guard(table, [], None)
        self.adapters = tuple(
            values
            for m in block.modules()
            if hasattr(m, "lora_A")
            for values in (m.active_adapters, m.merged_adapters)
        )
        self.adapter_names = tuple(values.copy() for values in self.adapters)
        self.tensors = (*block.parameters(), *block.buffers())
        self.frozen = tuple(t for t in self.tensors if not t.requires_grad)
        self.trainable = tuple(t for t in self.tensors if t.requires_grad)
        self.pointers = tuple(map(torch.Tensor.data_ptr, self.tensors))
        self.versions = tuple(map(attrgetter("_version"), self.frozen))
        self.cleared = (None,) * len(self.trainable)

    def arm(self):
        # Alias swaps invalidate a recursive dictionary watch, so arm it after capture.
        self.tree.mark_tag_safe_root()

    def valid(self):
        return (
            self.root.check(self.inputs)
            and self.adapters == self.adapter_names
            and self.pointers == tuple(map(torch.Tensor.data_ptr, self.tensors))
            and self.versions == tuple(map(attrgetter("_version"), self.frozen))
            and all(map(attrgetter("requires_grad"), self.trainable))
            and not any(map(attrgetter("requires_grad"), self.frozen))
            and self.cleared == tuple(map(attrgetter("grad"), self.trainable))
        )


class MuseDecoderGraph:
    """One capture attempt per SAC plan. Release the graph before any borrowed workspace storage changes."""

    def __init__(self, backbone, modes, span, workspace, reserve):
        self.owner = weakref.ref(backbone)
        self.modes = modes
        self.span = span
        self.workspace = workspace
        self.reserve = reserve
        self.block = _DecoderSpan(backbone, span)
        self.rope = tuple(backbone.config.layer_rope_theta)
        self.named = tuple((n, p) for n, p in self.block.named_parameters() if p.requires_grad)
        self.parameters = tuple(p for _, p in self.named)
        self.guard = _LayoutGuard(self.block, backbone)
        self.resident_bytes = 0
        self.key = None
        self.replay = None
        self.busy = False

    @classmethod
    def install(cls, backbone, modes, profiles, workspace, spare, margin, tokens: int = 0, seq_len: int = 0):
        if not allows_muse_graph(tokens, seq_len):
            return None
        if (
            backbone is None
            or not modes
            or backbone.config._attn_implementation != "flash_attention_3"
            or not (span := _longest_span(modes))
            or len(modes) != len(backbone.layers)
            or backbone.config.num_hidden_layers != len(modes)
        ):
            logger.info("Muse decoder graph requires a contiguous uncheckpointed span with FlashAttention 3.")
            return None
        # SAC already prices saved activations. Allow for retained gradients, static I/O and private-pool fragmentation.
        gradients = sum(p.nbytes for i in span for p in backbone.layers[i].parameters() if p.requires_grad)
        reserve = margin + 2 * gradients + max(4 * profiles[i].input_bytes + profiles[i].delta_bytes for i in span)
        if not gradients or spare < reserve:
            logger.info(
                "Muse decoder graph skipped (gradient bytes %d, need %d, spare %d).", gradients, reserve, spare
            )
            return None
        graph = cls(backbone, modes, span, workspace, reserve)
        if any(layer.gradient_checkpointing for layer in graph.block.layers) or any(
            not m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in graph.block.modules()
        ):
            logger.info("Muse decoder graph requires training layers without hooks or checkpointing.")
            return None
        backbone._halo_muse_graph = graph
        return graph

    def close(self):
        captured = self.replay is not None
        self.replay = None
        self.resident_bytes = 0
        owner = self.owner()
        if getattr(owner, "_halo_muse_graph", None) is self:
            del owner._halo_muse_graph
        if captured:
            # PyTorch's local autograd class holds its graph pool in a reference cycle.
            gc.collect()

    def forward(
        self,
        model,
        *,
        inputs_embeds=None,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        **kwargs,
    ):
        x = inputs_embeds
        if x is None or x.ndim != 3 or not x.numel():
            logger.info("Muse decoder graph requires nonempty batched input embeddings.")
            return None
        if self.key is None and not allows_muse_graph(x.size(0) * x.size(1), x.size(1)):
            self.close()
            return None
        if (
            input_ids is not None
            or not model.training
            or not torch.is_grad_enabled()
            or x.device != self.workspace.scratch.device
            or x.dtype != torch.bfloat16
            or cache is not None
            or use_cache is not False
            or position_ids is not None
            or output_attentions
            or output_hidden_states
            or model.config.output_attentions
            or model.config.output_hidden_states
            or not model.config.return_dict
            or model.config._attn_implementation != "flash_attention_3"
            or self.busy
            or torch.cuda.current_stream(x.device) != self.workspace.stream
            or torch.cuda.is_current_stream_capturing()
            or tuple(model.config.layer_rope_theta) != self.rope
            or not self.guard.valid()
        ):
            logger.info("Muse decoder graph skipped for incompatible inputs, stream or training state.")
            return None
        offsets = _one_document(x, kwargs, attention_mask)
        if offsets is None:
            logger.info("Muse decoder graph requires one unpadded document per row without extra attention arguments.")
            return None
        key = (tuple(x.shape), x.dtype, self.modes, attention_mask is not None)
        signature = (
            x.requires_grad,
            len(offsets),
            torch.is_autocast_enabled(),
            torch.get_autocast_dtype("cuda"),
            self.workspace.storage_generation,
            self.workspace.retain_group_inputs,
            self.workspace.retain_gated_inputs,
        )
        if self.key is not None and (self.key != key or self.signature != signature):
            logger.info("Muse decoder graph invalidated by shape, precision or workspace change.")
            return None

        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        cos, sin = model.rotary_emb(x, positions)
        for i in range(self.span[0]):
            rotary = (cos, sin) if model.config.layer_rope_theta[i] else None
            x = model.layers[i](x, position_embeddings=rotary, position_ids=positions, **kwargs)

        args = (x, cos, sin, *offsets)
        if self.replay is None:
            self.key, self.signature = key, signature
            try:
                before = torch.cuda.memory_allocated(x.device) if x.is_cuda else 0
                self.replay = _capture(self.block, args, self.named)
                self.guard.arm()
                if x.is_cuda:
                    self.resident_bytes = max(0, torch.cuda.memory_allocated(x.device) - before)
            except RuntimeError as exc:
                logger.warning("Muse decoder capture failed, using eager for this SAC plan: %s", exc)
                self.close()
            if self.replay is None:
                gc.collect()
                torch.cuda.empty_cache()
            else:
                logger.info("Captured %d contiguous uncheckpointed Muse decoder layers.", len(self.span))

        if self.replay is not None:
            # A graph advances only the host Philox offset. CPU generators have no offset.
            generator = torch.cuda.default_generators[x.device.index] if x.is_cuda else torch.default_generator
            rng = generator.get_offset() if x.is_cuda else generator.get_state()
            try:
                x = self.replay(*args, *self.parameters)
            except torch.cuda.OutOfMemoryError as exc:
                logger.warning("Muse decoder replay ran out of memory, using eager for this SAC plan: %s", exc)
                if x.is_cuda:
                    generator.set_offset(rng)
                else:
                    generator.set_state(rng)
            else:
                self.busy = True
                x.register_hook(self._backward_started)
            if not self.busy:
                self.close()
                torch.cuda.empty_cache()
        if self.replay is None:
            x = self.block(*args)
        for i in range(self.span[-1] + 1, len(self.modes)):
            rotary = (cos, sin) if model.config.layer_rope_theta[i] else None
            x = model.layers[i](x, position_embeddings=rotary, position_ids=positions, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=model.norm(x))

    def _backward_started(self, grad):
        self.busy = False
        return grad


def with_muse_decoder_graph(original):
    """Preserve the upstream text forward for every call outside the fixed training layout."""

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        graph = getattr(self, "_halo_muse_graph", None)
        if graph is not None:
            if args:
                logger.info("Muse decoder graph requires keyword inputs.")
            result = None if args else graph.forward(self, **kwargs)
            if result is not None:
                return result
            graph.close()
        return original(self, *args, **kwargs)

    return forward
