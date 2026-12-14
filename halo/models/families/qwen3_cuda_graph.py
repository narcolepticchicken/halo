"""Packed Qwen3 decoder execution with CUDA graph pairs or a dynamic compiled layer."""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections import Counter, OrderedDict
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.env import qwen3_graph_diag_enabled
from halo.kernels.fp8_linear import FP8Weight, FP8WeightCache, fp8_backward_linear, fp8_linear
from halo.kernels.fused_glu import GluCombine, silu_mul_eager
from halo.kernels.packed_linear import packed_weight
from halo.kernels.qwen3_qk_norm_rope import qwen3_qk_norm_rope
from halo.kernels.qwen3_rms_norm import qwen3_rms_norm
from halo.kernels.varlen_flash_attention import fa3_dense_attention, varlen_flash_attention

logger = logging.getLogger(__name__)

_DENSE_CAPACITIES = tuple(range(128, 1793, 128))
_DENSE_WARM = tuple(range(256, 1665, 128))
_FIXED_DENSE_CAPACITIES = (128, 384, 640, 1024, 1536)
_FP8_DENSE_LIMIT = 2304
_MAX_DENSE_GRAPHS = len(_DENSE_CAPACITIES) + 1
_PACKED_CAPACITIES = (*range(128, 1153, 128), *range(1280, 2049, 256), 2560, 3072, 3584, 4096, 4608, 5120, 6144)
_MAX_PACKED_GRAPHS = len(_PACKED_CAPACITIES)
_SILU = GluCombine.silu()


class Qwen3Segments(NamedTuple):
    """Device offsets for causal self-attention and a host upper bound on each segment length."""

    cu: torch.Tensor
    maximum: int

    def supports_layout(self, tokens: int, device: torch.device) -> bool:
        # The packer owns the offset values. Inspect metadata only, never read device scalars on the host.
        return (
            isinstance(self.cu, torch.Tensor)
            and self.cu.ndim == 1
            and 3 <= self.cu.numel() <= tokens + 1
            and self.cu.dtype == torch.int32
            and self.cu.device == device
            and type(self.maximum) is int
            and 0 < self.maximum <= tokens <= (self.cu.numel() - 1) * self.maximum
        )


class _PackedShape(NamedTuple):
    tokens: int
    sequences: int
    maximum: int


class Qwen3GraphLayer(NamedTuple):
    """Live leaves, their two storage aliases, and the non-tensor arguments fixed by capture."""

    weights: tuple[torch.Tensor, ...]
    qkv_slab: torch.Tensor
    gate_up_slab: torch.Tensor
    rms_eps: float
    q_eps: float
    k_eps: float
    scale: float
    heads: int
    kv_heads: int
    head_dim: int
    post_eps: float
    fa3: bool
    deterministic: bool
    bwd_mlp_fp8: bool = False
    encoded: tuple[FP8Weight, ...] = ()

    @property
    def fp8(self) -> bool:
        return bool(self.encoded)

    @property
    def projections(self):
        return self.qkv_slab, self.weights[4], self.gate_up_slab, self.weights[10]


def qwen3_fp8_layers(layers: tuple[Qwen3GraphLayer, ...], cache: FP8WeightCache) -> tuple[Qwen3GraphLayer, ...]:
    """Bind the precomputed projection layouts before eager execution, checkpointing or graph capture."""
    weights = tuple(w for layer in layers for w in layer.projections)
    leaves = tuple(w for layer in layers for w in layer.weights if w.ndim == 2)
    values = cache.refresh(weights, leaves)
    return tuple(layer._replace(encoded=values[4 * i : 4 * i + 4]) for i, layer in enumerate(layers))


class _GraphLinear(torch.autograd.Function):
    """Write dW directly to a decoder-owned matrix shared by mutually exclusive captures."""

    @staticmethod
    def forward(ctx, x, weight, destination):
        ctx.save_for_backward(x, weight)
        ctx.destination = destination
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        rows = dy.flatten(0, -2)
        # Python runs at recording time only. Per-replay padding is logged at the bucket boundary.
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Qwen3 BF16 dW reduction rows=%d shape=%s", rows.size(0), tuple(weight.shape))
        dx = torch.mm(rows, weight).view_as(x)
        dw = torch.mm(rows.t(), x.flatten(0, -2), out=ctx.destination)
        return dx, dw, None


def _linear(x, weight, destination, _valid_rows, _encoded):
    return F.linear(x, weight) if destination is None else _GraphLinear.apply(x, weight, destination)


def qwen3_eager_decoder(
    x, cos, sin, layers: tuple[Qwen3GraphLayer, ...], segments=None, destinations=None, valid_rows=None
):
    """Evaluate the causal stack on [batch, tokens, hidden] with [batch, tokens, dim] rotary coefficients."""
    for index, layer in enumerate(layers):
        linear = fp8_linear if layer.fp8 else _linear
        mlp_linear = fp8_backward_linear if layer.bwd_mlp_fp8 else linear
        qkv_fp8, o_fp8, gate_up_fp8, down_fp8 = layer.encoded or (None,) * 4
        norm, qw, kw, vw, ow, qn, kn, post, gate, up, down = layer.weights
        dqkv, do, dgate_up, ddown = destinations[index] if destinations is not None else (None,) * 4
        q_width, kv_width = layer.heads * layer.head_dim, layer.kv_heads * layer.head_dim
        qkv = linear(
            qwen3_rms_norm(x, norm, layer.rms_eps),
            packed_weight(layer.qkv_slab, qw, kw, vw),
            dqkv,
            valid_rows,
            qkv_fp8,
        )
        q, k, v = (t.unflatten(-1, (-1, layer.head_dim)) for t in qkv.split((q_width, kv_width, kv_width), -1))
        q, k = qwen3_qk_norm_rope(
            q, k, qn, kn, cos, sin, eps_q=layer.q_eps, eps_k=layer.k_eps, preserve_rounding=segments is None
        )
        if segments is not None:
            attn = varlen_flash_attention(
                q[0],
                k[0],
                v[0],
                segments.cu,
                segments.cu,
                segments.maximum,
                segments.maximum,
                scale=layer.scale,
                is_causal=True,
                deterministic=layer.deterministic,
            ).unsqueeze(0)
        elif layer.fa3:
            attn = fa3_dense_attention(q, k, v, scale=layer.scale, is_causal=True, deterministic=layer.deterministic)
        else:
            attn = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                scale=layer.scale,
                is_causal=True,
                enable_gqa=layer.heads != layer.kv_heads,
            ).transpose(1, 2)
        x = x + linear(attn.flatten(-2), ow, do, valid_rows, o_fp8)
        gate_up = mlp_linear(
            qwen3_rms_norm(x, post, layer.post_eps),
            packed_weight(layer.gate_up_slab, gate, up),
            dgate_up,
            valid_rows,
            gate_up_fp8,
        )
        # Dense SiLU rounds before multiplication. The packed model loop uses the fused combine.
        activated = silu_mul_eager(*gate_up.chunk(2, -1)) if segments is None else _SILU.packed(gate_up)
        x = x + mlp_linear(activated, down, ddown, valid_rows, down_fp8)
    return x


def _bucket_length(tokens: int, *, fine: bool = False) -> int | None:
    """Align dense lengths independently of which shapes the decoder admits for replay."""
    if not 2 <= tokens <= 6144:
        return None
    alignment = 128 if fine or tokens <= 1536 else 256 if tokens <= 3072 else 512
    return (tokens + alignment - 1) // alignment * alignment


def _bucket_key(
    tokens: int, segments: Qwen3Segments | None, *, fp8: bool = False, batch_size: int | None = None
) -> int | _PackedShape | None:
    if segments is None:
        aligned = _bucket_length(tokens, fine=batch_size is not None)
        if aligned is None:
            return None
        # A standalone dense decoder without a batch plan admits only its setup captures.
        capacities = _DENSE_CAPACITIES if batch_size is not None else _FIXED_DENSE_CAPACITIES
        tail = _FP8_DENSE_LIMIT if fp8 and tokens <= _FP8_DENSE_LIMIT else None
        return next((n for n in capacities if n >= aligned), tail)
    # The last segment must be nonempty. Any future distribution of tokens must fit the captured upper bound.
    if batch_size is not None:
        capacity = next((n for n in _PACKED_CAPACITIES if n > tokens), None)
        if capacity is None:
            return None
    else:
        stride = 256 if tokens > 1024 else 128
        capacity = (tokens // stride + 1) * stride
    return _PackedShape(capacity, segments.cu.numel() - 1, capacity)


def _capture_layers(layers):
    # Keep live storage but leave leaf hooks and gradient accumulation to the outer autograd engine.
    return tuple(layer._replace(weights=tuple(w.detach().requires_grad_() for w in layer.weights)) for layer in layers)


def _weight_layout(weights):
    return tuple((w.data_ptr(), w.shape, w.stride(), w.dtype, w.device) for w in weights)


def _decoder_signature(x, cos, layers, weights):
    return (
        _weight_layout(weights),
        tuple((layer[3:-1], tuple(map(id, layer.encoded))) for layer in layers),
        (x.dtype, x.size(-1), cos.dtype, cos.size(-1)),
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )


def warm_qwen3_eager_layer(layer: Qwen3GraphLayer, tokens: int, *, packed: bool = False) -> None:
    """Warm both directions of the actual packed layout without touching parameter gradients."""
    (layer,) = _capture_layers((layer,))
    weight = layer.weights[0]
    x = weight.new_zeros(1, tokens, weight.numel(), requires_grad=True)
    cos = weight.new_ones(1, tokens, layer.head_dim)
    segments = None
    if packed:
        cu = torch.tensor([0, tokens // 2, tokens], device=x.device, dtype=torch.int32)
        segments = Qwen3Segments(cu, tokens - tokens // 2)
    y = qwen3_eager_decoder(x, cos, torch.zeros_like(cos), (layer,), segments)
    torch.autograd.grad(y, (x, *layer.weights), torch.zeros_like(y))


class _GraphWorkspace:
    def __init__(self):
        self.pool = None
        self.destinations = None
        self.encoded = ()

    def prepare(self, layers):
        if self.pool is None:
            # Keeping autograd's mm outputs alive would pin another model's worth of memory per bucket.
            self.destinations = tuple(tuple(torch.empty_like(w) for w in layer.projections) for layer in layers)
            # A pending backward can outlive the model's cache after reconfiguration.
            self.encoded = tuple(layer.encoded for layer in layers)
            self.pool = torch.cuda.graph_pool_handle()


class _DecoderBucket:
    def __init__(self, x, cos, tokens, *, workspace=None, segments=None, maximum=None):
        self.workspace = workspace if workspace is not None else _GraphWorkspace()
        self.static_x = x.new_zeros(1, tokens, x.size(-1), requires_grad=True)
        self.static_cos = cos.new_ones(1, tokens, cos.size(-1))
        self.static_sin = torch.zeros_like(self.static_cos)
        self.static_dout = torch.zeros_like(self.static_x)
        self.valid_rows = None
        self.segments = None
        if segments is not None:
            cu = segments.cu.new_empty(segments.cu.numel() + 1)
            cu[:-1].copy_(segments.cu)
            cu[-1].fill_(tokens)
            self.segments = Qwen3Segments(cu, maximum)

    def capture(self, layers, stream):
        self.workspace.prepare(layers)
        layers = _capture_layers(layers)
        inputs = (self.static_x, *(w for layer in layers for w in layer.weights))
        args = self.static_x, self.static_cos, self.static_sin
        if (layers[0].fp8 or layers[0].bwd_mlp_fp8) and self.segments is None:
            # Padded queries attend to live values. They must not set a column scale for the weight gradient.
            self.valid_rows = self.static_x.new_full((), self.static_x.size(1), dtype=torch.int32)
        self.fwd_graph = torch.cuda.CUDAGraph()
        self.bwd_graph = torch.cuda.CUDAGraph()
        pool, destinations = self.workspace.pool, self.workspace.destinations
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # The layers share a layout. Warm the shape on the capture stream without repeating the full depth.
            for _ in range(2):
                warm = qwen3_eager_decoder(*args, layers[:1], self.segments, destinations, self.valid_rows)
                torch.autograd.grad(warm, (self.static_x, *layers[0].weights), self.static_dout)
                del warm
            with torch.cuda.graph(self.fwd_graph, pool=pool, stream=stream):
                output = qwen3_eager_decoder(*args, layers, self.segments, destinations, self.valid_rows)
            with torch.cuda.graph(self.bwd_graph, pool=pool, stream=stream):
                self.static_dx, *self.static_dweights = torch.autograd.grad(output, inputs, self.static_dout)
            self.static_output = output.detach()
        torch.cuda.current_stream().wait_stream(stream)


class _CUDAGraphDecoderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decoder, bucket, x, cos, sin, segments, *weights):
        ctx.save_for_backward(x, *weights)
        ctx.layout = decoder._signature[0]
        ctx.bucket = bucket
        ctx.stream = decoder._stream
        ctx.lock = decoder._lock
        ctx.tokens = n = x.size(1)
        ctx.consumed = False
        decoder.pending = weakref.ref(ctx)
        if segments is not None:
            bucket.segments.cu[:-1].copy_(segments.cu)
        if bucket.valid_rows is not None:
            bucket.valid_rows.fill_(n)
        bucket.static_x[:, :n].copy_(x)
        bucket.static_cos[:, :n].copy_(cos)
        bucket.static_sin[:, :n].copy_(sin)
        if n < bucket.static_x.size(1):
            bucket.static_x[:, n:].zero_()
            bucket.static_cos[:, n:].fill_(1)
            bucket.static_sin[:, n:].zero_()
        bucket.fwd_graph.replay()
        # The final norm saves its input, and the caller can retain it beyond the next replay.
        return bucket.static_output[:, :n].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        # Two concurrent retain_graph backwards must not both pass the consumed check.
        with ctx.lock:
            return _CUDAGraphDecoderFn._replay_backward(ctx, dout)

    @staticmethod
    def _replay_backward(ctx, dout):
        if ctx.consumed:
            raise RuntimeError(
                "A Qwen3 CUDA graph forward supports one backward. Disable HALO_QWEN3_CUDA_GRAPH to reuse it."
            )
        # A storage replacement through .data can bypass autograd's normal version checks.
        if _weight_layout(ctx.saved_tensors[1:]) != ctx.layout:
            raise RuntimeError("Qwen3 weights moved during a captured step. Run forward again before backward.")
        bucket, n = ctx.bucket, ctx.tokens
        if _replay_stream(bucket.static_x) != ctx.stream:
            raise RuntimeError("Qwen3 CUDA graph backward must run on its forward stream.")
        bucket.static_dout[:, :n].copy_(dout)
        if n < bucket.static_dout.size(1):
            bucket.static_dout[:, n:].zero_()
        bucket.bwd_graph.replay()
        dx = bucket.static_dx[:, :n].clone()
        grads = tuple(g.detach() for g in bucket.static_dweights)
        ctx.bucket = None
        ctx.consumed = True
        return None, None, dx, None, None, None, *grads


def _replay_stream(x):
    if not x.is_cuda or torch.cuda.is_current_stream_capturing():
        return None
    return torch.cuda.current_stream(x.device)


class CUDAGraphQwen3Decoder:
    """Serialize independent forward/backward pairs on one stream and one private pool."""

    def __init__(self, *, activation_bytes_per_token=0, reserve_bytes=0, packed=False, batch_size=None):
        self.packed = packed
        self.batch_size = batch_size
        self.stats = Counter(eager=0, evictions=0, captures=0) if qwen3_graph_diag_enabled() else None
        self.buckets = OrderedDict()
        self.pending = None
        self._workspace = _GraphWorkspace()
        self._grad_storage = ()
        self._lock = threading.Lock()
        self._full = False
        self._trimmed = False
        self._activation_bytes_per_token = activation_bytes_per_token
        self._reserve_bytes = reserve_bytes
        self._signature = None
        self._stream = None
        self._capture_stream = None

    def warm_dense(self, layers: tuple[Qwen3GraphLayer, ...]) -> None:
        """Record the core dense grid. Wide stacks pre-warm all capacities; fixed plans close admission."""
        if self.packed:
            raise RuntimeError("Dense warm-up requires a dense Qwen3 decoder.")
        capacities = _DENSE_CAPACITIES if layers[0].weights[0].numel() >= 1024 else _DENSE_WARM
        if self.batch_size is None:
            capacities = _FIXED_DENSE_CAPACITIES
            if layers[0].fp8:
                capacities = (*capacities, _FP8_DENSE_LIMIT)
        self._warm(layers, capacities)

    def warm_packed(self, layers: tuple[Qwen3GraphLayer, ...]) -> None:
        """Seed packed shapes from the configured batch width without inspecting training rows."""
        if not self.packed or self.batch_size is None or self.batch_size < 2:
            raise RuntimeError("Packed warm-up requires a configured multi-sequence batch.")
        low, high = (320, 640) if layers[0].fp8 else (448, 576)
        capacities = tuple(n for n in _PACKED_CAPACITIES if low * self.batch_size <= n <= high * self.batch_size)
        if capacities:
            self._warm(layers, capacities)

    def _warm(self, layers, capacities):
        if self._signature is not None or self._full:
            raise RuntimeError("Graph warm-up requires a new Qwen3 decoder.")
        weight = layers[0].weights[0]
        stream = _replay_stream(weight)
        if stream is None:
            return
        weights = tuple(w for layer in layers for w in layer.weights)
        x = weight.new_empty(1, 0, weight.numel())
        cos = weight.new_empty(1, 0, layers[0].head_dim)
        # Start with the largest allocation so smaller pairs can reuse its intermediate buffers.
        try:
            for capacity in reversed(capacities):
                key, segments = capacity, None
                if self.packed:
                    width = (capacity - 1) // self.batch_size
                    cu = torch.arange(self.batch_size + 1, device=x.device, dtype=torch.int32) * width
                    segments = Qwen3Segments(cu, width)
                    key = _PackedShape(capacity, self.batch_size, capacity)
                if not self._capture_bucket(key, x, cos, layers, weights, segments) and self._full:
                    break
        except torch.cuda.OutOfMemoryError:
            # _capture_bucket retired the shared pool. During setup there is no trainer OOM retry.
            logger.warning("Qwen3 graph warm-up ran out of memory. Using eager kernels.")
        self._stream = stream
        self._signature = _decoder_signature(x, cos, layers, weights)
        if self.batch_size is None:
            self._full = True

    def record_eager(self, reason: str) -> None:
        """Count a graph bypass, including eager recomputation selected by the caller."""
        if self.stats is not None:
            self.stats["eager"] += 1
            logger.info("Qwen3 graph eager=%d reason=%s", self.stats["eager"], reason)
        return None

    def __call__(self, x, cos, sin, layers: tuple[Qwen3GraphLayer, ...], segments: Qwen3Segments | None = None):
        if not self._lock.acquire(blocking=False):
            return self.record_eager("busy")
        try:
            return self._run(x, cos, sin, layers, segments)
        finally:
            self._lock.release()

    def _run(self, x, cos, sin, layers, segments):
        pending = self.pending() if self.pending is not None else None
        if (
            not layers
            or x.ndim != 3
            or x.size(0) != 1
            or x.size(1) < 2
            or cos.shape != (1, x.size(1), layers[0].head_dim)
            or sin.shape != cos.shape
            or cos.dtype != sin.dtype
            or cos.device != x.device
            or sin.device != x.device
            or not torch.is_grad_enabled()
            or not x.requires_grad
            or cos.requires_grad
            or sin.requires_grad
            or (pending is not None and not pending.consumed)
        ):
            return self.record_eager("input or pending backward")
        if self.packed != (segments is not None) or (
            self.packed and not segments.supports_layout(x.size(1), x.device)
        ):
            return self.record_eager("segment layout")
        if self.packed and self.batch_size is not None and segments.cu.numel() != self.batch_size + 1:
            return self.record_eager("partial batch")
        key = _bucket_key(x.size(1), segments, fp8=layers[0].fp8, batch_size=self.batch_size)
        if key is None:
            return self.record_eager("capacity")
        stream = _replay_stream(x)
        if stream is None or (self._stream is not None and self._stream != stream):
            return self.record_eager("stream")
        weights = tuple(w for layer in layers for w in layer.weights)
        if any(not w.is_leaf or w.grad is not None or not w.requires_grad for w in weights):
            return self.record_eager("gradient accumulation or non-leaf")
        # A view retained across zero_grad or returned by autograd.grad can outlive its leaf's .grad.
        # Even a new bucket warms into the shared destinations, so check *before* reserving or capturing.
        if any(torch._C._storage_Use_Count(ptr) > count for ptr, count in self._grad_storage):
            return self.record_eager("retained gradient")
        signature = _decoder_signature(x, cos, layers, weights)
        if self._signature is not None and signature != self._signature:
            return self.record_eager("signature")
        hit = key in self.buckets
        if not hit:
            if not self._capture_bucket(key, x, cos, layers, weights, segments):
                return self.record_eager("admission")
            self._stream, self._signature = stream, signature
        self.buckets.move_to_end(key)
        if self.stats is not None:
            real = x.size(1)
            padding = self.buckets[key].static_x.size(1) - real
            self.stats.update(real=real, padding=padding, hits=int(hit), replays=1)
            logger.info(
                "Qwen3 graph key=%s hit=%s real=%d padding=%d totals=%s", key, hit, real, padding, dict(self.stats)
            )
        return _CUDAGraphDecoderFn.apply(self, self.buckets[key], x, cos, sin, segments, *weights)

    def _capture_bucket(self, key, x, cos, layers, weights, segments):
        if self._full:
            return False
        limit = _MAX_PACKED_GRAPHS if self.packed else _MAX_DENSE_GRAPHS
        if len(self.buckets) >= limit:
            logger.info("Qwen3 graph cache is full. Running other shapes eagerly.")
            self._full = True
            return False
        tokens = key.tokens if self.packed else key
        try:
            with torch.cuda.device(x.device):
                if not self._reserve_bucket(tokens, weights):
                    if not self.packed and self.batch_size is None:
                        self._retire_graphs()
                    return False
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream()
                bucket = _DecoderBucket(
                    x,
                    cos,
                    tokens,
                    workspace=self._workspace,
                    segments=segments,
                    maximum=key.maximum if self.packed else None,
                )
                if self.stats is not None:
                    started = time.perf_counter()
                bucket.capture(layers, self._capture_stream)
                if self.stats is not None:
                    elapsed = time.perf_counter() - started
                    self.stats.update(captures=1, capture_seconds=elapsed)
                    phase = "setup" if x.size(1) == 0 else "lazy"
                    self.stats[phase + "_seconds"] += elapsed
                    logger.info("Qwen3 graph capture phase=%s key=%s wall_ms=%.2f", phase, key, elapsed * 1000)
        except Exception:
            # A failed recording can leave stale storage ids after an eviction. Let the trainer retry OOM.
            self._retire_graphs()
            raise
        self.buckets[key] = bucket
        # Split projections create distinct views of the same matrix at each capture.
        ids = {torch._C._storage_id(g) for b in self.buckets.values() for g in b.static_dweights}
        self._grad_storage = tuple((ptr, torch._C._storage_Use_Count(ptr)) for ptr in ids)
        return True

    def _retire_graphs(self):
        if self.stats is not None:
            self.stats["evictions"] += len(self.buckets)
            logger.info("Qwen3 graph retiring pool evictions=%d", self.stats["evictions"])
        self._full = True
        self._grad_storage = ()
        self.buckets.clear()
        self._workspace = _GraphWorkspace()

    def _reserve_bucket(self, tokens, weights):
        required = self._reserve_bytes + tokens * self._activation_bytes_per_token
        if self._workspace.destinations is None:
            required += sum(w.nbytes for w in weights)
        available = torch.cuda.mem_get_info()[0]
        if self.stats is not None:
            logger.info("Qwen3 graph reserve capacity=%d required=%d free=%d", tokens, required, available)
        if available < required:
            # An unusually long packed batch should not evict the shapes that fit. Avoid a device-wide
            # allocator flush on repeated misses. An actual OOM still retires the pool before retry.
            if (self.buckets and self.packed) or (self.batch_size is not None and (self._trimmed or self.buckets)):
                logger.debug("Keeping existing graphs and running %d tokens eagerly.", tokens)
                return False
            self._trimmed = True
            torch.cuda.empty_cache()
            while self.buckets and torch.cuda.mem_get_info()[0] < required:
                # Retiring a bucket invalidates storage ids. Stop admitting shapes after this pressure event.
                self._full = True
                self._grad_storage = ()
                self.buckets.popitem(last=False)
                if self.stats is not None:
                    self.stats["evictions"] += 1
                torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < required:
                logger.warning(
                    "Insufficient free memory for the %d-token Qwen3 CUDA graph. Using eager kernels.", tokens
                )
                return False
        return True


def signed_rotary_sine(sin: torch.Tensor) -> torch.Tensor:
    """Fold the minus sign of the split-half rotation into the coefficients shared by all heads."""
    half = sin.shape[-1] // 2
    return torch.cat((-sin[..., :half], sin[..., half:]), dim=-1)


def build_qwen3_layer_graph(layer_forward: Callable, *, cpp_wrapper: bool) -> Callable:
    """Compile one layer for variable token counts."""
    kwargs = {"options": {"cpp_wrapper": True}} if cpp_wrapper else {}
    return torch.compile(layer_forward, fullgraph=True, dynamic=True, **kwargs)


def build_qwen3_decoder_graph(layer_forward: Callable, *, cpp_wrapper: bool) -> Callable:
    """Keep the depth loop in Python so Dynamo only traces a single layer."""
    layer = build_qwen3_layer_graph(layer_forward, cpp_wrapper=cpp_wrapper)

    def decoder(x, cos, sin, layers, *, warmup=False):
        signed_sin = signed_rotary_sine(sin)
        if warmup:
            # Mark the actual layer inputs. The concatenation above drops marks on the original sine.
            torch._dynamo.mark_dynamic(x, 1)
            torch._dynamo.mark_dynamic(cos, 2)
            torch._dynamo.mark_dynamic(signed_sin, 2)
        for args in layers:
            x = layer(x, cos, signed_sin, *args, sine_is_signed=True)
        return x

    return decoder


def warm_qwen3_decoder_graph(decoder: Callable, layers: tuple[tuple, ...], tokens: int) -> None:
    """Warm the first packed layer's forward and VJP without populating any leaf gradients."""
    first = layers[0]
    weight = first[0]
    head_dim = first[5].numel()
    x = weight.new_zeros(1, tokens, weight.numel(), requires_grad=True)
    cos = weight.new_ones(1, 1, tokens, head_dim)
    sin = torch.zeros_like(cos)
    output = decoder(x, cos, sin, (first,), warmup=True)
    inputs = [w for w in first if isinstance(w, torch.Tensor) and w.requires_grad]
    torch.autograd.grad(output, (x, *inputs), torch.zeros_like(output))
